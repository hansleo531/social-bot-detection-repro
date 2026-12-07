# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""实验二：单模态 / 多模态消融

7 个条件：
  M      仅元数据（6 维）          MLP
  T      仅文本（768 维）          MLP
  S      仅结构（入/出度）          RGCN
  M+T    元数据 + 文本             MLP
  M+S    元数据 + 结构             RGCN
  T+S    文本 + 结构               RGCN
  ALL    元数据 + 文本 + 结构       RGCN
两套设定：
  域内   TwiBot-20 内部（同分布上界）
  跨时   Cresci-2015 -> TwiBot-20
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import RGCNConv

BASE = _DATA
OUT_CSV = _os.path.join(_RES, "exp_ablation.csv")
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, PATIENCE, LR, WD, HID = 300, 40, 1e-3, 5e-4, 128
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CONDS = {
    "M": (["meta"], False),
    "T": (["text"], False),
    "S": (["struct"], True),
    "M+T": (["meta", "text"], False),
    "M+S": (["meta", "struct"], True),
    "T+S": (["text", "struct"], True),
    "ALL": (["meta", "text", "struct"], True),
}


def load(name):
    d = os.path.join(BASE, name)
    out = dict(
        meta=torch.load(os.path.join(d, "meta.pt"), weights_only=False).float(),
        text=torch.load(os.path.join(d, "text.pt"), weights_only=False).float(),
        y=torch.load(os.path.join(d, "label.pt"), weights_only=False).long(),
        ei=torch.load(os.path.join(d, "egde_index.pt"), weights_only=False).long(),
        et=torch.load(os.path.join(d, "egde_type.pt"), weights_only=False).long(),
    )
    out["et"] = torch.where(out["et"] > 1, torch.ones_like(out["et"]), out["et"])
    p = os.path.join(d, "test_mask.pt")
    if os.path.exists(p):
        out["test_mask"] = torch.load(p, weights_only=False)
    return out


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def prep_struct(n, ei):
    """入度/出度 → log1p"""
    a = np.zeros((n, 2), dtype=np.float64)
    a[:, 0] = np.bincount(ei[0].numpy(), minlength=n)
    a[:, 1] = np.bincount(ei[1].numpy(), minlength=n)
    return np.log1p(a)


class ModNet(torch.nn.Module):
    def __init__(self, dims, use_graph, rel=2):
        super().__init__()
        self.enc = torch.nn.ModuleDict({k: torch.nn.Linear(d, 64) for k, d in dims.items()})
        self.fc = torch.nn.Linear(64 * len(dims), HID)
        self.use_graph = use_graph
        if use_graph:
            self.g1 = RGCNConv(HID, HID, rel)
            self.g2 = RGCNConv(HID, HID, rel)
        self.cls = torch.nn.Linear(HID, 2)

    def forward(self, feats, ei, et):
        h = torch.cat([F.relu(self.enc[k](v)) for k, v in feats.items()], 1)
        h = F.dropout(F.relu(self.fc(h)), 0.3, self.training)
        if self.use_graph:
            h = F.dropout(F.relu(self.g1(h, ei, et)), 0.3, self.training)
            h = F.dropout(F.relu(self.g2(h, ei, et)), 0.3, self.training)
        return self.cls(h)


def build(data, mods):
    """按条件组装特征字典"""
    n = len(data["y"])
    raw = {"meta": prep_meta(data["meta"]), "text": data["text"].numpy().astype(np.float64),
           "struct": prep_struct(n, data["ei"])}
    return {m: raw[m] for m in mods}


def run(cond, src, tgt, tgt_mask, seed):
    mods, use_graph = CONDS[cond]
    torch.manual_seed(seed); np.random.seed(seed)

    fs, ft = build(src, mods), build(tgt, mods)
    sc = {m: StandardScaler().fit(fs[m]) for m in mods}        # 只用源域统计量
    fs = {m: torch.tensor(sc[m].transform(fs[m]), dtype=torch.float32, device=DEV) for m in mods}
    ft = {m: torch.tensor(sc[m].transform(ft[m]), dtype=torch.float32, device=DEV) for m in mods}

    se, stp, sy = src["ei"].to(DEV), src["et"].to(DEV), src["y"].to(DEV)
    te, ttp = tgt["ei"].to(DEV), tgt["et"].to(DEV)

    y_np = sy.cpu().numpy(); idx = np.arange(len(y_np))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y_np, random_state=seed)
    va, _ = train_test_split(rest, test_size=0.5, stratify=y_np[rest], random_state=seed)
    tr_t, va_t = torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)

    dims = {m: fs[m].shape[1] for m in mods}
    model = ModNet(dims, use_graph).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.CrossEntropyLoss()

    best_f1, best, bad, ep_best = -1, None, 0, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lossf(model(fs, se, stp)[tr_t], sy[tr_t]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(fs, se, stp), 1)[va_t, 1].cpu().numpy()
        f1 = f1_score(y_np[va], (pv >= 0.5).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, bad, ep_best = f1, 0, ep + 1
            best = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best); model.eval()

    with torch.no_grad():
        p = torch.softmax(model(ft, te, ttp), 1)[:, 1].cpu().numpy()
    yt = tgt["y"].numpy()
    if tgt_mask is not None:
        p, yt = p[tgt_mask], yt[tgt_mask]
    pred = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(yt, pred), f1=f1_score(yt, pred, zero_division=0),
                auc=roc_auc_score(yt, p), ep=ep_best)


t0 = time.time()
C15, T20 = load("C_15"), load("T_20")
rows = []
for seed in SEEDS:
    print(f"===== seed {seed} =====", flush=True)
    for cond in CONDS:
        r1 = run(cond, T20, T20, T20["test_mask"].numpy(), seed)   # 域内
        print(f"  [{cond:4s}] 域内 AUC={r1['auc']:.4f}", flush=True)
        r2 = run(cond, C15, T20, None, seed)                       # 跨时
        print(f"  [{cond:4s}] 跨时 AUC={r2['auc']:.4f}", flush=True)
        rows.append(dict(条件=cond, 设定="域内 T20", **r1))
        rows.append(dict(条件=cond, 设定="跨时 C15→T20", **r2))

res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("\n================ 汇总（5 seed）================", flush=True)
g = res.groupby(["条件", "设定"]).agg(
    ACC=("acc", "mean"), F1=("f1", "mean"), AUC=("auc", "mean"),
    AUC_std=("auc", "std")).round(4).reset_index()
piv = g.pivot(index="条件", columns="设定", values="AUC").reindex(list(CONDS))
piv["降幅"] = (piv["域内 T20"] - piv["跨时 C15→T20"]).round(4)
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)
print("\nAUC 对照：")
print(piv.round(4).to_string())
print(f"\n耗时 {time.time()-t0:.1f} 秒")
