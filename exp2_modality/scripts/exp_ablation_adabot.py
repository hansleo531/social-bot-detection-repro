# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""实验二补充：用 AdaBot 的架构做同一套模态消融

说明：AdaBot 的 ABot_Feature_Generator 天然是三分支（meta / text / graph），
      删掉某一路后，注意力 token 数与 con_linear 输入维度同步调整。
      这里只用它的编码器与分类头（不做域自适应），与实验二的协议一致：
      源域有监督训练，目标域直接测试。
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import RGCNConv

BASE = _DATA
OUT = _os.path.join(_RES, "exp_ablation_adabot.csv")
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, PATIENCE, LR, WD, HID = 300, 40, 1e-3, 5e-4, 128
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 条件 → (用到的模态, 是否用图)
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
    d = f"{BASE}\\{name}"
    o = dict(meta=torch.load(f"{d}\\meta.pt", weights_only=False).float(),
             text=torch.load(f"{d}\\text.pt", weights_only=False).float(),
             y=torch.load(f"{d}\\label.pt", weights_only=False).long(),
             ei=torch.load(f"{d}\\egde_index.pt", weights_only=False).long(),
             et=torch.load(f"{d}\\egde_type.pt", weights_only=False).long())
    o["et"] = torch.where(o["et"] > 1, torch.ones_like(o["et"]), o["et"])
    import os
    p = f"{d}\\test_mask.pt"
    if os.path.exists(p):
        o["test_mask"] = torch.load(p, weights_only=False)
    return o


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def prep_struct(n, ei):
    a = np.zeros((n, 2), dtype=np.float64)
    a[:, 0] = np.bincount(ei[0].numpy(), minlength=n)
    a[:, 1] = np.bincount(ei[1].numpy(), minlength=n)
    return np.log1p(a)


# ---------------- AdaBot 的组件（按需裁剪） ----------------
class MLP_2L(nn.Module):
    def __init__(self, i, h, o, dropout=0.3):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(i, h), nn.Linear(h, o)
        self.relu, self.dropout = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.relu(self.linear2(self.relu(self.linear1(x)))))


class ABotAblated(nn.Module):
    """AdaBot 的三分支编码器 + 注意力融合 + 分类头，支持删除任意分支"""

    def __init__(self, dims, mods, use_graph, heads=2):
        super().__init__()
        self.mods = list(mods)
        self.use_graph = use_graph
        self.enc = nn.ModuleDict({m: MLP_2L(d, HID, HID) for m, d in dims.items()})

        if use_graph:
            # 图的输入特征：非 struct 模态的嵌入拼接；若只有 struct，则用度数本身
            g_src = [m for m in mods if m != "struct"]
            self.g_in = HID * len(g_src) if g_src else HID
            self.g1 = RGCNConv(self.g_in, HID, 2)
            self.g2 = RGCNConv(HID, HID, 2)

        tok_mods = [m for m in mods if m != "struct"]
        k = (1 if use_graph else 0) + len(tok_mods)   # 注意力 token 数
        self.TRM = nn.MultiheadAttention(HID, heads)
        self.con_linear = nn.Linear(k * k, HID)
        self.cls1 = nn.Linear(HID * k + HID, HID)
        self.bn = nn.BatchNorm1d(HID)
        self.cls2 = nn.Linear(HID, 2)
        self.relu, self.dropout = nn.ReLU(), nn.Dropout(0.3)

    def forward(self, feats, ei, et):
        out = {m: self.enc[m](x) for m, x in feats.items()}

        toks = []
        if self.use_graph:
            g_src = [m for m in self.mods if m != "struct"]
            if g_src:
                gx = torch.cat([out[m].detach() for m in g_src], dim=1)
            else:
                gx = out["struct"].detach()
            g = F.relu(self.g1(gx, ei, et))
            g = F.relu(self.g2(g, ei, et))
            toks.append(g)
        if "struct" not in self.mods:
            toks += [out[m] for m in self.mods]
        else:
            toks += [out[m] for m in self.mods if m != "struct"]

        stack = torch.stack(toks, 0)                       # (K, N, 128)
        o, w = self.TRM(stack, stack, stack)
        w_flat = w.view(w.shape[0], -1)                    # (N, K*K)
        h = torch.cat([o[i] for i in range(o.shape[0])] + [self.con_linear(w_flat)], dim=1)
        h = self.bn(self.dropout(self.relu(self.cls1(h))))
        return self.cls2(h)


def run(cond, src, tgt, tgt_mask, seed):
    mods, use_graph = CONDS[cond]
    torch.manual_seed(seed); np.random.seed(seed)

    def build(data):
        n = len(data["y"])
        raw = {"meta": prep_meta(data["meta"]),
               "text": data["text"].numpy().astype(np.float64),
               "struct": prep_struct(n, data["ei"])}
        return {m: raw[m] for m in mods}

    fs, ft = build(src), build(tgt)
    sc = {m: StandardScaler().fit(fs[m]) for m in mods}
    fs = {m: torch.tensor(sc[m].transform(fs[m]), dtype=torch.float32, device=DEV) for m in mods}
    ft = {m: torch.tensor(sc[m].transform(ft[m]), dtype=torch.float32, device=DEV) for m in mods}

    se, stp, sy = src["ei"].to(DEV), src["et"].to(DEV), src["y"].to(DEV)
    te, ttp = tgt["ei"].to(DEV), tgt["et"].to(DEV)

    y_np = sy.cpu().numpy(); idx = np.arange(len(y_np))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y_np, random_state=seed)
    va, _ = train_test_split(rest, test_size=0.5, stratify=y_np[rest], random_state=seed)
    tr_t, va_t = torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)

    dims = {m: fs[m].shape[1] for m in mods}
    model = ABotAblated(dims, mods, use_graph).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lf = torch.nn.CrossEntropyLoss()

    best_f1, best, bad = -1, None, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lf(model(fs, se, stp)[tr_t], sy[tr_t]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(fs, se, stp), 1)[va_t, 1].cpu().numpy()
        f1 = f1_score(y_np[va], (pv >= 0.5).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, bad = f1, 0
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
    return roc_auc_score(yt, p), f1_score(yt, (p >= 0.5).astype(int), zero_division=0), \
        accuracy_score(yt, (p >= 0.5).astype(int))


if __name__ == "__main__":
    t0 = time.time()
    C15, T20 = load("C_15"), load("T_20")
    rows = []
    for seed in SEEDS:
        for cond in CONDS:
            a1, f1, ac = run(cond, T20, T20, T20["test_mask"].numpy(), seed)
            a2, f2, ac2 = run(cond, C15, T20, None, seed)
            rows.append(dict(条件=cond, 设定="域内 T20", AUC=a1, F1=f1, ACC=ac))
            rows.append(dict(条件=cond, 设定="跨时 C15→T20", AUC=a2, F1=f2, ACC=ac2))
            print(f"seed{seed} {cond:4s} 域内={a1:.4f} 跨时={a2:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    g = df.groupby(["条件", "设定"])["AUC"].agg(["mean", "std"]).round(4).reset_index()
    piv = g.pivot(index="条件", columns="设定", values="mean").reindex(list(CONDS))
    piv["降幅"] = (piv["域内 T20"] - piv["跨时 C15→T20"]).round(4)
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== AdaBot 架构下的模态消融 =====")
    print(piv.round(4).to_string())
    print(f"\n耗时 {time.time()-t0:.1f} 秒")
