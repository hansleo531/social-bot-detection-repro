# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""实验二补充：Cresci-2015 域内的模态消融

与 exp_ablation.py 同一套结构，但源域与目标域都取 C_15：
训练 70% / 早停 15% / 测试 15%（分层划分，互不重叠）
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
OUT = _os.path.join(_RES, "exp_ablation_c15.csv")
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
    d = f"{BASE}\\{name}"
    o = dict(meta=torch.load(f"{d}\\meta.pt", weights_only=False).float(),
             text=torch.load(f"{d}\\text.pt", weights_only=False).float(),
             y=torch.load(f"{d}\\label.pt", weights_only=False).long(),
             ei=torch.load(f"{d}\\egde_index.pt", weights_only=False).long(),
             et=torch.load(f"{d}\\egde_type.pt", weights_only=False).long())
    o["et"] = torch.where(o["et"] > 1, torch.ones_like(o["et"]), o["et"])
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
    n = len(data["y"])
    raw = {"meta": prep_meta(data["meta"]),
           "text": data["text"].numpy().astype(np.float64),
           "struct": prep_struct(n, data["ei"])}
    return {m: raw[m] for m in mods}


def run(cond, data, tr, va, te, seed):
    mods, use_graph = CONDS[cond]
    torch.manual_seed(seed); np.random.seed(seed)

    f = build(data, mods)
    sc = {m: StandardScaler().fit(f[m][tr]) for m in mods}     # 只用训练集拟合
    f = {m: torch.tensor(sc[m].transform(f[m]), dtype=torch.float32, device=DEV) for m in mods}
    ei, et = data["ei"].to(DEV), data["et"].to(DEV)
    y = data["y"].to(DEV)
    tr_t = torch.as_tensor(tr, device=DEV)
    va_t = torch.as_tensor(va, device=DEV)
    te_t = torch.as_tensor(te, device=DEV)

    dims = {m: f[m].shape[1] for m in mods}
    model = ModNet(dims, use_graph).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lf = torch.nn.CrossEntropyLoss()
    y_np = y.cpu().numpy()

    best_f1, best, bad = -1, None, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lf(model(f, ei, et)[tr_t], y[tr_t]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(f, ei, et), 1)[va_t, 1].cpu().numpy()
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
        p = torch.softmax(model(f, ei, et), 1)[te_t, 1].cpu().numpy()
    yt = y_np[te]
    return roc_auc_score(yt, p), f1_score(yt, (p >= 0.5).astype(int), zero_division=0), \
        accuracy_score(yt, (p >= 0.5).astype(int))


if __name__ == "__main__":
    t0 = time.time()
    C15 = load("C_15")
    y_np = C15["y"].numpy()
    rows = []
    for seed in SEEDS:
        idx = np.arange(len(y_np))
        tr, rest = train_test_split(idx, test_size=0.3, stratify=y_np, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=y_np[rest], random_state=seed)
        for cond in CONDS:
            auc, f1, acc = run(cond, C15, tr, va, te, seed)
            rows.append(dict(条件=cond, 设定="域内 C15", AUC=auc, F1=f1, ACC=acc))
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    g = df.groupby("条件")["AUC"].agg(["mean", "std"]).reindex(list(CONDS)).round(4)
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== Cresci-2015 域内消融 =====")
    print(g.to_string())
    print(f"\n耗时 {time.time()-t0:.1f} 秒")
