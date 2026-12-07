# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""对照实验：文本降维到与元数据相同的容量，看是否还会崩

目的：排除"元数据更稳只是因为维度低、不易过拟合"这一解释
做法：对源域文本拟合 PCA，降到 d 维，再跑同一套 MLP
对照：随机投影降到 6 维（确认不是 PCA 子空间的特例）
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = _DATA
OUT = _os.path.join(_RES, "exp_dim.csv")
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, PATIENCE, LR, WD, HID = 300, 40, 1e-3, 5e-4, 128
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load(name):
    d = f"{BASE}\\{name}"
    o = dict(
        meta=torch.load(f"{d}\\meta.pt", weights_only=False).float(),
        text=torch.load(f"{d}\\text.pt", weights_only=False).float().numpy(),
        y=torch.load(f"{d}\\label.pt", weights_only=False).long(),
        ei=torch.load(f"{d}\\egde_index.pt", weights_only=False).long(),
        et=torch.load(f"{d}\\egde_type.pt", weights_only=False).long())
    p = f"{d}\\test_mask.pt"
    if __import__("os").path.exists(p):
        o["test_mask"] = torch.load(p, weights_only=False)
    return o


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


class MLP(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1 = torch.nn.Linear(d, HID)
        self.l2 = torch.nn.Linear(HID, HID)
        self.cls = torch.nn.Linear(HID, 2)

    def forward(self, x):
        h = F.dropout(F.relu(self.l1(x)), 0.3, self.training)
        h = F.dropout(F.relu(self.l2(h)), 0.3, self.training)
        return self.cls(h)


def run(src_x, src_y, tgt_x, tgt_y, tgt_mask, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(src_x)
    xs = torch.tensor(sc.transform(src_x), dtype=torch.float32, device=DEV)
    xt = torch.tensor(sc.transform(tgt_x), dtype=torch.float32, device=DEV)
    sy = torch.as_tensor(src_y, device=DEV)

    y_np = np.asarray(src_y); idx = np.arange(len(y_np))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y_np, random_state=seed)
    va, _ = train_test_split(rest, test_size=0.5, stratify=y_np[rest], random_state=seed)
    tr_t, va_t = torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)

    model = MLP(xs.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lf = torch.nn.CrossEntropyLoss()
    best_f1, best, bad = -1, None, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lf(model(xs)[tr_t], sy[tr_t]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(xs), 1)[va_t, 1].cpu().numpy()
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
        p = torch.softmax(model(xt), 1)[:, 1].cpu().numpy()
    yt = np.asarray(tgt_y)
    if tgt_mask is not None:
        p, yt = p[tgt_mask], yt[tgt_mask]
    return roc_auc_score(yt, p), f1_score(yt, (p >= 0.5).astype(int), zero_division=0)


t0 = time.time()
C15, T20 = load("C_15"), load("T_20")
rows = []
DIMS = [6, 16, 32, 64, 128, 256]

for seed in SEEDS:
    # ---------- 域内：T20 内部 ----------
    m = prep_meta(T20["meta"])
    a, _ = run(m, T20["y"].numpy(), m, T20["y"].numpy(), T20["test_mask"].numpy(), seed)
    rows.append(dict(模态="meta(6维)", 维度=6, 设定="域内 T20", AUC=a))
    for d in DIMS:
        pca = PCA(n_components=d, random_state=seed).fit(T20["text"])
        tx = pca.transform(T20["text"])
        a, _ = run(tx, T20["y"].numpy(), tx, T20["y"].numpy(), T20["test_mask"].numpy(), seed)
        rows.append(dict(模态=f"text-PCA", 维度=d, 设定="域内 T20", AUC=a))
    rp = np.random.RandomState(seed).normal(size=(768, 6)) / np.sqrt(6)
    r6 = T20["text"] @ rp
    a, _ = run(r6, T20["y"].numpy(), r6, T20["y"].numpy(), T20["test_mask"].numpy(), seed)
    rows.append(dict(模态="text-随机投影", 维度=6, 设定="域内 T20", AUC=a))
    a, _ = run(T20["text"], T20["y"].numpy(), T20["text"], T20["y"].numpy(), T20["test_mask"].numpy(), seed)
    rows.append(dict(模态="text-原始", 维度=768, 设定="域内 T20", AUC=a))

    # ---------- 跨时：C15 -> T20 ----------
    m15 = prep_meta(C15["meta"]); m20 = prep_meta(T20["meta"])
    a, _ = run(m15, C15["y"].numpy(), m20, T20["y"].numpy(), None, seed)
    rows.append(dict(模态="meta(6维)", 维度=6, 设定="跨时 C15→T20", AUC=a))
    for d in DIMS:
        pca = PCA(n_components=d, random_state=seed).fit(C15["text"])   # 只在源域拟合
        a, _ = run(pca.transform(C15["text"]), C15["y"].numpy(),
                   pca.transform(T20["text"]), T20["y"].numpy(), None, seed)
        rows.append(dict(模态=f"text-PCA", 维度=d, 设定="跨时 C15→T20", AUC=a))
    rp = np.random.RandomState(seed).normal(size=(768, 6)) / np.sqrt(6)
    a, _ = run(C15["text"] @ rp, C15["y"].numpy(), T20["text"] @ rp, T20["y"].numpy(), None, seed)
    rows.append(dict(模态="text-随机投影", 维度=6, 设定="跨时 C15→T20", AUC=a))
    a, _ = run(C15["text"], C15["y"].numpy(), T20["text"], T20["y"].numpy(), None, seed)
    rows.append(dict(模态="text-原始", 维度=768, 设定="跨时 C15→T20", AUC=a))
    print(f"seed {seed} done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False, encoding="utf-8-sig")

# 解释方差
pca6 = PCA(n_components=6).fit(C15["text"])
ev6 = pca6.explained_variance_ratio_.sum()
pca256 = PCA(n_components=256).fit(C15["text"])
ev256 = pca256.explained_variance_ratio_.sum()

g = res.groupby(["模态", "维度", "设定"])["AUC"].agg(["mean", "std"]).round(4).reset_index()
piv = g.pivot_table(index=["模态", "维度"], columns="设定", values="mean").reset_index()
piv["降幅"] = (piv["域内 T20"] - piv["跨时 C15→T20"]).round(4)
piv = piv.sort_values(["模态", "维度"])
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)
print(piv.to_string(index=False))
print(f"\nPCA(源域 C_15) 解释方差：6 维 = {ev6:.1%}，256 维 = {ev256:.1%}")
print(f"耗时 {time.time()-t0:.1f} 秒")
