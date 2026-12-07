# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""七种模型 × 四组设定（含"去时间"对照），输出 ACC/F1/AUC

四组设定与实验一相同：
  主实验 C15→T20 / 对照1 T20内部 / 对照2 混合随机 / 对照3 T20→C15
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, RGCNConv

BASE = _DATA
OUT = _os.path.join(_RES, "exp_models4.csv")
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, PATIENCE, LR, WD, HID = 300, 40, 1e-3, 5e-4, 128
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load(name):
    d = f"{BASE}\\{name}"
    o = dict(
        meta=torch.load(f"{d}\\meta.pt", weights_only=False).float(),
        text=torch.load(f"{d}\\text.pt", weights_only=False).float(),
        y=torch.load(f"{d}\\label.pt", weights_only=False).long(),
        ei=torch.load(f"{d}\\egde_index.pt", weights_only=False).long(),
        et=torch.load(f"{d}\\egde_type.pt", weights_only=False).long())
    o["et"] = torch.where(o["et"] > 1, torch.ones_like(o["et"]), o["et"])
    for m in ("train_mask", "test_mask"):
        import os
        p = f"{d}\\{m}.pt"
        if os.path.exists(p):
            o[m] = torch.load(p, weights_only=False)
    return o


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


class GNN(torch.nn.Module):
    def __init__(self, dm, dt, kind):
        super().__init__()
        self.ml = torch.nn.Linear(dm, HID // 2)
        self.tl = torch.nn.Linear(dt, HID // 2)
        if kind == "GCN":
            self.g1, self.g2 = GCNConv(HID, HID), GCNConv(HID, HID)
        elif kind == "GAT":
            self.g1 = GATConv(HID, HID // 4, heads=4)
            self.g2 = GATConv(HID, HID // 4, heads=4)
        elif kind == "SAGE":
            self.g1, self.g2 = SAGEConv(HID, HID), SAGEConv(HID, HID)
        elif kind == "RGCN":
            self.g1, self.g2 = RGCNConv(HID, HID, 2), RGCNConv(HID, HID, 2)
        self.kind = kind
        self.cls = torch.nn.Linear(HID, 2)

    def forward(self, meta, text, ei, et):
        h = torch.cat([F.relu(self.ml(meta)), F.relu(self.tl(text))], 1)
        if self.kind == "RGCN":
            h = F.dropout(F.relu(self.g1(h, ei, et)), 0.3, self.training)
            h = F.dropout(F.relu(self.g2(h, ei, et)), 0.3, self.training)
        else:
            h = F.dropout(F.relu(self.g1(h, ei)), 0.3, self.training)
            h = F.dropout(F.relu(self.g2(h, ei)), 0.3, self.training)
        return self.cls(h)


class MLP(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l = torch.nn.Sequential(
            torch.nn.Linear(d, HID), torch.nn.ReLU(),
            torch.nn.Linear(HID, HID), torch.nn.ReLU(),
            torch.nn.Linear(HID, 2))

    def forward(self, x, ei=None, et=None):
        return self.l(x)


def metrics(yt, p):
    pred = (p >= 0.5).astype(int)
    return roc_auc_score(yt, p), f1_score(yt, pred, zero_division=0), accuracy_score(yt, pred)


def train_torch(name, src, tgt, tr, va, te_mask, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    ms, mt = prep_meta(src["meta"]), prep_meta(tgt["meta"])
    sc = StandardScaler().fit(ms)
    sm = torch.tensor(sc.transform(ms), dtype=torch.float32, device=DEV)
    tm = torch.tensor(sc.transform(mt), dtype=torch.float32, device=DEV)
    st, tt = src["text"].to(DEV), tgt["text"].to(DEV)
    se, stp = src["ei"].to(DEV), src["et"].to(DEV)
    te, ttp = tgt["ei"].to(DEV), tgt["et"].to(DEV)
    sy = src["y"].to(DEV)

    tr_t = torch.as_tensor(tr, device=DEV)
    va_t = torch.as_tensor(va, device=DEV)
    y_np = src["y"].numpy()

    if name == "MLP":
        x = torch.cat([sm, st], 1)
        model = MLP(x.shape[1]).to(DEV)
        fwd = lambda: model(x)
    else:
        model = GNN(sm.shape[1], st.shape[1], name).to(DEV)
        fwd = lambda: model(sm, st, se, stp)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lf = torch.nn.CrossEntropyLoss()
    best_f1, best, bad = -1, None, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lf(fwd()[tr_t], sy[tr_t]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(fwd(), 1)[va_t, 1].cpu().numpy()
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
        if name == "MLP":
            x2 = torch.cat([tm, tt], 1)
            p = torch.softmax(model(x2), 1)[:, 1].cpu().numpy()
        else:
            p = torch.softmax(model(tm, tt, te, ttp), 1)[:, 1].cpu().numpy()
    yt = tgt["y"].numpy()
    if te_mask is not None:
        p, yt = p[te_mask], yt[te_mask]
    return metrics(yt, p)


def train_sklearn(name, src, tgt, tr, va, te_mask, seed):
    ms, mt = prep_meta(src["meta"]), prep_meta(tgt["meta"])
    sc = StandardScaler().fit(ms)
    Xs = np.hstack([sc.transform(ms), src["text"].numpy()])
    Xt = np.hstack([sc.transform(mt), tgt["text"].numpy()])
    ys = src["y"].numpy()
    m = (LogisticRegression(max_iter=1000) if name == "LR"
         else xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                eval_metric="logloss", n_jobs=4, tree_method="hist"))
    m.fit(Xs[tr], ys[tr])
    p = m.predict_proba(Xt)[:, 1]
    yt = tgt["y"].numpy()
    if te_mask is not None:
        p, yt = p[te_mask], yt[te_mask]
    return metrics(yt, p)


def pool(a, b):
    na = len(a["y"])
    return dict(meta=torch.cat([a["meta"], b["meta"]], 0),
                text=torch.cat([a["text"], b["text"]], 0),
                y=torch.cat([a["y"], b["y"]], 0),
                ei=torch.cat([a["ei"], b["ei"] + na], 1),
                et=torch.cat([a["et"], b["et"]], 0))


if __name__ == "__main__":
    t0 = time.time()
    C15, T20 = load("C_15"), load("T_20")
    POOL = pool(C15, T20)
    MODELS = ["LR", "XGBoost", "MLP", "GCN", "GAT", "SAGE", "RGCN"]
    rows = []

    for seed in SEEDS:
        # 源域内部 70/15 划分（用于早停）
        y15 = C15["y"].numpy()
        idx = np.arange(len(y15))
        tr, rest = train_test_split(idx, test_size=0.3, stratify=y15, random_state=seed)
        va, _ = train_test_split(rest, test_size=0.5, stratify=y15[rest], random_state=seed)

        # 对照1：T20 内部（官方 mask）
        y20 = T20["y"].numpy()
        t20_tr = np.where(T20["train_mask"].numpy())[0]
        tr1, rest1 = train_test_split(t20_tr, test_size=0.3, stratify=y20[t20_tr], random_state=seed)
        va1, _ = train_test_split(rest1, test_size=0.5, stratify=y20[rest1], random_state=seed)
        te1 = T20["test_mask"].numpy()

        # 对照2：混合随机
        yp = POOL["y"].numpy()
        ip = np.arange(len(yp))
        ptr, prest = train_test_split(ip, test_size=0.3, stratify=yp, random_state=seed)
        pva, pte = train_test_split(prest, test_size=0.5, stratify=yp[prest], random_state=seed)
        pte_mask = np.zeros(len(yp), dtype=bool); pte_mask[pte] = True

        for name in MODELS:
            f = train_sklearn if name in ("LR", "XGBoost") else train_torch
            a1, f1_, c1 = f(name, C15, T20, tr, va, None, seed)
            a2, f2_, c2 = f(name, T20, T20, tr1, va1, te1, seed)
            a3, f3_, c3 = f(name, POOL, POOL, ptr, pva, pte_mask, seed)
            a4, f4_, c4 = f(name, T20, C15, tr1, va1, None, seed)
            for st, (a, ff, cc) in zip(["主实验 C15→T20", "对照1 T20内部", "对照2 混合随机", "对照3 T20→C15"],
                                       [(a1, f1_, c1), (a2, f2_, c2), (a3, f3_, c3), (a4, f4_, c4)]):
                rows.append(dict(设定=st, 模型=name, AUC=a, F1=ff, ACC=cc))
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    g = df.groupby(["模型", "设定"])[["ACC", "F1", "AUC"]].mean().round(4)
    pd.set_option("display.width", 220)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== 七模型 × 四设定 =====")
    print(g.to_string())
    print(f"\n耗时 {time.time()-t0:.1f} 秒")
