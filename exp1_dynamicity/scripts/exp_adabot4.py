# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""AdaBot × 四组设定（完整版 / 去适配版）

四组划分：
  主实验  源 C15 全部 | 适配 T20 70% | 测试 T20 10%
  对照1   源 T20 train 70% | 适配 T20 train 30% | 测试 T20 10%
  对照2   源 混合 70% | 适配 混合 15% | 测试 混合 15%
  对照3   源 T20 train 70% | 适配 C15 70% | 测试 C15 30%
"""
import os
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
OUT = _os.path.join(_RES, "exp_adabot4.csv")
SEEDS = [0, 1, 2, 3, 4]
ITER, BATCH, HID = 2000, 512, 128
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ---------------- AdaBot 组件 ----------------
class RGCN_Encoder(nn.Module):
    def __init__(self, hidden, rel, dropout):
        super().__init__()
        self.gcn1 = RGCNConv(hidden * 2, hidden, rel)
        self.gcn2 = RGCNConv(hidden, hidden, rel)
        self.relu, self.dropout = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x, ei, et):
        h = torch.cat(x, dim=1)
        h = self.dropout(self.relu(self.gcn1(h, ei, et)))
        return self.dropout(self.relu(self.gcn2(h, ei, et)))


class MLP_2L(nn.Module):
    def __init__(self, i, h, o, dropout):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(i, h), nn.Linear(h, o)
        self.relu, self.dropout = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x):
        x = self.relu(self.linear1(x))
        return self.dropout(self.relu(self.linear2(x)))


class ABot_Feature_Generator(nn.Module):
    def __init__(self, hidden, text_dim, meta_dim, dropout, rel, heads):
        super().__init__()
        self.graph_encoder = RGCN_Encoder(hidden, rel, dropout)
        self.text_encoder = MLP_2L(text_dim, hidden, hidden, dropout)
        self.meta_encoder = MLP_2L(meta_dim, hidden, hidden, dropout)
        self.TRM = nn.MultiheadAttention(hidden, heads)
        self.con_linear = nn.Linear(3 * 3, hidden)

    def forward(self, inp):
        (meta, text), ei, et = inp
        mf = self.meta_encoder(meta)
        tf = self.text_encoder(text)
        gf = self.graph_encoder([mf.detach().clone(), tf.detach().clone()], ei, et)
        feat = torch.stack((gf, tf, mf), 0)
        out, w = self.TRM(feat, feat, feat)
        return torch.cat([out[0], out[1], out[2], self.con_linear(w.view(w.shape[0], -1))], 1)


class ABot_Classifier(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.relu = nn.ReLU()
        self.output_linear1 = nn.Linear(hidden * 4, hidden)
        self.output_linear2 = nn.Linear(hidden, 2)
        self.softmax = nn.Softmax(dim=1)
        self.batch_norm = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.relu(self.output_linear1(x))
        h = self.batch_norm(self.dropout(h))
        return self.softmax(self.output_linear2(h))


def get_theta(dim, n=256):
    theta = [w / np.sqrt((w ** 2).sum()) for w in np.random.normal(size=(n, dim))]
    return torch.tensor(np.asarray(theta), dtype=torch.float32, device=DEV)


def swd(src, tgt, dim):
    th = get_theta(dim)
    return torch.pow(torch.sort(tgt @ th.T, dim=0)[0] - torch.sort(src @ th.T, dim=0)[0], 1).mean()


def cond_entropy(pred):
    mask = pred.ge(1e-6)
    out = torch.masked_select(pred, mask)
    return -(torch.sum(out * torch.log(out))) / float(pred.size(0))


def _l2n(d):
    return d / (torch.norm(d, dim=1, keepdim=True) + 1e-8)


def vat_loss(model_f, model_c, meta, text, ei, et, idx, xi=10.0, eps=1.0):
    with torch.no_grad():
        pred = model_c(model_f([[meta, text], ei, et]))[idx]
    d_m = _l2n(torch.rand(idx.shape[0], meta.shape[1], device=DEV) - 0.5).requires_grad_(True)
    d_t = _l2n(torch.rand(idx.shape[0], text.shape[1], device=DEV) - 0.5).requires_grad_(True)
    m2, t2 = meta.clone(), text.clone()
    m2[idx] = meta[idx] + xi * d_m
    t2[idx] = text[idx] + xi * d_t
    ph = model_c(model_f([[m2, t2], ei, et]))[idx]
    F.kl_div(ph, pred, reduction="batchmean").backward()
    dm, dt = _l2n(d_m.grad).detach(), _l2n(d_t.grad).detach()
    m3, t3 = meta.clone(), text.clone()
    m3[idx] = meta[idx] + eps * dm
    t3[idx] = text[idx] + eps * dt
    model_f.zero_grad(); model_c.zero_grad()
    ph2 = model_c(model_f([[m3, t3], ei, et]))[idx]
    return F.kl_div(ph2, pred, reduction="batchmean")


# ---------------- 数据 ----------------
def load(name):
    d = f"{BASE}\\{name}"
    o = dict(meta=torch.load(f"{d}\\meta.pt", weights_only=False).float(),
             text=torch.load(f"{d}\\text.pt", weights_only=False).float(),
             y=torch.load(f"{d}\\label.pt", weights_only=False).long(),
             ei=torch.load(f"{d}\\egde_index.pt", weights_only=False).long(),
             et=torch.load(f"{d}\\egde_type.pt", weights_only=False).long())
    o["et"] = torch.where(o["et"] > 1, torch.ones_like(o["et"]), o["et"])
    for m in ("train_mask", "test_mask"):
        p = f"{d}\\{m}.pt"
        if os.path.exists(p):
            o[m] = torch.load(p, weights_only=False)
    return o


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def pool(a, b):
    na = len(a["y"])
    return dict(meta=torch.cat([a["meta"], b["meta"]], 0),
                text=torch.cat([a["text"], b["text"]], 0),
                y=torch.cat([a["y"], b["y"]], 0),
                ei=torch.cat([a["ei"], b["ei"] + na], 1),
                et=torch.cat([a["et"], b["et"]], 0))


def run(full, src, tgt, src_tr, adapt_idx, test_idx, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    ms, mt = prep_meta(src["meta"]), prep_meta(tgt["meta"])
    sc = StandardScaler().fit(ms[src_tr])
    sm = torch.tensor(sc.transform(ms), dtype=torch.float32, device=DEV)
    tm = torch.tensor(sc.transform(mt), dtype=torch.float32, device=DEV)
    st, tt = src["text"].to(DEV), tgt["text"].to(DEV)
    se, stp = src["ei"].to(DEV), src["et"].to(DEV)
    te, ttp = tgt["ei"].to(DEV), tgt["et"].to(DEV)
    sy = src["y"].to(DEV)
    yt_all = tgt["y"].numpy()

    tr_t = torch.as_tensor(src_tr, device=DEV)
    ad_t = torch.as_tensor(adapt_idx, device=DEV)
    te_t = torch.as_tensor(test_idx, device=DEV)

    model_f = ABot_Feature_Generator(HID, 768, sm.shape[1], 0.3, 2, 2).to(DEV)
    model_c = ABot_Classifier(HID, 0.3).to(DEV)
    opt = torch.optim.Adam(list(model_f.parameters()) + list(model_c.parameters()),
                           lr=1e-4, weight_decay=5e-4)
    ce = nn.CrossEntropyLoss()
    n_tr = len(src_tr)

    same_graph = src is tgt
    for it in range(ITER):
        opt.zero_grad()
        s_idx = tr_t[torch.randint(0, n_tr, (BATCH,), device=DEV)]
        ssa = (1.0 - np.sin(it / ITER * np.pi / 2)) if full else 1.0

        sf = model_f([[sm, st], se, stp])
        loss = ce(model_c(sf[s_idx]), sy[s_idx]) * ssa

        if full:
            t_idx = ad_t[torch.randint(0, len(ad_t), (BATCH,), device=DEV)]
            tf = sf if same_graph else model_f([[tm, tt], te, ttp])
            dis = swd(sf[s_idx], tf[t_idx], sf.shape[1])
            cet = cond_entropy(model_c(tf[t_idx]))
            v_s = vat_loss(model_f, model_c, sm, st, se, stp, s_idx)
            if same_graph:
                v_t = 0.0
            else:
                v_t = vat_loss(model_f, model_c, tm, tt, te, ttp, t_idx)
            loss = loss + dis * 1.0 + cet * 0.005 + (v_s * ssa + v_t * 1.0) * 0.001

        loss.backward()
        opt.step()

    model_f.eval(); model_c.eval()
    with torch.no_grad():
        tf = model_f([[sm, st], se, stp]) if same_graph else model_f([[tm, tt], te, ttp])
        p = model_c(tf)[te_t, 1].cpu().numpy()
    yt = yt_all[test_idx]
    pred = (p >= 0.5).astype(int)
    return roc_auc_score(yt, p), f1_score(yt, pred, zero_division=0), accuracy_score(yt, pred)


if __name__ == "__main__":
    t0 = time.time()
    C15, T20 = load("C_15"), load("T_20")
    POOL = pool(C15, T20)
    rows = []

    for seed in SEEDS:
        # ---- 主实验 ----
        y15 = C15["y"].numpy()
        c15_all = np.arange(len(y15))
        t20_tr = np.where(T20["train_mask"].numpy())[0]
        t20_te = np.where(T20["test_mask"].numpy())[0]

        # ---- 对照1 / 对照3 共用：T20 train 70/30 ----
        y20 = T20["y"].numpy()
        s_tr, s_rest = train_test_split(t20_tr, test_size=0.30, stratify=y20[t20_tr], random_state=seed)

        # ---- 对照2：混合集 70/15/15 ----
        yp = POOL["y"].numpy()
        ip = np.arange(len(yp))
        p_tr, p_rest = train_test_split(ip, test_size=0.30, stratify=yp, random_state=seed)
        p_ad, p_te = train_test_split(p_rest, test_size=0.5, stratify=yp[p_rest], random_state=seed)

        # ---- 对照3：C15 70/30 ----
        c_tr, c_te = train_test_split(c15_all, test_size=0.30, stratify=y15, random_state=seed)

        SETTINGS = [
            ("主实验 C15→T20", C15, T20, c15_all, t20_tr, t20_te),
            ("对照1 T20内部", T20, T20, s_tr, s_rest, t20_te),
            ("对照2 混合随机", POOL, POOL, p_tr, p_ad, p_te),
            ("对照3 T20→C15", T20, C15, s_tr, c_tr, c_te),
        ]
        for tag, src, tgt, tr, ad, te in SETTINGS:
            for full in (True, False):
                a, f1, acc = run(full, src, tgt, tr, ad, te, seed)
                rows.append(dict(设定=tag, 版本="full" if full else "noadapt",
                                 seed=seed, AUC=a, F1=f1, ACC=acc))
                print(f"seed{seed} {tag:14s} {'full   ' if full else 'noadapt'} "
                      f"AUC={a:.4f} F1={f1:.4f} ACC={acc:.4f}", flush=True)
        print(f"--- seed {seed} 完成，累计 {(time.time()-t0)/60:.1f} 分钟 ---", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    g = df.groupby(["设定", "版本"])[["ACC", "F1", "AUC"]].agg(["mean", "std"]).round(4)
    pd.set_option("display.width", 220)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== AdaBot × 四组设定 =====")
    print(g.to_string())
    print(f"\n总耗时 {(time.time()-t0)/60:.1f} 分钟")
