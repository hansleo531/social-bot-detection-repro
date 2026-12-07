# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""实验二补充：inductive 版域内消融

与 transductive 版的区别：
  训练图只包含训练 + 验证节点（测试节点及其边被移除）
  训练完成后，把测试节点接回图中再评估（模拟“新账号带着自己的连接出现”）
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
OUT = _os.path.join(_RES, "exp_ablation_inductive.csv")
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
    for mname in ("train_mask", "test_mask"):
        p = f"{d}\\{mname}.pt"
        if os.path.exists(p):
            o[mname] = torch.load(p, weights_only=False)
    return o


def prep_meta(m):
    a = m.numpy().astype(np.float64).copy()
    for i in range(min(5, a.shape[1])):
        a[:, i] = np.log1p(np.clip(a[:, i], 0, None))
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def degree_feats(n_local, ei_local):
    a = np.zeros((n_local, 2), dtype=np.float64)
    a[:, 0] = np.bincount(ei_local[0], minlength=n_local)
    a[:, 1] = np.bincount(ei_local[1], minlength=n_local)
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


def induced(n, ei_np, et_np, nodes):
    """在 nodes 上诱导子图，返回 (局部边, 局部边类型, 映射表)"""
    remap = -np.ones(n, dtype=np.int64)
    remap[nodes] = np.arange(len(nodes))
    m = (remap[ei_np[0]] >= 0) & (remap[ei_np[1]] >= 0)
    return remap[ei_np[:, m]], et_np[m], remap


def run(cond, data, tr, va, te, seed):
    mods, use_graph = CONDS[cond]
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(data["y"])
    meta_np = prep_meta(data["meta"])
    text_np = data["text"].numpy().astype(np.float64)
    ei_np, et_np = data["ei"].numpy(), data["et"].numpy()
    y_np = data["y"].numpy()

    train_nodes = np.sort(np.concatenate([tr, va]))
    ei_tr, et_tr, map_tr = induced(n, ei_np, et_np, train_nodes)
    eval_nodes = np.sort(np.concatenate([tr, va, te]))
    ei_ev, et_ev, map_ev = induced(n, ei_np, et_np, eval_nodes)

    pos_tr = map_tr[tr]; pos_va = map_tr[va]
    pos_te = map_ev[te]

    def feats(nodes_local, ei_local):
        raw = {"meta": meta_np[nodes_local],
               "text": text_np[nodes_local],
               "struct": degree_feats(len(nodes_local), ei_local)}
        return {m: raw[m] for m in mods}

    f_tr = feats(train_nodes, ei_tr)
    f_ev = feats(eval_nodes, ei_ev)
    sc = {m: StandardScaler().fit(f_tr[m][pos_tr]) for m in mods}
    f_tr = {m: torch.tensor(sc[m].transform(f_tr[m]), dtype=torch.float32, device=DEV) for m in mods}
    f_ev = {m: torch.tensor(sc[m].transform(f_ev[m]), dtype=torch.float32, device=DEV) for m in mods}

    ei_tr_t = torch.tensor(ei_tr, dtype=torch.long, device=DEV)
    et_tr_t = torch.tensor(et_tr, dtype=torch.long, device=DEV)
    ei_ev_t = torch.tensor(ei_ev, dtype=torch.long, device=DEV)
    et_ev_t = torch.tensor(et_ev, dtype=torch.long, device=DEV)
    y_tr = torch.tensor(y_np[train_nodes], dtype=torch.long, device=DEV)
    ptr = torch.as_tensor(pos_tr, device=DEV)
    pva = torch.as_tensor(pos_va, device=DEV)

    dims = {m: f_tr[m].shape[1] for m in mods}
    model = ModNet(dims, use_graph).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lf = torch.nn.CrossEntropyLoss()
    y_va = y_np[train_nodes][pos_va]

    best_f1, best, bad = -1, None, 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        lf(model(f_tr, ei_tr_t, et_tr_t)[ptr], y_tr[ptr]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(f_tr, ei_tr_t, et_tr_t), 1)[pva, 1].cpu().numpy()
        f1 = f1_score(y_va, (pv >= 0.5).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best); model.eval()

    with torch.no_grad():
        p = torch.softmax(model(f_ev, ei_ev_t, et_ev_t), 1)[torch.as_tensor(pos_te, device=DEV), 1].cpu().numpy()
    yt = y_np[te]
    return roc_auc_score(yt, p), f1_score(yt, (p >= 0.5).astype(int), zero_division=0), \
        accuracy_score(yt, (p >= 0.5).astype(int))


if __name__ == "__main__":
    t0 = time.time()
    C15, T20 = load("C_15"), load("T_20")
    rows = []
    for seed in SEEDS:
        # C15：分层 70/15/15
        y15 = C15["y"].numpy(); idx = np.arange(len(y15))
        tr, rest = train_test_split(idx, test_size=0.3, stratify=y15, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=y15[rest], random_state=seed)
        for cond in CONDS:
            a, f1, ac = run(cond, C15, tr, va, te, seed)
            rows.append(dict(数据集="C_15", 条件=cond, AUC=a, F1=f1, ACC=ac))

        # T20：沿用官方 mask（train 8278 / test 1183），从 train 里再切 15% 作验证
        tm = T20["train_mask"].numpy(); te_mask = T20["test_mask"].numpy()
        tr_idx = np.where(tm)[0]
        tr2, va2 = train_test_split(tr_idx, test_size=0.15, stratify=T20["y"].numpy()[tr_idx],
                                    random_state=seed)
        te2 = np.where(te_mask)[0]
        for cond in CONDS:
            a, f1, ac = run(cond, T20, tr2, va2, te2, seed)
            rows.append(dict(数据集="T_20", 条件=cond, AUC=a, F1=f1, ACC=ac))
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    g = df.groupby(["数据集", "条件"])["AUC"].agg(["mean", "std"]).round(4)
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== inductive 域内消融 =====")
    print(g.to_string())
    print(f"\n耗时 {time.time()-t0:.1f} 秒")
