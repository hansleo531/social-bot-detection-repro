# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""合并大表的均值±标准差 + 关键配对检验"""
import io

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv(_os.path.join(_RES, "exp_models4.csv"))
df["seed"] = df.groupby(["模型", "设定"]).cumcount()

SETS = ["主实验 C15→T20", "对照1 T20内部", "对照2 混合随机", "对照3 T20→C15"]
MODELS = ["LR", "XGBoost", "MLP", "GCN", "GAT", "SAGE", "RGCN"]

out = []
for metric in ["ACC", "F1", "AUC"]:
    out.append(f"===== {metric}（均值±标准差，5 seed）=====")
    header = f"{'模型':8s}" + "".join(f"{s[:6]:>16s}" for s in SETS)
    out.append(header)
    for m in MODELS:
        line = f"{m:8s}"
        for s in SETS:
            v = df[(df["模型"] == m) & (df["设定"] == s)][metric]
            line += f"{v.mean():>10.4f}±{v.std():.3f}  "
        out.append(line)
    out.append("")

# 关键配对检验
sg = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
out.append("===== 关键配对检验（AUC）=====")
for a, b in [("LR", "XGBoost"), ("MLP", "RGCN"), ("MLP", "GCN"), ("LR", "MLP"), ("XGBoost", "MLP")]:
    for s in SETS:
        pa = df[(df["模型"] == a) & (df["设定"] == s)].sort_values("seed")["AUC"].values
        pb = df[(df["模型"] == b) & (df["设定"] == s)].sort_values("seed")["AUC"].values
        d = (pa - pb).mean()
        _, p = stats.ttest_rel(pa, pb)
        out.append(f"  {s:16s} {a:8s} − {b:8s} = {d:+.4f}  p={p:.4g}  {sg(p)}")
    out.append("")

io.open(_os.path.join(_RES, "_merged.txt"),
        "w", encoding="utf-8").write("\n".join(out))
print("ok")
