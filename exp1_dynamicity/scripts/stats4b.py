# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""每个模型：四组设定间的配对差值 + 显著性"""
import io

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv(_os.path.join(_RES, "exp_models4.csv"))
df["seed"] = df.groupby(["模型", "设定"]).cumcount()
MODELS = ["LR", "XGBoost", "MLP", "GCN", "GAT", "SAGE", "RGCN"]
sg = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))

out = ["模型      对照1−主实验      对照2−主实验      对照3−主实验"]
for m in MODELS:
    row = f"{m:8s}"
    for s in ["对照1 T20内部", "对照2 混合随机", "对照3 T20→C15"]:
        a = df[(df["模型"] == m) & (df["设定"] == s)].sort_values("seed")["AUC"].values
        b = df[(df["模型"] == m) & (df["设定"] == "主实验 C15→T20")].sort_values("seed")["AUC"].values
        d = (a - b).mean()
        _, p = stats.ttest_rel(a, b)
        row += f"  {d:+.4f}({sg(p)})   "
    out.append(row)

# 组均值
out.append("")
for s in ["主实验 C15→T20", "对照1 T20内部", "对照2 混合随机", "对照3 T20→C15"]:
    v = df[df["设定"] == s].groupby("模型")["AUC"].mean() if "模型" in df.columns else None
    m = df[df["设定"] == s]["AUC"].mean()
    out.append(f"{s}: 七模型平均 AUC = {m:.4f}")

io.open(_os.path.join(_RES, "_merged2.txt"),
        "w", encoding="utf-8").write("\n".join(out))
print("ok")
