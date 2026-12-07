# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

import io
import numpy as np, pandas as pd
from scipy import stats

c15 = pd.read_csv(_os.path.join(_RES, "exp_ablation_c15.csv"))
t20 = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))
t20 = t20[t20["设定"] == "域内 T20"]
c15["seed"] = c15.groupby("条件").cumcount()
t20["seed"] = t20.groupby("条件").cumcount()
p15 = c15.pivot_table(index="seed", columns="条件", values="AUC")
p20 = t20.pivot_table(index="seed", columns="条件", values="auc")

PAIRS = [("M","T"),("M","S"),("T","S"),("M","M+T"),("M","M+S"),("M+T","ALL"),("T","ALL"),("M","ALL")]
s = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
rows = []
for a,b in PAIRS:
    d1 = (p15[a]-p15[b]).mean(); _,(q1) = stats.ttest_rel(p15[a], p15[b])
    d2 = (p20[a]-p20[b]).mean(); _,(q2) = stats.ttest_rel(p20[a], p20[b])
    rows.append(dict(对比=f"{a} - {b}", C15差值=round(d1,4), C15显著性=s(q1), T20差值=round(d2,4), T20显著性=s(q2)))
out = pd.DataFrame(rows)
means = pd.DataFrame({"C15": p15.mean().round(4), "T20": p20.mean().round(4)}).reindex(["M","T","S","M+T","M+S","T+S","ALL"])
io.open(_os.path.join(_RES, "_sig_c15.txt"),"w",encoding="utf-8").write(
    "【两种数据集域内 AUC】\n" + means.to_string() + "\n\n【配对检验】\n" + out.to_string(index=False))
print("ok")
