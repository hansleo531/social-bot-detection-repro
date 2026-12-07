# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""inductive vs transductive 对比 + 配对检验"""
import io

import pandas as pd
from scipy import stats

ind = pd.read_csv(_os.path.join(_RES, "exp_ablation_inductive.csv"))
tra = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))
c15 = pd.read_csv(_os.path.join(_RES, "exp_ablation_c15.csv"))

ind["seed"] = ind.groupby(["数据集", "条件"]).cumcount()
tra["seed"] = tra.groupby(["条件", "设定"]).cumcount()
c15["seed"] = c15.groupby("条件").cumcount()

I15 = ind[ind["数据集"] == "C_15"].pivot_table(index="seed", columns="条件", values="AUC")
I20 = ind[ind["数据集"] == "T_20"].pivot_table(index="seed", columns="条件", values="AUC")
T20 = tra[tra["设定"] == "域内 T20"].pivot_table(index="seed", columns="条件", values="auc")
T15 = c15.pivot_table(index="seed", columns="条件", values="AUC")

order = ["M", "T", "S", "M+T", "M+S", "T+S", "ALL"]

# 1) inductive vs transductive
rows = []
for c in order:
    rows.append(dict(条件=c,
                     T20传导=T20[c].mean().round(4), T20归纳=I20[c].mean().round(4),
                     T20差=(I20[c].mean() - T20[c].mean()).round(4),
                     C15传导=T15[c].mean().round(4), C15归纳=I15[c].mean().round(4),
                     C15差=(I15[c].mean() - T15[c].mean()).round(4)))
cmp_df = pd.DataFrame(rows)

# 2) inductive 下的配对检验
s = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
PAIRS = [("M", "T"), ("M", "S"), ("T", "S"), ("M", "M+T"), ("M", "M+S"), ("M+T", "ALL"), ("M", "ALL")]
sig = []
for a, b in PAIRS:
    d1 = (I15[a] - I15[b]).mean(); _, q1 = stats.ttest_rel(I15[a], I15[b])
    d2 = (I20[a] - I20[b]).mean(); _, q2 = stats.ttest_rel(I20[a], I20[b])
    sig.append(dict(对比=f"{a} − {b}", C15差值=round(d1, 4), C15=s(q1),
                    T20差值=round(d2, 4), T20=s(q2)))
sig_df = pd.DataFrame(sig)

txt = ("【inductive vs transductive】\n" + cmp_df.to_string(index=False)
       + "\n\n【inductive 下的配对检验】\n" + sig_df.to_string(index=False))
io.open(_os.path.join(_RES, "_sig_ind.txt"),
        "w", encoding="utf-8").write(txt)
print("ok")
