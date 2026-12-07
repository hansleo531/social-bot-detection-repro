# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""AdaBot 四设定：配对检验 + 对比图"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ada = pd.read_csv(_os.path.join(_RES, "exp_adabot4.csv"))
mod = pd.read_csv(_os.path.join(_RES, "exp_models4.csv"))

SETS = ["主实验 C15→T20", "对照1 T20内部", "对照2 混合随机", "对照3 T20→C15"]
sg = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
lines = []

# 七模型最好
best7 = {}
for s in SETS:
    v = mod[mod["设定"] == s].groupby("模型")["AUC"].mean()
    best7[s] = (v.idxmax(), v.max())

lines.append("【AdaBot 四设定（AUC 均值±std）】")
piv = ada.pivot_table(index="seed", columns=["设定", "版本"], values="AUC")
for s in SETS:
    f = ada[(ada["设定"] == s) & (ada["版本"] == "full")]["AUC"]
    n = ada[(ada["设定"] == s) & (ada["版本"] == "noadapt")]["AUC"]
    d = (f.values - n.values).mean()
    _, p = stats.ttest_rel(f.values, n.values)
    lines.append(f"  {s:16s} full={f.mean():.4f}±{f.std():.3f}  "
                 f"noadapt={n.mean():.4f}±{n.std():.3f}  "
                 f"提升={d:+.4f} ({sg(p)})   七模型最好={best7[s][1]:.4f}({best7[s][0]})")

# 图
fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=200)
x = np.arange(len(SETS)); w = 0.26
full_v = [ada[(ada["设定"] == s) & (ada["版本"] == "full")]["AUC"].mean() for s in SETS]
full_e = [ada[(ada["设定"] == s) & (ada["版本"] == "full")]["AUC"].std() for s in SETS]
no_v = [ada[(ada["设定"] == s) & (ada["版本"] == "noadapt")]["AUC"].mean() for s in SETS]
no_e = [ada[(ada["设定"] == s) & (ada["版本"] == "noadapt")]["AUC"].std() for s in SETS]
b7_v = [best7[s][1] for s in SETS]

ax.bar(x - w, no_v, w, yerr=no_e, capsize=3, label="AdaBot 去适配", color="#BFBFBF")
ax.bar(x, full_v, w, yerr=full_e, capsize=3, label="AdaBot 完整版", color="#C00000")
ax.bar(x + w, b7_v, w, label="七模型最好（不用目标域数据）", color="#4472C4", alpha=0.9)
for xi, a, b, c in zip(x, no_v, full_v, b7_v):
    ax.text(xi - w, a + 0.02, f"{a:.2f}", ha="center", fontsize=7.5)
    ax.text(xi, b + 0.02, f"{b:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(xi + w, c + 0.02, f"{c:.2f}", ha="center", fontsize=7.5)

ax.axhline(0.5, ls="--", c="gray", lw=1)
ax.set_xticks(x); ax.set_xticklabels(["主实验\nC15→T20", "对照1\nT20内部", "对照2\n混合随机", "对照3\nT20→C15"], fontsize=9)
ax.set_ylabel("AUC"); ax.set_ylim(0, 1.12)
ax.set_title("AdaBot 在两版设定与四个对照下的表现", fontsize=11.5, fontweight="bold")
ax.legend(fontsize=8, ncol=3, loc="upper left")
ax.grid(axis="y", alpha=0.3, ls=":")

plt.tight_layout()
out = _os.path.join(_RES, "exp_adabot4.png")
plt.savefig(out, bbox_inches="tight")
lines.append("\nsaved: " + out)

io.open(_os.path.join(_RES, "_ada4.txt"),
        "w", encoding="utf-8").write("\n".join(lines))
print("ok")
