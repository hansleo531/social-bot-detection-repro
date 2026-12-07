# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""实验二结果：汇总表 + 图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))
conds = ["M", "T", "S", "M+T", "M+S", "T+S", "ALL"]

g = df.groupby(["条件", "设定"]).agg(
    ACC=("acc", "mean"), F1=("f1", "mean"), AUC=("auc", "mean"),
    AUC_std=("auc", "std"), ACC_std=("acc", "std")).round(4).reset_index()

ino = g[g["设定"] == "域内 T20"].set_index("条件").reindex(conds)
cro = g[g["设定"] == "跨时 C15→T20"].set_index("条件").reindex(conds)

print("条件        域内AUC      跨时AUC      降幅     域内F1   跨时F1")
for c in conds:
    print(f"{c:6s}  {ino.loc[c,'AUC']:.4f}±{ino.loc[c,'AUC_std']:.3f}  "
          f"{cro.loc[c,'AUC']:.4f}±{cro.loc[c,'AUC_std']:.3f}  "
          f"{ino.loc[c,'AUC']-cro.loc[c,'AUC']:+.4f}   "
          f"{ino.loc[c,'F1']:.3f}   {cro.loc[c,'F1']:.3f}")

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
x = np.arange(len(conds)); w = 0.38
ax = axes[0]
ax.bar(x - w / 2, ino["AUC"], w, yerr=ino["AUC_std"], capsize=3, label="域内（T20 内部）", color="#4472C4")
ax.bar(x + w / 2, cro["AUC"], w, yerr=cro["AUC_std"], capsize=3, label="跨时（2015→2020）", color="#C00000")
for xi, v in zip(x, ino["AUC"]):
    ax.text(xi - w / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
for xi, v in zip(x, cro["AUC"]):
    ax.text(xi + w / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
ax.axhline(0.5, ls="--", c="gray", lw=1)
ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=9)
ax.set_ylabel("AUC"); ax.set_ylim(0, 1.06)
ax.set_title("七个条件下的域内 vs 跨时性能（5 seed）", fontsize=11, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3, ls=":")

ax2 = axes[1]
drop = (ino["AUC"] - cro["AUC"]).values
cols = ["#70AD47" if d < 0.15 else ("#F4B183" if d < 0.3 else "#C00000") for d in drop]
ax2.barh(range(len(conds)), drop, color=cols)
ax2.set_yticks(range(len(conds))); ax2.set_yticklabels(conds, fontsize=9)
ax2.invert_yaxis()
for i, d in enumerate(drop):
    ax2.text(d + 0.008, i, f"{d:.3f}", va="center", fontsize=8)
ax2.set_xlabel("跨时相对域内的 AUC 降幅")
ax2.set_title("各条件的漂移敏感度\n（绿=稳定，红=崩溃）", fontsize=11, fontweight="bold")
ax2.set_xlim(0, 0.52); ax2.grid(axis="x", alpha=0.3, ls=":")

plt.tight_layout()
out = _os.path.join(_RES, "exp_ablation.png")
plt.savefig(out, dpi=200, bbox_inches="tight")
print("\nsaved:", out)
