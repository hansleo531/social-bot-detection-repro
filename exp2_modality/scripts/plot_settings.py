# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""四组设定下七条件的 AUC 对比（域内 inductive / 域内 transductive / 跨时）"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

conds = ["M", "T", "S", "M+T", "M+S", "T+S", "ALL"]
ind = pd.read_csv(_os.path.join(_RES, "exp_ablation_inductive.csv"))
tra = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))

c15 = ind[ind["数据集"] == "C_15"].groupby("条件")["AUC"].mean().reindex(conds)
t20i = ind[ind["数据集"] == "T_20"].groupby("条件")["AUC"].mean().reindex(conds)
t20t = tra[tra["设定"] == "域内 T20"].groupby("条件")["auc"].mean().reindex(conds)
cross = tra[tra["设定"] == "跨时 C15→T20"].groupby("条件")["auc"].mean().reindex(conds)

fig, ax = plt.subplots(figsize=(11.5, 4.9), dpi=200)
x = np.arange(len(conds)); w = 0.2
SERIES = [
    ("C15 域内（归纳）", c15, "#70AD47"),
    ("T20 域内（归纳）", t20i, "#4472C4"),
    ("T20 域内（传导）", t20t, "#8FAADC"),
    ("跨时 C15→T20", cross, "#C00000"),
]
for i, (lab, s, c) in enumerate(SERIES):
    off = (i - 1.5) * w
    ax.bar(x + off, s.values, w, label=lab, color=c, alpha=0.93)
    for xi, v in zip(x + off, s.values):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.8, rotation=90)

ax.axhline(0.5, ls="--", c="gray", lw=1)
ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=10)
ax.set_ylabel("AUC"); ax.set_ylim(0, 1.18)
ax.set_title("同一批模态条件在四种设定下的表现", fontsize=12, fontweight="bold")
ax.legend(fontsize=8.5, ncol=4, loc="upper center")
ax.grid(axis="y", alpha=0.3, ls=":")

plt.tight_layout()
out = _os.path.join(_RES, "exp_ablation_settings.png")
plt.savefig(out, bbox_inches="tight")
print("saved:", out)
print(pd.DataFrame({"C15归纳": c15, "T20归纳": t20i, "T20传导": t20t, "跨时": cross}).round(4).to_string())
