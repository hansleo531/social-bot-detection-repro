# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""七模型 × 四设定 的 AUC 总图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(_os.path.join(_RES, "exp_models4.csv"))
MODELS = ["LR", "XGBoost", "MLP", "GCN", "GAT", "SAGE", "RGCN"]
SETS = ["对照2 混合随机", "对照1 T20内部", "主实验 C15→T20", "对照3 T20→C15"]
LABELS = ["混合随机\n(去时间)", "T20 内部\n(同分布)", "C15→T20\n(正向跨时)", "T20→C15\n(反向跨时)"]
COLORS = ["#4472C4", "#8FAADC", "#C00000", "#F4B183"]

g = df.groupby(["模型", "设定"])["AUC"].agg(["mean", "std"]).reset_index()
piv = g.pivot(index="模型", columns="设定", values="mean").reindex(MODELS)
err = g.pivot(index="模型", columns="设定", values="std").reindex(MODELS)

fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
x = np.arange(len(MODELS)); w = 0.2
for i, (s, lab, c) in enumerate(zip(SETS, LABELS, COLORS)):
    off = (i - 1.5) * w
    ax.bar(x + off, piv[s], w, yerr=err[s], capsize=2, label=lab, color=c, alpha=0.93)
    for xi, v in zip(x + off, piv[s]):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.2, rotation=90)

ax.axhline(0.5, ls="--", c="gray", lw=1)
ax.text(6.55, 0.505, "随机", fontsize=8, color="gray")
ax.set_xticks(x); ax.set_xticklabels(MODELS, fontsize=10)
ax.set_ylabel("AUC"); ax.set_ylim(0, 1.12)
ax.set_title("七种模型在四组设定下的表现（5 个随机种子）", fontsize=12, fontweight="bold")
ax.legend(fontsize=8.5, ncol=4, loc="upper center")
ax.grid(axis="y", alpha=0.3, ls=":")

plt.tight_layout()
out = _os.path.join(_RES, "exp_models4.png")
plt.savefig(out, bbox_inches="tight")
print("saved:", out)
