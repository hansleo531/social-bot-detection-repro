# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""两种骨干的模态消融一致性图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

base = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))
ada = pd.read_csv(_os.path.join(_RES, "exp_ablation_adabot.csv"))
conds = ["M", "T", "S", "M+T", "M+S", "T+S", "ALL"]
sel = "跨时 C15→T20"

b = base[base["设定"] == sel].groupby("条件")["auc"].mean().reindex(conds)
a = ada[ada["设定"] == sel].groupby("条件")["AUC"].mean().reindex(conds)

fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
ax.plot([0.3, 0.8], [0.3, 0.8], ls="--", c="gray", lw=1, label="完全一致（y=x）")
ax.axhline(0.5, ls=":", c="lightgray", lw=1)
ax.axvline(0.5, ls=":", c="lightgray", lw=1)

colors = {"M": "#70AD47", "T": "#C00000", "S": "#ED7D31",
          "M+T": "#8FAADC", "M+S": "#4472C4", "T+S": "#F4B183", "ALL": "#1F3864"}
for c in conds:
    ax.scatter(b[c], a[c], s=110, color=colors[c], zorder=3, edgecolor="white", linewidth=1.2)
    ax.annotate(c, (b[c], a[c]), textcoords="offset points", xytext=(8, 6), fontsize=9.5)

ax.text(0.51, 0.472, "随机线", fontsize=7.5, color="gray")
ax.set_xlabel("自建骨干（ModNet）的跨时 AUC", fontsize=10)
ax.set_ylabel("AdaBot 骨干的跨时 AUC", fontsize=10)
ax.set_title("两种骨干下七个条件的跨时表现高度一致（最大偏差 0.053）", fontsize=11, fontweight="bold")
ax.set_xlim(0.35, 0.78); ax.set_ylim(0.35, 0.78)
ax.grid(alpha=0.3, ls=":"); ax.legend(fontsize=8.5, loc="upper left")

r = np.corrcoef(b.values, a.values)[0, 1]
ax.text(0.60, 0.42, f"Pearson r = {r:.3f}", fontsize=9.5, color="#1F3864", fontweight="bold")

plt.tight_layout()
out = _os.path.join(_RES, "exp_ablation_agree.png")
plt.savefig(out, bbox_inches="tight")
print("saved:", out)
print(f"r = {r:.4f}")
print(pd.DataFrame({"ModNet": b.round(4), "AdaBot": a.round(4),
                    "差值": (a - b).round(4)}).to_string())

