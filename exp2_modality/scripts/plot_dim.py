# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""维度对照图：文本 PCA 降维后，跨时性能是否回升"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(_os.path.join(_RES, "exp_dim.csv"))
g = df.groupby(["模态", "维度", "设定"])["AUC"].agg(["mean", "std"]).reset_index()

pca = g[g["模态"] == "text-PCA"]
dims = sorted(pca["维度"].unique())
ino = [pca[(pca["维度"] == d) & (pca["设定"] == "域内 T20")]["mean"].values[0] for d in dims]
ino_s = [pca[(pca["维度"] == d) & (pca["设定"] == "域内 T20")]["std"].values[0] for d in dims]
cro = [pca[(pca["维度"] == d) & (pca["设定"] == "跨时 C15→T20")]["mean"].values[0] for d in dims]
cro_s = [pca[(pca["维度"] == d) & (pca["设定"] == "跨时 C15→T20")]["std"].values[0] for d in dims]

meta_in = g[(g["模态"] == "meta(6维)") & (g["设定"] == "域内 T20")]["mean"].values[0]
meta_cr = g[(g["模态"] == "meta(6维)") & (g["设定"] == "跨时 C15→T20")]["mean"].values[0]

fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
ax.plot(dims, ino, "o-", color="#4472C4", lw=2, ms=6, label="文本 · 域内（T20 内部）")
ax.fill_between(dims, np.array(ino) - np.array(ino_s), np.array(ino) + np.array(ino_s), color="#4472C4", alpha=0.15)
ax.plot(dims, cro, "s-", color="#C00000", lw=2, ms=6, label="文本 · 跨时（2015→2020）")
ax.fill_between(dims, np.array(cro) - np.array(cro_s), np.array(cro) + np.array(cro_s), color="#C00000", alpha=0.15)

ax.axhline(meta_in, ls="--", lw=1.4, color="#70AD47")
ax.axhline(meta_cr, ls="-.", lw=1.4, color="#548235")
ax.text(250, meta_in + 0.015, f"元数据 域内 {meta_in:.3f}", fontsize=8, color="#548235")
ax.text(250, meta_cr - 0.035, f"元数据 跨时 {meta_cr:.3f}", fontsize=8, color="#548235")
ax.axhline(0.5, ls=":", lw=1, color="gray")
ax.text(6.5, 0.505, "随机", fontsize=7.5, color="gray")

ax.set_xscale("log", base=2)
ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims])
ax.set_xlabel("文本维度（PCA，在源域上拟合）")
ax.set_ylabel("AUC")
ax.set_ylim(0.3, 1.0)
ax.set_title("文本降维后跨时性能几乎不变——失效不是过拟合造成的", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5, loc="center right")
ax.grid(alpha=0.3, ls=":")

plt.tight_layout()
out = _os.path.join(_RES, "exp_dim.png")
plt.savefig(out, bbox_inches="tight")
print("saved:", out)
