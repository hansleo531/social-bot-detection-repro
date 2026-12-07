# -*- coding: utf-8 -*-
# --- 路径配置（复现用）---------------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_RES = _os.path.abspath(_os.path.join(_HERE, "..", "results"))
# 数据目录：默认取仓库根目录下的 data/，也可用环境变量 BOT_DATA_ROOT 指定
_DATA = _os.environ.get("BOT_DATA_ROOT",
                        _os.path.abspath(_os.path.join(_HERE, "..", "..", "data")))
# ------------------------------------------------------------------------

"""域内条件下各模态差异的配对显著性检验"""
import io

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv(_os.path.join(_RES, "exp_ablation.csv"))
# 每个条件在每个设定下有 5 个 seed，但没有 seed 列；按出现顺序重建
df["seed"] = df.groupby(["条件", "设定"]).cumcount()

piv = df.pivot_table(index="seed", columns=["设定", "条件"], values="auc")


def paired(a, b, setting):
    x = piv[(setting, a)].values
    y = piv[(setting, b)].values
    d = x - y
    t, p = stats.ttest_rel(x, y)
    return d.mean(), t, p


rows = []
PAIRS = [
    ("M", "T"), ("M", "S"), ("T", "S"),
    ("M", "M+T"), ("T", "M+T"),
    ("M", "M+S"), ("T", "T+S"),
    ("M+T", "ALL"), ("T", "ALL"), ("M", "ALL"),
]
for setting in ["域内 T20", "跨时 C15→T20"]:
    for a, b in PAIRS:
        d, t, p = paired(a, b, setting)
        star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
        rows.append(dict(设定=setting, 对比=f"{a} − {b}", 差值=round(d, 4),
                         t=round(t, 2), p=round(p, 4), 显著性=star))

out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)
txt = out.to_string(index=False)

# 域内排序
means = {c: piv[("域内 T20", c)].mean() for c in ["M", "T", "S", "M+T", "M+S", "T+S", "ALL"]}
rank = "\n".join(f"  {k:5s} {v:.4f}" for k, v in sorted(means.items(), key=lambda x: -x[1]))

io.open(_os.path.join(_RES, "_sig.txt"),
        "w", encoding="utf-8").write("【域内排序】\n" + rank + "\n\n【配对检验】\n" + txt)
print("ok")
