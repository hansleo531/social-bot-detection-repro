# -*- coding: utf-8 -*-
import os
# 运行目录：默认当前目录（把本脚本放到 BotTrans 仓库根目录下运行）
# 也可用环境变量指定，例如（PowerShell）$env:BOTRANS_ROOT='..\BotTrans'
_ROOT = os.environ.get("BOTRANS_ROOT", ".")
import torch

for d in [0, 6, 3, 2]:
    p = os.path.join(_ROOT, "data", str(d), "processed", "data.pt")
    try:
        data, slices = torch.load(p, weights_only=False)
        y = data.y
        n = data.num_nodes
        e = data.num_edges
        feat = tuple(data.x.shape) if "x" in data else None
        print(f"domain {d}: nodes={n} edges={e} x={feat} pos={int(y.sum())} pos_ratio={float(y.float().mean()):.3f}")
        print("   keys:", list(data.keys()))
    except Exception as ex:
        print("domain", d, "ERR", type(ex).__name__, ex)
