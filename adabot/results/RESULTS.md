# AdaBot 复现记录：com5 → com6

## 环境
- GPU: RTX 5060 Ti 8GB (sm_120), driver 610.62
- Python 3.10.11 + venv
- torch 2.8.0+cu128, torch_geometric 2.x, pyg-lib 0.6.0+pt28cu128, scikit-learn
- 数据: 仓库自带 `Pre_Data/T_22_com/`（未额外下载 TwiBot-22）

## 路径
复现时的目录布局如下（本仓库中的 `results/` 即当时的输出副本）：

```
<AdaBot 仓库根目录>\
├── Pre_Data\              # 官方数据（T_22_com 等）
├── AdaBot-cross-community.py
├── run_com5to6.py         # 由上一文件复制，仅改 --coms 与 --exp_all 默认值
├── full_run_com5to6.log   # 5 次重复完整日志（副本见本仓库 results/）
└── RESULTS.md
```

## 运行命令
```
# 在 AdaBot 仓库根目录下执行（与 Pre_Data/ 同级）
python -u run_com5to6.py --data_root_path .\Pre_Data\T_22_com/ \
    --iterations 5000 --exp_times 5 --test_report 500
```
（`run_com5to6.py` 由 `repo/AdaBot-cross-community.py` 复制，仅改两处：`--coms` 默认 `[[5,6]]`、`--exp_all` 默认 `False`）

## 结果（目标域 com6，test 792 用户 / train 5542 用户）

| 重复 | Accuracy | F1 |
|---|---|---|
| EXP0 | 74.37% | 0.6823 |
| EXP1 | 73.99% | 0.6645 |
| EXP2 | 74.24% | 0.6699 |
| EXP3 | 73.74% | 0.6719 |
| EXP4 | 74.12% | 0.6656 |
| **均值±标准差** | **74.09 ± 0.22** | **0.6708 ± 0.0064** |

## 与论文对比
论文表 5-4（AdaBot，B 组，5→6）：**74.8 ± 0.4**。
复现 74.09 ± 0.22，低 0.7 个百分点，标准差更小。属正常波动（脚本未固定随机种子，torch 版本亦与作者不同）。

## 耗时
- 每个 run（5000 iter）：约 3 分 40 秒
- 5 次重复合计：18.5 分钟
- 单 iter：约 0.044 秒

## 备注
- 新版 PyG 的 `NeighborLoader` 需要 `pyg-lib` 或 `torch-sparse`，否则报 `ImportError: requires either 'pyg-lib' or 'torch-sparse'`。
- `--data_root_path` 默认相对当前工作目录，脚本与 `Pre_Data` 不在同一层时要显式传。
- `RandomNodeSplit` 在 `exp_times` 循环外，5 次重复共用同一划分，std 只反映初始化/采样方差。
- 完整日志：`full_run_com5to6.log`
