# 数据目录说明

本目录用于放置实验所需的预处理数据。**数据不随仓库分发**（体积与版权原因）。

## 需要什么

实验一与实验二都只用到 **AdaBot 官方仓库的 `Pre_Data`** 中的两个子目录：

| 目录 | 来源 | 规模 |
|---|---|---|
| `C_15/` | Cresci-2015（2015 年） | 5,301 节点 / 14,220 边 |
| `T_20/` | TwiBot-20（2020 年） | 11,826 节点 / 16,908 边 |

## 怎么获取

```bash
git clone https://github.com/Bryson-Arrot/AdaBot.git
```

克隆后把 `AdaBot/Pre_Data/` 整个复制到本目录：

```
social-bot-detection-repro/
└── data/
    ├── C_15/
    └── T_20/
```

也可以只复制这两个子目录，体积更小。

## 每个目录里有什么

| 文件 | 形状 | 说明 |
|---|---|---|
| `meta.pt` | (N, 6) float32 | 元数据：粉丝数、关注数、推文数、列表数、账号年龄、名字长度 |
| `text.pt` | (N, 768) float32 | RoBERTa 句向量（用户描述 + 推文） |
| `label.pt` | (N,) int64 | 0 = 人类，1 = 机器人 |
| `egde_index.pt` | (2, E) int64 | 关注边（文件名是原作者拼写，`egde` 不是笔误） |
| `egde_type.pt` | (E,) int64 | 边类型，取值 {0, 1} |
| `train_mask.pt` / `test_mask.pt` | (N,) bool | **仅 T_20 有** |

核对：`C_15` 应有 5 个文件，`T_20` 应有 7 个（多两个 mask）。

## 如果数据放在别处

不用改代码，设置环境变量即可：

```powershell
# Windows PowerShell
$env:BOT_DATA_ROOT = "D:\your\path\Pre_Data"
```

```bash
# Linux / macOS
export BOT_DATA_ROOT=/path/to/Pre_Data
```

脚本默认按「仓库根目录/data/」查找，环境变量优先。
