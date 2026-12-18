<div align="center">

# ♡ mimi-chess ♡

**轻量循环 Transformer + 2890+ Elo 位棋盘 SWAR NNUE 国际象棋引擎，内置 Stockfish 对弈竞技场与交互式网页界面~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`stellarie/mimi-chess` (≧∀≦)

</div>

## 这是什么？

`mimi-chess` 是一个开箱即用的 FastAPI 国际象棋服务器，结合了可扩展循环 Transformer、纯 Python 位棋盘 NNUE 引擎与浏览器棋盘界面。

- **神经与 NNUE 引擎**：`6.13M` 参数基础循环 Transformer（`hidden=256`、`6` 层、`2048` 词表）搭配 `7` 个 LoRA 技能专家（总计 `8.14M` 参数、`top_k=2` 路由、零搜索验证集 top-1 准确率 `42.58%`）用于深度 `0`–`5`；深度 `>= 6` 时切换为纯 Python 64 位位棋盘 SWAR NNUE 引擎（`mimi_nnue.bin`，`MKB1` 16 王格桶 `H=128`，Challenge 模式约 2890 Elo）。
- **对弈界面与 Stockfish 竞技场**：支持 `You vs Mimi`（`Casual ~1150`、`Smart ~1550`、`Deep Think ~1950`、`Challenge ~2890` 与 `Custom`）以及 `Mimi vs Stockfish` 观战模式（`1350`–`3000` / `Max` Elo，支持本地 UCI Stockfish 或浏览器 `stockfish.js`）。

打开网页即可查看实时流式思考箭头、可折叠的 `Under the Hood` 面板（激活专家、主变着法、遥测数据与可缩放搜索树）以及对局控制项。

属于 [little-stack](https://github.com/stellarie/little-stack) 系列；基础循环 Transformer 的训练位于 [little-infer](https://github.com/stellarie/little-infer)。

## 环境要求

- Python `>= 3.12`
- `torch >= 2.4.0`（来自 `https://download.pytorch.org/whl/cpu` 的纯 CPU 版本）
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`
- 可选：本地 `stockfish` 可执行文件（通过 `STOCKFISH_PATH` 或 `PATH` 提供）用于服务端竞技场；未配置时客户端会自动回退至浏览器 `stockfish.js`。

## 本地安装与运行 ( •̀ ᴗ •́ )✧

### 1. 安装纯 CPU 版 PyTorch 与依赖

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

该命令会安装纯 CPU 版 PyTorch，以及 FastAPI、Uvicorn 和 `python-chess`。

### 2. 启动服务器

```bash
uvicorn app:app --port 8000
```

终端会输出 `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=8138240, step=30500)`，随后访问 `http://localhost:8000` 即可开始对弈。

## 部署到 Railway (｀ω´)ゞ

仓库已内置 `Dockerfile` 与 `railway.json`，支持在 Railway 上通过 GitHub 一键部署。

1. 在 Railway 新建项目，选择 **Deploy from GitHub repo** 并关联 `stellarie/mimi-chess`。
2. Railway 会读取 `railway.json`，使用纯 CPU 版 PyTorch 构建 `Dockerfile`，并将 Uvicorn 绑定到 `$PORT`。
3. Railway 通过 `/api/health` 执行健康检查（超时 `120s`，失败最多重试 `5` 次）。

## API 接口

| 接口 | 说明 |
| :--- | :--- |
| `GET /` | 返回交互式国际象棋网页客户端（`static/index.html`）。 |
| `GET /api/health` | 返回服务器状态、检查点与技能专家元数据、词表大小及 `stockfish_available`。 |
| `POST /api/state` | 重放 UCI 走法列表，返回当前 FEN、对局状态、SAN 历史与合法走法。 |
| `POST /api/move` | 评估局面（`depth 1–5` 使用神经 Alpha-Beta，`depth >= 6` 使用位棋盘 SWAR NNUE），返回落子、`top_k`、`pv`、`eval_cp`、`active_experts` 与 `tree`。 |
| `POST /api/move/stream` | 在搜索期间以服务器推送事件（SSE）实时流式发送 `progress`、`done` 与 `error`。 |
| `POST /api/stockfish/move` | 调用本地 Stockfish 走棋（`elo` `1320`–`3190` 或 `max_strength`，`time_ms` `50`–`2000`），供 `Mimi vs Stockfish` 竞技场使用。 |

### 完整请求示例

请求：

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.15, "depth": 2, "beam": 3}'
```

响应结构：

```json
{
  "uci": "c7c5",
  "san": "c5",
  "turn": "white",
  "status": "ongoing",
  "loops": 4,
  "depth": 2,
  "nodes": 18,
  "pv": ["c5", "Nf3"],
  "eval_cp": 0.0,
  "mode": "model",
  "active_experts": [
    {"expert_id": 0, "name": "gen1_skill0", "gate": 0.61}
  ],
  "top_k": [
    {"uci": "c7c5", "san": "c5", "prob": 0.52},
    {"uci": "e7e5", "san": "e5", "prob": 0.31},
    {"uci": "e7e6", "san": "e6", "prob": 0.11}
  ]
}
```

## 配置项

| 配置 | 位置 | 默认值 |
| :--- | :--- | :--- |
| `MIMI_MODEL_PATH` | 环境变量 | `model.pt` |
| `MIMI_NNUE_PATH` | 环境变量 | `mimi_nnue.bin` |
| `MIMI_DISABLE_NNUE` | 环境变量（设为 `1` 回退至传统静态评估） | 未设置 |
| `MIMI_CHALLENGE_SOFT_TIME_S` | 环境变量（Challenge 软时间预算，秒） | `3.5` |
| `MIMI_CHALLENGE_HARD_TIME_S` | 环境变量（Challenge 硬时间预算，秒） | `5.5` |
| `STOCKFISH_PATH` | 环境变量（本地 Stockfish 可执行文件路径） | 自动从 `PATH` 检测 |
| `PORT` | 环境变量 | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` 环境变量 | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` 环境变量 | `2` |
| `loops` | `POST /api/move` 与 `/api/move/stream`（`1`–`12`） | `4` |
| `depth` | `POST /api/move` 与 `/api/move/stream`（`0`–`10`；`>= 6` 启用位棋盘 NNUE） | `0` |
| `beam` | `POST /api/move` 与 `/api/move/stream`（`1`–`8`） | `3` |
| `temp` | `POST /api/move` 与 `/api/move/stream`（`0.0`–`2.0`） | `0.3` |

> (´ ˘ `) 如果 `MIMI_MODEL_PATH` 处未找到 `model.pt`，服务器会自动回退到随机合法走法的 `demo` 模式，不会崩溃。

## 开发与测试

安装依赖与 `pytest` 后运行测试套件：

```bash
pytest -q
```

该命令会运行 `tests/` 中的单元与接口测试，覆盖位棋盘搜索、SWAR NNUE 评估、可扩展技能专家及 Stockfish 竞技场接口。

## 许可证

MIT © stellarie. Made with ♡ (≧∀≦)
