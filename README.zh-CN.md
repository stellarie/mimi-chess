<div align="center">

# ♡ mimi-chess ♡

**轻量 6.13M 参数循环 Transformer 国际象棋引擎，内置神经引导 Alpha-Beta 搜索与交互式网页界面~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md)

`stellarie/mimi-chess` (≧∀≦)

</div>

## 这是什么？

`mimi-chess` 是一个开箱即用的 FastAPI 国际象棋服务器，由 6.13M 参数循环 Transformer 与浏览器棋盘界面组成。

- **神经引擎**：采用 `prelude -> core * R -> coda` 循环 Transformer 结构（`hidden=256`、`6` 层模块、`2048` 词表），基于 64 格 FEN 棋盘状态编码，零搜索验证集 top-1 走法准确率达 `36.61%`。
- **搜索与界面**：内置神经引导迭代加深 Alpha-Beta 搜索（深度 `0`–`10`），结合纯 `python-chess` 静态搜索、战术安全网（一步杀、吃子不亏与升变）、单步 FEN 策略缓存及子力位置表（PST）静态评估。

打开网页即可与模型对弈，支持三套主题（`Cozy Cafe`、`Clean Modern`、`Pastel Imouto`）、方向走法与候选箭头、自定义深度/循环次数/温度、实时思考指示器，以及全宽可缩放拖拽的搜索树视图。

## 环境要求

- Python `>= 3.12`
- `torch >= 2.4.0`（来自 `https://download.pytorch.org/whl/cpu` 的纯 CPU 版本）
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`

## 本地安装与运行 ( •̀ ᴗ •́ )✧

### 1. 安装纯 CPU 版 PyTorch 与依赖

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

该命令会安装轻量的 CPU 版 PyTorch（约 200 MB），以及 FastAPI、Uvicorn 和 `python-chess`。

### 2. 启动服务器

```bash
uvicorn app:app --port 8000
```

终端会输出 `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=6131200, step=30500)`，随后访问 `http://localhost:8000` 即可开始对弈。

## 部署到 Railway (｀ω´)ゞ

仓库已内置 `Dockerfile` 与 `railway.json`，支持在 Railway 上通过 GitHub 一键部署。

1. 在 Railway 新建项目，选择 **Deploy from GitHub repo** 并关联 `stellarie/mimi-chess`。
2. Railway 会自动识别 `railway.json`，使用纯 CPU 版 PyTorch 构建 `Dockerfile`，并将 Uvicorn 绑定到 `$PORT`。
3. Railway 通过 `/api/health` 执行健康检查（超时 `120s`，失败最多重试 `5` 次）。

## API 接口

| 接口 | 说明 |
| :--- | :--- |
| `GET /` | 返回交互式国际象棋网页客户端（`static/index.html`）。 |
| `GET /api/health` | 返回服务器状态、模型加载情况、词表大小及检查点元数据。 |
| `POST /api/state` | 重放 UCI 走法列表，返回当前 FEN、对局状态、SAN 历史与合法走法。 |
| `POST /api/move` | 调用循环 Transformer 与可选 Alpha-Beta 搜索评估局面，返回落子、`top_k`、`pv`、`eval_cp` 与 `tree`。 |

### 完整请求示例

请求：

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.3, "depth": 2, "beam": 3}'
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
| `PORT` | 环境变量 | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` 环境变量 | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` 环境变量 | `2` |
| `loops` | `POST /api/move` 请求体（`1`–`12`） | `4` |
| `depth` | `POST /api/move` 请求体（`0`–`10`） | `0` |
| `beam` | `POST /api/move` 请求体（`1`–`8`） | `3` |
| `temp` | `POST /api/move` 请求体（`0.0`–`2.0`） | `0.3` |

> (´ ˘ `) 如果 `MIMI_MODEL_PATH` 处未找到 `model.pt`，服务器会自动回退到随机合法走法的 `demo` 模式，不会崩溃。

## 许可证

MIT © stellarie. Made with ♡ (≧∀≦)
