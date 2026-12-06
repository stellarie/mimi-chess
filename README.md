<div align="center">

# ♡ mimi-chess ♡

**A tiny 6.13M-parameter Looped Transformer chess bot with neural Alpha-Beta search and a cozy web UI~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

`stellarie/mimi-chess` (≧∀≦)

</div>

## What is this?

`mimi-chess` is a self-contained FastAPI chess server powered by a 6.13M-parameter Looped Transformer and a browser board UI.

- **Neural engine**: A `prelude -> core * R -> coda` Looped Transformer (`hidden=256`, `6` blocks, `2048`-token chess vocabulary) conditioned on 64-square FEN board states, reaching `36.61%` zero-search top-1 validation move accuracy.
- **Search & UI**: Neural-guided iterative-deepening Alpha-Beta search (depth `0`–`10`) with pure `python-chess` quiescence search, a tactical safety net (mates-in-1, winning/equal captures, promotions), per-move FEN policy cache, and piece-square table (PST) static evaluation.

Open the page to play against the bot with three themes (`Cozy Cafe`, `Clean Modern`, `Pastel Imouto`), directional move and candidate arrows, custom depth/loop/temperature controls, a live thinking indicator, and a full-width zoomable, pannable Search Tree.

## Requirements

- Python `>= 3.12`
- `torch >= 2.4.0` (CPU-only wheel from `https://download.pytorch.org/whl/cpu`)
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`

## Install & Run Locally ( •̀ ᴗ •́ )✧

### 1. Install CPU-only PyTorch and dependencies

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

This installs the lightweight CPU build of PyTorch (~200 MB) alongside FastAPI, Uvicorn, and `python-chess`.

### 2. Start the server

```bash
uvicorn app:app --port 8000
```

You will see `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=6131200, step=30500)` in the terminal, and the board is live at `http://localhost:8000`.

## Deploy on Railway (｀ω´)ゞ

This repository ships with `Dockerfile` and `railway.json` preconfigured for one-click GitHub deploys on Railway.

1. Create a new Railway project and select **Deploy from GitHub repo** for `stellarie/mimi-chess`.
2. Railway detects `railway.json`, builds `Dockerfile` with CPU-only PyTorch, and binds Uvicorn to `$PORT`.
3. Railway verifies readiness against `/api/health` (timeout `120s`, up to `5` retries on failure).

## API

| Endpoint | What it does |
| :--- | :--- |
| `GET /` | Serves the interactive chess UI (`static/index.html`). |
| `GET /api/health` | Returns server status, model load state, vocabulary size, and checkpoint metadata. |
| `POST /api/state` | Replays a UCI move list and returns FEN, game status, SAN history, and legal moves. |
| `POST /api/move` | Evaluates the position with the Looped Transformer and optional Alpha-Beta search, returning the chosen move, `top_k`, `pv`, `eval_cp`, and `tree`. |

### Worked round trip

Request:

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.3, "depth": 2, "beam": 3}'
```

Response shape:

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

## Configuration

| Setting | Where | Default |
| :--- | :--- | :--- |
| `MIMI_MODEL_PATH` | Environment variable | `model.pt` |
| `PORT` | Environment variable | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` env | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` env | `2` |
| `loops` | `POST /api/move` body (`1`–`12`) | `4` |
| `depth` | `POST /api/move` body (`0`–`10`) | `0` |
| `beam` | `POST /api/move` body (`1`–`8`) | `3` |
| `temp` | `POST /api/move` body (`0.0`–`2.0`) | `0.3` |

> (´ ˘ `) If `model.pt` is missing at `MIMI_MODEL_PATH`, the server falls back to random-legal-move `demo` mode instead of crashing.

## License

MIT © stellarie. Made with ♡ (≧∀≦)
