<div align="center">

# ♡ mimi-chess ♡

**A tiny Looped Transformer + 2890+ Elo bitboard SWAR NNUE chess engine with a Stockfish arena and cozy web UI~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`stellarie/mimi-chess` (≧∀≦)

</div>

## What is this?

`mimi-chess` is a self-contained FastAPI chess server pairing a growing Looped Transformer, a pure-Python bitboard NNUE engine, and a browser UI.

- **Neural & NNUE engines**: A `6.13M`-parameter Looped Transformer (`hidden=256`, `6` layers, `2048`-token vocabulary) plus `7` LoRA skill experts (`8.14M` total, `top_k=2`, `42.58%` zero-search top-1 accuracy) for depths `0`–`5`, and a pure-Python 64-bit bitboard SWAR NNUE engine (`mimi_nnue.bin`, `MKB1` 16-king-bucket `H=128`, ~2890 Elo) for `depth >= 6`.
- **Play UI & Stockfish arena**: Play `You vs Mimi` (`Casual ~1150`, `Smart ~1550`, `Deep Think ~1950`, `Challenge ~2890`, or `Custom`) or watch `Mimi vs Stockfish` (`1350`–`3000` / `Max` Elo, via native UCI or browser `stockfish.js`).

Open the page for live streamed thinking arrows, a collapsible `Under the Hood` drawer (active skill experts, PV, telemetry, zoomable Search Tree), and match controls.

Part of [little-stack](https://github.com/stellarie/little-stack); the base Looped Transformer trains in [little-infer](https://github.com/stellarie/little-infer).

## Requirements

- Python `>= 3.12`
- `torch >= 2.4.0` (CPU-only wheel from `https://download.pytorch.org/whl/cpu`)
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`
- Optional: native `stockfish` binary (`STOCKFISH_PATH` or `PATH`) for server-side arena games; the UI falls back to browser `stockfish.js` when absent.

## Install & Run Locally ( •̀ ᴗ •́ )✧

### 1. Install CPU-only PyTorch and dependencies

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

This installs the CPU build of PyTorch alongside FastAPI, Uvicorn, and `python-chess`.

### 2. Start the server

```bash
uvicorn app:app --port 8000
```

You will see `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=8138240, step=30500)` in the terminal, and the board opens at `http://localhost:8000`.

## Deploy on Railway (｀ω´)ゞ

This repository ships with `Dockerfile` and `railway.json` preconfigured for GitHub deploys on Railway.

1. Create a Railway project and select **Deploy from GitHub repo** for `stellarie/mimi-chess`.
2. Railway reads `railway.json`, builds `Dockerfile` with CPU-only PyTorch, and binds Uvicorn to `$PORT`.
3. Railway checks `/api/health` for readiness (timeout `120s`, up to `5` retries on failure).

## API

| Endpoint | What it does |
| :--- | :--- |
| `GET /` | Serves the interactive chess UI (`static/index.html`). |
| `GET /api/health` | Returns server status, checkpoint and skill-expert metadata, vocabulary size, and `stockfish_available`. |
| `POST /api/state` | Replays a UCI move list and returns FEN, game status, SAN history, and legal moves. |
| `POST /api/move` | Evaluates the position (neural Alpha-Beta for `depth 1–5`, bitboard SWAR NNUE for `depth >= 6`) and returns the chosen move, `top_k`, `pv`, `eval_cp`, `active_experts`, and `tree`. |
| `POST /api/move/stream` | Streams live `progress`, `done`, and `error` Server-Sent Events (SSE) while searching. |
| `POST /api/stockfish/move` | Plays a native Stockfish move (`elo` `1320`–`3190` or `max_strength`, `time_ms` `50`–`2000`) for `Mimi vs Stockfish` arena mode. |

### Worked round trip

Request:

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.15, "depth": 2, "beam": 3}'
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

## Configuration

| Setting | Where | Default |
| :--- | :--- | :--- |
| `MIMI_MODEL_PATH` | Environment variable | `model.pt` |
| `MIMI_NNUE_PATH` | Environment variable | `mimi_nnue.bin` |
| `MIMI_DISABLE_NNUE` | Environment variable (`1` falls back to classical eval) | unset |
| `MIMI_CHALLENGE_SOFT_TIME_S` | Environment variable (Challenge soft time budget, seconds) | `3.5` |
| `MIMI_CHALLENGE_HARD_TIME_S` | Environment variable (Challenge hard time budget, seconds) | `5.5` |
| `STOCKFISH_PATH` | Environment variable (native Stockfish binary) | auto-detected on `PATH` |
| `PORT` | Environment variable | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` env | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` env | `2` |
| `loops` | `POST /api/move` & `/api/move/stream` (`1`–`12`) | `4` |
| `depth` | `POST /api/move` & `/api/move/stream` (`0`–`10`; `>= 6` uses bitboard NNUE) | `0` |
| `beam` | `POST /api/move` & `/api/move/stream` (`1`–`8`) | `3` |
| `temp` | `POST /api/move` & `/api/move/stream` (`0.0`–`2.0`) | `0.3` |

> (´ ˘ `) If `model.pt` is missing at `MIMI_MODEL_PATH`, the server falls back to random-legal-move `demo` mode instead of crashing.

## Develop

Run the test suite after installing dependencies and `pytest`:

```bash
pytest -q
```

This runs the unit and API tests in `tests/` covering the bitboard searcher, SWAR NNUE evaluator, growing skill experts, and Stockfish arena endpoints.

## License

MIT © stellarie. Made with ♡ (≧∀≦)
