<div align="center">

# ♡ mimi-chess ♡

**輕量迴圈 Transformer + 2890+ Elo 位元棋盤 SWAR NNUE 西洋棋引擎，內建 Stockfish 對弈競技場與互動式網頁介面~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`stellarie/mimi-chess` (≧∀≦)

</div>

## 這是什麼？

`mimi-chess` 是一個開箱即用的 FastAPI 西洋棋伺服器，結合了可擴展迴圈 Transformer、純 Python 位元棋盤 NNUE 引擎與瀏覽器棋盤介面。

- **神經與 NNUE 引擎**：`6.13M` 參數基礎迴圈 Transformer（`hidden=256`、`6` 層、`2048` 詞彙表）搭配 `7` 個 LoRA 技能專家（共 `8.14M` 參數、`top_k=2` 路由、零搜尋驗證集 top-1 準確率 `42.58%`）負責深度 `0`–`5`；深度 `>= 6` 時切換為純 Python 64 位元位元棋盤 SWAR NNUE 引擎（`mimi_nnue.bin`，`MKB1` 16 王格桶 `H=128`，Challenge 模式約 2890 Elo）。
- **對弈介面與 Stockfish 競技場**：支援 `You vs Mimi`（`Casual ~1150`、`Smart ~1550`、`Deep Think ~1950`、`Challenge ~2890` 與 `Custom`）以及 `Mimi vs Stockfish` 觀戰模式（`1350`–`3000` / `Max` Elo，支援本機 UCI Stockfish 或瀏覽器 `stockfish.js`）。

開啟網頁即可檢視即時串流思考箭頭、可摺疊的 `Under the Hood` 面板（啟用中的技能專家、主變著法、遙測數據與可縮放搜尋樹）以及對局控制項。

屬於 [little-stack](https://github.com/stellarie/little-stack) 系列；基礎迴圈 Transformer 的訓練位於 [little-infer](https://github.com/stellarie/little-infer)。

## 環境需求

- Python `>= 3.12`
- `torch >= 2.4.0`（來自 `https://download.pytorch.org/whl/cpu` 的純 CPU 版本）
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`
- 選用：本機 `stockfish` 執行檔（透過 `STOCKFISH_PATH` 或 `PATH` 指定）供伺服器端競技場使用；未設定時用戶端會自動降級至瀏覽器 `stockfish.js`。

## 本機安裝與執行 ( •̀ ᴗ •́ )✧

### 1. 安裝純 CPU 版 PyTorch 與相依套件

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

此指令會安裝純 CPU 版 PyTorch，以及 FastAPI、Uvicorn 與 `python-chess`。

### 2. 啟動伺服器

```bash
uvicorn app:app --port 8000
```

終端機會印出 `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=8138240, step=30500)`，接著開啟 `http://localhost:8000` 即可對弈。

## 部署到 Railway (｀ω´)ゞ

此儲存庫已內建 `Dockerfile` 與 `railway.json`，可在 Railway 上直接連結 GitHub 一鍵部署。

1. 在 Railway 建立專案，選擇 **Deploy from GitHub repo** 並選取 `stellarie/mimi-chess`。
2. Railway 會讀取 `railway.json`，以純 CPU 版 PyTorch 建置 `Dockerfile`，並將 Uvicorn 繫結至 `$PORT`。
3. Railway 會對 `/api/health` 進行健康檢查（逾時 `120s`，失敗最多重試 `5` 次）。

## API 端點

| 端點 | 說明 |
| :--- | :--- |
| `GET /` | 提供互動式西洋棋網頁用戶端（`static/index.html`）。 |
| `GET /api/health` | 回傳伺服器狀態、檢查點與技能專家資訊、詞彙表大小及 `stockfish_available`。 |
| `POST /api/state` | 重播 UCI 走法清單，回傳目前 FEN、對局狀態、SAN 歷史與合法走法。 |
| `POST /api/move` | 評估盤面（`depth 1–5` 使用神經 Alpha-Beta，`depth >= 6` 使用位元棋盤 SWAR NNUE），回傳落子、`top_k`、`pv`、`eval_cp`、`active_experts` 與 `tree`。 |
| `POST /api/move/stream` | 在搜尋期間透過伺服器推送事件（SSE）即時串流傳送 `progress`、`done` 與 `error`。 |
| `POST /api/stockfish/move` | 呼叫本機 Stockfish 走棋（`elo` `1320`–`3190` 或 `max_strength`，`time_ms` `50`–`2000`），供 `Mimi vs Stockfish` 競技場使用。 |

### 完整請求範例

請求：

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.15, "depth": 2, "beam": 3}'
```

回應結構：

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

## 設定項目

| 設定 | 位置 | 預設值 |
| :--- | :--- | :--- |
| `MIMI_MODEL_PATH` | 環境變數 | `model.pt` |
| `MIMI_NNUE_PATH` | 環境變數 | `mimi_nnue.bin` |
| `MIMI_DISABLE_NNUE` | 環境變數（設為 `1` 降級至傳統靜態評估） | 未設定 |
| `MIMI_CHALLENGE_SOFT_TIME_S` | 環境變數（Challenge 軟時間預算，秒） | `3.5` |
| `MIMI_CHALLENGE_HARD_TIME_S` | 環境變數（Challenge 硬時間預算，秒） | `5.5` |
| `STOCKFISH_PATH` | 環境變數（本機 Stockfish 執行檔路徑） | 自動從 `PATH` 偵測 |
| `PORT` | 環境變數 | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` 環境變數 | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` 環境變數 | `2` |
| `loops` | `POST /api/move` 與 `/api/move/stream`（`1`–`12`） | `4` |
| `depth` | `POST /api/move` 與 `/api/move/stream`（`0`–`10`；`>= 6` 啟用位元棋盤 NNUE） | `0` |
| `beam` | `POST /api/move` 與 `/api/move/stream`（`1`–`8`） | `3` |
| `temp` | `POST /api/move` 與 `/api/move/stream`（`0.0`–`2.0`） | `0.3` |

> (´ ˘ `) 若 `MIMI_MODEL_PATH` 找不到 `model.pt`，伺服器會自動降級為隨機合法走法的 `demo` 模式，不會當機。

## 開發與測試

安裝相依套件與 `pytest` 後執行測試套件：

```bash
pytest -q
```

此指令會執行 `tests/` 中的單元與端點測試，涵蓋位元棋盤搜尋、SWAR NNUE 評估、可擴展技能專家與 Stockfish 競技場端點。

## 授權條款

MIT © stellarie. Made with ♡ (≧∀≦)
