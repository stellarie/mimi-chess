<div align="center">

# ♡ mimi-chess ♡

**輕量 6.13M 參數迴圈 Transformer 西洋棋引擎，內建神經引導 Alpha-Beta 搜尋與互動式網頁介面~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文

`stellarie/mimi-chess` (≧∀≦)

</div>

## 這是什麼？

`mimi-chess` 是一個開箱即用的 FastAPI 西洋棋伺服器，結合 6.13M 參數迴圈 Transformer 與瀏覽器棋盤介面。

- **神經引擎**：採用 `prelude -> core * R -> coda` 迴圈 Transformer 架構（`hidden=256`、`6` 層模組、`2048` 詞彙表），以 64 格 FEN 棋盤狀態編碼，零搜尋驗證集 top-1 走法準確率達 `36.61%`。
- **搜尋與介面**：內建神經引導迭代加深 Alpha-Beta 搜尋（深度 `0`–`10`），搭配純 `python-chess` 靜態搜尋、戰術安全網（一步將死、優勢/等價吃子與升變）、單步 FEN 策略快取及棋子位置表（PST）靜態評估。

開啟網頁即可與模型對弈，提供三款主題（`Cozy Cafe`、`Clean Modern`、`Pastel Imouto`）、方向走法與候選箭頭、自訂深度/迴圈次數/溫度、即時思考指示器，以及全寬可縮放拖曳的搜尋樹檢視器。

## 環境需求

- Python `>= 3.12`
- `torch >= 2.4.0`（來自 `https://download.pytorch.org/whl/cpu` 的純 CPU 版本）
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`

## 本機安裝與執行 ( •̀ ᴗ •́ )✧

### 1. 安裝純 CPU 版 PyTorch 與相依套件

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

此指令會安裝輕量的 CPU 版 PyTorch（約 200 MB），以及 FastAPI、Uvicorn 與 `python-chess`。

### 2. 啟動伺服器

```bash
uvicorn app:app --port 8000
```

終端機會印出 `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=6131200, step=30500)`，接著開啟 `http://localhost:8000` 即可對弈。

## 部署到 Railway (｀ω´)ゞ

此儲存庫已內建 `Dockerfile` 與 `railway.json`，可在 Railway 上直接連結 GitHub 一鍵部署。

1. 在 Railway 建立新專案，選擇 **Deploy from GitHub repo** 並選取 `stellarie/mimi-chess`。
2. Railway 會自動讀取 `railway.json`，以純 CPU 版 PyTorch 建置 `Dockerfile`，並將 Uvicorn 繫結至 `$PORT`。
3. Railway 會對 `/api/health` 進行健康檢查（逾時 `120s`，失敗最多重試 `5` 次）。

## API 端點

| 端點 | 說明 |
| :--- | :--- |
| `GET /` | 提供互動式西洋棋網頁用戶端（`static/index.html`）。 |
| `GET /api/health` | 回傳伺服器狀態、模型載入狀態、詞彙表大小與檢查點中繼資料。 |
| `POST /api/state` | 重播 UCI 走法清單，回傳目前 FEN、對局狀態、SAN 歷史與合法走法。 |
| `POST /api/move` | 以迴圈 Transformer 與可選 Alpha-Beta 搜尋評估盤面，回傳落子、`top_k`、`pv`、`eval_cp` 與 `tree`。 |

### 完整請求範例

請求：

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.3, "depth": 2, "beam": 3}'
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
| `PORT` | 環境變數 | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` 環境變數 | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` 環境變數 | `2` |
| `loops` | `POST /api/move` 請求主體（`1`–`12`） | `4` |
| `depth` | `POST /api/move` 請求主體（`0`–`10`） | `0` |
| `beam` | `POST /api/move` 請求主體（`1`–`8`） | `3` |
| `temp` | `POST /api/move` 請求主體（`0.0`–`2.0`） | `0.3` |

> (´ ˘ `) 若 `MIMI_MODEL_PATH` 找不到 `model.pt`，伺服器會自動降級為隨機合法走法的 `demo` 模式，不會當機。

## 授權條款

MIT © stellarie. Made with ♡ (≧∀≦)
