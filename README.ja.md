<div align="center">

# ♡ mimi-chess ♡

**Stockfish アリーナと心地よい Web UI を備えた、超軽量 Looped Transformer + 2890+ Elo ビットボード SWAR NNUE チェスエンジン~**

[English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 日本語

`stellarie/mimi-chess` (≧∀≦)

</div>

## これは何？

`mimi-chess` は、拡張可能な Looped Transformer、純 Python 製ビットボード NNUE エンジン、そしてブラウザ UI を組み合わせた自己完結型の FastAPI チェスサーバーです。

- **ニューラル & NNUE エンジン**: 探索深さ `0`–`5` には `6.13M` パラメータの Looped Transformer（`hidden=256`、`6` 層、`2048` トークン語彙）と `7` 個の LoRA スキルエキスパート（合計 `8.14M`、`top_k=2`、ゼロ探索 top-1 精度 `42.58%`）を、`depth >= 6` には純 Python 製 64 ビット・ビットボード SWAR NNUE エンジン（`mimi_nnue.bin`、`MKB1` 16 キングバケット `H=128`、約 2890 Elo）を使用します。
- **対局 UI & Stockfish アリーナ**: `You vs Mimi`（`Casual ~1150`、`Smart ~1550`、`Deep Think ~1950`、`Challenge ~2890`、`Custom`）で対局できるほか、`Mimi vs Stockfish`（`1350`–`3000` / `Max` Elo、ネイティブ UCI またはブラウザ版 `stockfish.js` 経由）を観戦できます。

ページを開くと、リアルタイムにストリーミングされる思考矢印、折りたたみ式の `Under the Hood` ドロワー（アクティブなスキルエキスパート、PV、テレメトリ、ズーム可能な Search Tree）、および対局コントロールが利用できます。

[little-stack](https://github.com/stellarie/little-stack) の一部であり、ベースとなる Looped Transformer の学習は [little-infer](https://github.com/stellarie/little-infer) で行います。

## 動作要件

- Python `>= 3.12`
- `torch >= 2.4.0`（`https://download.pytorch.org/whl/cpu` の CPU 専用ホイール）
- `fastapi >= 0.115.0`
- `uvicorn[standard] >= 0.30.0`
- `python-chess >= 1.999`
- 任意: サーバー側アリーナ対局用のネイティブ `stockfish` バイナリ（`STOCKFISH_PATH` または `PATH`）。未導入時は UI がブラウザ版 `stockfish.js` へ自動的にフォールバックします。

## ローカルでのインストールと実行 ( •̀ ᴗ •́ )✧

### 1. CPU 版 PyTorch と依存パッケージのインストール

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && pip install -r requirements.txt
```

CPU ビルドの PyTorch とあわせて、FastAPI、Uvicorn、`python-chess` がインストールされます。

### 2. サーバーの起動

```bash
uvicorn app:app --port 8000
```

ターミナルに `[mimi-chess] Loaded model from .../model.pt (mode=fen, params=8138240, step=30500)` と表示され、`http://localhost:8000` で盤面が開きます。

## Railway へのデプロイ (｀ω´)ゞ

このリポジトリには、Railway 上での GitHub デプロイ用に事前設定済みの `Dockerfile` と `railway.json` が同梱されています。

1. Railway でプロジェクトを作成し、`stellarie/mimi-chess` に対して **Deploy from GitHub repo** を選択します。
2. Railway が `railway.json` を読み込み、CPU 版 PyTorch を含む `Dockerfile` をビルドして Uvicorn を `$PORT` にバインドします。
3. Railway は `/api/health` で準備完了を確認します（タイムアウト `120s`、失敗時は最大 `5` 回リトライ）。

## API

| エンドポイント | 概要 |
| :--- | :--- |
| `GET /` | インタラクティブなチェス UI（`static/index.html`）の配信 |
| `GET /api/health` | サーバーステータス、チェックポイント・スキルエキスパートのメタデータ、語彙サイズ、`stockfish_available` の返却 |
| `POST /api/state` | UCI 指し手リストを再生し、FEN・対局状態・SAN 履歴・合法手を返却 |
| `POST /api/move` | 局面を評価（`depth 1–5` はニューラル Alpha-Beta、`depth >= 6` はビットボード SWAR NNUE）し、選択手・`top_k`・`pv`・`eval_cp`・`active_experts`・`tree` を返却 |
| `POST /api/move/stream` | 探索中の `progress`・`done`・`error` を Server-Sent Events（SSE）でリアルタイム配信 |
| `POST /api/stockfish/move` | `Mimi vs Stockfish` アリーナモード向けにネイティブ Stockfish の指し手を生成（`elo` `1320`–`3190` または `max_strength`、`time_ms` `50`–`2000`） |

### リクエスト・レスポンス例

リクエスト：

```bash
curl -X POST http://localhost:8000/api/move \
  -H "Content-Type: application/json" \
  -d '{"moves": ["e2e4"], "mimi_color": "black", "loops": 4, "temp": 0.15, "depth": 2, "beam": 3}'
```

レスポンス形式：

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

## 設定

| 設定 | 場所 | デフォルト |
| :--- | :--- | :--- |
| `MIMI_MODEL_PATH` | 環境変数 | `model.pt` |
| `MIMI_NNUE_PATH` | 環境変数 | `mimi_nnue.bin` |
| `MIMI_DISABLE_NNUE` | 環境変数（`1` で従来の静的評価へフォールバック） | 未設定 |
| `MIMI_CHALLENGE_SOFT_TIME_S` | 環境変数（Challenge ソフト制限時間、秒） | `3.5` |
| `MIMI_CHALLENGE_HARD_TIME_S` | 環境変数（Challenge ハード制限時間、秒） | `5.5` |
| `STOCKFISH_PATH` | 環境変数（ネイティブ Stockfish バイナリ） | `PATH` から自動検出 |
| `PORT` | 環境変数 | `8000` |
| `OMP_NUM_THREADS` | `Dockerfile` 環境変数 | `2` |
| `MKL_NUM_THREADS` | `Dockerfile` 環境変数 | `2` |
| `loops` | `POST /api/move` および `/api/move/stream`（`1`–`12`） | `4` |
| `depth` | `POST /api/move` および `/api/move/stream`（`0`–`10`、`>= 6` でビットボード NNUE を使用） | `0` |
| `beam` | `POST /api/move` および `/api/move/stream`（`1`–`8`） | `3` |
| `temp` | `POST /api/move` および `/api/move/stream`（`0.0`–`2.0`） | `0.3` |

> (´ ˘ `) `MIMI_MODEL_PATH` に `model.pt` が見つからない場合、サーバーはクラッシュせずランダム合法手の `demo` モードへフォールバックします。

## 開発

依存パッケージと `pytest` をインストールした後、テストスイートを実行します：

```bash
pytest -q
```

`tests/` 内のユニットテストおよび API テストが実行され、ビットボード探索、SWAR NNUE 評価器、拡張可能なスキルエキスパート、Stockfish アリーナエンドポイントを検証します。

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)