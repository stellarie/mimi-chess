"""FastAPI TestClient integration tests for Mimi-Chess v3 serving modes."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import chess
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as app_module
from chess_vocab import BOS_ID, WHITE_WIN_ID
from expert_bank import GrowingLoopedDecoder, save_v3_checkpoint
from model_infer import Config, Decoder, load_checkpoint

V2_HEALTH_KEYS = {
    "status",
    "mode",
    "model_loaded",
    "model_path",
    "vocab_size",
    "config",
    "meta",
}

V2_MOVE_KEYS = {
    "uci",
    "san",
    "fen",
    "status",
    "winner",
    "in_check",
    "turn",
    "ms",
    "loops",
    "depth",
    "nodes",
    "pv",
    "eval_cp",
    "mode",
    "top_k",
    "tree",
    "legal_moves",
    "san_history",
}

V2_STATE_KEYS = {
    "fen",
    "turn",
    "status",
    "winner",
    "in_check",
    "san_history",
    "legal_moves",
}


def _tiny_config() -> Config:
    return Config(
        vocab_size=2048,
        hidden=32,
        n_layers=4,
        n_prelude=1,
        n_coda=1,
        n_loops=2,
        n_heads=4,
        n_kv_heads=1,
        ffn=64,
        ctx=128,
    )


def _make_tiny_decoder(seed: int = 1234) -> Decoder:
    torch.manual_seed(seed)
    model = Decoder(_tiny_config())
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                torch.nn.init.ones_(p)
    model.eval()
    return model


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a TestClient with isolated app.state and disabled real-model lifespan loading."""
    st = app_module.state
    orig_model = st.model
    orig_meta = dict(st.meta) if isinstance(st.meta, dict) else st.meta
    orig_model_path = st.model_path
    has_orig_mode = hasattr(st, "mode")
    orig_mode = getattr(st, "mode", None)

    # Point model_path to a nonexistent file so lifespan never touches real model.pt.
    st.model = None
    st.meta = {}
    st.model_path = tmp_path / "no_model.pt"

    def _forbidden_load(*args, **kwargs):
        raise AssertionError("lifespan must not load a real checkpoint during tests")

    monkeypatch.setattr(app_module, "load_checkpoint", _forbidden_load)

    try:
        with TestClient(app_module.app) as tc:
            yield tc
    finally:
        st.model = orig_model
        st.meta = orig_meta
        st.model_path = orig_model_path
        if has_orig_mode:
            st.mode = orig_mode
        elif hasattr(st, "mode"):
            delattr(st, "mode")


def test_demo_mode_health_and_move(client: TestClient) -> None:
    """Demo mode (state.model = None) preserves all v2 keys and returns brain=None / active_experts=[]."""
    random.seed(42)
    app_module.state.model = None
    app_module.state.meta = {}

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert V2_HEALTH_KEYS.issubset(health.keys())
    assert health["status"] == "ok"
    assert health["mode"] == "demo"
    assert health["model_loaded"] is False
    assert health["brain"] is None

    move_resp = client.post(
        "/api/move",
        json={"moves": [], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert move_resp.status_code == 200
    body = move_resp.json()
    assert V2_MOVE_KEYS.issubset(body.keys())
    assert body["mode"] == "demo"
    assert body["active_experts"] == []

    start_board = chess.Board()
    chosen = chess.Move.from_uci(body["uci"])
    assert chosen in start_board.legal_moves


def test_v2_decoder_mode_health_and_move(client: TestClient, tmp_path: Path) -> None:
    """v2 Decoder checkpoint serves with expert_count=0, total_params==meta['params'], and active_experts=[]."""
    decoder = _make_tiny_decoder(seed=2025)
    ckpt_path = tmp_path / "tiny_v2.pt"
    torch.save(
        {
            "config": decoder.cfg.dict(),
            "state_dict": decoder.state_dict(),
            "mode": "uci",
            "step": 42,
        },
        ckpt_path,
    )

    loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")
    app_module.state.model = loaded_model
    app_module.state.meta = meta
    app_module.state.model_path = ckpt_path

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert V2_HEALTH_KEYS.issubset(health.keys())
    assert health["mode"] == "model"
    assert health["model_loaded"] is True
    assert health["brain"] is not None
    assert health["brain"]["expert_count"] == 0
    assert health["brain"]["total_params"] == meta["params"]

    move_resp = client.post(
        "/api/move",
        json={"moves": [], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert move_resp.status_code == 200
    body = move_resp.json()
    assert V2_MOVE_KEYS.issubset(body.keys())
    assert body["mode"] == "model"
    assert body["active_experts"] == []

    start_board = chess.Board()
    chosen = chess.Move.from_uci(body["uci"])
    assert chosen in start_board.legal_moves


def test_v3_growing_decoder_mode_health_move_checkmate_and_state(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """v3 GrowingLoopedDecoder serves health, depth=0/1 moves with active_experts, checkmate, and /api/state."""
    base = _make_tiny_decoder(seed=3030)
    growing = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)

    # Compute prelude embedding for the start board (mode="uci", mimi_color="white", moves=[]).
    start_tokens = torch.tensor([[BOS_ID, WHITE_WIN_ID]], dtype=torch.long)
    proto = growing.board_embedding(start_tokens)[0]
    expert = growing.spawn_expert(
        prototype=proto,
        threshold=0.5,
        rank=4,
        alpha=4.0,
        name="opening_specialist",
        generation=1,
        n_samples=16,
    )
    with torch.no_grad():
        for adapter in expert.adapters.values():
            adapter.gate_up.lora_B.fill_(0.05)
            adapter.down.lora_B.fill_(0.05)

    ckpt_path = tmp_path / "tiny_v3.pt"
    save_v3_checkpoint(growing, ckpt_path, meta={"mode": "uci", "step": 100, "generation": 1})

    loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")
    app_module.state.model = loaded_model
    app_module.state.meta = meta
    app_module.state.model_path = ckpt_path

    # 1. GET /api/health
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert V2_HEALTH_KEYS.issubset(health.keys())
    assert health["mode"] == "model"
    assert health["meta"]["v3"] is True
    assert health["brain"] is not None
    assert health["brain"]["expert_count"] == 1
    assert health["brain"]["total_params"] > health["brain"]["base_params"]

    # 2. POST /api/move with depth=0 and depth=1 (greedy temp=0.0)
    start_board = chess.Board()
    for depth in (0, 1):
        move_resp = client.post(
            "/api/move",
            json={
                "moves": [],
                "mimi_color": "white",
                "loops": 2,
                "temp": 0.0,
                "depth": depth,
                "beam": 2,
            },
        )
        assert move_resp.status_code == 200
        body = move_resp.json()
        assert V2_MOVE_KEYS.issubset(body.keys())
        assert body["mode"] == "model"
        assert chess.Move.from_uci(body["uci"]) in start_board.legal_moves

        active = body["active_experts"]
        assert isinstance(active, list) and len(active) >= 1
        first = active[0]
        assert first["expert_id"] == 0
        assert first["name"] == "opening_specialist"
        assert isinstance(first["sim"], float) and first["sim"] > 0.5
        assert isinstance(first["gate"], float) and first["gate"] > 0.0

    # 3. POST /api/move on Fool's Mate checkmated position
    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
    mate_resp = client.post(
        "/api/move",
        json={"moves": fools_mate, "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert mate_resp.status_code == 200
    mate_body = mate_resp.json()
    assert V2_MOVE_KEYS.issubset(mate_body.keys())
    assert mate_body["status"] == "checkmate"
    assert mate_body["uci"] is None
    assert mate_body["active_experts"] == []

    # 4. POST /api/state preserves all existing keys cleanly
    state_resp = client.post("/api/state", json={"moves": ["e2e4", "e7e5"]})
    assert state_resp.status_code == 200
    state_body = state_resp.json()
    assert set(state_body.keys()) == V2_STATE_KEYS
    assert state_body["turn"] == "white"
    assert state_body["status"] == "ongoing"
    assert state_body["san_history"] == ["e4", "e5"]
    assert len(state_body["legal_moves"]) > 0
