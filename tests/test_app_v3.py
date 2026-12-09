"""FastAPI TestClient integration tests for Mimi-Chess v3 serving modes."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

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


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE frames (`event:` + `data:` separated by blank lines) into `(event_name, payload)` pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    normalized = body_text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name is not None and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_move_stream_demo_mode(client: TestClient) -> None:
    """Demo mode SSE stream emits start -> done with legal move and empty expert lists."""
    random.seed(42)
    app_module.state.model = None
    app_module.state.meta = {}

    resp = client.post(
        "/api/move/stream",
        json={"moves": [], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse_events(resp.text)
    assert [name for name, _ in events] == ["start", "done"]

    start_payload = events[0][1]
    assert start_payload["mode"] == "demo"
    assert start_payload["active_experts"] == []

    done_payload = events[1][1]
    assert V2_MOVE_KEYS.issubset(done_payload.keys())
    assert done_payload["mode"] == "demo"
    assert done_payload["active_experts"] == []
    assert done_payload["search_experts"] == []

    start_board = chess.Board()
    assert chess.Move.from_uci(done_payload["uci"]) in start_board.legal_moves


def test_move_stream_v2_decoder_depth0_and_depth2(client: TestClient, tmp_path: Path) -> None:
    """v2 Decoder SSE stream emits start->done at depth=0 and start->progress+->done at depth=2."""
    decoder = _make_tiny_decoder(seed=2026)
    ckpt_path = tmp_path / "tiny_v2_stream.pt"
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

    start_board = chess.Board()

    # depth=0: start -> done
    resp0 = client.post(
        "/api/move/stream",
        json={"moves": [], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert resp0.status_code == 200
    assert resp0.headers["content-type"].startswith("text/event-stream")
    events0 = _parse_sse_events(resp0.text)
    assert [name for name, _ in events0] == ["start", "done"]
    done0 = events0[1][1]
    assert V2_MOVE_KEYS.issubset(done0.keys())
    assert done0["mode"] == "model"
    assert done0["active_experts"] == []
    assert done0["search_experts"] == []
    assert chess.Move.from_uci(done0["uci"]) in start_board.legal_moves

    # depth=2, beam=2: start -> progress+ -> done
    resp2 = client.post(
        "/api/move/stream",
        json={"moves": [], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 2, "beam": 2},
    )
    assert resp2.status_code == 200
    assert resp2.headers["content-type"].startswith("text/event-stream")
    events2 = _parse_sse_events(resp2.text)
    assert events2[0][0] == "start"
    assert events2[-1][0] == "done"

    progress_events = [payload for name, payload in events2 if name == "progress"]
    assert len(progress_events) >= 1
    for prog in progress_events:
        assert "depth" in prog
        assert prog["max_depth"] == 2
        assert "best_uci" in prog
        assert prog["nodes"] >= 1
        assert isinstance(prog["candidates"], list) and len(prog["candidates"]) >= 1
        assert prog["active_experts"] == []
        assert prog["search_experts"] == []

    done2 = events2[-1][1]
    assert V2_MOVE_KEYS.issubset(done2.keys())
    assert done2["mode"] == "model"
    assert done2["active_experts"] == []
    assert done2["search_experts"] == []
    assert chess.Move.from_uci(done2["uci"]) in start_board.legal_moves


def test_move_stream_v3_growing_decoder_depth2(client: TestClient, tmp_path: Path) -> None:
    """v3 GrowingLoopedDecoder SSE stream emits root active_experts, search_experts, and matches greedy /api/move."""
    base = _make_tiny_decoder(seed=3031)
    growing = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)

    start_tokens = torch.tensor([[BOS_ID, WHITE_WIN_ID]], dtype=torch.long)
    proto = growing.board_embedding(start_tokens)[0]
    expert = growing.spawn_expert(
        prototype=proto,
        threshold=-0.5,
        rank=4,
        alpha=4.0,
        name="broad_opening_specialist",
        generation=1,
        n_samples=16,
    )
    with torch.no_grad():
        for adapter in expert.adapters.values():
            adapter.gate_up.lora_B.fill_(0.05)
            adapter.down.lora_B.fill_(0.05)

    ckpt_path = tmp_path / "tiny_v3_stream.pt"
    save_v3_checkpoint(growing, ckpt_path, meta={"mode": "uci", "step": 100, "generation": 1})

    loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")
    app_module.state.model = loaded_model
    app_module.state.meta = meta
    app_module.state.model_path = ckpt_path

    payload = {
        "moves": [],
        "mimi_color": "white",
        "loops": 2,
        "temp": 0.0,
        "depth": 2,
        "beam": 2,
    }

    stream_resp = client.post("/api/move/stream", json=payload)
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    assert stream_resp.headers.get("cache-control") == "no-cache"
    assert stream_resp.headers.get("x-accel-buffering") == "no"

    events = _parse_sse_events(stream_resp.text)
    assert events[0][0] == "start"
    assert events[-1][0] == "done"

    start_ev = events[0][1]
    assert start_ev["mode"] == "model"
    assert isinstance(start_ev["active_experts"], list) and len(start_ev["active_experts"]) >= 1
    assert isinstance(start_ev["top_k"], list) and len(start_ev["top_k"]) >= 1
    assert isinstance(start_ev["candidates"], list) and len(start_ev["candidates"]) >= 1
    assert all(c["status"] == "pending" for c in start_ev["candidates"])

    progress_events = [ev for name, ev in events if name == "progress"]
    assert len(progress_events) >= 1
    progress_with_search_experts = [
        ev for ev in progress_events if isinstance(ev.get("search_experts"), list) and len(ev["search_experts"]) >= 1
    ]
    assert len(progress_with_search_experts) >= 1

    prog = progress_with_search_experts[-1]
    assert "depth" in prog
    assert prog["max_depth"] == 2
    assert "best_uci" in prog and "best_san" in prog
    assert prog["nodes"] >= 1
    assert isinstance(prog["candidates"], list) and len(prog["candidates"]) >= 1
    assert isinstance(prog["active_experts"], list) and len(prog["active_experts"]) >= 1
    for se in prog["search_experts"]:
        assert se["name"] == "broad_opening_specialist"
        assert se["generation"] == 1
        assert se["hits"] >= 1
        assert se["max_gate"] > 0.0

    done_ev = events[-1][1]
    assert V2_MOVE_KEYS.issubset(done_ev.keys())
    assert done_ev["mode"] == "model"
    assert done_ev["tree"] is not None
    assert isinstance(done_ev["active_experts"], list) and len(done_ev["active_experts"]) >= 1
    assert isinstance(done_ev["search_experts"], list) and len(done_ev["search_experts"]) >= 1

    sync_resp = client.post("/api/move", json=payload)
    assert sync_resp.status_code == 200
    sync_body = sync_resp.json()
    assert done_ev["uci"] == sync_body["uci"]
    assert done_ev["san"] == sync_body["san"]
    assert done_ev["fen"] == sync_body["fen"]


def test_move_stream_terminal_and_illegal(client: TestClient) -> None:
    """Terminal positions emit a single done frame; illegal or malformed moves return HTTP 400."""
    app_module.state.model = None
    app_module.state.meta = {}

    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
    mate_resp = client.post(
        "/api/move/stream",
        json={"moves": fools_mate, "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert mate_resp.status_code == 200
    assert mate_resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse_events(mate_resp.text)
    assert [name for name, _ in events] == ["done"]
    done_ev = events[0][1]
    assert V2_MOVE_KEYS.issubset(done_ev.keys())
    assert done_ev["uci"] is None
    assert done_ev["status"] == "checkmate"
    assert done_ev["active_experts"] == []
    assert done_ev["search_experts"] == []

    illegal_resp = client.post(
        "/api/move/stream",
        json={"moves": ["e2e5"], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert illegal_resp.status_code == 400

    malformed_resp = client.post(
        "/api/move/stream",
        json={"moves": ["notamove"], "mimi_color": "white", "loops": 2, "temp": 0.0, "depth": 0},
    )
    assert malformed_resp.status_code == 400


def test_challenge_depth6_skips_ply1_batch_and_streams_v3_experts(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Challenge depth>=6 passes ply1_priors=None, skips extra NN passes non-streaming, and probes once in SSE."""
    base = _make_tiny_decoder(seed=3036)
    growing = GrowingLoopedDecoder(base, top_k=2, freeze_base=True)

    start_tokens = torch.tensor([[BOS_ID, WHITE_WIN_ID]], dtype=torch.long)
    proto = growing.board_embedding(start_tokens)[0]
    expert = growing.spawn_expert(
        prototype=proto,
        threshold=-0.5,
        rank=4,
        alpha=4.0,
        name="challenge_specialist",
        generation=1,
        n_samples=16,
    )
    with torch.no_grad():
        for adapter in expert.adapters.values():
            adapter.gate_up.lora_B.fill_(0.05)
            adapter.down.lora_B.fill_(0.05)

    ckpt_path = tmp_path / "tiny_v3_challenge.pt"
    save_v3_checkpoint(growing, ckpt_path, meta={"mode": "uci", "step": 100, "generation": 1})

    loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")
    app_module.state.model = loaded_model
    app_module.state.meta = meta
    app_module.state.model_path = ckpt_path

    monkeypatch.setenv("MIMI_CHALLENGE_SOFT_TIME_S", "0.05")
    monkeypatch.setenv("MIMI_CHALLENGE_HARD_TIME_S", "0.15")

    search_calls: list[dict[str, Any]] = []
    orig_search_position = app_module.search_position

    def _spy_search_position(*args: Any, **kwargs: Any) -> dict[str, Any]:
        search_calls.append(
            {
                "ply1_priors": kwargs.get("ply1_priors"),
                "search_experts": kwargs.get("search_experts"),
                "on_progress": kwargs.get("on_progress"),
            }
        )
        kwargs["min_depth"] = 1
        return orig_search_position(*args, **kwargs)

    monkeypatch.setattr(app_module, "search_position", _spy_search_position)

    fwd_calls = 0
    embed_calls = 0
    orig_fwd = loaded_model.forward_with_routing
    orig_embed = loaded_model.board_embedding

    def _spy_fwd(*args: Any, **kwargs: Any):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*args, **kwargs)

    def _spy_embed(*args: Any, **kwargs: Any):
        nonlocal embed_calls
        embed_calls += 1
        return orig_embed(*args, **kwargs)

    monkeypatch.setattr(loaded_model, "forward_with_routing", _spy_fwd)
    monkeypatch.setattr(loaded_model, "board_embedding", _spy_embed)

    payload = {
        "moves": [],
        "mimi_color": "white",
        "loops": 4,
        "temp": 0.0,
        "depth": 6,
        "beam": 3,
    }

    # 1. Non-streaming /api/move: only root forward pass (0 extra NN passes in _challenge_hybrid_search).
    sync_resp = client.post("/api/move", json=payload)
    assert sync_resp.status_code == 200
    assert fwd_calls == 1
    assert embed_calls == 0
    assert len(search_calls) == 1
    assert search_calls[0]["ply1_priors"] is None
    assert search_calls[0]["on_progress"] is None

    # 2. Streaming /api/move/stream: root forward + 1 lightweight probe, search_experts populated.
    fwd_calls = 0
    embed_calls = 0
    stream_resp = client.post("/api/move/stream", json=payload)
    assert stream_resp.status_code == 200
    assert fwd_calls == 1
    assert embed_calls == 1
    assert len(search_calls) == 2
    assert search_calls[1]["ply1_priors"] is None
    assert isinstance(search_calls[1]["search_experts"], list)
    assert len(search_calls[1]["search_experts"]) >= 1

    events = _parse_sse_events(stream_resp.text)
    assert events[0][0] == "start"
    assert events[-1][0] == "done"
    progress_events = [ev for name, ev in events if name == "progress"]
    assert len(progress_events) >= 1
    assert any(ev.get("search_experts") for ev in progress_events)
    done_ev = events[-1][1]
    assert isinstance(done_ev["search_experts"], list) and len(done_ev["search_experts"]) >= 1
    assert done_ev["search_experts"][0]["name"] == "challenge_specialist"
    assert done_ev["search_experts"][0]["hits"] >= 2
    assert done_ev["search_experts"][0]["max_gate"] > 0.0


def test_challenge_default_time_budget_is_3_5s_soft_5_5s_hard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Challenge hybrid search defaults to 3.5s soft / 5.5s hard when env vars are unset."""
    monkeypatch.delenv("MIMI_CHALLENGE_SOFT_TIME_S", raising=False)
    monkeypatch.delenv("MIMI_CHALLENGE_HARD_TIME_S", raising=False)

    captured: dict[str, Any] = {}

    def _stub_search_position(board: chess.Board, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        mv = next(iter(board.legal_moves))
        return {
            "best_move": mv,
            "best_uci": mv.uci(),
            "score_cp": 0.0,
            "pv": [board.san(mv)],
            "pv_uci": [mv.uci()],
            "nodes": 1,
            "depth": 1,
            "root_children": [],
        }

    monkeypatch.setattr(app_module, "search_position", _stub_search_position)
    board = chess.Board()
    app_module._challenge_hybrid_search(
        board=board,
        move_history=[],
        mimi_color="white",
        loops=4,
        depth=6,
        beam=3,
        root_candidates=[(chess.Move.from_uci("e2e4"), 0.5)],
        root_priors={"e2e4": 0.5},
        max_time_s=20.0,
    )
    assert captured["soft_time_s"] == pytest.approx(3.5, abs=1e-6)
    assert captured["hard_time_s"] == pytest.approx(5.5, abs=1e-6)


