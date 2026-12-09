"""Deterministic unit tests for the native Stockfish arena backend in app.py."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import chess
import chess.engine
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as app_module

EXISTING_HEALTH_KEYS = {
    "status",
    "mode",
    "model_loaded",
    "model_path",
    "vocab_size",
    "config",
    "meta",
    "brain",
}

STOCKFISH_MOVE_KEYS = {
    "uci",
    "san",
    "fen",
    "status",
    "winner",
    "in_check",
    "turn",
    "ms",
    "elo",
    "max_strength",
    "legal_moves",
    "san_history",
    "engine",
}


class FakeStockfishEngine:
    """Deterministic in-memory stand-in for chess.engine.SimpleEngine."""

    def __init__(
        self,
        *,
        preferred_move: str | None = None,
        options: dict[str, chess.engine.Option] | None = None,
        fail_first_play: bool = False,
    ) -> None:
        self.preferred_move = preferred_move
        self.options: dict[str, chess.engine.Option] = (
            options
            if options is not None
            else {
                "UCI_LimitStrength": chess.engine.Option(
                    "UCI_LimitStrength", "check", False, None, None, None
                ),
                "UCI_Elo": chess.engine.Option(
                    "UCI_Elo", "spin", 1320, 1320, 3190, None
                ),
                "Threads": chess.engine.Option("Threads", "spin", 1, 1, 512, None),
                "Hash": chess.engine.Option("Hash", "spin", 16, 1, 2048, None),
            }
        )
        self.fail_first_play = fail_first_play
        self.configured: list[dict[str, Any]] = []
        self.limits: list[chess.engine.Limit] = []
        self.games: list[object] = []
        self.quit_calls = 0
        self.close_calls = 0
        self._closed = False

    def configure(self, options: dict[str, Any]) -> None:
        if self._closed:
            raise chess.engine.EngineTerminatedError("Engine already closed")
        self.configured.append(dict(options))

    def play(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        *,
        game: object | None = None,
    ) -> chess.engine.PlayResult:
        if self._closed:
            raise chess.engine.EngineTerminatedError("Engine already closed")
        if self.fail_first_play:
            self.fail_first_play = False
            raise chess.engine.EngineTerminatedError("Simulated engine crash")
        self.limits.append(limit)
        self.games.append(game)
        if self.preferred_move is not None:
            mv = chess.Move.from_uci(self.preferred_move)
            if mv in board.legal_moves:
                return chess.engine.PlayResult(move=mv, ponder=None)
        chosen = sorted(board.legal_moves, key=lambda m: m.uci())[0]
        return chess.engine.PlayResult(move=chosen, ponder=None)

    def quit(self) -> None:
        self.quit_calls += 1
        self._closed = True

    def close(self) -> None:
        self.close_calls += 1
        self._closed = True


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a TestClient with isolated model state and clean Stockfish engine teardown."""
    st = app_module.state
    orig_model = st.model
    orig_meta = dict(st.meta) if isinstance(st.meta, dict) else st.meta
    orig_model_path = st.model_path

    st.model = None
    st.meta = {}
    st.model_path = tmp_path / "no_model.pt"

    def _forbidden_load(*args, **kwargs):
        raise AssertionError("lifespan must not load a real checkpoint during tests")

    monkeypatch.setattr(app_module, "load_checkpoint", _forbidden_load)
    app_module._close_stockfish_engine()

    try:
        with TestClient(app_module.app) as tc:
            yield tc
    finally:
        app_module._close_stockfish_engine()
        st.model = orig_model
        st.meta = orig_meta
        st.model_path = orig_model_path


def test_find_stockfish_binary_priority_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery checks STOCKFISH_PATH first, then shutil.which, then standard Unix paths, else None."""
    env_bin = tmp_path / "env_sf"
    env_bin.write_text("", encoding="utf-8")
    which_bin = tmp_path / "which_sf"
    which_bin.write_text("", encoding="utf-8")
    std_bin = tmp_path / "std_sf"
    std_bin.write_text("", encoding="utf-8")

    # 1. STOCKFISH_PATH wins when present and a real file
    monkeypatch.setenv("STOCKFISH_PATH", str(env_bin))
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: str(which_bin))
    monkeypatch.setattr(app_module, "_STANDARD_STOCKFISH_PATHS", (str(std_bin),))
    assert app_module._find_stockfish_binary() == env_bin

    # 2. shutil.which wins when STOCKFISH_PATH is unset/missing
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    assert app_module._find_stockfish_binary() == which_bin

    # 3. Standard paths checked when shutil.which returns None
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: None)
    assert app_module._find_stockfish_binary() == std_bin

    # 4. Returns None cleanly when nothing exists
    monkeypatch.setattr(app_module, "_STANDARD_STOCKFISH_PATHS", (str(tmp_path / "missing_sf"),))
    assert app_module._find_stockfish_binary() is None


def test_health_includes_stockfish_available(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/health preserves all existing keys and accurately reports stockfish_available."""
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: None)
    resp_off = client.get("/api/health")
    assert resp_off.status_code == 200
    body_off = resp_off.json()
    assert EXISTING_HEALTH_KEYS.issubset(body_off.keys())
    assert body_off["stockfish_available"] is False

    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    resp_on = client.get("/api/health")
    assert resp_on.status_code == 200
    body_on = resp_on.json()
    assert EXISTING_HEALTH_KEYS.issubset(body_on.keys())
    assert body_on["stockfish_available"] is True


def test_stockfish_move_returns_503_when_unavailable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/stockfish/move returns HTTP 503 when no Stockfish binary is configured."""
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: None)

    resp = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2000, "max_strength": False, "time_ms": 150},
    )
    assert resp.status_code == 503
    assert "not configured" in resp.json()["detail"].lower()


def test_stockfish_move_plays_legal_move_and_configures_elo_and_max_strength(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/stockfish/move configures UCI_LimitStrength/UCI_Elo and returns a valid board update."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    fake_engine = FakeStockfishEngine(preferred_move="e2e4")
    open_calls: list[Path] = []

    def _fake_open(sf_path: Path) -> FakeStockfishEngine:
        open_calls.append(sf_path)
        return fake_engine

    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", _fake_open)

    # 1. Elo-limited request (elo=2400, max_strength=False)
    resp_elo = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2400, "max_strength": False, "time_ms": 200},
    )
    assert resp_elo.status_code == 200
    body_elo = resp_elo.json()
    assert STOCKFISH_MOVE_KEYS == set(body_elo.keys())
    assert body_elo["uci"] == "e2e4"
    assert body_elo["san"] == "e4"
    assert body_elo["status"] == "ongoing"
    assert body_elo["winner"] is None
    assert body_elo["turn"] == "black"
    assert body_elo["elo"] == 2400
    assert body_elo["max_strength"] is False
    assert body_elo["san_history"] == ["e4"]
    assert body_elo["engine"] == "native_stockfish"
    assert isinstance(body_elo["ms"], float) and body_elo["ms"] >= 0.0
    assert len(body_elo["legal_moves"]) == 20

    assert fake_engine.configured[-1] == {
        "UCI_LimitStrength": True,
        "UCI_Elo": 2400,
        "Threads": 1,
        "Hash": 16,
    }
    assert fake_engine.limits[-1].time == pytest.approx(0.2)

    # 2. Max-strength request (reuses the same engine instance)
    fake_engine.preferred_move = "c7c5"
    resp_max = client.post(
        "/api/stockfish/move",
        json={"moves": ["e2e4"], "elo": 2400, "max_strength": True, "time_ms": 100},
    )
    assert resp_max.status_code == 200
    body_max = resp_max.json()
    assert body_max["uci"] == "c7c5"
    assert body_max["san"] == "c5"
    assert body_max["turn"] == "white"
    assert body_max["max_strength"] is True
    assert body_max["san_history"] == ["e4", "c5"]
    assert body_max["engine"] == "native_stockfish"

    assert fake_engine.configured[-1] == {
        "UCI_LimitStrength": False,
        "Threads": 1,
        "Hash": 16,
    }
    assert fake_engine.limits[-1].time == pytest.approx(0.1)
    assert len(open_calls) == 1


def test_stockfish_move_clamps_elo_to_engine_option_bounds(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UCI_Elo is clamped safely when the engine reports narrower min/max bounds."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    narrow_options = {
        "UCI_Elo": chess.engine.Option("UCI_Elo", "spin", 1350, 1350, 2850, None),
    }
    fake_engine = FakeStockfishEngine(preferred_move="d2d4", options=narrow_options)

    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: fake_engine)

    resp_low = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 1320, "max_strength": False, "time_ms": 100},
    )
    assert resp_low.status_code == 200
    assert fake_engine.configured[-1]["UCI_Elo"] == 1350
    assert resp_low.json()["elo"] == 1350

    resp_high = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 3190, "max_strength": False, "time_ms": 100},
    )
    assert resp_high.status_code == 200
    assert fake_engine.configured[-1]["UCI_Elo"] == 2850
    assert resp_high.json()["elo"] == 2850


def test_stockfish_move_game_over_and_checkmate_delivery(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Already-over games return cleanly without needing Stockfish; delivering checkmate sets terminal fields."""
    # 1. Already checkmated (Fool's Mate) returns cleanly even when Stockfish binary is absent
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: None)
    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
    resp_done = client.post(
        "/api/stockfish/move",
        json={"moves": fools_mate, "elo": 2000, "max_strength": False, "time_ms": 150},
    )
    assert resp_done.status_code == 200
    done_body = resp_done.json()
    assert STOCKFISH_MOVE_KEYS == set(done_body.keys())
    assert done_body["uci"] is None
    assert done_body["san"] is None
    assert done_body["status"] == "checkmate"
    assert done_body["winner"] == "black"
    assert done_body["in_check"] is True
    assert done_body["turn"] == "white"
    assert done_body["ms"] == 0.0
    assert done_body["legal_moves"] == []
    assert done_body["san_history"] == ["f3", "e5", "g4", "Qh4#"]
    assert done_body["engine"] == "native_stockfish"

    # 2. Stockfish plays the checkmating move Qh4#
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    fake_engine = FakeStockfishEngine(preferred_move="d8h4")
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: fake_engine)

    resp_mate = client.post(
        "/api/stockfish/move",
        json={"moves": ["f2f3", "e7e5", "g2g4"], "elo": 2200, "max_strength": False, "time_ms": 150},
    )
    assert resp_mate.status_code == 200
    mate_body = resp_mate.json()
    assert mate_body["uci"] == "d8h4"
    assert mate_body["san"] == "Qh4#"
    assert mate_body["status"] == "checkmate"
    assert mate_body["winner"] == "black"
    assert mate_body["in_check"] is True
    assert mate_body["legal_moves"] == []
    assert mate_body["san_history"] == ["f3", "e5", "g4", "Qh4#"]


def test_stockfish_move_rejects_illegal_and_malformed_histories(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Illegal or malformed move histories return HTTP 400 before invoking Stockfish."""
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: None)

    illegal_resp = client.post(
        "/api/stockfish/move",
        json={"moves": ["e2e5"], "elo": 2000, "max_strength": False, "time_ms": 150},
    )
    assert illegal_resp.status_code == 400

    malformed_resp = client.post(
        "/api/stockfish/move",
        json={"moves": ["notamove"], "elo": 2000, "max_strength": False, "time_ms": 150},
    )
    assert malformed_resp.status_code == 400


def test_stockfish_engine_auto_reopens_on_crash_and_closes_on_lifespan_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine auto-reopens if a subprocess crashes and is closed cleanly when FastAPI lifespan exits."""
    st = app_module.state
    orig_model = st.model
    orig_meta = dict(st.meta) if isinstance(st.meta, dict) else st.meta
    orig_model_path = st.model_path

    st.model = None
    st.meta = {}
    st.model_path = tmp_path / "no_model.pt"
    monkeypatch.setattr(
        app_module,
        "load_checkpoint",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected checkpoint load")),
    )

    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    crashing_engine = FakeStockfishEngine(preferred_move="e2e4", fail_first_play=True)
    healthy_engine = FakeStockfishEngine(preferred_move="e2e4", fail_first_play=False)
    engines = [crashing_engine, healthy_engine]

    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: engines.pop(0))
    app_module._close_stockfish_engine()

    try:
        with TestClient(app_module.app) as tc:
            resp = tc.post(
                "/api/stockfish/move",
                json={"moves": [], "elo": 2000, "max_strength": False, "time_ms": 150},
            )
            assert resp.status_code == 200
            assert resp.json()["uci"] == "e2e4"
            assert crashing_engine.quit_calls == 1
            assert healthy_engine.quit_calls == 0

        # Lifespan teardown must cleanly quit the active engine
        assert healthy_engine.quit_calls == 1
        assert app_module._sf_engine is None
    finally:
        app_module._close_stockfish_engine()
        st.model = orig_model
        st.meta = orig_meta
        st.model_path = orig_model_path


def test_find_stockfish_binary_checks_posix_execute_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On POSIX, _find_stockfish_binary skips non-executable files and picks executable ones."""
    non_exec = tmp_path / "sf_non_exec"
    non_exec.write_text("", encoding="utf-8")
    exec_bin = tmp_path / "sf_exec"
    exec_bin.write_text("", encoding="utf-8")

    monkeypatch.setattr(app_module, "_POSIX_EXEC_CHECK", True)
    monkeypatch.setattr(
        app_module.os,
        "access",
        lambda path, mode: Path(path) == exec_bin and mode == app_module.os.X_OK,
    )
    monkeypatch.setenv("STOCKFISH_PATH", str(non_exec))
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: str(exec_bin))
    monkeypatch.setattr(app_module, "_STANDARD_STOCKFISH_PATHS", ())

    assert app_module._find_stockfish_binary() == exec_bin


def test_stockfish_move_legacy_engine_falls_back_to_skill_level(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy Stockfish lacking UCI_Elo/UCI_LimitStrength configures Skill Level without error."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    legacy_options = {
        "Skill Level": chess.engine.Option("Skill Level", "spin", 20, 0, 20, None),
        "Threads": chess.engine.Option("Threads", "spin", 1, 1, 512, None),
        "Hash": chess.engine.Option("Hash", "spin", 16, 1, 2048, None),
    }
    fake_engine = FakeStockfishEngine(preferred_move="e2e4", options=legacy_options)
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: fake_engine)

    resp_elo = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2200, "max_strength": False, "time_ms": 100},
    )
    assert resp_elo.status_code == 200
    assert "UCI_Elo" not in fake_engine.configured[-1]
    assert "UCI_LimitStrength" not in fake_engine.configured[-1]
    assert 0 <= fake_engine.configured[-1]["Skill Level"] <= 20

    resp_max = client.post(
        "/api/stockfish/move",
        json={"moves": ["e2e4"], "elo": 2200, "max_strength": True, "time_ms": 100},
    )
    assert resp_max.status_code == 200
    assert fake_engine.configured[-1]["Skill Level"] == 20


def test_stockfish_move_resets_engine_on_illegal_or_none_move(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returning None or an illegal move resets/closes _sf_engine before raising HTTP 503."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")

    class _BadMoveEngine(FakeStockfishEngine):
        def __init__(self, forced_move: chess.Move | None) -> None:
            super().__init__()
            self._forced_move = forced_move

        def play(
            self,
            board: chess.Board,
            limit: chess.engine.Limit,
            *,
            game: object | None = None,
        ) -> chess.engine.PlayResult:
            return chess.engine.PlayResult(move=self._forced_move, ponder=None)

    none_engine = _BadMoveEngine(None)
    illegal_engine = _BadMoveEngine(chess.Move.from_uci("e2e5"))
    engines = [none_engine, illegal_engine]

    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: engines.pop(0))

    resp_none = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2000, "max_strength": False, "time_ms": 100},
    )
    assert resp_none.status_code == 503
    assert none_engine.quit_calls == 1
    assert app_module._sf_engine is None

    resp_illegal = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2000, "max_strength": False, "time_ms": 100},
    )
    assert resp_illegal.status_code == 503
    assert illegal_engine.quit_calls == 1
    assert app_module._sf_engine is None


def test_stockfish_move_timeout_closes_engine_and_shutdown_never_deadlocks(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung engine times out cleanly, closes itself, and _close_stockfish_engine never deadlocks."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")

    class _HangingEngine(FakeStockfishEngine):
        def __init__(self) -> None:
            super().__init__()
            self.release_ev = threading.Event()

        def play(
            self,
            board: chess.Board,
            limit: chess.engine.Limit,
            *,
            game: object | None = None,
        ) -> chess.engine.PlayResult:
            self.release_ev.wait(timeout=2.0)
            return chess.engine.PlayResult(move=None, ponder=None)

        def close(self) -> None:
            super().close()
            self.release_ev.set()

    hung_engine = _HangingEngine()
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: hung_engine)
    monkeypatch.setattr(app_module, "_SF_OP_TIMEOUT_OVERHEAD_S", 0.05)
    monkeypatch.setattr(app_module, "_SF_MIN_OP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(app_module, "_SF_LOCK_TIMEOUT_S", 0.1)

    resp = client.post(
        "/api/stockfish/move",
        json={"moves": [], "elo": 2000, "max_strength": False, "time_ms": 50},
    )
    assert resp.status_code == 503
    assert "timed out" in resp.json()["detail"].lower()
    assert hung_engine.close_calls >= 1
    assert app_module._sf_engine is None

    # Shutdown cleanup must not deadlock even if _sf_lock is held externally.
    stuck_engine = FakeStockfishEngine()
    app_module._sf_engine = stuck_engine
    app_module._sf_lock.acquire()
    try:
        app_module._close_stockfish_engine(timeout=0.05)
        assert stuck_engine.close_calls == 1
        assert app_module._sf_engine is None
    finally:
        app_module._sf_lock.release()


def test_stockfish_move_passes_new_game_token_across_matches(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuing a match reuses the same game token; starting a new match passes a fresh token."""
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("", encoding="utf-8")
    fake_engine = FakeStockfishEngine(preferred_move="e2e4")
    monkeypatch.setattr(app_module, "_find_stockfish_binary", lambda: fake_bin)
    monkeypatch.setattr(app_module, "_open_stockfish_engine", lambda _p: fake_engine)

    # Match 1, move 1 (Stockfish White plays e2e4)
    r1 = client.post("/api/stockfish/move", json={"moves": [], "elo": 2000, "time_ms": 100})
    assert r1.status_code == 200

    # Match 1, move 3 (after Black e7e5, continuation of Match 1)
    fake_engine.preferred_move = "g1f3"
    r2 = client.post(
        "/api/stockfish/move",
        json={"moves": ["e2e4", "e7e5"], "elo": 2000, "time_ms": 100},
    )
    assert r2.status_code == 200

    # Match 2, move 1 (new game from startpos)
    fake_engine.preferred_move = "d2d4"
    r3 = client.post("/api/stockfish/move", json={"moves": [], "elo": 2000, "time_ms": 100})
    assert r3.status_code == 200

    assert len(fake_engine.games) == 3
    assert fake_engine.games[0] is not None
    assert fake_engine.games[0] is fake_engine.games[1]
    assert fake_engine.games[2] is not fake_engine.games[1]
