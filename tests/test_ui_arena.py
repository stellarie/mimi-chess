"""UI contract tests for the Mimi vs Stockfish Spectator Arena in static/index.html."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML_PATH = REPO_ROOT / "static" / "index.html"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as app_module


class _DomInspector(HTMLParser):
    """Minimal deterministic HTML parser collecting elements by id and data-* attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict[str, str | None]] = {}
        self.tags_by_id: dict[str, str] = {}
        self.sf_elo_buttons: list[dict[str, str | None]] = []
        self.arena_pace_buttons: list[dict[str, str | None]] = []
        self.style_buttons: list[dict[str, str | None]] = []
        self.all_ids: list[str] = []
        self._capture_text_for: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.all_ids.append(elem_id)
            self.by_id[elem_id] = attr_map
            self.tags_by_id[elem_id] = tag

        if "data-sf-elo" in attr_map:
            entry = dict(attr_map)
            entry["_text"] = ""
            self.sf_elo_buttons.append(entry)
            self._capture_text_for.append((tag, entry))
        elif "data-arena-pace" in attr_map:
            entry = dict(attr_map)
            entry["_text"] = ""
            self.arena_pace_buttons.append(entry)
            self._capture_text_for.append((tag, entry))
        elif "data-style" in attr_map:
            entry = dict(attr_map)
            entry["_text"] = ""
            self.style_buttons.append(entry)
            self._capture_text_for.append((tag, entry))

    def handle_data(self, data: str) -> None:
        if self._capture_text_for:
            _, entry = self._capture_text_for[-1]
            entry["_text"] = (entry.get("_text") or "") + data

    def handle_endtag(self, tag: str) -> None:
        if self._capture_text_for and self._capture_text_for[-1][0] == tag:
            self._capture_text_for.pop()


@pytest.fixture(scope="module")
def html_text() -> str:
    assert INDEX_HTML_PATH.is_file(), f"Missing {INDEX_HTML_PATH}"
    return INDEX_HTML_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def dom(html_text: str) -> _DomInspector:
    parser = _DomInspector()
    parser.feed(html_text)
    return parser


@pytest.fixture(scope="module")
def script_text(html_text: str) -> str:
    match = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert match is not None, "Expected inline <script> block in index.html"
    return match.group(1)


def test_arena_required_dom_ids_and_defaults(dom: _DomInspector) -> None:
    """All Spectator Arena DOM IDs exist with correct default visibility and unique IDs."""
    # Ensure no duplicate IDs were introduced anywhere in index.html.
    assert len(dom.all_ids) == len(set(dom.all_ids)), "Duplicate HTML id attributes found"

    required_arena_ids = {
        "modeHumanBtn",
        "modeArenaBtn",
        "sfOpponentPanel",
        "sfEngineBadge",
        "arenaPauseBtn",
        "arenaStopBtn",
        "arenaMatchupBadge",
    }
    assert required_arena_ids.issubset(dom.by_id.keys())

    # Default mode is "You vs Mimi" (active), not "Mimi vs Stockfish".
    human_classes = (dom.by_id["modeHumanBtn"].get("class") or "").split()
    arena_classes = (dom.by_id["modeArenaBtn"].get("class") or "").split()
    assert "active" in human_classes
    assert "active" not in arena_classes

    # Stockfish opponent panel is collapsed until arena mode is selected.
    sf_panel_classes = (dom.by_id["sfOpponentPanel"].get("class") or "").split()
    assert "open" not in sf_panel_classes

    # Spectator controls start hidden and disabled in default You vs Mimi mode.
    for btn_id in ("arenaPauseBtn", "arenaStopBtn"):
        attrs = dom.by_id[btn_id]
        classes = (attrs.get("class") or "").split()
        assert "is-hidden" in classes
        assert "disabled" in attrs


def test_stockfish_elo_and_pacing_presets(dom: _DomInspector) -> None:
    """Stockfish Elo stepped buttons (1350..3000, Max; default 2200) and pacing pills match spec."""
    expected_elos = [
        "1350",
        "1600",
        "1800",
        "2000",
        "2200",
        "2400",
        "2600",
        "2800",
        "3000",
        "max",
    ]
    actual_elos = [btn["data-sf-elo"] for btn in dom.sf_elo_buttons]
    assert actual_elos == expected_elos

    expected_labels = [
        "1350",
        "1600",
        "1800",
        "2000",
        "2200",
        "2400",
        "2600",
        "2800",
        "3000",
        "Max",
    ]
    actual_labels = [(btn.get("_text") or "").strip() for btn in dom.sf_elo_buttons]
    assert actual_labels == expected_labels

    active_elos = [
        btn["data-sf-elo"]
        for btn in dom.sf_elo_buttons
        if "active" in (btn.get("class") or "").split()
    ]
    assert active_elos == ["2200"]

    # Pacing presets: Fast 0.2s, Normal 0.6s (default), Relaxed 1.2s
    actual_paces = [btn["data-arena-pace"] for btn in dom.arena_pace_buttons]
    assert actual_paces == ["200", "600", "1200"]
    pace_labels = [(btn.get("_text") or "").strip() for btn in dom.arena_pace_buttons]
    assert pace_labels == ["Fast 0.2s", "Normal 0.6s", "Relaxed 1.2s"]
    active_paces = [
        btn["data-arena-pace"]
        for btn in dom.arena_pace_buttons
        if "active" in (btn.get("class") or "").split()
    ]
    assert active_paces == ["600"]


def test_zero_regressions_to_you_vs_mimi_and_theme(dom: _DomInspector, html_text: str) -> None:
    """Existing You vs Mimi controls, Resign modal, collapsed Under the Hood, and kaomoji-only theme stay intact."""
    preserved_ids = {
        "matchSetupCard",
        "setupStatusBadge",
        "playWhiteBtn",
        "playBlackBtn",
        "sideSummary",
        "styleDesc",
        "customPanel",
        "startGameBtn",
        "newGameBtn",
        "undoBtn",
        "resignBtn",
        "flipBtn",
        "copyPgnBtn",
        "candArrowsBtn",
        "resignOverlay",
        "resignCancelBtn",
        "resignConfirmBtn",
        "promoOverlay",
        "underHoodDrawer",
        "board",
        "arrowLayer",
        "pieceAnimLayer",
        "mimiBar",
        "mimiAvatar",
        "mimiSpeech",
        "mimiMs",
        "turnTag",
        "thoughtTreeCard",
    }
    assert preserved_ids.issubset(dom.by_id.keys())

    # Under the Hood drawer remains default-collapsed (no open attribute).
    assert dom.tags_by_id["underHoodDrawer"] == "details"
    assert "open" not in dom.by_id["underHoodDrawer"]

    # All 5 Mimi difficulty tiers remain present.
    assert [btn["data-style"] for btn in dom.style_buttons] == [
        "casual",
        "smart",
        "deep",
        "challenge",
        "custom",
    ]

    # Resign modal remains closed by default and no theme picker was reintroduced.
    assert "open" not in (dom.by_id["resignOverlay"].get("class") or "").split()
    assert "themePicker" not in dom.by_id
    assert "themeSelect" not in dom.by_id

    # Zero pictographic emoji characters (kaomoji like (✧ω✧) allowed!).
    emoji_pattern = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2728\u2764]")
    assert not emoji_pattern.search(html_text), "Found emoji in index.html; only kaomoji allowed"


def test_dual_stockfish_engine_and_arena_loop_contracts(script_text: str) -> None:
    """Verify native /api/stockfish/move, browser stockfish.js fallback, SSE Mimi streaming, and spectator controls."""
    # Health check reads stockfish_available and updates engine badge labels.
    assert "stockfish_available" in script_text
    assert "Engine: Native Stockfish" in script_text
    assert "Engine: Browser Stockfish.js" in script_text

    # Native Stockfish endpoint + 503 browser fallback contract.
    assert '"/api/stockfish/move"' in script_text
    assert "max_strength" in script_text
    assert "time_ms: 150" in script_text
    assert "res.status === 503" in script_text

    # Browser Stockfish.js Blob Web Worker fallback (jsDelivr + unpkg, zero COOP/COEP).
    assert "https://cdn.jsdelivr.net/npm/stockfish.js@10.0.2/stockfish.js" in script_text
    assert "https://unpkg.com/stockfish.js@10.0.2/stockfish.js" in script_text
    assert "importScripts" in script_text
    assert "new Blob(" in script_text
    assert "new Worker(" in script_text
    assert "uciok" in script_text
    assert "setoption name UCI_LimitStrength value true" in script_text
    assert "setoption name UCI_LimitStrength value false" in script_text
    assert "setoption name UCI_Elo value" in script_text
    assert "isready" in script_text
    assert "readyok" in script_text
    assert "position startpos moves" in script_text
    assert "go movetime" in script_text
    assert "bestmove " in script_text
    assert '"/api/state"' in script_text

    # Spectator loop, SSE Mimi move reuse, manual click lock, and pause/stop controls.
    assert '"/api/move/stream"' in script_text
    assert "Start Watch Match" in script_text
    assert 'if (state.matchMode === "arena") return;' in script_text
    assert "toggleArenaPause" in script_text
    assert "stopArenaMatch" in script_text
    assert 'postMessage("stop")' in script_text
    assert "Mimi (${getTierLabel()}) vs Stockfish (${getSfEloLabel()})" in script_text


def _extract_js_function(script_text: str, name: str) -> str:
    """Extract a top-level JS function body by name for deterministic contract checks."""
    pattern = re.compile(rf"(?:async\s+)?function\s+{re.escape(name)}\s*\([^)]*\)\s*\{{")
    match = pattern.search(script_text)
    assert match is not None, f"Function {name} not found in inline script"
    start = match.start()
    idx = match.end() - 1
    depth = 0
    while idx < len(script_text):
        ch = script_text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script_text[start : idx + 1]
        idx += 1
    raise AssertionError(f"Unclosed brace for function {name}")


def test_arena_hardening_fixes_contract(script_text: str) -> None:
    """Verify hardening fixes for bestmove (none), worker abort, ucinewgame, pause race, and Elo cap."""
    # 1. bestmove (none) fetches /api/state directly with controller.signal (never calls syncState())
    #    and passes a [...state.moves] snapshot to computeBrowserStockfishMove.
    req_sf_fn = _extract_js_function(script_text, "requestStockfishMove")
    assert "syncState(" not in req_sf_fn
    assert "const movesSnapshot = [...state.moves];" in req_sf_fn
    assert "computeBrowserStockfishMove(\n            movesSnapshot," in req_sf_fn
    assert 'fetchJsonWithRetry(\n              "/api/state"' in req_sf_fn
    assert "signal: controller.signal" in req_sf_fn
    assert 'if (state.status !== "ongoing")' in req_sf_fn
    assert "return false;" in req_sf_fn

    # 2. abortStockfishRequest terminates/disposes worker on in-flight command; ucinewgame on new matches.
    abort_sf_fn = _extract_js_function(script_text, "abortStockfishRequest")
    assert "disposeBrowserStockfishWorker()" in abort_sf_fn
    compute_sf_fn = _extract_js_function(script_text, "computeBrowserStockfishMove")
    assert 'worker.postMessage("ucinewgame")' in compute_sf_fn
    assert "browserSf.needsNewGame" in compute_sf_fn

    # 3. abortArenaLoop bumps state.requestSeq++ itself.
    abort_loop_fn = _extract_js_function(script_text, "abortArenaLoop")
    assert "state.requestSeq++;" in abort_loop_fn

    # 4. runArenaLoop preserves pause clicked during beginGame; beginGame resets pause & catches syncState error.
    loop_fn = _extract_js_function(script_text, "runArenaLoop")
    assert "state.arenaPaused = false" not in loop_fn
    begin_fn = _extract_js_function(script_text, "beginGame")
    assert "state.arenaPaused = false;" in begin_fn
    assert "try {" in begin_fn and "await syncState()" in begin_fn
    assert 'state.gamePhase = "setup";' in begin_fn

    # 5. Browser Stockfish.js Elo cap (2850) is reflected cleanly in label/summary helpers.
    assert "function getEffectiveSfElo()" in script_text
    assert "browser cap" in script_text
    assert "(cap)" in script_text


def test_inline_javascript_parses_cleanly(script_text: str) -> None:
    """Inline JavaScript in static/index.html must be syntactically valid."""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not available in PATH for JS syntax check")

    proc = subprocess.run(
        [
            node_bin,
            "-e",
            "const fs=require('fs'),vm=require('vm');"
            "const src=fs.readFileSync(0,'utf8');"
            "new vm.Script(src);",
        ],
        input=script_text,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"JS syntax error:\n{proc.stderr}"


def test_index_route_serves_arena_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET / serves the updated index.html containing both You vs Mimi and Mimi vs Stockfish UI."""
    st = app_module.state
    orig_model = st.model
    orig_meta = dict(st.meta) if isinstance(st.meta, dict) else st.meta
    orig_model_path = st.model_path

    st.model = None
    st.meta = {}
    st.model_path = tmp_path / "no_model.pt"
    monkeypatch.setattr(app_module, "load_checkpoint", lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))

    try:
        with TestClient(app_module.app) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            body = resp.text
            assert 'id="modeHumanBtn"' in body
            assert 'id="modeArenaBtn"' in body
            assert 'id="sfOpponentPanel"' in body
            assert 'id="sfEngineBadge"' in body
            assert 'id="arenaPauseBtn"' in body
            assert 'id="arenaStopBtn"' in body
            assert 'id="resignOverlay"' in body
    finally:
        st.model = orig_model
        st.meta = orig_meta
        st.model_path = orig_model_path
