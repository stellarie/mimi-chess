"""FastAPI server for Mimi-Chess (Decision Transformer chess bot)."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import random
import shutil
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import chess
import chess.engine
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chess_vocab import (
    BLACK_WIN_ID,
    BOS_ID,
    ID_TO_MOVE,
    MOVE_TO_ID,
    VOCAB_SIZE,
    WHITE_WIN_ID,
    encode_fen_prompt,
    legal_move_ids,
)
from mimi_search import search_position
from model_infer import Decoder, load_checkpoint

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_MODEL_PATH = Path(os.environ.get("MIMI_MODEL_PATH", str(BASE_DIR / "model.pt")))


class _RuntimeState:
    model: Any = None
    meta: dict[str, Any] = {}
    model_path: Path = DEFAULT_MODEL_PATH


state = _RuntimeState()


_STANDARD_STOCKFISH_PATHS: tuple[str, ...] = (
    "/usr/games/stockfish",
    "/usr/bin/stockfish",
    "/usr/local/bin/stockfish",
)

_sf_lock = threading.Lock()
_sf_engine: chess.engine.SimpleEngine | None = None
_sf_engine_path: Path | None = None
_sf_game_token: object = object()
_sf_last_moves: list[str] | None = None

_SF_LOCK_TIMEOUT_S = 10.0
_SF_SHUTDOWN_LOCK_TIMEOUT_S = 1.0
_SF_OP_TIMEOUT_OVERHEAD_S = 5.0
_SF_MIN_OP_TIMEOUT_S = 2.0


_POSIX_EXEC_CHECK = os.name == "posix"


def _is_executable_file(path: Path) -> bool:
    """Return True if path is an existing regular file (and executable on POSIX)."""
    if not path.is_file():
        return False
    if _POSIX_EXEC_CHECK:
        return os.access(path, os.X_OK)
    return True


def _find_stockfish_binary() -> Path | None:
    """Locate a native Stockfish binary via STOCKFISH_PATH, PATH, or standard Unix paths."""
    env_path = os.environ.get("STOCKFISH_PATH", "").strip()
    if env_path:
        candidate = Path(env_path)
        if _is_executable_file(candidate):
            return candidate

    which_path = shutil.which("stockfish")
    if which_path:
        candidate = Path(which_path)
        if _is_executable_file(candidate):
            return candidate

    for raw_path in _STANDARD_STOCKFISH_PATHS:
        candidate = Path(raw_path)
        if _is_executable_file(candidate):
            return candidate

    return None


def _open_stockfish_engine(sf_path: Path) -> chess.engine.SimpleEngine:
    """Open a UCI SimpleEngine subprocess for the given Stockfish binary."""
    return chess.engine.SimpleEngine.popen_uci(str(sf_path))


def _close_stockfish_engine_unlocked(*, force: bool = False) -> None:
    """Close and clear the managed Stockfish engine (caller must hold _sf_lock)."""
    global _sf_engine, _sf_engine_path, _sf_game_token, _sf_last_moves
    engine = _sf_engine
    _sf_engine = None
    _sf_engine_path = None
    _sf_game_token = object()
    _sf_last_moves = None
    if engine is None:
        return
    if force:
        try:
            engine.close()
        except Exception:
            pass
        return
    try:
        engine.quit()
    except Exception:
        try:
            engine.close()
        except Exception:
            pass


def _close_stockfish_engine(timeout: float | None = None) -> None:
    """Thread-safe cleanup for the managed Stockfish engine that never deadlocks shutdown."""
    global _sf_engine, _sf_engine_path, _sf_game_token, _sf_last_moves
    wait_s = _SF_SHUTDOWN_LOCK_TIMEOUT_S if timeout is None else timeout
    acquired = _sf_lock.acquire(timeout=wait_s)
    if acquired:
        try:
            _close_stockfish_engine_unlocked()
        finally:
            _sf_lock.release()
        return
    # Lock is held by a hung call; force-close the handle directly so shutdown never deadlocks.
    engine = _sf_engine
    _sf_engine = None
    _sf_engine_path = None
    _sf_game_token = object()
    _sf_last_moves = None
    if engine is not None:
        try:
            engine.close()
        except Exception:
            pass


def _is_stockfish_engine_closed(engine: Any) -> bool:
    """Best-effort check whether a managed Stockfish engine process has exited."""
    if getattr(engine, "_closed", False):
        return True
    protocol = getattr(engine, "protocol", None)
    if protocol is not None and getattr(protocol, "returncode", None) is not None:
        return True
    return False


def _get_stockfish_engine_unlocked(sf_path: Path) -> chess.engine.SimpleEngine:
    """Return a live managed Stockfish engine, lazily opening or reopening it."""
    global _sf_engine, _sf_engine_path
    if _sf_engine is not None and (
        _sf_engine_path != sf_path or _is_stockfish_engine_closed(_sf_engine)
    ):
        _close_stockfish_engine_unlocked()
    if _sf_engine is None:
        _sf_engine = _open_stockfish_engine(sf_path)
        _sf_engine_path = sf_path
    return _sf_engine


def _elo_to_skill_level(elo: int, min_skill: int = 0, max_skill: int = 20) -> int:
    """Map a target Elo (1320..3190) to a legacy Stockfish UCI Skill Level."""
    ratio = max(0.0, min(1.0, (int(elo) - 1320) / float(3190 - 1320)))
    level = int(round(min_skill + ratio * (max_skill - min_skill)))
    return max(min_skill, min(max_skill, level))


def _build_stockfish_options(engine: Any, elo: int, max_strength: bool) -> dict[str, Any]:
    """Build UCI options for Stockfish, respecting engine.options and falling back to Skill Level."""
    engine_options = getattr(engine, "options", None)
    has_options_map = engine_options is not None

    def _has_opt(name: str) -> bool:
        return (not has_options_map) or (name in engine_options)

    opts: dict[str, Any] = {}
    if _has_opt("Threads"):
        opts["Threads"] = 1
    if _has_opt("Hash"):
        opts["Hash"] = 16

    if max_strength:
        if _has_opt("UCI_LimitStrength"):
            opts["UCI_LimitStrength"] = False
        elif has_options_map and "Skill Level" in engine_options:
            skill_opt = engine_options["Skill Level"]
            s_max = int(skill_opt.max) if getattr(skill_opt, "max", None) is not None else 20
            opts["Skill Level"] = s_max
        return opts

    clamped_elo = int(elo)
    if _has_opt("UCI_Elo"):
        if has_options_map:
            elo_opt = engine_options.get("UCI_Elo")
            if elo_opt is not None:
                opt_min = getattr(elo_opt, "min", None)
                opt_max = getattr(elo_opt, "max", None)
                if opt_min is not None:
                    clamped_elo = max(int(opt_min), clamped_elo)
                if opt_max is not None:
                    clamped_elo = min(int(opt_max), clamped_elo)
        if _has_opt("UCI_LimitStrength"):
            opts["UCI_LimitStrength"] = True
        opts["UCI_Elo"] = clamped_elo
    elif has_options_map and "Skill Level" in engine_options:
        skill_opt = engine_options["Skill Level"]
        s_min = int(skill_opt.min) if getattr(skill_opt, "min", None) is not None else 0
        s_max = int(skill_opt.max) if getattr(skill_opt, "max", None) is not None else 20
        opts["Skill Level"] = _elo_to_skill_level(clamped_elo, s_min, s_max)

    return opts


def _run_stockfish_play_with_timeout(
    engine: Any,
    options: dict[str, Any],
    board: chess.Board,
    limit: chess.engine.Limit,
    timeout_s: float,
    game: object | None = None,
) -> chess.engine.PlayResult:
    """Run engine.configure + engine.play bounded by a hard wall-clock timeout."""
    result_box: list[chess.engine.PlayResult] = []
    error_box: list[BaseException] = []

    def _target() -> None:
        try:
            if options:
                engine.configure(options)
            if game is not None:
                try:
                    res = engine.play(board, limit, game=game)
                except TypeError:
                    res = engine.play(board, limit)
            else:
                res = engine.play(board, limit)
            result_box.append(res)
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout=timeout_s)
    if worker.is_alive():
        try:
            engine.close()
        except Exception:
            pass
        raise TimeoutError(f"Stockfish engine timed out after {timeout_s:.2f}s")
    if error_box:
        raise error_box[0]
    if not result_box:
        raise chess.engine.EngineError("Stockfish engine returned no result")
    return result_box[0]


atexit.register(_close_stockfish_engine)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if state.model_path.is_file():
        try:
            model, meta = load_checkpoint(state.model_path, device="cpu")
            state.model = model
            state.meta = meta
            print(
                f"[mimi-chess] Loaded model from {state.model_path} "
                f"(mode={meta.get('mode', 'uci')}, params={meta.get('params')}, step={meta.get('step')})",
                flush=True,
            )
        except Exception as exc:
            print(f"[mimi-chess] Failed to load {state.model_path}: {exc}. Running in demo mode.", flush=True)
            state.model = None
    else:
        print(
            f"[mimi-chess] No model checkpoint at {state.model_path}. Running in random-legal-move demo mode.",
            flush=True,
        )
    try:
        yield
    finally:
        _close_stockfish_engine()


app = FastAPI(title="Mimi-Chess", lifespan=lifespan)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class BoardRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)


class MoveRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    mimi_color: Literal["white", "black"] = "black"
    loops: int = Field(default=4, ge=1, le=12)
    temp: float = Field(default=0.3, ge=0.0, le=2.0)
    depth: int = Field(default=0, ge=0, le=10)
    beam: int = Field(default=3, ge=1, le=8)


class StockfishMoveRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    elo: int = Field(default=2000, ge=1320, le=3190)
    max_strength: bool = Field(default=False)
    time_ms: int = Field(default=150, ge=50, le=2000)


_PIECE_VALUES: dict[int, float] = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
}

# Simplified Piece-Square Tables (centipawns, visual rank 8 -> rank 1).
# For White: index = sq ^ 56 (chess.square_mirror). For Black: index = sq.
_PST_PAWN: tuple[float, ...] = (
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  25,  25,  10,   5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -20, -20,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
)
_PST_KNIGHT: tuple[float, ...] = (
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
)
_PST_BISHOP: tuple[float, ...] = (
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
)
_PST_ROOK: tuple[float, ...] = (
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10,  10,  10,  10,  10,   5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      0,   0,   0,   5,   5,   0,   0,   0,
)
_PST_QUEEN: tuple[float, ...] = (
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
)
_PST_KING_MG: tuple[float, ...] = (
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
)
_PST_KING_EG: tuple[float, ...] = (
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
)
_PST_BY_TYPE: tuple[tuple[int, float, tuple[float, ...]], ...] = (
    (chess.PAWN, 100.0, _PST_PAWN),
    (chess.KNIGHT, 320.0, _PST_KNIGHT),
    (chess.BISHOP, 330.0, _PST_BISHOP),
    (chess.ROOK, 500.0, _PST_ROOK),
    (chess.QUEEN, 900.0, _PST_QUEEN),
)
_ROOT_PRIOR_TIEBREAK_CP = 25.0


def _encode_policy_seq(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
) -> list[int]:
    """Encode ``board`` / ``move_history`` into model input token IDs."""
    assert state.model is not None
    if state.meta.get("mode") == "fen":
        return encode_fen_prompt(board)
    outcome_id = WHITE_WIN_ID if mimi_color == "white" else BLACK_WIN_ID
    move_ids = [MOVE_TO_ID[m.strip().lower()] for m in move_history]
    max_moves = max(0, state.model.cfg.ctx - 2)
    if len(move_ids) > max_moves:
        move_ids = move_ids[-max_moves:]
    return [BOS_ID, outcome_id, *move_ids]


def _probe_routing_experts(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    loops: int,
) -> list[dict[str, Any]]:
    """Run a single lightweight routing probe for v3 skill experts."""
    if state.model is None:
        return []
    has_prelude_route = hasattr(state.model, "board_embedding") and hasattr(state.model, "route")
    has_fwd_route = hasattr(state.model, "forward_with_routing")
    if not (has_prelude_route or has_fwd_route):
        return []
    seq = _encode_policy_seq(board, move_history, mimi_color)
    ids = torch.tensor([seq], dtype=torch.long)
    with torch.no_grad():
        if has_prelude_route:
            query = state.model.board_embedding(ids)
            _, _, routing_info = state.model.route(query)
        else:
            probe_loops = max(1, min(int(loops), 2))
            _, routing_info = state.model.forward_with_routing(ids, n_loops=probe_loops)
    return routing_info[0] if routing_info else []


def _policy_logits_with_routing(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    loops: int,
) -> tuple[list[int], torch.Tensor, list[dict[str, Any]]]:
    """Run Mimi's neural policy on ``board`` and return (legal_ids, legal_logits, active_experts)."""
    assert state.model is not None
    legal_ids = legal_move_ids(board)
    seq = _encode_policy_seq(board, move_history, mimi_color)
    ids = torch.tensor([seq], dtype=torch.long)
    active_experts: list[dict[str, Any]] = []
    with torch.no_grad():
        if hasattr(state.model, "forward_with_routing"):
            logits_out, routing_info = state.model.forward_with_routing(ids, n_loops=loops)
            logits = logits_out[0, -1].float()
            active_experts = routing_info[0] if routing_info else []
        else:
            logits = state.model(ids, n_loops=loops)[0, -1].float()
    legal_tensor = torch.tensor(legal_ids, dtype=torch.long)
    return legal_ids, logits.index_select(0, legal_tensor), active_experts


def _policy_logits(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    loops: int,
) -> tuple[list[int], torch.Tensor]:
    """Run Mimi's neural policy on ``board`` and return (legal_ids, legal_logits)."""
    legal_ids, legal_logits, _ = _policy_logits_with_routing(
        board, move_history, mimi_color, loops
    )
    return legal_ids, legal_logits


def _eval_static(board: chess.Board) -> float:
    """Fast O(pieces) material + Piece-Square Table eval from side-to-move's perspective (cp)."""
    score = 0.0
    non_pawn_mat = 0.0
    for pt, val, pst in _PST_BY_TYPE:
        w_sqs = board.pieces(pt, chess.WHITE)
        b_sqs = board.pieces(pt, chess.BLACK)
        if pt != chess.PAWN:
            non_pawn_mat += val * (len(w_sqs) + len(b_sqs))
        for sq in w_sqs:
            score += val + pst[sq ^ 56]
        for sq in b_sqs:
            score -= val + pst[sq]

    eg_weight = max(0.0, min(1.0, 1.0 - non_pawn_mat / 4800.0))
    mg_weight = 1.0 - eg_weight
    wk_sq = board.king(chess.WHITE)
    if wk_sq is not None:
        w_idx = wk_sq ^ 56
        score += mg_weight * _PST_KING_MG[w_idx] + eg_weight * _PST_KING_EG[w_idx]
    bk_sq = board.king(chess.BLACK)
    if bk_sq is not None:
        score -= mg_weight * _PST_KING_MG[bk_sq] + eg_weight * _PST_KING_EG[bk_sq]

    return score if board.turn == chess.WHITE else -score


def _eval_leaf(board: chess.Board, ply: int = 0) -> float:
    """Evaluate a board (terminal + static) from side-to-move's perspective (centipawns)."""
    if board.is_checkmate():
        return -10000.0 + float(ply)
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_fifty_moves()
        or board.can_claim_threefold_repetition()
        or board.is_game_over()
    ):
        return 0.0
    return _eval_static(board)


def _mvv_lva_score(board: chess.Board, mv: chess.Move) -> float:
    """MVV-LVA tactical move ordering score (higher = search earlier)."""
    if board.is_en_passant(mv):
        victim = 100.0
    else:
        v_pt = board.piece_type_at(mv.to_square)
        victim = _PIECE_VALUES.get(v_pt, 0.0) if v_pt is not None else 0.0
    promo = 800.0 if mv.promotion == chess.QUEEN else 0.0
    a_pt = board.piece_type_at(mv.from_square)
    attacker = _PIECE_VALUES.get(a_pt, 1000.0) if a_pt is not None else 1000.0
    return 10.0 * (victim + promo) - attacker


def _quiesce(
    board: chess.Board,
    alpha: float,
    beta: float,
    ply: int,
    qply: int = 0,
    max_qply: int = 6,
) -> float:
    """Pure python-chess quiescence search (zero NN calls) to eliminate horizon blunders."""
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0

    in_check = board.is_check()
    if in_check:
        evasions = list(board.legal_moves)
        if not evasions:
            return -10000.0 + float(ply)
        if qply >= max_qply:
            return _eval_static(board)
        evasions.sort(
            key=lambda mv: _mvv_lva_score(board, mv)
            if (board.is_capture(mv) or mv.promotion == chess.QUEEN)
            else -1e6,
            reverse=True,
        )
        for mv in evasions:
            board.push(mv)
            try:
                score = -_quiesce(board, -beta, -alpha, ply + 1, qply + 1, max_qply)
            finally:
                board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    stand_pat = _eval_static(board)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat
    if qply >= max_qply:
        return stand_pat

    promo_rank = chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
    has_promo_pawn = bool(board.pieces_mask(chess.PAWN, board.turn) & promo_rank)
    if has_promo_pawn:
        tacticals = [
            mv
            for mv in board.legal_moves
            if board.is_capture(mv) or mv.promotion == chess.QUEEN
        ]
    else:
        tacticals = list(board.generate_legal_captures())

    if not tacticals:
        return alpha

    tacticals.sort(key=lambda mv: _mvv_lva_score(board, mv), reverse=True)
    for mv in tacticals:
        if mv.promotion != chess.QUEEN:
            if board.is_en_passant(mv):
                victim = 100.0
            else:
                v_pt = board.piece_type_at(mv.to_square)
                victim = _PIECE_VALUES.get(v_pt, 0.0) if v_pt is not None else 0.0
            # Delta pruning: skip hopeless captures well below alpha
            if stand_pat + victim + 200.0 < alpha:
                continue
        board.push(mv)
        try:
            score = -_quiesce(board, -beta, -alpha, ply + 1, qply + 1, max_qply)
        finally:
            board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def _scan_tactical_safety_net(
    board: chess.Board,
) -> tuple[chess.Move | None, list[tuple[float, chess.Move]]]:
    """Find any immediate mate-in-1 plus winning/equal captures and queen promotions."""
    mate_move: chess.Move | None = None
    tactical_pool: list[tuple[float, chess.Move]] = []
    opp = not board.turn

    for mv in board.legal_moves:
        if mate_move is None and board.gives_check(mv):
            board.push(mv)
            try:
                if board.is_checkmate():
                    mate_move = mv
            finally:
                board.pop()

        if mv.promotion == chess.QUEEN:
            v_pt = board.piece_type_at(mv.to_square)
            victim = _PIECE_VALUES.get(v_pt, 0.0) if v_pt is not None else 0.0
            tactical_pool.append((9000.0 + 10.0 * victim, mv))
        elif board.is_capture(mv):
            if board.is_en_passant(mv):
                victim = 100.0
            else:
                v_pt = board.piece_type_at(mv.to_square)
                victim = _PIECE_VALUES.get(v_pt, 0.0) if v_pt is not None else 0.0
            a_pt = board.piece_type_at(mv.from_square)
            attacker = _PIECE_VALUES.get(a_pt, 1000.0) if a_pt is not None else 1000.0
            undefended = not board.is_attacked_by(opp, mv.to_square)
            if victim >= attacker or undefended:
                t_score = 10.0 * victim - attacker + (150.0 if undefended else 0.0)
                tactical_pool.append((t_score, mv))

    tactical_pool.sort(key=lambda item: item[0], reverse=True)
    return mate_move, tactical_pool


def _select_candidates(
    board: chess.Board,
    legal_ids: list[int],
    probs: list[float],
    neural_k: int,
    max_tactical_extras: int = 2,
) -> list[tuple[chess.Move, float]]:
    """Combine neural top-k moves with a tactical safety net (mate-in-1, winning captures, promos)."""
    uci_to_prob = {ID_TO_MOVE[tok_id]: float(p) for tok_id, p in zip(legal_ids, probs)}
    ordered_neural = sorted(uci_to_prob.items(), key=lambda item: item[1], reverse=True)
    neural_top = ordered_neural[: min(neural_k, len(ordered_neural))]
    neural_top_ucis = {uci for uci, _ in neural_top}

    mate_move, tactical_pool = _scan_tactical_safety_net(board)

    selected: list[tuple[chess.Move, float]] = []
    seen_ucis: set[str] = set()

    def _add(mv: chess.Move) -> None:
        uci = mv.uci()
        if uci in seen_ucis:
            return
        seen_ucis.add(uci)
        selected.append((mv, uci_to_prob.get(uci, 0.0)))

    # 1. Immediate mate-in-1 always searched first
    if mate_move is not None:
        _add(mate_move)

    # 2. High-value injected captures/promotions (minor+ or queen promo) not in neural top-k
    extras_added = 0
    deferred_extras: list[chess.Move] = []
    for t_score, mv in tactical_pool:
        if extras_added >= max_tactical_extras:
            break
        uci = mv.uci()
        if uci in seen_ucis or uci in neural_top_ucis:
            continue
        if t_score >= 2500.0:
            _add(mv)
        else:
            deferred_extras.append(mv)
        extras_added += 1

    # 3. Neural top-k moves in prior order
    for uci, _ in neural_top:
        _add(chess.Move.from_uci(uci))

    # 4. Remaining tactical extras (e.g., equal pawn captures)
    for mv in deferred_extras:
        _add(mv)

    return selected


def _augment_root_candidates(
    board: chess.Board,
    root_candidates: list[tuple[chess.Move, float]],
    max_tactical_extras: int = 3,
) -> list[tuple[chess.Move, float]]:
    """Ensure root_candidates always includes mate-in-1 and obvious tactical moves."""
    prob_by_uci = {mv.uci(): float(p) for mv, p in root_candidates}
    mate_move, tactical_pool = _scan_tactical_safety_net(board)

    augmented: list[tuple[chess.Move, float]] = []
    seen_ucis: set[str] = set()

    def _add(mv: chess.Move) -> None:
        uci = mv.uci()
        if uci in seen_ucis:
            return
        seen_ucis.add(uci)
        augmented.append((mv, prob_by_uci.get(uci, 0.0)))

    if mate_move is not None:
        _add(mate_move)

    base_ucis = set(prob_by_uci.keys())
    extras_added = 0
    deferred_extras: list[chess.Move] = []
    for t_score, mv in tactical_pool:
        if extras_added >= max_tactical_extras:
            break
        uci = mv.uci()
        if uci in seen_ucis or uci in base_ucis:
            continue
        if t_score >= 2500.0:
            _add(mv)
        else:
            deferred_extras.append(mv)
        extras_added += 1

    for mv, _ in root_candidates:
        _add(mv)

    for mv in deferred_extras:
        _add(mv)

    return augmented


def _format_ev(score_cp: float | None) -> str:
    """Format centipawn score (from Mimi's perspective) as a compact eval string."""
    if score_cp is None:
        return "+0.00"
    if abs(score_cp) >= 9000.0:
        return "+Mate" if score_cp > 0 else "-Mate"
    pawns = score_cp / 100.0
    if abs(pawns) < 0.005:
        pawns = 0.0
    return f"{pawns:+.2f}"


def _build_shallow_tree(
    board: chess.Board,
    top_k: list[dict[str, Any]],
    chosen_uci: str,
    chosen_prob: float | None = None,
) -> dict[str, Any]:
    """Build a 1-ply search tree for depth == 0 or demo mode."""
    entries = list(top_k)
    if chosen_uci and not any(item["uci"] == chosen_uci for item in entries):
        mv_obj = chess.Move.from_uci(chosen_uci)
        entries.append(
            {
                "uci": chosen_uci,
                "san": board.san(mv_obj),
                "prob": round(float(chosen_prob), 4) if chosen_prob is not None else 0.0,
            }
        )

    work_board = board.copy(stack=False)
    children: list[dict[str, Any]] = []
    chosen_ev_cp: float = 0.0
    for item in entries[:4]:
        uci = item["uci"]
        mv = chess.Move.from_uci(uci)
        p_val = float(item.get("prob", 0.0))
        work_board.push(mv)
        try:
            # _eval_leaf is from opponent's perspective after Mimi's move; negate for Mimi's perspective
            child_cp = -_eval_leaf(work_board, 1)
        finally:
            work_board.pop()
        is_pv = uci == chosen_uci
        if is_pv:
            chosen_ev_cp = child_cp
        children.append(
            {
                "san": item["san"],
                "uci": uci,
                "who": "mimi",
                "prob": max(0, min(100, int(round(p_val * 100.0)))),
                "ev": _format_ev(child_cp),
                "pv": is_pv,
                "children": [],
            }
        )

    return {
        "san": "Now",
        "who": "root",
        "prob": 100,
        "ev": _format_ev(chosen_ev_cp),
        "pv": True,
        "children": children,
    }


def _finalize_search_tree(
    raw_children: list[dict[str, Any]],
    best_pv_uci: list[str],
    best_score: float,
    max_depth: int,
    max_nodes: int = 36,
) -> dict[str, Any]:
    """Mark PV path and prune the captured search tree to stay readable (<= max_nodes)."""
    # First mark PV flags along best_pv_uci
    def mark_pv(nodes: list[dict[str, Any]], ply_idx: int) -> None:
        target_uci = best_pv_uci[ply_idx] if ply_idx < len(best_pv_uci) else None
        for node in nodes:
            is_pv = target_uci is not None and node.get("uci") == target_uci
            node["pv"] = is_pv
            if is_pv:
                mark_pv(node.get("children", []), ply_idx + 1)
            else:
                # Ensure non-PV subtrees have pv=False everywhere
                stack = list(node.get("children", []))
                while stack:
                    cur = stack.pop()
                    cur["pv"] = False
                    stack.extend(cur.get("children", []))

    mark_pv(raw_children, 0)

    # Build a pruned copy via level-aware BFS: always reserve the PV chain first, then fill siblings
    def make_shell(node: dict[str, Any]) -> dict[str, Any]:
        return {
            "san": node["san"],
            "uci": node["uci"],
            "who": node["who"],
            "prob": node["prob"],
            "ev": node["ev"],
            "pv": bool(node.get("pv", False)),
            "children": [],
        }

    root: dict[str, Any] = {
        "san": "Now",
        "who": "root",
        "prob": 100,
        "ev": _format_ev(best_score),
        "pv": True,
        "children": [],
    }
    if max_depth <= 0 or not raw_children:
        return root

    # Map id(raw_node) -> shell_node for nodes already added
    added: dict[int, dict[str, Any]] = {}
    node_count = 1

    # 1. Always include the PV chain up to max_depth
    cur_raw_list = raw_children
    cur_parent = root
    for _d in range(1, max_depth + 1):
        pv_raw = next((n for n in cur_raw_list if n.get("pv")), None)
        if pv_raw is None or node_count >= max_nodes:
            break
        shell = make_shell(pv_raw)
        cur_parent["children"].append(shell)
        added[id(pv_raw)] = shell
        node_count += 1
        cur_parent = shell
        cur_raw_list = pv_raw.get("children", [])

    # 2. Fill remaining budget level-by-level (max 3 children at depth 1, max 2 at depth >= 2)
    queue: list[tuple[dict[str, Any], list[dict[str, Any]], int]] = [(root, raw_children, 1)]
    while queue and node_count < max_nodes:
        parent_shell, raw_kids, cur_d = queue.pop(0)
        if cur_d > max_depth:
            continue
        cap = 3 if cur_d == 1 else 2
        # Sort so PV node is first, then higher prior probability
        ordered = sorted(raw_kids, key=lambda n: (not n.get("pv", False), -n.get("prob", 0)))
        for raw_child in ordered:
            if id(raw_child) in added:
                child_shell = added[id(raw_child)]
                if cur_d < max_depth and raw_child.get("children"):
                    queue.append((child_shell, raw_child["children"], cur_d + 1))
                continue
            if len(parent_shell["children"]) >= cap or node_count >= max_nodes:
                continue
            child_shell = make_shell(raw_child)
            parent_shell["children"].append(child_shell)
            added[id(raw_child)] = child_shell
            node_count += 1
            if cur_d < max_depth and raw_child.get("children"):
                queue.append((child_shell, raw_child["children"], cur_d + 1))

    return root


def _challenge_hybrid_search(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    loops: int,
    depth: int,
    beam: int,
    root_candidates: list[tuple[chess.Move, float]],
    root_priors: dict[str, float] | None = None,
    max_time_s: float = 20.0,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    root_active_experts: list[dict[str, Any]] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[chess.Move, list[str], int, float, dict[str, Any]]:
    """Hybrid neural-guided bitboard search for Challenge mode (depth >= 6)."""
    t_start = time.perf_counter()

    if root_priors:
        eff_root_priors: dict[str, float] = {
            str(uci): float(prob) for uci, prob in root_priors.items()
        }
    else:
        eff_root_priors = {mv.uci(): float(prob) for mv, prob in root_candidates}

    search_expert_stats: dict[tuple[str, int], dict[str, Any]] = {}

    def _record_experts(entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            name = str(entry["name"])
            gen = int(entry.get("generation", 0))
            gate = round(float(entry["gate"]), 4)
            key = (name, gen)
            existing = search_expert_stats.get(key)
            if existing is None:
                search_expert_stats[key] = {
                    "expert_id": entry.get("expert_id"),
                    "name": name,
                    "generation": gen,
                    "hits": 1,
                    "max_gate": gate,
                }
            else:
                existing["hits"] += 1
                if gate > existing["max_gate"]:
                    existing["max_gate"] = gate

    if root_active_experts:
        _record_experts(root_active_experts)

    # Non-streaming calls run ZERO extra PyTorch passes; streaming runs at most one
    # lightweight routing probe on the top non-terminal root move for live UI experts.
    if (
        on_progress is not None
        and state.model is not None
        and not (cancel_event is not None and cancel_event.is_set())
        and (
            (hasattr(state.model, "board_embedding") and hasattr(state.model, "route"))
            or hasattr(state.model, "forward_with_routing")
        )
    ):
        work_board = board.copy(stack=False)
        if root_candidates:
            candidate_moves = [
                mv
                for mv, _ in _augment_root_candidates(
                    work_board, list(root_candidates), max_tactical_extras=3
                )
            ]
        else:
            candidate_moves = sorted(
                work_board.legal_moves,
                key=lambda mv: eff_root_priors.get(mv.uci(), 0.0),
                reverse=True,
            )

        is_fen_mode = state.meta.get("mode") == "fen"
        for mv in candidate_moves:
            if cancel_event is not None and cancel_event.is_set():
                break
            work_board.push(mv)
            try:
                if not work_board.is_game_over():
                    probe_hist = move_history if is_fen_mode else [*move_history, mv.uci()]
                    node_experts = _probe_routing_experts(
                        work_board, probe_hist, mimi_color, loops
                    )
                    _record_experts(node_experts)
                    break
            finally:
                work_board.pop()

    search_experts_list = [
        dict(item)
        for item in sorted(
            search_expert_stats.values(),
            key=lambda item: (-int(item["hits"]), -float(item["max_gate"]), str(item["name"])),
        )
    ]

    elapsed_nn = time.perf_counter() - t_start
    soft_time_s = float(os.environ.get("MIMI_CHALLENGE_SOFT_TIME_S", "3.5"))
    hard_time_s = float(os.environ.get("MIMI_CHALLENGE_HARD_TIME_S", "5.5"))
    hard = min(hard_time_s, max(0.25, float(max_time_s) - elapsed_nn))
    soft = min(soft_time_s, hard * 0.78)

    res = search_position(
        board,
        root_priors=eff_root_priors,
        ply1_priors=None,
        max_depth=32,
        min_depth=min(int(depth), 6),
        soft_time_s=soft,
        hard_time_s=hard,
        max_nodes=0,
        root_prior_tiebreak_cp=10.0,
        on_progress=on_progress,
        root_active_experts=root_active_experts,
        search_experts=search_experts_list,
        cancel_event=cancel_event,
    )

    tree = _finalize_search_tree(
        res["root_children"],
        res["pv_uci"],
        float(res["score_cp"]),
        max_depth=min(int(res["depth"]), 4),
    )
    return (
        res["best_move"],
        list(res["pv"]),
        int(res["nodes"]),
        float(res["score_cp"]),
        tree,
    )


def _neural_alphabeta(
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    loops: int,
    depth: int,
    beam: int,
    root_candidates: list[tuple[chess.Move, float]],
    max_nodes: int = 4000,
    max_time_s: float = 20.0,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    root_active_experts: list[dict[str, Any]] | None = None,
    cancel_event: threading.Event | None = None,
    root_priors: dict[str, float] | None = None,
) -> tuple[chess.Move, list[str], int, float, dict[str, Any]]:
    """Iterative-deepening neural-guided negamax alpha-beta with quiescence & FEN policy cache."""
    if depth >= 6:
        return _challenge_hybrid_search(
            board=board,
            move_history=move_history,
            mimi_color=mimi_color,
            loops=loops,
            depth=depth,
            beam=beam,
            root_candidates=root_candidates,
            root_priors=root_priors,
            max_time_s=max_time_s,
            on_progress=on_progress,
            root_active_experts=root_active_experts,
            cancel_event=cancel_event,
        )
    nodes = [1]  # Count root node
    nn_evals = [0]
    work_board = board.copy(stack=False)
    work_hist = list(move_history)
    tree_max_depth = min(depth, 4)
    is_fen_mode = state.meta.get("mode") == "fen"
    policy_cache: dict[tuple[Any, ...], list[tuple[str, float]]] = {}
    t_start = time.perf_counter()
    cur_depth_ref = [1]
    search_expert_stats: dict[tuple[str, int], dict[str, Any]] = {}
    eval_by_uci: dict[str, str] = {}
    last_emit_t = [0.0]

    def _sorted_search_experts() -> list[dict[str, Any]]:
        return [
            dict(item)
            for item in sorted(
                search_expert_stats.values(),
                key=lambda item: (-int(item["hits"]), -float(item["max_gate"]), str(item["name"])),
            )
        ]

    class _BudgetExceeded(Exception):
        pass

    def negamax(
        b: chess.Board,
        hist: list[str],
        d: int,
        alpha: float,
        beta: float,
        ply: int,
        capture_depth: int,
    ) -> tuple[float, list[str], list[str], list[dict[str, Any]]]:
        if cancel_event is not None and cancel_event.is_set():
            raise _BudgetExceeded()
        if nodes[0] >= max_nodes:
            raise _BudgetExceeded()
        if cur_depth_ref[0] >= 2 and (time.perf_counter() - t_start) >= max_time_s:
            raise _BudgetExceeded()
        nodes[0] += 1

        if b.is_checkmate():
            return -10000.0 + float(ply), [], [], []
        if (
            b.is_stalemate()
            or b.is_insufficient_material()
            or b.can_claim_fifty_moves()
            or b.can_claim_threefold_repetition()
            or b.is_game_over()
        ):
            return 0.0, [], [], []
        if d <= 0:
            return _quiesce(b, alpha, beta, ply, 0), [], [], []

        cache_key: tuple[Any, ...] = (
            (b.board_fen(), b.turn, b.castling_rights, b.ep_square)
            if is_fen_mode
            else tuple(hist)
        )
        cached = policy_cache.get(cache_key)
        if cached is None:
            if on_progress is not None:
                legal_ids, legal_logits, node_experts = _policy_logits_with_routing(
                    b, hist, mimi_color, loops
                )
                for entry in node_experts:
                    name = str(entry["name"])
                    gen = int(entry.get("generation", 0))
                    gate = round(float(entry["gate"]), 4)
                    key = (name, gen)
                    existing = search_expert_stats.get(key)
                    if existing is None:
                        search_expert_stats[key] = {
                            "expert_id": entry.get("expert_id"),
                            "name": name,
                            "generation": gen,
                            "hits": 1,
                            "max_gate": gate,
                        }
                    else:
                        existing["hits"] += 1
                        if gate > existing["max_gate"]:
                            existing["max_gate"] = gate
            else:
                legal_ids, legal_logits = _policy_logits(b, hist, mimi_color, loops)
            nn_evals[0] += 1
            if not legal_ids:
                return _quiesce(b, alpha, beta, ply, 0), [], [], []
            probs = torch.softmax(legal_logits, dim=-1).tolist()
            selected = _select_candidates(
                b, legal_ids, probs, neural_k=beam, max_tactical_extras=2
            )
            cached = [(mv.uci(), p) for mv, p in selected]
            policy_cache[cache_key] = cached

        best_score = -1e9
        best_pv: list[str] = []
        best_pv_uci: list[str] = []
        child_nodes: list[dict[str, Any]] = []
        next_ply = ply + 1
        child_who = "mimi" if next_ply % 2 == 1 else "you"

        for uci, p_val in cached:
            mv = chess.Move.from_uci(uci)
            san = b.san(mv)
            b.push(mv)
            hist.append(uci)
            try:
                score, child_pv, child_pv_uci, grand_nodes = negamax(
                    b, hist, d - 1, -beta, -alpha, next_ply, capture_depth
                )
            finally:
                hist.pop()
                b.pop()
            score = -score
            if next_ply <= capture_depth:
                mimi_score = score if child_who == "mimi" else -score
                child_nodes.append(
                    {
                        "san": san,
                        "uci": uci,
                        "who": child_who,
                        "prob": max(0, min(100, int(round(float(p_val) * 100.0)))),
                        "ev": _format_ev(mimi_score),
                        "pv": False,
                        "children": grand_nodes if next_ply < capture_depth else [],
                    }
                )
            if score > best_score:
                best_score = score
                best_pv = [san, *child_pv]
                best_pv_uci = [uci, *child_pv_uci]
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best_score, best_pv, best_pv_uci, child_nodes

    ordered_roots = _augment_root_candidates(work_board, list(root_candidates), max_tactical_extras=3)
    root_san_by_uci = {mv.uci(): work_board.san(mv) for mv, _ in ordered_roots}

    def _build_candidates_snapshot(
        current_uci: str | None,
        cur_best_uci: str | None,
        evaluated_ucis: set[str],
    ) -> list[dict[str, Any]]:
        snap: list[dict[str, Any]] = []
        for r_mv, r_prob in ordered_roots[:6]:
            r_uci = r_mv.uci()
            if r_uci == current_uci:
                c_status = "evaluating"
            elif r_uci == cur_best_uci and (r_uci in evaluated_ucis or r_uci in eval_by_uci):
                c_status = "best"
            elif r_uci in evaluated_ucis:
                c_status = "done"
            else:
                c_status = "pending"
            snap.append(
                {
                    "uci": r_uci,
                    "san": root_san_by_uci[r_uci],
                    "prob": round(float(r_prob), 4),
                    "ev": eval_by_uci.get(r_uci),
                    "status": c_status,
                }
            )
        return snap

    def _emit_progress(
        cur_d: int,
        current_uci: str | None,
        current_san: str | None,
        cur_best_mv: chess.Move,
        cur_best_sc: float,
        cur_pv: list[str],
        cur_pv_uci: list[str],
        evaluated_ucis: set[str],
    ) -> None:
        if on_progress is None:
            return
        now = time.perf_counter()
        last_emit_t[0] = now
        cur_best_uci = cur_best_mv.uci()
        on_progress(
            {
                "depth": cur_d,
                "max_depth": depth,
                "current_uci": current_uci,
                "current_san": current_san,
                "best_uci": cur_best_uci,
                "best_san": root_san_by_uci[cur_best_uci],
                "eval_cp": round(float(cur_best_sc), 1) if cur_best_sc > -1e8 else None,
                "pv": list(cur_pv),
                "pv_uci": list(cur_pv_uci),
                "nodes": nodes[0],
                "ms": round((now - t_start) * 1000.0, 2),
                "candidates": _build_candidates_snapshot(current_uci, cur_best_uci, evaluated_ucis),
                "active_experts": list(root_active_experts) if root_active_experts else [],
                "search_experts": _sorted_search_experts(),
            }
        )

    best_move = ordered_roots[0][0]
    best_score = -1e9
    best_pv: list[str] = [work_board.san(best_move)]
    best_pv_uci: list[str] = [best_move.uci()]
    best_tree_children: list[dict[str, Any]] = []
    completed_depth = 0

    for cur_depth in range(1, depth + 1):
        cur_depth_ref[0] = cur_depth
        iter_best_move = ordered_roots[0][0]
        iter_best_score = -1e9
        iter_best_rank = -1e9
        iter_best_pv: list[str] = [work_board.san(iter_best_move)]
        iter_best_pv_uci: list[str] = [iter_best_move.uci()]
        iter_children: list[dict[str, Any]] = []
        evaluated_ucis: set[str] = set()
        capture_depth = min(cur_depth, tree_max_depth)
        beta = 1e9
        try:
            for cand_idx, (mv, prob) in enumerate(ordered_roots):
                if cancel_event is not None and cancel_event.is_set():
                    raise _BudgetExceeded()
                san = work_board.san(mv)
                uci = mv.uci()
                if on_progress is not None and (
                    cand_idx == 0 or (time.perf_counter() - last_emit_t[0]) >= 0.04
                ):
                    if iter_best_score > -1e8:
                        _emit_progress(
                            cur_depth,
                            uci,
                            san,
                            iter_best_move,
                            iter_best_score,
                            iter_best_pv,
                            iter_best_pv_uci,
                            evaluated_ucis,
                        )
                    else:
                        _emit_progress(
                            cur_depth,
                            uci,
                            san,
                            best_move,
                            best_score,
                            best_pv,
                            best_pv_uci,
                            evaluated_ucis,
                        )
                prior_bonus = _ROOT_PRIOR_TIEBREAK_CP * float(prob)
                if iter_best_rank <= -1e8:
                    move_alpha = -1e9
                elif abs(iter_best_rank) >= 9000.0:
                    move_alpha = iter_best_rank
                else:
                    move_alpha = iter_best_rank - prior_bonus
                work_board.push(mv)
                work_hist.append(uci)
                try:
                    score, child_pv, child_pv_uci, grand_nodes = negamax(
                        work_board, work_hist, cur_depth - 1, -beta, -move_alpha, 1, capture_depth
                    )
                finally:
                    work_hist.pop()
                    work_board.pop()
                score = -score
                rank_score = score + (prior_bonus if abs(score) < 9000.0 else 0.0)
                eval_by_uci[uci] = _format_ev(score)
                evaluated_ucis.add(uci)
                iter_children.append(
                    {
                        "san": san,
                        "uci": uci,
                        "who": "mimi",
                        "prob": max(0, min(100, int(round(float(prob) * 100.0)))),
                        "ev": _format_ev(score),
                        "pv": False,
                        "children": grand_nodes if capture_depth > 1 else [],
                    }
                )
                improved = rank_score > iter_best_rank
                if improved:
                    iter_best_rank = rank_score
                    iter_best_score = score
                    iter_best_move = mv
                    iter_best_pv = [san, *child_pv]
                    iter_best_pv_uci = [uci, *child_pv_uci]
                if on_progress is not None and (
                    improved or (time.perf_counter() - last_emit_t[0]) >= 0.04
                ):
                    _emit_progress(
                        cur_depth,
                        None,
                        None,
                        iter_best_move,
                        iter_best_score,
                        iter_best_pv,
                        iter_best_pv_uci,
                        evaluated_ucis,
                    )
        except _BudgetExceeded:
            if cur_depth == 1 and iter_best_score > -1e8:
                best_move, best_pv, best_pv_uci, best_score = (
                    iter_best_move,
                    iter_best_pv,
                    iter_best_pv_uci,
                    iter_best_score,
                )
                best_tree_children = iter_children
                completed_depth = 1
            break

        best_move, best_pv, best_pv_uci, best_score = (
            iter_best_move,
            iter_best_pv,
            iter_best_pv_uci,
            iter_best_score,
        )
        best_tree_children = iter_children
        completed_depth = cur_depth
        # Move PV best move to front for stronger alpha-beta pruning on next iteration
        ordered_roots = sorted(ordered_roots, key=lambda item: item[0] != best_move)
        if on_progress is not None:
            _emit_progress(
                cur_depth,
                None,
                None,
                best_move,
                best_score,
                best_pv,
                best_pv_uci,
                evaluated_ucis,
            )
        if (
            abs(best_score) >= 9000.0
            or nodes[0] >= max_nodes
            or (cur_depth >= 2 and (time.perf_counter() - t_start) >= max_time_s)
        ):
            break

    tree = _finalize_search_tree(
        best_tree_children,
        best_pv_uci,
        best_score if best_score > -1e8 else 0.0,
        max_depth=min(completed_depth, 4),
    )
    return best_move, best_pv, nodes[0], best_score, tree


def search_move_for_model(
    model: Any,
    board: chess.Board,
    move_history: list[str],
    mimi_color: str,
    *,
    depth: int = 2,
    beam: int = 3,
    loops: int = 4,
    max_nodes: int = 4000,
    max_time_s: float = 20.0,
) -> tuple[chess.Move, float]:
    """Run Mimi's neural policy + optional alpha-beta search for an explicit model."""
    swapped = state.model is not model
    prev_model = state.model
    prev_meta = state.meta
    if swapped:
        state.model = model
        state.meta = {"mode": "fen"}
    try:
        t0 = time.perf_counter()
        legal_ids, legal_logits = _policy_logits(board, move_history, mimi_color, loops)
        if not legal_ids:
            raise ValueError("Board has no legal moves")
        if int(depth) > 0:
            raw_probs = torch.softmax(legal_logits, dim=-1).tolist()
            root_priors = {
                ID_TO_MOVE[tok_id]: float(p)
                for tok_id, p in zip(legal_ids, raw_probs)
            }
            root_cands = _select_candidates(
                board,
                legal_ids,
                raw_probs,
                neural_k=max(int(beam), 5),
                max_tactical_extras=3,
            )
            best_mv, _, _, _, _ = _neural_alphabeta(
                board=board,
                move_history=move_history,
                mimi_color=mimi_color,
                loops=loops,
                depth=int(depth),
                beam=int(beam),
                root_candidates=root_cands,
                max_nodes=max_nodes,
                max_time_s=max_time_s,
                root_priors=root_priors,
            )
        else:
            best_idx = int(torch.argmax(legal_logits).item())
            best_mv = chess.Move.from_uci(ID_TO_MOVE[legal_ids[best_idx]])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_mv, elapsed_ms
    finally:
        if swapped:
            state.model = prev_model
            state.meta = prev_meta


def _replay_board(moves: list[str]) -> tuple[chess.Board, list[str]]:
    board = chess.Board()
    san_history: list[str] = []
    for idx, raw in enumerate(moves):
        uci = raw.strip().lower()
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid UCI move at ply {idx}: {raw!r}") from exc
        if mv not in board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move at ply {idx}: {uci!r}")
        san_history.append(board.san(mv))
        board.push(mv)
    return board, san_history


def _game_status(board: chess.Board) -> tuple[str, str | None]:
    if board.is_checkmate():
        winner = "black" if board.turn == chess.WHITE else "white"
        return "checkmate", winner
    if board.is_stalemate():
        return "stalemate", "draw"
    if board.is_insufficient_material():
        return "insufficient_material", "draw"
    if board.can_claim_fifty_moves():
        return "fifty_moves", "draw"
    if board.can_claim_threefold_repetition():
        return "threefold_repetition", "draw"
    if board.is_game_over():
        return "draw", "draw"
    return "ongoing", None


def _serialize_legal_moves(board: chess.Board) -> list[dict[str, Any]]:
    out = []
    for mv in board.legal_moves:
        uci = mv.uci()
        out.append(
            {
                "uci": uci,
                "from": uci[:2],
                "to": uci[2:4],
                "promotion": uci[4:] or None,
                "san": board.san(mv),
            }
        )
    return out


@app.get("/")
async def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(html_path)


@app.get("/api/health")
async def health():
    if state.model is None:
        brain = None
    elif hasattr(state.model, "brain_summary"):
        brain = state.model.brain_summary()
    else:
        base_params = int(
            state.meta.get("params", sum(p.numel() for p in state.model.parameters()))
        )
        brain = {
            "architecture": "v2_looped_decoder",
            "base_params": base_params,
            "expert_params": 0,
            "total_params": base_params,
            "active_params_upper_bound": base_params,
            "expert_count": 0,
            "top_k": 0,
            "experts": [],
        }
    return {
        "status": "ok",
        "mode": "model" if state.model is not None else "demo",
        "model_loaded": state.model is not None,
        "model_path": str(state.model_path),
        "vocab_size": VOCAB_SIZE,
        "config": state.model.cfg.dict() if state.model is not None else None,
        "meta": state.meta if state.model is not None else None,
        "brain": brain,
        "stockfish_available": _find_stockfish_binary() is not None,
    }


@app.post("/api/state")
def board_state(req: BoardRequest):
    board, san_history = _replay_board(req.moves)
    status, winner = _game_status(board)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "status": status,
        "winner": winner,
        "in_check": board.is_check(),
        "san_history": san_history,
        "legal_moves": _serialize_legal_moves(board),
    }


@app.post("/api/move")
def make_move(req: MoveRequest):
    board, san_history = _replay_board(req.moves)
    status, winner = _game_status(board)
    if status != "ongoing":
        return {
            "uci": None,
            "san": None,
            "fen": board.fen(),
            "status": status,
            "winner": winner,
            "in_check": board.is_check(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "ms": 0.0,
            "loops": req.loops,
            "depth": req.depth,
            "nodes": 0,
            "pv": [],
            "eval_cp": None,
            "mode": "model" if state.model is not None else "demo",
            "top_k": [],
            "tree": None,
            "legal_moves": [],
            "san_history": san_history,
            "active_experts": [],
        }

    legal_ids = legal_move_ids(board)
    if not legal_ids:
        raise HTTPException(status_code=400, detail="No legal moves available")

    t0 = time.perf_counter()
    nodes_searched = 1
    pv_san: list[str] = []
    eval_cp: float | None = None
    search_tree: dict[str, Any] | None = None
    active_experts: list[dict[str, Any]] = []

    if state.model is not None:
        legal_ids, legal_logits, active_experts = _policy_logits_with_routing(
            board, req.moves, req.mimi_color, req.loops
        )

        if req.temp <= 1e-5:
            probs = torch.softmax(legal_logits, dim=-1)
        else:
            probs = torch.softmax(legal_logits / req.temp, dim=-1)

        k = min(3, len(legal_ids))
        top_vals, top_pos = torch.topk(probs, k=k)
        top_k = []
        for p_val, pos_idx in zip(top_vals.tolist(), top_pos.tolist()):
            u = ID_TO_MOVE[legal_ids[pos_idx]]
            mv_obj = chess.Move.from_uci(u)
            top_k.append({"uci": u, "san": board.san(mv_obj), "prob": round(float(p_val), 4)})

        if req.depth > 0:
            raw_probs = torch.softmax(legal_logits, dim=-1).tolist()
            root_priors = {
                ID_TO_MOVE[tok_id]: float(p)
                for tok_id, p in zip(legal_ids, raw_probs)
            }
            root_cands = _select_candidates(
                board,
                legal_ids,
                raw_probs,
                neural_k=max(req.beam, 5),
                max_tactical_extras=3,
            )
            best_mv, pv_san, nodes_searched, score_cp, search_tree = _neural_alphabeta(
                board=board,
                move_history=req.moves,
                mimi_color=req.mimi_color,
                loops=req.loops,
                depth=req.depth,
                beam=req.beam,
                root_candidates=root_cands,
                root_priors=root_priors,
            )
            chosen_uci = best_mv.uci()
            eval_cp = round(float(score_cp), 1)
        else:
            if req.temp <= 1e-5:
                chosen_idx = int(torch.argmax(legal_logits).item())
            else:
                chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
            chosen_token_id = legal_ids[chosen_idx]
            chosen_uci = ID_TO_MOVE[chosen_token_id]
            chosen_prob = float(probs[chosen_idx].item())
            search_tree = _build_shallow_tree(board, top_k, chosen_uci, chosen_prob)
        mode = "model"
    else:
        # Random-legal-move demo mode when model.pt is not yet deployed
        legal_moves = list(board.legal_moves)
        chosen_mv = random.choice(legal_moves)
        chosen_uci = chosen_mv.uci()
        sample_moves = [chosen_mv] + [m for m in legal_moves if m != chosen_mv]
        random.shuffle(sample_moves[1:])
        k = min(3, len(sample_moves))
        uniform_p = round(1.0 / len(legal_moves), 4)
        top_k = [
            {"uci": m.uci(), "san": board.san(m), "prob": uniform_p}
            for m in sample_moves[:k]
        ]
        search_tree = _build_shallow_tree(board, top_k, chosen_uci, uniform_p)
        mode = "demo"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    chosen_move = chess.Move.from_uci(chosen_uci)
    chosen_san = board.san(chosen_move)
    if not pv_san:
        pv_san = [chosen_san]
    board.push(chosen_move)
    san_history.append(chosen_san)
    status, winner = _game_status(board)

    return {
        "uci": chosen_uci,
        "san": chosen_san,
        "fen": board.fen(),
        "status": status,
        "winner": winner,
        "in_check": board.is_check(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "ms": round(elapsed_ms, 2),
        "loops": req.loops,
        "depth": req.depth,
        "nodes": nodes_searched,
        "pv": pv_san,
        "eval_cp": eval_cp,
        "mode": mode,
        "top_k": top_k,
        "tree": search_tree,
        "legal_moves": _serialize_legal_moves(board),
        "san_history": san_history,
        "active_experts": active_experts,
    }


def _format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


@app.post("/api/move/stream")
async def make_move_stream(req: MoveRequest, request: Request):
    board, san_history = _replay_board(req.moves)
    status, winner = _game_status(board)
    sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

    if status != "ongoing":
        terminal_payload = {
            "uci": None,
            "san": None,
            "fen": board.fen(),
            "status": status,
            "winner": winner,
            "in_check": board.is_check(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "ms": 0.0,
            "loops": req.loops,
            "depth": req.depth,
            "nodes": 0,
            "pv": [],
            "eval_cp": None,
            "mode": "model" if state.model is not None else "demo",
            "top_k": [],
            "tree": None,
            "legal_moves": [],
            "san_history": san_history,
            "active_experts": [],
            "search_experts": [],
        }

        async def _terminal_gen():
            yield _format_sse_event("done", terminal_payload)

        return StreamingResponse(
            _terminal_gen(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    legal_ids = legal_move_ids(board)
    if not legal_ids:
        raise HTTPException(status_code=400, detail="No legal moves available")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    cancel_event = threading.Event()

    def _enqueue(item: tuple[str, dict[str, Any]] | None) -> None:
        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass

    def _worker() -> None:
        try:
            t0 = time.perf_counter()
            nodes_searched = 1
            pv_san: list[str] = []
            eval_cp: float | None = None
            search_tree: dict[str, Any] | None = None
            active_experts: list[dict[str, Any]] = []
            latest_search_experts: list[dict[str, Any]] = []

            if state.model is not None:
                mode = "model"
                w_legal_ids, legal_logits, active_experts = _policy_logits_with_routing(
                    board, req.moves, req.mimi_color, req.loops
                )

                if req.temp <= 1e-5:
                    probs = torch.softmax(legal_logits, dim=-1)
                else:
                    probs = torch.softmax(legal_logits / req.temp, dim=-1)

                k = min(3, len(w_legal_ids))
                top_vals, top_pos = torch.topk(probs, k=k)
                top_k = []
                for p_val, pos_idx in zip(top_vals.tolist(), top_pos.tolist()):
                    u = ID_TO_MOVE[w_legal_ids[pos_idx]]
                    mv_obj = chess.Move.from_uci(u)
                    top_k.append({"uci": u, "san": board.san(mv_obj), "prob": round(float(p_val), 4)})

                if req.depth > 0:
                    raw_probs = torch.softmax(legal_logits, dim=-1).tolist()
                    root_priors = {
                        ID_TO_MOVE[tok_id]: float(p)
                        for tok_id, p in zip(w_legal_ids, raw_probs)
                    }
                    root_cands = _select_candidates(
                        board,
                        w_legal_ids,
                        raw_probs,
                        neural_k=max(req.beam, 5),
                        max_tactical_extras=3,
                    )
                    ordered_roots = _augment_root_candidates(
                        board, list(root_cands), max_tactical_extras=3
                    )
                    start_candidates = [
                        {
                            "uci": mv.uci(),
                            "san": board.san(mv),
                            "prob": round(float(p), 4),
                            "ev": None,
                            "status": "pending",
                        }
                        for mv, p in ordered_roots[:6]
                    ]
                    _enqueue(
                        (
                            "start",
                            {
                                "mode": mode,
                                "depth": req.depth,
                                "loops": req.loops,
                                "active_experts": active_experts,
                                "top_k": top_k,
                                "candidates": start_candidates,
                            },
                        )
                    )

                    def _on_progress(ev: dict[str, Any]) -> None:
                        nonlocal latest_search_experts
                        latest_search_experts = list(ev.get("search_experts", []))
                        _enqueue(("progress", ev))

                    best_mv, pv_san, nodes_searched, score_cp, search_tree = _neural_alphabeta(
                        board=board,
                        move_history=req.moves,
                        mimi_color=req.mimi_color,
                        loops=req.loops,
                        depth=req.depth,
                        beam=req.beam,
                        root_candidates=root_cands,
                        on_progress=_on_progress,
                        root_active_experts=active_experts,
                        cancel_event=cancel_event,
                        root_priors=root_priors,
                    )
                    chosen_uci = best_mv.uci()
                    eval_cp = round(float(score_cp), 1) if score_cp > -1e8 else None
                else:
                    start_candidates = [
                        {
                            "uci": item["uci"],
                            "san": item["san"],
                            "prob": item["prob"],
                            "ev": None,
                            "status": "pending",
                        }
                        for item in top_k[:6]
                    ]
                    _enqueue(
                        (
                            "start",
                            {
                                "mode": mode,
                                "depth": req.depth,
                                "loops": req.loops,
                                "active_experts": active_experts,
                                "top_k": top_k,
                                "candidates": start_candidates,
                            },
                        )
                    )
                    if req.temp <= 1e-5:
                        chosen_idx = int(torch.argmax(legal_logits).item())
                    else:
                        chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
                    chosen_token_id = w_legal_ids[chosen_idx]
                    chosen_uci = ID_TO_MOVE[chosen_token_id]
                    chosen_prob = float(probs[chosen_idx].item())
                    search_tree = _build_shallow_tree(board, top_k, chosen_uci, chosen_prob)
            else:
                mode = "demo"
                legal_moves = list(board.legal_moves)
                chosen_mv = random.choice(legal_moves)
                chosen_uci = chosen_mv.uci()
                others = [m for m in legal_moves if m != chosen_mv]
                random.shuffle(others)
                sample_moves = [chosen_mv, *others]
                k = min(3, len(sample_moves))
                uniform_p = round(1.0 / len(legal_moves), 4)
                top_k = [
                    {"uci": m.uci(), "san": board.san(m), "prob": uniform_p}
                    for m in sample_moves[:k]
                ]
                start_candidates = [
                    {
                        "uci": item["uci"],
                        "san": item["san"],
                        "prob": item["prob"],
                        "ev": None,
                        "status": "pending",
                    }
                    for item in top_k[:6]
                ]
                _enqueue(
                    (
                        "start",
                        {
                            "mode": mode,
                            "depth": req.depth,
                            "loops": req.loops,
                            "active_experts": active_experts,
                            "top_k": top_k,
                            "candidates": start_candidates,
                        },
                    )
                )
                search_tree = _build_shallow_tree(board, top_k, chosen_uci, uniform_p)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            chosen_move = chess.Move.from_uci(chosen_uci)
            chosen_san = board.san(chosen_move)
            if not pv_san:
                pv_san = [chosen_san]
            board.push(chosen_move)
            san_history.append(chosen_san)
            final_status, final_winner = _game_status(board)

            done_payload = {
                "uci": chosen_uci,
                "san": chosen_san,
                "fen": board.fen(),
                "status": final_status,
                "winner": final_winner,
                "in_check": board.is_check(),
                "turn": "white" if board.turn == chess.WHITE else "black",
                "ms": round(elapsed_ms, 2),
                "loops": req.loops,
                "depth": req.depth,
                "nodes": nodes_searched,
                "pv": pv_san,
                "eval_cp": eval_cp,
                "mode": mode,
                "top_k": top_k,
                "tree": search_tree,
                "legal_moves": _serialize_legal_moves(board),
                "san_history": san_history,
                "active_experts": active_experts,
                "search_experts": latest_search_experts,
            }
            if cancel_event.is_set():
                return
            _enqueue(("done", done_payload))
        except Exception as exc:
            _enqueue(("error", {"detail": str(exc)}))
        finally:
            _enqueue(None)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    async def _event_stream():
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    continue
                if item is None:
                    break
                event_name, payload = item
                yield _format_sse_event(event_name, payload)
                if await request.is_disconnected():
                    cancel_event.set()
                    break
        finally:
            cancel_event.set()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers=sse_headers,
    )


@app.post("/api/stockfish/move")
def stockfish_move(req: StockfishMoveRequest):
    global _sf_game_token, _sf_last_moves

    board, san_history = _replay_board(req.moves)
    status, winner = _game_status(board)
    if status != "ongoing":
        return {
            "uci": None,
            "san": None,
            "fen": board.fen(),
            "status": status,
            "winner": winner,
            "in_check": board.is_check(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "ms": 0.0,
            "elo": req.elo,
            "max_strength": req.max_strength,
            "legal_moves": [],
            "san_history": san_history,
            "engine": "native_stockfish",
        }

    sf_path = _find_stockfish_binary()
    if sf_path is None:
        raise HTTPException(
            status_code=503,
            detail="Native Stockfish binary not configured on server",
        )

    t0 = time.perf_counter()
    limit = chess.engine.Limit(time=req.time_ms / 1000.0)
    op_timeout_s = max(_SF_MIN_OP_TIMEOUT_S, (req.time_ms / 1000.0) + _SF_OP_TIMEOUT_OVERHEAD_S)
    lock_timeout_s = max(_SF_LOCK_TIMEOUT_S, op_timeout_s)
    play_result: chess.engine.PlayResult | None = None
    configured_elo = int(req.elo)

    if not _sf_lock.acquire(timeout=lock_timeout_s):
        raise HTTPException(
            status_code=503,
            detail="Stockfish engine is busy",
        )

    try:
        is_continuation = (
            _sf_last_moves is not None
            and len(req.moves) >= len(_sf_last_moves)
            and req.moves[: len(_sf_last_moves)] == _sf_last_moves
            and len(req.moves) > 0
        )
        if not is_continuation:
            _sf_game_token = object()
        game_token = _sf_game_token

        for attempt in range(2):
            try:
                engine = _get_stockfish_engine_unlocked(sf_path)
            except (chess.engine.EngineError, OSError, EOFError) as exc:
                _close_stockfish_engine_unlocked()
                raise HTTPException(
                    status_code=503,
                    detail=f"Failed to start Stockfish engine: {exc}",
                ) from exc
            try:
                options = _build_stockfish_options(engine, req.elo, req.max_strength)
                configured_elo = int(options["UCI_Elo"]) if "UCI_Elo" in options else int(req.elo)
                play_result = _run_stockfish_play_with_timeout(
                    engine,
                    options,
                    board,
                    limit,
                    timeout_s=op_timeout_s,
                    game=game_token,
                )
                break
            except TimeoutError as exc:
                _close_stockfish_engine_unlocked(force=True)
                raise HTTPException(
                    status_code=503,
                    detail=f"Stockfish engine timed out: {exc}",
                ) from exc
            except (chess.engine.EngineError, OSError, EOFError) as exc:
                _close_stockfish_engine_unlocked()
                if attempt == 0:
                    continue
                raise HTTPException(
                    status_code=503,
                    detail=f"Stockfish engine error: {exc}",
                ) from exc

        chosen_move = play_result.move if play_result is not None else None
        if chosen_move is None or chosen_move not in board.legal_moves:
            _close_stockfish_engine_unlocked()
            raise HTTPException(
                status_code=503,
                detail="Stockfish engine returned no legal move",
            )

        _sf_last_moves = [*req.moves, chosen_move.uci()]
    finally:
        _sf_lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    chosen_uci = chosen_move.uci()
    chosen_san = board.san(chosen_move)
    board.push(chosen_move)
    san_history.append(chosen_san)
    final_status, final_winner = _game_status(board)

    return {
        "uci": chosen_uci,
        "san": chosen_san,
        "fen": board.fen(),
        "status": final_status,
        "winner": final_winner,
        "in_check": board.is_check(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "ms": round(elapsed_ms, 2),
        "elo": configured_elo,
        "max_strength": req.max_strength,
        "legal_moves": _serialize_legal_moves(board),
        "san_history": san_history,
        "engine": "native_stockfish",
    }
