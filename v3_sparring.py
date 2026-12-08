"""Stockfish sparring & blunder-mining module for Mimi-Chess v3."""

from __future__ import annotations

import importlib
import inspect
import math
import multiprocessing
import queue
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import chess
import chess.engine
import torch

from chess_vocab import ID_TO_MOVE, MOVE_TO_ID, encode_fen_prompt, legal_move_ids

MATE_SCORE_CP = 10000.0
MIN_STOCKFISH_ELO = 1320

# Exact 6 balanced 4-ply openings matching bench/elo_gauntlet.py
OPENINGS: list[tuple[str, list[str]]] = [
    ("Italian/Open", ["e2e4", "e7e5", "g1f3", "b8c6"]),
    ("Sicilian", ["e2e4", "c7c5", "g1f3", "d7d6"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("French", ["e2e4", "e7e6", "d2d4", "d7d5"]),
    ("Caro-Kann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("KID", ["d2d4", "g8f6", "c2c4", "g7g6"]),
]

# 24 balanced, distinct, 4-ply tournament openings for diverse sparring & distillation
DIVERSE_OPENINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Italian/Open", ("e2e4", "e7e5", "g1f3", "b8c6")),
    ("Sicilian Najdorf/Open", ("e2e4", "c7c5", "g1f3", "d7d6")),
    ("Sicilian Classical", ("e2e4", "c7c5", "g1f3", "b8c6")),
    ("Sicilian Kan/Taimanov", ("e2e4", "c7c5", "g1f3", "e7e6")),
    ("French Defense", ("e2e4", "e7e6", "d2d4", "d7d5")),
    ("Caro-Kann Defense", ("e2e4", "c7c6", "d2d4", "d7d5")),
    ("Petroff Defense", ("e2e4", "e7e5", "g1f3", "g8f6")),
    ("Philidor Defense", ("e2e4", "e7e5", "g1f3", "d7d6")),
    ("Vienna Game", ("e2e4", "e7e5", "b1c3", "g8f6")),
    ("Scandinavian Defense", ("e2e4", "d7d5", "e4d5", "d8d5")),
    ("Pirc Defense", ("e2e4", "d7d6", "d2d4", "g8f6")),
    ("Alekhine Defense", ("e2e4", "g8f6", "e4e5", "f6d5")),
    ("Queens Gambit Declined", ("d2d4", "d7d5", "c2c4", "e7e6")),
    ("Slav Defense", ("d2d4", "d7d5", "c2c4", "c7c6")),
    ("Queens Gambit Accepted", ("d2d4", "d7d5", "c2c4", "d5c4")),
    ("London System", ("d2d4", "d7d5", "c1f4", "g8f6")),
    ("Kings Indian Defense", ("d2d4", "g8f6", "c2c4", "g7g6")),
    ("Nimzo/Queens Indian", ("d2d4", "g8f6", "c2c4", "e7e6")),
    ("Benoni/Modern Benoni", ("d2d4", "g8f6", "c2c4", "c7c5")),
    ("Dutch Defense", ("d2d4", "f7f5", "g2g3", "g8f6")),
    ("English Symmetrical", ("c2c4", "c7c5", "b1c3", "b8c6")),
    ("English Reversed Sicilian", ("c2c4", "e7e5", "b1c3", "g8f6")),
    ("Reti Opening", ("g1f3", "d7d5", "c2c4", "e7e6")),
    ("Catalan/Kings Indian Attack", ("g1f3", "g8f6", "g2g3", "d7d5")),
)


@dataclass
class EngineAnalysis:
    """Engine evaluation of a position from the side-to-move's POV."""

    best_move_uci: str
    score_cp: float
    top_moves: list[tuple[str, float]] = field(default_factory=list)


@runtime_checkable
class EngineAdapter(Protocol):
    """Minimal engine interface so unit tests can mock Stockfish."""

    def configure(
        self,
        elo: int | None = None,
        skill_level: int | None = None,
    ) -> None: ...

    def play(self, board: chess.Board, time_limit_s: float) -> chess.Move: ...

    def analyze(self, board: chess.Board, time_limit_s: float) -> EngineAnalysis: ...

    def close(self) -> None: ...


class StockfishEngine:
    """Thin UCI wrapper around Stockfish with strength control and full-strength analysis."""

    def __init__(
        self,
        stockfish_path: str | Path,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        self._path = Path(stockfish_path)
        self._threads = int(threads)
        self._hash_mb = int(hash_mb)
        self._elo: int | None = None
        self._skill_level: int | None = None
        self._engine: chess.engine.SimpleEngine | None = (
            chess.engine.SimpleEngine.popen_uci(str(self._path))
        )
        self._engine.configure({"Threads": self._threads, "Hash": self._hash_mb})

    def __enter__(self) -> StockfishEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            raise RuntimeError("StockfishEngine has already been closed")
        return self._engine

    def _apply_strength(
        self,
        engine: chess.engine.SimpleEngine,
        elo: int | None,
        skill_level: int | None,
    ) -> None:
        if elo is not None:
            clamped_elo = max(MIN_STOCKFISH_ELO, int(elo))
            engine.configure(
                {
                    "UCI_LimitStrength": True,
                    "UCI_Elo": clamped_elo,
                    "Threads": self._threads,
                    "Hash": self._hash_mb,
                }
            )
        elif skill_level is not None:
            clamped_skill = max(0, min(20, int(skill_level)))
            engine.configure(
                {
                    "UCI_LimitStrength": False,
                    "Skill Level": clamped_skill,
                    "Threads": self._threads,
                    "Hash": self._hash_mb,
                }
            )
        else:
            engine.configure(
                {
                    "UCI_LimitStrength": False,
                    "Skill Level": 20,
                    "Threads": self._threads,
                    "Hash": self._hash_mb,
                }
            )

    def configure(
        self,
        elo: int | None = None,
        skill_level: int | None = None,
    ) -> None:
        engine = self._require_engine()
        self._elo = max(MIN_STOCKFISH_ELO, int(elo)) if elo is not None else None
        self._skill_level = (
            max(0, min(20, int(skill_level))) if (elo is None and skill_level is not None) else None
        )
        self._apply_strength(engine, self._elo, self._skill_level)

    def play(self, board: chess.Board, time_limit_s: float) -> chess.Move:
        engine = self._require_engine()
        res = engine.play(board, chess.engine.Limit(time=float(time_limit_s)))
        if res.move is None:
            raise RuntimeError(f"Stockfish returned no move for FEN: {board.fen()}")
        return res.move

    def analyze(
        self,
        board: chess.Board,
        time_limit_s: float,
        multipv: int = 1,
    ) -> EngineAnalysis:
        engine = self._require_engine()
        k = max(1, int(multipv))
        restore_strength = self._elo is not None or self._skill_level is not None
        if restore_strength:
            self._apply_strength(engine, elo=None, skill_level=None)
        try:
            if k > 1:
                raw = engine.analyse(
                    board,
                    chess.engine.Limit(time=float(time_limit_s)),
                    multipv=k,
                )
            else:
                raw = engine.analyse(
                    board,
                    chess.engine.Limit(time=float(time_limit_s)),
                )
        finally:
            if restore_strength:
                self._apply_strength(engine, self._elo, self._skill_level)

        infos = raw if isinstance(raw, list) else [raw]
        parsed: list[tuple[str, float]] = []
        seen_ucis: set[str] = set()
        first_score_cp = 0.0

        for idx, info in enumerate(infos):
            score_obj = info.get("score")
            if score_obj is None:
                cp = 0.0
            else:
                cp_val = score_obj.pov(board.turn).score(mate_score=int(MATE_SCORE_CP))
                cp = float(cp_val if cp_val is not None else 0.0)
            if idx == 0:
                first_score_cp = cp

            pv = info.get("pv") or []
            if pv:
                uci = pv[0].uci()
                if uci not in seen_ucis:
                    seen_ucis.add(uci)
                    parsed.append((uci, cp))

        if parsed:
            best_move_uci, score_cp = parsed[0]
        else:
            score_cp = first_score_cp
            legal = list(board.legal_moves)
            best_move_uci = legal[0].uci() if legal else ""

        top_moves = parsed if k > 1 else []
        return EngineAnalysis(
            best_move_uci=best_move_uci,
            score_cp=score_cp,
            top_moves=top_moves,
        )

    def clone_factory(self) -> Callable[[], StockfishEngine]:
        """Return a zero-arg factory that spawns an identically configured StockfishEngine."""
        path = self._path
        threads = self._threads
        hash_mb = self._hash_mb
        elo = self._elo
        skill_level = self._skill_level

        def _make() -> StockfishEngine:
            clone = StockfishEngine(path, threads=threads, hash_mb=hash_mb)
            if elo is not None or skill_level is not None:
                try:
                    clone.configure(elo=elo, skill_level=skill_level)
                except Exception:
                    clone.close()
                    raise
            return clone

        return _make

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            finally:
                self._engine = None


def classify_phase(board: chess.Board, ply: int) -> str:
    """Deterministically classify a position into opening, middlegame, or endgame."""
    non_pawn_pieces = 0
    for piece in board.piece_map().values():
        if piece.piece_type not in (chess.PAWN, chess.KING):
            non_pawn_pieces += 1
    if non_pawn_pieces <= 6:
        return "endgame"
    if ply < 16 and non_pawn_pieces >= 10:
        return "opening"
    return "middlegame"


@dataclass
class BlunderExample:
    """A mined blunder position where Mimi's move lost >= blunder_cp centipawns."""

    fen: str
    mimi_move_uci: str
    best_move_uci: str
    cp_loss: float
    eval_before_cp: float
    eval_after_cp: float
    game_idx: int
    ply: int
    phase: str
    top_moves: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlunderExample:
        raw_top = data.get("top_moves") or []
        top_moves = [
            (str(item[0]), float(item[1]))
            for item in raw_top
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]
        return cls(
            fen=str(data["fen"]),
            mimi_move_uci=str(data["mimi_move_uci"]),
            best_move_uci=str(data["best_move_uci"]),
            cp_loss=float(data["cp_loss"]),
            eval_before_cp=float(data["eval_before_cp"]),
            eval_after_cp=float(data["eval_after_cp"]),
            game_idx=int(data["game_idx"]),
            ply=int(data["ply"]),
            phase=str(data["phase"]),
            top_moves=top_moves,
        )


@dataclass
class SparringGameResult:
    """Outcome and mined blunders from a single sparring game."""

    game_idx: int
    opening: str
    mimi_color: str
    result: str  # "win" | "draw" | "loss"
    score: float
    termination: str
    plies: int
    mimi_moves: int
    avg_ms: float
    blunders: list[BlunderExample] = field(default_factory=list)
    moves_uci: list[str] = field(default_factory=list)
    analyzed_positions: list[BlunderExample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_idx": self.game_idx,
            "opening": self.opening,
            "mimi_color": self.mimi_color,
            "result": self.result,
            "score": self.score,
            "termination": self.termination,
            "plies": self.plies,
            "mimi_moves": self.mimi_moves,
            "avg_ms": self.avg_ms,
            "blunders": [b.to_dict() for b in self.blunders],
            "moves_uci": list(self.moves_uci),
            "analyzed_positions": [b.to_dict() for b in self.analyzed_positions],
        }


@dataclass
class SparringSummary:
    """Aggregated results and mined blunders from a sparring match."""

    games: list[SparringGameResult]
    wins: int
    draws: int
    losses: int
    score: float
    score_pct: float
    blunders: list[BlunderExample]
    blunder_rate: float
    avg_ms_per_move: float
    est_elo: float | None
    elo_clamped: bool
    opp_elo: int | None
    analyzed_positions: list[BlunderExample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "games": [g.to_dict() for g in self.games],
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "score": self.score,
            "score_pct": self.score_pct,
            "blunders": [b.to_dict() for b in self.blunders],
            "blunder_rate": self.blunder_rate,
            "avg_ms_per_move": self.avg_ms_per_move,
            "est_elo": self.est_elo,
            "elo_clamped": self.elo_clamped,
            "opp_elo": self.opp_elo,
            "analyzed_positions": [b.to_dict() for b in self.analyzed_positions],
        }


def logistic_elo(opp_elo: float, score_pct: float, n_games: int) -> tuple[float, bool]:
    """Compute logistic Elo estimate; clamp cleanly if 0% or 100%."""
    clamped = False
    p = float(score_pct)
    if p <= 0.0:
        p = 0.5 / (n_games + 1)
        clamped = True
    elif p >= 1.0:
        p = 1.0 - 0.5 / (n_games + 1)
        clamped = True
    est = float(opp_elo) - 400.0 * math.log10(1.0 / p - 1.0)
    return est, clamped


def mle_elo(matchups: list[tuple[float, float, int]]) -> float | None:
    """Compute maximum-likelihood Elo across multiple rated opponents (opp_elo, total_score, n_games)."""
    if not matchups:
        return None
    total_score = sum(s for _, s, _ in matchups)
    total_games = sum(n for _, _, n in matchups)
    if total_games <= 0:
        return None
    if total_score <= 0.0:
        min_opp = min(e for e, _, _ in matchups)
        return logistic_elo(min_opp, 0.0, total_games)[0]
    if total_score >= total_games:
        max_opp = max(e for e, _, _ in matchups)
        return logistic_elo(max_opp, 1.0, total_games)[0]

    lo, hi = 200.0, 3200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        expected = sum(n / (1.0 + 10.0 ** ((opp - mid) / 400.0)) for opp, _, n in matchups)
        if expected < total_score:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _model_device(model: Any) -> torch.device:
    params = getattr(model, "parameters", None)
    if callable(params):
        try:
            first = next(iter(params()))
            return first.device
        except StopIteration:
            pass
    return torch.device("cpu")


def choose_mimi_move(
    model: Any,
    board: chess.Board,
    loops: int = 4,
    temp: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[chess.Move, float]:
    """Select a legal move from Mimi using the 69-token FEN prompt."""
    legal_ids = legal_move_ids(board)
    if not legal_ids:
        raise ValueError(f"No legal moves available for FEN: {board.fen()}")

    t0 = time.perf_counter()
    device = _model_device(model)
    prompt = encode_fen_prompt(board)
    ids = torch.tensor([prompt], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(ids, n_loops=loops)
        legal_logits = logits[0, -1, legal_ids].detach().to(device="cpu", dtype=torch.float32)

    if temp <= 1e-5:
        chosen_idx = int(torch.argmax(legal_logits).item())
    else:
        probs = torch.softmax(legal_logits / float(temp), dim=-1)
        chosen_idx = int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    move = chess.Move.from_uci(ID_TO_MOVE[legal_ids[chosen_idx]])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return move, elapsed_ms


def choose_mimi_moves_batch(
    model: Any,
    boards: list[chess.Board],
    loops: int = 4,
    temp: float = 0.0,
    generators: list[torch.Generator | None] | None = None,
) -> list[tuple[chess.Move, float]]:
    """Select legal moves for a batch of boards in one forward pass."""
    if not boards:
        return []
    if generators is not None and len(generators) != len(boards):
        raise ValueError(
            f"generators length ({len(generators)}) must match boards length ({len(boards)})"
        )

    all_legal_ids: list[list[int]] = []
    for board in boards:
        legal_ids = legal_move_ids(board)
        if not legal_ids:
            raise ValueError(f"No legal moves available for FEN: {board.fen()}")
        all_legal_ids.append(legal_ids)

    t0 = time.perf_counter()
    device = _model_device(model)
    prompts = [encode_fen_prompt(board) for board in boards]
    batch_ids = torch.tensor(prompts, dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(batch_ids, n_loops=loops)
        last_logits = logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)

    moves: list[chess.Move] = []
    for i, legal_ids in enumerate(all_legal_ids):
        legal_logits = last_logits[i, legal_ids]
        if temp <= 1e-5:
            chosen_idx = int(torch.argmax(legal_logits).item())
        else:
            gen = generators[i] if generators is not None else None
            probs = torch.softmax(legal_logits / float(temp), dim=-1)
            chosen_idx = int(
                torch.multinomial(probs, num_samples=1, generator=gen).item()
            )
        moves.append(chess.Move.from_uci(ID_TO_MOVE[legal_ids[chosen_idx]]))

    total_ms = (time.perf_counter() - t0) * 1000.0
    per_board_ms = total_ms / len(boards)
    return [(mv, per_board_ms) for mv in moves]


def _terminal_result(board: chess.Board, mimi_is_white: bool) -> tuple[float, str, str] | None:
    """Return (score, result_str, termination) if the board is terminal, else None."""
    if board.is_checkmate():
        winner_is_white = board.turn == chess.BLACK
        if winner_is_white == mimi_is_white:
            return 1.0, "win", "checkmate"
        return 0.0, "loss", "checkmate"
    if board.is_stalemate():
        return 0.5, "draw", "stalemate"
    if board.is_insufficient_material():
        return 0.5, "draw", "insufficient_material"
    if board.can_claim_fifty_moves():
        return 0.5, "draw", "fifty_moves"
    if board.can_claim_threefold_repetition():
        return 0.5, "draw", "threefold_repetition"
    if board.is_game_over():
        return 0.5, "draw", "draw"
    return None


def _analyze_position(
    eval_engine: EngineAdapter,
    board: chess.Board,
    time_limit_s: float,
    multipv: int = 1,
) -> EngineAnalysis:
    """Analyze a position, passing multipv only when > 1 and supported by eval_engine."""
    k = int(multipv)
    if k > 1:
        try:
            sig = inspect.signature(eval_engine.analyze)
            params = sig.parameters
            supports_multipv = "multipv" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            supports_multipv = False
        if supports_multipv:
            return eval_engine.analyze(board, time_limit_s, multipv=k)  # type: ignore[call-arg]
    return eval_engine.analyze(board, time_limit_s)


def play_sparring_game(
    model: Any,
    engine: EngineAdapter,
    opening_name: str,
    opening_ucis: Sequence[str],
    mimi_is_white: bool,
    game_idx: int = 0,
    loops: int = 4,
    temp: float = 0.15,
    blunder_cp: float = 150.0,
    play_time_s: float = 0.05,
    analyze_time_s: float = 0.05,
    max_plies: int = 120,
    seed: int = 42,
    analyzer: EngineAdapter | None = None,
    multipv: int = 1,
) -> SparringGameResult:
    """Play one sparring game between Mimi and an opponent engine, mining blunders."""
    eval_engine = analyzer if analyzer is not None else engine
    board = chess.Board()
    moves_uci: list[str] = []
    for uci in opening_ucis:
        mv = chess.Move.from_uci(uci)
        board.push(mv)
        moves_uci.append(mv.uci())

    mimi_color_bool = chess.WHITE if mimi_is_white else chess.BLACK
    mimi_color_str = "white" if mimi_is_white else "black"
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(game_idx))

    mimi_times: list[float] = []
    blunders: list[BlunderExample] = []
    analyzed_positions: list[BlunderExample] = []

    score = 0.5
    result_str = "draw"
    termination = "max_plies_draw"

    while len(moves_uci) < max_plies:
        term = _terminal_result(board, mimi_is_white)
        if term is not None:
            score, result_str, termination = term
            break

        if board.turn == mimi_color_bool:
            legal_moves = list(board.legal_moves)
            forced_move = len(legal_moves) <= 1

            before_analysis: EngineAnalysis | None = None
            fen_before = board.fen()
            ply_before = len(moves_uci)
            phase_before = classify_phase(board, ply_before)

            if not forced_move:
                before_analysis = _analyze_position(
                    eval_engine,
                    board,
                    analyze_time_s,
                    multipv=multipv,
                )

            mv, elapsed_ms = choose_mimi_move(
                model=model,
                board=board,
                loops=loops,
                temp=temp,
                generator=gen,
            )
            mimi_times.append(elapsed_ms)
            board.push(mv)
            moves_uci.append(mv.uci())

            if before_analysis is not None:
                if board.is_game_over():
                    if board.is_checkmate():
                        # Mimi just moved and checkmated the opponent
                        eval_after_cp = MATE_SCORE_CP
                    else:
                        eval_after_cp = 0.0
                else:
                    after_analysis = eval_engine.analyze(board, analyze_time_s)
                    eval_after_cp = -after_analysis.score_cp

                _record_analyzed_and_maybe_blunder(
                    analyzed_positions=analyzed_positions,
                    blunders=blunders,
                    game_idx=game_idx,
                    fen_before=fen_before,
                    mv_uci=mv.uci(),
                    before_analysis=before_analysis,
                    eval_after_cp=eval_after_cp,
                    ply_before=ply_before,
                    phase_before=phase_before,
                    blunder_cp=blunder_cp,
                )
        else:
            mv = engine.play(board, play_time_s)
            board.push(mv)
            moves_uci.append(mv.uci())
    else:
        term = _terminal_result(board, mimi_is_white)
        if term is not None:
            score, result_str, termination = term
        else:
            score, result_str, termination = 0.5, "draw", "max_plies_draw"

    avg_ms = sum(mimi_times) / len(mimi_times) if mimi_times else 0.0
    return SparringGameResult(
        game_idx=game_idx,
        opening=opening_name,
        mimi_color=mimi_color_str,
        result=result_str,
        score=score,
        termination=termination,
        plies=len(moves_uci),
        mimi_moves=len(mimi_times),
        avg_ms=round(avg_ms, 2),
        blunders=blunders,
        moves_uci=moves_uci,
        analyzed_positions=analyzed_positions,
    )


def _summarize_sparring_games(
    games: list[SparringGameResult],
    opp_elo: int | None,
) -> SparringSummary:
    """Aggregate a sorted list of SparringGameResult objects into a SparringSummary."""
    all_blunders: list[BlunderExample] = []
    all_analyzed_positions: list[BlunderExample] = []
    wins = 0
    draws = 0
    losses = 0
    total_mimi_moves = 0
    weighted_ms_sum = 0.0

    for rec in games:
        all_blunders.extend(rec.blunders)
        all_analyzed_positions.extend(rec.analyzed_positions)
        if rec.result == "win":
            wins += 1
        elif rec.result == "draw":
            draws += 1
        else:
            losses += 1
        total_mimi_moves += rec.mimi_moves
        weighted_ms_sum += rec.avg_ms * rec.mimi_moves

    total_score = wins + 0.5 * draws
    score_pct = total_score / len(games) if games else 0.0
    blunder_rate = len(all_blunders) / max(1, total_mimi_moves)
    avg_ms_per_move = weighted_ms_sum / max(1, total_mimi_moves)

    est_elo: float | None = None
    elo_clamped = False
    if opp_elo is not None and games:
        est_elo, elo_clamped = logistic_elo(float(opp_elo), score_pct, len(games))

    return SparringSummary(
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        score=total_score,
        score_pct=score_pct,
        blunders=all_blunders,
        blunder_rate=blunder_rate,
        avg_ms_per_move=round(avg_ms_per_move, 2),
        est_elo=round(est_elo, 1) if est_elo is not None else None,
        elo_clamped=elo_clamped,
        opp_elo=opp_elo,
        analyzed_positions=all_analyzed_positions,
    )


@dataclass
class _SparringGameState:
    """Mutable per-game state for lockstep batched sparring."""

    game_idx: int
    opening_name: str
    mimi_is_white: bool
    mimi_color_bool: chess.Color
    mimi_color_str: str
    board: chess.Board
    moves_uci: list[str]
    gen: torch.Generator
    mimi_times: list[float] = field(default_factory=list)
    blunders: list[BlunderExample] = field(default_factory=list)
    analyzed_positions: list[BlunderExample] = field(default_factory=list)


def _finalize_sparring_state(
    st: _SparringGameState,
    score: float,
    result_str: str,
    termination: str,
) -> SparringGameResult:
    avg_ms = sum(st.mimi_times) / len(st.mimi_times) if st.mimi_times else 0.0
    return SparringGameResult(
        game_idx=st.game_idx,
        opening=st.opening_name,
        mimi_color=st.mimi_color_str,
        result=result_str,
        score=score,
        termination=termination,
        plies=len(st.moves_uci),
        mimi_moves=len(st.mimi_times),
        avg_ms=round(avg_ms, 2),
        blunders=st.blunders,
        moves_uci=st.moves_uci,
        analyzed_positions=st.analyzed_positions,
    )


def _check_sparring_state_done(
    st: _SparringGameState,
    max_plies: int,
) -> SparringGameResult | None:
    if len(st.moves_uci) >= max_plies:
        term = _terminal_result(st.board, st.mimi_is_white)
        if term is not None:
            return _finalize_sparring_state(st, *term)
        return _finalize_sparring_state(st, 0.5, "draw", "max_plies_draw")
    term = _terminal_result(st.board, st.mimi_is_white)
    if term is not None:
        return _finalize_sparring_state(st, *term)
    return None


def _record_analyzed_and_maybe_blunder(
    analyzed_positions: list[BlunderExample],
    blunders: list[BlunderExample],
    *,
    game_idx: int,
    fen_before: str,
    mv_uci: str,
    before_analysis: EngineAnalysis,
    eval_after_cp: float,
    ply_before: int,
    phase_before: str,
    blunder_cp: float,
) -> None:
    if before_analysis.best_move_uci not in MOVE_TO_ID:
        return
    cp_loss = max(0.0, before_analysis.score_cp - eval_after_cp)
    example = BlunderExample(
        fen=fen_before,
        mimi_move_uci=mv_uci,
        best_move_uci=before_analysis.best_move_uci,
        cp_loss=round(cp_loss, 2),
        eval_before_cp=round(before_analysis.score_cp, 2),
        eval_after_cp=round(eval_after_cp, 2),
        game_idx=game_idx,
        ply=ply_before,
        phase=phase_before,
        top_moves=[
            (uci, round(float(cp), 2))
            for uci, cp in before_analysis.top_moves
            if uci in MOVE_TO_ID
        ],
    )
    analyzed_positions.append(example)
    if cp_loss >= blunder_cp and before_analysis.best_move_uci != mv_uci:
        blunders.append(example)


def _maybe_record_blunder(
    st: _SparringGameState,
    fen_before: str,
    mv_uci: str,
    before_analysis: EngineAnalysis,
    eval_after_cp: float,
    ply_before: int,
    phase_before: str,
    blunder_cp: float,
) -> None:
    _record_analyzed_and_maybe_blunder(
        analyzed_positions=st.analyzed_positions,
        blunders=st.blunders,
        game_idx=st.game_idx,
        fen_before=fen_before,
        mv_uci=mv_uci,
        before_analysis=before_analysis,
        eval_after_cp=eval_after_cp,
        ply_before=ply_before,
        phase_before=phase_before,
        blunder_cp=blunder_cp,
    )


def run_sparring_match(
    model: Any,
    engine: EngineAdapter,
    n_games: int = 6,
    opp_elo: int | None = 1320,
    skill_level: int | None = None,
    loops: int = 4,
    temp: float = 0.15,
    blunder_cp: float = 150.0,
    play_time_s: float = 0.05,
    analyze_time_s: float = 0.05,
    max_plies: int = 120,
    seed: int = 42,
    openings: Sequence[tuple[str, Sequence[str]]] | None = None,
    analyzer: EngineAdapter | None = None,
    multipv: int = 1,
    workers: int = 1,
    engine_factory: Callable[[], EngineAdapter] | None = None,
) -> SparringSummary:
    """Run a multi-game sparring match alternating colors across openings."""
    opening_pool = list(openings) if openings is not None else OPENINGS
    if not opening_pool:
        raise ValueError("openings must contain at least one opening")

    if opp_elo is not None or skill_level is not None:
        engine.configure(elo=opp_elo, skill_level=skill_level)

    factory: Callable[[], EngineAdapter] | None = None
    if int(workers) > 1 and int(n_games) > 1:
        if engine_factory is not None:
            factory = engine_factory
        elif hasattr(engine, "clone_factory") and callable(engine.clone_factory):
            factory = engine.clone_factory()

    if factory is None:
        games: list[SparringGameResult] = []
        for game_idx in range(int(n_games)):
            opening_name, opening_ucis = opening_pool[(game_idx // 2) % len(opening_pool)]
            mimi_is_white = (game_idx % 2) == 0
            rec = play_sparring_game(
                model=model,
                engine=engine,
                opening_name=opening_name,
                opening_ucis=opening_ucis,
                mimi_is_white=mimi_is_white,
                game_idx=game_idx,
                loops=loops,
                temp=temp,
                blunder_cp=blunder_cp,
                play_time_s=play_time_s,
                analyze_time_s=analyze_time_s,
                max_plies=max_plies,
                seed=seed,
                analyzer=analyzer,
                multipv=multipv,
            )
            games.append(rec)
        return _summarize_sparring_games(games, opp_elo)

    pool_size = min(int(workers), int(n_games))
    spawned_engines: list[EngineAdapter] = []
    spawned_analyzers: list[EngineAdapter] = []

    try:
        engine_pool: queue.Queue[EngineAdapter] = queue.Queue()
        engine_pool.put(engine)
        for _ in range(pool_size - 1):
            clone = factory()
            spawned_engines.append(clone)
            if opp_elo is not None or skill_level is not None:
                clone.configure(elo=opp_elo, skill_level=skill_level)
            engine_pool.put(clone)

        if analyzer is None or analyzer is engine:
            eval_pool = engine_pool
        else:
            eval_pool = queue.Queue()
            eval_pool.put(analyzer)
            if hasattr(analyzer, "clone_factory") and callable(analyzer.clone_factory):
                analyzer_factory = analyzer.clone_factory()
                for _ in range(pool_size - 1):
                    a_clone = analyzer_factory()
                    spawned_analyzers.append(a_clone)
                    eval_pool.put(a_clone)

        def _play_with_pool(board_copy: chess.Board) -> chess.Move:
            eng = engine_pool.get()
            try:
                return eng.play(board_copy, play_time_s)
            finally:
                engine_pool.put(eng)

        def _analyze_before_with_pool(board_copy: chess.Board) -> EngineAnalysis:
            eng = eval_pool.get()
            try:
                return _analyze_position(eng, board_copy, analyze_time_s, multipv=multipv)
            finally:
                eval_pool.put(eng)

        def _analyze_after_with_pool(board_copy: chess.Board) -> EngineAnalysis:
            eng = eval_pool.get()
            try:
                return eng.analyze(board_copy, analyze_time_s)
            finally:
                eval_pool.put(eng)

        window_size = min(int(n_games), max(pool_size * 2, pool_size))
        next_game_idx = 0
        active: list[_SparringGameState] = []
        finished: list[SparringGameResult] = []

        def _spawn_game(game_idx: int) -> _SparringGameState:
            opening_name, opening_ucis = opening_pool[(game_idx // 2) % len(opening_pool)]
            mimi_is_white = (game_idx % 2) == 0
            board = chess.Board()
            moves_uci: list[str] = []
            for uci in opening_ucis:
                mv = chess.Move.from_uci(uci)
                board.push(mv)
                moves_uci.append(mv.uci())
            return _SparringGameState(
                game_idx=game_idx,
                opening_name=opening_name,
                mimi_is_white=mimi_is_white,
                mimi_color_bool=chess.WHITE if mimi_is_white else chess.BLACK,
                mimi_color_str="white" if mimi_is_white else "black",
                board=board,
                moves_uci=moves_uci,
                gen=torch.Generator(device="cpu").manual_seed(int(seed) + int(game_idx)),
            )

        with ThreadPoolExecutor(max_workers=pool_size) as executor:
            while active or next_game_idx < int(n_games):
                while len(active) < window_size and next_game_idx < int(n_games):
                    st = _spawn_game(next_game_idx)
                    next_game_idx += 1
                    done_res = _check_sparring_state_done(st, max_plies)
                    if done_res is not None:
                        finished.append(done_res)
                    else:
                        active.append(st)

                if not active:
                    continue

                mimi_turn = [st for st in active if st.board.turn == st.mimi_color_bool]
                opp_turn = [st for st in active if st.board.turn != st.mimi_color_bool]

                before_meta: list[tuple[str, int, str, Future[EngineAnalysis] | None]] = []
                for st in mimi_turn:
                    fen_before = st.board.fen()
                    ply_before = len(st.moves_uci)
                    phase_before = classify_phase(st.board, ply_before)
                    forced_move = len(list(st.board.legal_moves)) <= 1
                    fut = (
                        None
                        if forced_move
                        else executor.submit(_analyze_before_with_pool, st.board.copy())
                    )
                    before_meta.append((fen_before, ply_before, phase_before, fut))

                opp_futures: list[tuple[_SparringGameState, Future[chess.Move]]] = [
                    (st, executor.submit(_play_with_pool, st.board.copy()))
                    for st in opp_turn
                ]

                mimi_results = (
                    choose_mimi_moves_batch(
                        model=model,
                        boards=[st.board for st in mimi_turn],
                        loops=loops,
                        temp=temp,
                        generators=[st.gen for st in mimi_turn],
                    )
                    if mimi_turn
                    else []
                )

                after_pending: list[
                    tuple[
                        _SparringGameState,
                        str,
                        str,
                        EngineAnalysis,
                        int,
                        str,
                        Future[EngineAnalysis],
                    ]
                ] = []

                for st, (mv, elapsed_ms), (fen_before, ply_before, phase_before, before_fut) in zip(
                    mimi_turn, mimi_results, before_meta
                ):
                    st.mimi_times.append(elapsed_ms)
                    st.board.push(mv)
                    st.moves_uci.append(mv.uci())

                    if before_fut is not None:
                        before_analysis = before_fut.result()
                        if st.board.is_game_over():
                            eval_after_cp = (
                                MATE_SCORE_CP if st.board.is_checkmate() else 0.0
                            )
                            _maybe_record_blunder(
                                st=st,
                                fen_before=fen_before,
                                mv_uci=mv.uci(),
                                before_analysis=before_analysis,
                                eval_after_cp=eval_after_cp,
                                ply_before=ply_before,
                                phase_before=phase_before,
                                blunder_cp=blunder_cp,
                            )
                        else:
                            after_fut = executor.submit(
                                _analyze_after_with_pool, st.board.copy()
                            )
                            after_pending.append(
                                (
                                    st,
                                    fen_before,
                                    mv.uci(),
                                    before_analysis,
                                    ply_before,
                                    phase_before,
                                    after_fut,
                                )
                            )

                for (
                    st,
                    fen_before,
                    mv_uci,
                    before_analysis,
                    ply_before,
                    phase_before,
                    after_fut,
                ) in after_pending:
                    after_analysis = after_fut.result()
                    eval_after_cp = -after_analysis.score_cp
                    _maybe_record_blunder(
                        st=st,
                        fen_before=fen_before,
                        mv_uci=mv_uci,
                        before_analysis=before_analysis,
                        eval_after_cp=eval_after_cp,
                        ply_before=ply_before,
                        phase_before=phase_before,
                        blunder_cp=blunder_cp,
                    )

                for st, opp_fut in opp_futures:
                    mv = opp_fut.result()
                    st.board.push(mv)
                    st.moves_uci.append(mv.uci())

                next_active: list[_SparringGameState] = []
                for st in active:
                    done_res = _check_sparring_state_done(st, max_plies)
                    if done_res is not None:
                        finished.append(done_res)
                    else:
                        next_active.append(st)
                active = next_active

        finished.sort(key=lambda rec: rec.game_idx)
        return _summarize_sparring_games(finished, opp_elo)
    finally:
        for clone in spawned_engines:
            try:
                clone.close()
            except Exception:
                pass
        for a_clone in spawned_analyzers:
            try:
                a_clone.close()
            except Exception:
                pass


def _play_search_game_with_engine(
    model: Any,
    move_fn: Callable[..., tuple[chess.Move, float]],
    engine: EngineAdapter,
    game_idx: int,
    opening_name: str,
    opening_ucis: Sequence[str],
    play_time_s: float = 0.05,
    max_plies: int = 120,
    move_fn_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float, int]:
    """Play a single search-evaluation game against an already-configured engine."""
    mimi_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
    mimi_is_white = mimi_color == chess.WHITE
    mimi_color_str = "white" if mimi_is_white else "black"

    board = chess.Board()
    history: list[str] = []
    for uci in opening_ucis:
        mv = chess.Move.from_uci(uci)
        board.push(mv)
        history.append(mv.uci())

    mimi_times: list[float] = []
    score = 0.5
    result_str = "draw"
    termination = "max_plies_draw"

    while len(history) < max_plies:
        term = _terminal_result(board, mimi_is_white)
        if term is not None:
            score, result_str, termination = term
            break

        if board.turn == mimi_color:
            if move_fn_kwargs:
                mv, elapsed_ms = move_fn(
                    model, board, list(history), mimi_color_str, **move_fn_kwargs
                )
            else:
                mv, elapsed_ms = move_fn(model, board, list(history), mimi_color_str)
            mimi_times.append(float(elapsed_ms))
            board.push(mv)
            history.append(mv.uci())
        else:
            mv = engine.play(board, play_time_s)
            board.push(mv)
            history.append(mv.uci())
    else:
        term = _terminal_result(board, mimi_is_white)
        if term is not None:
            score, result_str, termination = term
        else:
            score, result_str, termination = 0.5, "draw", "max_plies_draw"

    total_ms = sum(mimi_times)
    avg_mimi_ms = total_ms / len(mimi_times) if mimi_times else 0.0
    game_dict = {
        "game_idx": game_idx,
        "opening": opening_name,
        "mimi_color": mimi_color_str,
        "result": result_str,
        "termination": termination,
        "plies": len(history),
        "avg_mimi_ms": round(avg_mimi_ms, 2),
        "moves_uci": history,
    }
    return game_dict, total_ms, len(mimi_times)


def _summarize_search_games(
    results: Sequence[tuple[dict[str, Any], float, int]],
    opp_elo: int | None,
) -> dict[str, Any]:
    """Aggregate search-game results into the canonical evaluation summary schema."""
    ordered = sorted(results, key=lambda item: item[0]["game_idx"])
    games = [item[0] for item in ordered]
    wins = sum(1 for g in games if g["result"] == "win")
    draws = sum(1 for g in games if g["result"] == "draw")
    losses = sum(1 for g in games if g["result"] == "loss")
    total_score = wins + 0.5 * draws
    score_pct = total_score / len(games) if games else 0.0

    est_elo: float | None = None
    elo_clamped = False
    if opp_elo is not None and games:
        est_elo, elo_clamped = logistic_elo(float(opp_elo), score_pct, len(games))

    avg_plies = sum(g["plies"] for g in games) / len(games) if games else 0.0
    total_mimi_ms = sum(item[1] for item in ordered)
    total_mimi_moves = sum(item[2] for item in ordered)
    avg_ms_per_move = total_mimi_ms / max(1, total_mimi_moves)

    return {
        "opp_elo": opp_elo,
        "n_games": len(games),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}-{draws}-{losses}",
        "score": total_score,
        "score_pct": score_pct,
        "est_elo": round(est_elo, 1) if est_elo is not None else None,
        "elo_clamped": elo_clamped,
        "avg_plies": round(avg_plies, 2),
        "avg_ms_per_move": round(avg_ms_per_move, 2),
        "games": games,
    }


def run_search_games_parallel(
    model: Any,
    move_fn: Callable[[Any, chess.Board, list[str], str], tuple[chess.Move, float]],
    engine: EngineAdapter,
    n_games: int = 6,
    opp_elo: int | None = 1500,
    skill_level: int | None = None,
    play_time_s: float = 0.05,
    max_plies: int = 120,
    openings: Sequence[tuple[str, Sequence[str]]] | None = None,
    workers: int = 1,
    engine_factory: Callable[[], EngineAdapter] | None = None,
) -> dict[str, Any]:
    """Run multi-game search evaluation in parallel across an engine pool."""
    opening_pool = list(openings) if openings is not None else OPENINGS
    if not opening_pool:
        raise ValueError("openings must contain at least one opening")

    if opp_elo is not None or skill_level is not None:
        engine.configure(elo=opp_elo, skill_level=skill_level)

    def _play_one(game_idx: int, eng: EngineAdapter) -> tuple[dict[str, Any], float, int]:
        opening_name, opening_ucis = opening_pool[game_idx % len(opening_pool)]
        return _play_search_game_with_engine(
            model=model,
            move_fn=move_fn,
            engine=eng,
            game_idx=game_idx,
            opening_name=opening_name,
            opening_ucis=opening_ucis,
            play_time_s=play_time_s,
            max_plies=max_plies,
        )

    factory: Callable[[], EngineAdapter] | None = None
    if int(workers) > 1 and int(n_games) > 1:
        if engine_factory is not None:
            factory = engine_factory
        elif hasattr(engine, "clone_factory") and callable(engine.clone_factory):
            factory = engine.clone_factory()

    if factory is not None:
        pool_size = min(int(workers), int(n_games))
        spawned_engines: list[EngineAdapter] = []
        prev_threads = torch.get_num_threads()
        try:
            engine_pool: queue.Queue[EngineAdapter] = queue.Queue()
            engine_pool.put(engine)
            for _ in range(pool_size - 1):
                clone = factory()
                spawned_engines.append(clone)
                if opp_elo is not None or skill_level is not None:
                    clone.configure(elo=opp_elo, skill_level=skill_level)
                engine_pool.put(clone)

            torch.set_num_threads(max(1, prev_threads // pool_size))

            def _run_pooled(game_idx: int) -> tuple[dict[str, Any], float, int]:
                eng = engine_pool.get()
                try:
                    return _play_one(game_idx, eng)
                finally:
                    engine_pool.put(eng)

            with ThreadPoolExecutor(max_workers=pool_size) as executor:
                results = list(executor.map(_run_pooled, range(int(n_games))))
        finally:
            torch.set_num_threads(prev_threads)
            for clone in spawned_engines:
                try:
                    clone.close()
                except Exception:
                    pass
    else:
        results = [_play_one(game_idx, engine) for game_idx in range(int(n_games))]

    return _summarize_search_games(results, opp_elo)


_MP_WORKER_STATE: dict[str, Any] = {}


def _prepend_sys_paths(extra_sys_paths: Sequence[str | Path] | None = None) -> None:
    """Ensure this module's directory and any extra_sys_paths are at the front of sys.path."""
    paths_to_add: list[str] = [str(Path(__file__).resolve().parent)]
    if extra_sys_paths:
        for p in extra_sys_paths:
            p_str = str(Path(p).resolve())
            if p_str not in paths_to_add:
                paths_to_add.append(p_str)
    for p_str in reversed(paths_to_add):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)


def _import_callable(spec: str) -> Callable[..., Any]:
    """Import a callable from a 'module:attr' (supporting dotted attrs) specification."""
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Invalid callable spec {spec!r}; expected 'module:attr'")
    module_name, attr_path = spec.split(":", 1)
    module_name = module_name.strip()
    attr_path = attr_path.strip()
    if not module_name or not attr_path:
        raise ValueError(f"Invalid callable spec {spec!r}; expected 'module:attr'")
    obj: Any = importlib.import_module(module_name)
    for attr in attr_path.split("."):
        if not attr:
            raise ValueError(f"Invalid callable spec {spec!r}; empty attribute segment")
        obj = getattr(obj, attr)
    if not callable(obj):
        raise TypeError(f"Resolved object for {spec!r} is not callable: {type(obj).__name__}")
    return obj


def _mp_search_worker_init(
    ckpt_path: str,
    move_fn_import: str,
    torch_threads_per_worker: int,
    extra_sys_paths: list[str] | None,
) -> None:
    """Initialize a spawned search-evaluation worker process once."""
    _prepend_sys_paths(extra_sys_paths)
    torch.set_num_threads(max(1, int(torch_threads_per_worker)))
    from expert_bank import load_v3_checkpoint

    model, _ = load_v3_checkpoint(ckpt_path, device="cpu")
    model.eval()
    move_fn = _import_callable(move_fn_import)
    _MP_WORKER_STATE.clear()
    _MP_WORKER_STATE["model"] = model
    _MP_WORKER_STATE["move_fn"] = move_fn


def _mp_play_search_game(task: dict[str, Any]) -> tuple[dict[str, Any], float, int]:
    """Play one search-evaluation game inside a spawned worker, always closing the engine."""
    model = _MP_WORKER_STATE["model"]
    move_fn = _MP_WORKER_STATE["move_fn"]

    stockfish_path = task.get("stockfish_path")
    engine_factory_import = task.get("engine_factory_import")
    engine_factory_kwargs = task.get("engine_factory_kwargs") or {}

    if stockfish_path is not None:
        engine: EngineAdapter = StockfishEngine(
            stockfish_path,
            threads=int(task.get("sf_threads", 1)),
            hash_mb=int(task.get("sf_hash_mb", 64)),
        )
    elif engine_factory_import is not None:
        factory_fn = _import_callable(engine_factory_import)
        engine = factory_fn(**engine_factory_kwargs)
    else:
        raise ValueError("Task must specify either stockfish_path or engine_factory_import")

    try:
        opp_elo = task.get("opp_elo")
        skill_level = task.get("skill_level")
        if opp_elo is not None or skill_level is not None:
            engine.configure(elo=opp_elo, skill_level=skill_level)
        return _play_search_game_with_engine(
            model=model,
            move_fn=move_fn,
            engine=engine,
            game_idx=int(task["game_idx"]),
            opening_name=str(task["opening_name"]),
            opening_ucis=task["opening_ucis"],
            play_time_s=float(task.get("play_time_s", 0.05)),
            max_plies=int(task.get("max_plies", 120)),
            move_fn_kwargs=task.get("move_fn_kwargs"),
        )
    finally:
        engine.close()


def run_search_games_multiprocess(
    ckpt_path: str | Path,
    move_fn_import: str,
    move_fn_kwargs: dict[str, Any] | None = None,
    stockfish_path: str | Path | None = None,
    engine_factory_import: str | None = None,
    engine_factory_kwargs: dict[str, Any] | None = None,
    sf_threads: int = 1,
    sf_hash_mb: int = 64,
    n_games: int = 6,
    opp_elo: int | None = 1500,
    skill_level: int | None = None,
    play_time_s: float = 0.05,
    max_plies: int = 120,
    openings: Sequence[tuple[str, Sequence[str]]] | None = None,
    workers: int = 1,
    torch_threads_per_worker: int = 1,
    extra_sys_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Run multi-game search evaluation across isolated spawned worker processes."""
    opening_pool = list(openings) if openings is not None else OPENINGS
    if not opening_pool:
        raise ValueError("openings must contain at least one opening")
    if (stockfish_path is None) == (engine_factory_import is None):
        raise ValueError("Specify exactly one of stockfish_path or engine_factory_import")

    n_games_int = int(n_games)
    if n_games_int <= 0:
        return _summarize_search_games([], opp_elo)

    extra_paths_list = (
        [str(Path(p).resolve()) for p in extra_sys_paths] if extra_sys_paths else None
    )

    if int(workers) <= 1 or n_games_int <= 1:
        _prepend_sys_paths(extra_paths_list)
        prev_threads = torch.get_num_threads()
        engine: EngineAdapter | None = None
        try:
            torch.set_num_threads(max(1, int(torch_threads_per_worker)))
            from expert_bank import load_v3_checkpoint

            model, _ = load_v3_checkpoint(str(ckpt_path), device="cpu")
            model.eval()
            move_fn = _import_callable(move_fn_import)

            if stockfish_path is not None:
                engine = StockfishEngine(
                    stockfish_path,
                    threads=int(sf_threads),
                    hash_mb=int(sf_hash_mb),
                )
            else:
                assert engine_factory_import is not None
                factory_fn = _import_callable(engine_factory_import)
                engine = factory_fn(**(engine_factory_kwargs or {}))

            if opp_elo is not None or skill_level is not None:
                engine.configure(elo=opp_elo, skill_level=skill_level)

            results: list[tuple[dict[str, Any], float, int]] = []
            for game_idx in range(n_games_int):
                opening_name, opening_ucis = opening_pool[game_idx % len(opening_pool)]
                results.append(
                    _play_search_game_with_engine(
                        model=model,
                        move_fn=move_fn,
                        engine=engine,
                        game_idx=game_idx,
                        opening_name=opening_name,
                        opening_ucis=opening_ucis,
                        play_time_s=play_time_s,
                        max_plies=max_plies,
                        move_fn_kwargs=move_fn_kwargs,
                    )
                )
            return _summarize_search_games(results, opp_elo)
        finally:
            torch.set_num_threads(prev_threads)
            if engine is not None:
                engine.close()

    tasks: list[dict[str, Any]] = []
    sf_path_str = str(stockfish_path) if stockfish_path is not None else None
    mf_kwargs_copy = dict(move_fn_kwargs) if move_fn_kwargs is not None else None
    ef_kwargs_copy = dict(engine_factory_kwargs) if engine_factory_kwargs is not None else None

    for game_idx in range(n_games_int):
        opening_name, opening_ucis = opening_pool[game_idx % len(opening_pool)]
        tasks.append(
            {
                "game_idx": game_idx,
                "opening_name": opening_name,
                "opening_ucis": list(opening_ucis),
                "stockfish_path": sf_path_str,
                "engine_factory_import": engine_factory_import,
                "engine_factory_kwargs": ef_kwargs_copy,
                "sf_threads": int(sf_threads),
                "sf_hash_mb": int(sf_hash_mb),
                "opp_elo": opp_elo,
                "skill_level": skill_level,
                "play_time_s": float(play_time_s),
                "max_plies": int(max_plies),
                "move_fn_kwargs": mf_kwargs_copy,
            }
        )

    max_workers = min(int(workers), n_games_int)
    mp_ctx = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=mp_ctx,
        initializer=_mp_search_worker_init,
        initargs=(
            str(ckpt_path),
            move_fn_import,
            int(torch_threads_per_worker),
            extra_paths_list,
        ),
    ) as executor:
        futures = [executor.submit(_mp_play_search_game, task) for task in tasks]
        try:
            for fut in futures:
                results.append(fut.result())
        except Exception:
            for fut in futures:
                fut.cancel()
            raise

    results.sort(key=lambda item: item[0]["game_idx"])
    return _summarize_search_games(results, opp_elo)
