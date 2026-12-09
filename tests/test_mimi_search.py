"""Comprehensive, fast, deterministic unit tests for mimi_search.py."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import chess
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mimi_search as ms
from mimi_search import (
    MASK64,
    FastBoard,
    MimiSearcher,
    bishop_attacks,
    perft,
    rook_attacks,
    search_position,
    see,
)

# ============================================================================
# Shared Helpers
# ============================================================================

PROGRESS_REQUIRED_KEYS = {
    "depth",
    "max_depth",
    "best_uci",
    "best_san",
    "pv",
    "pv_uci",
    "nodes",
    "ms",
    "candidates",
    "active_experts",
    "search_experts",
}

ROOT_CHILD_REQUIRED_KEYS = {"san", "uci", "who", "prob", "ev", "pv", "children"}


def _naive_rook_attacks(sq: int, occ: int) -> int:
    """Independent naive ray-caster for rook attacks."""
    r, f = divmod(sq, 8)
    att = 0
    for dr, df in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, ff = r + dr, f + df
        while 0 <= rr < 8 and 0 <= ff < 8:
            bit = 1 << (rr * 8 + ff)
            att |= bit
            if occ & bit:
                break
            rr += dr
            ff += df
    return att


def _naive_bishop_attacks(sq: int, occ: int) -> int:
    """Independent naive ray-caster for bishop attacks."""
    r, f = divmod(sq, 8)
    att = 0
    for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        rr, ff = r + dr, f + df
        while 0 <= rr < 8 and 0 <= ff < 8:
            bit = 1 << (rr * 8 + ff)
            att |= bit
            if occ & bit:
                break
            rr += dr
            ff += df
    return att


def _assert_fb_matches_fresh(fb: FastBoard, ref_board: chess.Board, label: str = "") -> None:
    """Assert every incremental field of FastBoard matches a freshly built copy."""
    fresh = FastBoard.from_chess_board(ref_board, history_hashes=[])
    assert fb.zobrist == fresh.zobrist, f"zobrist mismatch {label}"
    assert fb.pawn_hash == fresh.pawn_hash, f"pawn_hash mismatch {label}"
    assert fb.mg_score == fresh.mg_score, f"mg_score mismatch {label}"
    assert fb.eg_score == fresh.eg_score, f"eg_score mismatch {label}"
    assert fb.phase == fresh.phase, f"phase mismatch {label}"
    assert fb.nnue_w == fresh.nnue_w, f"nnue_w mismatch {label}"
    assert fb.nnue_b == fresh.nnue_b, f"nnue_b mismatch {label}"
    assert fb.kctx_w == fresh.kctx_w, f"kctx_w mismatch {label}"
    assert fb.kctx_b == fresh.kctx_b, f"kctx_b mismatch {label}"
    assert fb.board == fresh.board, f"board[64] mismatch {label}"
    assert fb.bb == fresh.bb, f"bb[12] mismatch {label}"
    assert fb.occ == fresh.occ, f"occ[2] mismatch {label}"
    assert fb.occ_all == fresh.occ_all, f"occ_all mismatch {label}"
    assert fb.king_sq == fresh.king_sq, f"king_sq mismatch {label}"
    assert fb.side == fresh.side, f"side mismatch {label}"
    assert fb.castling == fresh.castling, f"castling mismatch {label}"
    assert fb.ep == fresh.ep, f"ep mismatch {label}"
    assert fb.halfmove == fresh.halfmove, f"halfmove mismatch {label}"
    assert fb.recompute_state() == (
        fb.zobrist,
        fb.pawn_hash,
        fb.mg_score,
        fb.eg_score,
        fb.phase,
    ), f"recompute_state mismatch {label}"
    assert fb.recompute_nnue() == (fb.nnue_w, fb.nnue_b), f"recompute_nnue mismatch {label}"


def _replay_sequence_and_check_parity(fen: str, uci_moves: list[str]) -> None:
    """Apply all moves, verifying full parity after every make and every unmake."""
    ref_board = chess.Board(fen)
    fb = FastBoard.from_chess_board(ref_board, history_hashes=[])
    _assert_fb_matches_fresh(fb, ref_board, "initial")

    undo_stack: list[tuple[int, tuple[int, int, int, int, int, int, int, int, int, int, int, int], str]] = []
    for idx, uci in enumerate(uci_moves):
        cmv = chess.Move.from_uci(uci)
        assert cmv in ref_board.legal_moves, f"Illegal test move {uci} at ply {idx}"
        mv = fb.from_chess_move(cmv)
        undo = fb.make_move(mv)
        ref_board.push(cmv)
        undo_stack.append((mv, undo, uci))
        _assert_fb_matches_fresh(fb, ref_board, f"after make #{idx} ({uci})")

    for idx in range(len(undo_stack) - 1, -1, -1):
        mv, undo, uci = undo_stack[idx]
        fb.unmake_move(mv, undo)
        ref_board.pop()
        _assert_fb_matches_fresh(fb, ref_board, f"after unmake #{idx} ({uci})")

    assert fb.history_hashes == []


# ============================================================================
# 1. Perft Exactness
# ============================================================================


@pytest.mark.parametrize(
    ("name", "fen", "depth", "expected_nodes"),
    [
        # Startpos d1..3
        ("startpos_d1", chess.STARTING_FEN, 1, 20),
        ("startpos_d2", chess.STARTING_FEN, 2, 400),
        ("startpos_d3", chess.STARTING_FEN, 3, 8_902),
        # Kiwipete d1..2
        (
            "kiwipete_d1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            1,
            48,
        ),
        (
            "kiwipete_d2",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2,
            2_039,
        ),
        # Pos 3 (EP pin & rook checks) d1..3
        ("pos3_ep_pin_d1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 1, 14),
        ("pos3_ep_pin_d2", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2, 191),
        ("pos3_ep_pin_d3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2_812),
        # Pos 4 (promotions & castling) d1..2
        (
            "pos4_promo_castle_d1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            1,
            6,
        ),
        (
            "pos4_promo_castle_d2",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2,
            264,
        ),
        # Pos 5 (promotions, pins, castling) d1..2
        (
            "pos5_d1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            1,
            44,
        ),
        (
            "pos5_d2",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            2,
            1_486,
        ),
    ],
)
def test_perft_exactness(name: str, fen: str, depth: int, expected_nodes: int) -> None:
    board = chess.Board(fen)
    fb = FastBoard.from_chess_board(board)
    assert perft(fb, depth) == expected_nodes, f"{name} failed"
    # Perft must leave the board state completely untouched
    _assert_fb_matches_fresh(fb, board, f"post-perft {name}")


# ============================================================================
# 2. Incremental State Parity (Make & Unmake)
# ============================================================================


def test_incremental_state_parity_kingside_ep_and_promotions() -> None:
    """Exercise O-O (W & B), double pushes, EP (W & B), capture-promos, quiet promos, and full unmake."""
    fen = "r3k2r/1P1p1ppp/8/2P5/4p3/8/1p1P1PPP/R3K2R w KQkq - 0 1"
    moves = [
        "e1g1",   # White O-O
        "e8g8",   # Black O-O
        "d2d4",   # White double push (sets ep=d3)
        "e4d3",   # Black en passant capture
        "b7a8q",  # White capture-promotion to Queen
        "b2a1n",  # Black capture-promotion to Knight
        "a8a1",   # White Queen captures promoted Knight
        "d7d5",   # Black double push (sets ep=d6)
        "c5d6",   # White en passant capture
        "f8e8",   # Black quiet rook move (increments halfmove)
        "d6d7",   # White quiet pawn move (resets halfmove)
        "e8e7",   # Black quiet rook move
        "d7d8r",  # White quiet promotion to Rook
    ]
    _replay_sequence_and_check_parity(fen, moves)


def test_incremental_state_parity_queenside_castling_and_king_moves() -> None:
    """Exercise O-O-O (W & B), capture-promos to B/R, king moves, rook capture stripping castling."""
    # d4 pawn shields d8 from White's d1 rook after White castles queenside
    fen = "r3k2r/6P1/8/8/3p4/8/6p1/R3K2R w KQkq - 0 1"
    moves = [
        "e1c1",   # White O-O-O
        "e8c8",   # Black O-O-O
        "g7h8b",  # White capture-promotion to Bishop
        "g2h1r",  # Black capture-promotion to Rook
        "c1b1",   # White king move
        "c8b8",   # Black king move
        "h8f6",   # White bishop quiet move
        "h1h5",   # Black rook quiet move
    ]
    _replay_sequence_and_check_parity(fen, moves)

    # Capturing an opponent's unmoved rook must strip both sides' corresponding castling rights
    rook_cap_fen = "rn2k2r/8/8/8/8/8/8/R3K1NR w KQkq - 0 1"
    _replay_sequence_and_check_parity(rook_cap_fen, ["a1a8", "h8h1"])


def test_null_move_state_parity() -> None:
    """make_null_move + unmake_null_move preserves zobrist, ep, halfmove, and side."""
    board = chess.Board()
    board.push_uci("e2e4")  # ep square active (e3)
    fb = FastBoard.from_chess_board(board, history_hashes=[])
    orig_z = fb.zobrist
    orig_ep = fb.ep
    orig_hm = fb.halfmove
    orig_side = fb.side

    undo = fb.make_null_move()
    assert fb.side == (orig_side ^ 1)
    assert fb.ep == -1
    assert fb.halfmove == 0
    assert fb.zobrist != orig_z
    assert fb.recompute_state()[0] == fb.zobrist

    fb.unmake_null_move(undo)
    assert fb.side == orig_side
    assert fb.ep == orig_ep
    assert fb.halfmove == orig_hm
    assert fb.zobrist == orig_z
    _assert_fb_matches_fresh(fb, board, "after unmake_null_move")


# ============================================================================
# 3. Sliding Magic Attack Exactness vs Naive Ray-Casting
# ============================================================================


def test_sliding_magic_attacks_match_naive_ray_casting() -> None:
    """Verify rook_attacks and bishop_attacks across all 64 squares and varied occupancies."""
    rng = random.Random(20260405)
    fixed_occupancies = [
        0,
        MASK64,
        ms.RANK_1 | ms.RANK_8 | ms.FILE_MASK[0] | ms.FILE_MASK[7],
        0x0000001818000000,  # center 4 squares
        0xAA55AA55AA55AA55,  # checkerboard
        0x55AA55AA55AA55AA,
    ]
    random_occupancies = [rng.getrandbits(64) for _ in range(20)]
    all_occupancies = fixed_occupancies + random_occupancies

    for sq in range(64):
        # Include single-square and neighbor-ring blockers for each square
        sq_occs = [
            *all_occupancies,
            1 << sq,
            ms.KING_ATT[sq],
            (ms.KING_ATT[sq] | (1 << sq)) ^ MASK64,
        ]
        for occ in sq_occs:
            assert rook_attacks(sq, occ) == _naive_rook_attacks(sq, occ), (
                f"rook_attacks mismatch at sq={sq}, occ={occ:#x}"
            )
            assert bishop_attacks(sq, occ) == _naive_bishop_attacks(sq, occ), (
                f"bishop_attacks mismatch at sq={sq}, occ={occ:#x}"
            )


# ============================================================================
# 4. Static Exchange Evaluation (SEE)
# ============================================================================


def _see_uci(fen: str, uci: str) -> int:
    board = chess.Board(fen)
    fb = FastBoard.from_chess_board(board)
    mv = fb.from_chess_move(chess.Move.from_uci(uci))
    return see(fb, mv)


def test_see_winning_equal_losing_and_xray_captures() -> None:
    # Winning capture: PxQ undefended (+900) and PxQ defended by pawn (+800)
    assert _see_uci("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", "e4d5") == 900
    assert _see_uci("4k3/8/2p5/3q4/4P3/8/8/4K3 w - - 0 1", "e4d5") == 800

    # Equal trade: NxN defended by bishop (320 - 320 = 0)
    assert _see_uci("4k3/8/4b3/3n4/8/2N5/8/4K3 w - - 0 1", "c3d5") == 0

    # Losing capture: QxP defended by pawn (100 - 900 = -800)
    assert _see_uci("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5") == -800

    # X-ray battery: White R on d1 behind Q on d2 vs Black R on d5 defended by R on d8
    # Qxd5 (+500), Rxd5 (-900), Rxd5 (+500) => +100
    assert _see_uci("3rk3/8/8/3r4/8/8/3Q4/3RK3 w - - 0 1", "d2d5") == 100
    # Without the x-ray rook on d1, Qxd5 loses the exchange (500 - 900 = -400)
    assert _see_uci("3rk3/8/8/3r4/8/8/3Q4/4K3 w - - 0 1", "d2d5") == -400

    # Loop-discovered x-ray: White P on e4 captures Black P on d5 (+100).
    # If Black recaptures Bxd5, White's Rxd5 uncovers the x-ray R on d1 (winning the bishop),
    # so SEE minimax keeps Black from recapturing => +100.
    assert _see_uci("3rk3/8/4b3/3p4/4P3/8/3R4/3RK3 w - - 0 1", "e4d5") == 100
    # Without the d1 x-ray rook behind d2 rook, Black safely recaptures Bxd5 => 0.
    assert _see_uci("3rk3/8/4b3/3p4/4P3/8/3R4/4K3 w - - 0 1", "e4d5") == 0


# ============================================================================
# 5. Tactical Puzzles (Mates & Queen Tactics)
# ============================================================================


def test_tactical_mate_in_1_for_and_against() -> None:
    # Back-rank Mate-in-1 (Re8#)
    b_win = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    res_win = search_position(b_win, max_depth=4, min_depth=2, soft_time_s=1.0, hard_time_s=2.0)
    assert res_win["best_uci"] == "e1e8"
    assert res_win["best_move"] == chess.Move.from_uci("e1e8")
    assert res_win["score_cp"] >= 9000.0

    # Forced getting-mated-in-1 (White's only moves a3/a4 both allow Qh2#/Qh3#)
    b_lose = chess.Board("6k1/5ppp/8/8/8/6q1/P5r1/7K w - - 0 1")
    res_lose = search_position(b_lose, max_depth=4, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res_lose["best_move"] in b_lose.legal_moves
    assert res_lose["score_cp"] <= -9000.0


def test_tactical_mate_in_2_opera_and_legal() -> None:
    # Morphy's Opera Game: 1. Qb8+ Nxb8 2. Rd8#
    opera = chess.Board("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16")
    res_opera = search_position(opera, max_depth=5, min_depth=4, soft_time_s=1.5, hard_time_s=2.5)
    assert res_opera["best_uci"] == "b3b8"
    assert res_opera["score_cp"] >= 9000.0

    # Legal's Mate: 1. Bxf7+ Ke7 2. Nd5#
    legal = chess.Board("rn1qkbnr/ppp2ppp/3p4/4N3/2B1P3/2N5/PPPP1PPP/R1BbK2R w KQkq - 0 6")
    res_legal = search_position(legal, max_depth=5, min_depth=4, soft_time_s=1.5, hard_time_s=2.5)
    assert res_legal["best_uci"] == "c4f7"
    assert res_legal["score_cp"] >= 9000.0


def test_tactical_mate_in_3_qxh8() -> None:
    # Double-check queen sacrifice Mate-in-3: 1. Qxh8+ Kxh8 2. Rh3+ Kg8 3. Rh8#
    board = chess.Board("3r2kr/5p2/6pQ/6q1/8/2R5/1B3PPP/6K1 w - - 0 1")
    res = search_position(board, max_depth=6, min_depth=6, soft_time_s=2.0, hard_time_s=3.0)
    assert res["best_uci"] == "h6h8"
    assert res["score_cp"] >= 9000.0


def test_tactical_win_free_queen_and_avoid_blundered_queen() -> None:
    # Free undefended Black Queen on d5 capturable uniquely by White Knight on c3
    win_q = chess.Board("r3k2r/ppp1pppp/8/3q4/8/2N5/PPP1QPPP/R3K2R w KQkq - 0 1")
    res_win = search_position(win_q, max_depth=4, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res_win["best_uci"] == "c3d5"
    assert res_win["score_cp"] > 700.0

    # White Queen on d4 is attacked by Black Bishop on c5 (defended by b6 pawn);
    # White must move the Queen to safety and must not play Qxc5 or leave Qd4 en prise.
    save_q = chess.Board("4k3/p1p2ppp/1p6/2b5/3Q4/8/PPP2PPP/4K3 w - - 0 1")
    res_save = search_position(save_q, max_depth=4, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res_save["best_move"].from_square == chess.D4
    assert res_save["best_uci"] != "d4c5"
    assert res_save["score_cp"] > -100.0


# ============================================================================
# 6. Draw Handling (Stalemate Avoidance, Threefold Repetition, 50-Move Rule)
# ============================================================================


def test_draw_avoids_immediate_stalemate_when_winning() -> None:
    # White King on g5, Queen on f7 vs Black King on h8 + pawn on h6.
    # Greedy Kxh6 is immediate stalemate; winning moves keep a forced mate.
    board = chess.Board("7k/5Q2/7p/6K1/8/8/8/8 w - - 0 1")
    res = search_position(board, max_depth=4, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res["best_uci"] != "g5h6"
    after = board.copy()
    after.push(res["best_move"])
    assert not after.is_stalemate()
    assert res["score_cp"] > 500.0


def test_draw_threefold_repetition_avoid_when_winning_take_when_losing() -> None:
    # Build a 7-ply history where playing h1g1 reaches the initial position for the 3rd time.
    rep_cycle = ["e8d8", "g1h1", "d8e8", "h1g1", "e8d8", "g1h1", "d8e8"]

    # Case A: Winning White (K+Q+R vs K) must avoid h1g1 even with a huge neural prior on it.
    win_board = chess.Board("4k3/8/8/8/8/8/Q7/4K1R1 b - - 0 1")
    for uci in rep_cycle:
        win_board.push_uci(uci)
    res_win = search_position(
        win_board,
        root_priors={"h1g1": 0.99},
        max_depth=4,
        min_depth=3,
        soft_time_s=1.0,
        hard_time_s=2.0,
    )
    assert res_win["best_uci"] != "h1g1"
    assert res_win["score_cp"] > 500.0

    # Case B: Losing White (K+R vs K+Q+2R) must take h1g1 to claim the 3-fold repetition draw!
    lose_board = chess.Board("4k3/8/qrr5/8/8/8/8/4K1R1 b - - 0 1")
    for uci in rep_cycle:
        lose_board.push_uci(uci)
    res_lose = search_position(
        lose_board,
        max_depth=4,
        min_depth=3,
        soft_time_s=1.0,
        hard_time_s=2.0,
    )
    assert res_lose["best_uci"] == "h1g1"
    assert res_lose["score_cp"] == 0.0


def test_draw_fifty_move_clock() -> None:
    # Halfmove 99: quiet piece moves trigger 50-move draw (0 cp), while pawn push resets clock.
    b99 = chess.Board("4k3/8/8/8/8/8/P3Q3/4K3 w - - 99 60")
    res99 = search_position(b99, max_depth=4, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res99["best_uci"] in ("a2a3", "a2a4")
    assert res99["score_cp"] > 500.0

    # Halfmove 100 with no pawn moves or captures: every legal move scores 0.0 (50-move draw).
    b100 = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 100 60")
    res100 = search_position(b100, max_depth=3, min_depth=2, soft_time_s=1.0, hard_time_s=2.0)
    assert res100["best_move"] in b100.legal_moves
    assert res100["score_cp"] == 0.0


# ============================================================================
# 7. Search Contract (Single Move, Cancel, Progress, Root Children, Priors)
# ============================================================================


def test_search_single_legal_move_instant_return() -> None:
    # Only legal move is Kh1-h2 to escape Rd1 check
    board = chess.Board("6k1/5ppp/8/8/8/7P/5PP1/3r3K w - - 0 1")
    assert len(list(board.legal_moves)) == 1
    progress_events: list[dict[str, Any]] = []
    res = search_position(
        board,
        max_depth=12,
        on_progress=progress_events.append,
        root_active_experts=[{"id": 0, "weight": 0.7}],
        search_experts=[{"id": 1, "weight": 0.3}],
    )
    assert res["best_uci"] == "h1h2"
    assert res["best_move"] == chess.Move.from_uci("h1h2")
    assert res["nodes"] == 1
    assert res["qnodes"] == 0
    assert res["depth"] == 1
    assert res["pv"] == ["Kh2"]
    assert res["pv_uci"] == ["h1h2"]
    assert len(progress_events) == 1
    ev = progress_events[0]
    assert PROGRESS_REQUIRED_KEYS.issubset(ev.keys())
    assert ev["best_uci"] == "h1h2"
    assert ev["best_san"] == "Kh2"
    assert ev["active_experts"] == [{"id": 0, "weight": 0.7}]
    assert ev["search_experts"] == [{"id": 1, "weight": 0.3}]

    # Single legal move that delivers immediate checkmate maps to MATE-1 (9999.0)
    mate_only = chess.Board("3rkr2/3p1p2/8/8/8/8/6PP/R3r2K w - - 0 1")
    assert [m.uci() for m in mate_only.legal_moves] == ["a1e1"]
    res_mate = search_position(mate_only, max_depth=8)
    assert res_mate["best_uci"] == "a1e1"
    assert res_mate["score_cp"] == 9999.0
    assert res_mate["nodes"] == 1


def test_search_no_legal_moves_raises() -> None:
    # Checkmate position has zero legal moves
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    board.push_uci("e1e8")
    with pytest.raises(ValueError, match="no legal moves"):
        search_position(board)


def test_search_cancel_event_stops_cleanly_and_returns_legal_move() -> None:
    board = chess.Board()

    # Case A: Pre-set cancel_event stops immediately and still returns a legal move
    pre_cancel = threading.Event()
    pre_cancel.set()
    res_pre = search_position(
        board,
        max_depth=12,
        min_depth=4,
        soft_time_s=5.0,
        hard_time_s=5.0,
        cancel_event=pre_cancel,
    )
    assert res_pre["best_move"] in board.legal_moves
    assert res_pre["best_uci"] == res_pre["best_move"].uci()

    # Case B: Deterministic mid-search cancellation triggered inside on_progress at depth 2
    mid_cancel = threading.Event()
    seen_depths: list[int] = []

    def _cancel_at_depth_2(ev: dict[str, Any]) -> None:
        seen_depths.append(ev["depth"])
        if ev["depth"] >= 2:
            mid_cancel.set()

    res_mid = search_position(
        board,
        max_depth=14,
        min_depth=6,
        soft_time_s=5.0,
        hard_time_s=5.0,
        on_progress=_cancel_at_depth_2,
        cancel_event=mid_cancel,
    )
    assert res_mid["best_move"] in board.legal_moves
    # cancel_event is polled every 1024 nodes, so search must abort well before min_depth=6 / max_depth=14
    assert 2 <= res_mid["depth"] < 6
    assert seen_depths[:2] == [1, 2]


def test_search_on_progress_schema_and_root_children_tree_contract() -> None:
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    active_exp = [{"expert": "opening", "weight": 0.65}]
    search_exp = [{"expert": "tactics", "weight": 0.35}]
    root_priors = {"f1b5": 0.45, "f1c4": 0.35, "d2d4": 0.15, "a1h8": 0.99}  # includes illegal UCI
    ply1_priors = {
        "f1b5": {"a7a6": 0.60, "g8f6": 0.30, "h8a1": 0.50},
        "f1c4": {"f8c5": 0.55, "g8f6": 0.35},
        "e1e8": {"a7a6": 0.90},  # illegal root move
    }

    progress_events: list[dict[str, Any]] = []
    searcher = MimiSearcher(tt_size_bits=14)
    res = searcher.search(
        board,
        root_priors=root_priors,
        ply1_priors=ply1_priors,
        max_depth=4,
        min_depth=4,
        soft_time_s=3.0,
        hard_time_s=4.0,
        on_progress=progress_events.append,
        root_active_experts=active_exp,
        search_experts=search_exp,
    )

    assert res["best_move"] in board.legal_moves
    assert res["depth"] == 4
    assert len(progress_events) == 4

    # Validate every on_progress event schema and move legality
    for expected_d, ev in enumerate(progress_events, start=1):
        assert PROGRESS_REQUIRED_KEYS.issubset(ev.keys())
        assert ev["depth"] == expected_d
        assert ev["max_depth"] == 4
        bm = chess.Move.from_uci(ev["best_uci"])
        assert bm in board.legal_moves
        assert ev["best_san"] == board.san(bm)
        assert isinstance(ev["pv"], list) and isinstance(ev["pv_uci"], list)
        assert len(ev["pv"]) == len(ev["pv_uci"]) >= 1
        assert ev["pv_uci"][0] == ev["best_uci"]
        assert ev["nodes"] >= 1
        assert ev["ms"] >= 0.0
        assert ev["active_experts"] == active_exp
        assert ev["search_experts"] == search_exp
        assert isinstance(ev["candidates"], list) and 1 <= len(ev["candidates"]) <= 6
        assert ev["candidates"][0]["status"] == "best"
        assert ev["candidates"][0]["uci"] == ev["best_uci"]
        for cand in ev["candidates"]:
            assert {"uci", "san", "prob", "ev", "status"}.issubset(cand.keys())
            assert chess.Move.from_uci(cand["uci"]) in board.legal_moves

        # Replay PV to confirm full legality & SAN agreement
        tb = board.copy(stack=False)
        for p_san, p_uci in zip(ev["pv"], ev["pv_uci"]):
            pmv = chess.Move.from_uci(p_uci)
            assert pmv in tb.legal_moves
            assert tb.san(pmv) == p_san
            tb.push(pmv)

    # Validate root_children schema, legality, alternating 'who', and depth <= 4
    root_children = res["root_children"]
    assert isinstance(root_children, list)
    assert 1 <= len(root_children) <= 8
    assert root_children[0]["uci"] == res["best_uci"]
    assert root_children[0]["pv"] is True

    max_seen_ply = 0

    def _validate_tree(nodes: list[dict[str, Any]], cur_board: chess.Board, ply: int) -> None:
        nonlocal max_seen_ply
        assert ply <= 4, f"root_children exceeded depth 4 (ply={ply})"
        for node in nodes:
            max_seen_ply = max(max_seen_ply, ply)
            assert set(node.keys()) == ROOT_CHILD_REQUIRED_KEYS
            expected_who = "mimi" if (ply % 2 == 1) else "you"
            assert node["who"] == expected_who
            assert isinstance(node["prob"], int) and 0 <= node["prob"] <= 100
            assert isinstance(node["ev"], str) and node["ev"][0] in ("+", "-")
            assert isinstance(node["pv"], bool)
            cmv = chess.Move.from_uci(node["uci"])
            assert cmv in cur_board.legal_moves
            assert cur_board.san(cmv) == node["san"]
            assert isinstance(node["children"], list)

            # Check neural prior prob propagation for known moves at ply 1 & ply 2
            if ply == 1 and node["uci"] in root_priors:
                assert node["prob"] == round(root_priors[node["uci"]] * 100)

            cur_board.push(cmv)
            try:
                if ply == 1 and node["uci"] in ply1_priors:
                    p1_map = ply1_priors[node["uci"]]
                    for ch in node["children"]:
                        if ch["uci"] in p1_map:
                            assert ch["prob"] == round(p1_map[ch["uci"]] * 100)
                if node["children"]:
                    _validate_tree(node["children"], cur_board, ply + 1)
            finally:
                cur_board.pop()

    _validate_tree(root_children, board.copy(stack=False), 1)
    assert 3 <= max_seen_ply <= 4


def test_neural_priors_do_not_override_forced_mate() -> None:
    """Even with extreme adversarial priors (including illegal UCIs), forced mate still wins."""
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    res = search_position(
        board,
        root_priors={"g1h1": 0.99, "e1e8": 0.001, "a1h8": 1.0},
        ply1_priors={"g1h1": {"g8f8": 0.95}},
        max_depth=4,
        min_depth=2,
        soft_time_s=1.0,
        hard_time_s=2.0,
    )
    assert res["best_uci"] == "e1e8"
    assert res["score_cp"] >= 9000.0


# ============================================================================
# 8. Iteration 2: Correction History, Singular Extensions, Histories, Eval Polish & Hook
# ============================================================================


def test_iter2_correction_history_and_cont_cap_histories_populate_and_stay_bounded() -> None:
    """Pawn-hash corr_hist, 1-ply cont_hist, and cap_hist populate during search and remain bounded."""
    board = chess.Board("r1bqk2r/1p2bppp/p1np1n2/4p3/3NP3/2N1B3/PPP1QPPP/R3KB1R w KQkq - 2 9")
    searcher = MimiSearcher(tt_size_bits=16)
    res = searcher.search(board, max_depth=6, min_depth=6, soft_time_s=3.0, hard_time_s=4.0)
    assert res["best_move"] in board.legal_moves
    assert res["depth"] == 6

    # Correction history updated for pawn structures and bounded within [-24576, 24576]
    corr_nonzero = [v for side_tbl in searcher.corr_hist for v in side_tbl if v != 0]
    assert len(corr_nonzero) > 0
    assert all(-24576 <= v <= 24576 for v in corr_nonzero)

    # 1-ply continuation history lazily allocated and bounded within [-16384, 16384]
    cont_rows = [row for row in searcher.cont_hist if row is not None]
    assert len(cont_rows) > 0
    cont_nonzero = [v for row in cont_rows for v in row if v != 0]
    assert len(cont_nonzero) > 0
    assert all(-16384 <= v <= 16384 for v in cont_nonzero)

    # Capture history populated and bounded within [-16384, 16384]
    cap_nonzero = [v for v in searcher.cap_hist if v != 0]
    assert len(cap_nonzero) > 0
    assert all(-16384 <= v <= 16384 for v in cap_nonzero)


def test_iter2_singular_extension_excluded_move_and_multicut_semantics() -> None:
    """Verify excluded_move skips TT overwrite, handles sole legal move as singular, and triggers Multi-Cut."""
    # 1) Sole legal move excluded: must return alpha (singular), NOT mate or stalemate, and leave TT untouched
    sole_board = chess.Board("6k1/5ppp/8/8/8/7P/5PP1/3r3K w - - 0 1")
    fb = FastBoard.from_chess_board(sole_board)
    only_mv = fb.from_chess_move(chess.Move.from_uci("h1h2"))
    searcher = MimiSearcher(tt_size_bits=14)
    searcher._reset_heuristics()
    searcher.hard_deadline = 1e12

    key = fb.zobrist
    slot = key & searcher.tt_mask
    assert searcher.tt_key[slot] == 0

    s_beta = 120
    val = searcher._negamax(fb, 4, s_beta - 1, s_beta, 1, False, -1, 0, True, only_mv)
    assert val == s_beta - 1  # Strictly < s_beta -> singular!
    assert searcher.tt_key[slot] == 0  # Excluded search must NOT write TT
    _assert_fb_matches_fresh(fb, sole_board, "after excluded sole-move search")

    # 2) _singular_ext on a forced tactical capture (free queen on d5, only winning move c3d5):
    #    with tt_score_adj=800, excluding c3d5 fails low -> se_ext >= 1!
    win_q = chess.Board("r3k2r/ppp1pppp/8/3q4/8/2N5/PPP1QPPP/R3K2R w KQkq - 0 1")
    fb_q = FastBoard.from_chess_board(win_q)
    nxd5 = fb_q.from_chess_move(chess.Move.from_uci("c3d5"))
    ext, mc_sc = searcher._singular_ext(fb_q, 8, 900, 1, -1, 0, False, False, nxd5, 800)
    assert ext in (1, 2)
    assert mc_sc == 0
    _assert_fb_matches_fresh(fb_q, win_q, "after singular extension check")

    # 3) Multi-Cut: when two different moves both crush beta (e.g. White up a full Queen & Rook, beta=-500),
    #    excluding one move still easily beats beta -> returns (-99, mc_score >= beta)!
    mc_board = chess.Board("4k3/8/8/8/8/8/3Q4/3RK3 w - - 0 1")
    fb_mc = FastBoard.from_chess_board(mc_board)
    q_mv = fb_mc.from_chess_move(chess.Move.from_uci("d2d8"))
    ext_mc, mc_val = searcher._singular_ext(fb_mc, 8, -200, 1, -1, 0, False, False, q_mv, 1200)
    assert ext_mc == -99
    assert mc_val >= -200
    _assert_fb_matches_fresh(fb_mc, mc_board, "after multi-cut check")


def test_iter2_deep_tactical_sacrifices_and_combos() -> None:
    """Solve deep multi-move tactical sacrifices (WAC.004 Qxh7+!, WAC.010 Rxh7!, WAC.014 Mate-in-4 Qxh7+!)."""
    # WAC.004: 1. Qxh7+! Kxh7 2. hxg6# (queen sacrifice mating combo)
    wac004 = chess.Board("r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1")
    res004 = search_position(wac004, max_depth=6, min_depth=5, soft_time_s=2.0, hard_time_s=3.0)
    assert res004["best_uci"] == "h6h7"
    assert res004["score_cp"] >= 9000.0

    # WAC.010: 1. Rxh7! (rook sacrifice winning material/attack)
    wac010 = chess.Board("2br2k1/2q3rn/p2NppQ1/2p1P3/Pp5R/4P3/1P3PPP/3R2K1 w - - 0 1")
    res010 = search_position(wac010, max_depth=8, min_depth=7, soft_time_s=2.5, hard_time_s=4.0)
    assert res010["best_uci"] == "h4h7"
    assert res010["score_cp"] > 200.0

    # WAC.014: 1. Qxh7+! Kxh7 2. Rh3+ Kg8 3. Bh7+ Kh8 4. Bg6+ Kg8 5. Rh8# (deep queen sacrifice!)
    wac014 = chess.Board("r2rb1k1/pp1q1p1p/2n1p1p1/2bp4/5P2/PP1BPR1Q/1BPN2PP/R5K1 w - - 0 1")
    res014 = search_position(wac014, max_depth=9, min_depth=8, soft_time_s=3.0, hard_time_s=5.0)
    assert res014["best_uci"] == "h3h7"
    assert res014["score_cp"] >= 9000.0


def test_iter2_classical_eval_pawn_threats_and_endgame_drawishness() -> None:
    """Verify Stage-2 pawn threat bonuses and KR vs KB/KN & OCB endgame drawishness scaling."""
    # Pawn threat on enemy Queen (+70 cp bonus vs queen on adjacent non-attacked square with ~equal PSQT)
    b_threat = chess.Board("4k3/8/8/2q5/3P4/8/8/4K3 w - - 0 1")
    b_safe = chess.Board("4k3/8/8/1q6/3P4/8/8/4K3 w - - 0 1")
    fb_t = FastBoard.from_chess_board(b_threat)
    fb_s = FastBoard.from_chess_board(b_safe)
    ev_t = ms.evaluate_classical(fb_t, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    ev_s = ms.evaluate_classical(fb_s, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    assert ev_t - ev_s >= 60  # +70 cp pawn-vs-queen threat dominates minor PSQT delta

    # KR vs KB (pawnless theoretical draw): scaled by *0.5 so eval is modest (< 170 cp despite ~215 cp raw diff)
    kr_kb = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/8/8/8/3RK3 w - - 0 1"))
    ev_kr_kb = ms.evaluate_classical(kr_kb, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    assert 0 < ev_kr_kb < 170

    # KR vs KN (pawnless theoretical draw): scaled by *0.5
    kr_kn = FastBoard.from_chess_board(chess.Board("4k3/8/8/4n3/8/8/8/3RK3 w - - 0 1"))
    ev_kr_kn = ms.evaluate_classical(kr_kn, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    assert 0 < ev_kr_kn < 180

    # Pawnless opposite-colored bishops: dead draw (0 + 12 tempo = 12 cp)
    ocb_empty = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/8/8/8/3BK3 w - - 0 1"))
    ev_ocb0 = ms.evaluate_classical(ocb_empty, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    assert ev_ocb0 == 12

    # Opposite-colored bishops with extra pawns: scaled by *0.65 (still positive, clearly damped vs same-color)
    ocb_p = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/3PP3/8/8/2B1K3 w - - 0 1"))
    scb_p = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/3PP3/8/8/3BK3 w - - 0 1"))
    # Wait: c1 is dark, d1 is light; e5 is dark -> (c1, e5) same-color, (d1, e5) opposite-color
    ev_same = ms.evaluate_classical(ocb_p, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    ev_opp = ms.evaluate_classical(scb_p, eht_key=[-1] * ms.EVAL_HT_SIZE, eht_val=[0] * ms.EVAL_HT_SIZE)
    assert 0 < ev_opp < ev_same


def test_iter2_pluggable_evaluator_hook_for_nnue() -> None:
    """Pluggable evaluator hook works via both set_evaluator() and search_position(evaluator=...)."""
    calls: list[int] = []

    def _stub_nnue(fb: FastBoard, alpha: int, beta: int) -> int:
        calls.append(fb.zobrist)
        # Material-only stub evaluator
        return 77 if fb.side == ms.WHITE else -77

    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    fb = FastBoard.from_chess_board(board)

    # 1) Direct per-search evaluator injection without mutating global state
    assert ms.get_evaluator() is None
    res = search_position(board, max_depth=2, min_depth=2, soft_time_s=1.0, hard_time_s=2.0, evaluator=_stub_nnue)
    assert res["best_move"] in board.legal_moves
    assert len(calls) > 0

    # 2) Global hook via set_evaluator / get_evaluator with guaranteed cleanup
    calls.clear()
    ms.set_evaluator(_stub_nnue)
    try:
        assert ms.get_evaluator() is _stub_nnue
        assert ms.evaluate(fb) == -77
        res2 = search_position(board, max_depth=2, min_depth=2, soft_time_s=1.0, hard_time_s=2.0)
        assert res2["best_move"] in board.legal_moves
        assert len(calls) > 0
    finally:
        ms.set_evaluator(None)
    assert ms.get_evaluator() is None


# ============================================================================
# 9. Iteration 3: Incremental Big-Int SWAR NNUE Integration
# ============================================================================


def test_iter3_nnue_incremental_accumulator_parity_over_5000_nodes() -> None:
    """Verify fb.nnue_w/fb.nnue_b match build_accumulators() across 12,000+ make/unmake nodes."""
    net = ms._DEFAULT_NNUE
    assert net is not None, "Expected default mimi_nnue.bin to be loaded"

    positions = [
        (chess.STARTING_FEN, 3),  # 8,902 leaf nodes (quiet, double push, captures)
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),  # 2,039 (castles, EP)
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2),  # 191 (EP pins)
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),  # 264 (promos & castles)
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),  # 1,486 (cap-promos, pins)
    ]

    checked = 0
    mismatches = 0
    flags_seen: set[int] = set()

    def _walk(fb: FastBoard, depth: int) -> None:
        nonlocal checked, mismatches
        aw, ab = net.build_accumulators(fb.board)
        checked += 1
        if fb.nnue_w != aw or fb.nnue_b != ab:
            mismatches += 1
        if depth == 0:
            return
        us = fb.side
        them = us ^ 1
        for mv in fb.gen_moves():
            fl = mv >> 12
            undo = fb.make_move(mv)
            if not fb.is_attacked(fb.king_sq[us], them):
                flags_seen.add(fl)
                _walk(fb, depth - 1)
            fb.unmake_move(mv, undo)
            if fb.nnue_w != aw or fb.nnue_b != ab:
                mismatches += 1

    for fen, depth in positions:
        fb = FastBoard.from_chess_board(chess.Board(fen))
        _walk(fb, depth)

    assert checked >= 12_000
    assert mismatches == 0
    # Must cover quiet, double push, K/Q castle, capture, EP, and all 8 promotion flags
    assert {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15}.issubset(flags_seen)

    # Null move leaves accumulators untouched
    fb_null = FastBoard.from_chess_board(chess.Board())
    orig_nw, orig_nb = fb_null.nnue_w, fb_null.nnue_b
    nu = fb_null.make_null_move()
    assert (fb_null.nnue_w, fb_null.nnue_b) == (orig_nw, orig_nb)
    fb_null.unmake_null_move(nu)
    assert (fb_null.nnue_w, fb_null.nnue_b) == (orig_nw, orig_nb)


def test_iter3_nnue_eval_exactness_symmetry_and_endgame_guards() -> None:
    """Verify middlegame NNUE matches eval_board (no tempo), mirror symmetry, and endgame guards."""
    net = ms._DEFAULT_NNUE
    assert net is not None

    # Middlegame (n_pieces > 6): evaluate() == evaluate_nnue() == net.eval_board(fb) exactly
    mg_fens = [
        chess.STARTING_FEN,
        "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 0 8",
        "r1bqk2r/1p2bppp/p1np1n2/4p3/3NP3/2N1B3/PPP1QPPP/R3KB1R b KQkq - 2 9",
    ]
    for fen in mg_fens:
        b = chess.Board(fen)
        fb = FastBoard.from_chess_board(b)
        full = net.eval_board(fb)
        assert ms.evaluate_nnue(fb) == full
        assert ms.evaluate(fb) == full
        # Color-mirror symmetry (exact for MNN1; <= 1 cp for MNR1 floor-div // 24)
        fb_m = FastBoard.from_chess_board(b.mirror())
        assert abs(ms.evaluate_nnue(fb) - ms.evaluate_nnue(fb_m)) <= (1 if net.is_residual else 0)

    # Endgame drawishness scaling (n_pieces <= 6) + color-mirror symmetry
    eg_fens = [
        "4k3/8/8/4b3/8/8/8/3RK3 w - - 0 1",       # KR vs KB
        "4k3/8/8/4n3/8/8/8/3RK3 w - - 0 1",       # KR vs KN
        "4k3/8/8/4b3/8/8/8/3BK3 w - - 0 1",       # Pawnless OCB
        "4k3/8/8/4b3/3PP3/8/8/3BK3 w - - 0 1",    # OCB + 2P
        "8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1",        # KQ vs K
        "k7/8/2K5/8/8/8/3BN3/8 w - - 0 1",        # KBN vs K
    ]
    for fen in eg_fens:
        b = chess.Board(fen)
        diff = abs(
            ms.evaluate_nnue(FastBoard.from_chess_board(b))
            - ms.evaluate_nnue(FastBoard.from_chess_board(b.mirror()))
        )
        assert diff <= (1 if net.is_residual else 0), f"Endgame symmetry mismatch ({diff} cp) for {fen}"

    # Specific guard assertions
    kr_kb = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/8/8/8/3RK3 w - - 0 1"))
    raw_kr_kb = net.eval_board(kr_kb)
    assert raw_kr_kb > 0
    assert ms.evaluate_nnue(kr_kb) == (raw_kr_kb >> 1)

    # Active-rook KR vs KN (positive raw eval -> *0.5 drawish fortress guard)
    kr_kn = FastBoard.from_chess_board(chess.Board("4k3/3R4/8/4n3/8/8/8/4K3 w - - 0 1"))
    raw_kr_kn = net.eval_board(kr_kn)
    assert raw_kr_kn > 0
    assert ms.evaluate_nnue(kr_kn) == (raw_kr_kn >> 1)

    # Passive-rook KR vs KN: verify exact guard branch matches sign of raw eval
    kr_kn_p = FastBoard.from_chess_board(chess.Board("4k3/8/8/4n3/8/8/8/3RK3 w - - 0 1"))
    raw_kr_kn_p = net.eval_board(kr_kn_p)
    expected_kr_kn_p = (raw_kr_kn_p >> 1) if raw_kr_kn_p > 0 else (-((-raw_kr_kn_p) >> 3) if raw_kr_kn_p < 0 else 0)
    assert ms.evaluate_nnue(kr_kn_p) == expected_kr_kn_p

    ocb0 = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/8/8/8/3BK3 w - - 0 1"))
    assert ms.evaluate_nnue(ocb0) == 0

    ocb_p = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/3PP3/8/8/3BK3 w - - 0 1"))
    raw_ocb_p = net.eval_board(ocb_p)
    assert raw_ocb_p > 0
    assert ms.evaluate_nnue(ocb_p) == (raw_ocb_p * 65) // 100

    scb_p = FastBoard.from_chess_board(chess.Board("4k3/8/8/4b3/3PP3/8/8/2B1K3 w - - 0 1"))
    raw_scb_p = net.eval_board(scb_p)
    assert raw_scb_p > 0
    assert ms.evaluate_nnue(scb_p) == raw_scb_p

    # Mop-up strictly prefers cornered enemy king over centered enemy king
    kq_center = FastBoard.from_chess_board(chess.Board("8/8/8/3k4/8/4K3/4Q3/8 w - - 0 1"))
    kq_corner = FastBoard.from_chess_board(chess.Board("k7/8/2K5/8/8/8/4Q3/8 w - - 0 1"))
    assert ms.evaluate_nnue(kq_corner) > ms.evaluate_nnue(kq_center)

    # KBN vs K strictly prefers bishop-colored corner (d2 is dark -> h8 dark corner > a8 light corner)
    kbn_wrong = FastBoard.from_chess_board(chess.Board("k7/8/2K5/8/8/8/3BN3/8 w - - 0 1"))
    kbn_right = FastBoard.from_chess_board(chess.Board("7k/8/5K2/8/8/8/3BN3/8 w - - 0 1"))
    assert ms.evaluate_nnue(kbn_right) > ms.evaluate_nnue(kbn_wrong)


def test_iter3_nnue_endgame_conversion_and_tactics() -> None:
    """NNUE search converts KQ vs K and KR vs K to checkmate and solves tactical mates."""
    for name, fen, max_plies in (
        ("KQ vs K", "8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1", 36),
        ("KR vs K", "8/8/8/3k4/8/8/4R3/4K3 w - - 0 1", 40),
    ):
        b = chess.Board(fen)
        searcher = MimiSearcher(tt_size_bits=14)
        for _ in range(max_plies):
            if b.is_game_over():
                break
            if b.turn == chess.WHITE:
                res = searcher.search(b, max_depth=6, min_depth=6, soft_time_s=0.5, hard_time_s=1.0)
                mv = res["best_move"]
            else:
                # Opponent flees to center squares for maximum resistance
                mv = min(b.legal_moves, key=lambda m: ms.CENTER_MANHATTAN[m.to_square])
            b.push(mv)
        assert b.is_checkmate(), f"NNUE failed to convert {name}: {b.fen()}"


def test_iter3_classical_override_and_nnue_disable_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit evaluate_classical selection, _DEFAULT_NNUE=None fallback, and MIMI_DISABLE_NNUE=1 all work."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    fb = FastBoard.from_chess_board(board)

    # 1) Explicit evaluate_classical via MimiSearcher(evaluator=...) and set_evaluator(...)
    s_cl = MimiSearcher(tt_size_bits=14, evaluator=ms.evaluate_classical)
    res_cl = s_cl.search(board, max_depth=3, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res_cl["best_move"] in board.legal_moves
    assert s_cl._active_eval is None
    assert s_cl._use_fast_nnue is False

    ms.set_evaluator(ms.evaluate_classical)
    try:
        assert ms.evaluate(fb) == ms.evaluate_classical(fb)
    finally:
        ms.set_evaluator(None)

    # 2) Graceful fallback when _DEFAULT_NNUE is None
    monkeypatch.setattr(ms, "_DEFAULT_NNUE", None)
    assert ms.evaluate(fb) == ms.evaluate_classical(fb)
    assert ms.evaluate_nnue(fb) == ms.evaluate_classical(fb)
    res_fb = search_position(board, max_depth=3, min_depth=3, soft_time_s=1.0, hard_time_s=2.0)
    assert res_fb["best_move"] in board.legal_moves

    # 3) MIMI_DISABLE_NNUE=1 env var cleanly disables NNUE loading on import
    env = dict(os.environ, MIMI_DISABLE_NNUE="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, chess; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import mimi_search as ms; "
                "assert ms._DEFAULT_NNUE is None; "
                "fb = ms.FastBoard.from_chess_board(chess.Board()); "
                "assert fb.nnue_w == 0 and fb.nnue_b == 0; "
                "assert ms.evaluate(fb) == ms.evaluate_classical(fb)"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"MIMI_DISABLE_NNUE=1 failed: {proc.stderr}"


# ============================================================================
# 10. Iteration 4: MNR1 Residual Eval, QSearch Speedups, RFP & Prior Fixes
# ============================================================================


def test_iter4_make_move_q_and_unmake_move_q_exact_parity() -> None:
    """make_move_q / unmake_move_q matches make_move / unmake_move on every field except history_hashes."""
    fens = [
        # Captures + castling rights stripping via rook capture + active EP
        "rn2k2r/ppp1p1pp/8/3pPp2/8/8/PPP1PPPP/R3K2R w KQkq f6 0 1",
        # Black EP + captures
        "r3k2r/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/R3K2R b KQkq d3 0 1",
        # White & Black quiet promotions + capture-promotions (all promo flags)
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1",
        # King captures
        "4k3/8/8/8/3r4/4K3/8/8 w - - 0 1",
        "4k3/4R3/8/8/8/8/8/4K3 b - - 0 1",
    ]
    flags_tested: set[int] = set()
    for fen in fens:
        b = chess.Board(fen)
        fb_ref = FastBoard.from_chess_board(b, history_hashes=[12345])
        fb_q = fb_ref.copy()
        # Include all captures and all promotion variants (fl >= 4)
        q_moves = [mv for mv in fb_ref.gen_moves() if (mv >> 12) >= 4]
        assert q_moves
        for mv in q_moves:
            flags_tested.add(mv >> 12)
            u_ref = fb_ref.make_move(mv)
            u_q = fb_q.make_move_q(mv)

            assert u_q == u_ref
            assert fb_q.bb == fb_ref.bb
            assert fb_q.occ == fb_ref.occ
            assert fb_q.occ_all == fb_ref.occ_all
            assert fb_q.board == fb_ref.board
            assert fb_q.side == fb_ref.side
            assert fb_q.castling == fb_ref.castling
            assert fb_q.ep == fb_ref.ep
            assert fb_q.halfmove == fb_ref.halfmove
            assert fb_q.king_sq == fb_ref.king_sq
            assert fb_q.zobrist == fb_ref.zobrist
            assert fb_q.pawn_hash == fb_ref.pawn_hash
            assert fb_q.psqt_score == fb_ref.psqt_score
            assert fb_q.phase == fb_ref.phase
            assert fb_q.nnue_w == fb_ref.nnue_w
            assert fb_q.nnue_b == fb_ref.nnue_b
            # Key invariant: make_move_q skips history_hashes mutation
            assert fb_q.history_hashes == [12345]

            fb_ref.unmake_move(mv, u_ref)
            fb_q.unmake_move_q(mv, u_q)
            _assert_fb_matches_fresh(fb_q, b, f"post unmake_move_q {fen} mv={mv}")
            assert fb_q.history_hashes == [12345]

    assert {4, 5, 8, 9, 10, 11, 12, 13, 14, 15}.issubset(flags_tested)


def test_iter4_gen_captures_target_mask_exact_parity() -> None:
    """gen_captures(target_mask) returns the exact filtered capture subset while always keeping promotions."""
    fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3",
    ]
    for fen in fens:
        fb = FastBoard.from_chess_board(chess.Board(fen))
        full_caps = fb.gen_captures()
        assert fb.gen_captures(-1) == full_caps

        them = fb.side ^ 1
        them_off = 6 if them else 0
        bb = fb.bb
        masks = [
            0,
            bb[them_off + 4],
            bb[them_off + 3] | bb[them_off + 4],
            bb[them_off + 1] | bb[them_off + 2] | bb[them_off + 3] | bb[them_off + 4],
            bb[them_off],
        ]
        for mask in masks:
            got = set(fb.gen_captures(mask))
            expected: set[int] = set()
            for mv in full_caps:
                fl = mv >> 12
                t = (mv >> 6) & 63
                if fl & 8:
                    # Quiet promotions and capture-promotions are ALWAYS kept
                    expected.add(mv)
                elif fl == 5:
                    cap_sq = t - 8 if fb.side == 0 else t + 8
                    if mask & (1 << cap_sq):
                        expected.add(mv)
                else:
                    if mask & (1 << t):
                        expected.add(mv)
            assert got == expected, f"target_mask mismatch on {fen} mask={mask:#x}"


def test_iter4_mnr1_residual_eval_and_inlined_search_parity() -> None:
    """Verify default NNUE (MKB1 H=64/128) eval in evaluate_nnue matches inlined _qsearch/_negamax EHT values."""
    net = ms._DEFAULT_NNUE
    assert net is not None
    assert net.is_king_bucketed is True
    assert net.is_residual is False
    assert net.hidden_size in (64, 128)
    assert ms._NNUE_BYTES == 2 * net.hidden_size
    assert ms._NNUE_IS_KB is True
    assert ms._NNUE_IS_RESIDUAL is False
    assert ms._TRACK_PSQT is False

    fens = [
        chess.STARTING_FEN,
        "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 2 8",
        "r2qkb1r/1p2pppp/p1np1n2/6B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 1 7",
    ]
    for fen in fens:
        b = chess.Board(fen)
        fb = FastBoard.from_chess_board(b)
        expected = net.eval_board(fb)
        assert ms.evaluate_nnue(fb) == expected

        # Run a shallow _qsearch to populate searcher.eht_val via the inlined fast-NNUE path
        s = MimiSearcher(tt_size_bits=12)
        s._reset_heuristics()
        assert s._use_fast_nnue is True
        s.hard_deadline = 1e12
        s._qsearch(fb, -ms.INF, ms.INF, 0, 10, False)
        slot = fb.zobrist & ms.EVAL_HT_MASK
        assert s.eht_key[slot] == fb.zobrist
        assert s.eht_val[slot] == expected


def test_iter4_rfp_tactical_accuracy_and_no_neural_lmr_distortion() -> None:
    """Fixed RFP polarity solves sharp WAC tactics; root priors do not cause LMR distortion blunders."""
    # WAC.001 (1. Qg6! wins), WAC.011 (1. Bxc6!), WAC.013 (1. Qxf8+!)
    wac001 = chess.Board("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1")
    res001 = search_position(wac001, max_depth=7, min_depth=7, soft_time_s=2.0, hard_time_s=3.0)
    assert res001["best_uci"] == "g3g6"

    wac011 = chess.Board("r1b1kb1r/3q1ppp/pBp1pn2/8/Np3P2/5B2/PPP3PP/R2Q1RK1 w kq - 0 1")
    res011 = search_position(wac011, max_depth=7, min_depth=7, soft_time_s=2.0, hard_time_s=3.0)
    assert res011["best_uci"] == "f3c6"

    wac013 = chess.Board("5rk1/pp4p1/2n1p2p/2Npq3/2p5/6P1/P3P1BP/R4Q1K w - - 0 1")
    res013 = search_position(wac013, max_depth=5, min_depth=5, soft_time_s=1.0, hard_time_s=2.0)
    assert res013["best_uci"] == "f1f8"

    # Italian turning point: root_priors with low prior on blunder c4c5 and high prior on b1c3 must NOT
    # distort LMR into playing c4c5??
    italian = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2BPP3/2P2N2/PP3PPP/RNBQ1RK1 w - - 1 7")
    res_it = search_position(
        italian,
        root_priors={"b1c3": 0.30, "c4c5": 0.001},
        max_depth=6,
        min_depth=5,
        soft_time_s=1.0,
        hard_time_s=2.0,
    )
    assert res_it["best_move"] in italian.legal_moves
    assert res_it["best_uci"] != "c4c5"


# ============================================================================
# 11. Iteration 5: Mirrored 8-King-Bucket SCReLU NNUE (MKB1)
# ============================================================================


def test_iter5_mkb1_incremental_swar_parity_15000_nodes_all_flags_and_boundaries() -> None:
    """Verify 15,000+ node MKB1 incremental SWAR parity across all 14 flags, king boundaries, and castling."""
    net = ms._DEFAULT_NNUE
    assert net is not None and net.is_king_bucketed is True

    positions = [
        (chess.STARTING_FEN, 3),  # 8,902 leaf nodes
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),  # 2,039
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2),  # 191
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),  # 264
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),  # 1,486
        # Open king & castling boundary positions (O-O, O-O-O, d/e mirror crossing, bucket crossing, king caps)
        ("r3k2r/p3p3/8/8/8/8/P3P3/R3K2R w KQkq - 0 1", 2),
        ("r3k2r/p3p3/8/8/8/8/P3P3/R3K2R b KQkq - 0 1", 2),
        ("4k3/3n1r2/8/8/8/8/3N1R2/4K3 w - - 0 1", 2),
        ("3k4/2r1n3/8/8/8/8/3r1n2/4K3 w - - 0 1", 2),
        ("r3k2r/1P4p1/8/8/8/8/1p4P1/R3K2R w KQkq - 0 1", 2),
    ]

    checked = 0
    mismatches = 0
    flags_seen: set[int] = set()
    w_castles: set[int] = set()
    b_castles: set[int] = set()
    king_same_kctx = 0
    king_cross_bucket = 0
    king_cross_mirror = 0

    def _walk(fb: FastBoard, depth: int) -> None:
        nonlocal checked, mismatches, king_same_kctx, king_cross_bucket, king_cross_mirror
        aw, ab = net.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])
        exp_kw = ms._KING_KCTX_W[fb.king_sq[0]]
        exp_kb = ms._KING_KCTX_B[fb.king_sq[1]]
        checked += 1
        if fb.nnue_w != aw or fb.nnue_b != ab or fb.kctx_w != exp_kw or fb.kctx_b != exp_kb:
            mismatches += 1
        if depth == 0:
            return
        us = fb.side
        them = us ^ 1
        for mv in fb.gen_moves():
            fl = mv >> 12
            f = mv & 63
            p = fb.board[f]
            old_kw, old_kb = fb.kctx_w, fb.kctx_b
            undo = fb.make_move(mv)
            if not fb.is_attacked(fb.king_sq[us], them):
                flags_seen.add(fl)
                if fl in (2, 3):
                    if us == 0:
                        w_castles.add(fl)
                    else:
                        b_castles.add(fl)
                if p == 5:
                    new_kw = fb.kctx_w
                    if new_kw == old_kw:
                        king_same_kctx += 1
                    else:
                        if (new_kw >> 1) != (old_kw >> 1):
                            king_cross_bucket += 1
                        if (new_kw & 1) != (old_kw & 1):
                            king_cross_mirror += 1
                elif p == 11:
                    new_kb = fb.kctx_b
                    if new_kb == old_kb:
                        king_same_kctx += 1
                    else:
                        if (new_kb >> 1) != (old_kb >> 1):
                            king_cross_bucket += 1
                        if (new_kb & 1) != (old_kb & 1):
                            king_cross_mirror += 1
                _walk(fb, depth - 1)
            fb.unmake_move(mv, undo)
            if fb.nnue_w != aw or fb.nnue_b != ab or fb.kctx_w != exp_kw or fb.kctx_b != exp_kb:
                mismatches += 1

    for fen, depth in positions:
        fb = FastBoard.from_chess_board(chess.Board(fen))
        _walk(fb, depth)

    assert checked >= 15_000, f"Expected >= 15,000 checked nodes, got {checked}"
    assert mismatches == 0
    assert {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15}.issubset(flags_seen)
    assert w_castles == {2, 3}
    assert b_castles == {2, 3}
    assert king_same_kctx > 0
    assert king_cross_bucket > 0
    assert king_cross_mirror > 0

    # Dedicated make_move_q / unmake_move_q verification on king captures crossing bucket & mirror boundaries
    king_cap_cases = [
        ("4k3/8/8/8/8/8/4r3/3nKn2 w - - 0 1", ["e1d1", "e1e2", "e1f1"]),  # cross mirror, cross bucket, same kctx
        ("3NkN2/4R3/8/8/8/8/8/4K3 b - - 0 1", ["e8d8", "e8e7", "e8f8"]),  # Black cross mirror, cross bucket, same kctx
        ("4k3/8/8/8/8/8/8/5Kn1 w - - 0 1", ["f1g1"]),                     # White f1->g1 flank bucket crossing
        ("5kN1/8/8/8/8/8/8/4K3 b - - 0 1", ["f8g8"]),                     # Black f8->g8 flank bucket crossing
    ]
    for fen, ucis in king_cap_cases:
        b = chess.Board(fen)
        for uci in ucis:
            fb_ref = FastBoard.from_chess_board(b)
            fb_q = fb_ref.copy()
            mv = fb_ref.from_chess_move(chess.Move.from_uci(uci))
            u_ref = fb_ref.make_move(mv)
            u_q = fb_q.make_move_q(mv)
            assert u_q == u_ref
            assert fb_q.kctx_w == fb_ref.kctx_w
            assert fb_q.kctx_b == fb_ref.kctx_b
            assert fb_q.nnue_w == fb_ref.nnue_w
            assert fb_q.nnue_b == fb_ref.nnue_b
            aw_f, ab_f = net.build_accumulators(fb_q.board, fb_q.king_sq[0], fb_q.king_sq[1])
            assert (fb_q.nnue_w, fb_q.nnue_b) == (aw_f, ab_f)
            fb_ref.unmake_move(mv, u_ref)
            fb_q.unmake_move_q(mv, u_q)
            _assert_fb_matches_fresh(fb_q, b, f"post make_move_q king cap {fen} {uci}")


def test_iter5_mkb1_vertical_and_horizontal_symmetry_in_search_eval() -> None:
    """Verify exact vertical+color-swap AND horizontal-mirror symmetry in evaluate_nnue and EHT."""
    net = ms._DEFAULT_NNUE
    assert net is not None and net.is_king_bucketed is True

    fens = [
        chess.STARTING_FEN,
        "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 2 8",
        "r2qkb1r/1p2pppp/p1np1n2/6B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 1 7",
        "r1bq1rk1/pp3ppp/2n1pn2/2pp4/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 4 8",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P1P1/2NP1N1P/PPP2P2/R2Q1RK1 w - - 0 1",
        "2r3k1/pp3ppp/2n1bn2/3p4/3P4/2N1BN2/PP3PPP/2R3K1 b - - 0 1",
        "8/8/4k3/8/4P3/4K3/8/8 w - - 0 1",
    ]
    for fen in fens:
        b = chess.Board(fen)
        b_vert = b.mirror()
        b_hm = chess.Board(None)
        b_hm.turn = b.turn
        for sq, piece in b.piece_map().items():
            b_hm.set_piece_at(sq ^ 7, piece)

        fb = FastBoard.from_chess_board(b)
        fb_v = FastBoard.from_chess_board(b_vert)
        fb_h = FastBoard.from_chess_board(b_hm)

        ev = ms.evaluate_nnue(fb)
        assert ev == ms.evaluate_nnue(fb_v), f"Vertical symmetry mismatch on {fen}"
        assert ev == ms.evaluate_nnue(fb_h), f"Horizontal symmetry mismatch on {fen}"
        assert ev == ms.evaluate(fb)
        assert ev == ms.evaluate(fb_v)
        assert ev == ms.evaluate(fb_h)


# ============================================================================
# 12. Iteration 6: PSQT Skip + Fallback Parity, 2-Ply ContHist, 16-KB Search
# ============================================================================


def test_iter6_psqt_skip_and_evaluate_classical_fallback_parity() -> None:
    """When non-residual NNUE is active, make_move/make_move_q skip psqt_score while recompute_psqt & classical match."""
    assert ms._DEFAULT_NNUE is not None and not ms._DEFAULT_NNUE.is_residual
    assert ms._TRACK_PSQT is False

    fen = "r3k2r/1P1p1ppp/8/2P5/4p3/8/1p1P1PPP/R3K2R w KQkq - 0 1"
    moves = ["e1g1", "e8g8", "d2d4", "e4d3", "b7a8q", "b2a1n", "a8a1", "d7d5", "c5d6", "f8e8", "d6d7", "e8e7", "d7d8r"]
    b = chess.Board(fen)
    fb_skip = FastBoard.from_chess_board(b, history_hashes=[])
    fb_track = fb_skip.copy()
    init_psqt = fb_skip.psqt_score

    for uci in moves:
        mv = fb_skip.from_chess_move(chess.Move.from_uci(uci))
        fb_skip.make_move(mv, _TRACK_PSQT=False)
        fb_track.make_move(mv, _TRACK_PSQT=True)
        # Non-residual fast path never mutates psqt_score, while phase stays exact
        assert fb_skip.psqt_score == init_psqt
        assert fb_skip.phase == fb_track.phase
        assert fb_skip.recompute_psqt() == fb_track.psqt_score
        assert fb_skip.mg_score == fb_track.mg_score
        assert fb_skip.eg_score == fb_track.eg_score
        # evaluate_classical produces bit-for-bit identical score via automatic recompute_psqt()
        eht_k1 = [-1] * ms.EVAL_HT_SIZE
        eht_v1 = [0] * ms.EVAL_HT_SIZE
        eht_k2 = [-1] * ms.EVAL_HT_SIZE
        eht_v2 = [0] * ms.EVAL_HT_SIZE
        assert ms.evaluate_classical(fb_skip, eht_key=eht_k1, eht_val=eht_v1) == ms.evaluate_classical(
            fb_track, eht_key=eht_k2, eht_val=eht_v2
        )

    # Also verify make_move_q / unmake_move_q skip psqt_score identically
    fb_q = FastBoard.from_chess_board(chess.Board("rn2k2r/ppp1p1pp/8/3pPp2/8/8/PPP1PPPP/R3K2R w KQkq f6 0 1"))
    fb_qt = fb_q.copy()
    init_q_psqt = fb_q.psqt_score
    for mv in fb_q.gen_captures():
        u_s = fb_q.make_move_q(mv, _TRACK_PSQT=False)
        u_t = fb_qt.make_move_q(mv, _TRACK_PSQT=True)
        assert fb_q.psqt_score == init_q_psqt
        assert fb_q.phase == fb_qt.phase
        assert fb_q.recompute_psqt() == fb_qt.psqt_score
        fb_q.unmake_move_q(mv, u_s, _TRACK_PSQT=False)
        fb_qt.unmake_move_q(mv, u_t, _TRACK_PSQT=True)
        assert fb_q.psqt_score == init_q_psqt
        assert fb_q.phase == fb_qt.phase


def test_iter6_cont2_hist_populates_and_stays_bounded() -> None:
    """2-ply follow-up continuation history (cont2_hist) populates during search and stays within [-16384, 16384]."""
    board = chess.Board("r1bqk2r/1p2bppp/p1np1n2/4p3/3NP3/2N1B3/PPP1QPPP/R3KB1R w KQkq - 2 9")
    searcher = MimiSearcher(tt_size_bits=16)
    res = searcher.search(board, max_depth=6, min_depth=6, soft_time_s=3.0, hard_time_s=4.0)
    assert res["best_move"] in board.legal_moves
    assert res["depth"] == 6

    cont2_rows = [row for row in searcher.cont2_hist if row is not None]
    assert len(cont2_rows) > 0
    cont2_nonzero = [v for row in cont2_rows for v in row if v != 0]
    assert len(cont2_nonzero) > 0
    assert all(-16384 <= v <= 16384 for v in cont2_nonzero)


def test_iter6_16kb_mkb1_end_to_end_incremental_and_search(tmp_path: Path) -> None:
    """Subprocess import with a synthetic 16-KB MKB1 binary runs zero-branch incremental parity & search cleanly."""
    import struct

    rng = random.Random(20260616)
    h, qa, qb, scale, n_buckets, n_kb = 64, 255, 64, 400, 8, 16
    n_total = n_kb * 768
    hdr = struct.pack("<4s6I", b"MKB1", h, qa, qb, scale, n_buckets, n_kb)
    w1 = [rng.randint(-200, 200) for _ in range(n_total * h)]
    b1 = [rng.randint(-150, 150) for _ in range(h)]
    w2 = [rng.randint(-300, 300) for _ in range(n_buckets * 2 * h)]
    b2 = [rng.randint(-20000, 20000) for _ in range(n_buckets)]
    bin_path = tmp_path / "synth_16kb64.bin"
    bin_path.write_bytes(
        hdr
        + struct.pack(f"<{len(w1)}h", *w1)
        + struct.pack(f"<{len(b1)}h", *b1)
        + struct.pack(f"<{len(w2)}h", *w2)
        + struct.pack(f"<{len(b2)}i", *b2)
    )

    env = dict(os.environ, MIMI_NNUE_PATH=str(bin_path))
    env.pop("MIMI_DISABLE_NNUE", None)
    script = (
        "import sys, chess; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import mimi_nnue as nn, mimi_search as ms; "
        "net = ms._DEFAULT_NNUE; "
        "assert net is not None and net.n_king_buckets == 16; "
        "assert len(ms._NNUE_KB_W) == 32 and len(ms._NNUE_KB_B) == 32; "
        "assert ms._KING_KCTX_W == nn.KING_KCTX_W_16 and ms._KING_KCTX_B == nn.KING_KCTX_B_16; "
        "assert ms._TRACK_PSQT is False; "
        "mismatches = 0\n"
        "fens = ['r3k2r/p3p3/8/8/8/8/P3P3/R3K2R w KQkq - 0 1', '4k3/8/8/8/8/8/4r3/3nKn2 w - - 0 1', '3NkN2/4R3/8/8/8/8/8/4K3 b - - 0 1']\n"
        "for fen in fens:\n"
        "  fb = ms.FastBoard.from_chess_board(chess.Board(fen))\n"
        "  for mv in fb.gen_legal_moves():\n"
        "    u = fb.make_move(mv)\n"
        "    aw, ab = net.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])\n"
        "    if (fb.nnue_w, fb.nnue_b, fb.kctx_w, fb.kctx_b) != (aw, ab, nn.KING_KCTX_W_16[fb.king_sq[0]], nn.KING_KCTX_B_16[fb.king_sq[1]]):\n"
        "      mismatches += 1\n"
        "    fb.unmake_move(mv, u)\n"
        "  for mv in fb.gen_captures():\n"
        "    u = fb.make_move_q(mv)\n"
        "    aw, ab = net.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])\n"
        "    if (fb.nnue_w, fb.nnue_b, fb.kctx_w, fb.kctx_b) != (aw, ab, nn.KING_KCTX_W_16[fb.king_sq[0]], nn.KING_KCTX_B_16[fb.king_sq[1]]):\n"
        "      mismatches += 1\n"
        "    fb.unmake_move_q(mv, u)\n"
        "assert mismatches == 0, f'mismatches={mismatches}'; "
        "res = ms.search_position(chess.Board(), max_depth=4, min_depth=4, soft_time_s=2.0, hard_time_s=3.0); "
        "assert res['best_move'] in chess.Board().legal_moves and res['depth'] == 4"
    )
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"16-KB subprocess test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
