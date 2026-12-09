"""Deterministic unit tests for mimi_nnue.py (Big-Int SWAR Dual-Perspective SCReLU NNUE)."""

from __future__ import annotations

import ast
import random
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mimi_nnue as nn
from mimi_nnue import (
    BIAS,
    DEFAULT_DENOM,
    DEFAULT_H,
    DEFAULT_N_BUCKETS,
    DEFAULT_N_KING_BUCKETS,
    DEFAULT_NNUE_PATH,
    DEFAULT_QA,
    DEFAULT_QB,
    DEFAULT_SCALE,
    HEADER_MKB1_STRUCT,
    HEADER_STRUCT,
    KING_BUCKET,
    KING_BUCKET_8,
    KING_BUCKET_16,
    KING_HMIR,
    KING_KCTX_B,
    KING_KCTX_B_8,
    KING_KCTX_B_16,
    KING_KCTX_W,
    KING_KCTX_W_8,
    KING_KCTX_W_16,
    MAGIC,
    MAGIC_KB,
    MAGIC_PURE,
    MAGIC_RES,
    N_FEATS,
    SCRELU_LUT,
    VALID_MAGICS,
    VALID_N_KING_BUCKETS,
    NNUENet,
    load_default_nnue,
    pesto_tapered,
)
from mimi_search import (
    BP,
    EMPTY,
    FLAG_CAP_PROMO_B,
    FLAG_CAP_PROMO_N,
    FLAG_CAP_PROMO_Q,
    FLAG_CAP_PROMO_R,
    FLAG_EP,
    FLAG_K_CASTLE,
    FLAG_PROMO_B,
    FLAG_PROMO_N,
    FLAG_PROMO_Q,
    FLAG_PROMO_R,
    FLAG_Q_CASTLE,
    WHITE,
    WP,
    FastBoard,
)


# ============================================================================
# Independent Reference NNUE Implementation (No Shared SWAR Code)
# ============================================================================


class _NaiveInt16NNUE:
    """Independent lane-by-lane integer reference parsed directly from MNN1/MNR1/MKB1 bytes."""

    @staticmethod
    def _king_bucket(ksq: int, n_king_buckets: int = 8) -> int:
        hmir = 7 if (ksq & 7) >= 4 else 0
        mf = (ksq ^ hmir) & 7
        r = ksq >> 3
        r_band = 0 if r == 0 else (1 if r == 1 else (2 if r <= 3 else 3))
        if n_king_buckets == 16:
            return r_band * 4 + mf
        f_band = 0 if mf <= 1 else 1
        return r_band * 2 + f_band

    def __init__(self, path: Path | None = None, *, data: bytes | None = None) -> None:
        if data is None:
            assert path is not None
            data = path.read_bytes()
        magic = data[:4]
        assert magic in VALID_MAGICS
        if magic == MAGIC_KB:
            _, h, qa, qb, scale, n_buckets, n_king_buckets = HEADER_MKB1_STRUCT.unpack_from(data, 0)
            off = HEADER_MKB1_STRUCT.size
            n_total_feats = n_king_buckets * N_FEATS
        else:
            _, h, qa, qb, scale, n_buckets = HEADER_STRUCT.unpack_from(data, 0)
            n_king_buckets = 1
            off = HEADER_STRUCT.size
            n_total_feats = N_FEATS

        w1_flat = struct.unpack_from(f"<{n_total_feats * h}h", data, off)
        off += n_total_feats * h * 2
        b1_flat = struct.unpack_from(f"<{h}h", data, off)
        off += h * 2
        w2_flat = struct.unpack_from(f"<{n_buckets * 2 * h}h", data, off)
        off += n_buckets * 2 * h * 2
        b2_flat = struct.unpack_from(f"<{n_buckets}i", data, off)
        off += n_buckets * 4
        assert off == len(data)

        self.magic = magic
        self.is_residual = magic == MAGIC_RES
        self.is_king_bucketed = magic == MAGIC_KB
        self.n_king_buckets = n_king_buckets
        self.h = h
        self.qa = qa
        self.qb = qb
        self.scale = scale
        self.n_buckets = n_buckets
        self.denom = qa * qa * qb
        self.w1 = [w1_flat[f * h : (f + 1) * h] for f in range(n_total_feats)]
        self.b1 = b1_flat
        self.w2 = [w2_flat[b * 2 * h : (b + 1) * 2 * h] for b in range(n_buckets)]
        self.b2 = b2_flat

    def eval_raw(self, board_64: list[int], side: int) -> tuple[int, int]:
        """Return (raw_nnue_cp, max_abs_lane) using literal scalar integer arithmetic."""
        acc_w = list(self.b1)
        acc_b = list(self.b1)
        if self.is_king_bucketed:
            wk_sq = board_64.index(5)
            bk_sq = board_64.index(11)
            w_off = self._king_bucket(wk_sq, self.n_king_buckets) * N_FEATS
            hm_w = 7 if (wk_sq & 7) >= 4 else 0
            bksq_v = bk_sq ^ 56
            b_off = self._king_bucket(bksq_v, self.n_king_buckets) * N_FEATS
            hm_b = 7 if (bksq_v & 7) >= 4 else 0
        else:
            w_off = 0
            hm_w = 0
            b_off = 0
            hm_b = 0

        n_pieces = 0
        for sq, piece in enumerate(board_64):
            if piece == EMPTY:
                continue
            n_pieces += 1
            color = 0 if piece < 6 else 1
            pt = piece if piece < 6 else piece - 6
            fw = w_off + (color * 6 + pt) * 64 + (sq ^ hm_w)
            fb = b_off + ((1 - color) * 6 + pt) * 64 + ((sq ^ 56) ^ hm_b)
            rw = self.w1[fw]
            rb = self.w1[fb]
            for i in range(self.h):
                acc_w[i] += rw[i]
                acc_b[i] += rb[i]

        max_abs = max(max(abs(x) for x in acc_w), max(abs(x) for x in acc_b))
        stm_acc, opp_acc = (acc_w, acc_b) if side == WHITE else (acc_b, acc_w)
        bucket = min(self.n_buckets - 1, max(0, (n_pieces - 2) // 4))
        w2_b = self.w2[bucket]
        qa = self.qa

        dot = 0
        for i in range(self.h):
            x = stm_acc[i]
            if x > 0:
                if x > qa:
                    x = qa
                dot += x * x * w2_b[i]
        for i in range(self.h):
            x = opp_acc[i]
            if x > 0:
                if x > qa:
                    x = qa
                dot += x * x * w2_b[self.h + i]

        cp = ((dot + self.b2[bucket]) * self.scale) // self.denom
        return cp, max_abs

    def eval_board(self, fb: FastBoard) -> tuple[int, int]:
        """Return (total_cp, max_abs_lane), adding PeSTO tapered score when MNR1."""
        cp, max_abs = self.eval_raw(fb.board, fb.side)
        if self.is_residual:
            psqt = fb.recompute_psqt() if hasattr(fb, "recompute_psqt") else fb.psqt_score
            eg = (psqt + 0x8000) >> 16
            mg = psqt - (eg << 16)
            ph = 24 if fb.phase > 24 else fb.phase
            pesto = (mg * ph + eg * (24 - ph)) // 24
            cp += -pesto if fb.side else pesto
        return cp, max_abs


def _build_synthetic_nnue_bytes(
    magic: bytes,
    h: int,
    seed: int = 42,
    n_king_buckets: int = DEFAULT_N_KING_BUCKETS,
) -> bytes:
    """Build deterministic valid MNN1, MNR1, or MKB1 (8-KB or 16-KB) binary bytes for any H."""
    rng = random.Random(seed)
    qa, qb, scale, n_buckets = DEFAULT_QA, DEFAULT_QB, DEFAULT_SCALE, DEFAULT_N_BUCKETS
    if magic == MAGIC_KB:
        n_kb = n_king_buckets
        n_total_feats = n_kb * N_FEATS
        hdr = HEADER_MKB1_STRUCT.pack(magic, h, qa, qb, scale, n_buckets, n_kb)
    else:
        n_total_feats = N_FEATS
        hdr = HEADER_STRUCT.pack(magic, h, qa, qb, scale, n_buckets)
    w1 = [rng.randint(-300, 300) for _ in range(n_total_feats * h)]
    b1 = [rng.randint(-200, 200) for _ in range(h)]
    w2 = [rng.randint(-400, 400) for _ in range(n_buckets * 2 * h)]
    b2 = [rng.randint(-50000, 50000) for _ in range(n_buckets)]
    return (
        hdr
        + struct.pack(f"<{len(w1)}h", *w1)
        + struct.pack(f"<{len(b1)}h", *b1)
        + struct.pack(f"<{len(w2)}h", *w2)
        + struct.pack(f"<{len(b2)}i", *b2)
    )


def _mirror_color_swap_board(board: chess.Board) -> chess.Board:
    """Vertically mirror squares, swap piece colors, and flip side to move."""
    return board.mirror()


def _horizontal_mirror_board(board: chess.Board) -> chess.Board:
    """Horizontally mirror squares (sq ^ 7), preserving piece colors and side to move."""
    out = chess.Board(None)
    out.turn = board.turn
    for sq, piece in board.piece_map().items():
        out.set_piece_at(sq ^ 7, piece)
    return out


def _apply_incremental_move(
    net: NNUENet,
    fb: FastBoard,
    mv: int,
    acc_w: int,
    acc_b: int,
) -> tuple[int, int]:
    """Update (acc_w, acc_b) incrementally for one FastBoard move (called BEFORE make_move)."""
    f = mv & 63
    t = (mv >> 6) & 63
    flags = mv >> 12
    p = fb.board[f]
    cap = fb.board[t]
    old_kw = net.kctx_w_table[fb.king_sq[0]]
    old_kb = net.kctx_b_table[fb.king_sq[1]]
    w_tbl = net.w1_kb_w[old_kw]
    b_tbl = net.w1_kb_b[old_kb]

    # Remove moving piece from origin
    idx_f = (p << 6) | f
    acc_w -= w_tbl[idx_f]
    acc_b -= b_tbl[idx_f]

    # Remove captured piece (normal capture / cap-promo / en passant)
    if flags == FLAG_EP:
        cap_sq = t - 8 if fb.side == WHITE else t + 8
        cap_p = BP if fb.side == WHITE else WP
        idx_cap = (cap_p << 6) | cap_sq
        acc_w -= w_tbl[idx_cap]
        acc_b -= b_tbl[idx_cap]
    elif cap != EMPTY:
        idx_cap = (cap << 6) | t
        acc_w -= w_tbl[idx_cap]
        acc_b -= b_tbl[idx_cap]

    # Add destination piece (handle promotions)
    if flags in (FLAG_PROMO_N, FLAG_CAP_PROMO_N):
        dest_p = 1 if fb.side == WHITE else 7
    elif flags in (FLAG_PROMO_B, FLAG_CAP_PROMO_B):
        dest_p = 2 if fb.side == WHITE else 8
    elif flags in (FLAG_PROMO_R, FLAG_CAP_PROMO_R):
        dest_p = 3 if fb.side == WHITE else 9
    elif flags in (FLAG_PROMO_Q, FLAG_CAP_PROMO_Q):
        dest_p = 4 if fb.side == WHITE else 10
    else:
        dest_p = p

    idx_t = (dest_p << 6) | t
    acc_w += w_tbl[idx_t]
    acc_b += b_tbl[idx_t]

    # Move rook on castling
    if flags == FLAG_K_CASTLE:
        rook_p = 3 if fb.side == WHITE else 9
        r_from = 7 if fb.side == WHITE else 63
        r_to = 5 if fb.side == WHITE else 61
        acc_w += w_tbl[(rook_p << 6) | r_to] - w_tbl[(rook_p << 6) | r_from]
        acc_b += b_tbl[(rook_p << 6) | r_to] - b_tbl[(rook_p << 6) | r_from]
    elif flags == FLAG_Q_CASTLE:
        rook_p = 3 if fb.side == WHITE else 9
        r_from = 0 if fb.side == WHITE else 56
        r_to = 3 if fb.side == WHITE else 59
        acc_w += w_tbl[(rook_p << 6) | r_to] - w_tbl[(rook_p << 6) | r_from]
        acc_b += b_tbl[(rook_p << 6) | r_to] - b_tbl[(rook_p << 6) | r_from]

    # Single-perspective refresh when a king crosses bucket or d/e mirror boundary under MKB1
    if net.is_king_bucketed and (p == 5 or p == 11):
        post_board = list(fb.board)
        post_board[f] = EMPTY
        post_board[t] = p
        if flags == FLAG_K_CASTLE:
            rook_p = 3 if fb.side == WHITE else 9
            post_board[7 if fb.side == WHITE else 63] = EMPTY
            post_board[5 if fb.side == WHITE else 61] = rook_p
        elif flags == FLAG_Q_CASTLE:
            rook_p = 3 if fb.side == WHITE else 9
            post_board[0 if fb.side == WHITE else 56] = EMPTY
            post_board[3 if fb.side == WHITE else 59] = rook_p
        if p == 5 and net.kctx_w_table[t] != old_kw:
            acc_w, _ = net.build_accumulators(post_board, t, fb.king_sq[1])
        elif p == 11 and net.kctx_b_table[t] != old_kb:
            _, acc_b = net.build_accumulators(post_board, fb.king_sq[0], t)

    return acc_w, acc_b


def _generate_diverse_positions(count: int = 100) -> list[chess.Board]:
    """Generate `count` deterministic diverse positions spanning all 8 material buckets."""
    rng = random.Random(20260417)
    positions: list[chess.Board] = []

    # Curated positions spanning openings, middlegames, promotions, and endgames (buckets 0..7)
    seed_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/8/4k3/8/4P3/4K3/8/8 w - - 0 1",
        "8/8/4k3/8/4P3/4K3/8/8 b - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "2r3k1/pp3ppp/2n1bn2/3p4/3P4/2N1BN2/PP3PPP/2R3K1 b - - 0 1",
        "r2q1rk1/ppp2ppp/2n1bn2/3pp3/4P3/1NN1B3/PPP2PPP/R2QKB1R w KQ - 0 8",
    ]
    for fen in seed_fens:
        positions.append(chess.Board(fen))

    # Deterministic random legal playouts from startpos and reduced-material boards
    while len(positions) < count:
        if len(positions) % 3 == 0:
            # Random endgame / reduced-piece board covering buckets 0..6
            b = chess.Board.empty()
            sqs = rng.sample(range(64), k=rng.randint(2, 24))
            b.set_piece_at(sqs[0], chess.Piece(chess.KING, chess.WHITE))
            b.set_piece_at(sqs[1], chess.Piece(chess.KING, chess.BLACK))
            for sq in sqs[2:]:
                color = rng.choice((chess.WHITE, chess.BLACK))
                rank = chess.square_rank(sq)
                if rank in (0, 7):
                    pt = rng.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
                else:
                    pt = rng.choice(
                        (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
                    )
                b.set_piece_at(sq, chess.Piece(pt, color))
            b.turn = rng.choice((chess.WHITE, chess.BLACK))
            positions.append(b)
        else:
            b = chess.Board()
            plies = rng.randint(1, 55)
            for _ in range(plies):
                moves = list(b.legal_moves)
                if not moves:
                    break
                b.push(rng.choice(moves))
            positions.append(b)

    return positions[:count]


@pytest.fixture(scope="module")
def nnue_net() -> NNUENet:
    net = load_default_nnue()
    assert net is not None, f"Expected default weights at {DEFAULT_NNUE_PATH}"
    return net


@pytest.fixture(scope="module")
def naive_ref() -> _NaiveInt16NNUE:
    return _NaiveInt16NNUE(DEFAULT_NNUE_PATH)


# ============================================================================
# 1. Header, Binary Format, LUT, and Stdlib Purity
# ============================================================================


def test_default_binary_header_and_tables(nnue_net: NNUENet) -> None:
    assert DEFAULT_NNUE_PATH.is_file()
    h = nnue_net.hidden_size
    n_kb = nnue_net.n_king_buckets
    assert nnue_net.magic == MAGIC_KB
    assert nnue_net.is_king_bucketed is True
    assert nnue_net.is_residual is False
    assert n_kb in VALID_N_KING_BUCKETS
    expected_bytes = (
        HEADER_MKB1_STRUCT.size
        + n_kb * N_FEATS * h * 2
        + h * 2
        + DEFAULT_N_BUCKETS * 2 * h * 2
        + DEFAULT_N_BUCKETS * 4
    )
    assert DEFAULT_NNUE_PATH.stat().st_size == expected_bytes
    assert nnue_net.magic in VALID_MAGICS
    assert nnue_net.h == nnue_net.hidden_size and h in (64, 128)
    assert nnue_net.acc_bytes == 2 * h
    assert nnue_net.qa == DEFAULT_QA == 255
    assert nnue_net.qb == DEFAULT_QB == 64
    assert nnue_net.scale == DEFAULT_SCALE == 400
    assert nnue_net.n_buckets == DEFAULT_N_BUCKETS == 8
    assert nnue_net.denom == DEFAULT_DENOM == 4_161_600

    # Verify 8-KB and 16-KB KING_BUCKET / KING_KCTX invariants
    assert KING_BUCKET == KING_BUCKET_8
    assert KING_KCTX_W == KING_KCTX_W_8
    assert KING_KCTX_B == KING_KCTX_B_8
    assert len(KING_BUCKET_8) == 64
    assert len(KING_BUCKET_16) == 64
    assert len(KING_HMIR) == 64
    assert len(KING_KCTX_W_8) == 64 and len(KING_KCTX_B_8) == 64
    assert len(KING_KCTX_W_16) == 64 and len(KING_KCTX_B_16) == 64
    for sq in range(64):
        assert 0 <= KING_BUCKET_8[sq] < 8
        assert 0 <= KING_BUCKET_16[sq] < 16
        assert KING_BUCKET_8[sq] == KING_BUCKET_8[sq ^ 7]
        assert KING_BUCKET_16[sq] == KING_BUCKET_16[sq ^ 7]
        assert KING_HMIR[sq] == (7 if (sq & 7) >= 4 else 0)
        assert KING_KCTX_W_8[sq] == ((KING_BUCKET_8[sq] << 1) | (1 if (sq & 7) >= 4 else 0))
        assert KING_KCTX_B_8[sq] == ((KING_BUCKET_8[sq ^ 56] << 1) | (1 if ((sq ^ 56) & 7) >= 4 else 0))
        assert KING_KCTX_W_16[sq] == ((KING_BUCKET_16[sq] << 1) | (1 if (sq & 7) >= 4 else 0))
        assert KING_KCTX_B_16[sq] == ((KING_BUCKET_16[sq ^ 56] << 1) | (1 if ((sq ^ 56) & 7) >= 4 else 0))
    # 16-KB distinguishes all 4 mirrored files a/b/c/d on rank 1
    assert [KING_BUCKET_16[sq] for sq in range(4)] == [0, 1, 2, 3]
    assert [KING_BUCKET_16[sq] for sq in range(4, 8)] == [3, 2, 1, 0]

    assert nnue_net.kctx_w_table == (KING_KCTX_W_16 if n_kb == 16 else KING_KCTX_W_8)
    assert nnue_net.kctx_b_table == (KING_KCTX_B_16 if n_kb == 16 else KING_KCTX_B_8)
    assert len(nnue_net.w1_kb_w) == 2 * n_kb
    assert len(nnue_net.w1_kb_b) == 2 * n_kb
    assert all(len(t) == N_FEATS == 768 for t in nnue_net.w1_kb_w)
    assert all(len(t) == N_FEATS == 768 for t in nnue_net.w1_kb_b)
    assert len(nnue_net.w2_buckets) == 8
    assert all(len(w2) == 2 * h for w2 in nnue_net.w2_buckets)
    assert len(nnue_net.b2_buckets) == 8

    # Verify exact horizontal mirroring & Black vertical+color symmetry across all 2*n_kb kctx tables
    for kb in range(n_kb):
        k0 = kb << 1
        k1 = k0 | 1
        for piece in range(12):
            opp_piece = piece + 6 if piece < 6 else piece - 6
            for sq in range(64):
                assert nnue_net.w1_kb_w[k1][piece * 64 + sq] == nnue_net.w1_kb_w[k0][piece * 64 + (sq ^ 7)]
                assert nnue_net.w1_kb_b[k0][piece * 64 + sq] == nnue_net.w1_kb_w[k0][opp_piece * 64 + (sq ^ 56)]
                assert nnue_net.w1_kb_b[k1][piece * 64 + sq] == nnue_net.w1_kb_w[k1][opp_piece * 64 + (sq ^ 56)]


@pytest.mark.parametrize(
    ("magic", "h", "n_kb"),
    [
        (MAGIC_PURE, 128, 1),
        (MAGIC_PURE, 64, 1),
        (MAGIC_RES, 128, 1),
        (MAGIC_RES, 64, 1),
        (MAGIC_KB, 128, 8),
        (MAGIC_KB, 64, 8),
        (MAGIC_KB, 128, 16),
        (MAGIC_KB, 64, 16),
    ],
)
def test_dynamic_hidden_and_magic_formats_swar_parity(magic: bytes, h: int, n_kb: int) -> None:
    """Verify MNN1, MNR1, and MKB1 (8-KB & 16-KB) across H=64/128 match scalar int16 reference bit-for-bit."""
    seed_off = 0 if magic == MAGIC_PURE else (1 if magic == MAGIC_RES else (2 + n_kb))
    raw = _build_synthetic_nnue_bytes(magic, h, seed=100 + h + seed_off, n_king_buckets=n_kb)
    net = NNUENet.from_bytes(raw)
    ref = _NaiveInt16NNUE(data=raw)

    assert net.magic == magic
    assert net.is_residual == (magic == MAGIC_RES)
    assert net.is_king_bucketed == (magic == MAGIC_KB)
    assert net.n_king_buckets == n_kb
    assert net.hidden_size == net.h == h
    assert net.acc_bytes == 2 * h
    assert len(net.w2_buckets[0]) == 2 * h
    assert len(net.kctx_w_table) == 64
    assert len(net.kctx_b_table) == 64
    if magic == MAGIC_KB:
        assert len(net.w1_kb_w) == 2 * n_kb
        assert len(net.w1_kb_b) == 2 * n_kb
        assert net.kctx_w_table == (KING_KCTX_W_16 if n_kb == 16 else KING_KCTX_W_8)
        assert net.kctx_b_table == (KING_KCTX_B_16 if n_kb == 16 else KING_KCTX_B_8)

    for b in _generate_diverse_positions(20):
        fb = FastBoard.from_chess_board(b)
        aw, ab = net.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])
        aw_auto, ab_auto = net.build_accumulators(fb.board)
        assert (aw, ab) == (aw_auto, ab_auto)
        n_pieces = fb.occ_all.bit_count()
        raw_swar = net.eval_from_acc(aw, ab, fb.side, n_pieces)
        raw_ref, _ = ref.eval_raw(fb.board, fb.side)
        assert raw_swar == raw_ref

        # Rebuild fb accumulators for this synthetic net
        fb.nnue_w, fb.nnue_b = aw, ab
        total_swar = net.eval_board(fb)
        total_ref, _ = ref.eval_board(fb)
        assert total_swar == total_ref
        if magic == MAGIC_RES:
            assert total_swar == raw_swar + pesto_tapered(fb)
        else:
            assert total_swar == raw_swar
        # Duck-typed fallback without psqt_score/phase/king_sq must match FastBoard exactly
        duck = SimpleNamespace(board=list(fb.board), side=fb.side)
        assert net.eval_board(duck) == total_ref


def test_screlu_lut_exact_values() -> None:
    assert len(SCRELU_LUT) == 65_536
    assert SCRELU_LUT[0] == 0
    assert SCRELU_LUT[BIAS - 1] == 0
    assert SCRELU_LUT[BIAS] == 0
    assert SCRELU_LUT[BIAS + 1] == 1
    assert SCRELU_LUT[BIAS + 17] == 17 * 17
    assert SCRELU_LUT[BIAS + DEFAULT_QA] == DEFAULT_QA * DEFAULT_QA
    assert SCRELU_LUT[BIAS + DEFAULT_QA + 1] == DEFAULT_QA * DEFAULT_QA
    assert SCRELU_LUT[65_535] == DEFAULT_QA * DEFAULT_QA


def test_from_bytes_and_invalid_binary_errors() -> None:
    raw = DEFAULT_NNUE_PATH.read_bytes()
    net = NNUENet.from_bytes(raw)
    fb = FastBoard.from_chess_board(chess.Board())
    assert net.eval_board(fb) == NNUENet(DEFAULT_NNUE_PATH).eval_board(fb)

    with pytest.raises(ValueError, match="too short"):
        NNUENet.from_bytes(b"MNN1")

    with pytest.raises(ValueError, match="Invalid NNUE magic"):
        NNUENet.from_bytes(b"BAD!" + raw[4:])

    with pytest.raises(ValueError, match="size mismatch"):
        NNUENet.from_bytes(raw[:-4])


def test_pure_stdlib_and_no_hardcoded_windows_paths() -> None:
    src = (REPO_ROOT / "mimi_nnue.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed_imports = {"__future__", "math", "os", "struct", "pathlib", "typing"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= allowed_imports, f"Unexpected imports: {imported - allowed_imports}"
    assert "E:\\" not in src and "C:\\" not in src


# ============================================================================
# 2. Exact White/Black Color Symmetry
# ============================================================================


def test_startpos_color_symmetry(nnue_net: NNUENet) -> None:
    fb_w = FastBoard.from_chess_board(
        chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    )
    fb_b = FastBoard.from_chess_board(
        chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    )
    assert nnue_net.eval_board(fb_w) == nnue_net.eval_board(fb_b)


def test_mirrored_fens_exact_symmetry(nnue_net: NNUENet) -> None:
    positions = _generate_diverse_positions(40)
    pure_net = NNUENet.from_bytes(_build_synthetic_nnue_bytes(MAGIC_PURE, 128, seed=77))
    kb128_net = NNUENet.from_bytes(_build_synthetic_nnue_bytes(MAGIC_KB, 128, seed=88))
    for b in positions:
        m = _mirror_color_swap_board(b)
        fb_orig = FastBoard.from_chess_board(b)
        fb_mirr = FastBoard.from_chess_board(m)
        n_pcs = fb_orig.occ_all.bit_count()

        # Raw NNUE dual-perspective output is ALWAYS bit-for-bit vertical+color-swap symmetric
        aw1, ab1 = nnue_net.build_accumulators(fb_orig.board)
        aw2, ab2 = nnue_net.build_accumulators(fb_mirr.board)
        assert nnue_net.eval_from_acc(aw1, ab1, fb_orig.side, n_pcs) == nnue_net.eval_from_acc(
            aw2, ab2, fb_mirr.side, n_pcs
        ), f"Raw NNUE symmetry mismatch for FEN {b.fen()} vs mirrored {m.fen()}"

        # Pure MNN1 full eval is bit-for-bit symmetric; MNR1 matches train_nnue_v2 // 24 floor-div (<= 1 cp)
        fb_orig_p = SimpleNamespace(board=list(fb_orig.board), side=fb_orig.side)
        fb_mirr_p = SimpleNamespace(board=list(fb_mirr.board), side=fb_mirr.side)
        assert pure_net.eval_board(fb_orig_p) == pure_net.eval_board(fb_mirr_p)

        diff = abs(nnue_net.eval_board(fb_orig) - nnue_net.eval_board(fb_mirr))
        assert diff <= (1 if nnue_net.is_residual else 0), (
            f"Symmetry mismatch ({diff} cp) for FEN {b.fen()} vs mirrored {m.fen()}"
        )

        # MKB1 is ALSO bit-for-bit horizontally mirror symmetric (sq ^ 7) for both kb64 and kb128
        hm = _horizontal_mirror_board(b)
        fb_hm = FastBoard.from_chess_board(hm)
        if nnue_net.is_king_bucketed:
            assert nnue_net.eval_board(fb_orig) == nnue_net.eval_board(fb_hm), (
                f"Horizontal mirror mismatch for FEN {b.fen()} vs {hm.fen()}"
            )
        fb_hm_p = SimpleNamespace(board=list(fb_hm.board), side=fb_hm.side)
        assert kb128_net.eval_board(fb_orig_p) == kb128_net.eval_board(fb_mirr_p)
        assert kb128_net.eval_board(fb_orig_p) == kb128_net.eval_board(fb_hm_p)


# ============================================================================
# 3. SWAR vs Naive Int16 Reference (100 Diverse Positions, 0 Mismatches)
# ============================================================================


def test_swar_matches_naive_int16_reference_100_positions(
    nnue_net: NNUENet,
    naive_ref: _NaiveInt16NNUE,
) -> None:
    positions = _generate_diverse_positions(100)
    seen_buckets: set[int] = set()
    mismatches = 0
    max_abs_lane = 0

    for b in positions:
        fb = FastBoard.from_chess_board(b)
        n_pieces = fb.occ_all.bit_count()
        seen_buckets.add(min(7, max(0, (n_pieces - 2) >> 2)))

        aw, ab = nnue_net.build_accumulators(fb.board)
        swar_raw = nnue_net.eval_from_acc(aw, ab, fb.side, n_pieces)
        board_cp = nnue_net.eval_board(fb)
        ref_raw, pos_max = naive_ref.eval_raw(fb.board, fb.side)
        ref_total, _ = naive_ref.eval_board(fb)

        if swar_raw != ref_raw or board_cp != ref_total:
            mismatches += 1
        if pos_max > max_abs_lane:
            max_abs_lane = pos_max

    assert mismatches == 0
    assert seen_buckets == set(range(8)), f"Expected all 8 buckets covered, got {seen_buckets}"
    assert max_abs_lane < 20_000, f"Accumulator safety margin too tight: {max_abs_lane}"


# ============================================================================
# 4. Incremental Add/Sub Parity & eval_board Fallback
# ============================================================================


def test_incremental_add_sub_roundtrip_all_768_features(nnue_net: NNUENet) -> None:
    fb = FastBoard.from_chess_board(chess.Board())
    aw0, ab0 = nnue_net.build_accumulators(fb.board)
    for idx in range(N_FEATS):
        aw_rt = aw0 + nnue_net.w1_swar_w[idx] - nnue_net.w1_swar_w[idx]
        ab_rt = ab0 + nnue_net.w1_swar_b[idx] - nnue_net.w1_swar_b[idx]
        assert aw_rt == aw0
        assert ab_rt == ab0


@pytest.mark.parametrize(
    "fen,uci",
    [
        # Quiet move
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"),
        # Capture
        ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "e4d5"),
        # White & Black en passant
        ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"),
        ("rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3", "e4d3"),
        # White & Black promotions (quiet and capture)
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8n"),
        ("4k3/8/8/8/8/8/7p/4K1N1 b - - 0 1", "h2g1r"),
        # Castling (WK, WQ, BK, BQ — O-O crosses king bucket, O-O-O crosses d/e mirror boundary!)
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1g1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1c1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "e8g8"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "e8c8"),
        # King moves: same kctx (e1f1), cross d/e mirror (e1d1, e8d8), cross bucket (e1e2, f1g1, e8e7)
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1f1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1d1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "e8d8"),
        ("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", "e1e2"),
        ("4k3/4R3/8/8/8/8/8/4K3 b - - 0 1", "e8e7"),
        ("4k3/8/8/8/8/8/8/5K2 w - - 0 1", "f1g1"),
        ("4k3/8/8/8/8/8/8/3nK3 w - - 0 1", "e1d1"),
    ],
)
def test_incremental_special_moves_exact_parity(
    nnue_net: NNUENet,
    fen: str,
    uci: str,
) -> None:
    b = chess.Board(fen)
    fb = FastBoard.from_chess_board(b)
    aw, ab = nnue_net.build_accumulators(fb.board)

    mv = fb.from_chess_move(chess.Move.from_uci(uci))
    aw_inc, ab_inc = _apply_incremental_move(nnue_net, fb, mv, aw, ab)
    fb.make_move(mv)

    aw_fresh, ab_fresh = nnue_net.build_accumulators(fb.board)
    assert aw_inc == aw_fresh
    assert ab_inc == ab_fresh
    n_pieces = fb.occ_all.bit_count()
    assert nnue_net.eval_from_acc(aw_inc, ab_inc, fb.side, n_pieces) == nnue_net.eval_from_acc(
        aw_fresh, ab_fresh, fb.side, n_pieces
    )


def test_incremental_game_playout_exact_parity(nnue_net: NNUENet) -> None:
    rng = random.Random(1337)
    b = chess.Board()
    fb = FastBoard.from_chess_board(b)
    aw, ab = nnue_net.build_accumulators(fb.board)

    for _ in range(60):
        moves = list(b.legal_moves)
        if not moves:
            break
        cmv = rng.choice(moves)
        mv = fb.from_chess_move(cmv)
        aw, ab = _apply_incremental_move(nnue_net, fb, mv, aw, ab)
        fb.make_move(mv)
        b.push(cmv)

        aw_fresh, ab_fresh = nnue_net.build_accumulators(fb.board)
        assert aw == aw_fresh
        assert ab == ab_fresh


def test_eval_board_uses_incremental_and_falls_back(nnue_net: NNUENet) -> None:
    fb_start = FastBoard.from_chess_board(chess.Board())
    fb_up_q = FastBoard.from_chess_board(
        chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    )
    aw_q, ab_q = nnue_net.build_accumulators(fb_up_q.board)
    expected_start = nnue_net.eval_board(fb_start)
    expected_q = nnue_net.eval_from_acc(aw_q, ab_q, WHITE, fb_start.occ_all.bit_count())

    # Duck-typed board WITHOUT nnue_w/nnue_b or occ_all -> falls back cleanly
    minimal_fb = SimpleNamespace(board=list(fb_start.board), side=WHITE)
    assert nnue_net.eval_board(minimal_fb) == expected_start

    # Duck-typed board WITH zero nnue_w/nnue_b -> falls back cleanly
    zero_fb = SimpleNamespace(
        board=list(fb_start.board),
        side=WHITE,
        occ_all=fb_start.occ_all,
        nnue_w=0,
        nnue_b=0,
    )
    assert nnue_net.eval_board(zero_fb) == expected_start

    # Duck-typed board WITH precomputed incremental accumulators -> uses them directly
    inc_fb = SimpleNamespace(
        board=list(fb_start.board),
        side=WHITE,
        occ_all=fb_start.occ_all,
        nnue_w=aw_q,
        nnue_b=ab_q,
    )
    assert nnue_net.eval_board(inc_fb) == expected_q
    assert expected_q != expected_start


# ============================================================================
# 5. Material Sensitivity & Bucket Clamping
# ============================================================================


def test_material_sensitivity_hierarchy(nnue_net: NNUENet) -> None:
    def _eval(fen: str) -> int:
        return nnue_net.eval_board(FastBoard.from_chess_board(chess.Board(fen)))

    eq = _eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    up_pawn = _eval("rnbqkbnr/ppp1pppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    up_knight = _eval("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    up_rook = _eval("1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    up_queen = _eval("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    down_queen = _eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")

    assert up_queen > up_rook > up_knight > up_pawn > eq
    assert up_queen - eq > 350
    assert up_rook - eq > 200
    assert down_queen < -350


def test_bucket_clamping_edge_cases(nnue_net: NNUENet) -> None:
    fb = FastBoard.from_chess_board(chess.Board())
    aw, ab = nnue_net.build_accumulators(fb.board)

    # n_pieces <= 5 all map to bucket 0
    b0 = nnue_net.eval_from_acc(aw, ab, WHITE, 2)
    assert nnue_net.eval_from_acc(aw, ab, WHITE, 0) == b0
    assert nnue_net.eval_from_acc(aw, ab, WHITE, 1) == b0
    assert nnue_net.eval_from_acc(aw, ab, WHITE, 5) == b0

    # n_pieces >= 30 all map to bucket 7
    b7 = nnue_net.eval_from_acc(aw, ab, WHITE, 30)
    assert nnue_net.eval_from_acc(aw, ab, WHITE, 32) == b7
    assert nnue_net.eval_from_acc(aw, ab, WHITE, 40) == b7


# ============================================================================
# 6. Graceful Missing-File Handling
# ============================================================================


def test_load_default_nnue_missing_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIMI_NNUE_PATH", raising=False)
    missing = tmp_path / "nonexistent_mimi_nnue.bin"
    assert load_default_nnue(missing) is None

    monkeypatch.setattr(nn, "DEFAULT_NNUE_PATH", missing)
    assert load_default_nnue() is None


def test_load_default_nnue_respects_mimi_nnue_path_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alt_bin = tmp_path / "custom_pure128.bin"
    alt_bin.write_bytes(_build_synthetic_nnue_bytes(MAGIC_PURE, 128, seed=99))
    monkeypatch.setenv("MIMI_NNUE_PATH", str(alt_bin))

    loaded = load_default_nnue()
    assert loaded is not None
    assert loaded.path == alt_bin
    assert loaded.magic == MAGIC_PURE
    assert loaded.is_residual is False
    assert loaded.hidden_size == 128
    assert loaded.acc_bytes == 256

    # Missing path in MIMI_NNUE_PATH returns None cleanly
    monkeypatch.setenv("MIMI_NNUE_PATH", str(tmp_path / "does_not_exist.bin"))
    assert load_default_nnue() is None


def test_mkb1_16_king_buckets_symmetry_incremental_and_validation(tmp_path: Path) -> None:
    """Verify 16-KB MKB1 loading, 32 kctx subtables, exact V+H symmetry, incremental parity, and header validation."""
    raw16 = _build_synthetic_nnue_bytes(MAGIC_KB, 64, seed=202616, n_king_buckets=16)
    bin_path = tmp_path / "synthetic_16kb64.bin"
    bin_path.write_bytes(raw16)

    net16 = NNUENet(bin_path)
    ref16 = _NaiveInt16NNUE(data=raw16)
    assert net16.magic == MAGIC_KB
    assert net16.is_king_bucketed is True
    assert net16.n_king_buckets == 16
    assert len(net16.w1_kb_w) == 32
    assert len(net16.w1_kb_b) == 32
    assert net16.kctx_w_table == KING_KCTX_W_16
    assert net16.kctx_b_table == KING_KCTX_B_16

    # Reject unsupported king bucket counts cleanly
    bad_hdr = HEADER_MKB1_STRUCT.pack(MAGIC_KB, 64, DEFAULT_QA, DEFAULT_QB, DEFAULT_SCALE, DEFAULT_N_BUCKETS, 12)
    with pytest.raises(ValueError, match="Invalid MKB1 header params"):
        NNUENet.from_bytes(bad_hdr + b"\x00" * 64)

    # Exact SWAR vs naive int16 + vertical+color-swap & horizontal-mirror symmetry across 30 positions
    for b in _generate_diverse_positions(30):
        fb = FastBoard.from_chess_board(b)
        fb_v = FastBoard.from_chess_board(_mirror_color_swap_board(b))
        fb_h = FastBoard.from_chess_board(_horizontal_mirror_board(b))

        ev_orig = net16.eval_board(SimpleNamespace(board=list(fb.board), side=fb.side))
        ev_ref, _ = ref16.eval_raw(fb.board, fb.side)
        assert ev_orig == ev_ref
        assert ev_orig == net16.eval_board(SimpleNamespace(board=list(fb_v.board), side=fb_v.side))
        assert ev_orig == net16.eval_board(SimpleNamespace(board=list(fb_h.board), side=fb_h.side))

    # Incremental parity across special king moves (including file a/b/c/d/e/f/g/h crossings & castling)
    special_cases = [
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1g1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1c1"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "e8g8"),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "e8c8"),
        ("4k3/8/8/8/8/8/8/3K4 w - - 0 1", "d1c1"),  # d1 -> c1 (same bucket in 8-KB, NEW bucket in 16-KB!)
        ("4k3/8/8/8/8/8/8/2K5 w - - 0 1", "c1b1"),  # c1 -> b1
        ("4k3/8/8/8/8/8/8/1K6 w - - 0 1", "b1a1"),  # b1 -> a1 (same bucket in 8-KB, NEW bucket in 16-KB!)
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1f1"),  # e1 -> f1 (same kctx in 8-KB, NEW bucket in 16-KB!)
        ("4k3/8/8/8/8/8/8/4K3 b - - 0 1", "e8f8"),  # Black e8 -> f8
        ("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", "e1e2"),
        ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
    ]
    for fen, uci in special_cases:
        b = chess.Board(fen)
        fb = FastBoard.from_chess_board(b)
        aw, ab = net16.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])
        mv = fb.from_chess_move(chess.Move.from_uci(uci))
        aw_inc, ab_inc = _apply_incremental_move(net16, fb, mv, aw, ab)
        fb.make_move(mv)
        aw_fresh, ab_fresh = net16.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])
        assert (aw_inc, ab_inc) == (aw_fresh, ab_fresh), f"16-KB incremental mismatch on {fen} {uci}"

    # 60-ply random legal playout incremental parity
    rng = random.Random(202616)
    b = chess.Board()
    fb = FastBoard.from_chess_board(b)
    aw, ab = net16.build_accumulators(fb.board)
    for _ in range(60):
        moves = list(b.legal_moves)
        if not moves:
            break
        cmv = rng.choice(moves)
        mv = fb.from_chess_move(cmv)
        aw, ab = _apply_incremental_move(net16, fb, mv, aw, ab)
        fb.make_move(mv)
        b.push(cmv)
        assert (aw, ab) == net16.build_accumulators(fb.board)
