"""Pure-Python 64-bit bitboard chess search engine for Mimi-Chess.

Zero external dependencies inside the search tree: ``python-chess`` is used
only at the root/API boundary for ``chess.Board`` / ``chess.Move`` conversion
and SAN formatting.
"""

from __future__ import annotations

import array
import math
import os
import random
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import chess

try:
    from mimi_nnue import (
        KING_KCTX_B as _KING_KCTX_B_DEFAULT,
        KING_KCTX_W as _KING_KCTX_W_DEFAULT,
        SCRELU_GET as _NNUE_SCRELU_GET,
        _SUMPROD as _NNUE_SUMPROD,
        NNUENet,
        load_default_nnue,
    )
except ImportError:  # pragma: no cover
    NNUENet = None  # type: ignore[assignment,misc]
    _KING_KCTX_W_DEFAULT = (0,) * 64
    _KING_KCTX_B_DEFAULT = (0,) * 64
    _NNUE_SCRELU_GET = None  # type: ignore[assignment]
    _NNUE_SUMPROD = None  # type: ignore[assignment]
    load_default_nnue = None  # type: ignore[assignment]

# ============================================================================
# Constants & Piece / Move Encoding
# ============================================================================

MASK64 = 0xFFFFFFFFFFFFFFFF
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F
RANK_1 = 0x00000000000000FF
RANK_2 = 0x000000000000FF00
RANK_3 = 0x0000000000FF0000
RANK_6 = 0x0000FF0000000000
RANK_7 = 0x00FF000000000000
RANK_8 = 0xFF00000000000000
NOT_RANK_1 = MASK64 ^ RANK_1
NOT_RANK_8 = MASK64 ^ RANK_8
LIGHT_SQUARES = 0x55AA55AA55AA55AA

EMPTY = -1
WP, WN, WB, WR, WQ, WK = 0, 1, 2, 3, 4, 5
BP, BN, BB, BR, BQ, BK = 6, 7, 8, 9, 10, 11

WHITE = 0
BLACK = 1

PT_OF: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5)
COLOR_OF: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
PHASE_INC: tuple[int, ...] = (0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0)
SEE_VAL: tuple[int, ...] = (100, 320, 330, 500, 900, 20000)
MVV_VAL: tuple[int, ...] = (10, 32, 33, 50, 90, 100)

# Move flags: mv = from_sq | (to_sq << 6) | (flags << 12)
FLAG_QUIET = 0
FLAG_DOUBLE_PUSH = 1
FLAG_K_CASTLE = 2
FLAG_Q_CASTLE = 3
FLAG_CAPTURE = 4
FLAG_EP = 5
FLAG_PROMO_N = 8
FLAG_PROMO_B = 9
FLAG_PROMO_R = 10
FLAG_PROMO_Q = 11
FLAG_CAP_PROMO_N = 12
FLAG_CAP_PROMO_B = 13
FLAG_CAP_PROMO_R = 14
FLAG_CAP_PROMO_Q = 15

# Pre-shifted flag constants for fast move packing
_F_DOUBLE = FLAG_DOUBLE_PUSH << 12
_F_KCASTLE = FLAG_K_CASTLE << 12
_F_QCASTLE = FLAG_Q_CASTLE << 12
_F_CAP = FLAG_CAPTURE << 12
_F_EP = FLAG_EP << 12
_F_PN = FLAG_PROMO_N << 12
_F_PB = FLAG_PROMO_B << 12
_F_PR = FLAG_PROMO_R << 12
_F_PQ = FLAG_PROMO_Q << 12
_F_CPN = FLAG_CAP_PROMO_N << 12
_F_CPB = FLAG_CAP_PROMO_B << 12
_F_CPR = FLAG_CAP_PROMO_R << 12
_F_CPQ = FLAG_CAP_PROMO_Q << 12

# Castling rights mask (WK=1, WQ=2, BK=4, BQ=8)
CASTLE_WK = 1
CASTLE_WQ = 2
CASTLE_BK = 4
CASTLE_BQ = 8

_castle_mask = [15] * 64
_castle_mask[0] &= ~CASTLE_WQ
_castle_mask[4] &= ~(CASTLE_WK | CASTLE_WQ)
_castle_mask[7] &= ~CASTLE_WK
_castle_mask[56] &= ~CASTLE_BQ
_castle_mask[60] &= ~(CASTLE_BK | CASTLE_BQ)
_castle_mask[63] &= ~CASTLE_BK
CASTLE_MASK: tuple[int, ...] = tuple(_castle_mask)

# Search score constants
MATE = 30000
MATE_BOUND = 29000
INF = 32000
MAX_PLY = 96
_NO_EVAL = -99999

TT_EMPTY = 0
TT_EXACT = 1
TT_LOWER = 2
TT_UPPER = 3

# ============================================================================
# Deterministic 64-bit Zobrist Tables
# ============================================================================

_zrng = random.Random(0x4D494D49)
ZOB_PIECE: tuple[tuple[int, ...], ...] = tuple(
    tuple(_zrng.getrandbits(64) for _ in range(64)) for _ in range(12)
)
ZOB_SIDE: int = _zrng.getrandbits(64)
ZOB_CASTLE: tuple[int, ...] = tuple(_zrng.getrandbits(64) for _ in range(16))
ZOB_EP: tuple[int, ...] = tuple(_zrng.getrandbits(64) for _ in range(64))

# ============================================================================
# Attack Tables & Magic Bitboards
# ============================================================================

def _build_leaper_tables() -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], tuple[int, ...]],
]:
    knight = [0] * 64
    king = [0] * 64
    pawn_w = [0] * 64
    pawn_b = [0] * 64
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        m = 0
        for dr, df in (
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        ):
            rr, ff = r + dr, f + df
            if 0 <= rr <= 7 and 0 <= ff <= 7:
                m |= 1 << (rr * 8 + ff)
        knight[sq] = m

        m = 0
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr == 0 and df == 0:
                    continue
                rr, ff = r + dr, f + df
                if 0 <= rr <= 7 and 0 <= ff <= 7:
                    m |= 1 << (rr * 8 + ff)
        king[sq] = m

        mw = 0
        if r < 7:
            if f > 0:
                mw |= 1 << ((r + 1) * 8 + (f - 1))
            if f < 7:
                mw |= 1 << ((r + 1) * 8 + (f + 1))
        pawn_w[sq] = mw

        mb = 0
        if r > 0:
            if f > 0:
                mb |= 1 << ((r - 1) * 8 + (f - 1))
            if f < 7:
                mb |= 1 << ((r - 1) * 8 + (f + 1))
        pawn_b[sq] = mb

    return tuple(knight), tuple(king), (tuple(pawn_w), tuple(pawn_b))


KNIGHT_ATT, KING_ATT, PAWN_ATT = _build_leaper_tables()

ROOK_MAGIC: tuple[int, ...] = (
    0x0080001020400080, 0x0040001000200040, 0x0080081000200080, 0x0080040800100080,
    0x0080020400080080, 0x0080010200040080, 0x0080008001000200, 0x0080002040800100,
    0x0000800020400080, 0x0000400020005000, 0x0000801000200080, 0x0000800800100080,
    0x0000800400080080, 0x0000800200040080, 0x0000800100020080, 0x0000800040800100,
    0x0000208000400080, 0x0000404000201000, 0x0000808010002000, 0x0000808008001000,
    0x0000808004000800, 0x0000808002000400, 0x0000010100020004, 0x0000020000408104,
    0x0000208080004000, 0x0000200040005000, 0x0000100080200080, 0x0000080080100080,
    0x0000040080080080, 0x0000020080040080, 0x0000010080800200, 0x0000800080004100,
    0x0000204000800080, 0x0000200040401000, 0x002B002003001041, 0x0882100A02002041,
    0x0044000800800480, 0x0013800201800400, 0x6241000401000200, 0x0000410042000084,
    0x0000204000808000, 0x0000200040008080, 0x0000100020008080, 0x0000080010008080,
    0x0000040008008080, 0x0000020004008080, 0x0000010002008080, 0x0000004081020004,
    0x0000204000800080, 0x0000200040008080, 0x0000100020008080, 0x0000080010008080,
    0x0000040008008080, 0x0000020004008080, 0x2800081082010400, 0x0004084C00B10200,
    0x01090180B2204602, 0x0581002040008011, 0x022001A043009009, 0x0200500028210015,
    0x0802000410200802, 0x0401000400120803, 0x0800021008010084, 0x0005001200208841,
)

BISHOP_MAGIC: tuple[int, ...] = (
    0x0002020202020200, 0x0002020202020000, 0x0004010202000000, 0x0004040080000000,
    0x0001104000000000, 0x0000821040000000, 0x0000410410400000, 0x0000104104104000,
    0x0000040404040400, 0x0000020202020200, 0x0000040102020000, 0x0000040400800000,
    0x0000011040000000, 0x0000008210400000, 0x0000004104104000, 0x0000002082082000,
    0x0004000808080800, 0x0002000404040400, 0x0001000202020200, 0x0000800802004000,
    0x0000800400A00000, 0x0000200100884000, 0x0000400082082000, 0x0000200041041000,
    0x0002080010101000, 0x0001040008080800, 0x0000208004010400, 0x0000404004010200,
    0x0000840000802000, 0x0000404002011000, 0x0000808001041000, 0x0000404000820800,
    0x0001041000202000, 0x0000820800101000, 0x0000104400080800, 0x0000020080080080,
    0x0000404040040100, 0x0000808100020100, 0x0001010100020800, 0x0000808080010400,
    0x0000820820004000, 0x0000410410002000, 0x0000082088001000, 0x0000002011000800,
    0x0000080100400400, 0x0001010101000200, 0x0002020202000400, 0x0001010101000200,
    0x0000410410400000, 0x0000208208200000, 0x0000002084100000, 0x0000000020880000,
    0x0000001002020000, 0x0000040408020000, 0x0004040404040000, 0x0002020202020000,
    0x0000104104104000, 0x0000002082082000, 0x0000000020841000, 0x0000000000208800,
    0x0000000010020200, 0x0000000404080200, 0x0000040404040400, 0x0002020202020200,
)


def _ray_rook_attacks(sq: int, occ: int) -> int:
    r, f = sq >> 3, sq & 7
    att = 0
    for rr in range(r + 1, 8):
        b = 1 << (rr * 8 + f)
        att |= b
        if occ & b:
            break
    for rr in range(r - 1, -1, -1):
        b = 1 << (rr * 8 + f)
        att |= b
        if occ & b:
            break
    for ff in range(f + 1, 8):
        b = 1 << (r * 8 + ff)
        att |= b
        if occ & b:
            break
    for ff in range(f - 1, -1, -1):
        b = 1 << (r * 8 + ff)
        att |= b
        if occ & b:
            break
    return att


def _ray_bishop_attacks(sq: int, occ: int) -> int:
    r, f = sq >> 3, sq & 7
    att = 0
    for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        rr, ff = r + dr, f + df
        while 0 <= rr <= 7 and 0 <= ff <= 7:
            b = 1 << (rr * 8 + ff)
            att |= b
            if occ & b:
                break
            rr += dr
            ff += df
    return att


def _build_magic_tables() -> tuple[
    tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[tuple[int, ...], ...],
    tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[tuple[int, ...], ...],
]:
    r_masks: list[int] = [0] * 64
    r_shifts: list[int] = [0] * 64
    r_imasks: list[int] = [0] * 64
    r_tables: list[tuple[int, ...]] = [()] * 64

    b_masks: list[int] = [0] * 64
    b_shifts: list[int] = [0] * 64
    b_imasks: list[int] = [0] * 64
    b_tables: list[tuple[int, ...]] = [()] * 64

    for sq in range(64):
        r, f = sq >> 3, sq & 7
        rm = 0
        for rr in range(r + 1, 7):
            rm |= 1 << (rr * 8 + f)
        for rr in range(r - 1, 0, -1):
            rm |= 1 << (rr * 8 + f)
        for ff in range(f + 1, 7):
            rm |= 1 << (r * 8 + ff)
        for ff in range(f - 1, 0, -1):
            rm |= 1 << (r * 8 + ff)
        rbits = rm.bit_count()
        rsh = 64 - rbits
        rim = (1 << rbits) - 1
        rtab = [0] * (1 << rbits)
        rmag = ROOK_MAGIC[sq]
        sub = 0
        while True:
            rtab[((sub * rmag) >> rsh) & rim] = _ray_rook_attacks(sq, sub)
            sub = (sub - rm) & rm
            if sub == 0:
                break
        r_masks[sq] = rm
        r_shifts[sq] = rsh
        r_imasks[sq] = rim
        r_tables[sq] = tuple(rtab)

        bm = 0
        for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            rr, ff = r + dr, f + df
            while 1 <= rr <= 6 and 1 <= ff <= 6:
                bm |= 1 << (rr * 8 + ff)
                rr += dr
                ff += df
        bbits = bm.bit_count()
        bsh = 64 - bbits
        bim = (1 << bbits) - 1
        btab = [0] * (1 << bbits)
        bmag = BISHOP_MAGIC[sq]
        sub = 0
        while True:
            btab[((sub * bmag) >> bsh) & bim] = _ray_bishop_attacks(sq, sub)
            sub = (sub - bm) & bm
            if sub == 0:
                break
        b_masks[sq] = bm
        b_shifts[sq] = bsh
        b_imasks[sq] = bim
        b_tables[sq] = tuple(btab)

    return (
        tuple(r_masks), tuple(r_shifts), tuple(r_imasks), tuple(r_tables),
        tuple(b_masks), tuple(b_shifts), tuple(b_imasks), tuple(b_tables),
    )


(
    ROOK_MASK, ROOK_SHIFT, ROOK_IMASK, ROOK_TABLE,
    BISHOP_MASK, BISHOP_SHIFT, BISHOP_IMASK, BISHOP_TABLE,
) = _build_magic_tables()

ROOK_RAYS: tuple[int, ...] = tuple(_ray_rook_attacks(sq, 0) for sq in range(64))
BISHOP_RAYS: tuple[int, ...] = tuple(_ray_bishop_attacks(sq, 0) for sq in range(64))
BISHOP_ENTRY: tuple[tuple[int, int, int, int, tuple[int, ...]], ...] = tuple(
    (BISHOP_MASK[sq], BISHOP_MAGIC[sq], BISHOP_SHIFT[sq], BISHOP_IMASK[sq], BISHOP_TABLE[sq])
    for sq in range(64)
)
ROOK_ENTRY: tuple[tuple[int, int, int, int, tuple[int, ...]], ...] = tuple(
    (ROOK_MASK[sq], ROOK_MAGIC[sq], ROOK_SHIFT[sq], ROOK_IMASK[sq], ROOK_TABLE[sq])
    for sq in range(64)
)
_BIT_SH6: dict[int, int] = {1 << i: i << 6 for i in range(64)}


def rook_attacks(sq: int, occ: int) -> int:
    return ROOK_TABLE[sq][(((occ & ROOK_MASK[sq]) * ROOK_MAGIC[sq]) >> ROOK_SHIFT[sq]) & ROOK_IMASK[sq]]


def bishop_attacks(sq: int, occ: int) -> int:
    return BISHOP_TABLE[sq][(((occ & BISHOP_MASK[sq]) * BISHOP_MAGIC[sq]) >> BISHOP_SHIFT[sq]) & BISHOP_IMASK[sq]]


# ============================================================================
# PeSTO Tapered Evaluation Tables (Rofchade / PeSTO)
# ============================================================================

_MG_MAT: tuple[int, ...] = (82, 337, 365, 477, 1025, 0)
_EG_MAT: tuple[int, ...] = (94, 281, 297, 512, 936, 0)

_PESTO_MG_P: tuple[int, ...] = (
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
)
_PESTO_EG_P: tuple[int, ...] = (
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
)
_PESTO_MG_N: tuple[int, ...] = (
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
)
_PESTO_EG_N: tuple[int, ...] = (
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
)
_PESTO_MG_B: tuple[int, ...] = (
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
)
_PESTO_EG_B: tuple[int, ...] = (
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
)
_PESTO_MG_R: tuple[int, ...] = (
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
)
_PESTO_EG_R: tuple[int, ...] = (
     13, 10, 18, 15, 12,  12,   8,   5,
     11, 13, 13, 11, -3,   3,   8,   3,
      7,  7,  7,  5,  4,  -3,  -5,  -3,
      4,  3, 13,  1,  2,   1,  -1,   2,
      3,  5,  8,  4, -5,  -6,  -8, -11,
     -4,  0, -5, -1, -7, -12,  -8, -16,
     -6, -6,  0,  2, -9,  -9, -11,  -3,
     -9,  2,  3, -1, -5, -13,   4, -20,
)
_PESTO_MG_Q: tuple[int, ...] = (
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
)
_PESTO_EG_Q: tuple[int, ...] = (
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
)
_PESTO_MG_K: tuple[int, ...] = (
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
)
_PESTO_EG_K: tuple[int, ...] = (
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
)

_RAW_MG = (_PESTO_MG_P, _PESTO_MG_N, _PESTO_MG_B, _PESTO_MG_R, _PESTO_MG_Q, _PESTO_MG_K)
_RAW_EG = (_PESTO_EG_P, _PESTO_EG_N, _PESTO_EG_B, _PESTO_EG_R, _PESTO_EG_Q, _PESTO_EG_K)

# Signed incremental piece-square + material tables (White positive, Black negative)
MG_VAL: tuple[tuple[int, ...], ...] = tuple(
    tuple(_MG_MAT[pt] + _RAW_MG[pt][sq ^ 56] for sq in range(64)) for pt in range(6)
) + tuple(
    tuple(-(_MG_MAT[pt] + _RAW_MG[pt][sq]) for sq in range(64)) for pt in range(6)
)
EG_VAL: tuple[tuple[int, ...], ...] = tuple(
    tuple(_EG_MAT[pt] + _RAW_EG[pt][sq ^ 56] for sq in range(64)) for pt in range(6)
) + tuple(
    tuple(-(_EG_MAT[pt] + _RAW_EG[pt][sq]) for sq in range(64)) for pt in range(6)
)
PSQT_VAL: tuple[tuple[int, ...], ...] = tuple(
    tuple(MG_VAL[p][sq] + (EG_VAL[p][sq] << 16) for sq in range(64)) for p in range(12)
)

# ============================================================================
# Positional Eval Bitmasks & Tables
# ============================================================================

FILE_MASK: tuple[int, ...] = tuple(0x0101010101010101 << f for f in range(8))
ADJ_FILES_MASK: tuple[int, ...] = tuple(
    (FILE_MASK[f - 1] if f > 0 else 0) | (FILE_MASK[f + 1] if f < 7 else 0)
    for f in range(8)
)


def _build_eval_masks() -> tuple[
    tuple[int, ...], tuple[int, ...],
    tuple[int, ...], tuple[int, ...],
    tuple[int, ...], tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...], tuple[int, ...],
    tuple[int, ...], tuple[int, ...],
    tuple[int, ...], tuple[int, ...],
    tuple[tuple[int, int, int], ...],
    tuple[int, ...], tuple[tuple[int, ...], ...],
]:
    w_passed = [0] * 64
    b_passed = [0] * 64
    w_ahead = [0] * 64
    b_ahead = [0] * 64
    w_outpost = [0] * 64
    b_outpost = [0] * 64
    phalanx = [0] * 64
    w_kzone = [0] * 64
    b_kzone = [0] * 64
    w_shield_near = [0] * 64
    w_shield_far = [0] * 64
    b_shield_near = [0] * 64
    b_shield_far = [0] * 64
    k_shield_files: list[tuple[int, int, int]] = [(0, 0, 0)] * 64
    center_dist = [0] * 64
    king_dist = [[0] * 64 for _ in range(64)]

    for sq in range(64):
        r, f = sq >> 3, sq & 7
        adj_f = ADJ_FILES_MASK[f]
        span_files = FILE_MASK[f] | adj_f
        above = 0
        for rr in range(r + 1, 8):
            above |= 0xFF << (rr * 8)
        below = 0
        for rr in range(0, r):
            below |= 0xFF << (rr * 8)
        w_passed[sq] = span_files & above
        b_passed[sq] = span_files & below
        w_ahead[sq] = FILE_MASK[f] & above
        b_ahead[sq] = FILE_MASK[f] & below
        w_outpost[sq] = adj_f & above
        b_outpost[sq] = adj_f & below

        ph = 0
        if f > 0:
            ph |= 1 << (sq - 1)
        if f < 7:
            ph |= 1 << (sq + 1)
        phalanx[sq] = ph

        kz_base = KING_ATT[sq] | (1 << sq)
        w_kzone[sq] = kz_base | ((kz_base << 8) & MASK64)
        b_kzone[sq] = kz_base | (kz_base >> 8)

        # Pawn shield masks (clamped file for corner kings)
        cf = 1 if f == 0 else (6 if f == 7 else f)
        k_shield_files[sq] = (FILE_MASK[cf - 1], FILE_MASK[cf], FILE_MASK[cf + 1])
        fmask = FILE_MASK[cf - 1] | FILE_MASK[cf] | FILE_MASK[cf + 1]
        if r <= 2:
            w_shield_near[sq] = fmask & (0xFF << ((r + 1) * 8))
            w_shield_far[sq] = fmask & (0xFF << ((r + 2) * 8))
        if r >= 5:
            b_shield_near[sq] = fmask & (0xFF << ((r - 1) * 8))
            b_shield_far[sq] = fmask & (0xFF << ((r - 2) * 8))

        # Manhattan distance from center (d4/e4/d5/e5 -> 0, corners -> 6)
        dr = max(3 - r, r - 4)
        df = max(3 - f, f - 4)
        center_dist[sq] = dr + df

        for sq2 in range(64):
            r2, f2 = sq2 >> 3, sq2 & 7
            king_dist[sq][sq2] = abs(r - r2) + abs(f - f2)

    return (
        tuple(w_passed), tuple(b_passed),
        tuple(w_ahead), tuple(b_ahead),
        tuple(w_outpost), tuple(b_outpost),
        tuple(phalanx),
        tuple(w_kzone), tuple(b_kzone),
        tuple(w_shield_near), tuple(w_shield_far),
        tuple(b_shield_near), tuple(b_shield_far),
        tuple(k_shield_files),
        tuple(center_dist), tuple(tuple(row) for row in king_dist),
    )


(
    W_PASSED_MASK, B_PASSED_MASK,
    W_AHEAD_FILE, B_AHEAD_FILE,
    W_OUTPOST_MASK, B_OUTPOST_MASK,
    PHALANX_MASK,
    W_KING_ZONE, B_KING_ZONE,
    W_SHIELD_NEAR, W_SHIELD_FAR,
    B_SHIELD_NEAR, B_SHIELD_FAR,
    KING_SHIELD_FILES,
    CENTER_MANHATTAN, KING_MANHATTAN,
) = _build_eval_masks()

OUTPOST_RANKS_W = 0x0000FFFFFF000000
OUTPOST_RANKS_B = 0x000000FFFFFF0000
CENTER_FILES = FILE_MASK[2] | FILE_MASK[3] | FILE_MASK[4] | FILE_MASK[5]

PASSED_MG: tuple[int, ...] = (0, 5, 10, 20, 35, 60, 105, 0)
PASSED_EG: tuple[int, ...] = (0, 10, 20, 40, 75, 130, 210, 0)
PASSED_CONN_MG: tuple[int, ...] = (0, 0, 5, 10, 15, 25, 40, 0)
PASSED_CONN_EG: tuple[int, ...] = (0, 0, 8, 16, 25, 40, 65, 0)
PASSER_RANK_W: tuple[int, ...] = (0, 0, 1, 2, 3, 5, 8, 0)

# Precomputed LMR reduction table: LMR_TABLE[depth][move_number]
LMR_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        0 if (d < 3 or m < 3) else max(1, int(0.6 + math.log(d) * math.log(m) / 2.25))
        for m in range(64)
    )
    for d in range(64)
)

# Pawn Hash Table (16,384 slots) & Eval Hash Table (16,384 slots)
# Each MimiSearcher owns its own tables for thread safety; standalone evaluate() uses defaults.
PAWN_HT_SIZE = 16384
PAWN_HT_MASK = PAWN_HT_SIZE - 1
_DEFAULT_PHT_KEY: list[int] = [-1] * PAWN_HT_SIZE
_DEFAULT_PHT_MG: list[int] = [0] * PAWN_HT_SIZE
_DEFAULT_PHT_EG: list[int] = [0] * PAWN_HT_SIZE
_DEFAULT_PHT_WP: list[int] = [0] * PAWN_HT_SIZE
_DEFAULT_PHT_BP: list[int] = [0] * PAWN_HT_SIZE

EVAL_HT_SIZE = 65536
EVAL_HT_MASK = EVAL_HT_SIZE - 1
_DEFAULT_EHT_KEY: list[int] = [-1] * EVAL_HT_SIZE
_DEFAULT_EHT_VAL: list[int] = [0] * EVAL_HT_SIZE

CORR_HIST_SIZE = 16384
CORR_HIST_MASK = CORR_HIST_SIZE - 1

EvaluatorFn = Callable[["FastBoard", int, int], int]
_ACTIVE_EVALUATOR: EvaluatorFn | None = None

# Default Pure-Python Big-Int SWAR NNUE (loaded once at import; fallback to classical if absent/disabled)
_DEFAULT_NNUE: NNUENet | None = (
    None
    if (os.environ.get("MIMI_DISABLE_NNUE") == "1" or load_default_nnue is None)
    else load_default_nnue()
)
_INIT_NNUE: NNUENet | None = _DEFAULT_NNUE
_NNUE_W1_W: list[int] | None = (
    _DEFAULT_NNUE.w1_swar_w if _DEFAULT_NNUE is not None else None
)
_NNUE_W1_B: list[int] | None = (
    _DEFAULT_NNUE.w1_swar_b if _DEFAULT_NNUE is not None else None
)
_NNUE_KB_W: list[list[int]] | None = (
    _DEFAULT_NNUE.w1_kb_w if _DEFAULT_NNUE is not None else None
)
_NNUE_KB_B: list[list[int]] | None = (
    _DEFAULT_NNUE.w1_kb_b if _DEFAULT_NNUE is not None else None
)
_NNUE_B1: int = (
    _DEFAULT_NNUE.b1_swar if _DEFAULT_NNUE is not None else 0
)
_NNUE_IS_KB: bool = bool(
    _DEFAULT_NNUE is not None and _DEFAULT_NNUE.is_king_bucketed
)
_KING_KCTX_W: tuple[int, ...] = (
    _DEFAULT_NNUE.kctx_w_table if _DEFAULT_NNUE is not None else _KING_KCTX_W_DEFAULT
)
_KING_KCTX_B: tuple[int, ...] = (
    _DEFAULT_NNUE.kctx_b_table if _DEFAULT_NNUE is not None else _KING_KCTX_B_DEFAULT
)
_NNUE_W2: list[tuple[int, ...]] | None = (
    _DEFAULT_NNUE.w2_buckets if _DEFAULT_NNUE is not None else None
)
_NNUE_B2: list[int] | None = (
    _DEFAULT_NNUE.b2_buckets if _DEFAULT_NNUE is not None else None
)
_NNUE_BYTES: int = (
    _DEFAULT_NNUE.acc_bytes if _DEFAULT_NNUE is not None else 256
)
_NNUE_UNPACK = (
    _DEFAULT_NNUE.unpack_2h if _DEFAULT_NNUE is not None else None
)
_NNUE_IS_RESIDUAL: bool = bool(
    _DEFAULT_NNUE is not None and _DEFAULT_NNUE.is_residual
)
_TRACK_PSQT: bool = (_DEFAULT_NNUE is None) or _NNUE_IS_RESIDUAL
_NNUE_IS_DEFAULT: bool = bool(
    _DEFAULT_NNUE is not None and _DEFAULT_NNUE._is_default_layout
)
_NNUE_USE_ARR_H: bool = sys.byteorder == "little"
_ARR_H = array.array


def set_evaluator(fn: EvaluatorFn | None) -> None:
    """Install (or clear with None) a pluggable evaluator hook (None uses NNUE if loaded, else classical)."""
    global _ACTIVE_EVALUATOR
    _ACTIVE_EVALUATOR = fn


def get_evaluator() -> EvaluatorFn | None:
    """Return the currently installed pluggable evaluator hook, or None for default (NNUE/classical)."""
    return _ACTIVE_EVALUATOR

# Move UCI / chess.Move helpers (boundary only)
_FILES = "abcdefgh"
_RANKS = "12345678"
_SQ_NAMES: tuple[str, ...] = tuple(f"{_FILES[sq & 7]}{_RANKS[sq >> 3]}" for sq in range(64))
_PROMO_CHARS: tuple[str, ...] = ("n", "b", "r", "q")
_PROMO_CHESS: tuple[int, ...] = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
_CHESS_PROMO_TO_OFF: dict[int, int] = {
    chess.KNIGHT: 0,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 3,
}


def move_to_uci(mv: int) -> str:
    f = mv & 63
    t = (mv >> 6) & 63
    fl = mv >> 12
    if fl & 8:
        return f"{_SQ_NAMES[f]}{_SQ_NAMES[t]}{_PROMO_CHARS[fl & 3]}"
    return f"{_SQ_NAMES[f]}{_SQ_NAMES[t]}"


def move_to_chess_move(mv: int) -> chess.Move:
    f = mv & 63
    t = (mv >> 6) & 63
    fl = mv >> 12
    if fl & 8:
        return chess.Move(f, t, promotion=_PROMO_CHESS[fl & 3])
    return chess.Move(f, t)


# ============================================================================
# FastBoard — 64-bit Bitboard + Mailbox + Incremental Hash & Eval
# ============================================================================

class FastBoard:
    _psqt_tracked: bool = _TRACK_PSQT
    __slots__ = (
        "bb",
        "occ",
        "occ_all",
        "board",
        "side",
        "castling",
        "ep",
        "halfmove",
        "king_sq",
        "zobrist",
        "pawn_hash",
        "psqt_score",
        "phase",
        "nnue_w",
        "nnue_b",
        "kctx_w",
        "kctx_b",
        "history_hashes",
    )

    def __init__(self) -> None:
        self.bb: list[int] = [0] * 12
        self.occ: list[int] = [0, 0]
        self.occ_all: int = 0
        self.board: list[int] = [EMPTY] * 64
        self.side: int = WHITE
        self.castling: int = 0
        self.ep: int = -1
        self.halfmove: int = 0
        self.king_sq: list[int] = [4, 60]
        self.zobrist: int = 0
        self.pawn_hash: int = 0
        self.psqt_score: int = 0
        self.phase: int = 0
        self.nnue_w: int = 0
        self.nnue_b: int = 0
        self.kctx_w: int = _KING_KCTX_W[4]
        self.kctx_b: int = _KING_KCTX_B[60]
        self.history_hashes: list[int] = []

    @property
    def mg_score(self) -> int:
        psqt = self.psqt_score if _TRACK_PSQT else self.recompute_psqt()
        eg = (psqt + 0x8000) >> 16
        return psqt - (eg << 16)

    @property
    def eg_score(self) -> int:
        psqt = self.psqt_score if _TRACK_PSQT else self.recompute_psqt()
        return (psqt + 0x8000) >> 16

    def recompute_psqt(self) -> int:
        """Recompute packed tapered PeSTO score ``mg + (eg << 16)`` from ``self.board``."""
        psqt = 0
        psqt_tbl = PSQT_VAL
        b = self.board
        m = self.occ_all
        while m:
            lsb = m & -m
            sq = lsb.bit_length() - 1
            psqt += psqt_tbl[b[sq]][sq]
            m ^= lsb
        return psqt

    def copy(self) -> FastBoard:
        fb = FastBoard()
        fb.bb = list(self.bb)
        fb.occ = list(self.occ)
        fb.occ_all = self.occ_all
        fb.board = list(self.board)
        fb.side = self.side
        fb.castling = self.castling
        fb.ep = self.ep
        fb.halfmove = self.halfmove
        fb.king_sq = list(self.king_sq)
        fb.zobrist = self.zobrist
        fb.pawn_hash = self.pawn_hash
        fb.psqt_score = self.psqt_score
        fb.phase = self.phase
        fb.nnue_w = self.nnue_w
        fb.nnue_b = self.nnue_b
        fb.kctx_w = self.kctx_w
        fb.kctx_b = self.kctx_b
        fb.history_hashes = list(self.history_hashes)
        return fb

    def recompute_nnue(self) -> tuple[int, int]:
        """Recompute (nnue_w, nnue_b) Big-Int SWAR accumulators from scratch."""
        if _DEFAULT_NNUE is not None:
            self.kctx_w = _DEFAULT_NNUE.kctx_w_table[self.king_sq[0]]
            self.kctx_b = _DEFAULT_NNUE.kctx_b_table[self.king_sq[1]]
            return _DEFAULT_NNUE.build_accumulators(
                self.board, self.king_sq[0], self.king_sq[1]
            )
        self.kctx_w = _KING_KCTX_W[self.king_sq[0]]
        self.kctx_b = _KING_KCTX_B[self.king_sq[1]]
        return 0, 0

    def recompute_state(self) -> tuple[int, int, int, int, int]:
        """Recompute (zobrist, pawn_hash, mg_score, eg_score, phase) from scratch."""
        z = 0
        ph = 0
        mg = 0
        eg = 0
        phase = 0
        b = self.board
        for sq in range(64):
            p = b[sq]
            if p != EMPTY:
                zp = ZOB_PIECE[p][sq]
                z ^= zp
                if p == WP or p == BP:
                    ph ^= zp
                mg += MG_VAL[p][sq]
                eg += EG_VAL[p][sq]
                phase += PHASE_INC[p]
        if self.side == BLACK:
            z ^= ZOB_SIDE
        z ^= ZOB_CASTLE[self.castling]
        if self.ep != -1 and (PAWN_ATT[self.side ^ 1][self.ep] & self.bb[6 if self.side else 0]):
            z ^= ZOB_EP[self.ep]
        return z, ph, mg, eg, phase

    def from_chess_move(self, mv: chess.Move) -> int:
        """Convert a legal ``chess.Move`` on the current board to compact int move."""
        f = mv.from_square
        t = mv.to_square
        p = self.board[f]
        cap = self.board[t]
        if mv.promotion is not None:
            off = _CHESS_PROMO_TO_OFF[mv.promotion]
            fl = (FLAG_CAP_PROMO_N if cap != EMPTY else FLAG_PROMO_N) + off
        elif p == WP or p == BP:
            if t == self.ep:
                fl = FLAG_EP
            elif abs(t - f) == 16:
                fl = FLAG_DOUBLE_PUSH
            elif cap != EMPTY:
                fl = FLAG_CAPTURE
            else:
                fl = FLAG_QUIET
        elif (p == WK or p == BK) and abs(t - f) == 2:
            fl = FLAG_K_CASTLE if t > f else FLAG_Q_CASTLE
        elif cap != EMPTY:
            fl = FLAG_CAPTURE
        else:
            fl = FLAG_QUIET
        return f | (t << 6) | (fl << 12)

    @classmethod
    def from_chess_board(
        cls,
        board: chess.Board,
        history_hashes: list[int] | None = None,
    ) -> FastBoard:
        """Build a FastBoard from a ``python-chess`` Board, reconstructing history if omitted."""
        if history_hashes is None and board.move_stack:
            root_b = board.root()
            fb = cls.from_chess_board(root_b, history_hashes=[])
            for mv in board.move_stack:
                fb.make_move(fb.from_chess_move(mv))
            if not _TRACK_PSQT:
                fb.psqt_score = fb.recompute_psqt()
            return fb

        fb = cls()
        for pt_idx, pt in enumerate(
            (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
        ):
            w_mask = int(board.pieces_mask(pt, chess.WHITE))
            b_mask = int(board.pieces_mask(pt, chess.BLACK))
            fb.bb[pt_idx] = w_mask
            fb.bb[pt_idx + 6] = b_mask

        fb.occ[0] = fb.bb[0] | fb.bb[1] | fb.bb[2] | fb.bb[3] | fb.bb[4] | fb.bb[5]
        fb.occ[1] = fb.bb[6] | fb.bb[7] | fb.bb[8] | fb.bb[9] | fb.bb[10] | fb.bb[11]
        fb.occ_all = fb.occ[0] | fb.occ[1]

        b = fb.board
        for p in range(12):
            m = fb.bb[p]
            while m:
                lsb = m & -m
                b[lsb.bit_length() - 1] = p
                m ^= lsb

        wk = fb.bb[WK]
        bk = fb.bb[BK]
        fb.king_sq[0] = (wk & -wk).bit_length() - 1 if wk else 4
        fb.king_sq[1] = (bk & -bk).bit_length() - 1 if bk else 60
        fb.kctx_w = _KING_KCTX_W[fb.king_sq[0]]
        fb.kctx_b = _KING_KCTX_B[fb.king_sq[1]]
        fb.side = WHITE if board.turn == chess.WHITE else BLACK

        c = 0
        if board.has_kingside_castling_rights(chess.WHITE):
            c |= CASTLE_WK
        if board.has_queenside_castling_rights(chess.WHITE):
            c |= CASTLE_WQ
        if board.has_kingside_castling_rights(chess.BLACK):
            c |= CASTLE_BK
        if board.has_queenside_castling_rights(chess.BLACK):
            c |= CASTLE_BQ
        fb.castling = c

        if board.ep_square is not None:
            ep_sq = board.ep_square
            fb.ep = ep_sq if (PAWN_ATT[fb.side ^ 1][ep_sq] & fb.bb[6 if fb.side else 0]) else -1
        else:
            fb.ep = -1
        fb.halfmove = int(board.halfmove_clock)
        z, ph, mg, eg, phase = fb.recompute_state()
        fb.zobrist = z
        fb.pawn_hash = ph
        fb.psqt_score = mg + (eg << 16)
        fb.phase = phase
        nw, nb = fb.recompute_nnue()
        fb.nnue_w = nw
        fb.nnue_b = nb
        fb.history_hashes = list(history_hashes) if history_hashes is not None else []
        return fb

    def is_attacked(
        self,
        sq: int,
        by_side: int,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _KING_ATT=KING_ATT,
        _B_RAYS=BISHOP_RAYS,
        _R_RAYS=ROOK_RAYS,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
    ) -> bool:
        """Return True if ``sq`` is attacked by ``by_side`` (0=White, 1=Black)."""
        bb = self.bb
        off = 6 if by_side else 0
        if _PAWN_ATT[by_side ^ 1][sq] & bb[off]:
            return True
        if _KNIGHT_ATT[sq] & bb[off + 1]:
            return True
        if _KING_ATT[sq] & bb[off + 5]:
            return True
        bq = bb[off + 2] | bb[off + 4]
        if bq and (_B_RAYS[sq] & bq):
            bm, bmg, bs, bi, bt = _BE[sq]
            if bt[(((self.occ_all & bm) * bmg) >> bs) & bi] & bq:
                return True
        rq = bb[off + 3] | bb[off + 4]
        if rq and (_R_RAYS[sq] & rq):
            rm, rmg, rs, ri, rt = _RE[sq]
            if rt[(((self.occ_all & rm) * rmg) >> rs) & ri] & rq:
                return True
        return False

    def is_fast_pseudo_legal(
        self,
        mv: int,
        _COLOR_OF=COLOR_OF,
        _PT_OF=PT_OF,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _KING_ATT=KING_ATT,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
    ) -> bool:
        """O(1) pseudo-legal check for common quiet/capture TT moves (non-special)."""
        fl = mv >> 12
        if fl != 0 and fl != 4:
            return False
        f = mv & 63
        t = (mv >> 6) & 63
        b = self.board
        p = b[f]
        us = self.side
        if p == -1 or _COLOR_OF[p] != us:
            return False
        cap = b[t]
        if fl == 0:
            if cap != -1:
                return False
        else:
            if cap == -1 or _COLOR_OF[cap] == us or _PT_OF[cap] == 5:
                return False
        pt = _PT_OF[p]
        t_bit = 1 << t
        if pt == 0:
            if fl == 0:
                return (t == f + 8 and f < 48) if us == 0 else (t == f - 8 and f >= 16)
            return ((_PAWN_ATT[us][f] & t_bit) != 0) and ((t < 56) if us == 0 else (t >= 8))
        if pt == 1:
            return (_KNIGHT_ATT[f] & t_bit) != 0
        if pt == 5:
            return (_KING_ATT[f] & t_bit) != 0
        occ = self.occ_all
        if pt == 2:
            bm, bmg, bs, bi, bt = _BE[f]
            return (bt[(((occ & bm) * bmg) >> bs) & bi] & t_bit) != 0
        if pt == 3:
            rm, rmg, rs, ri, rt = _RE[f]
            return (rt[(((occ & rm) * rmg) >> rs) & ri] & t_bit) != 0
        bm, bmg, bs, bi, bt = _BE[f]
        if bt[(((occ & bm) * bmg) >> bs) & bi] & t_bit:
            return True
        rm, rmg, rs, ri, rt = _RE[f]
        return (rt[(((occ & rm) * rmg) >> rs) & ri] & t_bit) != 0

    def in_check(self) -> bool:
        s = self.side
        return self.is_attacked(self.king_sq[s], s ^ 1)

    def is_insufficient_material(self) -> bool:
        bb = self.bb
        if bb[WP] or bb[BP] or bb[WR] or bb[BR] or bb[WQ] or bb[BQ]:
            return False
        wn = bb[WN].bit_count()
        bn = bb[BN].bit_count()
        wb = bb[WB].bit_count()
        bb_c = bb[BB].bit_count()
        total_minors = wn + bn + wb + bb_c
        if total_minors <= 1:
            return True
        if total_minors == 2 and wb == 1 and bb_c == 1:
            return ((bb[WB] & LIGHT_SQUARES) != 0) == ((bb[BB] & LIGHT_SQUARES) != 0)
        return False

    def is_repetition(self, root_hist_len: int) -> bool:
        """O(1)-bounded repetition check walking back by 2 within halfmove clock."""
        hm = self.halfmove
        if hm < 4:
            return False
        hist = self.history_hashes
        n = len(hist)
        stop = n - hm
        if stop < 0:
            stop = 0
        key = self.zobrist
        count = 0
        idx = n - 2
        while idx >= stop:
            if hist[idx] == key:
                if idx >= root_hist_len:
                    return True
                count += 1
                if count >= 2:
                    return True
            idx -= 2
        return False

    def make_move(
        self,
        mv: int,
        _ZOB_SIDE: int = ZOB_SIDE,
        _ZOB_EP=ZOB_EP,
        _ZOB_PIECE=ZOB_PIECE,
        _ZOB_CASTLE=ZOB_CASTLE,
        _PSQT_VAL=PSQT_VAL,
        _PHASE_INC=PHASE_INC,
        _CASTLE_MASK=CASTLE_MASK,
        _PAWN_ATT=PAWN_ATT,
        _NNUE_KB_W=_NNUE_KB_W,
        _NNUE_KB_B=_NNUE_KB_B,
        _NNUE_B1: int = _NNUE_B1,
        _NNUE_IS_KB: bool = _NNUE_IS_KB,
        _KCTX_W=_KING_KCTX_W,
        _KCTX_B=_KING_KCTX_B,
        _TRACK_PSQT: bool = _TRACK_PSQT,
    ) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
        """Apply compact move ``mv`` and return undo state tuple."""
        f = mv & 63
        t = (mv >> 6) & 63
        fl = mv >> 12

        us = self.side
        them = us ^ 1
        bb = self.bb
        occ = self.occ
        b = self.board

        old_castling = self.castling
        old_ep = self.ep
        old_hm = self.halfmove
        old_z = self.zobrist
        old_ph = self.pawn_hash
        if _TRACK_PSQT:
            old_psqt = self.psqt_score
            psqt = old_psqt
        else:
            old_psqt = 0
            psqt = 0
        old_phase = self.phase
        old_nw = self.nnue_w
        old_nb = self.nnue_b
        old_kw = self.kctx_w
        old_kb = self.kctx_b

        self.history_hashes.append(old_z)

        p = b[f]
        cap = b[t]
        f_bit = 1 << f
        t_bit = 1 << t

        z = old_z ^ _ZOB_SIDE
        if old_ep != -1:
            z ^= _ZOB_EP[old_ep]
        ph = old_ph
        phase = old_phase
        nw = old_nw
        nb = old_nb
        new_ep = -1
        if _NNUE_KB_W is not None:
            tw = _NNUE_KB_W[old_kw]
            tb = _NNUE_KB_B[old_kb]

        if fl == 0:  # FLAG_QUIET
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            b[f] = -1
            b[t] = p
            zp_p = _ZOB_PIECE[p]
            z ^= zp_p[f] ^ zp_p[t]
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f]
            if p == 0 or p == 6:
                ph ^= zp_p[f] ^ zp_p[t]
                self.halfmove = 0
                if _NNUE_KB_W is not None:
                    p64 = p << 6
                    idx_f = p64 | f
                    idx_t = p64 | t
                    nw += tw[idx_t] - tw[idx_f]
                    nb += tb[idx_t] - tb[idx_f]
            else:
                self.halfmove = old_hm + 1
                if p == 5:
                    self.king_sq[0] = t
                    new_kw = _KCTX_W[t]
                    self.kctx_w = new_kw
                    if _NNUE_KB_W is not None:
                        idx_f = 320 | f
                        idx_t = 320 | t
                        nb += tb[idx_t] - tb[idx_f]
                        if _NNUE_IS_KB and new_kw != old_kw:
                            tw_new = _NNUE_KB_W[new_kw]
                            nw = _NNUE_B1
                            m = occ[0] | occ[1]
                            while m:
                                lsb = m & -m
                                sq = lsb.bit_length() - 1
                                nw += tw_new[(b[sq] << 6) | sq]
                                m ^= lsb
                        else:
                            nw += tw[idx_t] - tw[idx_f]
                elif p == 11:
                    self.king_sq[1] = t
                    new_kb = _KCTX_B[t]
                    self.kctx_b = new_kb
                    if _NNUE_KB_W is not None:
                        idx_f = 704 | f
                        idx_t = 704 | t
                        nw += tw[idx_t] - tw[idx_f]
                        if _NNUE_IS_KB and new_kb != old_kb:
                            tb_new = _NNUE_KB_B[new_kb]
                            nb = _NNUE_B1
                            m = occ[0] | occ[1]
                            while m:
                                lsb = m & -m
                                sq = lsb.bit_length() - 1
                                nb += tb_new[(b[sq] << 6) | sq]
                                m ^= lsb
                        else:
                            nb += tb[idx_t] - tb[idx_f]
                elif _NNUE_KB_W is not None:
                    p64 = p << 6
                    idx_f = p64 | f
                    idx_t = p64 | t
                    nw += tw[idx_t] - tw[idx_f]
                    nb += tb[idx_t] - tb[idx_f]
        elif fl == 4:  # FLAG_CAPTURE
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] ^= t_bit
            occ[them] ^= t_bit
            b[f] = -1
            b[t] = p
            zp_p = _ZOB_PIECE[p]
            zp_c = _ZOB_PIECE[cap]
            z ^= zp_p[f] ^ zp_p[t] ^ zp_c[t]
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f] - _PSQT_VAL[cap][t]
            phase -= _PHASE_INC[cap]
            if p == 0 or p == 6:
                ph ^= zp_p[f] ^ zp_p[t]
                if _NNUE_KB_W is not None:
                    p64 = p << 6
                    idx_f = p64 | f
                    idx_t = p64 | t
                    idx_c = (cap << 6) | t
                    nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                    nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            elif p == 5:
                self.king_sq[0] = t
                new_kw = _KCTX_W[t]
                self.kctx_w = new_kw
                if _NNUE_KB_W is not None:
                    idx_f = 320 | f
                    idx_t = 320 | t
                    idx_c = (cap << 6) | t
                    nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
                    if _NNUE_IS_KB and new_kw != old_kw:
                        tw_new = _NNUE_KB_W[new_kw]
                        nw = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nw += tw_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
            elif p == 11:
                self.king_sq[1] = t
                new_kb = _KCTX_B[t]
                self.kctx_b = new_kb
                if _NNUE_KB_W is not None:
                    idx_f = 704 | f
                    idx_t = 704 | t
                    idx_c = (cap << 6) | t
                    nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                    if _NNUE_IS_KB and new_kb != old_kb:
                        tb_new = _NNUE_KB_B[new_kb]
                        nb = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nb += tb_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            elif _NNUE_KB_W is not None:
                p64 = p << 6
                idx_f = p64 | f
                idx_t = p64 | t
                idx_c = (cap << 6) | t
                nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            if cap == 0 or cap == 6:
                ph ^= zp_c[t]
            self.halfmove = 0
        elif fl == 1:  # FLAG_DOUBLE_PUSH
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            b[f] = -1
            b[t] = p
            zp_p = _ZOB_PIECE[p]
            zp = zp_p[f] ^ zp_p[t]
            z ^= zp
            ph ^= zp
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f]
            if _NNUE_KB_W is not None:
                p64 = p << 6
                idx_f = p64 | f
                idx_t = p64 | t
                nw += tw[idx_t] - tw[idx_f]
                nb += tb[idx_t] - tb[idx_f]
            ep_sq = (f + t) >> 1
            if _PAWN_ATT[us][ep_sq] & bb[6 if us == 0 else 0]:
                new_ep = ep_sq
                z ^= _ZOB_EP[ep_sq]
            self.halfmove = 0
        elif fl == 5:  # FLAG_EP
            cap_sq = t - 8 if us == 0 else t + 8
            cap = 6 if us == 0 else 0
            cap_bit = 1 << cap_sq
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] ^= cap_bit
            occ[them] ^= cap_bit
            b[f] = -1
            b[t] = p
            b[cap_sq] = -1
            zp_p = _ZOB_PIECE[p]
            zp = zp_p[f] ^ zp_p[t] ^ _ZOB_PIECE[cap][cap_sq]
            z ^= zp
            ph ^= zp
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f] - _PSQT_VAL[cap][cap_sq]
            if _NNUE_KB_W is not None:
                p64 = p << 6
                idx_f = p64 | f
                idx_t = p64 | t
                idx_c = (cap << 6) | cap_sq
                nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            self.halfmove = 0
        elif fl == 2:  # FLAG_K_CASTLE
            if us == 0:
                rk, rf, rt = 3, 7, 5
            else:
                rk, rf, rt = 9, 63, 61
            k_ft = f_bit | t_bit
            r_ft = (1 << rf) | (1 << rt)
            bb[p] ^= k_ft
            bb[rk] ^= r_ft
            occ[us] ^= k_ft | r_ft
            b[f] = -1
            b[t] = p
            b[rf] = -1
            b[rt] = rk
            self.king_sq[us] = t
            z ^= _ZOB_PIECE[p][f] ^ _ZOB_PIECE[p][t] ^ _ZOB_PIECE[rk][rf] ^ _ZOB_PIECE[rk][rt]
            if _TRACK_PSQT:
                psqt += _PSQT_VAL[p][t] - _PSQT_VAL[p][f] + _PSQT_VAL[rk][rt] - _PSQT_VAL[rk][rf]
            if us == 0:
                new_kw = _KCTX_W[t]
                self.kctx_w = new_kw
                if _NNUE_KB_W is not None:
                    kf = 320 | f
                    kt = 320 | t
                    r_f = 192 | rf
                    r_t = 192 | rt
                    nb += tb[kt] - tb[kf] + tb[r_t] - tb[r_f]
                    if _NNUE_IS_KB and new_kw != old_kw:
                        tw_new = _NNUE_KB_W[new_kw]
                        nw = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nw += tw_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nw += tw[kt] - tw[kf] + tw[r_t] - tw[r_f]
            else:
                new_kb = _KCTX_B[t]
                self.kctx_b = new_kb
                if _NNUE_KB_W is not None:
                    kf = 704 | f
                    kt = 704 | t
                    r_f = 576 | rf
                    r_t = 576 | rt
                    nw += tw[kt] - tw[kf] + tw[r_t] - tw[r_f]
                    if _NNUE_IS_KB and new_kb != old_kb:
                        tb_new = _NNUE_KB_B[new_kb]
                        nb = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nb += tb_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nb += tb[kt] - tb[kf] + tb[r_t] - tb[r_f]
            self.halfmove = old_hm + 1
        elif fl == 3:  # FLAG_Q_CASTLE
            if us == 0:
                rk, rf, rt = 3, 0, 3
            else:
                rk, rf, rt = 9, 56, 59
            k_ft = f_bit | t_bit
            r_ft = (1 << rf) | (1 << rt)
            bb[p] ^= k_ft
            bb[rk] ^= r_ft
            occ[us] ^= k_ft | r_ft
            b[f] = -1
            b[t] = p
            b[rf] = -1
            b[rt] = rk
            self.king_sq[us] = t
            z ^= _ZOB_PIECE[p][f] ^ _ZOB_PIECE[p][t] ^ _ZOB_PIECE[rk][rf] ^ _ZOB_PIECE[rk][rt]
            if _TRACK_PSQT:
                psqt += _PSQT_VAL[p][t] - _PSQT_VAL[p][f] + _PSQT_VAL[rk][rt] - _PSQT_VAL[rk][rf]
            if us == 0:
                new_kw = _KCTX_W[t]
                self.kctx_w = new_kw
                if _NNUE_KB_W is not None:
                    kf = 320 | f
                    kt = 320 | t
                    r_f = 192 | rf
                    r_t = 192 | rt
                    nb += tb[kt] - tb[kf] + tb[r_t] - tb[r_f]
                    if _NNUE_IS_KB and new_kw != old_kw:
                        tw_new = _NNUE_KB_W[new_kw]
                        nw = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nw += tw_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nw += tw[kt] - tw[kf] + tw[r_t] - tw[r_f]
            else:
                new_kb = _KCTX_B[t]
                self.kctx_b = new_kb
                if _NNUE_KB_W is not None:
                    kf = 704 | f
                    kt = 704 | t
                    r_f = 576 | rf
                    r_t = 576 | rt
                    nw += tw[kt] - tw[kf] + tw[r_t] - tw[r_f]
                    if _NNUE_IS_KB and new_kb != old_kb:
                        tb_new = _NNUE_KB_B[new_kb]
                        nb = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nb += tb_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nb += tb[kt] - tb[kf] + tb[r_t] - tb[r_f]
            self.halfmove = old_hm + 1
        else:
            # Promotions (8..11 quiet, 12..15 capture)
            promo = ((fl & 3) + 1) + (6 if us else 0)
            bb[p] ^= f_bit
            bb[promo] |= t_bit
            occ[us] ^= f_bit | t_bit
            b[f] = -1
            b[t] = promo
            z ^= _ZOB_PIECE[p][f] ^ _ZOB_PIECE[promo][t]
            ph ^= _ZOB_PIECE[p][f]
            if _TRACK_PSQT:
                psqt += _PSQT_VAL[promo][t] - _PSQT_VAL[p][f]
            phase += _PHASE_INC[promo]
            if _NNUE_KB_W is not None:
                idx_f = (p << 6) | f
                idx_pt = (promo << 6) | t
                nw += tw[idx_pt] - tw[idx_f]
                nb += tb[idx_pt] - tb[idx_f]
            if fl & 4:
                bb[cap] ^= t_bit
                occ[them] ^= t_bit
                z ^= _ZOB_PIECE[cap][t]
                if _TRACK_PSQT:
                    psqt -= _PSQT_VAL[cap][t]
                phase -= _PHASE_INC[cap]
                if _NNUE_KB_W is not None:
                    idx_c = (cap << 6) | t
                    nw -= tw[idx_c]
                    nb -= tb[idx_c]
                if cap == 0 or cap == 6:
                    ph ^= _ZOB_PIECE[cap][t]
            self.halfmove = 0

        new_castling = old_castling & _CASTLE_MASK[f] & _CASTLE_MASK[t]
        if new_castling != old_castling:
            z ^= _ZOB_CASTLE[old_castling] ^ _ZOB_CASTLE[new_castling]

        self.occ_all = occ[0] | occ[1]
        self.side = them
        self.castling = new_castling
        self.ep = new_ep
        self.zobrist = z
        self.pawn_hash = ph
        if _TRACK_PSQT:
            self.psqt_score = psqt
        self.phase = phase
        self.nnue_w = nw
        self.nnue_b = nb
        return (
            cap, old_castling, old_ep, old_hm, old_z, old_ph,
            old_psqt, old_phase, old_nw, old_nb, old_kw, old_kb,
        )

    def unmake_move(
        self,
        mv: int,
        undo: tuple[int, int, int, int, int, int, int, int, int, int, int, int],
        _TRACK_PSQT: bool = _TRACK_PSQT,
    ) -> None:
        """Undo compact move ``mv`` using its returned undo tuple."""
        (
            cap, old_castling, old_ep, old_hm, old_z, old_ph,
            old_psqt, old_phase, old_nw, old_nb, old_kw, old_kb,
        ) = undo
        f = mv & 63
        t = (mv >> 6) & 63
        fl = mv >> 12

        them = self.side
        us = them ^ 1
        bb = self.bb
        occ = self.occ
        b = self.board
        f_bit = 1 << f
        t_bit = 1 << t

        if fl <= 1:  # FLAG_QUIET or FLAG_DOUBLE_PUSH
            p = b[t]
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            b[f] = p
            b[t] = -1
            if p == 5 or p == 11:
                self.king_sq[us] = f
        elif fl == 4:  # FLAG_CAPTURE
            p = b[t]
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] |= t_bit
            occ[them] |= t_bit
            b[f] = p
            b[t] = cap
            if p == 5 or p == 11:
                self.king_sq[us] = f
        elif fl == 5:  # FLAG_EP
            p = 0 if us == 0 else 6
            cap_sq = t - 8 if us == 0 else t + 8
            cap_bit = 1 << cap_sq
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] |= cap_bit
            occ[them] |= cap_bit
            b[f] = p
            b[t] = -1
            b[cap_sq] = cap
        elif fl == 2:  # FLAG_K_CASTLE
            if us == 0:
                p, rk, rf, rt = 5, 3, 7, 5
            else:
                p, rk, rf, rt = 11, 9, 63, 61
            k_ft = f_bit | t_bit
            r_ft = (1 << rf) | (1 << rt)
            bb[p] ^= k_ft
            bb[rk] ^= r_ft
            occ[us] ^= k_ft | r_ft
            b[f] = p
            b[t] = -1
            b[rf] = rk
            b[rt] = -1
            self.king_sq[us] = f
        elif fl == 3:  # FLAG_Q_CASTLE
            if us == 0:
                p, rk, rf, rt = 5, 3, 0, 3
            else:
                p, rk, rf, rt = 11, 9, 56, 59
            k_ft = f_bit | t_bit
            r_ft = (1 << rf) | (1 << rt)
            bb[p] ^= k_ft
            bb[rk] ^= r_ft
            occ[us] ^= k_ft | r_ft
            b[f] = p
            b[t] = -1
            b[rf] = rk
            b[rt] = -1
            self.king_sq[us] = f
        else:
            p = 0 if us == 0 else 6
            promo = b[t]
            bb[promo] ^= t_bit
            bb[p] |= f_bit
            occ[us] ^= f_bit | t_bit
            b[f] = p
            if fl & 4:
                bb[cap] |= t_bit
                occ[them] |= t_bit
                b[t] = cap
            else:
                b[t] = -1

        self.occ_all = occ[0] | occ[1]
        self.side = us
        self.castling = old_castling
        self.ep = old_ep
        self.halfmove = old_hm
        self.zobrist = old_z
        self.pawn_hash = old_ph
        if _TRACK_PSQT:
            self.psqt_score = old_psqt
        self.phase = old_phase
        self.nnue_w = old_nw
        self.nnue_b = old_nb
        self.kctx_w = old_kw
        self.kctx_b = old_kb
        self.history_hashes.pop()

    def make_move_q(
        self,
        mv: int,
        _ZOB_SIDE: int = ZOB_SIDE,
        _ZOB_EP=ZOB_EP,
        _ZOB_PIECE=ZOB_PIECE,
        _ZOB_CASTLE=ZOB_CASTLE,
        _PSQT_VAL=PSQT_VAL,
        _PHASE_INC=PHASE_INC,
        _CASTLE_MASK=CASTLE_MASK,
        _NNUE_KB_W=_NNUE_KB_W,
        _NNUE_KB_B=_NNUE_KB_B,
        _NNUE_B1: int = _NNUE_B1,
        _NNUE_IS_KB: bool = _NNUE_IS_KB,
        _KCTX_W=_KING_KCTX_W,
        _KCTX_B=_KING_KCTX_B,
        _TRACK_PSQT: bool = _TRACK_PSQT,
    ) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
        """Slim make_move for QSearch captures & promotions (skips history_hashes/quiet/castling)."""
        f = mv & 63
        t = (mv >> 6) & 63
        fl = mv >> 12

        us = self.side
        them = us ^ 1
        bb = self.bb
        occ = self.occ
        b = self.board

        old_castling = self.castling
        old_ep = self.ep
        old_hm = self.halfmove
        old_z = self.zobrist
        old_ph = self.pawn_hash
        if _TRACK_PSQT:
            old_psqt = self.psqt_score
            psqt = old_psqt
        else:
            old_psqt = 0
            psqt = 0
        old_phase = self.phase
        old_nw = self.nnue_w
        old_nb = self.nnue_b
        old_kw = self.kctx_w
        old_kb = self.kctx_b

        p = b[f]
        cap = b[t]
        f_bit = 1 << f
        t_bit = 1 << t

        z = old_z ^ _ZOB_SIDE
        if old_ep != -1:
            z ^= _ZOB_EP[old_ep]
        ph = old_ph
        phase = old_phase
        nw = old_nw
        nb = old_nb
        if _NNUE_KB_W is not None:
            tw = _NNUE_KB_W[old_kw]
            tb = _NNUE_KB_B[old_kb]

        if fl == 4:  # FLAG_CAPTURE (most common qsearch path)
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] ^= t_bit
            occ[them] ^= t_bit
            b[f] = -1
            b[t] = p
            zp_p = _ZOB_PIECE[p]
            zp_c = _ZOB_PIECE[cap]
            z ^= zp_p[f] ^ zp_p[t] ^ zp_c[t]
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f] - _PSQT_VAL[cap][t]
            phase -= _PHASE_INC[cap]
            if p == 0 or p == 6:
                ph ^= zp_p[f] ^ zp_p[t]
                if _NNUE_KB_W is not None:
                    p64 = p << 6
                    idx_f = p64 | f
                    idx_t = p64 | t
                    idx_c = (cap << 6) | t
                    nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                    nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            elif p == 5:
                self.king_sq[0] = t
                new_kw = _KCTX_W[t]
                self.kctx_w = new_kw
                if _NNUE_KB_W is not None:
                    idx_f = 320 | f
                    idx_t = 320 | t
                    idx_c = (cap << 6) | t
                    nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
                    if _NNUE_IS_KB and new_kw != old_kw:
                        tw_new = _NNUE_KB_W[new_kw]
                        nw = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nw += tw_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
            elif p == 11:
                self.king_sq[1] = t
                new_kb = _KCTX_B[t]
                self.kctx_b = new_kb
                if _NNUE_KB_W is not None:
                    idx_f = 704 | f
                    idx_t = 704 | t
                    idx_c = (cap << 6) | t
                    nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                    if _NNUE_IS_KB and new_kb != old_kb:
                        tb_new = _NNUE_KB_B[new_kb]
                        nb = _NNUE_B1
                        m = occ[0] | occ[1]
                        while m:
                            lsb = m & -m
                            sq = lsb.bit_length() - 1
                            nb += tb_new[(b[sq] << 6) | sq]
                            m ^= lsb
                    else:
                        nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            elif _NNUE_KB_W is not None:
                p64 = p << 6
                idx_f = p64 | f
                idx_t = p64 | t
                idx_c = (cap << 6) | t
                nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
            if cap == 0 or cap == 6:
                ph ^= zp_c[t]
        elif fl == 5:  # FLAG_EP
            cap_sq = t - 8 if us == 0 else t + 8
            cap = 6 if us == 0 else 0
            cap_bit = 1 << cap_sq
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] ^= cap_bit
            occ[them] ^= cap_bit
            b[f] = -1
            b[t] = p
            b[cap_sq] = -1
            zp_p = _ZOB_PIECE[p]
            zp = zp_p[f] ^ zp_p[t] ^ _ZOB_PIECE[cap][cap_sq]
            z ^= zp
            ph ^= zp
            if _TRACK_PSQT:
                ps_p = _PSQT_VAL[p]
                psqt += ps_p[t] - ps_p[f] - _PSQT_VAL[cap][cap_sq]
            if _NNUE_KB_W is not None:
                p64 = p << 6
                idx_f = p64 | f
                idx_t = p64 | t
                idx_c = (cap << 6) | cap_sq
                nw += tw[idx_t] - tw[idx_f] - tw[idx_c]
                nb += tb[idx_t] - tb[idx_f] - tb[idx_c]
        else:
            # Promotions (8..11 quiet, 12..15 capture)
            promo = ((fl & 3) + 1) + (6 if us else 0)
            bb[p] ^= f_bit
            bb[promo] |= t_bit
            occ[us] ^= f_bit | t_bit
            b[f] = -1
            b[t] = promo
            z ^= _ZOB_PIECE[p][f] ^ _ZOB_PIECE[promo][t]
            ph ^= _ZOB_PIECE[p][f]
            if _TRACK_PSQT:
                psqt += _PSQT_VAL[promo][t] - _PSQT_VAL[p][f]
            phase += _PHASE_INC[promo]
            if _NNUE_KB_W is not None:
                idx_f = (p << 6) | f
                idx_pt = (promo << 6) | t
                nw += tw[idx_pt] - tw[idx_f]
                nb += tb[idx_pt] - tb[idx_f]
            if fl & 4:
                bb[cap] ^= t_bit
                occ[them] ^= t_bit
                z ^= _ZOB_PIECE[cap][t]
                if _TRACK_PSQT:
                    psqt -= _PSQT_VAL[cap][t]
                phase -= _PHASE_INC[cap]
                if _NNUE_KB_W is not None:
                    idx_c = (cap << 6) | t
                    nw -= tw[idx_c]
                    nb -= tb[idx_c]
                if cap == 0 or cap == 6:
                    ph ^= _ZOB_PIECE[cap][t]

        if old_castling:
            new_castling = old_castling & _CASTLE_MASK[f] & _CASTLE_MASK[t]
            if new_castling != old_castling:
                z ^= _ZOB_CASTLE[old_castling] ^ _ZOB_CASTLE[new_castling]
                self.castling = new_castling

        self.occ_all = occ[0] | occ[1]
        self.side = them
        self.ep = -1
        self.halfmove = 0
        self.zobrist = z
        self.pawn_hash = ph
        if _TRACK_PSQT:
            self.psqt_score = psqt
        self.phase = phase
        self.nnue_w = nw
        self.nnue_b = nb
        return (
            cap, old_castling, old_ep, old_hm, old_z, old_ph,
            old_psqt, old_phase, old_nw, old_nb, old_kw, old_kb,
        )

    def unmake_move_q(
        self,
        mv: int,
        undo: tuple[int, int, int, int, int, int, int, int, int, int, int, int],
        _TRACK_PSQT: bool = _TRACK_PSQT,
    ) -> None:
        """Undo a QSearch capture/promotion made with ``make_move_q``."""
        (
            cap, old_castling, old_ep, old_hm, old_z, old_ph,
            old_psqt, old_phase, old_nw, old_nb, old_kw, old_kb,
        ) = undo
        f = mv & 63
        t = (mv >> 6) & 63
        fl = mv >> 12

        them = self.side
        us = them ^ 1
        bb = self.bb
        occ = self.occ
        b = self.board
        f_bit = 1 << f
        t_bit = 1 << t

        if fl == 4:  # FLAG_CAPTURE
            p = b[t]
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] |= t_bit
            occ[them] |= t_bit
            b[f] = p
            b[t] = cap
            if p == 5 or p == 11:
                self.king_sq[us] = f
        elif fl == 5:  # FLAG_EP
            p = 0 if us == 0 else 6
            cap_sq = t - 8 if us == 0 else t + 8
            cap_bit = 1 << cap_sq
            ft_bit = f_bit | t_bit
            bb[p] ^= ft_bit
            occ[us] ^= ft_bit
            bb[cap] |= cap_bit
            occ[them] |= cap_bit
            b[f] = p
            b[t] = -1
            b[cap_sq] = cap
        else:
            p = 0 if us == 0 else 6
            promo = b[t]
            bb[promo] ^= t_bit
            bb[p] |= f_bit
            occ[us] ^= f_bit | t_bit
            b[f] = p
            if fl & 4:
                bb[cap] |= t_bit
                occ[them] |= t_bit
                b[t] = cap
            else:
                b[t] = -1

        self.occ_all = occ[0] | occ[1]
        self.side = us
        self.castling = old_castling
        self.ep = old_ep
        self.halfmove = old_hm
        self.zobrist = old_z
        self.pawn_hash = old_ph
        if _TRACK_PSQT:
            self.psqt_score = old_psqt
        self.phase = old_phase
        self.nnue_w = old_nw
        self.nnue_b = old_nb
        self.kctx_w = old_kw
        self.kctx_b = old_kb

    def make_null_move(
        self,
        _ZOB_SIDE: int = ZOB_SIDE,
        _ZOB_EP=ZOB_EP,
    ) -> tuple[int, int, int]:
        old_ep = self.ep
        old_hm = self.halfmove
        old_z = self.zobrist
        z = old_z ^ _ZOB_SIDE
        if old_ep != -1:
            z ^= _ZOB_EP[old_ep]
        self.side ^= 1
        self.ep = -1
        self.halfmove = 0
        self.zobrist = z
        return (old_ep, old_hm, old_z)

    def unmake_null_move(self, undo: tuple[int, int, int]) -> None:
        old_ep, old_hm, old_z = undo
        self.side ^= 1
        self.ep = old_ep
        self.halfmove = old_hm
        self.zobrist = old_z

    def gen_moves(
        self,
        _MASK64: int = MASK64,
        _NOT_A: int = NOT_A_FILE,
        _NOT_H: int = NOT_H_FILE,
        _RANK_1: int = RANK_1,
        _RANK_3: int = RANK_3,
        _RANK_6: int = RANK_6,
        _RANK_8: int = RANK_8,
        _NOT_R1: int = NOT_RANK_1,
        _NOT_R8: int = NOT_RANK_8,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _KING_ATT=KING_ATT,
        _SH6=_BIT_SH6,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
        _F_DBL: int = _F_DOUBLE,
        _F_KC: int = _F_KCASTLE,
        _F_QC: int = _F_QCASTLE,
        _F_C: int = _F_CAP,
        _F_E: int = _F_EP,
        _F_Q: int = _F_PQ,
        _F_R: int = _F_PR,
        _F_B: int = _F_PB,
        _F_N: int = _F_PN,
        _F_CQ: int = _F_CPQ,
        _F_CR: int = _F_CPR,
        _F_CB: int = _F_CPB,
        _F_CN: int = _F_CPN,
    ) -> list[int]:
        """Generate all pseudo-legal moves (castling squares pre-verified)."""
        moves: list[int] = []
        append = moves.append
        us = self.side
        them = us ^ 1
        bb = self.bb
        occ_us = self.occ[us]
        occ_them = self.occ[them] & (~bb[11 if them else 5])
        occ_all = self.occ_all
        empty = (~occ_all) & _MASK64
        not_us = (~(occ_us | bb[11 if them else 5])) & _MASK64
        ep = self.ep

        # 1. Pawns
        if us == 0:
            wp = bb[0]
            p1 = (wp << 8) & empty
            q1 = p1 & _NOT_R8
            while q1:
                lsb = q1 & -q1
                t = lsb.bit_length() - 1
                append((t - 8) | (t << 6))
                q1 ^= lsb
            pr1 = p1 & _RANK_8
            while pr1:
                lsb = pr1 & -pr1
                t = lsb.bit_length() - 1
                base = (t - 8) | (t << 6)
                append(base | _F_Q)
                append(base | _F_R)
                append(base | _F_B)
                append(base | _F_N)
                pr1 ^= lsb
            p2 = ((p1 & _RANK_3) << 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t - 16) | (t << 6) | _F_DBL)
                p2 ^= lsb
            cl = ((wp & _NOT_A) << 7) & occ_them
            cl_q = cl & _NOT_R8
            while cl_q:
                lsb = cl_q & -cl_q
                t = lsb.bit_length() - 1
                append((t - 7) | (t << 6) | _F_C)
                cl_q ^= lsb
            cl_p = cl & _RANK_8
            while cl_p:
                lsb = cl_p & -cl_p
                t = lsb.bit_length() - 1
                base = (t - 7) | (t << 6)
                append(base | _F_CQ)
                append(base | _F_CR)
                append(base | _F_CB)
                append(base | _F_CN)
                cl_p ^= lsb
            cr = ((wp & _NOT_H) << 9) & occ_them
            cr_q = cr & _NOT_R8
            while cr_q:
                lsb = cr_q & -cr_q
                t = lsb.bit_length() - 1
                append((t - 9) | (t << 6) | _F_C)
                cr_q ^= lsb
            cr_p = cr & _RANK_8
            while cr_p:
                lsb = cr_p & -cr_p
                t = lsb.bit_length() - 1
                base = (t - 9) | (t << 6)
                append(base | _F_CQ)
                append(base | _F_CR)
                append(base | _F_CB)
                append(base | _F_CN)
                cr_p ^= lsb
            if ep != -1:
                epa = _PAWN_ATT[1][ep] & wp
                while epa:
                    lsb = epa & -epa
                    f = lsb.bit_length() - 1
                    append(f | (ep << 6) | _F_E)
                    epa ^= lsb
            off = 0
        else:
            bp = bb[6]
            p1 = (bp >> 8) & empty
            q1 = p1 & _NOT_R1
            while q1:
                lsb = q1 & -q1
                t = lsb.bit_length() - 1
                append((t + 8) | (t << 6))
                q1 ^= lsb
            pr1 = p1 & _RANK_1
            while pr1:
                lsb = pr1 & -pr1
                t = lsb.bit_length() - 1
                base = (t + 8) | (t << 6)
                append(base | _F_Q)
                append(base | _F_R)
                append(base | _F_B)
                append(base | _F_N)
                pr1 ^= lsb
            p2 = ((p1 & _RANK_6) >> 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t + 16) | (t << 6) | _F_DBL)
                p2 ^= lsb
            cl = ((bp & _NOT_A) >> 9) & occ_them
            cl_q = cl & _NOT_R1
            while cl_q:
                lsb = cl_q & -cl_q
                t = lsb.bit_length() - 1
                append((t + 9) | (t << 6) | _F_C)
                cl_q ^= lsb
            cl_p = cl & _RANK_1
            while cl_p:
                lsb = cl_p & -cl_p
                t = lsb.bit_length() - 1
                base = (t + 9) | (t << 6)
                append(base | _F_CQ)
                append(base | _F_CR)
                append(base | _F_CB)
                append(base | _F_CN)
                cl_p ^= lsb
            cr = ((bp & _NOT_H) >> 7) & occ_them
            cr_q = cr & _NOT_R1
            while cr_q:
                lsb = cr_q & -cr_q
                t = lsb.bit_length() - 1
                append((t + 7) | (t << 6) | _F_C)
                cr_q ^= lsb
            cr_p = cr & _RANK_1
            while cr_p:
                lsb = cr_p & -cr_p
                t = lsb.bit_length() - 1
                base = (t + 7) | (t << 6)
                append(base | _F_CQ)
                append(base | _F_CR)
                append(base | _F_CB)
                append(base | _F_CN)
                cr_p ^= lsb
            if ep != -1:
                epa = _PAWN_ATT[0][ep] & bp
                while epa:
                    lsb = epa & -epa
                    f = lsb.bit_length() - 1
                    append(f | (ep << 6) | _F_E)
                    epa ^= lsb
            off = 6

        # 2. Knights
        knights = bb[off + 1]
        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            att = _KNIGHT_ATT[f] & not_us
            caps = att & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            quiets = att & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            knights ^= lsb

        # 3. Bishops
        bishops = bb[off + 2]
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            bm, bmg, bs, bi, bt = _BE[f]
            att = bt[(((occ_all & bm) * bmg) >> bs) & bi] & not_us
            caps = att & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            quiets = att & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            bishops ^= lsb

        # 4. Rooks
        rooks = bb[off + 3]
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            rm, rmg, rs, ri, rt = _RE[f]
            att = rt[(((occ_all & rm) * rmg) >> rs) & ri] & not_us
            caps = att & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            quiets = att & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            rooks ^= lsb

        # 5. Queens
        queens = bb[off + 4]
        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            bm, bmg, bs, bi, bt = _BE[f]
            rm, rmg, rs, ri, rt = _RE[f]
            att = (bt[(((occ_all & bm) * bmg) >> bs) & bi] | rt[(((occ_all & rm) * rmg) >> rs) & ri]) & not_us
            caps = att & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            quiets = att & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            queens ^= lsb

        # 6. King + Castling
        ksq = self.king_sq[us]
        att = _KING_ATT[ksq] & not_us
        caps = att & occ_them
        if caps:
            fc = ksq | _F_C
            while caps:
                c_lsb = caps & -caps
                append(fc | _SH6[c_lsb])
                caps ^= c_lsb
        quiets = att & empty
        while quiets:
            q_lsb = quiets & -quiets
            append(ksq | _SH6[q_lsb])
            quiets ^= q_lsb

        castling = self.castling
        if us == 0:
            if castling & 3:
                is_att = self.is_attacked
                if not is_att(4, 1):
                    if (
                        (castling & 1)
                        and (occ_all & 0x60) == 0
                        and not is_att(5, 1)
                        and not is_att(6, 1)
                    ):
                        append(4 | (6 << 6) | _F_KC)
                    if (
                        (castling & 2)
                        and (occ_all & 0x0E) == 0
                        and not is_att(3, 1)
                        and not is_att(2, 1)
                    ):
                        append(4 | (2 << 6) | _F_QC)
        else:
            if castling & 12:
                is_att = self.is_attacked
                if not is_att(60, 0):
                    if (
                        (castling & 4)
                        and (occ_all & 0x6000000000000000) == 0
                        and not is_att(61, 0)
                        and not is_att(62, 0)
                    ):
                        append(60 | (62 << 6) | _F_KC)
                    if (
                        (castling & 8)
                        and (occ_all & 0x0E00000000000000) == 0
                        and not is_att(59, 0)
                        and not is_att(58, 0)
                    ):
                        append(60 | (58 << 6) | _F_QC)

        return moves

    def gen_captures(
        self,
        target_mask: int = -1,
        _MASK64: int = MASK64,
        _NOT_A: int = NOT_A_FILE,
        _NOT_H: int = NOT_H_FILE,
        _RANK_1: int = RANK_1,
        _RANK_2: int = RANK_2,
        _RANK_7: int = RANK_7,
        _RANK_8: int = RANK_8,
        _NOT_R1: int = NOT_RANK_1,
        _NOT_R8: int = NOT_RANK_8,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _KING_ATT=KING_ATT,
        _B_RAYS=BISHOP_RAYS,
        _R_RAYS=ROOK_RAYS,
        _SH6=_BIT_SH6,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
        _F_C: int = _F_CAP,
        _F_E: int = _F_EP,
        _F_Q: int = _F_PQ,
        _F_CQ: int = _F_CPQ,
    ) -> list[int]:
        """Generate pseudo-legal captures (optionally filtered by ``target_mask``) and Queen promotions."""
        moves: list[int] = []
        append = moves.append
        us = self.side
        them = us ^ 1
        bb = self.bb
        occ_them_all = self.occ[them] & (~bb[11 if them else 5])
        occ_them = occ_them_all if target_mask == -1 else (occ_them_all & target_mask)
        occ_all = self.occ_all
        ep = self.ep

        if us == 0:
            wp = bb[0]
            if wp & _RANK_7:
                pr1 = ((wp & _RANK_7) << 8) & ((~occ_all) & _MASK64)
                while pr1:
                    lsb = pr1 & -pr1
                    t = lsb.bit_length() - 1
                    append((t - 8) | (t << 6) | _F_Q)
                    pr1 ^= lsb
                pawn_targets = occ_them | (occ_them_all & _RANK_8)
            else:
                pawn_targets = occ_them
            if pawn_targets:
                cl = ((wp & _NOT_A) << 7) & pawn_targets
                if cl:
                    cl_q = cl & _NOT_R8
                    while cl_q:
                        lsb = cl_q & -cl_q
                        t = lsb.bit_length() - 1
                        append((t - 7) | (t << 6) | _F_C)
                        cl_q ^= lsb
                    cl_p = cl & _RANK_8
                    while cl_p:
                        lsb = cl_p & -cl_p
                        t = lsb.bit_length() - 1
                        append((t - 7) | (t << 6) | _F_CQ)
                        cl_p ^= lsb
                cr = ((wp & _NOT_H) << 9) & pawn_targets
                if cr:
                    cr_q = cr & _NOT_R8
                    while cr_q:
                        lsb = cr_q & -cr_q
                        t = lsb.bit_length() - 1
                        append((t - 9) | (t << 6) | _F_C)
                        cr_q ^= lsb
                    cr_p = cr & _RANK_8
                    while cr_p:
                        lsb = cr_p & -cr_p
                        t = lsb.bit_length() - 1
                        append((t - 9) | (t << 6) | _F_CQ)
                        cr_p ^= lsb
            if ep != -1 and (target_mask == -1 or (target_mask & (1 << (ep - 8)))):
                epa = _PAWN_ATT[1][ep] & wp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | _F_E)
                    epa ^= lsb
            off = 0
        else:
            bp = bb[6]
            if bp & _RANK_2:
                pr1 = ((bp & _RANK_2) >> 8) & ((~occ_all) & _MASK64)
                while pr1:
                    lsb = pr1 & -pr1
                    t = lsb.bit_length() - 1
                    append((t + 8) | (t << 6) | _F_Q)
                    pr1 ^= lsb
                pawn_targets = occ_them | (occ_them_all & _RANK_1)
            else:
                pawn_targets = occ_them
            if pawn_targets:
                cl = ((bp & _NOT_A) >> 9) & pawn_targets
                if cl:
                    cl_q = cl & _NOT_R1
                    while cl_q:
                        lsb = cl_q & -cl_q
                        t = lsb.bit_length() - 1
                        append((t + 9) | (t << 6) | _F_C)
                        cl_q ^= lsb
                    cl_p = cl & _RANK_1
                    while cl_p:
                        lsb = cl_p & -cl_p
                        t = lsb.bit_length() - 1
                        append((t + 9) | (t << 6) | _F_CQ)
                        cl_p ^= lsb
                cr = ((bp & _NOT_H) >> 7) & pawn_targets
                if cr:
                    cr_q = cr & _NOT_R1
                    while cr_q:
                        lsb = cr_q & -cr_q
                        t = lsb.bit_length() - 1
                        append((t + 7) | (t << 6) | _F_C)
                        cr_q ^= lsb
                    cr_p = cr & _RANK_1
                    while cr_p:
                        lsb = cr_p & -cr_p
                        t = lsb.bit_length() - 1
                        append((t + 7) | (t << 6) | _F_CQ)
                        cr_p ^= lsb
            if ep != -1 and (target_mask == -1 or (target_mask & (1 << (ep + 8)))):
                epa = _PAWN_ATT[0][ep] & bp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | _F_E)
                    epa ^= lsb
            off = 6

        if not occ_them:
            return moves

        knights = bb[off + 1]
        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            caps = _KNIGHT_ATT[f] & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            knights ^= lsb

        bishops = bb[off + 2]
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            if _B_RAYS[f] & occ_them:
                bm, bmg, bs, bi, bt = _BE[f]
                caps = bt[(((occ_all & bm) * bmg) >> bs) & bi] & occ_them
                if caps:
                    fc = f | _F_C
                    while caps:
                        c_lsb = caps & -caps
                        append(fc | _SH6[c_lsb])
                        caps ^= c_lsb
            bishops ^= lsb

        rooks = bb[off + 3]
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            if _R_RAYS[f] & occ_them:
                rm, rmg, rs, ri, rt = _RE[f]
                caps = rt[(((occ_all & rm) * rmg) >> rs) & ri] & occ_them
                if caps:
                    fc = f | _F_C
                    while caps:
                        c_lsb = caps & -caps
                        append(fc | _SH6[c_lsb])
                        caps ^= c_lsb
            rooks ^= lsb

        queens = bb[off + 4]
        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            att = 0
            if _B_RAYS[f] & occ_them:
                bm, bmg, bs, bi, bt = _BE[f]
                att |= bt[(((occ_all & bm) * bmg) >> bs) & bi]
            if _R_RAYS[f] & occ_them:
                rm, rmg, rs, ri, rt = _RE[f]
                att |= rt[(((occ_all & rm) * rmg) >> rs) & ri]
            caps = att & occ_them
            if caps:
                fc = f | _F_C
                while caps:
                    c_lsb = caps & -caps
                    append(fc | _SH6[c_lsb])
                    caps ^= c_lsb
            queens ^= lsb

        ksq = self.king_sq[us]
        caps = _KING_ATT[ksq] & occ_them
        if caps:
            fc = ksq | _F_C
            while caps:
                c_lsb = caps & -caps
                append(fc | _SH6[c_lsb])
                caps ^= c_lsb

        return moves

    def gen_quiets(
        self,
        _MASK64: int = MASK64,
        _NOT_A: int = NOT_A_FILE,
        _NOT_H: int = NOT_H_FILE,
        _RANK_1: int = RANK_1,
        _RANK_3: int = RANK_3,
        _RANK_6: int = RANK_6,
        _RANK_8: int = RANK_8,
        _NOT_R1: int = NOT_RANK_1,
        _NOT_R8: int = NOT_RANK_8,
        _KNIGHT_ATT=KNIGHT_ATT,
        _KING_ATT=KING_ATT,
        _SH6=_BIT_SH6,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
        _F_DBL: int = _F_DOUBLE,
        _F_KC: int = _F_KCASTLE,
        _F_QC: int = _F_QCASTLE,
        _F_R: int = _F_PR,
        _F_B: int = _F_PB,
        _F_N: int = _F_PN,
        _F_CR: int = _F_CPR,
        _F_CB: int = _F_CPB,
        _F_CN: int = _F_CPN,
    ) -> list[int]:
        """Generate pseudo-legal quiet moves, castling, and underpromotions (complement of gen_captures)."""
        moves: list[int] = []
        append = moves.append
        us = self.side
        them = us ^ 1
        bb = self.bb
        occ_them = self.occ[them] & (~bb[11 if them else 5])
        occ_all = self.occ_all
        empty = (~occ_all) & _MASK64

        if us == 0:
            wp = bb[0]
            p1 = (wp << 8) & empty
            q1 = p1 & _NOT_R8
            while q1:
                lsb = q1 & -q1
                t = lsb.bit_length() - 1
                append((t - 8) | (t << 6))
                q1 ^= lsb
            pr1 = p1 & _RANK_8
            while pr1:
                lsb = pr1 & -pr1
                t = lsb.bit_length() - 1
                base = (t - 8) | (t << 6)
                append(base | _F_R)
                append(base | _F_B)
                append(base | _F_N)
                pr1 ^= lsb
            p2 = ((p1 & _RANK_3) << 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t - 16) | (t << 6) | _F_DBL)
                p2 ^= lsb
            if wp & 0x00FF000000000000:
                cl_p = ((wp & _NOT_A) << 7) & occ_them & _RANK_8
                while cl_p:
                    lsb = cl_p & -cl_p
                    t = lsb.bit_length() - 1
                    base = (t - 7) | (t << 6)
                    append(base | _F_CR)
                    append(base | _F_CB)
                    append(base | _F_CN)
                    cl_p ^= lsb
                cr_p = ((wp & _NOT_H) << 9) & occ_them & _RANK_8
                while cr_p:
                    lsb = cr_p & -cr_p
                    t = lsb.bit_length() - 1
                    base = (t - 9) | (t << 6)
                    append(base | _F_CR)
                    append(base | _F_CB)
                    append(base | _F_CN)
                    cr_p ^= lsb
            off = 0
        else:
            bp = bb[6]
            p1 = (bp >> 8) & empty
            q1 = p1 & _NOT_R1
            while q1:
                lsb = q1 & -q1
                t = lsb.bit_length() - 1
                append((t + 8) | (t << 6))
                q1 ^= lsb
            pr1 = p1 & _RANK_1
            while pr1:
                lsb = pr1 & -pr1
                t = lsb.bit_length() - 1
                base = (t + 8) | (t << 6)
                append(base | _F_R)
                append(base | _F_B)
                append(base | _F_N)
                pr1 ^= lsb
            p2 = ((p1 & _RANK_6) >> 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t + 16) | (t << 6) | _F_DBL)
                p2 ^= lsb
            if bp & 0x000000000000FF00:
                cl_p = ((bp & _NOT_A) >> 9) & occ_them & _RANK_1
                while cl_p:
                    lsb = cl_p & -cl_p
                    t = lsb.bit_length() - 1
                    base = (t + 9) | (t << 6)
                    append(base | _F_CR)
                    append(base | _F_CB)
                    append(base | _F_CN)
                    cl_p ^= lsb
                cr_p = ((bp & _NOT_H) >> 7) & occ_them & _RANK_1
                while cr_p:
                    lsb = cr_p & -cr_p
                    t = lsb.bit_length() - 1
                    base = (t + 7) | (t << 6)
                    append(base | _F_CR)
                    append(base | _F_CB)
                    append(base | _F_CN)
                    cr_p ^= lsb
            off = 6

        knights = bb[off + 1]
        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            quiets = _KNIGHT_ATT[f] & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            knights ^= lsb

        bishops = bb[off + 2]
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            bm, bmg, bs, bi, bt = _BE[f]
            quiets = bt[(((occ_all & bm) * bmg) >> bs) & bi] & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            bishops ^= lsb

        rooks = bb[off + 3]
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            rm, rmg, rs, ri, rt = _RE[f]
            quiets = rt[(((occ_all & rm) * rmg) >> rs) & ri] & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            rooks ^= lsb

        queens = bb[off + 4]
        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            bm, bmg, bs, bi, bt = _BE[f]
            rm, rmg, rs, ri, rt = _RE[f]
            quiets = (bt[(((occ_all & bm) * bmg) >> bs) & bi] | rt[(((occ_all & rm) * rmg) >> rs) & ri]) & empty
            while quiets:
                q_lsb = quiets & -quiets
                append(f | _SH6[q_lsb])
                quiets ^= q_lsb
            queens ^= lsb

        ksq = self.king_sq[us]
        quiets = _KING_ATT[ksq] & empty
        while quiets:
            q_lsb = quiets & -quiets
            append(ksq | _SH6[q_lsb])
            quiets ^= q_lsb

        castling = self.castling
        if us == 0:
            if castling & 3:
                is_att = self.is_attacked
                if not is_att(4, 1):
                    if (
                        (castling & 1)
                        and (occ_all & 0x60) == 0
                        and not is_att(5, 1)
                        and not is_att(6, 1)
                    ):
                        append(4 | (6 << 6) | _F_KC)
                    if (
                        (castling & 2)
                        and (occ_all & 0x0E) == 0
                        and not is_att(3, 1)
                        and not is_att(2, 1)
                    ):
                        append(4 | (2 << 6) | _F_QC)
        else:
            if castling & 12:
                is_att = self.is_attacked
                if not is_att(60, 0):
                    if (
                        (castling & 4)
                        and (occ_all & 0x6000000000000000) == 0
                        and not is_att(61, 0)
                        and not is_att(62, 0)
                    ):
                        append(60 | (62 << 6) | _F_KC)
                    if (
                        (castling & 8)
                        and (occ_all & 0x0E00000000000000) == 0
                        and not is_att(59, 0)
                        and not is_att(58, 0)
                    ):
                        append(60 | (58 << 6) | _F_QC)

        return moves

    def has_legal_move(self) -> bool:
        """Return True as soon as any legal move exists (fast checkmate test)."""
        us = self.side
        them = us ^ 1
        for mv in self.gen_moves():
            undo = self.make_move(mv)
            ok = not self.is_attacked(self.king_sq[us], them)
            self.unmake_move(mv, undo)
            if ok:
                return True
        return False

    def gen_legal_moves(self) -> list[int]:
        """Return strictly legal moves."""
        legal: list[int] = []
        us = self.side
        them = us ^ 1
        for mv in self.gen_moves():
            undo = self.make_move(mv)
            if not self.is_attacked(self.king_sq[us], them):
                legal.append(mv)
            self.unmake_move(mv, undo)
        return legal


def perft(fb: FastBoard, depth: int) -> int:
    """Exact move-generation node count at ``depth`` plies."""
    if depth == 0:
        return 1
    us = fb.side
    them = us ^ 1
    moves = fb.gen_moves()
    if depth == 1:
        count = 0
        for mv in moves:
            undo = fb.make_move(mv)
            if not fb.is_attacked(fb.king_sq[us], them):
                count += 1
            fb.unmake_move(mv, undo)
        return count
    total = 0
    for mv in moves:
        undo = fb.make_move(mv)
        if not fb.is_attacked(fb.king_sq[us], them):
            total += perft(fb, depth - 1)
        fb.unmake_move(mv, undo)
    return total


# ============================================================================
# Static Exchange Evaluation (SEE)
# ============================================================================

def see(
    fb: FastBoard,
    mv: int,
    _PT_OF=PT_OF,
    _SEE_VAL=SEE_VAL,
    _PAWN_ATT=PAWN_ATT,
    _KNIGHT_ATT=KNIGHT_ATT,
    _KING_ATT=KING_ATT,
    _B_RAYS=BISHOP_RAYS,
    _R_RAYS=ROOK_RAYS,
    _BE=BISHOP_ENTRY,
    _RE=ROOK_ENTRY,
) -> int:
    """Static Exchange Evaluation of move ``mv`` from side-to-move's perspective (cp)."""
    f = mv & 63
    t = (mv >> 6) & 63
    fl = mv >> 12

    b = fb.board
    bb = fb.bb
    attacker_p = b[f]
    if attacker_p == -1:
        return 0
    attacker_pt = _PT_OF[attacker_p]

    if fl == 5:
        val = 100
    else:
        cap_p = b[t]
        val = _SEE_VAL[_PT_OF[cap_p]] if cap_p != -1 else 0

    if fl & 8:
        promo_pt = (fl & 3) + 1
        val += _SEE_VAL[promo_pt] - 100
        attacker_pt = promo_pt

    occ = fb.occ_all ^ (1 << f)
    if fl == 5:
        cap_sq = t - 8 if fb.side == 0 else t + 8
        occ ^= 1 << cap_sq

    bishops_queens = bb[2] | bb[8] | bb[4] | bb[10]
    rooks_queens = bb[3] | bb[9] | bb[4] | bb[10]
    may_xray = bb[0] | bb[6] | bishops_queens | rooks_queens

    bm_t, bmg_t, bs_t, bi_t, bt_t = _BE[t]
    rm_t, rmg_t, rs_t, ri_t, rt_t = _RE[t]

    attackers = (
        (_PAWN_ATT[1][t] & bb[0])
        | (_PAWN_ATT[0][t] & bb[6])
        | (_KNIGHT_ATT[t] & (bb[1] | bb[7]))
        | (_KING_ATT[t] & (bb[5] | bb[11]))
    )
    if _B_RAYS[t] & bishops_queens:
        attackers |= bt_t[(((occ & bm_t) * bmg_t) >> bs_t) & bi_t] & bishops_queens
    if _R_RAYS[t] & rooks_queens:
        attackers |= rt_t[(((occ & rm_t) * rmg_t) >> rs_t) & ri_t] & rooks_queens
    attackers &= occ

    gain = [val]
    fb_occ = fb.occ
    side = fb.side ^ 1
    d = 1

    while True:
        side_att = attackers & fb_occ[side]
        if not side_att:
            break
        off = 6 if side else 0
        picked_bit = 0
        picked_pt = 5
        for pt in (0, 1, 2, 3, 4, 5):
            sub = side_att & bb[off + pt]
            if sub:
                picked_bit = sub & -sub
                picked_pt = pt
                break
        if picked_bit == 0:
            break

        gain.append(_SEE_VAL[attacker_pt] - gain[d - 1])
        d += 1
        attacker_pt = picked_pt
        occ ^= picked_bit
        if picked_bit & may_xray:
            attackers |= (
                (bt_t[(((occ & bm_t) * bmg_t) >> bs_t) & bi_t] & bishops_queens)
                | (rt_t[(((occ & rm_t) * rmg_t) >> rs_t) & ri_t] & rooks_queens)
            )
        attackers &= occ
        side ^= 1

    for i in range(d - 1, 0, -1):
        neg = -gain[i - 1]
        gain[i - 1] = -(neg if neg > gain[i] else gain[i])
    return gain[0]


def see_ge(
    fb: FastBoard,
    mv: int,
    threshold: int = 0,
    _PT_OF=PT_OF,
    _SEE_VAL=SEE_VAL,
    _PAWN_ATT=PAWN_ATT,
    _KNIGHT_ATT=KNIGHT_ATT,
    _KING_ATT=KING_ATT,
    _B_RAYS=BISHOP_RAYS,
    _R_RAYS=ROOK_RAYS,
    _BE=BISHOP_ENTRY,
    _RE=ROOK_ENTRY,
) -> bool:
    """Fast early-exit Static Exchange Evaluation: return True iff SEE(mv) >= threshold."""
    f = mv & 63
    t = (mv >> 6) & 63
    fl = mv >> 12

    b = fb.board
    attacker_p = b[f]
    if attacker_p == -1:
        return 0 >= threshold
    next_victim = _PT_OF[attacker_p]

    if fl == 5:
        val = 100
    else:
        cap_p = b[t]
        val = _SEE_VAL[_PT_OF[cap_p]] if cap_p != -1 else 0

    if fl & 8:
        promo_pt = (fl & 3) + 1
        val += _SEE_VAL[promo_pt] - 100
        next_victim = promo_pt

    balance = val - threshold
    if balance < 0:
        return False

    balance -= _SEE_VAL[next_victim]
    if balance >= 0:
        return True

    bb = fb.bb
    # O(1) fast reject: enemy pawn attacks target and opponent wins even if pawn is recaptured
    if balance <= -101 and (_PAWN_ATT[fb.side][t] & bb[6 if fb.side == 0 else 0]):
        return False

    occ = fb.occ_all ^ (1 << f)
    if fl == 5:
        cap_sq = t - 8 if fb.side == 0 else t + 8
        occ ^= 1 << cap_sq

    bishops_queens = bb[2] | bb[8] | bb[4] | bb[10]
    rooks_queens = bb[3] | bb[9] | bb[4] | bb[10]
    may_xray = bb[0] | bb[6] | bishops_queens | rooks_queens

    bm_t, bmg_t, bs_t, bi_t, bt_t = _BE[t]
    rm_t, rmg_t, rs_t, ri_t, rt_t = _RE[t]

    attackers = (
        (_PAWN_ATT[1][t] & bb[0])
        | (_PAWN_ATT[0][t] & bb[6])
        | (_KNIGHT_ATT[t] & (bb[1] | bb[7]))
        | (_KING_ATT[t] & (bb[5] | bb[11]))
    )
    if _B_RAYS[t] & bishops_queens:
        attackers |= bt_t[(((occ & bm_t) * bmg_t) >> bs_t) & bi_t] & bishops_queens
    if _R_RAYS[t] & rooks_queens:
        attackers |= rt_t[(((occ & rm_t) * rmg_t) >> rs_t) & ri_t] & rooks_queens
    attackers &= occ

    fb_occ = fb.occ
    side = fb.side ^ 1
    res = 1

    while True:
        side_att = attackers & fb_occ[side]
        if not side_att:
            break
        res ^= 1
        off = 6 if side else 0
        sub = side_att & bb[off]
        if sub:
            picked_bit = sub & -sub
            pt = 0
        else:
            sub = side_att & bb[off + 1]
            if sub:
                picked_bit = sub & -sub
                pt = 1
            else:
                sub = side_att & bb[off + 2]
                if sub:
                    picked_bit = sub & -sub
                    pt = 2
                else:
                    sub = side_att & bb[off + 3]
                    if sub:
                        picked_bit = sub & -sub
                        pt = 3
                    else:
                        sub = side_att & bb[off + 4]
                        if sub:
                            picked_bit = sub & -sub
                            pt = 4
                        else:
                            # King capture: invalid if opponent still attacks target
                            return (res ^ 1) != 0 if (attackers & fb_occ[side ^ 1]) else (res != 0)

        balance = -balance - 1 - _SEE_VAL[pt]
        if balance >= 0:
            break

        occ ^= picked_bit
        if picked_bit & may_xray:
            attackers |= (
                (bt_t[(((occ & bm_t) * bmg_t) >> bs_t) & bi_t] & bishops_queens)
                | (rt_t[(((occ & rm_t) * rmg_t) >> rs_t) & ri_t] & rooks_queens)
            )
        attackers &= occ
        side ^= 1

    return res != 0


# ============================================================================
# Grandmaster Classical Evaluation (PeSTO + Pawn Hash + Eval HT + Lazy Eval)
# ============================================================================

def _eval_pawns(
    wp: int,
    bp: int,
    pawn_hash: int,
    pht_key: list[int],
    pht_mg: list[int],
    pht_eg: list[int],
    pht_wp: list[int],
    pht_bp: list[int],
    _PHT_MASK: int = PAWN_HT_MASK,
    _W_AHEAD=W_AHEAD_FILE,
    _B_AHEAD=B_AHEAD_FILE,
    _ADJ_F=ADJ_FILES_MASK,
    _PAWN_ATT=PAWN_ATT,
    _PHALANX=PHALANX_MASK,
    _W_PASS=W_PASSED_MASK,
    _B_PASS=B_PASSED_MASK,
    _PASS_MG=PASSED_MG,
    _PASS_EG=PASSED_EG,
    _PASS_CMG=PASSED_CONN_MG,
    _PASS_CEG=PASSED_CONN_EG,
) -> tuple[int, int, int, int]:
    idx = pawn_hash & _PHT_MASK
    if pht_key[idx] == pawn_hash:
        return pht_mg[idx], pht_eg[idx], pht_wp[idx], pht_bp[idx]

    pmg = 0
    peg = 0
    w_passers = 0
    b_passers = 0
    pa1 = _PAWN_ATT[1]
    pa0 = _PAWN_ATT[0]

    m = wp
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        f = sq & 7
        r = sq >> 3
        ahead_w = _W_AHEAD[sq] & wp
        # Doubled
        if ahead_w:
            pmg -= 12
            peg -= 20
        # Isolated vs supported/phalanx
        if (_ADJ_F[f] & wp) == 0:
            pmg -= 15
            peg -= 15
        else:
            if (pa1[sq] & wp) or (_PHALANX[sq] & wp):
                pmg += 10
                peg += 10
        # Passed pawn (frontmost pawn on file only — no doubled-passer double counting)
        if ahead_w == 0 and (_W_PASS[sq] & bp) == 0:
            w_passers |= lsb
            pmg += _PASS_MG[r]
            peg += _PASS_EG[r]
            if (pa1[sq] & wp) or (_PHALANX[sq] & wp):
                pmg += _PASS_CMG[r]
                peg += _PASS_CEG[r]
        m ^= lsb

    m = bp
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        f = sq & 7
        r = 7 - (sq >> 3)
        ahead_b = _B_AHEAD[sq] & bp
        if ahead_b:
            pmg += 12
            peg += 20
        if (_ADJ_F[f] & bp) == 0:
            pmg += 15
            peg += 15
        else:
            if (pa0[sq] & bp) or (_PHALANX[sq] & bp):
                pmg -= 10
                peg -= 10
        if ahead_b == 0 and (_B_PASS[sq] & wp) == 0:
            b_passers |= lsb
            pmg -= _PASS_MG[r]
            peg -= _PASS_EG[r]
            if (pa0[sq] & bp) or (_PHALANX[sq] & bp):
                pmg -= _PASS_CMG[r]
                peg -= _PASS_CEG[r]
        m ^= lsb

    pht_key[idx] = pawn_hash
    pht_mg[idx] = pmg
    pht_eg[idx] = peg
    pht_wp[idx] = w_passers
    pht_bp[idx] = b_passers
    return pmg, peg, w_passers, b_passers


def evaluate_classical(
    fb: FastBoard,
    pht_key: list[int] = _DEFAULT_PHT_KEY,
    pht_mg: list[int] = _DEFAULT_PHT_MG,
    pht_eg: list[int] = _DEFAULT_PHT_EG,
    pht_wp: list[int] = _DEFAULT_PHT_WP,
    pht_bp: list[int] = _DEFAULT_PHT_BP,
    eht_key: list[int] = _DEFAULT_EHT_KEY,
    eht_val: list[int] = _DEFAULT_EHT_VAL,
    alpha: int = -INF,
    beta: int = INF,
    _PHT_MASK: int = PAWN_HT_MASK,
    _EHT_MASK: int = EVAL_HT_MASK,
    _NOT_A: int = NOT_A_FILE,
    _NOT_H: int = NOT_H_FILE,
    _MASK64: int = MASK64,
    _RANK_7: int = RANK_7,
    _RANK_2: int = RANK_2,
    _LIGHT: int = LIGHT_SQUARES,
    _OUT_W: int = OUTPOST_RANKS_W,
    _OUT_B: int = OUTPOST_RANKS_B,
    _CTR_F: int = CENTER_FILES,
    _W_OUT_M=W_OUTPOST_MASK,
    _B_OUT_M=B_OUTPOST_MASK,
    _PASSER_W=PASSER_RANK_W,
    _KNIGHT_ATT=KNIGHT_ATT,
    _BE=BISHOP_ENTRY,
    _RE=ROOK_ENTRY,
    _FILE_MASK=FILE_MASK,
    _W_KZONE=W_KING_ZONE,
    _B_KZONE=B_KING_ZONE,
    _W_SH_N=W_SHIELD_NEAR,
    _W_SH_F=W_SHIELD_FAR,
    _B_SH_N=B_SHIELD_NEAR,
    _B_SH_F=B_SHIELD_FAR,
    _K_SH_F=KING_SHIELD_FILES,
    _CMAN=CENTER_MANHATTAN,
    _KMAN=KING_MANHATTAN,
    _eval_pawns_fn=_eval_pawns,
) -> int:
    """2-stage lazy + Eval-HT classical evaluation from side-to-move's perspective (cp)."""
    # 0. Eval Hash Table probe (O(1) exact full-eval cache)
    z = fb.zobrist
    e_idx = z & _EHT_MASK
    if eht_key[e_idx] == z:
        return eht_val[e_idx]

    bb = fb.bb
    psqt = fb.psqt_score if _TRACK_PSQT else fb.recompute_psqt()
    eg = (psqt + 0x8000) >> 16
    mg = psqt - (eg << 16)
    phase = fb.phase
    if phase > 24:
        phase = 24

    # 1. Stage 1 Fast Eval: Bishop pair + Pawn Hash Table
    wb = bb[2]
    if wb & (wb - 1):
        mg += 30
        eg += 50
    bb_b = bb[8]
    if bb_b & (bb_b - 1):
        mg -= 30
        eg -= 50

    wp = bb[0]
    bp = bb[6]
    ph = fb.pawn_hash
    p_idx = ph & _PHT_MASK
    if pht_key[p_idx] == ph:
        mg += pht_mg[p_idx]
        eg += pht_eg[p_idx]
        w_passers = pht_wp[p_idx]
        b_passers = pht_bp[p_idx]
    else:
        pmg, peg, w_passers, b_passers = _eval_pawns_fn(
            wp, bp, ph, pht_key, pht_mg, pht_eg, pht_wp, pht_bp
        )
        mg += pmg
        eg += peg

    # 2-Stage Lazy Eval cutoff (never stored in Eval HT)
    # Measured middlegame |full - fast| p95=34cp; 160/180 margins keep Stage-2 fast & accurate.
    if alpha > -30000 or beta < 30000:
        fast = (mg * phase + eg * (24 - phase)) // 24
        if fb.side:
            fast = -fast
        fast += 12
        if phase > 6:
            if fast >= beta + 160 or fast <= alpha - 180:
                return fast
        else:
            if fast >= beta + 320 or fast <= alpha - 320:
                return fast

    # 2. Stage 2 Full Positional Eval
    all_pawns = wp | bp
    w_pawn_att = ((wp & _NOT_A) << 7) | ((wp & _NOT_H) << 9)
    b_pawn_att = ((bp & _NOT_A) >> 9) | ((bp & _NOT_H) >> 7)
    occ = fb.occ
    occ_w = occ[0]
    occ_b = occ[1]
    w_safe = _MASK64 ^ (occ_w | b_pawn_att)
    b_safe = _MASK64 ^ (occ_b | w_pawn_att)
    occ_all = fb.occ_all

    # 2b. Pawn Threats (enemy minor/rook/queen attacked by our pawns: +35/+55/+70 cp)
    w_pt_hit = w_pawn_att & (occ_b ^ bp ^ bb[11])
    if w_pt_hit:
        t_b = 0
        sub = w_pt_hit & (bb[7] | bb_b)
        if sub:
            t_b += sub.bit_count() * 35
        sub = w_pt_hit & bb[9]
        if sub:
            t_b += sub.bit_count() * 55
        sub = w_pt_hit & bb[10]
        if sub:
            t_b += sub.bit_count() * 70
        mg += t_b
        eg += t_b
    b_pt_hit = b_pawn_att & (occ_w ^ wp ^ bb[5])
    if b_pt_hit:
        t_b = 0
        sub = b_pt_hit & (bb[1] | wb)
        if sub:
            t_b += sub.bit_count() * 35
        sub = b_pt_hit & bb[3]
        if sub:
            t_b += sub.bit_count() * 55
        sub = b_pt_hit & bb[4]
        if sub:
            t_b += sub.bit_count() * 70
        mg -= t_b
        eg -= t_b

    ksq = fb.king_sq
    wk = ksq[0]
    bk = ksq[1]
    do_king_safety = phase > 6
    if do_king_safety:
        w_kzone = _W_KZONE[wk]
        b_kzone = _B_KZONE[bk]
    else:
        w_kzone = 0
        b_kzone = 0
    w_att_units = 0
    w_att_cnt = 0
    b_att_units = 0
    b_att_cnt = 0

    # 3. Knights: mobility + outpost bonus + king-zone attacks
    n_mob = 0
    m = bb[1]
    if m:
        w_out_elig = _OUT_W & w_pawn_att
        while m:
            lsb = m & -m
            sq = lsb.bit_length() - 1
            att = _KNIGHT_ATT[sq]
            n_mob += (att & w_safe).bit_count() - 4
            if (lsb & w_out_elig) and (_W_OUT_M[sq] & bp) == 0:
                if lsb & _CTR_F:
                    mg += 32
                    eg += 20
                else:
                    mg += 20
                    eg += 12
            if att & b_kzone:
                w_att_units += 2
                w_att_cnt += 1
            m ^= lsb

    m = bb[7]
    if m:
        b_out_elig = _OUT_B & b_pawn_att
        while m:
            lsb = m & -m
            sq = lsb.bit_length() - 1
            att = _KNIGHT_ATT[sq]
            n_mob -= (att & b_safe).bit_count() - 4
            if (lsb & b_out_elig) and (_B_OUT_M[sq] & wp) == 0:
                if lsb & _CTR_F:
                    mg -= 32
                    eg -= 20
                else:
                    mg -= 20
                    eg -= 12
            if att & w_kzone:
                b_att_units += 2
                b_att_cnt += 1
            m ^= lsb

    # 4. Bishops: mobility + king-zone attacks
    m = wb
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        bm, bmg, bs, bi, bt = _BE[sq]
        att = bt[(((occ_all & bm) * bmg) >> bs) & bi]
        n_mob += (att & w_safe).bit_count() - 6
        if att & b_kzone:
            w_att_units += 2
            w_att_cnt += 1
        m ^= lsb

    m = bb_b
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        bm, bmg, bs, bi, bt = _BE[sq]
        att = bt[(((occ_all & bm) * bmg) >> bs) & bi]
        n_mob -= (att & b_safe).bit_count() - 6
        if att & w_kzone:
            b_att_units += 2
            b_att_cnt += 1
        m ^= lsb

    if n_mob:
        mob_s = n_mob << 2
        mg += mob_s
        eg += mob_s

    # 5. Rooks: mobility + open/semi-open file + 7th rank + king-zone attacks
    r_mob = 0
    m = bb[3]
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        rm, rmg, rs, ri, rt = _RE[sq]
        att = rt[(((occ_all & rm) * rmg) >> rs) & ri]
        r_mob += (att & w_safe).bit_count() - 7
        fm = _FILE_MASK[sq & 7]
        if (fm & all_pawns) == 0:
            mg += 25
            eg += 15
        elif (fm & wp) == 0:
            mg += 12
            eg += 8
        if (sq >> 3) == 6 and ((bk >> 3) == 7 or (bp & _RANK_7)):
            mg += 20
            eg += 35
        if att & b_kzone:
            w_att_units += 3
            w_att_cnt += 1
        m ^= lsb

    m = bb[9]
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        rm, rmg, rs, ri, rt = _RE[sq]
        att = rt[(((occ_all & rm) * rmg) >> rs) & ri]
        r_mob -= (att & b_safe).bit_count() - 7
        fm = _FILE_MASK[sq & 7]
        if (fm & all_pawns) == 0:
            mg -= 25
            eg -= 15
        elif (fm & bp) == 0:
            mg -= 12
            eg -= 8
        if (sq >> 3) == 1 and ((wk >> 3) == 0 or (wp & _RANK_2)):
            mg -= 20
            eg -= 35
        if att & w_kzone:
            b_att_units += 3
            b_att_cnt += 1
        m ^= lsb

    if r_mob:
        mg += r_mob << 1
        eg += r_mob << 2

    # 6. Queens: lightweight king-proximity pressure (avoids 4 expensive magic lookups)
    if do_king_safety:
        m = bb[4]
        while m:
            lsb = m & -m
            kd = _KMAN[lsb.bit_length() - 1][bk]
            if kd <= 3:
                w_att_units += 5
                w_att_cnt += 1
            elif kd <= 5:
                w_att_units += 2
                w_att_cnt += 1
            m ^= lsb

        m = bb[10]
        while m:
            lsb = m & -m
            kd = _KMAN[lsb.bit_length() - 1][wk]
            if kd <= 3:
                b_att_units += 5
                b_att_cnt += 1
            elif kd <= 5:
                b_att_units += 2
                b_att_cnt += 1
            m ^= lsb

    # 7. Dynamic Passed Pawns: EG king proximity + blockaded passer penalty
    if w_passers:
        kman_bk = _KMAN[bk]
        kman_wk = _KMAN[wk]
        m = w_passers
        while m:
            lsb = m & -m
            sq = lsb.bit_length() - 1
            w = _PASSER_W[sq >> 3]
            if w:
                stop_sq = sq + 8
                eg += (kman_bk[stop_sq] * 4 - kman_wk[stop_sq] * 2) * w
                if occ_b & (1 << stop_sq):
                    mg -= 6 * w
                    eg -= 10 * w
            m ^= lsb

    if b_passers:
        kman_wk = _KMAN[wk]
        kman_bk = _KMAN[bk]
        m = b_passers
        while m:
            lsb = m & -m
            sq = lsb.bit_length() - 1
            w = _PASSER_W[7 - (sq >> 3)]
            if w:
                stop_sq = sq - 8
                eg -= (kman_wk[stop_sq] * 4 - kman_bk[stop_sq] * 2) * w
                if occ_w & (1 << stop_sq):
                    mg += 6 * w
                    eg += 10 * w
            m ^= lsb

    # 8. King Safety (MG phase-weighted)
    if do_king_safety:
        mg += (_W_SH_N[wk] & wp).bit_count() * 12 + (_W_SH_F[wk] & wp).bit_count() * 6
        f0, f1, f2 = _K_SH_F[wk]
        if (f0 & wp) == 0:
            mg -= 18 if (f0 & bp) == 0 else 10
        if (f1 & wp) == 0:
            mg -= 18 if (f1 & bp) == 0 else 10
        if (f2 & wp) == 0:
            mg -= 18 if (f2 & bp) == 0 else 10

        mg -= (_B_SH_N[bk] & bp).bit_count() * 12 + (_B_SH_F[bk] & bp).bit_count() * 6
        f0, f1, f2 = _K_SH_F[bk]
        if (f0 & bp) == 0:
            mg += 18 if (f0 & wp) == 0 else 10
        if (f1 & bp) == 0:
            mg += 18 if (f1 & wp) == 0 else 10
        if (f2 & bp) == 0:
            mg += 18 if (f2 & wp) == 0 else 10

        if w_att_cnt >= 2:
            danger = w_att_units * w_att_units * 2
            mg += 400 if danger > 400 else danger
        if b_att_cnt >= 2:
            danger = b_att_units * b_att_units * 2
            mg -= 400 if danger > 400 else danger

    # 9. Tapered MG/EG blend
    score = (mg * phase + eg * (24 - phase)) // 24

    # 10. Endgame drawishness & mop-up
    if phase <= 6:
        if (
            bb[1] == 0 and bb[7] == 0
            and bb[3] == 0 and bb[9] == 0
            and bb[4] == 0 and bb[10] == 0
            and wb and (wb & (wb - 1)) == 0
            and bb_b and (bb_b & (bb_b - 1)) == 0
            and (((wb & _LIGHT) != 0) != ((bb_b & _LIGHT) != 0))
        ):
            # Opposite-colored bishops: dead draw if pawnless, *0.65 scaling with pawns
            score = 0 if (wp | bp) == 0 else ((score * 65) // 100)
        elif score > 0 and wp == 0:
            w_non_pawn = bb[1] | wb | bb[3] | bb[4]
            if bb[3] == 0 and bb[4] == 0 and (
                (w_non_pawn & (w_non_pawn - 1)) == 0 or (wb == 0 and bb[1].bit_count() == 2)
            ):
                score //= 8
            elif (
                bb[4] == 0 and bb[1] == 0 and wb == 0
                and bb[3] and (bb[3] & (bb[3] - 1)) == 0
                and bb[9] == 0 and bb[10] == 0
                and (b_minors := bb[7] | bb_b) and (b_minors & (b_minors - 1)) == 0
            ):
                # KR vs KB or KR vs KN (rook side has no pawns): drawish fortress (*0.5)
                score >>= 1
        elif score < 0 and bp == 0:
            b_non_pawn = bb[7] | bb_b | bb[9] | bb[10]
            if bb[9] == 0 and bb[10] == 0 and (
                (b_non_pawn & (b_non_pawn - 1)) == 0 or (bb_b == 0 and bb[7].bit_count() == 2)
            ):
                score //= 8
            elif (
                bb[10] == 0 and bb[7] == 0 and bb_b == 0
                and bb[9] and (bb[9] & (bb[9] - 1)) == 0
                and bb[3] == 0 and bb[4] == 0
                and (w_minors := bb[1] | wb) and (w_minors & (w_minors - 1)) == 0
            ):
                # KR vs KB or KR vs KN (Black rook side has no pawns): drawish fortress (*0.5)
                score = -((-score) >> 1)

        if score > 250 and (bb[7] | bb_b | bb[9] | bb[10]) == 0:
            score += _CMAN[bk] * 12 + (14 - _KMAN[wk][bk]) * 5
        elif score < -250 and (bb[1] | wb | bb[3] | bb[4]) == 0:
            score -= _CMAN[wk] * 12 + (14 - _KMAN[wk][bk]) * 5

    # 11. Side-to-move perspective + tempo bonus, cached in Eval HT
    if fb.side:
        score = -score
    score += 12
    eht_key[e_idx] = z
    eht_val[e_idx] = score
    return score


def evaluate_nnue(
    fb: FastBoard,
    alpha: int = -INF,
    beta: int = INF,
    _W2=_NNUE_W2,
    _B2=_NNUE_B2,
    _BYTES: int = _NNUE_BYTES,
    _IS_RES: bool = _NNUE_IS_RESIDUAL,
    _IS_DEF: bool = _NNUE_IS_DEFAULT,
    _USE_ARR: bool = _NNUE_USE_ARR_H,
    _ARR=_ARR_H,
    _SCRELU_GET=_NNUE_SCRELU_GET,
    _UNPACK=_NNUE_UNPACK,
    _SUMPROD=_NNUE_SUMPROD,
    _LIGHT: int = LIGHT_SQUARES,
    _CMAN=CENTER_MANHATTAN,
    _KMAN=KING_MANHATTAN,
) -> int:
    """Pure-Python Big-Int SWAR + math.sumprod NNUE evaluation (side-to-move cp).

    Supports ``MNN1`` (pure), ``MNR1`` (PeSTO-residual), and ``MKB1`` (Mirrored
    8-King-Bucket) with dynamic ``H=64/128``.
    Falls back to ``evaluate_classical`` if default NNUE weights are unavailable.
    Applies exact endgame drawishness & conversion mop-up only when ``n_pieces <= 6``.
    """
    net = _DEFAULT_NNUE
    if net is None:
        return evaluate_classical(fb, alpha=alpha, beta=beta)

    nw = fb.nnue_w
    nb = fb.nnue_b
    if not nw:
        nw, nb = net.build_accumulators(fb.board, fb.king_sq[0], fb.king_sq[1])
    n_pieces = fb.occ_all.bit_count()
    side = fb.side

    if _IS_DEF and net is _INIT_NNUE and _W2 is not None and _B2 is not None:
        bucket = (n_pieces - 2) >> 2
        if bucket < 0:
            bucket = 0
        elif bucket > 7:
            bucket = 7
        if side == 0:
            raw = nw.to_bytes(_BYTES, "little") + nb.to_bytes(_BYTES, "little")
        else:
            raw = nb.to_bytes(_BYTES, "little") + nw.to_bytes(_BYTES, "little")
        lanes = _ARR("H", raw) if _USE_ARR else _UNPACK(raw)
        score = (
            (_SUMPROD(_W2[bucket], map(_SCRELU_GET, lanes)) + _B2[bucket]) * 400
        ) // 4161600
        if _IS_RES:
            psqt = fb.psqt_score
            eg = (psqt + 0x8000) >> 16
            mg = psqt - (eg << 16)
            ph = fb.phase
            if ph > 24:
                ph = 24
            pesto = (mg * ph + eg * (24 - ph)) // 24
            score += -pesto if side else pesto
    else:
        score = net.eval_from_acc(nw, nb, side, n_pieces)
        if net.is_residual:
            psqt = fb.psqt_score if _TRACK_PSQT else fb.recompute_psqt()
            eg = (psqt + 0x8000) >> 16
            mg = psqt - (eg << 16)
            ph = fb.phase
            if ph > 24:
                ph = 24
            pesto = (mg * ph + eg * (24 - ph)) // 24
            score += -pesto if side else pesto

    # Zero overhead in opening & middlegame (n_pieces > 6)
    if n_pieces > 6:
        return score

    # Endgame drawishness scaling & conversion mop-up (White-perspective for exact symmetry)
    w_score = -score if side else score
    bb = fb.bb
    wp = bb[0]
    bp = bb[6]
    wb = bb[2]
    bb_b = bb[8]

    if (
        bb[1] == 0 and bb[7] == 0
        and bb[3] == 0 and bb[9] == 0
        and bb[4] == 0 and bb[10] == 0
        and wb and (wb & (wb - 1)) == 0
        and bb_b and (bb_b & (bb_b - 1)) == 0
        and (((wb & _LIGHT) != 0) != ((bb_b & _LIGHT) != 0))
    ):
        # Opposite-colored bishops: dead draw if pawnless, *0.65 scaling with pawns
        if (wp | bp) == 0:
            w_score = 0
        elif w_score >= 0:
            w_score = (w_score * 65) // 100
        else:
            w_score = -((-w_score * 65) // 100)
    elif w_score > 0 and wp == 0:
        w_non_pawn = bb[1] | wb | bb[3] | bb[4]
        if bb[3] == 0 and bb[4] == 0 and (
            (w_non_pawn & (w_non_pawn - 1)) == 0 or (wb == 0 and bb[1].bit_count() == 2)
        ):
            w_score >>= 3
        elif (
            bb[4] == 0 and bb[1] == 0 and wb == 0
            and bb[3] and (bb[3] & (bb[3] - 1)) == 0
            and bb[9] == 0 and bb[10] == 0
            and (b_minors := bb[7] | bb_b) and (b_minors & (b_minors - 1)) == 0
        ):
            # KR vs KB or KR vs KN (rook side has no pawns): drawish fortress (*0.5)
            w_score >>= 1
    elif w_score < 0 and bp == 0:
        b_non_pawn = bb[7] | bb_b | bb[9] | bb[10]
        if bb[9] == 0 and bb[10] == 0 and (
            (b_non_pawn & (b_non_pawn - 1)) == 0 or (bb_b == 0 and bb[7].bit_count() == 2)
        ):
            w_score = -((-w_score) >> 3)
        elif (
            bb[10] == 0 and bb[7] == 0 and bb_b == 0
            and bb[9] and (bb[9] & (bb[9] - 1)) == 0
            and bb[3] == 0 and bb[4] == 0
            and (w_minors := bb[1] | wb) and (w_minors & (w_minors - 1)) == 0
        ):
            # KR vs KB or KR vs KN (Black rook side has no pawns): drawish fortress (*0.5)
            w_score = -((-w_score) >> 1)

    if (bb[7] | bb_b | bb[9] | bb[10]) == 0:
        if bp == 0 and wp == 0 and (bb[4] or bb[3] or (wb & (wb - 1)) or (wb and bb[1])):
            wk = fb.king_sq[0]
            bk = fb.king_sq[1]
            if bb[3] == 0 and bb[4] == 0 and wb and bb[1] and (wb & (wb - 1)) == 0 and (bb[1] & (bb[1] - 1)) == 0:
                if wb & _LIGHT:
                    d1 = _KMAN[bk][56]
                    d2 = _KMAN[bk][7]
                else:
                    d1 = _KMAN[bk][0]
                    d2 = _KMAN[bk][63]
                n_sq = (bb[1] & -bb[1]).bit_length() - 1
                w_score = (
                    600
                    + _CMAN[bk] * 20
                    + (14 - _KMAN[wk][bk]) * 18
                    + (14 - (d1 if d1 < d2 else d2)) * 55
                    + (14 - _KMAN[n_sq][bk]) * 8
                )
            else:
                mat = (
                    bb[4].bit_count() * 900
                    + bb[3].bit_count() * 500
                    + wb.bit_count() * 330
                    + bb[1].bit_count() * 320
                )
                w_score = mat + _CMAN[bk] * 45 + (14 - _KMAN[wk][bk]) * 20
        elif w_score >= 350:
            wk = fb.king_sq[0]
            bk = fb.king_sq[1]
            w_score += _CMAN[bk] * 12 + (14 - _KMAN[wk][bk]) * 5
    elif (bb[1] | wb | bb[3] | bb[4]) == 0:
        if wp == 0 and bp == 0 and (bb[10] or bb[9] or (bb_b & (bb_b - 1)) or (bb_b and bb[7])):
            wk = fb.king_sq[0]
            bk = fb.king_sq[1]
            if bb[9] == 0 and bb[10] == 0 and bb_b and bb[7] and (bb_b & (bb_b - 1)) == 0 and (bb[7] & (bb[7] - 1)) == 0:
                if bb_b & _LIGHT:
                    d1 = _KMAN[wk][56]
                    d2 = _KMAN[wk][7]
                else:
                    d1 = _KMAN[wk][0]
                    d2 = _KMAN[wk][63]
                n_sq = (bb[7] & -bb[7]).bit_length() - 1
                w_score = -(
                    600
                    + _CMAN[wk] * 20
                    + (14 - _KMAN[wk][bk]) * 18
                    + (14 - (d1 if d1 < d2 else d2)) * 55
                    + (14 - _KMAN[n_sq][wk]) * 8
                )
            else:
                mat = (
                    bb[10].bit_count() * 900
                    + bb[9].bit_count() * 500
                    + bb_b.bit_count() * 330
                    + bb[7].bit_count() * 320
                )
                w_score = -(mat + _CMAN[wk] * 45 + (14 - _KMAN[wk][bk]) * 20)
        elif w_score <= -350:
            wk = fb.king_sq[0]
            bk = fb.king_sq[1]
            w_score -= _CMAN[wk] * 12 + (14 - _KMAN[wk][bk]) * 5

    return -w_score if side else w_score


def evaluate(
    fb: FastBoard,
    pht_key: list[int] = _DEFAULT_PHT_KEY,
    pht_mg: list[int] = _DEFAULT_PHT_MG,
    pht_eg: list[int] = _DEFAULT_PHT_EG,
    pht_wp: list[int] = _DEFAULT_PHT_WP,
    pht_bp: list[int] = _DEFAULT_PHT_BP,
    eht_key: list[int] = _DEFAULT_EHT_KEY,
    eht_val: list[int] = _DEFAULT_EHT_VAL,
    alpha: int = -INF,
    beta: int = INF,
) -> int:
    """Evaluate position from side-to-move's perspective (uses pluggable hook, else NNUE, else classical)."""
    if _ACTIVE_EVALUATOR is not None:
        if _ACTIVE_EVALUATOR is evaluate_classical:
            return evaluate_classical(
                fb, pht_key, pht_mg, pht_eg, pht_wp, pht_bp, eht_key, eht_val, alpha, beta
            )
        return _ACTIVE_EVALUATOR(fb, alpha, beta)
    if _DEFAULT_NNUE is not None:
        return evaluate_nnue(fb, alpha, beta)
    return evaluate_classical(
        fb, pht_key, pht_mg, pht_eg, pht_wp, pht_bp, eht_key, eht_val, alpha, beta
    )


# ============================================================================
# Score Formatting & Mate Conversion (app.py Compatible)
# ============================================================================

def _to_external_cp(score: int) -> float:
    """Convert internal score (MATE=30000) to app.py-compatible cp (MATE=10000)."""
    if score > MATE_BOUND:
        mate_ply = max(1, MATE - score)
        return 10000.0 - float(mate_ply)
    if score < -MATE_BOUND:
        mate_ply = max(1, MATE + score)
        return -(10000.0 - float(mate_ply))
    if score > 8999:
        return 8999.0
    if score < -8999:
        return -8999.0
    return float(score)


def _format_ev(score_cp: float | None) -> str:
    """Format centipawn score (Mimi perspective) compatibly with app.py."""
    if score_cp is None:
        return "+0.00"
    if abs(score_cp) >= 9000.0:
        mate_plies = max(1, int(round(10000.0 - abs(score_cp))))
        mate_moves = (mate_plies + 1) // 2
        return f"+M{mate_moves}" if score_cp > 0 else f"-M{mate_moves}"
    pawns = score_cp / 100.0
    if abs(pawns) < 0.005:
        pawns = 0.0
    return f"{pawns:+.2f}"


# ============================================================================
# MimiSearcher — Alpha-Beta + PVS + TT + Neural-Guided LMR + Quiescence
# ============================================================================

class MimiSearcher:
    __slots__ = (
        "tt_size",
        "tt_mask",
        "tt_key",
        "tt_move",
        "tt_score",
        "tt_depth",
        "tt_flag_age",
        "age",
        "pht_key",
        "pht_mg",
        "pht_eg",
        "pht_wp",
        "pht_bp",
        "eht_key",
        "eht_val",
        "eval_stack",
        "corr_hist",
        "prev_piece_to",
        "killer1",
        "killer2",
        "countermove",
        "history",
        "cont_hist",
        "cont2_hist",
        "cap_hist",
        "evaluator",
        "_active_eval",
        "_last_eval",
        "_use_fast_nnue",
        "pv_table",
        "pv_len",
        "nodes",
        "qnodes",
        "aborted",
        "t_start",
        "hard_deadline",
        "max_nodes",
        "cancel_event",
        "root_hist_len",
        "root_prior_mv",
        "ply1_prior_mv",
        "root_move_at_ply0",
        "root_scores",
        "root_exact",
        "iter_root_scores",
        "iter_root_exact",
    )

    def __init__(self, tt_size_bits: int = 18, evaluator: EvaluatorFn | None = None) -> None:
        bits = max(10, min(22, int(tt_size_bits)))
        self.tt_size: int = 1 << bits
        self.tt_mask: int = self.tt_size - 1
        self.tt_key: list[int] = [0] * self.tt_size
        self.tt_move: list[int] = [0] * self.tt_size
        self.tt_score: list[int] = [0] * self.tt_size
        self.tt_depth: list[int] = [-1] * self.tt_size
        self.tt_flag_age: list[int] = [0] * self.tt_size
        self.age: int = 1

        self.pht_key: list[int] = [-1] * PAWN_HT_SIZE
        self.pht_mg: list[int] = [0] * PAWN_HT_SIZE
        self.pht_eg: list[int] = [0] * PAWN_HT_SIZE
        self.pht_wp: list[int] = [0] * PAWN_HT_SIZE
        self.pht_bp: list[int] = [0] * PAWN_HT_SIZE

        self.eht_key: list[int] = [-1] * EVAL_HT_SIZE
        self.eht_val: list[int] = [0] * EVAL_HT_SIZE
        self.eval_stack: list[int] = [_NO_EVAL] * MAX_PLY
        # Pawn-hash static eval correction history: corr_hist[side][pawn_hash & 16383] (<< 7 scale)
        self.corr_hist: list[list[int]] = [[0] * CORR_HIST_SIZE, [0] * CORR_HIST_SIZE]
        self.prev_piece_to: list[int] = [-1] * MAX_PLY

        self.killer1: list[int] = [0] * MAX_PLY
        self.killer2: list[int] = [0] * MAX_PLY
        # countermove[prev_piece * 64 + prev_to] -> compact move
        self.countermove: list[int] = [0] * (12 * 64)
        # history[side][from_sq * 64 + to_sq]
        self.history: list[list[int]] = [[0] * 4096, [0] * 4096]
        # 1-ply continuation history: lazy rows cont_hist[prev_piece*64 + prev_to][piece*64 + to]
        self.cont_hist: list[list[int] | None] = [None] * (12 * 64)
        # 2-ply follow-up continuation history: lazy rows cont2_hist[prev2_piece*64 + prev2_to][piece*64 + to]
        self.cont2_hist: list[list[int] | None] = [None] * (12 * 64)
        # capture history: cap_hist[(piece << 9) | (to << 3) | cap_pt] (power-of-2 stride for bitshift indexing)
        self.cap_hist: list[int] = [0] * (12 * 64 * 8)
        self.evaluator: EvaluatorFn | None = evaluator
        self._active_eval: EvaluatorFn | None = evaluator
        self._last_eval: EvaluatorFn | None = evaluator
        self._use_fast_nnue: bool = False

        self.pv_table: list[list[int]] = [[0] * MAX_PLY for _ in range(MAX_PLY)]
        self.pv_len: list[int] = [0] * MAX_PLY

        self.nodes: int = 0
        self.qnodes: int = 0
        self.aborted: bool = False
        self.t_start: float = 0.0
        self.hard_deadline: float = 0.0
        self.max_nodes: int = 0
        self.cancel_event: threading.Event | None = None
        self.root_hist_len: int = 0
        self.root_prior_mv: dict[int, float] = {}
        self.ply1_prior_mv: dict[int, dict[int, float]] = {}
        self.root_move_at_ply0: int = 0
        self.root_scores: dict[int, int] = {}
        self.root_exact: set[int] = set()
        self.iter_root_scores: dict[int, int] = {}
        self.iter_root_exact: set[int] = set()

    def _reset_heuristics(self) -> None:
        self.age = (self.age + 1) & 0x3FFFFFFF
        if self.age == 0:
            self.age = 1
        self.killer1 = [0] * MAX_PLY
        self.killer2 = [0] * MAX_PLY
        self.countermove = [0] * (12 * 64)
        self.history = [[0] * 4096, [0] * 4096]
        self.cont_hist = [None] * (12 * 64)
        self.cont2_hist = [None] * (12 * 64)
        self.cap_hist = [0] * (12 * 64 * 8)
        self.corr_hist = [[0] * CORR_HIST_SIZE, [0] * CORR_HIST_SIZE]
        self.prev_piece_to = [-1] * MAX_PLY
        self.eval_stack = [_NO_EVAL] * MAX_PLY
        chosen = self.evaluator if self.evaluator is not None else _ACTIVE_EVALUATOR
        use_fast_nnue = False
        if chosen is evaluate_classical:
            eval_fn: EvaluatorFn | None = None
        elif chosen is not None:
            eval_fn = chosen
        elif _DEFAULT_NNUE is not None:
            eval_fn = evaluate_nnue
            use_fast_nnue = _NNUE_IS_DEFAULT and (_DEFAULT_NNUE is _INIT_NNUE)
        else:
            eval_fn = None
        if eval_fn is not self._last_eval:
            self.eht_key = [-1] * EVAL_HT_SIZE
            self._last_eval = eval_fn
        self._active_eval = eval_fn
        self._use_fast_nnue = use_fast_nnue
        self.nodes = 0
        self.qnodes = 0
        self.aborted = False
        self.root_scores = {}
        self.root_exact = set()
        self.iter_root_scores = {}
        self.iter_root_exact = set()

    def _check_limits(self) -> bool:
        if self.cancel_event is not None and self.cancel_event.is_set():
            self.aborted = True
            return True
        if self.max_nodes > 0 and (self.nodes + self.qnodes) >= self.max_nodes:
            self.aborted = True
            return True
        if time.perf_counter() >= self.hard_deadline:
            self.aborted = True
            return True
        return False

    def _tt_store(
        self,
        key: int,
        mv: int,
        score: int,
        depth: int,
        flag: int,
        ply: int,
        _MATE_BOUND: int = MATE_BOUND,
        _TT_EXACT: int = TT_EXACT,
    ) -> None:
        idx = key & self.tt_mask
        tt_key = self.tt_key
        old_key = tt_key[idx]
        old_fa = self.tt_flag_age[idx]
        old_d = self.tt_depth[idx]
        age = self.age
        if (
            old_key == 0
            or (old_fa >> 2) != age
            or (old_key == key and (flag == _TT_EXACT or depth >= old_d - 2))
            or (depth + (2 if flag == _TT_EXACT else 0) >= old_d)
        ):
            if score > _MATE_BOUND:
                s_score = score + ply
            elif score < -_MATE_BOUND:
                s_score = score - ply
            else:
                s_score = score
            tt_key[idx] = key
            if mv != 0 or old_key != key:
                self.tt_move[idx] = mv
            self.tt_score[idx] = s_score
            self.tt_depth[idx] = depth
            self.tt_flag_age[idx] = (age << 2) | flag
        elif old_key == key and mv != 0 and self.tt_move[idx] == 0:
            self.tt_move[idx] = mv

    def _qsearch(
        self,
        fb: FastBoard,
        alpha: int,
        beta: int,
        ply: int,
        qply: int,
        in_check: bool,
        _MATE: int = MATE,
        _MATE_BOUND: int = MATE_BOUND,
        _INF: int = INF,
        _MAX_PLY_M1: int = MAX_PLY - 1,
        _EHT_MASK: int = EVAL_HT_MASK,
        _CORR_MASK: int = CORR_HIST_MASK,
        _TT_EXACT: int = TT_EXACT,
        _TT_LOWER: int = TT_LOWER,
        _TT_UPPER: int = TT_UPPER,
        _RANK_2: int = RANK_2,
        _RANK_7: int = RANK_7,
        _PT_OF=PT_OF,
        _SEE_VAL=SEE_VAL,
        _MVV_VAL=MVV_VAL,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
        _evaluate=evaluate_classical,
        _eval_nnue=evaluate_nnue,
        _see_ge=see_ge,
        _W2=_NNUE_W2,
        _B2=_NNUE_B2,
        _BYTES: int = _NNUE_BYTES,
        _IS_RES: bool = _NNUE_IS_RESIDUAL,
        _USE_ARR: bool = _NNUE_USE_ARR_H,
        _ARR=_ARR_H,
        _SCRELU_GET=_NNUE_SCRELU_GET,
        _UNPACK=_NNUE_UNPACK,
        _SUMPROD=_NNUE_SUMPROD,
    ) -> int:
        qn = self.qnodes + 1
        self.qnodes = qn
        if (qn & 1023) == 0:
            if self._check_limits():
                return 0

        if fb.phase <= 2 and fb.is_insufficient_material():
            return 0
        if fb.halfmove >= 100:
            if not in_check or fb.has_legal_move():
                return 0
            return -_MATE + ply

        is_pv = (beta - alpha) > 1
        orig_alpha = alpha

        # TT probe in qsearch (depth 0)
        key = fb.zobrist
        idx = key & self.tt_mask
        tt_key_a = self.tt_key
        tt_move_a = self.tt_move
        tt_score_a = self.tt_score
        tt_depth_a = self.tt_depth
        tt_fa_a = self.tt_flag_age
        tt_hit = tt_key_a[idx] == key
        tt_move = 0
        tt_flag = 0
        tt_s = 0
        if tt_hit:
            tt_move = tt_move_a[idx]
            tt_flag = tt_fa_a[idx] & 3
            s = tt_score_a[idx]
            if s > _MATE_BOUND:
                s -= ply
            elif s < -_MATE_BOUND:
                s += ply
            tt_s = s
            if not is_pv:
                if tt_flag == _TT_EXACT:
                    return s
                if tt_flag == _TT_LOWER and s >= beta:
                    return s
                if tt_flag == _TT_UPPER and s <= alpha:
                    return s

        us = fb.side
        them = us ^ 1
        eht_key = self.eht_key
        eht_val = self.eht_val

        if in_check:
            b = fb.board
            hist_us = self.history[us]
            make_move = fb.make_move
            unmake_move = fb.unmake_move
            is_attacked = fb.is_attacked
            king_sq = fb.king_sq
            moves = fb.gen_moves()
            scored: list[int] = []
            append_s = scored.append
            for mv in moves:
                if mv == tt_move:
                    sc = 16000
                else:
                    fl = mv >> 12
                    if fl & 4:
                        v = 10 if fl == 5 else _MVV_VAL[_PT_OF[b[(mv >> 6) & 63]]]
                        a = _MVV_VAL[_PT_OF[b[mv & 63]]]
                        sc = 12000 + v * 16 - a
                    elif fl == 11:
                        sc = 13500
                    else:
                        sc = 4000 + (hist_us[((mv & 63) << 6) | ((mv >> 6) & 63)] >> 4)
                append_s((sc << 16) | mv)
            if len(scored) > 1:
                scored.sort(reverse=True)

            best = -_INF
            best_mv = 0
            legal_cnt = 0
            for item in scored:
                mv = item & 0xFFFF
                undo = make_move(mv)
                if is_attacked(king_sq[us], them):
                    unmake_move(mv, undo)
                    continue
                legal_cnt += 1
                if qply >= 10 or ply >= _MAX_PLY_M1:
                    unmake_move(mv, undo)
                    e_i = key & _EHT_MASK
                    if eht_key[e_i] == key:
                        return eht_val[e_i]
                    active_eval = self._active_eval
                    if active_eval is not None:
                        ev_c = active_eval(fb, -_INF, _INF)
                        eht_key[e_i] = key
                        eht_val[e_i] = ev_c
                        return ev_c
                    return _evaluate(
                        fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp,
                        eht_key, eht_val, alpha, beta,
                    )
                gives_check = is_attacked(king_sq[them], us)
                score = -self._qsearch(fb, -beta, -alpha, ply + 1, qply + 1, gives_check)
                unmake_move(mv, undo)
                if self.aborted:
                    return 0
                if score > best:
                    best = score
                    best_mv = mv
                    if score > alpha:
                        alpha = score
                        if score >= beta:
                            self._tt_store(key, mv, score, 0, _TT_LOWER, ply)
                            return score
            if legal_cnt == 0:
                return -_MATE + ply
            self._tt_store(
                key, best_mv, best, 0, _TT_EXACT if best > orig_alpha else _TT_UPPER, ply
            )
            return best

        # Inline Eval HT hit fast-path + pawn-hash eval correction
        e_i = key & _EHT_MASK
        if eht_key[e_i] == key:
            stand_pat = eht_val[e_i]
        elif self._use_fast_nnue:
            n_pieces = fb.occ_all.bit_count()
            if n_pieces > 6 and (nw := fb.nnue_w):
                bucket = (n_pieces - 2) >> 2
                if bucket > 7:
                    bucket = 7
                nb = fb.nnue_b
                if us == 0:
                    raw = nw.to_bytes(_BYTES, "little") + nb.to_bytes(_BYTES, "little")
                else:
                    raw = nb.to_bytes(_BYTES, "little") + nw.to_bytes(_BYTES, "little")
                lanes = _ARR("H", raw) if _USE_ARR else _UNPACK(raw)
                stand_pat = (
                    (_SUMPROD(_W2[bucket], map(_SCRELU_GET, lanes)) + _B2[bucket]) * 400
                ) // 4161600
                if _IS_RES:
                    psqt = fb.psqt_score
                    eg = (psqt + 0x8000) >> 16
                    mg = psqt - (eg << 16)
                    ph = fb.phase
                    if ph > 24:
                        ph = 24
                    pesto = (mg * ph + eg * (24 - ph)) // 24
                    stand_pat += -pesto if us else pesto
            else:
                stand_pat = _eval_nnue(fb, -_INF, _INF)
            eht_key[e_i] = key
            eht_val[e_i] = stand_pat
        else:
            active_eval = self._active_eval
            if active_eval is not None:
                stand_pat = active_eval(fb, -_INF, _INF)
                eht_key[e_i] = key
                eht_val[e_i] = stand_pat
            else:
                stand_pat = _evaluate(
                    fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp,
                    eht_key, eht_val, alpha, beta,
                )
        stand_pat += self.corr_hist[us][fb.pawn_hash & _CORR_MASK] >> 7
        if stand_pat >= _MATE_BOUND:
            stand_pat = _MATE_BOUND - 1
        elif stand_pat <= -_MATE_BOUND:
            stand_pat = -_MATE_BOUND + 1
        if tt_hit and -_MATE_BOUND < tt_s < _MATE_BOUND:
            if (
                tt_flag == _TT_EXACT
                or (tt_flag == _TT_LOWER and tt_s > stand_pat)
                or (tt_flag == _TT_UPPER and tt_s < stand_pat)
            ):
                stand_pat = tt_s

        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        if qply >= 10 or ply >= _MAX_PLY_M1:
            return stand_pat

        # Big delta pruning + victim target_mask pre-filtering (fail-soft + mate guard; never prunes promotions)
        alpha_not_mate = -_MATE_BOUND < alpha < _MATE_BOUND
        target_mask = -1
        if alpha_not_mate:
            delta_gap = alpha - stand_pat - 200
            if delta_gap > 100:
                bb = fb.bb
                has_promo = (bb[0 if us == 0 else 6] & (_RANK_7 if us == 0 else _RANK_2)) != 0
                if delta_gap > 850 and not has_promo:
                    return stand_pat + 1050
                them_off = 6 if them else 0
                if delta_gap > 900:
                    target_mask = 0
                elif delta_gap > 500:
                    target_mask = bb[them_off + 4]
                elif delta_gap > 330:
                    target_mask = bb[them_off + 3] | bb[them_off + 4]
                elif delta_gap > 320:
                    target_mask = bb[them_off + 2] | bb[them_off + 3] | bb[them_off + 4]
                else:
                    target_mask = bb[them_off + 1] | bb[them_off + 2] | bb[them_off + 3] | bb[them_off + 4]
                if target_mask == 0 and not has_promo:
                    return stand_pat

        captures = fb.gen_captures(target_mask)
        if not captures:
            return stand_pat

        b = fb.board
        make_move = fb.make_move_q
        unmake_move = fb.unmake_move_q
        is_attacked = fb.is_attacked
        king_sq = fb.king_sq

        # Fast path for single capture (avoids scored list allocation & packing)
        if len(captures) == 1:
            mv = captures[0]
            fl = mv >> 12
            f = mv & 63
            t = (mv >> 6) & 63
            a_pt = _PT_OF[b[f]]
            if not (fl & 8):
                v_pt = 0 if fl == 5 else _PT_OF[b[t]]
                v_see = _SEE_VAL[v_pt]
                if v_see < _SEE_VAL[a_pt] and not _see_ge(fb, mv, 0):
                    return stand_pat
            undo = make_move(mv)
            if is_attacked(king_sq[us], them):
                unmake_move(mv, undo)
                return stand_pat
            gives_check = is_attacked(king_sq[them], us)
            score = -self._qsearch(fb, -beta, -alpha, ply + 1, qply + 1, gives_check)
            unmake_move(mv, undo)
            if self.aborted:
                return 0
            best = score if score > stand_pat else stand_pat
            best_mv = mv if score > stand_pat else 0
            old_k = tt_key_a[idx]
            age = self.age
            fl_s = _TT_LOWER if best >= beta else (_TT_EXACT if best > orig_alpha else _TT_UPPER)
            if (
                old_k == 0
                or (tt_fa_a[idx] >> 2) != age
                or (old_k == key and (fl_s == _TT_EXACT or 0 >= tt_depth_a[idx] - 2))
                or ((2 if fl_s == _TT_EXACT else 0) >= tt_depth_a[idx])
            ):
                tt_key_a[idx] = key
                if best_mv != 0 or old_k != key:
                    tt_move_a[idx] = best_mv
                tt_score_a[idx] = (best + ply) if best > _MATE_BOUND else ((best - ply) if best < -_MATE_BOUND else best)
                tt_depth_a[idx] = 0
                tt_fa_a[idx] = (age << 2) | fl_s
            elif old_k == key and best_mv != 0 and tt_move_a[idx] == 0:
                tt_move_a[idx] = best_mv
            return best

        scored = []
        append_s = scored.append
        for mv in captures:
            fl = mv >> 12
            if fl & 8:
                t = (mv >> 6) & 63
                v_mvv = _MVV_VAL[_PT_OF[b[t]]] if (fl & 4) else 0
                a_mvv = _MVV_VAL[_PT_OF[b[mv & 63]]]
                sc = 16000 if mv == tt_move else (12000 + (v_mvv + 80) * 16 - a_mvv)
            else:
                v_mvv = 10 if fl == 5 else _MVV_VAL[_PT_OF[b[(mv >> 6) & 63]]]
                a_mvv = _MVV_VAL[_PT_OF[b[mv & 63]]]
                sc = 16000 if mv == tt_move else (12000 + v_mvv * 16 - a_mvv)
            append_s((sc << 16) | mv)

        n_sc = len(scored)
        if n_sc == 0:
            return stand_pat
        if n_sc > 1:
            scored.sort(reverse=True)

        # Lazy pin_mask & dc_masks: computed at most once ONLY if capture #1 doesn't cut off
        masks_ready = False
        pin_mask = 0
        ek = king_sq[them]
        dc_q = 0
        dc_masks: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)

        best = stand_pat
        best_mv = 0
        tried_cap = 0
        for item in scored:
            mv = item & 0xFFFF
            fl = mv >> 12
            f = mv & 63
            t = (mv >> 6) & 63
            a_pt = _PT_OF[b[f]]
            if not (fl & 8):
                v_pt = 0 if fl == 5 else _PT_OF[b[t]]
                if _SEE_VAL[v_pt] < _SEE_VAL[a_pt] and not _see_ge(fb, mv, 0):
                    continue

            if not masks_ready and tried_cap >= 1:
                occ_a = fb.occ_all
                bb = fb.bb
                my_k = king_sq[us]
                them_off = 6 if them else 0
                pin_mask = 0
                if bb[them_off + 2] | bb[them_off + 4]:
                    bm, bmg, bs, bi, bt = _BE[my_k]
                    pin_mask |= bt[(((occ_a & bm) * bmg) >> bs) & bi]
                if bb[them_off + 3] | bb[them_off + 4]:
                    rm, rmg, rs, ri, rt = _RE[my_k]
                    pin_mask |= rt[(((occ_a & rm) * rmg) >> rs) & ri]
                bm, bmg, bs, bi, bt = _BE[ek]
                dc_b = bt[(((occ_a & bm) * bmg) >> bs) & bi]
                rm, rmg, rs, ri, rt = _RE[ek]
                dc_r = rt[(((occ_a & rm) * rmg) >> rs) & ri]
                dc_q = dc_b | dc_r
                dc_masks = (_PAWN_ATT[them][ek], _KNIGHT_ATT[ek], dc_b, dc_r, dc_q, 0)
                masks_ready = True

            undo = make_move(mv)
            if (not masks_ready) or a_pt == 5 or fl == 5 or (pin_mask & (1 << f)):
                if is_attacked(king_sq[us], them):
                    unmake_move(mv, undo)
                    continue

            tried_cap += 1
            if masks_ready and fl == 4:
                if dc_masks[a_pt] & (1 << t):
                    gives_check = True
                elif dc_q & (1 << f):
                    gives_check = is_attacked(ek, us)
                else:
                    gives_check = False
            else:
                gives_check = is_attacked(ek, us)

            score = -self._qsearch(fb, -beta, -alpha, ply + 1, qply + 1, gives_check)
            unmake_move(mv, undo)
            if self.aborted:
                return 0
            if score > best:
                best = score
                best_mv = mv
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        old_k = tt_key_a[idx]
                        age = self.age
                        if (
                            old_k == 0
                            or (tt_fa_a[idx] >> 2) != age
                            or (old_k == key and 0 >= tt_depth_a[idx] - 2)
                            or 0 >= tt_depth_a[idx]
                        ):
                            tt_key_a[idx] = key
                            tt_move_a[idx] = mv
                            tt_score_a[idx] = (score + ply) if score > _MATE_BOUND else ((score - ply) if score < -_MATE_BOUND else score)
                            tt_depth_a[idx] = 0
                            tt_fa_a[idx] = (age << 2) | _TT_LOWER
                        elif old_k == key and tt_move_a[idx] == 0:
                            tt_move_a[idx] = mv
                        return score

        old_k = tt_key_a[idx]
        age = self.age
        fl_s = _TT_EXACT if best > orig_alpha else _TT_UPPER
        if (
            old_k == 0
            or (tt_fa_a[idx] >> 2) != age
            or (old_k == key and (fl_s == _TT_EXACT or 0 >= tt_depth_a[idx] - 2))
            or ((2 if fl_s == _TT_EXACT else 0) >= tt_depth_a[idx])
        ):
            tt_key_a[idx] = key
            if best_mv != 0 or old_k != key:
                tt_move_a[idx] = best_mv
            tt_score_a[idx] = (best + ply) if best > _MATE_BOUND else ((best - ply) if best < -_MATE_BOUND else best)
            tt_depth_a[idx] = 0
            tt_fa_a[idx] = (age << 2) | fl_s
        elif old_k == key and best_mv != 0 and tt_move_a[idx] == 0:
            tt_move_a[idx] = best_mv
        return best

    def _probcut(
        self,
        fb: FastBoard,
        depth: int,
        pc_beta: int,
        static_eval: int,
        ply: int,
        ext_used: int,
        key: int,
        _PT_OF=PT_OF,
        _SEE_VAL=SEE_VAL,
        _RANK_2: int = RANK_2,
        _RANK_7: int = RANK_7,
        _TT_LOWER: int = TT_LOWER,
        _see_ge=see_ge,
    ) -> tuple[bool, list[int] | None]:
        """ProbCut helper (non-PV, non-check, depth >= 5); returns (cut_off, generated_caps)."""
        us = fb.side
        pc_thresh = pc_beta - static_eval
        if pc_thresh > 950 and (fb.bb[0 if us == 0 else 6] & (_RANK_7 if us == 0 else _RANK_2)) == 0:
            return False, None
        pc_caps = fb.gen_captures()
        if not pc_caps:
            return False, pc_caps
        them = us ^ 1
        b = fb.board
        make_move = fb.make_move
        unmake_move = fb.unmake_move
        is_attacked = fb.is_attacked
        king_sq = fb.king_sq
        for pmv in pc_caps:
            pfl = pmv >> 12
            pt_sq = (pmv >> 6) & 63
            if not (pfl & 8):
                v_see = 100 if pfl == 5 else _SEE_VAL[_PT_OF[b[pt_sq]]]
                if v_see < pc_thresh:
                    continue
            if not _see_ge(fb, pmv, pc_thresh):
                continue
            p_piece = b[pmv & 63]
            p_undo = make_move(pmv)
            if is_attacked(king_sq[us], them):
                unmake_move(pmv, p_undo)
                continue
            p_chk = is_attacked(king_sq[them], us)
            pc_val = -self._qsearch(fb, -pc_beta, -pc_beta + 1, ply + 1, 0, p_chk)
            if not self.aborted and pc_val >= pc_beta:
                pc_val = -self._negamax(
                    fb,
                    depth - 4,
                    -pc_beta,
                    -pc_beta + 1,
                    ply + 1,
                    True,
                    (p_piece << 6) | pt_sq,
                    ext_used,
                    p_chk,
                    0,
                )
            unmake_move(pmv, p_undo)
            if self.aborted:
                return False, None
            if pc_val >= pc_beta:
                self._tt_store(key, pmv, pc_beta, depth - 3, _TT_LOWER, ply)
                return True, None
        return False, pc_caps

    def _singular_ext(
        self,
        fb: FastBoard,
        depth: int,
        beta: int,
        ply: int,
        prev_idx: int,
        ext_used: int,
        in_check: bool,
        is_pv: bool,
        tt_move: int,
        tt_score_adj: int,
        _MATE_BOUND: int = MATE_BOUND,
    ) -> tuple[int, int]:
        """Run excluded-move search for Singular Extensions + Multi-Cut.

        Returns ``(ext, mc_score)`` where ``ext == -99`` signals Multi-Cut returning ``mc_score``.
        """
        s_beta = tt_score_adj - (depth << 1)
        if s_beta < -_MATE_BOUND + 1:
            s_beta = -_MATE_BOUND + 1
        r_depth = (depth - 1) >> 1
        s_val = self._negamax(
            fb, r_depth, s_beta - 1, s_beta, ply, False, prev_idx, ext_used, in_check, tt_move
        )
        if self.aborted:
            return 0, 0
        if s_val < s_beta:
            return (2 if (not is_pv and s_val < s_beta - 40 and ext_used < 7) else 1), 0
        if s_val >= beta and -_MATE_BOUND < s_val < _MATE_BOUND:
            return -99, s_val
        if s_beta >= beta:
            return -99, s_beta
        return 0, 0

    def _negamax(
        self,
        fb: FastBoard,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool,
        prev_idx: int,
        ext_used: int,
        in_check: bool,
        excluded_move: int = 0,
        _MATE: int = MATE,
        _MATE_BOUND: int = MATE_BOUND,
        _INF: int = INF,
        _MAX_PLY_M1: int = MAX_PLY - 1,
        _NO_EV: int = _NO_EVAL,
        _EHT_MASK: int = EVAL_HT_MASK,
        _CORR_MASK: int = CORR_HIST_MASK,
        _TT_EXACT: int = TT_EXACT,
        _TT_LOWER: int = TT_LOWER,
        _TT_UPPER: int = TT_UPPER,
        _PT_OF=PT_OF,
        _MVV_VAL=MVV_VAL,
        _LMR_TABLE=LMR_TABLE,
        _PAWN_ATT=PAWN_ATT,
        _KNIGHT_ATT=KNIGHT_ATT,
        _BE=BISHOP_ENTRY,
        _RE=ROOK_ENTRY,
        _evaluate=evaluate_classical,
        _eval_nnue=evaluate_nnue,
        _see_ge=see_ge,
        _W2=_NNUE_W2,
        _B2=_NNUE_B2,
        _BYTES: int = _NNUE_BYTES,
        _IS_RES: bool = _NNUE_IS_RESIDUAL,
        _USE_ARR: bool = _NNUE_USE_ARR_H,
        _ARR=_ARR_H,
        _SCRELU_GET=_NNUE_SCRELU_GET,
        _UNPACK=_NNUE_UNPACK,
        _SUMPROD=_NNUE_SUMPROD,
    ) -> int:
        is_pv = (beta - alpha) > 1
        if is_pv:
            self.pv_len[ply] = 0
        n = self.nodes + 1
        self.nodes = n
        if (n & 1023) == 0:
            if self._check_limits():
                return 0

        # Fast-path leaf entry: skip duplicate draw/TT checks before handing off to _qsearch
        if depth <= 0 and not in_check:
            if ply > 0 and fb.halfmove >= 4 and fb.is_repetition(self.root_hist_len):
                return 0
            return self._qsearch(fb, alpha, beta, ply, 0, False)

        orig_alpha = alpha
        eht_key = self.eht_key
        eht_val = self.eht_val

        # 1. Draw & Mate Distance Pruning
        if ply > 0:
            if fb.phase <= 2 and fb.is_insufficient_material():
                return 0
            if fb.halfmove >= 4 and fb.is_repetition(self.root_hist_len):
                return 0
            if fb.halfmove >= 100:
                if not in_check or fb.has_legal_move():
                    return 0
                return -_MATE + ply
            if ply >= _MAX_PLY_M1:
                z_end = fb.zobrist
                e_i = z_end & _EHT_MASK
                if eht_key[e_i] == z_end:
                    return eht_val[e_i]
                active_eval = self._active_eval
                if active_eval is not None:
                    ev_c = active_eval(fb, -_INF, _INF)
                    eht_key[e_i] = z_end
                    eht_val[e_i] = ev_c
                    return ev_c
                return _evaluate(
                    fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp,
                    eht_key, eht_val, alpha, beta,
                )
            if -_MATE + ply > alpha:
                alpha = -_MATE + ply
            if _MATE - ply - 1 < beta:
                beta = _MATE - ply - 1
            if alpha >= beta:
                return alpha

        # 2. Transposition Table Probe (skipped during excluded-move SE search)
        key = fb.zobrist
        idx = key & self.tt_mask
        tt_key_a = self.tt_key
        tt_move_a = self.tt_move
        tt_score_a = self.tt_score
        tt_depth_a = self.tt_depth
        tt_fa_a = self.tt_flag_age
        tt_move = 0
        tt_hit = False
        tt_d = -1
        tt_score_adj = 0
        tt_flag = 0
        if excluded_move == 0 and tt_key_a[idx] == key:
            tt_hit = True
            tt_move = tt_move_a[idx]
            tt_d = tt_depth_a[idx]
            tt_flag = tt_fa_a[idx] & 3
            s = tt_score_a[idx]
            if s > _MATE_BOUND:
                s -= ply
            elif s < -_MATE_BOUND:
                s += ply
            tt_score_adj = s
            if not is_pv and ply > 0 and tt_d >= depth:
                if tt_flag == _TT_EXACT:
                    return s
                if tt_flag == _TT_LOWER and s >= beta:
                    return s
                if tt_flag == _TT_UPPER and s <= alpha:
                    return s

        # 3. Check Extension
        if in_check and ext_used < 6:
            depth += 1
            ext_used += 1

        # 4. Quiescence leaf (pass known in_check!)
        if depth <= 0:
            return self._qsearch(fb, alpha, beta, ply, 0, in_check)

        self.prev_piece_to[ply] = prev_idx
        prev2_idx = self.prev_piece_to[ply - 1] if ply >= 2 else -1
        us = fb.side
        them = us ^ 1

        # 5. Static Eval, Pawn-Hash Correction History, Improving Flag & Non-PV Pruning
        eval_stack = self.eval_stack
        corr_hist_us = self.corr_hist[us]
        raw_eval = 0
        corr_eval = 0
        static_eval = 0
        p_corr_idx = 0
        improving = False
        pc_caps: list[int] | None = None
        if in_check:
            eval_stack[ply] = _NO_EV
        else:
            e_i = key & _EHT_MASK
            if eht_key[e_i] == key:
                raw_eval = eht_val[e_i]
            elif self._use_fast_nnue:
                n_pieces = fb.occ_all.bit_count()
                if n_pieces > 6 and (nw := fb.nnue_w):
                    bucket = (n_pieces - 2) >> 2
                    if bucket > 7:
                        bucket = 7
                    nb = fb.nnue_b
                    if us == 0:
                        raw = nw.to_bytes(_BYTES, "little") + nb.to_bytes(_BYTES, "little")
                    else:
                        raw = nb.to_bytes(_BYTES, "little") + nw.to_bytes(_BYTES, "little")
                    lanes = _ARR("H", raw) if _USE_ARR else _UNPACK(raw)
                    raw_eval = (
                        (_SUMPROD(_W2[bucket], map(_SCRELU_GET, lanes)) + _B2[bucket]) * 400
                    ) // 4161600
                    if _IS_RES:
                        psqt = fb.psqt_score
                        eg = (psqt + 0x8000) >> 16
                        mg = psqt - (eg << 16)
                        ph = fb.phase
                        if ph > 24:
                            ph = 24
                        pesto = (mg * ph + eg * (24 - ph)) // 24
                        raw_eval += -pesto if us else pesto
                else:
                    raw_eval = _eval_nnue(fb, -_INF, _INF)
                eht_key[e_i] = key
                eht_val[e_i] = raw_eval
            elif (active_eval := self._active_eval) is not None:
                raw_eval = active_eval(fb, -_INF, _INF)
                eht_key[e_i] = key
                eht_val[e_i] = raw_eval
            elif not is_pv and ply > 0:
                raw_eval = _evaluate(
                    fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp,
                    eht_key, eht_val, alpha, beta,
                )
            else:
                raw_eval = _evaluate(
                    fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp,
                    eht_key, eht_val,
                )
            p_corr_idx = fb.pawn_hash & _CORR_MASK
            corr_eval = raw_eval + (corr_hist_us[p_corr_idx] >> 7)
            if corr_eval >= _MATE_BOUND:
                corr_eval = _MATE_BOUND - 1
            elif corr_eval <= -_MATE_BOUND:
                corr_eval = -_MATE_BOUND + 1
            eval_stack[ply] = corr_eval
            if ply >= 2 and eval_stack[ply - 2] != _NO_EV:
                improving = corr_eval > eval_stack[ply - 2]
            elif ply >= 4 and eval_stack[ply - 4] != _NO_EV:
                improving = corr_eval > eval_stack[ply - 4]
            static_eval = corr_eval

            if not is_pv and ply > 0 and excluded_move == 0:
                if tt_hit and -_MATE_BOUND < tt_score_adj < _MATE_BOUND:
                    if (
                        tt_flag == _TT_EXACT
                        or (tt_flag == _TT_LOWER and tt_score_adj > static_eval)
                        or (tt_flag == _TT_UPPER and tt_score_adj < static_eval)
                    ):
                        static_eval = tt_score_adj

                # 6. Reverse Futility Pruning (RFP) — mate-guarded + improving-adjusted
                if depth <= 4 and -_MATE_BOUND < beta < _MATE_BOUND and -_MATE_BOUND < static_eval < _MATE_BOUND:
                    margin = (95 if improving else 135) * depth
                    if static_eval - margin >= beta:
                        return static_eval - margin

                # 7. Razoring
                if depth <= 2 and -_MATE_BOUND < alpha < _MATE_BOUND:
                    if static_eval + 250 * depth <= alpha:
                        q_sc = self._qsearch(fb, alpha, beta, ply, 0, False)
                        if self.aborted:
                            return 0
                        if q_sc <= alpha:
                            return q_sc

                # 8. Null Move Pruning (zugzwang-safe + verification at low phase / high depth)
                if allow_null and depth >= 3 and static_eval >= beta and -_MATE_BOUND < beta < _MATE_BOUND:
                    us_off = 6 if us else 0
                    bb = fb.bb
                    if bb[us_off + 1] | bb[us_off + 2] | bb[us_off + 3] | bb[us_off + 4]:
                        r_null = 3 + (depth >> 2)
                        null_undo = fb.make_null_move()
                        n_score = -self._negamax(
                            fb,
                            depth - 1 - r_null,
                            -beta,
                            -beta + 1,
                            ply + 1,
                            False,
                            -1,
                            ext_used,
                            False,
                            0,
                        )
                        fb.unmake_null_move(null_undo)
                        if self.aborted:
                            return 0
                        if n_score >= beta:
                            if fb.phase <= 4 or depth >= 10:
                                v_score = self._negamax(
                                    fb,
                                    depth - 1 - r_null,
                                    beta - 1,
                                    beta,
                                    ply,
                                    False,
                                    prev_idx,
                                    ext_used,
                                    False,
                                    0,
                                )
                                if self.aborted:
                                    return 0
                                if v_score >= beta:
                                    return beta if v_score >= _MATE_BOUND else v_score
                            else:
                                return beta if n_score >= _MATE_BOUND else n_score

                # 8b. ProbCut (non-PV, non-check, depth >= 5; reuses captures in Stage 1)
                if depth >= 5 and -(_MATE_BOUND - 300) < beta < (_MATE_BOUND - 300):
                    pc_beta = beta + 180
                    if not (tt_hit and tt_d >= depth - 3 and tt_score_adj < pc_beta):
                        pc_cut, pc_caps = self._probcut(fb, depth, pc_beta, static_eval, ply, ext_used, key)
                        if self.aborted:
                            return 0
                        if pc_cut:
                            return pc_beta

        # 9. Internal Iterative Reduction (IIR)
        if depth >= 4 and tt_move == 0 and excluded_move == 0:
            depth -= 1

        b = fb.board
        hist_us = self.history[us]
        make_move = fb.make_move
        unmake_move = fb.unmake_move
        is_attacked = fb.is_attacked
        king_sq = fb.king_sq

        best_score = -_INF
        best_move = 0
        legal_cnt = 0
        quiet_count = 0
        quiets_tried: list[int] | None = None
        caps_tried: list[int] | None = None
        tt_tried = 0

        # 10a. Fast TT-move-first before any move generation (+ Singular Extensions / Multi-Cut)
        if ply > 0 and excluded_move == 0 and tt_move != 0 and fb.is_fast_pseudo_legal(tt_move):
            tt_tried = tt_move
            f = tt_move & 63
            t = (tt_move >> 6) & 63
            fl = tt_move >> 12
            is_tactical = (fl & 12) != 0
            is_cap = (fl & 4) != 0
            moved_piece = b[f]
            cap_pt = (0 if fl == 5 else _PT_OF[b[t]]) if is_cap else 0
            undo = make_move(tt_move)
            if not is_attacked(king_sq[us], them):
                se_ext = 0
                if (
                    depth >= 8
                    and tt_hit
                    and tt_d >= depth - 3
                    and (tt_flag == _TT_LOWER or tt_flag == _TT_EXACT)
                    and -_MATE_BOUND < tt_score_adj < _MATE_BOUND
                    and ext_used < 8
                ):
                    unmake_move(tt_move, undo)
                    se_ext, mc_sc = self._singular_ext(
                        fb, depth, beta, ply, prev_idx, ext_used, in_check, is_pv, tt_move, tt_score_adj
                    )
                    if self.aborted:
                        return 0
                    if se_ext == -99:
                        return mc_sc
                    undo = make_move(tt_move)

                legal_cnt = 1
                next_prev_idx = (moved_piece << 6) | t
                if not is_tactical:
                    quiets_tried = [tt_move]
                    quiet_count = 1
                elif is_cap:
                    caps_tried = [(next_prev_idx << 3) | cap_pt]
                gives_check = is_attacked(king_sq[them], us)
                score = -self._negamax(
                    fb,
                    depth - 1 + se_ext,
                    -beta,
                    -alpha,
                    ply + 1,
                    True,
                    next_prev_idx,
                    ext_used + se_ext,
                    gives_check,
                    0,
                )
                unmake_move(tt_move, undo)
                if self.aborted:
                    return 0
                best_score = score
                best_move = tt_move
                if score > alpha:
                    alpha = score
                    if is_pv:
                        pv_row = self.pv_table[ply]
                        child_row = self.pv_table[ply + 1]
                        c_len = self.pv_len[ply + 1]
                        pv_row[0] = tt_move
                        for i in range(c_len):
                            pv_row[i + 1] = child_row[i]
                        self.pv_len[ply] = c_len + 1
                    if score >= beta:
                        bonus = depth * depth * 16
                        if bonus > 2048:
                            bonus = 2048
                        if not is_tactical:
                            if tt_move != self.killer1[ply]:
                                self.killer2[ply] = self.killer1[ply]
                                self.killer1[ply] = tt_move
                            if prev_idx >= 0:
                                self.countermove[prev_idx] = tt_move
                                cont_hist = self.cont_hist
                                ch_row = cont_hist[prev_idx]
                                if ch_row is None:
                                    ch_row = [0] * 768
                                    cont_hist[prev_idx] = ch_row
                                hv = ch_row[next_prev_idx]
                                ch_row[next_prev_idx] = hv + bonus - (hv * bonus) // 16384
                            if prev2_idx >= 0:
                                cont2_hist = self.cont2_hist
                                ch2_row = cont2_hist[prev2_idx]
                                if ch2_row is None:
                                    ch2_row = [0] * 768
                                    cont2_hist[prev2_idx] = ch2_row
                                hv = ch2_row[next_prev_idx]
                                ch2_row[next_prev_idx] = hv + bonus - (hv * bonus) // 16384
                            h_idx = (f << 6) | t
                            hv = hist_us[h_idx]
                            hist_us[h_idx] = hv + bonus - (hv * bonus) // 16384
                            if not in_check and -_MATE_BOUND < score < _MATE_BOUND and score > corr_eval:
                                w = depth * depth + (depth << 1) + 1
                                if w > 128:
                                    w = 128
                                err = score - raw_eval
                                if err > 256:
                                    err = 256
                                elif err < -256:
                                    err = -256
                                hv = (corr_hist_us[p_corr_idx] * (256 - w) + (err << 7) * w) >> 8
                                if hv > 24576:
                                    hv = 24576
                                elif hv < -24576:
                                    hv = -24576
                                corr_hist_us[p_corr_idx] = hv
                        elif is_cap:
                            cap_hist = self.cap_hist
                            h_idx = (next_prev_idx << 3) | cap_pt
                            hv = cap_hist[h_idx]
                            cap_hist[h_idx] = hv + bonus - (hv * bonus) // 16384
                        self._tt_store(key, tt_move, score, depth, _TT_LOWER, ply)
                        return score
            else:
                unmake_move(tt_move, undo)

        cont_hist = self.cont_hist
        ch_row = cont_hist[prev_idx] if prev_idx >= 0 else None
        cont2_hist = self.cont2_hist
        ch2_row = cont2_hist[prev2_idx] if prev2_idx >= 0 else None
        cap_hist = self.cap_hist

        # Lazy pin_mask & dc_masks: computed at most once ONLY if move #1 doesn't cut off (or Stage 3/4)
        ek = king_sq[them]
        opp_pre_check = (ply == 0) and is_attacked(ek, us)
        masks_ready = False
        pin_mask = 0
        dc_q = 0
        dc_masks: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)

        k1 = self.killer1[ply]
        k2 = self.killer2[ply]
        cm = self.countermove[prev_idx] if prev_idx >= 0 else 0

        priors_here: dict[int, float] | None = None
        if ply == 0 and self.root_prior_mv:
            priors_here = self.root_prior_mv
        elif ply == 1 and self.ply1_prior_mv:
            priors_here = self.ply1_prior_mv.get(self.root_move_at_ply0)

        lmp_limit = (3 + depth * depth) if improving else (3 + (depth * depth) // 2)
        fp_margin = (120 if improving else 90) * depth
        hlp_sc_thresh = 5000 + ((-2500 * depth) >> 4)
        alpha_not_mate = -_MATE_BOUND < alpha < _MATE_BOUND

        bad_captures: list[int] | None = None
        cutoff = False
        tried_k1 = 0
        tried_k2 = 0
        tried_cm = 0

        # 10b. Staged Move Generation:
        # At ply == 0 (single root node): full gen_moves() for unified neural prior ordering.
        # At ply > 0: Stage 1 captures -> Stage 2 k1/k2/cm (zero quiet gen on cutoff!) -> Stage 3 quiets -> Stage 4 bad_captures.
        stages = (0, 4) if ply == 0 else (1, 2, 3, 4)

        for stage in stages:
            if cutoff:
                break

            if stage == 0:
                moves = fb.gen_moves()
                seq: list[int] = []
                append_s = seq.append
                for mv in moves:
                    if mv == excluded_move:
                        continue
                    if mv == tt_move:
                        sc = 16000
                    else:
                        fl = mv >> 12
                        f = mv & 63
                        t = (mv >> 6) & 63
                        if fl & 4:
                            v_pt = 0 if fl == 5 else _PT_OF[b[t]]
                            v_mvv = _MVV_VAL[v_pt]
                            a_p = b[f]
                            if fl == 15:
                                v_mvv += 80
                            sc = 12000 + v_mvv * 16 - _MVV_VAL[_PT_OF[a_p]] + (cap_hist[(a_p << 9) | (t << 3) | v_pt] >> 6)
                        elif fl == 11:
                            sc = 13500
                        elif fl & 8:
                            sc = 1000 + (fl & 3) * 100
                        elif mv == k1:
                            sc = 11500
                        elif mv == k2:
                            sc = 11400
                        elif mv == cm:
                            sc = 11200
                        else:
                            hv = hist_us[(f << 6) | t] + (ch_row[(b[f] << 6) | t] if ch_row is not None else 0)
                            sc = 5000 + (hv >> 4)
                            if priors_here is not None:
                                pr = priors_here.get(mv)
                                if pr:
                                    sc += int(pr * 3500)
                    append_s((sc << 16) | mv)
                if len(seq) > 1:
                    seq.sort(reverse=True)
                packed = True
            elif stage == 1:
                caps = pc_caps if pc_caps is not None else fb.gen_captures()
                if not caps:
                    continue
                if len(caps) == 1:
                    c0 = caps[0]
                    if c0 == tt_tried or c0 == excluded_move:
                        continue
                    seq = caps
                    packed = False
                else:
                    seq = []
                    append_s = seq.append
                    for mv in caps:
                        if mv == tt_tried or mv == excluded_move:
                            continue
                        if mv == tt_move:
                            sc = 16000
                        else:
                            fl = mv >> 12
                            if fl & 4:
                                f = mv & 63
                                t = (mv >> 6) & 63
                                v_pt = 0 if fl == 5 else _PT_OF[b[t]]
                                v_mvv = _MVV_VAL[v_pt]
                                a_p = b[f]
                                if fl == 15:
                                    v_mvv += 80
                                sc = 12000 + v_mvv * 16 - _MVV_VAL[_PT_OF[a_p]] + (cap_hist[(a_p << 9) | (t << 3) | v_pt] >> 6)
                            else:
                                sc = 13500
                        append_s((sc << 16) | mv)
                    if not seq:
                        continue
                    if len(seq) > 1:
                        seq.sort(reverse=True)
                    packed = True
            elif stage == 2:
                seq = []
                is_fpl = fb.is_fast_pseudo_legal
                if k1 != 0 and k1 != tt_tried and k1 != excluded_move and is_fpl(k1):
                    tried_k1 = k1
                    seq.append(k1)
                if k2 != 0 and k2 != tt_tried and k2 != k1 and k2 != excluded_move and is_fpl(k2):
                    tried_k2 = k2
                    seq.append(k2)
                if cm != 0 and cm != tt_tried and cm != k1 and cm != k2 and cm != excluded_move and is_fpl(cm):
                    tried_cm = cm
                    seq.append(cm)
                if not seq:
                    continue
                packed = False
            elif stage == 3:
                quiets = fb.gen_quiets()
                if not quiets:
                    continue
                if not masks_ready:
                    occ_a = fb.occ_all
                    bb = fb.bb
                    if not in_check:
                        my_k = king_sq[us]
                        them_off = 6 if them else 0
                        pin_mask = 0
                        if bb[them_off + 2] | bb[them_off + 4]:
                            bm, bmg, bs, bi, bt = _BE[my_k]
                            pin_mask |= bt[(((occ_a & bm) * bmg) >> bs) & bi]
                        if bb[them_off + 3] | bb[them_off + 4]:
                            rm, rmg, rs, ri, rt = _RE[my_k]
                            pin_mask |= rt[(((occ_a & rm) * rmg) >> rs) & ri]
                    bm, bmg, bs, bi, bt = _BE[ek]
                    dc_b = bt[(((occ_a & bm) * bmg) >> bs) & bi]
                    rm, rmg, rs, ri, rt = _RE[ek]
                    dc_r = rt[(((occ_a & rm) * rmg) >> rs) & ri]
                    dc_q = dc_b | dc_r
                    dc_masks = (_PAWN_ATT[them][ek], _KNIGHT_ATT[ek], dc_b, dc_r, dc_q, 0)
                    masks_ready = True
                prune_all_noncheck = (
                    not is_pv
                    and not in_check
                    and legal_cnt > 0
                    and depth <= 4
                    and priors_here is None
                    and (
                        legal_cnt >= lmp_limit
                        or (depth <= 3 and alpha_not_mate and static_eval + fp_margin <= alpha)
                    )
                )
                seq = []
                append_s = seq.append
                if ch_row is not None and ch2_row is not None:
                    for mv in quiets:
                        if mv == tt_tried or mv == tried_k1 or mv == tried_k2 or mv == tried_cm or mv == excluded_move:
                            continue
                        fl = mv >> 12
                        f = mv & 63
                        t = (mv >> 6) & 63
                        if prune_all_noncheck and fl <= 1:
                            if ((dc_masks[_PT_OF[b[f]]] & (1 << t)) == 0) and ((dc_q & (1 << f)) == 0):
                                continue
                        if mv == tt_move:
                            sc = 16000
                        elif fl & 8:
                            sc = 1000 + (fl & 3) * 100
                        elif mv == k1:
                            sc = 11500
                        elif mv == k2:
                            sc = 11400
                        elif mv == cm:
                            sc = 11200
                        else:
                            pc_to = (b[f] << 6) | t
                            sc = 5000 + ((hist_us[(f << 6) | t] + ch_row[pc_to] + (ch2_row[pc_to] >> 1)) >> 4)
                            if priors_here is not None:
                                pr = priors_here.get(mv)
                                if pr:
                                    sc += int(pr * 3500)
                        append_s((sc << 16) | mv)
                elif ch_row is not None:
                    for mv in quiets:
                        if mv == tt_tried or mv == tried_k1 or mv == tried_k2 or mv == tried_cm or mv == excluded_move:
                            continue
                        fl = mv >> 12
                        f = mv & 63
                        t = (mv >> 6) & 63
                        if prune_all_noncheck and fl <= 1:
                            if ((dc_masks[_PT_OF[b[f]]] & (1 << t)) == 0) and ((dc_q & (1 << f)) == 0):
                                continue
                        if mv == tt_move:
                            sc = 16000
                        elif fl & 8:
                            sc = 1000 + (fl & 3) * 100
                        elif mv == k1:
                            sc = 11500
                        elif mv == k2:
                            sc = 11400
                        elif mv == cm:
                            sc = 11200
                        else:
                            sc = 5000 + ((hist_us[(f << 6) | t] + ch_row[(b[f] << 6) | t]) >> 4)
                            if priors_here is not None:
                                pr = priors_here.get(mv)
                                if pr:
                                    sc += int(pr * 3500)
                        append_s((sc << 16) | mv)
                elif ch2_row is not None:
                    for mv in quiets:
                        if mv == tt_tried or mv == tried_k1 or mv == tried_k2 or mv == tried_cm or mv == excluded_move:
                            continue
                        fl = mv >> 12
                        f = mv & 63
                        t = (mv >> 6) & 63
                        if prune_all_noncheck and fl <= 1:
                            if ((dc_masks[_PT_OF[b[f]]] & (1 << t)) == 0) and ((dc_q & (1 << f)) == 0):
                                continue
                        if mv == tt_move:
                            sc = 16000
                        elif fl & 8:
                            sc = 1000 + (fl & 3) * 100
                        elif mv == k1:
                            sc = 11500
                        elif mv == k2:
                            sc = 11400
                        elif mv == cm:
                            sc = 11200
                        else:
                            sc = 5000 + ((hist_us[(f << 6) | t] + (ch2_row[(b[f] << 6) | t] >> 1)) >> 4)
                            if priors_here is not None:
                                pr = priors_here.get(mv)
                                if pr:
                                    sc += int(pr * 3500)
                        append_s((sc << 16) | mv)
                else:
                    for mv in quiets:
                        if mv == tt_tried or mv == tried_k1 or mv == tried_k2 or mv == tried_cm or mv == excluded_move:
                            continue
                        fl = mv >> 12
                        f = mv & 63
                        t = (mv >> 6) & 63
                        if prune_all_noncheck and fl <= 1:
                            if ((dc_masks[_PT_OF[b[f]]] & (1 << t)) == 0) and ((dc_q & (1 << f)) == 0):
                                continue
                        if mv == tt_move:
                            sc = 16000
                        elif fl & 8:
                            sc = 1000 + (fl & 3) * 100
                        elif mv == k1:
                            sc = 11500
                        elif mv == k2:
                            sc = 11400
                        elif mv == cm:
                            sc = 11200
                        else:
                            sc = 5000 + (hist_us[(f << 6) | t] >> 4)
                            if priors_here is not None:
                                pr = priors_here.get(mv)
                                if pr:
                                    sc += int(pr * 3500)
                        append_s((sc << 16) | mv)
                if not seq:
                    continue
                if len(seq) > 1:
                    seq.sort(reverse=True)
                packed = True
            else:
                if bad_captures is None:
                    break
                seq = bad_captures
                packed = False

            for item in seq:
                mv = (item & 0xFFFF) if packed else item
                if mv == excluded_move:
                    continue
                fl = mv >> 12
                is_tactical = (fl & 12) != 0
                is_cap = (fl & 4) != 0
                f = mv & 63
                t = (mv >> 6) & 63
                moved_piece = b[f]
                moved_pt = _PT_OF[moved_piece]
                cap_pt = (0 if fl == 5 else _PT_OF[b[t]]) if is_cap else 0

                # Lazy SEE: defer losing v < a captures to stage 4 (after quiets)
                if stage <= 1 and is_cap and fl != 15 and mv != tt_move:
                    if _MVV_VAL[cap_pt] < _MVV_VAL[moved_pt] and not _see_ge(fb, mv, 0):
                        if bad_captures is None:
                            bad_captures = [mv]
                        else:
                            bad_captures.append(mv)
                        continue

                # Pre-make LMP, Futility, History Leaf Pruning, and SEE pruning (skips make_move + unmake_move!)
                if not is_pv and ply > 0 and not in_check and legal_cnt > 0:
                    if stage == 3:
                        if (
                            not is_tactical
                            and depth <= 4
                            and fl <= 1
                            and mv != k1
                            and mv != k2
                            and (priors_here is None or priors_here.get(mv, 0.0) < 0.08)
                        ):
                            if (
                                legal_cnt >= lmp_limit
                                or (depth <= 3 and alpha_not_mate and static_eval + fp_margin <= alpha)
                                or (depth <= 3 and quiet_count >= 3 and (item >> 16) < hlp_sc_thresh)
                            ):
                                if ((dc_masks[moved_pt] & (1 << t)) == 0) and ((dc_q & (1 << f)) == 0):
                                    continue
                    elif stage == 4:
                        if depth <= 6:
                            if not masks_ready:
                                occ_a = fb.occ_all
                                bb = fb.bb
                                my_k = king_sq[us]
                                them_off = 6 if them else 0
                                pin_mask = 0
                                if bb[them_off + 2] | bb[them_off + 4]:
                                    bm, bmg, bs, bi, bt = _BE[my_k]
                                    pin_mask |= bt[(((occ_a & bm) * bmg) >> bs) & bi]
                                if bb[them_off + 3] | bb[them_off + 4]:
                                    rm, rmg, rs, ri, rt = _RE[my_k]
                                    pin_mask |= rt[(((occ_a & rm) * rmg) >> rs) & ri]
                                bm, bmg, bs, bi, bt = _BE[ek]
                                dc_b = bt[(((occ_a & bm) * bmg) >> bs) & bi]
                                rm, rmg, rs, ri, rt = _RE[ek]
                                dc_r = rt[(((occ_a & rm) * rmg) >> rs) & ri]
                                dc_q = dc_b | dc_r
                                dc_masks = (_PAWN_ATT[them][ek], _KNIGHT_ATT[ek], dc_b, dc_r, dc_q, 0)
                                masks_ready = True
                            if (
                                ((dc_masks[moved_pt] & (1 << t)) == 0)
                                and ((dc_q & (1 << f)) == 0)
                                and not _see_ge(fb, mv, -60 * depth)
                            ):
                                continue

                # Lazily compute pin_mask & dc_masks once we reach move #2
                if not masks_ready and legal_cnt >= 1:
                    occ_a = fb.occ_all
                    bb = fb.bb
                    if not in_check:
                        my_k = king_sq[us]
                        them_off = 6 if them else 0
                        pin_mask = 0
                        if bb[them_off + 2] | bb[them_off + 4]:
                            bm, bmg, bs, bi, bt = _BE[my_k]
                            pin_mask |= bt[(((occ_a & bm) * bmg) >> bs) & bi]
                        if bb[them_off + 3] | bb[them_off + 4]:
                            rm, rmg, rs, ri, rt = _RE[my_k]
                            pin_mask |= rt[(((occ_a & rm) * rmg) >> rs) & ri]
                    bm, bmg, bs, bi, bt = _BE[ek]
                    dc_b = bt[(((occ_a & bm) * bmg) >> bs) & bi]
                    rm, rmg, rs, ri, rt = _RE[ek]
                    dc_r = rt[(((occ_a & rm) * rmg) >> rs) & ri]
                    dc_q = dc_b | dc_r
                    dc_masks = (_PAWN_ATT[them][ek], _KNIGHT_ATT[ek], dc_b, dc_r, dc_q, 0)
                    masks_ready = True

                undo = make_move(mv)
                if (not masks_ready) or in_check or moved_pt == 5 or fl == 5 or (pin_mask & (1 << f)):
                    if is_attacked(king_sq[us], them):
                        unmake_move(mv, undo)
                        continue

                # Singular Extension for non-fast-pseudo-legal TT moves (e.g. promotions, castling, EP)
                se_ext = 0
                if (
                    mv == tt_move
                    and ply > 0
                    and excluded_move == 0
                    and depth >= 8
                    and tt_hit
                    and tt_d >= depth - 3
                    and (tt_flag == _TT_LOWER or tt_flag == _TT_EXACT)
                    and -_MATE_BOUND < tt_score_adj < _MATE_BOUND
                    and ext_used < 8
                ):
                    unmake_move(mv, undo)
                    se_ext, mc_sc = self._singular_ext(
                        fb, depth, beta, ply, prev_idx, ext_used, in_check, is_pv, tt_move, tt_score_adj
                    )
                    if self.aborted:
                        return 0
                    if se_ext == -99:
                        return mc_sc
                    undo = make_move(mv)

                if masks_ready and (not opp_pre_check) and (fl <= 1 or fl == 4):
                    if dc_masks[moved_pt] & (1 << t):
                        gives_check = True
                    elif dc_q & (1 << f):
                        gives_check = is_attacked(ek, us)
                    else:
                        gives_check = False
                else:
                    gives_check = is_attacked(ek, us)

                if ply == 0:
                    self.root_move_at_ply0 = mv

                legal_cnt += 1
                next_prev_idx = (moved_piece << 6) | t
                if not is_tactical:
                    quiet_count += 1
                    if quiets_tried is None:
                        quiets_tried = [mv]
                    else:
                        quiets_tried.append(mv)
                elif is_cap:
                    h_idx = (next_prev_idx << 3) | cap_pt
                    if caps_tried is None:
                        caps_tried = [h_idx]
                    else:
                        caps_tried.append(h_idx)

                new_depth = depth - 1 + se_ext
                new_ext = ext_used + se_ext

                # PVS + History/ContHist/Improving LMR
                if legal_cnt == 1:
                    score = -self._negamax(
                        fb, new_depth, -beta, -alpha, ply + 1, True, next_prev_idx, new_ext, gives_check, 0
                    )
                else:
                    red = 0
                    if (
                        depth >= 3
                        and legal_cnt >= 3
                        and not is_tactical
                        and not in_check
                        and not gives_check
                    ):
                        d_i = 63 if depth > 63 else depth
                        m_i = 63 if legal_cnt > 63 else legal_cnt
                        red = _LMR_TABLE[d_i][m_i]
                        if is_pv:
                            red -= 1
                        if not improving:
                            red += 1
                        if mv == k1 or mv == k2 or mv == cm:
                            red -= 1
                            hv = (
                                hist_us[(f << 6) | t]
                                + (ch_row[next_prev_idx] if ch_row is not None else 0)
                                + ((ch2_row[next_prev_idx] >> 1) if ch2_row is not None else 0)
                            )
                        elif stage == 3 and priors_here is None:
                            hv = ((item >> 16) - 5000) << 4
                        else:
                            hv = (
                                hist_us[(f << 6) | t]
                                + (ch_row[next_prev_idx] if ch_row is not None else 0)
                                + ((ch2_row[next_prev_idx] >> 1) if ch2_row is not None else 0)
                            )
                        red -= (hv >> 14) if hv >= 0 else -((-hv) >> 14)
                        if red < 0:
                            red = 0
                        elif red > depth - 2:
                            red = depth - 2
                    elif (
                        stage == 4
                        and not is_pv
                        and depth >= 4
                        and legal_cnt >= 3
                        and not in_check
                        and not gives_check
                    ):
                        red = 1

                    score = -self._negamax(
                        fb, new_depth - red, -alpha - 1, -alpha, ply + 1, True, next_prev_idx, new_ext, gives_check, 0
                    )
                    if red > 0 and score > alpha and not self.aborted:
                        score = -self._negamax(
                            fb, new_depth, -alpha - 1, -alpha, ply + 1, True, next_prev_idx, new_ext, gives_check, 0
                        )
                    if score > alpha and score < beta and not self.aborted:
                        score = -self._negamax(
                            fb, new_depth, -beta, -alpha, ply + 1, True, next_prev_idx, new_ext, gives_check, 0
                        )

                unmake_move(mv, undo)
                if self.aborted:
                    return 0

                if ply == 0:
                    self.iter_root_scores[mv] = score
                    if score > alpha and score < beta:
                        self.iter_root_exact.add(mv)

                if score > best_score:
                    best_score = score
                    best_move = mv
                    if score > alpha:
                        alpha = score
                        alpha_not_mate = -_MATE_BOUND < alpha < _MATE_BOUND
                        if is_pv:
                            pv_row = self.pv_table[ply]
                            child_row = self.pv_table[ply + 1]
                            c_len = self.pv_len[ply + 1]
                            pv_row[0] = mv
                            for i in range(c_len):
                                pv_row[i + 1] = child_row[i]
                            self.pv_len[ply] = c_len + 1

                        if score >= beta:
                            bonus = depth * depth * 16
                            if bonus > 2048:
                                bonus = 2048
                            if not is_tactical:
                                if mv != self.killer1[ply]:
                                    self.killer2[ply] = self.killer1[ply]
                                    self.killer1[ply] = mv
                                if prev_idx >= 0:
                                    self.countermove[prev_idx] = mv
                                    if ch_row is None:
                                        ch_row = [0] * 768
                                        cont_hist[prev_idx] = ch_row
                                    hv = ch_row[next_prev_idx]
                                    ch_row[next_prev_idx] = hv + bonus - (hv * bonus) // 16384
                                if prev2_idx >= 0:
                                    if ch2_row is None:
                                        ch2_row = [0] * 768
                                        cont2_hist[prev2_idx] = ch2_row
                                    hv = ch2_row[next_prev_idx]
                                    ch2_row[next_prev_idx] = hv + bonus - (hv * bonus) // 16384
                                h_idx = (f << 6) | t
                                hv = hist_us[h_idx]
                                hist_us[h_idx] = hv + bonus - (hv * bonus) // 16384
                                if quiets_tried is not None and len(quiets_tried) > 1:
                                    for qmv in quiets_tried[:-1]:
                                        f = qmv & 63
                                        t = (qmv >> 6) & 63
                                        h_idx = (f << 6) | t
                                        hv = hist_us[h_idx]
                                        hist_us[h_idx] = hv - bonus - (hv * bonus) // 16384
                                        if ch_row is not None or ch2_row is not None:
                                            pc_to = (b[f] << 6) | t
                                            if ch_row is not None:
                                                hv = ch_row[pc_to]
                                                ch_row[pc_to] = hv - bonus - (hv * bonus) // 16384
                                            if ch2_row is not None:
                                                hv = ch2_row[pc_to]
                                                ch2_row[pc_to] = hv - bonus - (hv * bonus) // 16384
                                if caps_tried is not None:
                                    for h_idx in caps_tried:
                                        hv = cap_hist[h_idx]
                                        cap_hist[h_idx] = hv - bonus - (hv * bonus) // 16384
                            elif is_cap:
                                h_idx = (next_prev_idx << 3) | cap_pt
                                hv = cap_hist[h_idx]
                                cap_hist[h_idx] = hv + bonus - (hv * bonus) // 16384
                                if caps_tried is not None and len(caps_tried) > 1:
                                    for h_idx in caps_tried[:-1]:
                                        hv = cap_hist[h_idx]
                                        cap_hist[h_idx] = hv - bonus - (hv * bonus) // 16384
                            cutoff = True
                            break

        if legal_cnt == 0:
            if excluded_move != 0:
                return alpha
            return (-_MATE + ply) if in_check else 0

        if excluded_move != 0:
            return best_score

        if best_score <= orig_alpha:
            flag = _TT_UPPER
        elif best_score >= beta:
            flag = _TT_LOWER
        else:
            flag = _TT_EXACT

        # Update Pawn-Hash Static Eval Correction History on quiet / no-move non-mate results
        if (
            not in_check
            and -_MATE_BOUND < best_score < _MATE_BOUND
            and (best_move == 0 or ((best_move >> 12) & 12) == 0)
            and (
                flag == _TT_EXACT
                or (flag == _TT_LOWER and best_score > corr_eval)
                or (flag == _TT_UPPER and best_score < corr_eval)
            )
        ):
            w = depth * depth + (depth << 1) + 1
            if w > 128:
                w = 128
            err = best_score - raw_eval
            if err > 256:
                err = 256
            elif err < -256:
                err = -256
            hv = (corr_hist_us[p_corr_idx] * (256 - w) + (err << 7) * w) >> 8
            if hv > 24576:
                hv = 24576
            elif hv < -24576:
                hv = -24576
            corr_hist_us[p_corr_idx] = hv

        old_k = tt_key_a[idx]
        old_d = tt_depth_a[idx]
        age = self.age
        if (
            old_k == 0
            or (tt_fa_a[idx] >> 2) != age
            or (old_k == key and (flag == _TT_EXACT or depth >= old_d - 2))
            or (depth + (2 if flag == _TT_EXACT else 0) >= old_d)
        ):
            tt_key_a[idx] = key
            if best_move != 0 or old_k != key:
                tt_move_a[idx] = best_move
            tt_score_a[idx] = (
                (best_score + ply) if best_score > _MATE_BOUND
                else ((best_score - ply) if best_score < -_MATE_BOUND else best_score)
            )
            tt_depth_a[idx] = depth
            tt_fa_a[idx] = (age << 2) | flag
        elif old_k == key and best_move != 0 and tt_move_a[idx] == 0:
            tt_move_a[idx] = best_move
        return best_score

    def _extract_tt_line(self, fb: FastBoard, max_plies: int) -> list[int]:
        """Follow TT moves from ``fb`` up to ``max_plies``, verifying legality."""
        line: list[int] = []
        seen: set[int] = set()
        undos: list[tuple[int, tuple[int, int, int, int, int, int, int, int, int, int, int, int]]] = []
        for _ in range(max_plies):
            key = fb.zobrist
            if key in seen:
                break
            seen.add(key)
            idx = key & self.tt_mask
            if self.tt_key[idx] != key:
                break
            mv = self.tt_move[idx]
            if mv == 0:
                break
            legal_moves = fb.gen_legal_moves()
            if mv not in legal_moves:
                break
            line.append(mv)
            undo = fb.make_move(mv)
            undos.append((mv, undo))
        for mv, undo in reversed(undos):
            fb.unmake_move(mv, undo)
        return line

    def _build_root_children(
        self,
        board: chess.Board,
        fb: FastBoard,
        legal_moves: list[int],
        best_mv: int,
        best_score: int,
        best_pv_mvs: list[int],
        root_priors: dict[str, float] | None,
        ply1_priors: dict[str, dict[str, float]] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Build ``root_children`` (depth <= 4) and ``eval_by_uci`` matching app.py."""
        rp = root_priors or {}
        p1p = ply1_priors or {}
        eval_by_uci: dict[str, str] = {}

        # Order candidate root moves: best_mv first, then exact scores, then searched score / prior
        def sort_key(mv: int) -> tuple[int, int, int, float]:
            is_best = 1 if mv == best_mv else 0
            is_ex = 1 if mv in self.root_exact else 0
            sc = self.root_scores.get(mv, -INF)
            pr = rp.get(move_to_uci(mv), 0.0)
            return (is_best, is_ex, sc, pr)

        ordered = sorted(legal_moves, key=sort_key, reverse=True)
        root_children: list[dict[str, Any]] = []
        work_b = board.copy(stack=False)

        for idx, mv in enumerate(ordered):
            uci = move_to_uci(mv)
            cmv = move_to_chess_move(mv)
            san = work_b.san(cmv)
            raw_sc = self.root_scores.get(mv)
            if mv == best_mv:
                raw_sc = best_score
            if raw_sc is not None:
                ext_cp = _to_external_cp(raw_sc)
                ev_str = _format_ev(ext_cp)
                eval_by_uci[uci] = ev_str
            else:
                ev_str = "+0.00"

            if idx >= 8:
                continue

            prob_pct = max(0, min(100, int(round(float(rp.get(uci, 0.0)) * 100.0))))
            is_pv_root = mv == best_mv

            # Build depth-2..4 PV continuation
            undo = fb.make_move(mv)
            work_b.push(cmv)
            try:
                if is_pv_root and len(best_pv_mvs) > 1:
                    tail_mvs = best_pv_mvs[1:4]
                else:
                    tail_mvs = self._extract_tt_line(fb, 3)

                child_chain: list[dict[str, Any]] = []
                cur_parent_list = child_chain
                pushed_tail = 0
                sub_undos: list[tuple[int, tuple[int, int, int, int, int, int, int, int, int, int, int, int]]] = []
                p1_map = p1p.get(uci, {})

                for t_idx, t_mv in enumerate(tail_mvs):
                    t_cmv = move_to_chess_move(t_mv)
                    if t_cmv not in work_b.legal_moves:
                        break
                    t_san = work_b.san(t_cmv)
                    t_uci = t_cmv.uci()
                    ply_num = t_idx + 2  # 2 = you, 3 = mimi, 4 = you
                    who = "mimi" if (ply_num % 2 == 1) else "you"
                    t_prob = (
                        max(0, min(100, int(round(float(p1_map.get(t_uci, 0.0)) * 100.0))))
                        if ply_num == 2
                        else 0
                    )
                    t_undo = fb.make_move(t_mv)
                    sub_undos.append((t_mv, t_undo))
                    work_b.push(t_cmv)
                    pushed_tail += 1

                    # Probe TT score or static eval from Mimi's root perspective
                    t_key = fb.zobrist
                    t_slot = t_key & self.tt_mask
                    if self.tt_key[t_slot] == t_key:
                        raw_t = self.tt_score[t_slot]
                        if raw_t > MATE_BOUND:
                            raw_t -= ply_num
                        elif raw_t < -MATE_BOUND:
                            raw_t += ply_num
                    else:
                        if self._active_eval is not None:
                            raw_t = self._active_eval(fb, -INF, INF)
                        else:
                            raw_t = evaluate_classical(
                                fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp, self.eht_key, self.eht_val
                            )
                    # After ply_num moves, side to move is opponent if ply_num is odd, Mimi if even
                    mimi_raw = -raw_t if (ply_num % 2 == 1) else raw_t
                    node_dict: dict[str, Any] = {
                        "san": t_san,
                        "uci": t_uci,
                        "who": who,
                        "prob": t_prob,
                        "ev": _format_ev(_to_external_cp(mimi_raw)),
                        "pv": is_pv_root,
                        "children": [],
                    }
                    cur_parent_list.append(node_dict)
                    cur_parent_list = node_dict["children"]

                for _ in range(pushed_tail):
                    work_b.pop()
                for s_mv, s_undo in reversed(sub_undos):
                    fb.unmake_move(s_mv, s_undo)
            finally:
                work_b.pop()
                fb.unmake_move(mv, undo)

            root_children.append(
                {
                    "san": san,
                    "uci": uci,
                    "who": "mimi",
                    "prob": prob_pct,
                    "ev": ev_str,
                    "pv": is_pv_root,
                    "children": child_chain,
                }
            )

        return root_children, eval_by_uci

    def search(
        self,
        board: chess.Board,
        root_priors: dict[str, float] | None = None,
        ply1_priors: dict[str, dict[str, float]] | None = None,
        *,
        max_depth: int = 32,
        min_depth: int = 1,
        soft_time_s: float = 2.5,
        hard_time_s: float = 4.0,
        max_nodes: int = 0,
        root_prior_tiebreak_cp: float = 10.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        root_active_experts: list[dict[str, Any]] | None = None,
        search_experts: list[dict[str, Any]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self._reset_heuristics()
        self.t_start = time.perf_counter()
        eff_soft = max(0.01, float(soft_time_s))
        eff_hard = max(eff_soft, float(hard_time_s))
        self.hard_deadline = self.t_start + eff_hard
        self.max_nodes = max(0, int(max_nodes))
        self.cancel_event = cancel_event

        fb = FastBoard.from_chess_board(board)
        self.root_hist_len = len(fb.history_hashes)

        legal_moves = fb.gen_legal_moves()
        if not legal_moves:
            raise ValueError("Board has no legal moves")

        # Map UCI priors -> compact int moves once at root
        uci_to_mv = {move_to_uci(mv): mv for mv in legal_moves}
        self.root_prior_mv = {}
        if root_priors:
            for uci, pr in root_priors.items():
                mv = uci_to_mv.get(uci)
                if mv is not None:
                    self.root_prior_mv[mv] = float(pr)

        self.ply1_prior_mv = {}
        if ply1_priors:
            for r_uci, child_map in ply1_priors.items():
                r_mv = uci_to_mv.get(r_uci)
                if r_mv is None or not child_map:
                    continue
                undo = fb.make_move(r_mv)
                child_legal = {move_to_uci(cmv): cmv for cmv in fb.gen_legal_moves()}
                fb.unmake_move(r_mv, undo)
                mapped: dict[int, float] = {}
                for c_uci, c_pr in child_map.items():
                    c_mv = child_legal.get(c_uci)
                    if c_mv is not None:
                        mapped[c_mv] = float(c_pr)
                if mapped:
                    self.ply1_prior_mv[r_mv] = mapped

        # Precompute root SANs & candidate display order for progress callbacks
        work_b = board.copy(stack=False)
        root_san_by_mv = {mv: work_b.san(move_to_chess_move(mv)) for mv in legal_moves}
        root_uci_by_mv = {mv: move_to_uci(mv) for mv in legal_moves}

        # Instant return on single legal move
        if len(legal_moves) == 1:
            only_mv = legal_moves[0]
            undo = fb.make_move(only_mv)
            opp_legal = fb.gen_legal_moves()
            if not opp_legal:
                only_score = (MATE - 1) if fb.in_check() else 0
            elif (
                fb.halfmove >= 100
                or (fb.phase <= 2 and fb.is_insufficient_material())
                or (fb.halfmove >= 4 and fb.is_repetition(self.root_hist_len))
            ):
                only_score = 0
            else:
                if self._active_eval is not None:
                    only_score = -self._active_eval(fb, -INF, INF)
                else:
                    only_score = -evaluate_classical(
                        fb, self.pht_key, self.pht_mg, self.pht_eg, self.pht_wp, self.pht_bp, self.eht_key, self.eht_val
                    )
            fb.unmake_move(only_mv, undo)
            self.nodes = 1
            self.root_scores[only_mv] = only_score
            self.root_exact.add(only_mv)
            ext_cp = _to_external_cp(only_score)
            elapsed_ms = max(0.01, (time.perf_counter() - self.t_start) * 1000.0)
            root_children, eval_by_uci = self._build_root_children(
                board, fb, legal_moves, only_mv, only_score, [only_mv], root_priors, ply1_priors
            )
            only_uci = root_uci_by_mv[only_mv]
            only_san = root_san_by_mv[only_mv]
            if on_progress is not None:
                on_progress(
                    {
                        "depth": 1,
                        "max_depth": max_depth,
                        "current_uci": None,
                        "current_san": None,
                        "best_uci": only_uci,
                        "best_san": only_san,
                        "eval_cp": round(ext_cp, 1),
                        "pv": [only_san],
                        "pv_uci": [only_uci],
                        "nodes": 1,
                        "ms": round(elapsed_ms, 2),
                        "candidates": [
                            {
                                "uci": only_uci,
                                "san": only_san,
                                "prob": round(float(self.root_prior_mv.get(only_mv, 1.0)), 4),
                                "ev": eval_by_uci.get(only_uci),
                                "status": "best",
                            }
                        ],
                        "active_experts": list(root_active_experts) if root_active_experts else [],
                        "search_experts": list(search_experts) if search_experts else [],
                    }
                )
            return {
                "best_move": move_to_chess_move(only_mv),
                "best_uci": only_uci,
                "score_cp": ext_cp,
                "pv": [only_san],
                "pv_uci": [only_uci],
                "nodes": 1,
                "ab_nodes": 1,
                "qnodes": 0,
                "depth": 1,
                "ms": round(elapsed_ms, 2),
                "nps": round(1000.0 / elapsed_ms, 1),
                "root_children": root_children,
                "eval_by_uci": eval_by_uci,
            }

        best_mv = max(legal_moves, key=lambda m: self.root_prior_mv.get(m, 0.0))
        best_score = 0
        best_pv_mvs: list[int] = [best_mv]
        completed_depth = 0
        prev_best_mv = 0
        best_changed = False
        stable_depths = 0
        prev_best_score = 0
        has_prev_score = False
        legal_set = set(legal_moves)

        max_d = max(1, min(MAX_PLY - 4, int(max_depth)))
        min_d = max(1, min(max_d, int(min_depth)))

        def _pv_mvs_to_san_uci(mvs: list[int]) -> tuple[list[str], list[str]]:
            tb = board.copy(stack=False)
            sans: list[str] = []
            ucis: list[str] = []
            for m in mvs:
                cm = move_to_chess_move(m)
                if cm not in tb.legal_moves:
                    break
                sans.append(tb.san(cm))
                ucis.append(cm.uci())
                tb.push(cm)
            return sans, ucis

        # Iterative Deepening with Aspiration Windows
        root_in_check = fb.in_check()
        for depth in range(1, max_d + 1):
            # Ensure depth 1..min_depth never aborts on soft/hard timer unless cancelled
            saved_deadline = self.hard_deadline
            if depth <= min_d:
                self.hard_deadline = self.t_start + max(eff_hard, 30.0)

            if depth < 4 or abs(best_score) >= MATE_BOUND:
                alpha = -INF
                beta = INF
                delta = 20
            else:
                delta = 20
                alpha = best_score - delta
                beta = best_score + delta

            iter_score = best_score
            while True:
                self.iter_root_scores = {}
                self.iter_root_exact = set()
                iter_score = self._negamax(fb, depth, alpha, beta, 0, True, -1, 0, root_in_check, 0)
                if self.aborted:
                    break
                if iter_score <= alpha:
                    if alpha <= -INF + 100 or delta > 800 or iter_score <= -MATE_BOUND:
                        alpha = -INF
                    else:
                        alpha = max(-INF, (iter_score if iter_score < alpha else alpha) - delta)
                        delta += (delta >> 1) + 12
                elif iter_score >= beta:
                    if beta >= INF - 100 or delta > 800 or iter_score >= MATE_BOUND:
                        beta = INF
                    else:
                        beta = min(INF, (iter_score if iter_score > beta else beta) + delta)
                        delta += (delta >> 1) + 12
                else:
                    break

            self.hard_deadline = saved_deadline

            if self.aborted:
                # Never let aborted partial iterations pollute completed depth root_scores.
                # On depth-1 abort, prefer pv_table[0][0] if available.
                if completed_depth == 0:
                    pv_l0 = self.pv_len[0]
                    if pv_l0 > 0 and self.pv_table[0][0] in legal_set:
                        best_mv = self.pv_table[0][0]
                        best_score = self.iter_root_scores.get(best_mv, best_score)
                        best_pv_mvs = self.pv_table[0][:pv_l0]
                        self.root_scores = dict(self.iter_root_scores)
                        self.root_exact = set(self.iter_root_exact)
                        completed_depth = 1
                    elif self.iter_root_scores:
                        best_mv = max(self.iter_root_scores, key=lambda m: self.iter_root_scores[m])
                        best_score = self.iter_root_scores[best_mv]
                        best_pv_mvs = [best_mv]
                        self.root_scores = dict(self.iter_root_scores)
                        self.root_exact = set(self.iter_root_exact)
                        completed_depth = 1
                break

            # Extract PV & apply verified neural tie-break among near-tied root moves
            pv_l = self.pv_len[0]
            if pv_l > 0 and self.pv_table[0][0] in legal_set:
                cand_mv = self.pv_table[0][0]
                cand_pv = self.pv_table[0][:pv_l]
            else:
                cand_mv = best_mv
                cand_pv = [best_mv]
            self.iter_root_scores[cand_mv] = iter_score
            self.iter_root_exact.add(cand_mv)

            # Verified neural tie-break at root (non-mate only; NEVER trusts PVS fail-low bounds!)
            if (
                root_prior_tiebreak_cp > 0.0
                and self.root_prior_mv
                and abs(iter_score) < MATE_BOUND
                and len(legal_moves) > 1
            ):
                base_pr = self.root_prior_mv.get(cand_mv, 0.0)
                base_rank = float(iter_score) + root_prior_tiebreak_cp * base_pr
                chosen_mv = cand_mv
                chosen_sc = iter_score
                tb_int = int(root_prior_tiebreak_cp)
                # Only moves with strictly higher neural prior than cand_mv can beat base_rank
                tb_cands = [
                    m for m in legal_moves
                    if m != cand_mv and self.root_prior_mv.get(m, 0.0) > base_pr
                ]
                tb_cands.sort(key=lambda m: self.root_prior_mv.get(m, 0.0), reverse=True)
                for m in tb_cands:
                    pr_m = self.root_prior_mv.get(m, 0.0)
                    # Minimum true score needed for m to beat current base_rank AND stay within tiebreak_cp
                    min_rank_sc = int(math.floor(base_rank - root_prior_tiebreak_cp * pr_m)) + 1
                    needed_sc = max(iter_score - tb_int, min_rank_sc)
                    if needed_sc > iter_score:
                        continue
                    raw_sc = self.iter_root_scores.get(m)
                    if m in self.iter_root_exact and raw_sc is not None:
                        v_sc = raw_sc
                    else:
                        # Upper bound already strictly below needed_sc -> cannot qualify
                        if raw_sc is not None and raw_sc < needed_sc:
                            continue
                        # Verify true score via narrow-window search [needed_sc - 1, iter_score + 1]
                        if self._check_limits():
                            break
                        self.root_move_at_ply0 = m
                        mf = m & 63
                        mt = (m >> 6) & 63
                        mp = fb.board[mf]
                        m_undo = fb.make_move(m)
                        m_check = fb.in_check()
                        if depth <= 1:
                            v_sc = -self._qsearch(fb, -(iter_score + 1), -(needed_sc - 1), 1, 0, m_check)
                        else:
                            v_sc = -self._negamax(
                                fb, depth - 1, -(iter_score + 1), -(needed_sc - 1), 1, True, (mp << 6) | mt, 0, m_check, 0
                            )
                        fb.unmake_move(m, m_undo)
                        if self.aborted:
                            break
                        if v_sc >= needed_sc and v_sc <= iter_score:
                            self.iter_root_scores[m] = v_sc
                            self.iter_root_exact.add(m)
                        else:
                            self.iter_root_scores[m] = min(raw_sc, v_sc) if raw_sc is not None else v_sc
                            continue
                    if abs(v_sc) >= MATE_BOUND or v_sc < needed_sc:
                        continue
                    r_sc = float(v_sc) + root_prior_tiebreak_cp * pr_m
                    if r_sc > base_rank:
                        base_rank = r_sc
                        chosen_mv = m
                        chosen_sc = v_sc

                # Clear any abort triggered strictly during optional tie-break verification
                tb_aborted = self.aborted
                if tb_aborted:
                    self.aborted = False
                elif chosen_mv != cand_mv:
                    cand_mv = chosen_mv
                    iter_score = chosen_sc
                    undo = fb.make_move(cand_mv)
                    cand_pv = [cand_mv, *self._extract_tt_line(fb, depth - 1)]
                    fb.unmake_move(cand_mv, undo)

            # Commit completed iteration snapshot
            self.root_scores = dict(self.iter_root_scores)
            self.root_exact = set(self.iter_root_exact)
            best_changed = prev_best_mv != 0 and cand_mv != prev_best_mv
            if prev_best_mv != 0 and cand_mv == prev_best_mv:
                stable_depths += 1
            else:
                stable_depths = 1
            score_drop = (
                (prev_best_score - iter_score)
                if (has_prev_score and abs(prev_best_score) < MATE_BOUND and abs(iter_score) < MATE_BOUND)
                else 0
            )
            prev_best_score = iter_score
            has_prev_score = True
            prev_best_mv = cand_mv
            best_mv = cand_mv
            best_score = iter_score
            best_pv_mvs = list(cand_pv)
            completed_depth = depth

            # Progress callback
            if on_progress is not None:
                pv_sans, pv_ucis = _pv_mvs_to_san_uci(best_pv_mvs)
                ext_cp = _to_external_cp(best_score)
                elapsed_ms = (time.perf_counter() - self.t_start) * 1000.0
                top_cands = sorted(
                    legal_moves,
                    key=lambda m: (
                        1 if m == best_mv else 0,
                        1 if m in self.root_exact else 0,
                        self.root_scores.get(m, -INF),
                        self.root_prior_mv.get(m, 0.0),
                    ),
                    reverse=True,
                )[:6]
                cands_snap = []
                for cm in top_cands:
                    cuci = root_uci_by_mv[cm]
                    csc = self.root_scores.get(cm)
                    cands_snap.append(
                        {
                            "uci": cuci,
                            "san": root_san_by_mv[cm],
                            "prob": round(float(self.root_prior_mv.get(cm, 0.0)), 4),
                            "ev": _format_ev(_to_external_cp(csc)) if csc is not None else None,
                            "status": "best" if cm == best_mv else ("done" if csc is not None else "pending"),
                        }
                    )
                on_progress(
                    {
                        "depth": completed_depth,
                        "max_depth": max_d,
                        "current_uci": None,
                        "current_san": None,
                        "best_uci": root_uci_by_mv[best_mv],
                        "best_san": root_san_by_mv[best_mv],
                        "eval_cp": round(ext_cp, 1),
                        "pv": pv_sans,
                        "pv_uci": pv_ucis,
                        "nodes": self.nodes + self.qnodes,
                        "ms": round(elapsed_ms, 2),
                        "candidates": cands_snap,
                        "active_experts": list(root_active_experts) if root_active_experts else [],
                        "search_experts": list(search_experts) if search_experts else [],
                    }
                )

            # Early exit on forced mate (once min_depth satisfied)
            if depth >= min_d and abs(best_score) >= MATE_BOUND:
                mate_plies = MATE - abs(best_score)
                if depth >= mate_plies:
                    break

            # Smarter dynamic soft time management:
            # - Extend up to min(hard, 1.45 * soft) when best move changed or score dropped > 35 cp
            # - Stop early at 0.60 * soft when best move stayed stable >= 4 depths with <= 25 cp drop
            elapsed_s = time.perf_counter() - self.t_start
            if best_changed or score_drop > 35:
                soft_limit = min(eff_hard, eff_soft * 1.45)
            elif stable_depths >= 4 and depth >= 6 and score_drop <= 25:
                soft_limit = eff_soft * 0.60
            else:
                soft_limit = eff_soft
            if depth >= min_d and elapsed_s >= soft_limit:
                break
            if self.max_nodes > 0 and (self.nodes + self.qnodes) >= self.max_nodes:
                break

        elapsed_s = max(1e-6, time.perf_counter() - self.t_start)
        total_nodes = self.nodes + self.qnodes
        pv_sans, pv_ucis = _pv_mvs_to_san_uci(best_pv_mvs)
        if not pv_ucis:
            pv_sans = [root_san_by_mv[best_mv]]
            pv_ucis = [root_uci_by_mv[best_mv]]

        root_children, eval_by_uci = self._build_root_children(
            board, fb, legal_moves, best_mv, best_score, best_pv_mvs, root_priors, ply1_priors
        )

        return {
            "best_move": move_to_chess_move(best_mv),
            "best_uci": root_uci_by_mv[best_mv],
            "score_cp": _to_external_cp(best_score),
            "pv": pv_sans,
            "pv_uci": pv_ucis,
            "nodes": total_nodes,
            "ab_nodes": self.nodes,
            "qnodes": self.qnodes,
            "depth": completed_depth,
            "ms": round(elapsed_s * 1000.0, 2),
            "nps": round(total_nodes / elapsed_s, 1),
            "root_children": root_children,
            "eval_by_uci": eval_by_uci,
        }


# ============================================================================
# Public Entry Point
# ============================================================================

def search_position(
    board: chess.Board,
    root_priors: dict[str, float] | None = None,
    ply1_priors: dict[str, dict[str, float]] | None = None,
    *,
    max_depth: int = 32,
    min_depth: int = 1,
    soft_time_s: float = 2.5,
    hard_time_s: float = 4.0,
    max_nodes: int = 0,
    root_prior_tiebreak_cp: float = 10.0,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    root_active_experts: list[dict[str, Any]] | None = None,
    search_experts: list[dict[str, Any]] | None = None,
    cancel_event: threading.Event | None = None,
    tt_size_bits: int = 18,
    evaluator: EvaluatorFn | None = None,
) -> dict[str, Any]:
    """Search ``board`` with Mimi's bitboard alpha-beta engine and return search result dict."""
    searcher = MimiSearcher(tt_size_bits=tt_size_bits, evaluator=evaluator)
    return searcher.search(
        board,
        root_priors=root_priors,
        ply1_priors=ply1_priors,
        max_depth=max_depth,
        min_depth=min_depth,
        soft_time_s=soft_time_s,
        hard_time_s=hard_time_s,
        max_nodes=max_nodes,
        root_prior_tiebreak_cp=root_prior_tiebreak_cp,
        on_progress=on_progress,
        root_active_experts=root_active_experts,
        search_experts=search_experts,
        cancel_event=cancel_event,
    )
