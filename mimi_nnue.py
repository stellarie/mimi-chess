"""Pure-Python Big-Int SWAR evaluator for the Mimi-Chess Dual-Perspective SCReLU NNUE.

Supports all three binary formats with dynamic hidden size ``H`` (e.g. ``64``, ``128``):
  - ``MNN1``: flat pure NNUE ``(768 -> H) x 2 -> 8``
  - ``MNR1``: flat PeSTO-residual NNUE ``(768 -> H) x 2 -> 8``
  - ``MKB1``: Mirrored 8- or 16-King-Bucket SCReLU NNUE ``(K x 768 -> H) x 2 -> 8``

Uses only Python 3.12+ stdlib (``math``, ``os``, ``struct``, ``pathlib``, ``typing``).
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any

# ============================================================================
# Binary Format & Quantization Constants
# ============================================================================

MAGIC = b"MNN1"
MAGIC_PURE = b"MNN1"
MAGIC_RES = b"MNR1"
MAGIC_KB = b"MKB1"
VALID_MAGICS: tuple[bytes, bytes, bytes] = (MAGIC_PURE, MAGIC_RES, MAGIC_KB)
HEADER_STRUCT = struct.Struct("<4s5I")
HEADER_MKB1_STRUCT = struct.Struct("<4s6I")

N_FEATS = 768
DEFAULT_N_KING_BUCKETS = 8
VALID_N_KING_BUCKETS: tuple[int, ...] = (8, 16)
DEFAULT_H = 128
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_SCALE = 400
DEFAULT_N_BUCKETS = 8
DEFAULT_DENOM = DEFAULT_QA * DEFAULT_QA * DEFAULT_QB  # 4,161,600

# Unsigned 16-bit lane bias (0..65535 represents signed -32768..+32767).
BIAS = 32768

DEFAULT_NNUE_PATH = Path(__file__).resolve().parent / "mimi_nnue.bin"


def _build_king_bucket_table_8() -> tuple[int, ...]:
    """Build 64-square symmetric 8-king-bucket table matching train_nnue_v3.py."""
    tbl = [0] * 64
    for ksq in range(64):
        hmir = 7 if (ksq & 7) >= 4 else 0
        mf = (ksq ^ hmir) & 7
        f_band = 0 if mf <= 1 else 1
        r = ksq >> 3
        r_band = 0 if r == 0 else (1 if r == 1 else (2 if r <= 3 else 3))
        tbl[ksq] = r_band * 2 + f_band
    return tuple(tbl)


def _build_king_bucket_table_16() -> tuple[int, ...]:
    """Build 64-square symmetric 16-king-bucket table matching train_nnue_v4.py."""
    tbl = [0] * 64
    for ksq in range(64):
        hmir = 7 if (ksq & 7) >= 4 else 0
        mf = (ksq ^ hmir) & 7
        r = ksq >> 3
        r_band = 0 if r == 0 else (1 if r == 1 else (2 if r <= 3 else 3))
        tbl[ksq] = r_band * 4 + mf
    return tuple(tbl)


KING_BUCKET_8: tuple[int, ...] = _build_king_bucket_table_8()
KING_BUCKET_16: tuple[int, ...] = _build_king_bucket_table_16()
KING_BUCKET: tuple[int, ...] = KING_BUCKET_8
KING_HMIR: tuple[int, ...] = tuple(7 if (sq & 7) >= 4 else 0 for sq in range(64))
KING_KCTX_W_8: tuple[int, ...] = tuple(
    (KING_BUCKET_8[sq] << 1) | (1 if (sq & 7) >= 4 else 0)
    for sq in range(64)
)
KING_KCTX_B_8: tuple[int, ...] = tuple(
    (KING_BUCKET_8[sq ^ 56] << 1) | (1 if ((sq ^ 56) & 7) >= 4 else 0)
    for sq in range(64)
)
KING_KCTX_W_16: tuple[int, ...] = tuple(
    (KING_BUCKET_16[sq] << 1) | (1 if (sq & 7) >= 4 else 0)
    for sq in range(64)
)
KING_KCTX_B_16: tuple[int, ...] = tuple(
    (KING_BUCKET_16[sq ^ 56] << 1) | (1 if ((sq ^ 56) & 7) >= 4 else 0)
    for sq in range(64)
)
KING_KCTX_W: tuple[int, ...] = KING_KCTX_W_8
KING_KCTX_B: tuple[int, ...] = KING_KCTX_B_8
_FLAT_KCTX: tuple[int, ...] = (0,) * 64


def _build_screlu_lut(qa: int) -> list[int]:
    """Build 65,536-entry LUT mapping biased uint16 lane -> clamp(x, 0, QA)^2."""
    qa_sq = qa * qa
    bias = BIAS
    upper = bias + qa
    return [
        0 if u <= bias else (qa_sq if u >= upper else (u - bias) * (u - bias))
        for u in range(65536)
    ]


# Hot-path module-level bindings for standard QA=255 models (H=64 and H=128).
SCRELU_LUT: list[int] = _build_screlu_lut(DEFAULT_QA)
SCRELU_GET = SCRELU_LUT.__getitem__
_UNPACK_128H = struct.Struct("<128H").unpack
_UNPACK_256H = struct.Struct("<256H").unpack
_SUMPROD = math.sumprod


# ============================================================================
# PeSTO Tapered Evaluation Tables (Exact match to mimi_search.py & train_nnue_v2.py)
# ============================================================================

_PESTO_PHASE_INC: tuple[int, ...] = (0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0)
_PESTO_MG_MAT: tuple[int, ...] = (82, 337, 365, 477, 1025, 0)
_PESTO_EG_MAT: tuple[int, ...] = (94, 281, 297, 512, 936, 0)

_RAW_PESTO_MG: tuple[tuple[int, ...], ...] = (
    (
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0,
    ),
    (
       -167, -89, -34, -49,  61, -97, -15, -107,
        -73, -41,  72,  36,  23,  62,   7,  -17,
        -47,  60,  37,  65,  84, 129,  73,   44,
         -9,  17,  19,  53,  37,  69,  18,   22,
        -13,   4,  16,  13,  28,  19,  21,   -8,
        -23,  -9,  12,  10,  19,  17,  25,  -16,
        -29, -53, -12,  -3,  -1,  18, -14,  -19,
       -105, -21, -58, -33, -17, -28, -19,  -23,
    ),
    (
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21,
    ),
    (
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26,
    ),
    (
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50,
    ),
    (
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14,
    ),
)

_RAW_PESTO_EG: tuple[tuple[int, ...], ...] = (
    (
          0,   0,   0,   0,   0,   0,  0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,  0,   0,
    ),
    (
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ),
    (
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17,
    ),
    (
         13, 10, 18, 15, 12,  12,   8,   5,
         11, 13, 13, 11, -3,   3,   8,   3,
          7,  7,  7,  5,  4,  -3,  -5,  -3,
          4,  3, 13,  1,  2,   1,  -1,   2,
          3,  5,  8,  4, -5,  -6,  -8, -11,
         -4,  0, -5, -1, -7, -12,  -8, -16,
         -6, -6,  0,  2, -9,  -9, -11,  -3,
         -9,  2,  3, -1, -5, -13,   4, -20,
    ),
    (
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41,
    ),
    (
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ),
)

_PESTO_MG_VAL: tuple[tuple[int, ...], ...] = tuple(
    tuple(_PESTO_MG_MAT[pt] + _RAW_PESTO_MG[pt][sq ^ 56] for sq in range(64)) for pt in range(6)
) + tuple(
    tuple(-(_PESTO_MG_MAT[pt] + _RAW_PESTO_MG[pt][sq]) for sq in range(64)) for pt in range(6)
)
_PESTO_EG_VAL: tuple[tuple[int, ...], ...] = tuple(
    tuple(_PESTO_EG_MAT[pt] + _RAW_PESTO_EG[pt][sq ^ 56] for sq in range(64)) for pt in range(6)
) + tuple(
    tuple(-(_PESTO_EG_MAT[pt] + _RAW_PESTO_EG[pt][sq]) for sq in range(64)) for pt in range(6)
)


def pesto_tapered(fb: Any) -> int:
    """Compute exact tapered PeSTO score from side-to-move's perspective (cp).

    Matches ``mimi_search.FastBoard`` + ``train_nnue_v2.py`` bit-for-bit:
    uses incremental ``fb.psqt_score`` and ``fb.phase`` when available,
    falling back to summing ``fb.board``.
    """
    psqt = getattr(fb, "psqt_score", None)
    phase = getattr(fb, "phase", None)
    if psqt is not None and phase is not None and getattr(fb, "_psqt_tracked", True):
        eg = (psqt + 0x8000) >> 16
        mg = psqt - (eg << 16)
        ph = 24 if phase > 24 else phase
    elif (recompute_psqt := getattr(fb, "recompute_psqt", None)) is not None and phase is not None:
        psqt = recompute_psqt()
        eg = (psqt + 0x8000) >> 16
        mg = psqt - (eg << 16)
        ph = 24 if phase > 24 else phase
    else:
        mg = 0
        eg = 0
        ph = 0
        mg_tbl = _PESTO_MG_VAL
        eg_tbl = _PESTO_EG_VAL
        ph_tbl = _PESTO_PHASE_INC
        for sq, piece in enumerate(fb.board):
            if piece >= 0:
                mg += mg_tbl[piece][sq]
                eg += eg_tbl[piece][sq]
                ph += ph_tbl[piece]
        if ph > 24:
            ph = 24
    score = (mg * ph + eg * (24 - ph)) // 24
    return -score if fb.side else score


def _pack_signed_lanes(values: tuple[int, ...] | list[int]) -> int:
    """Pack signed int16 lanes into one exact base-2^16 Python integer."""
    acc = 0
    for i in range(len(values) - 1, -1, -1):
        acc = (acc << 16) + values[i]
    return acc


def _pack_biased_lanes(values: tuple[int, ...] | list[int]) -> int:
    """Pack int16 bias lanes with +32768 offset per 16-bit lane."""
    acc = 0
    bias = BIAS
    for i in range(len(values) - 1, -1, -1):
        v = values[i] + bias
        if not (0 <= v <= 65535):
            raise ValueError(f"Biased lane value out of uint16 range: {v}")
        acc = (acc << 16) | v
    return acc


# ============================================================================
# NNUENet Evaluator
# ============================================================================


class NNUENet:
    """Quantized Dual-Perspective SCReLU NNUE using Big-Int SWAR accumulators.

    Feature indexing matches ``FastBoard`` piece IDs directly:
      - ``WP..WK = 0..5``, ``BP..BK = 6..11``
      - ``sq in 0..63`` (``a1=0 .. h8=63``)
      - Combined table index: ``pc_sq = piece * 64 + sq`` (``0..767``)
    """

    __slots__ = (
        "path",
        "magic",
        "is_residual",
        "is_king_bucketed",
        "n_king_buckets",
        "h",
        "hidden_size",
        "acc_bytes",
        "unpack_2h",
        "qa",
        "qb",
        "scale",
        "n_buckets",
        "denom",
        "b1_swar",
        "w1_swar_w",
        "w1_swar_b",
        "w1_kb_w",
        "w1_kb_b",
        "kctx_w_table",
        "kctx_b_table",
        "w2_buckets",
        "b2_buckets",
        "_n_bytes",
        "_max_bucket",
        "_lut_get",
        "_unpack",
        "_is_default_layout",
    )

    def __init__(self, path: str | Path = DEFAULT_NNUE_PATH) -> None:
        p = Path(path)
        data = p.read_bytes()
        self.path: Path | None = p
        self._load_bytes(data)

    @classmethod
    def from_bytes(cls, data: bytes) -> NNUENet:
        """Construct an ``NNUENet`` directly from raw ``MNN1``, ``MNR1``, or ``MKB1`` bytes."""
        net = cls.__new__(cls)
        net.path = None
        net._load_bytes(data)
        return net

    def _load_bytes(self, data: bytes) -> None:
        if len(data) < HEADER_STRUCT.size:
            raise ValueError(
                f"NNUE binary too short: {len(data)} bytes (need at least {HEADER_STRUCT.size})"
            )

        magic = data[:4]
        if magic not in VALID_MAGICS:
            raise ValueError(
                f"Invalid NNUE magic: {magic!r} "
                f"(expected {MAGIC_PURE!r}, {MAGIC_RES!r}, or {MAGIC_KB!r})"
            )

        if magic == MAGIC_KB:
            if len(data) < HEADER_MKB1_STRUCT.size:
                raise ValueError(
                    f"NNUE binary too short: {len(data)} bytes "
                    f"(need at least {HEADER_MKB1_STRUCT.size})"
                )
            _, h, qa, qb, scale, n_buckets, n_king_buckets = HEADER_MKB1_STRUCT.unpack_from(
                data, 0
            )
            if (
                h <= 0
                or qa <= 0
                or qb <= 0
                or scale <= 0
                or n_buckets <= 0
                or n_king_buckets not in VALID_N_KING_BUCKETS
            ):
                raise ValueError(
                    f"Invalid MKB1 header params: H={h}, QA={qa}, QB={qb}, "
                    f"SCALE={scale}, N_BUCKETS={n_buckets}, N_KING_BUCKETS={n_king_buckets}"
                )
            off = HEADER_MKB1_STRUCT.size
            n_total_feats = n_king_buckets * N_FEATS
        else:
            _, h, qa, qb, scale, n_buckets = HEADER_STRUCT.unpack_from(data, 0)
            if h <= 0 or qa <= 0 or qb <= 0 or scale <= 0 or n_buckets <= 0:
                raise ValueError(
                    f"Invalid NNUE header params: H={h}, QA={qa}, QB={qb}, "
                    f"SCALE={scale}, N_BUCKETS={n_buckets}"
                )
            n_king_buckets = 1
            off = HEADER_STRUCT.size
            n_total_feats = N_FEATS

        w1_n = n_total_feats * h
        w2_n = n_buckets * 2 * h
        expected_size = off + w1_n * 2 + h * 2 + w2_n * 2 + n_buckets * 4
        if len(data) != expected_size:
            raise ValueError(
                f"NNUE binary size mismatch: got {len(data)} bytes, expected {expected_size}"
            )

        w1_flat = struct.unpack_from(f"<{w1_n}h", data, off)
        off += w1_n * 2
        b1_flat = struct.unpack_from(f"<{h}h", data, off)
        off += h * 2
        w2_flat = struct.unpack_from(f"<{w2_n}h", data, off)
        off += w2_n * 2
        b2_flat = struct.unpack_from(f"<{n_buckets}i", data, off)

        self.magic: bytes = magic
        self.is_residual: bool = magic == MAGIC_RES
        self.is_king_bucketed: bool = magic == MAGIC_KB
        self.n_king_buckets: int = n_king_buckets
        self.h: int = h
        self.hidden_size: int = h
        self.acc_bytes: int = 2 * h
        self.qa: int = qa
        self.qb: int = qb
        self.scale: int = scale
        self.n_buckets: int = n_buckets
        self.denom: int = qa * qa * qb

        self.b1_swar: int = _pack_biased_lanes(b1_flat)

        if self.is_king_bucketed:
            # Pack raw W1 rows indexed by kb * 768 + (color * 6 + piece_type) * 64 + mir_sq.
            raw_packs: list[int] = [
                _pack_signed_lanes(w1_flat[f * h : (f + 1) * h])
                for f in range(n_total_feats)
            ]
            # Precompute 2 * n_king_buckets sub-tables (16 for 8-KB, 32 for 16-KB)
            # indexed by kctx = (kb << 1) | hmir_bit, each indexed directly by
            # (piece << 6) | sq with mirroring & vertical flip baked in.
            n_kctx = 2 * n_king_buckets
            w1_kb_w: list[list[int]] = []
            w1_kb_b: list[list[int]] = []
            for kctx in range(n_kctx):
                kb_base = (kctx >> 1) * N_FEATS
                hm = 7 if (kctx & 1) else 0
                tbl_w = [0] * N_FEATS
                tbl_b = [0] * N_FEATS
                for piece in range(12):
                    p_off = piece << 6
                    opp_off = (piece + 6 if piece < 6 else piece - 6) << 6
                    w_kb_p = kb_base + p_off
                    b_kb_opp = kb_base + opp_off
                    for sq in range(64):
                        idx = p_off | sq
                        tbl_w[idx] = raw_packs[w_kb_p + (sq ^ hm)]
                        tbl_b[idx] = raw_packs[b_kb_opp + ((sq ^ 56) ^ hm)]
                w1_kb_w.append(tbl_w)
                w1_kb_b.append(tbl_b)
            self.w1_kb_w: list[list[int]] = w1_kb_w
            self.w1_kb_b: list[list[int]] = w1_kb_b
            self.kctx_w_table: tuple[int, ...] = (
                KING_KCTX_W_16 if n_king_buckets == 16 else KING_KCTX_W_8
            )
            self.kctx_b_table: tuple[int, ...] = (
                KING_KCTX_B_16 if n_king_buckets == 16 else KING_KCTX_B_8
            )
            self.w1_swar_w: list[int] = w1_kb_w[0]
            self.w1_swar_b: list[int] = w1_kb_b[0]
        else:
            # Pack raw W1 rows indexed by (color * 6 + piece_type) * 64 + sq.
            w1_swar_w = [
                _pack_signed_lanes(w1_flat[f * h : (f + 1) * h])
                for f in range(N_FEATS)
            ]

            # Pre-remap Black perspective so both tables index directly by piece * 64 + sq.
            w1_swar_b = [0] * N_FEATS
            for piece in range(12):
                opp_base = (piece + 6 if piece < 6 else piece - 6) * 64
                src_base = piece * 64
                for sq in range(64):
                    w1_swar_b[src_base + sq] = w1_swar_w[opp_base + (sq ^ 56)]

            self.w1_swar_w = w1_swar_w
            self.w1_swar_b = w1_swar_b
            self.w1_kb_w = [w1_swar_w] * 16
            self.w1_kb_b = [w1_swar_b] * 16
            self.kctx_w_table = _FLAT_KCTX
            self.kctx_b_table = _FLAT_KCTX

        stride = 2 * h
        self.w2_buckets: list[tuple[int, ...]] = [
            w2_flat[b * stride : (b + 1) * stride] for b in range(n_buckets)
        ]
        self.b2_buckets: list[int] = list(b2_flat)

        self._n_bytes: int = 2 * h
        self._max_bucket: int = n_buckets - 1
        self._is_default_layout: bool = (
            qa == DEFAULT_QA
            and qb == DEFAULT_QB
            and scale == DEFAULT_SCALE
            and n_buckets == DEFAULT_N_BUCKETS
        )
        if qa == DEFAULT_QA:
            self._lut_get = SCRELU_GET
        else:
            self._lut_get = _build_screlu_lut(qa).__getitem__
        if h == 64:
            unpack_fn = _UNPACK_128H
        elif h == 128:
            unpack_fn = _UNPACK_256H
        else:
            unpack_fn = struct.Struct(f"<{2 * h}H").unpack
        self.unpack_2h = unpack_fn
        self._unpack = unpack_fn

    def build_accumulators(
        self,
        board_64: list[int],
        wk_sq: int | None = None,
        bk_sq: int | None = None,
    ) -> tuple[int, int]:
        """Build ``(acc_w, acc_b)`` from a 64-square ``FastBoard.board`` array.

        Empty squares are ``-1``; pieces are ``0..5`` (White P..K) and
        ``6..11`` (Black P..K). Works seamlessly for flat (``MNN1``/``MNR1``)
        and Mirrored 8- or 16-King-Bucket (``MKB1``) models.
        """
        acc_w = self.b1_swar
        acc_b = acc_w
        if self.is_king_bucketed:
            if wk_sq is None:
                try:
                    wk_sq = board_64.index(5)
                except ValueError:
                    wk_sq = 4
            if bk_sq is None:
                try:
                    bk_sq = board_64.index(11)
                except ValueError:
                    bk_sq = 60
            w_tbl = self.w1_kb_w[self.kctx_w_table[wk_sq]]
            b_tbl = self.w1_kb_b[self.kctx_b_table[bk_sq]]
        else:
            w_tbl = self.w1_swar_w
            b_tbl = self.w1_swar_b
        for sq, piece in enumerate(board_64):
            if piece >= 0:
                idx = (piece << 6) | sq
                acc_w += w_tbl[idx]
                acc_b += b_tbl[idx]
        return acc_w, acc_b

    def eval_from_acc(
        self,
        acc_w: int,
        acc_b: int,
        side: int,
        n_pieces: int,
    ) -> int:
        """Evaluate raw NNUE output from side-to-move perspective (cp).

        Returns full centipawns for ``MNN1`` / ``MKB1`` models or the PeSTO
        residual for ``MNR1`` models.

        Args:
            acc_w: White-perspective biased SWAR accumulator.
            acc_b: Black-perspective biased SWAR accumulator.
            side: Side to move matching ``FastBoard.side`` (``0`` = White, ``1`` = Black).
            n_pieces: Total pieces on the board (used to select material bucket).
        """
        bucket = (n_pieces - 2) >> 2
        if bucket < 0:
            bucket = 0
        elif bucket > self._max_bucket:
            bucket = self._max_bucket

        n_bytes = self.acc_bytes
        if side == 0:
            raw = acc_w.to_bytes(n_bytes, "little") + acc_b.to_bytes(n_bytes, "little")
        else:
            raw = acc_b.to_bytes(n_bytes, "little") + acc_w.to_bytes(n_bytes, "little")

        if self._is_default_layout:
            dot = _SUMPROD(map(SCRELU_GET, self.unpack_2h(raw)), self.w2_buckets[bucket])
            return ((dot + self.b2_buckets[bucket]) * 400) // 4161600

        dot = _SUMPROD(map(self._lut_get, self.unpack_2h(raw)), self.w2_buckets[bucket])
        return ((dot + self.b2_buckets[bucket]) * self.scale) // self.denom

    def eval_board(self, fb: Any) -> int:
        """Evaluate a ``FastBoard``-compatible object from side-to-move perspective.

        Uses incremental ``fb.nnue_w`` / ``fb.nnue_b`` if present and non-zero;
        otherwise rebuilds accumulators from ``fb.board``. Automatically adds
        ``pesto_tapered(fb)`` when ``self.is_residual`` is True (``MNR1``).
        """
        acc_w = getattr(fb, "nnue_w", 0)
        acc_b = getattr(fb, "nnue_b", 0)
        if not acc_w or not acc_b:
            ksq = getattr(fb, "king_sq", None)
            if ksq is not None:
                acc_w, acc_b = self.build_accumulators(fb.board, ksq[0], ksq[1])
            else:
                acc_w, acc_b = self.build_accumulators(fb.board)
        occ_all = getattr(fb, "occ_all", None)
        if occ_all is not None:
            n_pieces = occ_all.bit_count()
        else:
            n_pieces = sum(1 for p in fb.board if p >= 0)
        score = self.eval_from_acc(acc_w, acc_b, fb.side, n_pieces)
        if self.is_residual:
            score += pesto_tapered(fb)
        return score


def load_default_nnue(path: str | Path | None = None) -> NNUENet | None:
    """Load NNUE weights from ``path``, ``MIMI_NNUE_PATH`` env var, or default ``mimi_nnue.bin``."""
    if path is not None:
        target = Path(path)
    else:
        env_path = os.environ.get("MIMI_NNUE_PATH")
        target = Path(env_path) if env_path else DEFAULT_NNUE_PATH
    if not target.is_file():
        return None
    try:
        return NNUENet(target)
    except FileNotFoundError:
        return None
