"""Deterministic UCI move + 64-square FEN board-state vocabulary for Mimi-Chess (VOCAB_SIZE = 2048).

Layout:
    0: <|pad|>
    1: <|eos|>
    2: <|bos|>
    3: <|white_win|>
    4: <|black_win|>
    5: <|draw|>
    6..1973: all 1,968 valid UCI moves (queen-like rays, knight hops, and pawn
             promotions q/r/b/n on ranks 7->8 and 2->1), sorted lexicographically.
    1974..1979: unused reserved slots.
    1980..1992: 13 piece tokens (empty, P, N, B, R, Q, K, p, n, b, r, q, k).
    1993..1994: 2 side-to-move tokens (w, b).
    1995..2010: 16 castling-rights bitmask tokens (0..15; bit0=K, bit1=Q, bit2=k, bit3=q).
    2011..2019: 9 en-passant file tokens (none, a..h).
    2020: <|move|> move-prompt separator token.
    2021..2047: unused reserved slots (fits cleanly inside VOCAB_SIZE = 2048).
"""

from __future__ import annotations

from typing import Iterable, Sequence

VOCAB_SIZE = 2048

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|eos|>"
BOS_TOKEN = "<|bos|>"
WHITE_WIN_TOKEN = "<|white_win|>"
BLACK_WIN_TOKEN = "<|black_win|>"
DRAW_TOKEN = "<|draw|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    EOS_TOKEN,
    BOS_TOKEN,
    WHITE_WIN_TOKEN,
    BLACK_WIN_TOKEN,
    DRAW_TOKEN,
)

PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
WHITE_WIN_ID = 3
BLACK_WIN_ID = 4
DRAW_ID = 5

FILES = "abcdefgh"
RANKS = "12345678"
PROMOTION_PIECES = ("q", "r", "b", "n")

_QUEEN_DIRS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
_KNIGHT_DELTAS = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2),  (1, 2),  (2, -1),  (2, 1),
)


def _sq(f: int, r: int) -> str:
    return f"{FILES[f]}{RANKS[r]}"


def _build_uci_moves() -> tuple[str, ...]:
    moves: set[str] = set()
    for f1 in range(8):
        for r1 in range(8):
            src = _sq(f1, r1)
            # Queen-like moves (covers rook, bishop, queen, king, castling, pawns, en passant)
            for df, dr in _QUEEN_DIRS:
                f2, r2 = f1 + df, r1 + dr
                while 0 <= f2 < 8 and 0 <= r2 < 8:
                    moves.add(src + _sq(f2, r2))
                    f2 += df
                    r2 += dr
            # Knight moves
            for df, dr in _KNIGHT_DELTAS:
                f2, r2 = f1 + df, r1 + dr
                if 0 <= f2 < 8 and 0 <= r2 < 8:
                    moves.add(src + _sq(f2, r2))
            # White pawn promotions (rank 7 -> 8, i.e. r1 == 6 -> r2 == 7)
            if r1 == 6:
                for df in (-1, 0, 1):
                    f2 = f1 + df
                    if 0 <= f2 < 8:
                        dst = _sq(f2, 7)
                        for promo in PROMOTION_PIECES:
                            moves.add(src + dst + promo)
            # Black pawn promotions (rank 2 -> 1, i.e. r1 == 1 -> r2 == 0)
            if r1 == 1:
                for df in (-1, 0, 1):
                    f2 = f1 + df
                    if 0 <= f2 < 8:
                        dst = _sq(f2, 0)
                        for promo in PROMOTION_PIECES:
                            moves.add(src + dst + promo)
    return tuple(sorted(moves))


UCI_MOVES: tuple[str, ...] = _build_uci_moves()
assert len(UCI_MOVES) < VOCAB_SIZE, f"UCI_MOVES ({len(UCI_MOVES)}) must fit in {VOCAB_SIZE}"
assert len(SPECIAL_TOKENS) + len(UCI_MOVES) <= VOCAB_SIZE

MOVE_OFFSET = len(SPECIAL_TOKENS)
MOVE_TO_ID: dict[str, int] = {m: MOVE_OFFSET + i for i, m in enumerate(UCI_MOVES)}
ID_TO_MOVE: dict[int, str] = {MOVE_OFFSET + i: m for i, m in enumerate(UCI_MOVES)}

# ---------------------------------------------------------------------------
# Mimi-Chess v2: 64-square FEN board-state tokens (IDs 1980..2020)
# ---------------------------------------------------------------------------
PIECE_OFFSET = 1980
PIECE_SYMBOLS: tuple[str, ...] = (
    "empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k",
)
PIECE_TO_ID: dict[str, int] = {sym: PIECE_OFFSET + i for i, sym in enumerate(PIECE_SYMBOLS)}
ID_TO_PIECE: dict[int, str] = {PIECE_OFFSET + i: sym for i, sym in enumerate(PIECE_SYMBOLS)}
EMPTY_SQ_ID = PIECE_TO_ID["empty"]  # 1980

SIDE_OFFSET = 1993
SIDE_WHITE_ID = SIDE_OFFSET      # 1993 ('w')
SIDE_BLACK_ID = SIDE_OFFSET + 1  # 1994 ('b')
SIDE_TO_ID: dict[str, int] = {"w": SIDE_WHITE_ID, "b": SIDE_BLACK_ID}
ID_TO_SIDE: dict[int, str] = {SIDE_WHITE_ID: "w", SIDE_BLACK_ID: "b"}

CASTLE_OFFSET = 1995  # 1995..2010 (16 bitmasks: bit0=K, bit1=Q, bit2=k, bit3=q)
CASTLE_TO_ID: dict[int, int] = {mask: CASTLE_OFFSET + mask for mask in range(16)}
ID_TO_CASTLE: dict[int, int] = {CASTLE_OFFSET + mask: mask for mask in range(16)}

EP_OFFSET = 2011  # 2011=none, 2012..2019=a..h
EP_NONE_ID = EP_OFFSET
EP_FILES: tuple[str, ...] = ("none", "a", "b", "c", "d", "e", "f", "g", "h")
EP_TO_ID: dict[str, int] = {f: EP_OFFSET + i for i, f in enumerate(EP_FILES)}
ID_TO_EP: dict[int, str] = {EP_OFFSET + i: f for i, f in enumerate(EP_FILES)}

MOVE_SEP_TOKEN = "<|move|>"
MOVE_SEP_ID = 2020

FEN_PROMPT_LEN = 69  # [BOS, 64 squares (a1..h8), side, castling, ep_file, <|move|>]
FEN_POS_LEN = 70     # [*FEN_PROMPT, BEST_MOVE_ID]

assert MOVE_OFFSET + len(UCI_MOVES) <= PIECE_OFFSET
assert EP_OFFSET + len(EP_FILES) == MOVE_SEP_ID
assert MOVE_SEP_ID < VOCAB_SIZE

_BOARD_STATE_TOKENS: dict[str, int] = {
    **{f"<|sq_{sym}|>": idx for sym, idx in PIECE_TO_ID.items()},
    "<|side_w|>": SIDE_WHITE_ID,
    "<|side_b|>": SIDE_BLACK_ID,
    **{f"<|castle_{mask}|>": CASTLE_OFFSET + mask for mask in range(16)},
    **{f"<|ep_{f}|>": EP_OFFSET + i for i, f in enumerate(EP_FILES)},
    MOVE_SEP_TOKEN: MOVE_SEP_ID,
}

TOKEN_TO_ID: dict[str, int] = {
    **{tok: i for i, tok in enumerate(SPECIAL_TOKENS)},
    **MOVE_TO_ID,
    **_BOARD_STATE_TOKENS,
}
ID_TO_TOKEN: dict[int, str] = {v: k for k, v in TOKEN_TO_ID.items()}

_RESULT_MAP: dict[str, int] = {
    "1-0": WHITE_WIN_ID,
    "white": WHITE_WIN_ID,
    "white_win": WHITE_WIN_ID,
    WHITE_WIN_TOKEN: WHITE_WIN_ID,
    "0-1": BLACK_WIN_ID,
    "black": BLACK_WIN_ID,
    "black_win": BLACK_WIN_ID,
    BLACK_WIN_TOKEN: BLACK_WIN_ID,
    "1/2-1/2": DRAW_ID,
    "draw": DRAW_ID,
    DRAW_TOKEN: DRAW_ID,
}


def outcome_to_id(result: str) -> int:
    """Map a PGN result ('1-0', '0-1', '1/2-1/2') or label to its token ID."""
    key = result.strip().lower()
    if key not in _RESULT_MAP:
        raise ValueError(f"Unsupported game result: {result!r}")
    return _RESULT_MAP[key]


def move_to_id(uci: str) -> int:
    """Convert a UCI move string (e.g. 'e2e4', 'e7e8q') to its token ID."""
    return MOVE_TO_ID[uci.strip().lower()]


def id_to_move(idx: int) -> str:
    """Convert a move token ID back to its UCI string."""
    return ID_TO_MOVE[int(idx)]


def encode_game(uci_moves: Iterable[str], result: str) -> list[int]:
    """Encode a full game as [BOS, OUTCOME, *move_ids, EOS]."""
    outcome = outcome_to_id(result)
    ids = [BOS_ID, outcome]
    for mv in uci_moves:
        ids.append(move_to_id(mv))
    ids.append(EOS_ID)
    return ids


def legal_move_ids(board) -> list[int]:
    """Return token IDs for all legal moves on a python-chess Board."""
    return [MOVE_TO_ID[mv.uci()] for mv in board.legal_moves]


def decode_moves(ids: Sequence[int]) -> list[str]:
    """Extract UCI move strings from a sequence of token IDs, skipping specials."""
    return [ID_TO_MOVE[int(i)] for i in ids if int(i) in ID_TO_MOVE]


def _encode_fen_str(fen: str) -> list[int]:
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"Invalid FEN (expected >= 4 fields): {fen!r}")
    board_part, side_part, castle_part, ep_part = parts[0], parts[1], parts[2], parts[3]
    ranks = board_part.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN board (expected 8 ranks): {fen!r}")

    # Squares ordered a1..h1, a2..h2, ..., a8..h8 (matches python-chess sq 0..63).
    sq_ids: list[int] = []
    for rank_str in reversed(ranks):
        rank_count = 0
        for ch in rank_str:
            if ch.isdigit():
                n = int(ch)
                sq_ids.extend([EMPTY_SQ_ID] * n)
                rank_count += n
            elif ch in PIECE_TO_ID:
                sq_ids.append(PIECE_TO_ID[ch])
                rank_count += 1
            else:
                raise ValueError(f"Unexpected FEN piece char {ch!r} in {fen!r}")
        if rank_count != 8:
            raise ValueError(f"FEN rank {rank_str!r} has {rank_count} files, expected 8")

    if side_part not in SIDE_TO_ID:
        raise ValueError(f"Invalid FEN side to move: {side_part!r}")
    side_id = SIDE_TO_ID[side_part]

    castle_mask = 0
    if "K" in castle_part:
        castle_mask |= 1
    if "Q" in castle_part:
        castle_mask |= 2
    if "k" in castle_part:
        castle_mask |= 4
    if "q" in castle_part:
        castle_mask |= 8
    castle_id = CASTLE_OFFSET + castle_mask

    if ep_part == "-":
        ep_id = EP_NONE_ID
    else:
        ep_file = ep_part[0].lower()
        if ep_file not in EP_TO_ID:
            raise ValueError(f"Invalid FEN en-passant square: {ep_part!r}")
        ep_id = EP_TO_ID[ep_file]

    return [BOS_ID, *sq_ids, side_id, castle_id, ep_id, MOVE_SEP_ID]


def encode_fen_prompt(board) -> list[int]:
    """Encode a chess.Board or FEN string into the 69-token FEN prompt.

    Layout (69 tokens):
        [BOS, 64 squares (a1..h8), side_to_move, castling_mask, ep_file, <|move|>]
    """
    if isinstance(board, str):
        return _encode_fen_str(board)

    sq_ids: list[int] = []
    piece_at = board.piece_at
    for sq in range(64):
        piece = piece_at(sq)
        sq_ids.append(EMPTY_SQ_ID if piece is None else PIECE_TO_ID[piece.symbol()])

    side_id = SIDE_WHITE_ID if board.turn else SIDE_BLACK_ID

    castle_mask = 0
    if board.has_kingside_castling_rights(True):
        castle_mask |= 1
    if board.has_queenside_castling_rights(True):
        castle_mask |= 2
    if board.has_kingside_castling_rights(False):
        castle_mask |= 4
    if board.has_queenside_castling_rights(False):
        castle_mask |= 8
    castle_id = CASTLE_OFFSET + castle_mask

    ep_sq = board.ep_square
    ep_id = EP_NONE_ID if ep_sq is None else (EP_OFFSET + 1 + (int(ep_sq) & 7))

    return [BOS_ID, *sq_ids, side_id, castle_id, ep_id, MOVE_SEP_ID]


def encode_fen_example(board, uci_move: str) -> list[int]:
    """Encode a (board, best_uci_move) training example into 70 tokens.

    Layout (70 tokens):
        [BOS, 64 squares (a1..h8), side_to_move, castling_mask, ep_file, <|move|>, BEST_MOVE_ID]
    """
    return [*encode_fen_prompt(board), move_to_id(uci_move)]


def decode_fen_prompt(ids: Sequence[int]) -> dict[str, object]:
    """Decode a 69-token FEN prompt (or 70-token example) back to readable board fields."""
    if len(ids) not in (FEN_PROMPT_LEN, FEN_POS_LEN):
        raise ValueError(f"Expected {FEN_PROMPT_LEN} or {FEN_POS_LEN} tokens, got {len(ids)}")
    if int(ids[0]) != BOS_ID or int(ids[68]) != MOVE_SEP_ID:
        raise ValueError("Invalid FEN prompt framing (missing BOS or <|move|>)")

    squares = [ID_TO_PIECE[int(t)] for t in ids[1:65]]
    ranks_fen: list[str] = []
    for r in range(7, -1, -1):
        row = squares[r * 8 : (r + 1) * 8]
        out: list[str] = []
        empties = 0
        for sym in row:
            if sym == "empty":
                empties += 1
            else:
                if empties:
                    out.append(str(empties))
                    empties = 0
                out.append(sym)
        if empties:
            out.append(str(empties))
        ranks_fen.append("".join(out))

    side = ID_TO_SIDE[int(ids[65])]
    castle_mask = ID_TO_CASTLE[int(ids[66])]
    castle_str = "".join(
        ch for bit, ch in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if castle_mask & bit
    ) or "-"
    ep_file = ID_TO_EP[int(ids[67])]
    if ep_file == "none":
        ep_sq = "-"
    else:
        ep_rank = "6" if side == "w" else "3"
        ep_sq = f"{ep_file}{ep_rank}"

    result: dict[str, object] = {
        "board_fen": "/".join(ranks_fen),
        "turn": side,
        "castling": castle_str,
        "ep_file": ep_file,
        "fen_4": f"{'/'.join(ranks_fen)} {side} {castle_str} {ep_sq}",
    }
    if len(ids) == FEN_POS_LEN:
        result["move"] = id_to_move(int(ids[69]))
    return result


if __name__ == "__main__":
    print(f"VOCAB_SIZE={VOCAB_SIZE}, SPECIAL_TOKENS={len(SPECIAL_TOKENS)}, UCI_MOVES={len(UCI_MOVES)}")
    assert len(UCI_MOVES) == 1968, f"Expected 1968 UCI moves, got {len(UCI_MOVES)}"
    sample = encode_game(["e2e4", "e7e5", "g1f3", "b8c6"], "1-0")
    assert sample[0] == BOS_ID and sample[1] == WHITE_WIN_ID and sample[-1] == EOS_ID
    assert decode_moves(sample) == ["e2e4", "e7e5", "g1f3", "b8c6"]

    start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    prompt = encode_fen_prompt(start_fen)
    assert len(prompt) == FEN_PROMPT_LEN == 69
    ex = encode_fen_example(start_fen, "e2e4")
    assert len(ex) == FEN_POS_LEN == 70
    decoded = decode_fen_prompt(ex)
    assert decoded["fen_4"] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    assert decoded["move"] == "e2e4"
    print("Self-test passed.")
