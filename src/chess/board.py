"""
Chess board representation, move generation, and FEN/PGN parsing.

Provides an 8x8 board with full pseudo-legal and legal move generation,
move validation (king-not-in-check), make/unmake moves, FEN import/export,
and basic SAN/PGN move parsing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WHITE = 0
BLACK = 1

PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6

PIECE_NAMES = {
    PAWN: "pawn",
    KNIGHT: "knight",
    BISHOP: "bishop",
    ROOK: "rook",
    QUEEN: "queen",
    KING: "king",
}

PIECE_SYMBOLS = {
    PAWN: "P",
    KNIGHT: "N",
    BISHOP: "B",
    ROOK: "R",
    QUEEN: "Q",
    KING: "K",
}

PIECE_FROM_SYMBOL = {
    "P": (WHITE, PAWN), "N": (WHITE, KNIGHT), "B": (WHITE, BISHOP),
    "R": (WHITE, ROOK), "Q": (WHITE, QUEEN), "K": (WHITE, KING),
    "p": (BLACK, PAWN), "n": (BLACK, KNIGHT), "b": (BLACK, BISHOP),
    "r": (BLACK, ROOK), "q": (BLACK, QUEEN), "k": (BLACK, KING),
}

# Castling rights
CASTLE_KINGSIDE = 1      # e1g1 / e8g8
CASTLE_QUEENSIDE = 2     # e1c1 / e8c8

KING_CASTLE_CLEAR = {
    WHITE: CASTLE_KINGSIDE | CASTLE_QUEENSIDE,
    BLACK: (CASTLE_KINGSIDE | CASTLE_QUEENSIDE) << 2,
}

ROOK_CASTLE_CLEAR = {
    # a1, h1, a8, h8
    0: CASTLE_QUEENSIDE,              # a1
    7: CASTLE_KINGSIDE,               # h1
    56: CASTLE_QUEENSIDE << 2,        # a8
    63: CASTLE_KINGSIDE << 2,         # h8
}


def square(file: int, rank: int) -> int:
    """Return square index (0-63, a1=0) from file and rank (0-7)."""
    return rank * 8 + file


def file_of(sq: int) -> int:
    return sq % 8


def rank_of(sq: int) -> int:
    return sq // 8


def square_name(sq: int) -> str:
    return f"{chr(ord('a') + file_of(sq))}{rank_of(sq) + 1}"


def square_from_name(name: str) -> int:
    return square(ord(name[0]) - ord("a"), int(name[1]) - 1)


def is_valid_sq(sq: int) -> bool:
    return 0 <= sq < 64


def on_board(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def opp(color: int) -> int:
    return BLACK if color == WHITE else WHITE


KING_START = {WHITE: square(4, 0), BLACK: square(4, 7)}


# ---------------------------------------------------------------------------
# Move
# ---------------------------------------------------------------------------

@dataclass
class Move:
    """A chess move with enough metadata to make and unmake it."""

    from_sq: int
    to_sq: int
    promotion: int = 0
    capture: bool = False
    captured_piece: Optional[Tuple[int, int]] = None
    en_passant: bool = False
    castling: bool = False
    rook_from: int = -1
    rook_to: int = -1
    # State saved for unmake
    prev_castling: int = 0
    prev_ep: Optional[int] = None
    prev_halfmove: int = 0
    prev_fullmove: int = 1

    def uci(self) -> str:
        prom = ""
        if self.promotion:
            prom = PIECE_SYMBOLS[self.promotion].lower()
        return f"{square_name(self.from_sq)}{square_name(self.to_sq)}{prom}"

    def __repr__(self) -> str:
        return self.uci()


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------

class Board:
    """8x8 chess board with legal move generation and FEN/PGN support."""

    def __init__(self, fen: Optional[str] = None) -> None:
        self.pieces: List[Optional[Tuple[int, int]]] = [None] * 64
        self.side_to_move: int = WHITE
        self.castling_rights: int = 0
        self.en_passant: Optional[int] = None
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1
        self.move_history: List[Move] = []

        if fen:
            self.set_fen(fen)
        else:
            self.set_fen(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            )

    # -- FEN ----------------------------------------------------------------

    def set_fen(self, fen: str) -> None:
        parts = fen.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen!r}")

        board_part, side, castling, ep = parts[0], parts[1], parts[2], parts[3]
        self.halfmove_clock = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove_number = int(parts[5]) if len(parts) > 5 else 1

        self.pieces = [None] * 64
        ranks = board_part.split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN board: {board_part!r}")

        for rank_idx, rank_str in enumerate(reversed(ranks)):
            file_idx = 0
            for ch in rank_str:
                if ch.isdigit():
                    file_idx += int(ch)
                else:
                    if file_idx > 7:
                        raise ValueError(f"Invalid FEN rank: {rank_str!r}")
                    sq = square(file_idx, rank_idx)
                    color, ptype = PIECE_FROM_SYMBOL[ch]
                    self.pieces[sq] = (color, ptype)
                    file_idx += 1

        self.side_to_move = WHITE if side == "w" else BLACK

        self.castling_rights = 0
        if "K" in castling:
            self.castling_rights |= CASTLE_KINGSIDE
        if "Q" in castling:
            self.castling_rights |= CASTLE_QUEENSIDE
        if "k" in castling:
            self.castling_rights |= CASTLE_KINGSIDE << 2
        if "q" in castling:
            self.castling_rights |= CASTLE_QUEENSIDE << 2

        self.en_passant = None
        if ep != "-":
            self.en_passant = square_from_name(ep)

    def fen(self) -> str:
        rows = []
        for rank_idx in range(7, -1, -1):
            row = []
            empty = 0
            for file_idx in range(8):
                sq = square(file_idx, rank_idx)
                piece = self.pieces[sq]
                if piece is None:
                    empty += 1
                else:
                    if empty:
                        row.append(str(empty))
                        empty = 0
                    color, ptype = piece
                    sym = PIECE_SYMBOLS[ptype]
                    row.append(sym if color == WHITE else sym.lower())
            if empty:
                row.append(str(empty))
            rows.append("".join(row))

        board_part = "/".join(rows)
        side = "w" if self.side_to_move == WHITE else "b"

        castling = ""
        if self.castling_rights & CASTLE_KINGSIDE:
            castling += "K"
        if self.castling_rights & CASTLE_QUEENSIDE:
            castling += "Q"
        if self.castling_rights & (CASTLE_KINGSIDE << 2):
            castling += "k"
        if self.castling_rights & (CASTLE_QUEENSIDE << 2):
            castling += "q"
        if not castling:
            castling = "-"

        ep = "-" if self.en_passant is None else square_name(self.en_passant)
        return f"{board_part} {side} {castling} {ep} {self.halfmove_clock} {self.fullmove_number}"

    # -- Query helpers ------------------------------------------------------

    def piece_at(self, sq: int) -> Optional[Tuple[int, int]]:
        return self.pieces[sq]

    def is_empty(self, sq: int) -> bool:
        return self.pieces[sq] is None

    def is_own(self, sq: int, color: int) -> bool:
        piece = self.pieces[sq]
        return piece is not None and piece[0] == color

    def is_opponent(self, sq: int, color: int) -> bool:
        piece = self.pieces[sq]
        return piece is not None and piece[0] == opp(color)

    def king_square(self, color: int) -> int:
        for sq in range(64):
            piece = self.pieces[sq]
            if piece is not None and piece == (color, KING):
                return sq
        raise RuntimeError(f"No king found for color {color}")

    def in_check(self, color: int) -> bool:
        return self.square_attacked(self.king_square(color), opp(color))

    def square_attacked(self, sq: int, by_color: int) -> bool:
        """Return True if square ``sq`` is attacked by ``by_color``."""
        f = file_of(sq)
        r = rank_of(sq)

        # Pawn attacks
        pawn_rank_dir = 1 if by_color == WHITE else -1
        for df in (-1, 1):
            tf, tr = f + df, r + pawn_rank_dir
            if on_board(tf, tr):
                piece = self.pieces[square(tf, tr)]
                if piece is not None and piece == (by_color, PAWN):
                    return True

        # Knight attacks
        for df, dr in ((2, 1), (2, -1), (-2, 1), (-2, -1),
                       (1, 2), (1, -2), (-1, 2), (-1, -2)):
            tf, tr = f + df, r + dr
            if on_board(tf, tr):
                piece = self.pieces[square(tf, tr)]
                if piece is not None and piece == (by_color, KNIGHT):
                    return True

        # King attacks (adjacent)
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == 0 and dr == 0:
                    continue
                tf, tr = f + df, r + dr
                if on_board(tf, tr):
                    piece = self.pieces[square(tf, tr)]
                    if piece is not None and piece == (by_color, KING):
                        return True

        # Sliding: rook directions
        for df, dr in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            tf, tr = f + df, r + dr
            while on_board(tf, tr):
                piece = self.pieces[square(tf, tr)]
                if piece is not None:
                    if piece[0] == by_color and piece[1] in (ROOK, QUEEN):
                        return True
                    break
                tf += df
                tr += dr

        # Sliding: bishop directions
        for df, dr in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            tf, tr = f + df, r + dr
            while on_board(tf, tr):
                piece = self.pieces[square(tf, tr)]
                if piece is not None:
                    if piece[0] == by_color and piece[1] in (BISHOP, QUEEN):
                        return True
                    break
                tf += df
                tr += dr

        return False

    # -- Move generation ----------------------------------------------------

    def generate_moves(self) -> List[Move]:
        """Generate all pseudo-legal moves for side to move."""
        moves: List[Move] = []
        color = self.side_to_move

        for sq in range(64):
            piece = self.pieces[sq]
            if piece is None or piece[0] != color:
                continue
            ptype = piece[1]
            f, r = file_of(sq), rank_of(sq)

            if ptype == PAWN:
                self._pawn_moves(moves, sq, f, r, color)
            elif ptype == KNIGHT:
                self._knight_moves(moves, sq, f, r, color)
            elif ptype == BISHOP:
                self._slider_moves(moves, sq, f, r, color,
                                   [(1, 1), (1, -1), (-1, 1), (-1, -1)])
            elif ptype == ROOK:
                self._slider_moves(moves, sq, f, r, color,
                                   [(0, 1), (0, -1), (1, 0), (-1, 0)])
            elif ptype == QUEEN:
                self._slider_moves(moves, sq, f, r, color,
                                   [(0, 1), (0, -1), (1, 0), (-1, 0),
                                    (1, 1), (1, -1), (-1, 1), (-1, -1)])
            elif ptype == KING:
                self._king_moves(moves, sq, f, r, color)

        return moves

    def generate_legal_moves(self) -> List[Move]:
        """Generate all legal moves (pseudo-legal minus those leaving king in check)."""
        moves: List[Move] = []
        for m in self.generate_moves():
            # Never allow capturing the opponent's king (not a legal chess move)
            target = self.pieces[m.to_sq]
            if target is not None and target[1] == KING:
                continue
            if self.is_legal(m):
                moves.append(m)
        return moves

    def is_legal(self, move: Move) -> bool:
        """Return True if ``move`` does not leave the mover's king in check."""
        self.make_move(move)
        mover_color = opp(self.side_to_move)  # side_to_move was flipped
        legal = not self.square_attacked(self.king_square(mover_color), self.side_to_move)
        self.unmake_move(move)
        return legal

    # -- Piece move generators ----------------------------------------------

    def _add(self, moves: List[Move], from_sq: int, to_sq: int,
             color: int, ptype: int, promotion: int = 0,
             capture: bool = False, en_passant: bool = False,
             castling: bool = False, rook_from: int = -1, rook_to: int = -1) -> None:
        moves.append(Move(from_sq, to_sq, promotion, capture, None,
                          en_passant, castling, rook_from, rook_to))

    def _pawn_moves(self, moves: List[Move], sq: int, f: int, r: int,
                    color: int) -> None:
        direction = 1 if color == WHITE else -1
        start_rank = 1 if color == WHITE else 6
        last_rank = 7 if color == WHITE else 0
        capture_dirs = (-1, 1)

        # Single step
        if on_board(f, r + direction):
            to_sq = square(f, r + direction)
            if self.is_empty(to_sq):
                if r + direction == last_rank:
                    for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                        self._add(moves, sq, to_sq, color, PAWN, promotion=promo)
                else:
                    self._add(moves, sq, to_sq, color, PAWN)

                # Double step from start rank
                if r == start_rank:
                    to_sq2 = square(f, r + 2 * direction)
                    if on_board(f, r + 2 * direction) and self.is_empty(to_sq2):
                        self._add(moves, sq, to_sq2, color, PAWN)

        # Captures
        for df in capture_dirs:
            tf, tr = f + df, r + direction
            if not on_board(tf, tr):
                continue
            to_sq = square(tf, tr)
            # Normal capture
            if self.is_opponent(to_sq, color):
                if tr == last_rank:
                    for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                        self._add(moves, sq, to_sq, color, PAWN,
                                  promotion=promo, capture=True)
                else:
                    self._add(moves, sq, to_sq, color, PAWN, capture=True)
            # En passant
            elif self.en_passant is not None and to_sq == self.en_passant:
                self._add(moves, sq, to_sq, color, PAWN,
                          capture=True, en_passant=True)

    def _knight_moves(self, moves: List[Move], sq: int, f: int, r: int,
                      color: int) -> None:
        for df, dr in ((2, 1), (2, -1), (-2, 1), (-2, -1),
                       (1, 2), (1, -2), (-1, 2), (-1, -2)):
            tf, tr = f + df, r + dr
            if on_board(tf, tr):
                self._try_slide_target(moves, sq, square(tf, tr), color)

    def _slider_moves(self, moves: List[Move], sq: int, f: int, r: int,
                      color: int, dirs: List[Tuple[int, int]]) -> None:
        for df, dr in dirs:
            tf, tr = f + df, r + dr
            while on_board(tf, tr):
                to_sq = square(tf, tr)
                if not self._try_slide_target(moves, sq, to_sq, color):
                    break  # blocked
                tf += df
                tr += dr

    def _try_slide_target(self, moves: List[Move], from_sq: int, to_sq: int,
                          color: int) -> bool:
        """Add a slider/knight target move. Return False if blocked (can't continue)."""
        ptype = self.pieces[from_sq][1]
        piece = self.pieces[to_sq]
        if piece is None:
            self._add(moves, from_sq, to_sq, color, ptype)
            return True
        elif piece[0] == opp(color):
            self._add(moves, from_sq, to_sq, color, ptype, capture=True)
            return False
        return False  # own piece blocks

    def _king_moves(self, moves: List[Move], sq: int, f: int, r: int,
                    color: int) -> None:
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == 0 and dr == 0:
                    continue
                tf, tr = f + df, r + dr
                if on_board(tf, tr):
                    self._try_slide_target(moves, sq, square(tf, tr), color)

        # Castling
        if self.in_check(color):
            return  # can't castle out of check

        if color == WHITE:
            # Kingside: e1g1, rook h1->f1, path f1,g1 empty
            if self.castling_rights & CASTLE_KINGSIDE:
                if (self.is_empty(square(5, 0)) and self.is_empty(square(6, 0))
                        and not self.square_attacked(square(4, 0), BLACK)
                        and not self.square_attacked(square(5, 0), BLACK)
                        and not self.square_attacked(square(6, 0), BLACK)):
                    self._add(moves, square(4, 0), square(6, 0), WHITE, KING,
                              castling=True,
                              rook_from=square(7, 0), rook_to=square(5, 0))
            # Queenside: e1c1, rook a1->d1, path b1,c1,d1 empty
            if self.castling_rights & CASTLE_QUEENSIDE:
                if (self.is_empty(square(3, 0)) and self.is_empty(square(2, 0))
                        and self.is_empty(square(1, 0))
                        and not self.square_attacked(square(4, 0), BLACK)
                        and not self.square_attacked(square(3, 0), BLACK)
                        and not self.square_attacked(square(2, 0), BLACK)):
                    self._add(moves, square(4, 0), square(2, 0), WHITE, KING,
                              castling=True,
                              rook_from=square(0, 0), rook_to=square(3, 0))
        else:
            # Kingside: e8g8, rook h8->f8
            if self.castling_rights & (CASTLE_KINGSIDE << 2):
                if (self.is_empty(square(5, 7)) and self.is_empty(square(6, 7))
                        and not self.square_attacked(square(4, 7), WHITE)
                        and not self.square_attacked(square(5, 7), WHITE)
                        and not self.square_attacked(square(6, 7), WHITE)):
                    self._add(moves, square(4, 7), square(6, 7), BLACK, KING,
                              castling=True,
                              rook_from=square(7, 7), rook_to=square(5, 7))
            # Queenside: e8c8, rook a8->d8
            if self.castling_rights & (CASTLE_QUEENSIDE << 2):
                if (self.is_empty(square(3, 7)) and self.is_empty(square(2, 7))
                        and self.is_empty(square(1, 7))
                        and not self.square_attacked(square(4, 7), WHITE)
                        and not self.square_attacked(square(3, 7), WHITE)
                        and not self.square_attacked(square(2, 7), WHITE)):
                    self._add(moves, square(4, 7), square(2, 7), BLACK, KING,
                              castling=True,
                              rook_from=square(0, 7), rook_to=square(3, 7))

    # -- Make / unmake ------------------------------------------------------

    def make_move(self, move: Move) -> None:
        color = self.side_to_move
        piece = self.pieces[move.from_sq]
        assert piece is not None and piece[0] == color, "make_move: no piece at from_sq"
        ptype = piece[1]

        # Save state for unmake
        move.prev_castling = self.castling_rights
        move.prev_ep = self.en_passant
        move.prev_halfmove = self.halfmove_clock
        move.prev_fullmove = self.fullmove_number

        # Captured piece (normal or en passant)
        captured = self.pieces[move.to_sq]
        if move.en_passant:
            cap_sq = move.to_sq - (1 if color == WHITE else -1) * 8
            captured = self.pieces[cap_sq]
            self.pieces[cap_sq] = None
        move.capture = captured is not None
        move.captured_piece = captured

        # Move the piece
        self.pieces[move.from_sq] = None
        self.pieces[move.to_sq] = (color, move.promotion if move.promotion else ptype)

        # Castling: move the rook
        if move.castling:
            self.pieces[move.rook_from] = None
            self.pieces[move.rook_to] = (color, ROOK)

        # Update castling rights
        if ptype == KING:
            self.castling_rights &= ~KING_CASTLE_CLEAR[color]
        if move.from_sq in ROOK_CASTLE_CLEAR:
            self.castling_rights &= ~ROOK_CASTLE_CLEAR[move.from_sq]
        if move.to_sq in ROOK_CASTLE_CLEAR:
            self.castling_rights &= ~ROOK_CASTLE_CLEAR[move.to_sq]

        # En passant target
        if ptype == PAWN and abs(rank_of(move.to_sq) - rank_of(move.from_sq)) == 2:
            self.en_passant = (move.from_sq + move.to_sq) // 2
        else:
            self.en_passant = None

        # Halfmove clock / fullmove
        if ptype == PAWN or move.capture:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1
        if color == BLACK:
            self.fullmove_number += 1

        self.side_to_move = opp(color)
        self.move_history.append(move)

    def unmake_move(self, move: Move) -> None:
        self.side_to_move = opp(self.side_to_move)
        color = self.side_to_move  # the mover
        # For promotions, the original piece was a PAWN; otherwise read it
        # from the destination square (which holds the moved piece).
        if move.promotion:
            ptype = PAWN
        else:
            ptype = self.pieces[move.to_sq][1] if self.pieces[move.to_sq] else PAWN

        # Restore moved piece
        self.pieces[move.from_sq] = (color, ptype)
        self.pieces[move.to_sq] = None

        # Restore captured piece (normal or en passant)
        if move.castling:
            self.pieces[move.rook_to] = None
            self.pieces[move.rook_from] = (color, ROOK)
        if move.en_passant:
            cap_sq = move.to_sq - (1 if color == WHITE else -1) * 8
            self.pieces[cap_sq] = move.captured_piece
        elif move.captured_piece is not None:
            self.pieces[move.to_sq] = move.captured_piece

        # Restore state
        self.castling_rights = move.prev_castling
        self.en_passant = move.prev_ep
        self.halfmove_clock = move.prev_halfmove
        self.fullmove_number = move.prev_fullmove

        self.move_history.pop()

    # -- SAN / PGN ----------------------------------------------------------

    def move_to_san(self, move: Move) -> str:
        """Convert a move to Standard Algebraic Notation (approximate)."""
        if move.castling:
            return "O-O-O" if move.to_sq < move.from_sq else "O-O"

        piece = self.pieces[move.from_sq]
        ptype = piece[1]
        color = piece[0]

        # Count other legal moves of same piece type/color to same target
        same_piece_targets = 0
        for m in self.generate_legal_moves():
            if m is move:
                continue
            if m.from_sq != move.from_sq and m.to_sq == move.to_sq:
                mp = self.pieces[m.from_sq]
                if mp is not None and mp[0] == color and mp[1] == ptype:
                    same_piece_targets += 1

        san = ""
        if ptype != PAWN:
            san += PIECE_SYMBOLS[ptype]
            # Disambiguation
            if same_piece_targets > 0:
                f = file_of(move.from_sq)
                r = rank_of(move.from_sq)
                file_conflict = any(
                    m is not move and m.to_sq == move.to_sq
                    and m.from_sq != move.from_sq
                    and self.pieces[m.from_sq] is not None
                    and self.pieces[m.from_sq][0] == color
                    and self.pieces[m.from_sq][1] == ptype
                    and file_of(m.from_sq) == f
                    for m in self.generate_legal_moves()
                )
                rank_conflict = any(
                    m is not move and m.to_sq == move.to_sq
                    and m.from_sq != move.from_sq
                    and self.pieces[m.from_sq] is not None
                    and self.pieces[m.from_sq][0] == color
                    and self.pieces[m.from_sq][1] == ptype
                    and rank_of(m.from_sq) == r
                    for m in self.generate_legal_moves()
                )
                if not file_conflict:
                    san += chr(ord("a") + f)
                elif not rank_conflict:
                    san += str(r + 1)
                else:
                    san += square_name(move.from_sq)

        if move.capture:
            if ptype == PAWN:
                san += chr(ord("a") + file_of(move.from_sq))
            san += "x"
        san += square_name(move.to_sq)

        if move.promotion:
            san += f"={PIECE_SYMBOLS[move.promotion]}"

        # Check / checkmate
        self.make_move(move)
        opp_color = opp(color)
        if self.in_check(opp_color):
            mate = len(self.generate_legal_moves()) == 0
            san += "#" if mate else "+"
        self.unmake_move(move)

        return san

    def parse_san(self, san: str) -> Move:
        """Parse a SAN string and return the matching legal move."""
        san = san.strip()
        if san in ("O-O", "O-O-O", "0-0", "0-0-0"):
            kingside = san in ("O-O", "0-0")
            for m in self.generate_legal_moves():
                if m.castling:
                    is_kingside = m.to_sq > m.from_sq
                    if kingside == is_kingside:
                        return m
            raise ValueError(f"Invalid castling SAN: {san!r}")

        core = san
        promo = 0
        if "=" in core:
            core, prom_part = core.split("=", 1)
            promo_char = prom_part[0]
            promo_map = {"Q": QUEEN, "R": ROOK, "B": BISHOP, "N": KNIGHT}
            promo = promo_map[promo_char]
        core = core.rstrip("+#")

        is_capture = "x" in core
        if is_capture:
            core = core.replace("x", "")

        if core[0].isupper() and core[0] in "NBRQK":
            ptype_map = {"N": KNIGHT, "B": BISHOP, "R": ROOK, "Q": QUEEN, "K": KING}
            ptype = ptype_map[core[0]]
            core = core[1:]
        else:
            ptype = PAWN

        dest = core[-2:]
        disamb = core[:-2]
        disamb_file = None
        disamb_rank = None
        if disamb:
            for ch in disamb:
                if ch in "abcdefgh":
                    disamb_file = ch
                elif ch in "12345678":
                    disamb_rank = int(ch)

        to_sq = square_from_name(dest)
        color = self.side_to_move

        for m in self.generate_legal_moves():
            if m.to_sq != to_sq:
                continue
            mp = self.pieces[m.from_sq]
            if mp is None or mp[0] != color or mp[1] != ptype:
                continue
            if m.capture != is_capture:
                continue
            if m.promotion != promo:
                continue
            if disamb_file and chr(ord("a") + file_of(m.from_sq)) != disamb_file:
                continue
            if disamb_rank and rank_of(m.from_sq) + 1 != disamb_rank:
                continue
            return m

        raise ValueError(f"No legal move matches SAN: {san!r}")

    def push_san(self, san: str) -> Move:
        """Parse a SAN move, make it, and return the Move."""
        move = self.parse_san(san)
        self.make_move(move)
        return move

    def push_uci(self, uci: str) -> Move:
        """Make a move given in UCI notation."""
        from_sq = square_from_name(uci[:2])
        to_sq = square_from_name(uci[2:4])
        promotion = 0
        if len(uci) == 5:
            promo_map = {"q": QUEEN, "r": ROOK, "b": BISHOP, "n": KNIGHT}
            promotion = promo_map[uci[4]]
        for m in self.generate_legal_moves():
            if m.from_sq == from_sq and m.to_sq == to_sq and m.promotion == promotion:
                self.make_move(m)
                return m
        raise ValueError(f"No legal move matches UCI: {uci!r}")

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.pieces = list(self.pieces)
        b.side_to_move = self.side_to_move
        b.castling_rights = self.castling_rights
        b.en_passant = self.en_passant
        b.halfmove_clock = self.halfmove_clock
        b.fullmove_number = self.fullmove_number
        b.move_history = list(self.move_history)
        return b

    # -- Display / game state -------------------------------------------------

    def display(self) -> str:
        """Human-readable board, White at the bottom. Empty squares are dots."""
        lines = []
        for rank_idx in range(7, -1, -1):
            row = []
            for file_idx in range(8):
                piece = self.pieces[square(file_idx, rank_idx)]
                if piece is None:
                    row.append(".")
                else:
                    color, ptype = piece
                    sym = PIECE_SYMBOLS[ptype]
                    row.append(sym if color == WHITE else sym.lower())
            lines.append(f"{rank_idx + 1} " + " ".join(row))
        lines.append("  a b c d e f g h")
        side = "White" if self.side_to_move == WHITE else "Black"
        lines.append(f"{side} to move")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.display()

    def is_game_over(self) -> bool:
        """True when the side to move has no legal moves or the 50-move rule hits."""
        return self.result() != "*"

    def repetition_count(self) -> int:
        """How many times the current position occurred in this game.

        Replays move_history on a copy (fine at game scale; search uses
        path keys instead of calling this in the hot loop). Compares
        board+side+castling+en-passant only — FEN counters (halfmove/
        fullmove) differ on every repetition by definition.
        """
        if not self.move_history:
            return 1
        target = self._position_key()
        replay = self.copy()
        for move in reversed(replay.move_history):
            replay.unmake_move(move)
        count = 1 if replay._position_key() == target else 0
        for move in self.move_history:
            replay.make_move(move)
            if replay._position_key() == target:
                count += 1
        return count

    def _position_key(self) -> str:
        """Position identity for repetition: first 4 FEN fields."""
        return " ".join(self.fen().split()[:4])

    def result(self) -> str:
        """``1-0`` / ``0-1`` / ``1/2-1/2`` / ``*`` (game in progress)."""
        if self.halfmove_clock >= 100:
            return "1/2-1/2"
        if self.repetition_count() >= 3:
            return "1/2-1/2"
        if self.generate_legal_moves():
            return "*"
        if self.in_check(self.side_to_move):
            return "0-1" if self.side_to_move == WHITE else "1-0"
        return "1/2-1/2"  # stalemate
