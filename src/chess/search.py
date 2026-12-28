"""
Search engine: negamax with alpha-beta pruning, iterative deepening,
transposition table, move ordering, and quiescence search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, List
import math

from .board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, opp, square_name
from .eval import evaluate, MATERIAL, _is_endgame


# ---------------------------------------------------------------------------
# Transposition table entry
# ---------------------------------------------------------------------------

@dataclass
class TTEntry:
    key: int
    depth: int
    score: int
    flag: int          # 0=EXACT, 1=LOWERBOUND, 2=UPPERBOUND
    best_move: Optional[Move] = None


EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2


# ---------------------------------------------------------------------------
# Zobrist hashing
# ---------------------------------------------------------------------------

import random
random.seed(42)

# Piece/square keys: [color][ptype][sq]
ZOBRIST_PIECE = [
    [[random.getrandbits(64) for _ in range(64)] for _ in range(7)]  # index by ptype, 0 unused
    for _ in range(2)
]
ZOBRIST_SIDE = random.getrandbits(64)
ZOBRIST_CASTLE = [random.getrandbits(64) for _ in range(16)]
ZOBRIST_EP = [random.getrandbits(64) for _ in range(64)]


def _board_key(board: Board) -> int:
    key = 0
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            color, ptype = piece
            key ^= ZOBRIST_PIECE[color][ptype][sq]
    if board.side_to_move == BLACK:
        key ^= ZOBRIST_SIDE
    key ^= ZOBRIST_CASTLE[board.castling_rights]
    if board.en_passant is not None:
        key ^= ZOBRIST_EP[board.en_passant]
    return key


def _game_history_keys(board: Board) -> List[int]:
    """Zobrist keys for every position in the game so far (including current).

    Replays history on a copy by unmaking to the start, then making
    forward. Only used once per search() call, not in the hot loop.
    """
    if not board.move_history:
        return [_board_key(board)]
    replay = board.copy()
    for move in reversed(replay.move_history):
        replay.unmake_move(move)
    keys = [_board_key(replay)]
    for move in board.move_history:
        replay.make_move(move)
        keys.append(_board_key(replay))
    return keys


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------

def _score_move(board: Board, move: Move, tt_move: Optional[Move],
                killer_moves: List[Optional[Move]], ply: int,
                history: Dict[tuple, int]) -> int:
    if tt_move is not None and move == tt_move:
        return 10_000_000

    if move.capture:
        # MVV-LVA: victim value - attacker value
        victim = board.piece_at(move.to_sq)
        attacker = board.piece_at(move.from_sq)
        victim_val = MATERIAL[victim[1]] if victim else 0
        attacker_val = MATERIAL[attacker[1]] if attacker else 0
        return 1_000_000 + (victim_val * 10 - attacker_val)

    if move.promotion:
        return 900_000 + MATERIAL[move.promotion]

    if move.castling:
        return 800_000

    # Killer moves
    for i, km in enumerate(killer_moves[ply] if ply < len(killer_moves) else []):
        if km is not None and move == km:
            return 700_000 - i * 1000

    # History heuristic
    h = history.get((move.from_sq, move.to_sq), 0)
    return h


def _order_moves(board: Board, moves: List[Move], tt_move: Optional[Move],
                 killer_moves: List[List[Optional[Move]]], ply: int,
                 history: Dict[tuple, int]) -> List[Move]:
    scored = [
        (_score_move(board, m, tt_move, killer_moves, ply, history), m)
        for m in moves
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored]


# ---------------------------------------------------------------------------
# Search result
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    best_move: Optional[Move]
    score: int
    depth: int
    nodes: int


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class Search:
    def __init__(self) -> None:
        self.tt: Dict[int, TTEntry] = {}
        self.nodes = 0
        self.quit = False
        self._path_keys: Optional[List[int]] = None
        self._game_keys: List[int] = []
        self.killer_moves: List[List[Optional[Move]]] = [
            [None, None] for _ in range(128)
        ]
        self.history: Dict[tuple, int] = {}

    # -- Quiescence ----------------------------------------------------------

    def quiesce(self, board: Board, alpha: int, beta: int) -> int:
        self.nodes += 1
        if self.quit or self._time_up():
            return evaluate(board)
        stand_pat = evaluate(board)

        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        # Only consider captures (and promotions as quasi-captures)
        moves = [
            m for m in board.generate_legal_moves()
            if m.capture or m.promotion
        ]
        moves = _order_moves(board, moves, None, self.killer_moves, 0, self.history)

        for move in moves:
            board.make_move(move)
            score = -self.quiesce(board, -beta, -alpha)
            board.unmake_move(move)
            if self.quit:
                return alpha

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    # -- Negamax with alpha-beta --------------------------------------------

    def negamax(self, board: Board, depth: int, alpha: int, beta: int,
                ply: int, tt_move: Optional[Move] = None) -> int:
        self.nodes += 1
        if self.quit or self._time_up():
            return 0

        # 50-move rule
        if board.halfmove_clock >= 100 or board.fullmove_number > 200:
            return 0

        # Threefold repetition within the search tree: if this position
        # already occurred twice on the current path, score it as a draw
        # so the engine does not shuffle into loops (the old Rg7+/Rg8+
        # forever behaviour). Path keys are maintained by search().
        if ply > 0 and self._path_keys:
            key_now = _board_key(board)
            if self._path_keys.count(key_now) >= 2:
                return 0

        key = _board_key(board)

        # Transposition table lookup
        entry = self.tt.get(key)
        if entry is not None and entry.depth >= depth:
            if entry.flag == EXACT:
                return entry.score
            if entry.flag == LOWERBOUND:
                alpha = max(alpha, entry.score)
            elif entry.flag == UPPERBOUND:
                beta = min(beta, entry.score)
            if alpha >= beta:
                return entry.score

        if depth == 0:
            return self.quiesce(board, alpha, beta)

        # In-check extension: if in check, search one ply deeper
        in_check = board.in_check(board.side_to_move)
        if in_check:
            depth += 1

        moves = board.generate_legal_moves()
        if not moves:
            # Checkmate or stalemate
            if in_check:
                return -30000 + ply  # checkmate: worse the deeper it is
            return 0  # stalemate

        moves = _order_moves(board, moves, tt_move, self.killer_moves, ply, self.history)

        original_alpha = alpha
        best_score = -math.inf
        best_move: Optional[Move] = None

        for move in moves:
            board.make_move(move)
            if self._path_keys is not None:
                self._path_keys.append(_board_key(board))
            score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            if self._path_keys is not None:
                self._path_keys.pop()
            board.unmake_move(move)
            if self.quit:
                return 0

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
            if alpha >= beta:
                # Beta cutoff: store killer move
                if not move.capture:
                    self.killer_moves[ply][1] = self.killer_moves[ply][0]
                    self.killer_moves[ply][0] = move
                self.history[(move.from_sq, move.to_sq)] = \
                    self.history.get((move.from_sq, move.to_sq), 0) + depth * depth
                break

        # Store in transposition table
        flag = EXACT
        if best_score <= original_alpha:
            flag = UPPERBOUND
        elif best_score >= beta:
            flag = LOWERBOUND

        self.tt[key] = TTEntry(
            key=key,
            depth=depth,
            score=best_score,
            flag=flag,
            best_move=best_move,
        )

        return best_score

    # -- Iterative deepening driver -----------------------------------------

    def search(self, board: Board, max_depth: int,
               time_limit_ms: Optional[int] = None) -> SearchResult:
        import time

        self.nodes = 0
        self.quit = False
        self.deadline: Optional[float] = None
        self._check_counter = 0
        self.killer_moves = [[None, None] for _ in range(128)]
        self.history = {}

        # Seed repetition tracking with the actual game history so the
        # engine avoids moves that repeat a position for the third time
        # (e.g. shuffling rook checks). _path_keys = game path + search path.
        self._game_keys = _game_history_keys(board)
        self._path_keys = list(self._game_keys)

        start_time = time.time()
        if time_limit_ms is not None:
            self.deadline = start_time + time_limit_ms / 1000.0
        best_move: Optional[Move] = None
        best_score = 0
        completed_depth = 0

        for depth in range(1, max_depth + 1):
            if self.quit or self._time_up():
                break
            tt_move = best_move  # use previous iteration's best move for ordering
            # Snapshot root TT entry so an aborted iteration can be discarded:
            # keeping a best move from a half-finished depth is how engines
            # hang pieces.
            prev_entry = self.tt.get(_board_key(board))
            prev_move = prev_entry.best_move if prev_entry else None
            prev_score = prev_entry.score if prev_entry else 0
            score = self.negamax(board, depth, -math.inf, math.inf, 0, tt_move or prev_move)
            if self.quit or self._time_up():
                # Iteration aborted mid-search: restore last completed result.
                best_move = prev_move or best_move
                best_score = prev_score if prev_move is not None else best_score
                break
            entry = self.tt.get(_board_key(board))
            if entry is not None and entry.best_move is not None:
                best_move = entry.best_move
                best_score = score
            elif prev_move is not None:
                best_move = prev_move
                best_score = prev_score
            completed_depth = depth

        if best_move is None:
            legal = board.generate_legal_moves()
            best_move = legal[0] if legal else None

        return SearchResult(
            best_move=best_move,
            score=best_score,
            depth=completed_depth,
            nodes=self.nodes,
        )

    def _time_up(self) -> bool:
        """Check the deadline every 2048 nodes (time.time() is not free)."""
        if self.deadline is None:
            return False
        self._check_counter += 1
        if self._check_counter % 2048:
            return False
        import time
        if time.time() >= self.deadline:
            self.quit = True
            return True
        return False

    def stop(self) -> None:
        self.quit = True


# Module-level convenience function
_searcher = Search()


def search(board: Board, max_depth: int = 4,
           time_limit_ms: Optional[int] = None) -> SearchResult:
    """Run iterative deepening negamax search on ``board``."""
    return _searcher.search(board, max_depth, time_limit_ms)
