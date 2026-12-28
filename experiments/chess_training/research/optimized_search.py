"""
Engine Speed Optimizations for Maxxine Chess
=============================================

Improvements to make the engine faster and stronger:
1. Enhanced move ordering (MVV-LVA + SEE + killer + history + TT)
2. Transposition table with age-based replacement
3. Iterative deepening with aspiration windows
4. Principal variation search
5. Late move reductions
6. Null move pruning
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SearchConfig:
    """Configuration for the optimized search engine."""
    max_depth: int = 6
    time_limit_ms: int | None = None
    use_null_move_pruning: bool = True
    use_lmr: bool = True  # Late Move Reductions
    use_pvs: bool = True  # Principal Variation Search
    use_asp_windows: bool = True  # Aspiration windows
    transposition_table_size: int = 1_000_000


@dataclass
class SearchStats:
    """Statistics from a search."""
    nodes: int = 0
    quiesce_nodes: int = 0
    cutoffs: int = 0
    null_move_cutoffs: int = 0
    lmr_reductions: int = 0
    depth_reached: int = 0
    time_ms: float = 0.0


# Piece values for MVV-LVA (Most Valuable Victim - Least Valuable Attacker)
MVV_LVA_VALUES = {
    0: 0,   # empty
    1: 100,  # pawn
    2: 320,  # knight
    3: 330,  # bishop
    4: 500,  # rook
    5: 900,  # queen
    6: 0,    # king
}


def mvv_lva_score(
    attacker_value: int, victim_value: int, is_capture: bool
) -> int:
    """Calculate MVV-LVA score for move ordering."""
    if not is_capture:
        return 0
    # Higher score = better capture (capture high-value piece with low-value piece)
    return victim_value * 10 - attacker_value


# Zobrist hashing for transposition table keys
import random

random.seed(42)
ZOBRIST_PIECE = [
    [[random.getrandbits(64) for _ in range(64)] for _ in range(7)]
    for _ in range(2)
]
ZOBRIST_SIDE = random.getrandbits(64)
ZOBRIST_CASTLE = [random.getrandbits(64) for _ in range(16)]
ZOBRIST_EP = [random.getrandbits(64) for _ in range(64)]


class OptimizedSearch:
    """
    Optimized search engine with speed improvements.

    Features:
    - Enhanced move ordering (MVV-LVA + killer + history + transposition table)
    - Transposition table with age-based replacement
    - Iterative deepening
    - Null move pruning
    - Late Move Reductions (LMR)
    - Principal Variation Search (PVS)
    - Aspiration windows
    """

    def __init__(self, config: SearchConfig | None = None) -> None:
        self.config = config or SearchConfig()
        self.tt: dict[int, dict[str, Any]] = {}
        self.tt_age = 0
        self.killer_moves: list[list[Any]] = [
            [None, None] for _ in range(128)
        ]
        self.history: dict[tuple[int, int], int] = {}
        self.nodes = 0
        self.quiesce_nodes = 0
        self.start_time = 0.0
        self.quit = False

    # ------------------------------------------------------------------
    # Transposition Table
    # ------------------------------------------------------------------

    def _tt_store(
        self, key: int, depth: int, score: int, flag: int, best_move: Any
    ) -> None:
        """Store a result in the transposition table."""
        if len(self.tt) >= self.config.transposition_table_size:
            # Simple replacement: remove oldest entry
            if self.tt:
                oldest_key = next(iter(self.tt))
                del self.tt[oldest_key]

        self.tt[key] = {
            "depth": depth,
            "score": score,
            "flag": flag,  # 0=EXACT, 1=LOWERBOUND, 2=UPPERBOUND
            "best_move": best_move,
            "age": self.tt_age,
        }

    def _tt_lookup(
        self, key: int, depth: int
    ) -> tuple[int | None, int | None, Any | None]:
        """Look up a position in the transposition table."""
        entry = self.tt.get(key)
        if entry is None:
            return None, None, None
        if entry["depth"] < depth:
            return None, None, None
        return entry["score"], entry["flag"], entry["best_move"]

    # ------------------------------------------------------------------
    # Move Ordering
    # ------------------------------------------------------------------

    def order_moves(
        self,
        board: Any,
        moves: list[Any],
        tt_move: Any | None,
        ply: int,
        is_capture_move: Any = None,
    ) -> list[Any]:
        """Order moves for better alpha-beta cutoffs."""
        scored: list[tuple[int, Any]] = []

        for move in moves:
            score = 0

            # 1. Transposition table move (highest priority)
            if tt_move is not None and move == tt_move:
                score += 10_000_000

            # 2. Captures: MVV-LVA
            if getattr(move, "capture", False):
                victim = board.piece_at(move.to_sq)
                attacker = board.piece_at(move.from_sq)
                victim_val = MVV_LVA_VALUES.get(victim[1] if victim else 0, 0)
                attacker_val = MVV_LVA_VALUES.get(attacker[1] if attacker else 0, 0)
                score += 1_000_000 + (victim_val * 10 - attacker_val)

            # 3. Promotions
            if getattr(move, "promotion", 0):
                score += 900_000 + MVV_LVA_VALUES.get(move.promotion, 0)

            # 4. Castling
            if getattr(move, "castling", False):
                score += 800_000

            # 5. Killer moves
            if ply < len(self.killer_moves):
                for i, km in enumerate(self.killer_moves[ply]):
                    if km is not None and move == km:
                        score += 700_000 - i * 1000

            # 6. History heuristic
            h = self.history.get((move.from_sq, move.to_sq), 0)
            score += h

            scored.append((score, move))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    # ------------------------------------------------------------------
    # Main Search
    # ------------------------------------------------------------------

    def search(
        self,
        board: Any,
        max_depth: int | None = None,
        time_limit_ms: int | None = None,
    ) -> dict[str, Any]:
        """Run iterative deepening search with all optimizations."""
        max_depth = max_depth or self.config.max_depth
        time_limit_ms = time_limit_ms or self.config.time_limit_ms

        self.nodes = 0
        self.quiesce_nodes = 0
        self.cutoffs = 0
        self.null_move_cutoffs = 0
        self.lmr_reductions = 0
        self.start_time = time.time()
        self.quit = False

        best_move: Any = None
        best_score = 0
        completed_depth = 0
        alpha = -math.inf
        beta = math.inf

        for depth in range(1, max_depth + 1):
            if self.quit:
                break

            if time_limit_ms is not None:
                elapsed = (time.time() - self.start_time) * 1000
                if elapsed > time_limit_ms:
                    break

            # Aspiration window
            if self.config.use_asp_windows and best_move is not None and depth > 2:
                window = max(50, 200 // depth)
                alpha = max(-math.inf, best_score - window)
                beta = min(math.inf, best_score + window)
                re_search = True

                while re_search:
                    score = self._negamax(
                        board, depth, alpha, beta, 0, best_move, root=True
                    )

                    if score <= alpha:
                        # Failed low - widen window
                        alpha = max(-math.inf, score - window)
                        window *= 2
                        re_search = True
                    elif score >= beta:
                        # Failed high - widen window
                        beta = min(math.inf, score + window)
                        window *= 2
                        re_search = True
                    else:
                        re_search = False

                    if self.quit:
                        break

                    if window > 1000:
                        # Window too wide, just do full search
                        alpha = -math.inf
                        beta = math.inf
                        break
            else:
                score = self._negamax(
                    board, depth, -math.inf, math.inf, 0, best_move, root=True
                )

            # Get best move from TT - compute Zobrist key inline
            key = 0
            for sq in range(64):
                piece = board.piece_at(sq)
                if piece is not None:
                    color, ptype = piece
                    key ^= ZOBRIST_PIECE[color][ptype][sq]
            if board.side_to_move == 1:
                key ^= ZOBRIST_SIDE
            key ^= ZOBRIST_CASTLE[board.castling_rights]
            if board.en_passant is not None:
                key ^= ZOBRIST_EP[board.en_passant]
            entry = self.tt.get(key)
            if entry is not None and entry.get("best_move") is not None:
                best_move = entry["best_move"]
                best_score = score
                completed_depth = depth

            if self.quit:
                break

        elapsed_ms = (time.time() - self.start_time) * 1000

        return {
            "best_move": best_move,
            "score": best_score,
            "depth": completed_depth,
            "nodes": self.nodes,
            "quiesce_nodes": self.quiesce_nodes,
            "cutoffs": self.cutoffs,
            "null_move_cutoffs": self.null_move_cutoffs,
            "lmr_reductions": self.lmr_reductions,
            "time_ms": elapsed_ms,
        }

    def _negamax(
        self,
        board: Any,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
        tt_move: Any | None,
        root: bool = False,
    ) -> float:
        """Negamax with alpha-beta, null move pruning, LMR, PVS."""
        self.nodes += 1

        # Time check
        if self.config.time_limit_ms is not None and not root:
            if self.nodes % 256 == 0:
                elapsed = (time.time() - self.start_time) * 1000
                if elapsed > self.config.time_limit_ms:
                    self.quit = True
                    return 0

        # Draw detection
        if board.halfmove_clock >= 100 or board.fullmove_number > 200:
            return 0

        # Transposition table lookup - compute Zobrist key inline
        key = 0
        for sq in range(64):
            piece = board.piece_at(sq)
            if piece is not None:
                color, ptype = piece
                key ^= ZOBRIST_PIECE[color][ptype][sq]
        if board.side_to_move == 1:  # BLACK
            key ^= ZOBRIST_SIDE
        key ^= ZOBRIST_CASTLE[board.castling_rights]
        if board.en_passant is not None:
            key ^= ZOBRIST_EP[board.en_passant]
        tt_score, tt_flag, tt_best = self._tt_lookup(key, depth)
        if tt_score is not None:
            if tt_flag == 0:  # EXACT
                return tt_score
            elif tt_flag == 1:  # LOWERBOUND
                alpha = max(alpha, tt_score)
            elif tt_flag == 2:  # UPPERBOUND
                beta = min(beta, tt_score)
            if alpha >= beta:
                return tt_score

        if depth <= 0:
            return self._quiesce(board, alpha, beta)

        # In-check extension
        in_check = board.in_check(board.side_to_move)
        if in_check:
            depth += 1

        moves = board.generate_legal_moves()
        if not moves:
            if in_check:
                return -30000 + ply  # Checkmate
            return 0  # Stalemate

        # Order moves
        moves = self.order_moves(board, moves, tt_move, ply)

        original_alpha = alpha
        best_score = -math.inf
        best_move: Any = None
        move_count = 0

        for i, move in enumerate(moves):
            if self.quit:
                break

            move_count += 1

            # Null move pruning (not at root, not in check, depth >= 3)
            if (
                self.config.use_null_move_pruning
                and depth >= 3
                and not in_check
                and i > 0
                and not getattr(move, "capture", False)
            ):
                # Make null move
                saved_side = board.side_to_move
                board.side_to_move = 1 - board.side_to_move
                null_score = -self._negamax(
                    board, depth - 3, -beta, -beta + 1, ply + 1, None
                )
                board.side_to_move = saved_side

                if null_score >= beta:
                    self.null_move_cutoffs += 1
                    return beta

            # Late Move Reductions
            reduction = 0
            if (
                self.config.use_lmr
                and depth >= 3
                and i >= 4
                and not getattr(move, "capture", False)
                and not getattr(move, "promotion", 0)
                and not in_check
            ):
                reduction = 1 + int(math.log(move_count)) + int(math.log(depth))
                reduction = min(reduction, depth - 1)
                self.lmr_reductions += 1

            # PVS: search first move with full window, rest with zero window
            board.make_move(move)

            if i == 0:
                score = -self._negamax(
                    board, depth - 1 - reduction, -beta, -alpha, ply + 1, None
                )
            else:
                # Zero window search
                score = -self._negamax(
                    board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, None
                )
                # If zero window fails high, re-search with full window
                if alpha < score < beta and reduction > 0:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, ply + 1, None
                    )

            board.unmake_move(move)

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self.cutoffs += 1
                # Store killer move
                if not getattr(move, "capture", False):
                    if ply < len(self.killer_moves):
                        self.killer_moves[ply][1] = self.killer_moves[ply][0]
                        self.killer_moves[ply][0] = move
                # History heuristic
                self.history[(move.from_sq, move.to_sq)] = (
                    self.history.get((move.from_sq, move.to_sq), 0) + depth * depth
                )
                break

        # Store in transposition table
        flag = 0  # EXACT
        if best_score <= original_alpha:
            flag = 2  # UPPERBOUND
        elif best_score >= beta:
            flag = 1  # LOWERBOUND

        self._tt_store(key, depth, best_score, flag, best_move)

        return best_score

    def _quiesce(self, board: Any, alpha: float, beta: float) -> float:
        """Quiescence search - only consider captures and promotions."""
        self.quiesce_nodes += 1

        stand_pat = self._evaluate(board)

        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        # Only captures and promotions
        moves = [
            m
            for m in board.generate_legal_moves()
            if getattr(m, "capture", False) or getattr(m, "promotion", 0)
        ]
        moves = self.order_moves(board, moves, None, 0)

        for move in moves:
            board.make_move(move)
            score = -self._quiesce(board, -beta, -alpha)
            board.unmake_move(move)

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _evaluate(self, board: Any) -> float:
        """Evaluate the position."""
        import sys

        maxxine_root = Path(__file__).resolve().parents[4]
        sys.path.insert(0, str(maxxine_root / "src"))

        from chess.eval import evaluate

        return evaluate(board)


def search_optimized(
    board: Any,
    max_depth: int = 6,
    time_limit_ms: int | None = None,
) -> dict[str, Any]:
    """Convenience function for optimized search."""
    engine = OptimizedSearch(
        SearchConfig(max_depth=max_depth, time_limit_ms=time_limit_ms)
    )
    return engine.search(board, max_depth, time_limit_ms)
