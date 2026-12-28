"""
Self-Play Training for Maxxine Chess
=====================================

Maxxine plays against itself using the chess engine core (board.py, search.py,
eval.py) to generate additional training data and improve through iteration.

Each self-play game produces:
- A sequence of (FEN, move) positions with outcomes
- Training data that can be used to improve the evaluation function
"""

from __future__ import annotations

import json
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class SelfPlayConfig:
    """Configuration for self-play training."""
    num_games: int = 100
    engine_depth: int = 6
    max_moves: int = 200
    save_every: int = 10


@dataclass
class GameResult:
    """Result of a self-play game."""
    game_id: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    moves: list[str]  # UCI moves
    positions: list[str]  # FEN positions before each move


class SelfPlayTrainer:
    """Runs self-play games using Maxxine's chess engine."""

    def __init__(
        self,
        config: SelfPlayConfig | None = None,
        db_path: Path | None = None,
    ) -> None:
        self.config = config or SelfPlayConfig()
        if db_path is None:
            maxxine_root = Path(__file__).resolve().parents[3]
            db_path = maxxine_root / "data" / "training.db"
        self.db_path = db_path

        # Import the chess engine
        maxxine_root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(maxxine_root / "src"))

        from chess.board import Board, WHITE, BLACK
        from chess.search import search
        from chess.eval import evaluate

        self.Board = Board
        self.WHITE = WHITE
        self.BLACK = BLACK
        self.search_fn = search
        self.evaluate = evaluate

    def play_game(self, depth: int | None = None) -> GameResult:
        """Play a single self-play game.

        Both sides use the same engine (Maxxine) to play against itself.
        """
        depth = depth or self.config.engine_depth
        board = self.Board()
        moves: list[str] = []
        positions: list[str] = []
        game_id = str(uuid.uuid4())

        for move_num in range(self.config.max_moves):
            # Record position before the move
            positions.append(board.fen())

            # Search for the best move using the module-level search function
            result = self.search_fn(board, max_depth=depth)
            best_move = result.best_move

            if best_move is None:
                # No legal moves - game over (checkmate or stalemate)
                break

            uci = best_move.uci()
            moves.append(uci)
            board.make_move(best_move)

            # Check if game is over
            legal_moves = board.generate_legal_moves()
            if not legal_moves:
                break

        # Determine result
        legal_moves = board.generate_legal_moves()
        if not legal_moves:
            if board.in_check(1 - board.side_to_move):
                # Checkmate - the side to move lost
                winner_white = board.side_to_move == self.BLACK
                result = "1-0" if winner_white else "0-1"
            else:
                result = "1/2-1/2"  # Stalemate
        else:
            result = "*"  # Game cut off by move limit

        return GameResult(
            game_id=game_id,
            result=result,
            moves=moves,
            positions=positions,
        )

    def run_self_play(
        self,
        num_games: int | None = None,
        save_db: bool = True,
    ) -> dict[str, Any]:
        """Run multiple self-play games and optionally store results."""
        num_games = num_games or self.config.num_games
        results: list[GameResult] = []

        print(f"Running {num_games} self-play games (depth={self.config.engine_depth})...")

        for i in range(num_games):
            game = self.play_game()
            results.append(game)

            if (i + 1) % self.config.save_every == 0:
                print(f"  Completed {i + 1}/{num_games} games")

                if save_db:
                    self._save_games_to_db(results[-self.config.save_every:])

        if save_db and results:
            remaining = len(results) % self.config.save_every
            if remaining:
                self._save_games_to_db(results[-remaining:])

        # Summary
        white_wins = sum(1 for g in results if g.result == "1-0")
        black_wins = sum(1 for g in results if g.result == "0-1")
        draws = sum(1 for g in results if g.result == "1/2-1/2")

        summary = {
            "games_played": len(results),
            "white_wins": white_wins,
            "black_wins": black_wins,
            "draws": draws,
            "avg_moves": sum(len(g.moves) for g in results) / len(results) if results else 0,
            "engine_depth": self.config.engine_depth,
        }

        print("Self-play complete:")
        for key, value in summary.items():
            print(f"  {key}: {value}")

        return summary

    def _save_games_to_db(self, games: list[GameResult]) -> None:
        """Save self-play games to the training database."""
        with sqlite3.connect(self.db_path) as conn:
            for game in games:
                conn.execute(
                    """INSERT OR IGNORE INTO self_play_games
                       (game_id, result, moves, positions, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        game.game_id,
                        game.result,
                        json.dumps(game.moves),
                        json.dumps(game.positions),
                        datetime.utcnow().isoformat(),
                    ),
                )


if __name__ == "__main__":
    import json as _json

    num_games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    trainer = SelfPlayTrainer(
        SelfPlayConfig(num_games=num_games, engine_depth=depth)
    )
    summary = trainer.run_self_play()
    print(_json.dumps(summary, indent=2))
