"""
Bot Opponent Framework for Maxxine Self-Improvement
====================================================

Creates a ladder of bot opponents with varying strength levels that Maxxine
can play against to recursively self-improve. No human credentials needed.

Bot strength levels:
- Level 1: Random moves (weakest)
- Level 2: Greedy capture (material only)
- Level 3: Engine depth 1-2
- Level 4: Engine depth 3-4
- Level 5: Engine depth 5-6
- Level 6: Engine depth 7-8 (strong)
- Level 7: Engine depth 9+ with neural eval (strongest)

Maxxine starts at Level 1 and must win X games to advance to the next level.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BotLevel:
    """A bot opponent level with defined strength."""
    level: int
    name: str
    depth: int
    description: str
    win_threshold: int = 5  # games Maxxine must win to advance


# Bot ladder: progressively stronger opponents
BOT_LADDER: list[BotLevel] = [
    BotLevel(1, "Random", 0, "Picks random legal moves", win_threshold=3),
    BotLevel(2, "Greedy", 1, "Captures when possible, otherwise random", win_threshold=3),
    BotLevel(3, "Novice", 2, "Engine depth 2", win_threshold=4),
    BotLevel(4, "Intermediate", 3, "Engine depth 3", win_threshold=4),
    BotLevel(5, "Advanced", 4, "Engine depth 4", win_threshold=5),
    BotLevel(6, "Expert", 5, "Engine depth 5", win_threshold=5),
    BotLevel(7, "Master", 6, "Engine depth 6 + neural eval", win_threshold=6),
    BotLevel(8, "Grandmaster", 7, "Engine depth 7 + neural eval", win_threshold=6),
]


class BotOpponent:
    """A bot opponent that plays chess at a defined strength level."""

    def __init__(self, level: BotLevel) -> None:
        self.level = level
        self.games_played = 0
        self.games_won = 0
        self.games_lost = 0
        self.games_drawn = 0

    def select_move(self, board: Any) -> Any:
        """Select a move based on the bot's strength level."""
        import sys

        maxxine_root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(maxxine_root / "src"))

        from chess.board import Board

        legal_moves = board.generate_legal_moves()
        if not legal_moves:
            return None

        # Level 1: Pure random
        if self.level.level == 1:
            return random.choice(legal_moves)

        # Level 2: Greedy - capture if possible, otherwise random
        if self.level.level == 2:
            captures = [m for m in legal_moves if getattr(m, "capture", False)]
            if captures:
                return random.choice(captures)
            return random.choice(legal_moves)

        # Levels 3+: Use engine search
        depth = self.level.depth
        from chess.search import search

        result = search(board, max_depth=depth)
        best_move = result.best_move
        if best_move is None:
            return random.choice(legal_moves)
        return best_move

    def record_result(self, result: str) -> None:
        """Record a game result from the bot's perspective."""
        self.games_played += 1
        if result == "1-0":
            # White won; if bot is white, bot won
            self.games_won += 1
        elif result == "0-1":
            self.games_lost += 1
        elif result == "1/2-1/2":
            self.games_drawn += 1

    @property
    def win_rate(self) -> float:
        if self.games_played == 0:
            return 0.0
        return self.games_won / self.games_played


class BotLadder:
    """Manages the ladder of bot opponents for Maxxine self-improvement."""

    def __init__(self) -> None:
        self.levels = BOT_LADDER
        self.current_level_index = 0
        self.bots: dict[int, BotOpponent] = {}
        for level in self.levels:
            self.bots[level.level] = BotOpponent(level)

    @property
    def current_level(self) -> BotLevel:
        return self.levels[self.current_level_index]

    @property
    def current_bot(self) -> BotOpponent:
        return self.bots[self.current_level.level]

    def advance_level(self) -> bool:
        """Advance to the next bot level if available."""
        if self.current_level_index < len(self.levels) - 1:
            self.current_level_index += 1
            return True
        return False

    def is_complete(self) -> bool:
        """Check if Maxxine has beaten all bot levels."""
        return self.current_level_index >= len(self.levels) - 1

    def get_progress(self) -> dict[str, Any]:
        """Get ladder progress summary."""
        return {
            "current_level": self.current_level.level,
            "current_name": self.current_level.name,
            "current_depth": self.current_level.depth,
            "total_levels": len(self.levels),
            "levels_completed": self.current_level_index,
            "is_complete": self.is_complete(),
            "bot_stats": {
                level.level: {
                    "games": bot.games_played,
                    "wins": bot.games_won,
                    "losses": bot.games_lost,
                    "draws": bot.games_drawn,
                    "win_rate": round(bot.win_rate, 3),
                }
                for level, bot in zip(self.levels, [self.bots[l.level] for l in self.levels])
            },
        }


__all__ = ["BotLevel", "BotOpponent", "BotLadder", "BOT_LADDER"]
