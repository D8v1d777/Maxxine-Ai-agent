"""
Recursive Self-Improvement Loop for Maxxine Chess AI
====================================================

Maxxine plays against progressively stronger bot opponents. Each victory
against a level advances her to the next. After each level completion,
Maxxine retrains her neural network on all accumulated game data
(self-play + bot games) to become stronger.

This creates a recursive improvement cycle:
1. Play against current bot level
2. Win threshold games → advance to next level
3. Retrain neural network on all accumulated data
4. Repeat until all bot levels are beaten
5. Then ready for human play
"""

from __future__ import annotations

import json
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class SelfImprovementConfig:
    """Configuration for recursive self-improvement."""
    games_per_level: int = 20  # games to play per level before evaluation
    win_threshold_pct: float = 0.6  # 60% win rate to advance
    min_games_for_advance: int = 5  # minimum games before considering advance
    engine_depth_start: int = 3  # starting engine depth for Maxxine
    engine_depth_max: int = 7  # max engine depth
    neural_retrain_every_level: bool = True  # retrain after each level
    save_checkpoint_every_level: bool = True  # save model after each level


@dataclass
class LevelResult:
    """Result of playing against a bot level."""
    level: int
    level_name: str
    games_played: int
    maxxine_wins: int
    maxxine_losses: int
    draws: int
    win_rate: float
    advanced: bool
    games: list[dict[str, Any]] = field(default_factory=list)


class RecursiveSelfImprovement:
    """
    Manages the recursive self-improvement loop for Maxxine.

    Maxxine plays against bot opponents of increasing strength.
    After each level, she retrains her neural network on all data
    accumulated so far, becoming stronger for the next level.
    """

    def __init__(
        self,
        config: SelfImprovementConfig | None = None,
    ) -> None:
        self.config = config or SelfImprovementConfig()

        # Import training modules
        maxxine_root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(maxxine_root / "src"))

        from chess.training.bot_opponent import BotLadder, BOT_LADDER
        from chess.training.neural.evaluator import MaxxineNeuralTrainer
        from chess.board import Board

        self.BotLadder = BotLadder
        self.Board = Board

        self.ladder = BotLadder()
        self.trainer = MaxxineNeuralTrainer()
        self.current_depth = self.config.engine_depth_start

        self.level_results: list[LevelResult] = []
        self.all_games: list[dict[str, Any]] = []

        self.maxxine_root = Path(__file__).resolve().parents[3]

    def play_game_against_bot(
        self, bot: Any, maxxine_color: str = "white"
    ) -> dict[str, Any]:
        """Play a single game between Maxxine and a bot opponent.

        Returns a dict with game details including result, moves, positions.
        """
        import sys

        sys.path.insert(0, str(self.maxxine_root / "src"))

        from chess.search import search

        board = self.Board()
        moves: list[str] = []
        positions: list[str] = []
        game_id = str(uuid.uuid4())

        # Maxxine plays as white (maxxine_color) or black
        maxxine_is_white = maxxine_color == "white"

        move_count = 0
        max_moves = 200

        while move_count < max_moves:
            positions.append(board.fen())
            legal_moves = board.generate_legal_moves()

            if not legal_moves:
                break

            # Determine whose turn it is
            is_maxxine_turn = (board.side_to_move == 0) == maxxine_is_white

            if is_maxxine_turn:
                # Maxxine uses neural eval + search
                result = search(board, max_depth=self.current_depth)
                best_move = result.best_move
                if best_move is None:
                    break
            else:
                # Bot uses its own selection
                best_move = bot.select_move(board)
                if best_move is None:
                    break

            uci = best_move.uci()
            moves.append(uci)
            board.make_move(best_move)
            move_count += 1

            # Check if game is over
            legal_moves = board.generate_legal_moves()
            if not legal_moves:
                break

        # Determine result
        legal_moves = board.generate_legal_moves()
        if not legal_moves:
            if board.in_check(1 - board.side_to_move):
                # Checkmate - side to move lost
                winner_white = board.side_to_move == 1  # Black to move means White won
                if winner_white:
                    result_str = "1-0"
                else:
                    result_str = "0-1"
            else:
                result_str = "1/2-1/2"  # Stalemate
        else:
            result_str = "*"  # Cut off

        # Determine if Maxxine won
        if result_str == "1-0":
            maxxine_won = maxxine_is_white
        elif result_str == "0-1":
            maxxine_won = not maxxine_is_white
        else:
            maxxine_won = None  # Draw or incomplete

        game_record = {
            "game_id": game_id,
            "result": result_str,
            "maxxine_won": maxxine_won,
            "maxxine_color": maxxine_color,
            "moves": moves,
            "positions": positions,
            "move_count": move_count,
            "maxxine_depth": self.current_depth,
            "bot_level": bot.level.level,
            "bot_name": bot.level.name,
            "played_at": datetime.utcnow().isoformat(),
        }

        self.all_games.append(game_record)
        return game_record

    def play_level(self, level_index: int | None = None) -> LevelResult:
        """Play games against a specific bot level."""
        if level_index is None:
            level_index = self.ladder.current_level_index

        level = self.ladder.levels[level_index]
        bot = self.ladder.bots[level.level]

        print(f"\n{'='*60}")
        print(f"Level {level.level}: {level.name} (depth {level.depth})")
        print(f"Win threshold: {self.config.win_threshold_pct*100:.0f}% "
              f"(min {self.config.min_games_for_advance} games)")
        print(f"{'='*60}")

        maxxine_wins = 0
        maxxine_losses = 0
        draws = 0
        games: list[dict[str, Any]] = []

        for game_num in range(self.config.games_per_level):
            # Alternate colors
            color = "white" if game_num % 2 == 0 else "black"
            game = self.play_game_against_bot(bot, color)
            games.append(game)

            if game["maxxine_won"] is True:
                maxxine_wins += 1
            elif game["maxxine_won"] is False:
                maxxine_losses += 1
            else:
                draws += 1

            games_played = game_num + 1
            win_rate = maxxine_wins / games_played

            # Print progress every 5 games
            if (game_num + 1) % 5 == 0 or game_num == self.config.games_per_level - 1:
                print(f"  Game {game_num + 1}/{self.config.games_per_level}: "
                      f"W={maxxine_wins} L={maxxine_losses} D={draws} "
                      f"Win rate: {win_rate:.1%}")

            # Check if we can advance early
            if (games_played >= self.config.min_games_for_advance
                    and win_rate >= self.config.win_threshold_pct):
                print(f"  >> Win threshold reached! Advancing to next level.")
                break

        total_games = len(games)
        final_win_rate = maxxine_wins / total_games if total_games > 0 else 0.0
        advanced = (final_win_rate >= self.config.win_threshold_pct
                    and total_games >= self.config.min_games_for_advance)

        # Update bot stats
        bot.games_played += total_games
        bot.games_won += maxxine_losses  # bot wins when maxxine loses
        bot.games_lost += maxxine_wins
        bot.games_drawn += draws

        level_result = LevelResult(
            level=level.level,
            level_name=level.name,
            games_played=total_games,
            maxxine_wins=maxxine_wins,
            maxxine_losses=maxxine_losses,
            draws=draws,
            win_rate=final_win_rate,
            advanced=advanced,
            games=games,
        )

        self.level_results.append(level_result)

        print(f"\nLevel {level.level} Results:")
        print(f"  Games: {total_games}, Wins: {maxxine_wins}, "
              f"Losses: {maxxine_losses}, Draws: {draws}")
        print(f"  Win rate: {final_win_rate:.1%}")
        print(f"  Advanced: {advanced}")

        if advanced and not self.ladder.is_complete():
            self.ladder.advance_level()
            # Increase Maxxine's engine depth for stronger play
            if self.current_depth < self.config.engine_depth_max:
                self.current_depth += 1
                print(f"  >> Maxxine engine depth increased to {self.current_depth}")

            # Retrain neural network on all accumulated data
            if self.config.neural_retrain_every_level:
                print(f"\n  >> Retraining neural network on {len(self.all_games)} games...")
                self.retrain_neural_network()

        return level_result

    def retrain_neural_network(self) -> dict[str, Any]:
        """Retrain the neural network on all accumulated game data."""
        import sqlite3

        db_path = str(self.maxxine_root / "data" / "training.db")

        # Save all self-play/bot game positions as training examples
        with sqlite3.connect(db_path) as conn:
            for game in self.all_games[-50:]:  # Last 50 games for efficiency
                if game["maxxine_won"] is None:
                    continue  # Skip incomplete games

                result = game["result"]
                positions = game["positions"]
                moves = game["moves"]

                # Create training examples from each position in the game
                for i, (fen, move_uci) in enumerate(zip(positions[:-1], moves)):
                    # Determine if the player to move won
                    side_white = fen.split()[1] == "w"

                    if result == "1-0":
                        target_val = 1.0 if side_white else -1.0
                    elif result == "0-1":
                        target_val = -1.0 if side_white else 1.0
                    else:
                        target_val = 0.0

                    conn.execute(
                        """INSERT INTO training_examples
                           (source_name, fen, move_uci, move_san, side_to_move,
                            result, elo, ply, white_elo, black_elo, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            f"selfplay_level_{game['bot_level']}",
                            fen,
                            move_uci,
                            move_uci,
                            "white" if side_white else "black",
                            result,
                            2400.0,  # Treat self-play as 2400+ level
                            i + 1,
                            2400.0,
                            2400.0,
                            datetime.utcnow().isoformat(),
                        ),
                    )

        # Retrain the neural network
        print("  Retraining neural network...")
        train_result = self.trainer.train(epochs=3, limit=2000)
        print(f"  Retrain complete: val_loss={train_result.get('best_val_loss', 'N/A')}")

        return train_result

    def run_self_improvement(self) -> dict[str, Any]:
        """Run the complete recursive self-improvement loop."""
        print("=" * 60)
        print("MAXXINE RECURSIVE SELF-IMPROVEMENT")
        print("=" * 60)
        print(f"Starting at Level {self.ladder.current_level.level}: "
              f"{self.ladder.current_level.name}")
        print(f"Engine depth: {self.current_depth}")
        print(f"Target: Beat all {len(self.ladder.levels)} bot levels")
        print()

        while not self.ladder.is_complete():
            result = self.play_level()

            if not result.advanced:
                print(f"\n!! Maxxine did not advance from Level {result.level}.")
                print(f"   Win rate: {result.win_rate:.1%} "
                      f"(need {self.config.win_threshold_pct:.1%})")
                print(f"   Consider more training or depth increase.")
                break

        # Final summary
        print("\n" + "=" * 60)
        print("SELF-IMPROVEMENT COMPLETE")
        print("=" * 60)

        total_games = sum(r.games_played for r in self.level_results)
        total_wins = sum(r.maxxine_wins for r in self.level_results)
        total_losses = sum(r.maxxine_losses for r in self.level_results)
        total_draws = sum(r.draws for r in self.level_results)
        overall_win_rate = total_wins / total_games if total_games > 0 else 0.0

        print(f"Levels completed: {len(self.level_results)}/{len(self.ladder.levels)}")
        print(f"Total games: {total_games}")
        print(f"Maxxine wins: {total_wins}, Losses: {total_losses}, Draws: {total_draws}")
        print(f"Overall win rate: {overall_win_rate:.1%}")
        print(f"Final engine depth: {self.current_depth}")
        print(f"All bot levels beaten: {self.ladder.is_complete()}")

        if self.ladder.is_complete():
            print("\n>>> MAXXINE HAS BEATEN ALL BOT LEVELS <<<")
            print(">>> Ready for human play deployment <<<")

        return {
            "levels_completed": len(self.level_results),
            "total_levels": len(self.ladder.levels),
            "total_games": total_games,
            "total_wins": total_wins,
            "total_losses": total_losses,
            "total_draws": total_draws,
            "overall_win_rate": overall_win_rate,
            "final_depth": self.current_depth,
            "all_levels_beaten": self.ladder.is_complete(),
            "ladder_progress": self.ladder.get_progress(),
            "level_results": [
                {
                    "level": r.level,
                    "name": r.level_name,
                    "games": r.games_played,
                    "wins": r.maxxine_wins,
                    "losses": r.maxxine_losses,
                    "draws": r.draws,
                    "win_rate": r.win_rate,
                    "advanced": r.advanced,
                }
                for r in self.level_results
            ],
        }


if __name__ == "__main__":
    import json as _json

    improvement = RecursiveSelfImprovement()
    result = improvement.run_self_improvement()
    print(_json.dumps(result, indent=2))
