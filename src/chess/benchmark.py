"""Benchmark gauntlet: does a configuration actually play better?

    python -m chess.benchmark --games 20 --movetime 1000
    python -m chess.benchmark --games 20 --movetime 1000 --neural-weight 0.5

Runs engine-vs-engine games from a small suite of starting positions,
alternating colors, at a fixed time per move. Reports W/D/L and score.
Compare two runs at equal time controls — that delta, not training
loss, is the evidence for or against the neural blend. Small samples
are noisy; treat <20 games as a smoke test, not a verdict.

Note on fairness: the neural configuration still runs the same search;
only leaf evaluation changes. Time controls are enforced per move via
the search deadline, so slower neural eval costs nodes fairly.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

from .board import Board
from .search import search

OPENINGS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 4",
    "r2q1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPP3PP/R2QKB1R w KQ - 0 7",
]


@dataclass
class MatchStats:
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    plies: int = 0
    elapsed_s: float = 0.0

    @property
    def score_pct(self) -> float:
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games * 100.0

    def record(self, result: str, engine_is_white: bool, plies: int) -> None:
        self.games += 1
        self.plies += plies
        if result == "1/2-1/2":
            self.draws += 1
        elif (result == "1-0") == engine_is_white:
            self.wins += 1
        else:
            self.losses += 1


def play_game(fen: str, engine_white: bool, movetime_ms: int,
              max_plies: int = 200, depth_cap: int = 6) -> tuple[str, int]:
    """Engine (config under test) vs handcrafted baseline, alternating by color.

    The two sides differ ONLY by the MAXXINE_NEURAL_WEIGHT env var that
    the caller sets before each engine move — see run_gauntlet().
    """
    import os

    board = Board(fen=fen)
    while board.result() == "*" and len(board.move_history) < max_plies:
        engine_turn = (board.side_to_move == 0) == engine_white  # WHITE == 0
        os.environ["MAXXINE_NEURAL_WEIGHT"] = (
            os.environ.get("_MX_TEST_WEIGHT", "0") if engine_turn else "0"
        )
        res = search(board, max_depth=depth_cap, time_limit_ms=movetime_ms)
        if res.best_move is None:
            break
        board.make_move(res.best_move)
    return board.result(), len(board.move_history)


def run_gauntlet(games: int, movetime_ms: int, neural_weight: float,
                 max_plies: int = 200) -> MatchStats:
    import os

    os.environ["_MX_TEST_WEIGHT"] = str(neural_weight)
    stats = MatchStats()
    start = time.time()
    for i in range(games):
        fen = OPENINGS[i % len(OPENINGS)]
        engine_white = (i % 2 == 0)  # alternate every game; White-first bias otherwise
        result, plies = play_game(fen, engine_white, movetime_ms, max_plies)
        if result == "*":  # hit move cap undecided: score as draw
            result = "1/2-1/2"
        stats.record(result, engine_white, plies)
        print(f"game {i + 1}/{games}: fen#{i % len(OPENINGS)} "
              f"engine={'White' if engine_white else 'Black'} "
              f"result={result} plies={plies}  "
              f"running W{stats.wins}/D{stats.draws}/L{stats.losses} "
              f"({stats.score_pct:.1f}%)", flush=True)
    stats.elapsed_s = time.time() - start
    return stats


def main(argv=None) -> int:  # noqa: ANN001
    parser = argparse.ArgumentParser(
        description="Maxxine gauntlet: neural blend vs handcrafted baseline")
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--movetime", type=int, default=1000,
                        help="ms per move (default 1000)")
    parser.add_argument("--neural-weight", type=float, default=0.0,
                        help="blend weight for the tested side (baseline is always 0)")
    parser.add_argument("--max-plies", type=int, default=200)
    args = parser.parse_args(argv)

    print(f"Gauntlet: {args.games} games, {args.movetime}ms/move, "
          f"neural_weight={args.neural_weight} vs 0.0 (handcrafted)")
    stats = run_gauntlet(args.games, args.movetime, args.neural_weight, args.max_plies)
    print(f"\nRESULT (tested side): {stats.wins}W {stats.draws}D {stats.losses}L "
          f"= {stats.score_pct:.1f}% over {stats.games} games "
          f"({stats.elapsed_s:.1f}s, avg {stats.plies / max(1, stats.games):.1f} plies/game)")
    if stats.games < 20:
        print("WARNING: <20 games is a smoke test, not evidence. Run more games.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
