"""Self-play training loop for the chess engine.

Pits two :class:`ChessMaxxineAgent` instances against each other, playing
complete games from the standard starting position. Each game records the
sequence of positions (FEN) and the final result, producing training data
suitable for supervised or reinforcement learning without touching
``training.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from maxxine import AgentConfig, Framework

from .agent import ChessMaxxineAgent
from .board import Board, WHITE, BLACK


@dataclass
class GameResult:
    """Outcome of a single self-play game."""

    white_agent: str
    black_agent: str
    result: str  # "1-0", "0-1", "1/2-1/2", or "*"
    moves: int
    positions: list[str] = field(default_factory=list)  # FENs before each move
    opening_fen: str = ""


@dataclass
class SelfPlayConfig:
    """Configuration for the self-play loop."""

    games: int = 10
    max_depth: int = 4
    max_moves_per_game: int = 200
    framework: Union[str, Framework] = Framework.LANGCHAIN
    config: Optional[AgentConfig] = None
    starting_fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class SelfPlay:
    """Runs self-play games between two engine-driven agents.

    Parameters
    ----------
    config : SelfPlayConfig | None
        Self-play configuration. Uses defaults if not provided.
    white_agent : ChessMaxxineAgent | None
        Agent playing White. Created from config if omitted.
    black_agent : ChessMaxxineAgent | None
        Agent playing Black. Created from config if omitted.
    on_game_end : callable | None
        Optional callback invoked with each completed :class:`GameResult`.
    """

    def __init__(
        self,
        config: Optional[SelfPlayConfig] = None,
        white_agent: Optional[ChessMaxxineAgent] = None,
        black_agent: Optional[ChessMaxxineAgent] = None,
        on_game_end: Optional[Callable[[GameResult], None]] = None,
    ) -> None:
        self.config = config or SelfPlayConfig()
        cfg = self.config.config or AgentConfig()

        self.white_agent = white_agent or ChessMaxxineAgent(
            name="White",
            framework=self.config.framework,
            config=cfg,
            max_depth=self.config.max_depth,
        )
        self.black_agent = black_agent or ChessMaxxineAgent(
            name="Black",
            framework=self.config.framework,
            config=cfg,
            max_depth=self.config.max_depth,
        )
        self.on_game_end = on_game_end

        self.results: list[GameResult] = []
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0

    # ------------------------------------------------------------------
    # Game play
    # ------------------------------------------------------------------

    def play_game(
        self,
        board: Optional[Board] = None,
        fen: Optional[str] = None,
    ) -> GameResult:
        """Play a single self-play game.

        Parameters
        ----------
        board : Board | None
            Starting board. If omitted, ``fen`` (or the config starting FEN)
            is used.
        fen : str | None
            Starting FEN, used when ``board`` is not provided.

        Returns
        -------
        GameResult
            The recorded outcome of the game.
        """
        if board is not None:
            b = board.copy()
        else:
            start_fen = fen or self.config.starting_fen
            b = Board(fen=start_fen)

        opening_fen = self._fen_of(b)
        positions: list[str] = []

        move_count = 0
        for move_count in range(1, self.config.max_moves_per_game + 1):
            # Record the position before the move.
            positions.append(self._fen_of(b))

            agent = self.white_agent if self._is_white_turn(b) else self.black_agent

            result = agent.play(b)
            if result is None or not result.success or result.output == "none":
                # No legal move available -> game over.
                break

        final_result = self._game_result(b)
        self._record(b, final_result, positions, opening_fen, move_count)
        return self.results[-1]

    def run(self) -> list[GameResult]:
        """Play ``config.games`` self-play games and return all results."""
        self.results = []
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0

        for _ in range(self.config.games):
            result = self.play_game()
            # play_game() already records the result via _record(); do not
            # append again here, or results would be doubled.
            if self.on_game_end is not None:
                try:
                    self.on_game_end(result)
                except Exception:  # noqa: BLE001
                    pass

            if result.result == "1-0":
                self.white_wins += 1
            elif result.result == "0-1":
                self.black_wins += 1
            else:
                self.draws += 1

        return self.results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_white_turn(self, board: Board) -> bool:
        return board.side_to_move == WHITE

    def _game_result(self, board: Board) -> str:
        """Determine the game result from a board.

        Detects checkmate/stalemate via legal move generation, falling back
        to "*" if the game is not over. Wraps engine calls defensively so a
        degenerate board state (e.g. a missing king) cannot crash the loop.
        """
        try:
            moves = board.generate_legal_moves()
        except Exception:  # noqa: BLE001
            # Engine reached a degenerate position; treat the side to move as
            # having lost.
            return "0-1" if board.side_to_move == WHITE else "1-0"
        if moves:
            return "*"  # game not over

        try:
            in_check = board.in_check(board.side_to_move)
        except Exception:  # noqa: BLE001
            # No king on the board for the side to move -> checkmated.
            return "0-1" if board.side_to_move == WHITE else "1-0"
        if in_check:
            # Side to move is in check with no legal moves -> checkmate.
            # The side to move loses, so the other side wins.
            if board.side_to_move == WHITE:
                return "0-1"  # White checkmated
            return "1-0"  # Black checkmated
        return "1/2-1/2"  # stalemate -> draw

    def _record(
        self,
        board: Board,
        result: str,
        positions: list[str],
        opening_fen: str,
        move_count: int,
    ) -> None:
        game = GameResult(
            white_agent=self.white_agent.name,
            black_agent=self.black_agent.name,
            result=result,
            moves=move_count,
            positions=positions,
            opening_fen=opening_fen,
        )
        self.results.append(game)

    @staticmethod
    def _fen_of(board: Board) -> str:
        fen = getattr(board, "fen", None)
        if callable(fen):
            try:
                return fen()
            except Exception:  # noqa: BLE001
                return str(board)
        return str(board)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a summary dictionary of all games played so far."""
        total = len(self.results)
        return {
            "games": total,
            "white_wins": self.white_wins,
            "black_wins": self.black_wins,
            "draws": self.draws,
            "white_win_rate": self.white_wins / total if total else 0.0,
            "black_win_rate": self.black_wins / total if total else 0.0,
            "draw_rate": self.draws / total if total else 0.0,
            "avg_moves": (
                sum(r.moves for r in self.results) / total if total else 0.0
            ),
        }

    def training_data(self) -> list[dict[str, str]]:
        """Return positions paired with game outcomes for training.

        Each entry maps a FEN position to the game result.
        """
        data: list[dict[str, str]] = []
        for game in self.results:
            for fen in game.positions:
                data.append({"fen": fen, "result": game.result})
        return data

    def __repr__(self) -> str:
        return (
            f"SelfPlay(games={self.config.games}, "
            f"depth={self.config.max_depth}, "
            f"played={len(self.results)})"
        )


__all__ = ["SelfPlay", "SelfPlayConfig", "GameResult"]
