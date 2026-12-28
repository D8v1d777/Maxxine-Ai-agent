"""MaxxineAgent wrapper for chess positions.

Integrates the chess engine core (board/search/eval) with the Maxxine agent
framework. A ChessMaxxineAgent takes chess positions (FEN) as prompts and
returns best moves computed by the engine's search, while still exposing the
standard Maxxine AgentResult interface.
"""

from __future__ import annotations

from typing import Optional, Union

from maxxine import AgentConfig, AgentResult, Framework, MaxxineAgent

from .board import Board, Move
from .search import search


class ChessMaxxineAgent:
    """A MaxxineAgent that plays chess using the engine core.

    Parameters
    ----------
    name : str
        Human-readable name for the agent (e.g. "White", "Black").
    framework : str | Framework
        Maxxine framework name (kept for interface compatibility; the move
        itself is computed by the engine, not the LLM backend).
    config : AgentConfig | None
        Maxxine agent configuration.
    max_depth : int
        Search depth used by the engine when selecting a move.
    """

    def __init__(
        self,
        name: str = "ChessAgent",
        framework: Union[str, Framework] = Framework.LANGCHAIN,
        config: Optional[AgentConfig] = None,
        max_depth: int = 4,
    ) -> None:
        self.name = name
        self.max_depth = max_depth
        self.config = config or AgentConfig()
        # The move always comes from the chess engine, never an LLM.
        # Keep a MaxxineAgent handle for interface compatibility, but do
        # not let backend construction (or a missing API key) break chess:
        # fall back to a minimal shim carrying just framework/model.
        try:
            self.maxxine_agent = MaxxineAgent(
                framework=framework,
                config=self.config,
            )
        except Exception:  # noqa: BLE001 - chess must work with no keys installed
            class _Shim:
                framework = Framework(framework) if isinstance(framework, Framework) else Framework(str(framework).lower())
                config = self.config

            self.maxxine_agent = _Shim()  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Move selection via the engine
    # ------------------------------------------------------------------

    def run(self, fen: str) -> AgentResult:
        """Run the chess agent on a FEN position prompt.

        Parses the FEN into a :class:`Board`, runs the engine search to find
        the best move, and returns an :class:`AgentResult` whose ``output`` is
        the move in UCI notation.

        Parameters
        ----------
        fen : str
            Forsyth-Edwards Notation position string.

        Returns
        -------
        AgentResult
            Result containing the best move in ``output`` (UCI string), or
            ``"none"`` when there are no legal moves (game over).
        """
        try:
            board = Board(fen=fen)
        except Exception as exc:  # noqa: BLE001
            return AgentResult(
                success=False,
                output="",
                framework=self.maxxine_agent.framework.value,
                model=self.maxxine_agent.config.model,
                error=f"Invalid FEN: {exc}",
                metadata={"fen": fen},
            )

        try:
            result = search(board, max_depth=self.max_depth)
            best_move = result.best_move
        except Exception as exc:  # noqa: BLE001
            return AgentResult(
                success=False,
                output="",
                framework=self.maxxine_agent.framework.value,
                model=self.maxxine_agent.config.model,
                error=f"Search failed: {exc}",
                metadata={"fen": fen},
            )

        if best_move is None:
            return AgentResult(
                success=True,
                output="none",
                framework=self.maxxine_agent.framework.value,
                model=self.maxxine_agent.config.model,
                metadata={"move": None, "fen": fen, "uci": None},
            )

        move_str = self._move_to_uci(best_move)

        return AgentResult(
            success=True,
            output=move_str,
            framework=self.maxxine_agent.framework.value,
            model=self.maxxine_agent.config.model,
            metadata={
                "move": best_move,
                "fen": fen,
                "uci": move_str,
            },
        )

    def select_move(self, board: Board) -> Optional[Move]:
        """Return the best engine move for a board without FEN parsing."""
        try:
            result = search(board, max_depth=self.max_depth)
            return result.best_move
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _move_to_uci(move: Move) -> str:
        """Convert a Move to its UCI string."""
        uci = getattr(move, "uci", None)
        if callable(uci):
            return uci()
        return str(move)

    # ------------------------------------------------------------------
    # Convenience: play one move on a board
    # ------------------------------------------------------------------

    def play(self, board: Board) -> Optional[AgentResult]:
        """Select and apply the best move to ``board``.

        Returns the AgentResult, or None if no move was available.
        """
        move = self.select_move(board)
        if move is None:
            return AgentResult(
                success=True,
                output="none",
                framework=self.maxxine_agent.framework.value,
                model=self.maxxine_agent.config.model,
                metadata={"move": None, "fen": self._fen_of(board), "uci": None},
            )

        move_str = self._move_to_uci(move)
        board.make_move(move)

        return AgentResult(
            success=True,
            output=move_str,
            framework=self.maxxine_agent.framework.value,
            model=self.maxxine_agent.config.model,
            metadata={
                "move": move,
                "fen": self._fen_of(board),
                "uci": move_str,
            },
        )

    @staticmethod
    def _fen_of(board: Board) -> str:
        fen = getattr(board, "fen", None)
        if callable(fen):
            try:
                return fen()
            except Exception:  # noqa: BLE001
                return str(board)
        return str(board)

    def __repr__(self) -> str:
        return (
            f"ChessMaxxineAgent(name={self.name!r}, "
            f"depth={self.max_depth}, "
            f"framework={self.maxxine_agent.framework.value!r})"
        )


__all__ = ["ChessMaxxineAgent"]
