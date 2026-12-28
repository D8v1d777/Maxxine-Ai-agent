"""Maxxine chess engine — board, eval, search, UCI, and a playable game."""

from .board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
from .eval import evaluate
from .search import search, Search
from .agent import ChessMaxxineAgent
from .selfplay import SelfPlay, SelfPlayConfig, GameResult
from .uci import UCIEngine
from .play import play

__all__ = [
    "Board",
    "Move",
    "WHITE",
    "BLACK",
    "PAWN",
    "KNIGHT",
    "BISHOP",
    "ROOK",
    "QUEEN",
    "KING",
    "evaluate",
    "search",
    "Search",
    "ChessMaxxineAgent",
    "SelfPlay",
    "SelfPlayConfig",
    "GameResult",
    "UCIEngine",
    "play",
]
