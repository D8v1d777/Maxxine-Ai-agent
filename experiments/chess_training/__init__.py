"""Maxxine chess training package."""

from .pipeline import (
    MAXXINE_ROOT,
    DATA_DIR,
    PGN_DIR,
    TRANSCRIPT_DIR,
    TRAINING_DB,
    PUBLIC_CHESS_SOURCES,
    YOUTUBE_STRATEGY_SOURCES,
    TrainingConfig,
    TrainingDatabase,
    TrainingSource,
    MaxxineChessTrainer,
)

__all__ = [
    "TrainingConfig",
    "TrainingSource",
    "TrainingDatabase",
    "MaxxineChessTrainer",
    "PUBLIC_CHESS_SOURCES",
    "YOUTUBE_STRATEGY_SOURCES",
    "MAXQINE_ROOT",
    "DATA_DIR",
    "PGN_DIR",
    "TRANSCRIPT_DIR",
    "TRAINING_DB",
]
