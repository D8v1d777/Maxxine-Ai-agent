"""
PGN Game Processor for Maxxine Chess Training
=============================================

Parses PGN grandmaster games and converts them into (FEN, best_move)
training examples for Maxxine's neural network training.

Filters:
- Only games from players with elo >= 2400 (configurable)
- Only decisive results (1-0 or 0-1) by default
- Maximum number of games configurable

Each training example captures the position (FEN) and the best move
(UCI) that the grandmaster played in that position.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class PgnGame:
    """A parsed PGN game."""
    headers: dict[str, str]
    moves: list[str]  # SAN moves
    result: str


@dataclass
class TrainingExample:
    """A single training example."""
    fen: str
    move_uci: str
    move_san: str
    side_to_move: str
    result: str | None
    elo: float | None
    ply: int
    white_elo: float | None
    black_elo: float | None


def parse_pgn_file(path: Path) -> list[PgnGame]:
    """Parse a PGN file into a list of games.

    Handles standard PGN format with headers in [Key "Value"] format
    followed by SAN moves.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    games: list[PgnGame] = []

    # Split into game blocks by looking for header lines
    # PGN games are separated by blank lines or new header sections
    blocks = re.split(r"\n\n(?=\[)", text)

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        headers: dict[str, str] = {}
        moves_text = ""

        # Split headers from moves
        lines = block.split("\n")
        move_lines: list[str] = []
        in_headers = True

        for line in lines:
            line = line.strip()
            if not line:
                continue
            m = re.match(r'\[(\w+)\s+"(.*)"\]', line)
            if m and in_headers:
                headers[m.group(1)] = m.group(2)
            else:
                in_headers = False
                move_lines.append(line)

        moves_text = " ".join(move_lines)

        # Extract SAN moves (remove move numbers, comments, annotations)
        san_moves = extract_san_moves(moves_text)
        result = headers.get("Result", "*")

        games.append(PgnGame(headers=headers, moves=san_moves, result=result))

    return games


def extract_san_moves(moves_text: str) -> list[str]:
    """Extract clean SAN moves from PGN move text."""
    # Remove move numbers (1., 2., etc.)
    text = re.sub(r"\d+\.\.\.?\s*", " ", moves_text)
    # Remove comments in {}
    text = re.sub(r"\{[^}]*\}", " ", text)
    # Remove annotations like !, ?, !!, ??, etc. from move ends
    # Keep them as separate tokens to filter
    tokens = text.split()
    moves: list[str] = []
    for token in tokens:
        # Skip empty tokens and move number remnants
        if not token or token in (".", "..."):
            continue
        # Strip common annotation characters from the end
        clean = re.sub(r"[!?]+$", "", token)
        # Strip check/checkmate markers for UCI conversion (kept in SAN)
        # Keep +, # as they're part of SAN
        if re.match(r"^[a-h1-8O\-+#x=]+$", clean) or clean == "O-O" or clean == "O-O-O":
            moves.append(clean)
    return moves


def should_include_game(
    headers: dict[str, str],
    result: str,
    min_elo: int = 2400,
    require_result: bool = True,
) -> bool:
    """Decide whether a game should be included in training."""
    if require_result and result not in ("1-0", "0-1"):
        return False

    white_elo = headers.get("WhiteElo", "")
    black_elo = headers.get("BlackElo", "")

    try:
        we = int(white_elo) if white_elo else 0
        be = int(black_elo) if black_elo else 0
    except ValueError:
        return False

    # Include if either player is >= min_elo
    return we >= min_elo or be >= min_elo


def game_to_training_examples(
    game: PgnGame,
    min_elo: int = 2400,
    require_result: bool = True,
) -> list[TrainingExample]:
    """Convert a PGN game into training examples.

    Replays the game move by move, recording the FEN before each move
    and the move that was played.
    """
    if not should_include_game(game.headers, game.result, min_elo, require_result):
        return []

    try:
        white_elo = int(game.headers.get("WhiteElo", "0") or "0")
        black_elo = int(game.headers.get("BlackElo", "0") or "0")
    except ValueError:
        white_elo = black_elo = 0

    # Use the max elo of the two players as the game's elo
    game_elo = max(white_elo, black_elo)

    # Import the chess board engine
    import sys
    from pathlib import Path
    maxxine_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(maxxine_root / "src"))

    from chess.board import Board  # type: ignore

    board = Board()
    examples: list[TrainingExample] = []

    for ply, san_move in enumerate(game.moves, start=1):
        # Record position before the move
        fen_before = board.fen() if hasattr(board, "fen") else board.board_fen()
        side = "white" if board.side_to_move == 0 else "black"

        # Try to push the SAN move
        try:
            move_obj = board.push_san(san_move)
            move_uci = move_obj.uci()
        except Exception:
            # If we can't parse the move, stop processing this game
            break

        examples.append(
            TrainingExample(
                fen=fen_before,
                move_uci=move_uci,
                move_san=san_move,
                side_to_move=side,
                result=game.result,
                elo=game_elo,
                ply=ply,
                white_elo=float(white_elo),
                black_elo=float(black_elo),
            )
        )

    return examples


def process_pgn_to_training_db(
    pgn_path: Path,
    db_path: Path,
    source_name: str = "TWIC",
    min_elo: int = 2400,
    require_result: bool = True,
    max_games: int | None = None,
) -> dict[str, int]:
    """Process a PGN file and store training examples in the database.

    Returns statistics about the processing.
    """
    import sqlite3

    games = parse_pgn_file(pgn_path)
    stats = {
        "games_parsed": len(games),
        "games_included": 0,
        "examples_created": 0,
        "games_skipped_elo": 0,
        "games_skipped_result": 0,
    }

    with sqlite3.connect(db_path) as conn:
        for i, game in enumerate(games):
            if max_games is not None and i >= max_games:
                break

            result = game.result
            white_elo = game.headers.get("WhiteElo", "")
            black_elo = game.headers.get("BlackElo", "")

            try:
                we = int(white_elo) if white_elo else 0
                be = int(black_elo) if black_elo else 0
            except ValueError:
                we = be = 0

            if require_result and result not in ("1-0", "0-1"):
                stats["games_skipped_result"] += 1
                continue

            if we < min_elo and be < min_elo:
                stats["games_skipped_elo"] += 1
                continue

            stats["games_included"] += 1

            examples = game_to_training_examples(game, min_elo, require_result)
            for ex in examples:
                conn.execute(
                    """INSERT INTO training_examples
                       (source_name, fen, move_uci, move_san, side_to_move, result,
                        elo, ply, white_elo, black_elo, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        source_name,
                        ex.fen,
                        ex.move_uci,
                        ex.move_san,
                        ex.side_to_move,
                        ex.result,
                        ex.elo,
                        ex.ply,
                        ex.white_elo,
                        ex.black_elo,
                        datetime.utcnow().isoformat(),
                    ),
                )
                stats["examples_created"] += 1

            stats["games_included"] = stats.get("games_included", 0) + 1

    return stats


if __name__ == "__main__":
    import sys

    pgn_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "C:/Users/Administrator/maxxine/data/pgn/twic1676.pgn"
    )
    db_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
        "C:/Users/Administrator/maxxine/data/training.db"
    )

    print(f"Processing {pgn_path} ...")
    stats = process_pgn_to_training_db(pgn_path, db_path, source_name="TWIC_1676")
    print("Processing complete:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
