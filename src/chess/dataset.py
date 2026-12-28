"""
Chess training data pipeline.

Collects strong grandmaster games from public PGN sources (Lichess database,
The Week in Chess, Chess.com archives), builds a dataset of positions + best
moves, and provides training data loaders and preprocessing.

Public PGN sources (source URLs):
- Lichess database (monthly PGN dumps): https://database.lichess.org/
  e.g. https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.bz2
- The Week in Chess (weekly PGN): https://theweekinchess.com/
  e.g. https://theweekinchess.com/zips/twic1450.pgn.zip
- Chess.com game archives (per-user): https://api.chess.com/pub/player/{user}/games/archives

This module depends only on the standard library plus the local
``chess.board.Board`` class. It does NOT depend on python-chess and does
not touch board.py / search.py / eval.py.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Optional

from .board import Board, Move, WHITE, BLACK

__all__ = [
    "PgnGame",
    "TrainingExample",
    "PgnParser",
    "download_file",
    "download_pgn",
    "ChessTrainingDataset",
    "encode_position",
    "move_to_uci",
    "filter_min_elo",
    "train_val_split",
]


# ---------------------------------------------------------------------------
# PGN parsing
# ---------------------------------------------------------------------------

_MOVE_NUMBER_RE = re.compile(r"^\d+\.+$")           # "1.", "12...", "1..."
_RESULT_RE = re.compile(r"^(1-0|0-1|1/2-1/2|\*)$")
_COMMENT_RE = re.compile(r"\{[^}]*\}")              # { ... }
_NAG_RE = re.compile(r"\$\d+")                       # $1, $42
_ANNOT_RE = re.compile(r"[!?]+")                     # !, ?, !!, ?!
_HEADER_RE = re.compile(r'^\[(\S+)\s+"(.*)"\]\s*$', re.MULTILINE)


def _strip_annotations(tok: str) -> str:
    """Remove trailing SAN annotations (!, ?, !!, etc.) from a token."""
    return _ANNOT_RE.sub("", tok)


def tokenize_moves(move_text: str) -> list[str]:
    """Turn a PGN movetext section into a list of SAN move tokens.

    Move numbers, comments, NAGs, annotations, and result tokens are dropped.
    """
    text = _COMMENT_RE.sub(" ", move_text)
    text = _NAG_RE.sub(" ", text)
    raw_tokens = text.split()
    moves: list[str] = []
    for tok in raw_tokens:
        if _MOVE_NUMBER_RE.match(tok):
            continue
        if _RESULT_RE.match(tok):
            continue
        tok = _strip_annotations(tok)
        if tok:
            moves.append(tok)
    return moves


@dataclass
class PgnGame:
    """A single parsed PGN game."""

    headers: dict[str, str]
    moves: list[str]  # SAN move tokens in play order
    result: str

    @property
    def white_elo(self) -> int:
        return _parse_elo(self.headers.get("WhiteElo", ""))

    @property
    def black_elo(self) -> int:
        return _parse_elo(self.headers.get("BlackElo", ""))

    @property
    def average_elo(self) -> float:
        elos = [e for e in (self.white_elo, self.black_elo) if e > 0]
        return sum(elos) / len(elos) if elos else 0.0

    @property
    def max_elo(self) -> int:
        return max(self.white_elo, self.black_elo)


def _parse_elo(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class PgnParser:
    """Parses PGN text / files into :class:`PgnGame` objects."""

    @staticmethod
    def parse_text(text: str) -> list[PgnGame]:
        games: list[PgnGame] = []
        game_blocks = re.split(r"\n\n(?=\[)", text)
        for block in game_blocks:
            block = block.strip()
            if not block:
                continue
            game = PgnParser._parse_block(block)
            if game is not None:
                games.append(game)
        return games

    @staticmethod
    def _parse_block(block: str) -> Optional[PgnGame]:
        header_match = _HEADER_RE.findall(block)
        headers = {k: v for k, v in header_match}

        header_end = 0
        for m in re.finditer(_HEADER_RE, block):
            header_end = m.end()
        movetext = block[header_end:]

        moves = tokenize_moves(movetext)
        result = headers.get("Result", "*")

        return PgnGame(headers=headers, moves=moves, result=result)

    @classmethod
    def parse_file(cls, path: str) -> list[PgnGame]:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return cls.parse_text(f.read())

    @classmethod
    def parse_games_from_text(cls, text: str) -> Iterator[PgnGame]:
        yield from cls.parse_text(text)


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------


def download_file(url: str, dest: str, chunk_size: int = 1 << 20) -> str:
    """Download ``url`` to ``dest`` (streaming). Returns ``dest``."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
    return dest


def _decompress(src: str, dest: str) -> str:
    """Decompress a .gz / .bz2 / .zip PGN archive to plain text ``dest``."""
    if src.endswith(".bz2"):
        import bz2  # lazy: some Windows builds lack _bz2

        with bz2.open(src, "rb") as fi, open(dest, "wb") as fo:
            fo.write(fi.read())
    elif src.endswith(".gz"):
        with gzip.open(src, "rb") as fi, open(dest, "wb") as fo:
            fo.write(fi.read())
    elif src.endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(src) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as fi, open(dest, "wb") as fo:
                fo.write(fi.read())
    else:
        # Already plain PGN; copy.
        with open(src, "rb") as fi, open(dest, "wb") as fo:
            fo.write(fi.read())
    return dest


def download_pgn(url: str, dest_pgn: str, archive: Optional[str] = None) -> str:
    """Download a PGN (possibly compressed) from ``url`` to ``dest_pgn``.

    If ``archive`` is given, the downloaded compressed archive is kept there
    and the decompressed PGN is written to ``dest_pgn``. Otherwise the download
    goes straight to ``dest_pgn`` and is decompressed in place if needed.
    """
    if archive:
        download_file(url, archive)
        _decompress(archive, dest_pgn)
    else:
        download_file(url, dest_pgn)
        if dest_pgn.endswith((".bz2", ".gz", ".zip")):
            plain = dest_pgn.rsplit(".", 1)[0] + ".pgn"
            _decompress(dest_pgn, plain)
            dest_pgn = plain
    return dest_pgn


# ---------------------------------------------------------------------------
# Dataset: positions + best moves
# ---------------------------------------------------------------------------


@dataclass
class TrainingExample:
    """One training example: a position and the best move played in it."""

    fen: str                      # position before the move (FEN)
    move_uci: str                 # the move played (UCI, e.g. "e2e4")
    move_san: str                 # the move played (SAN)
    side_to_move: int             # WHITE or BLACK
    result: str                   # game result ("1-0", "0-1", "1/2-1/2", "*")
    elo: float                    # average elo of the two players
    ply: int                      # ply number (0 = first move of game)
    white_elo: int = 0
    black_elo: int = 0


def _san_to_move(board: Board, san: str) -> Optional[Move]:
    """Resolve a SAN token to a legal ``Move`` using ``move_to_san`` matching.

    The local ``Board.parse_san`` misreads pawn moves to the b-file (e.g. ``b5``
    is confused with Bishop), so we instead match each SAN against the SAN of
    every legal move.
    """
    san = san.strip()
    for m in board.generate_legal_moves():
        try:
            if board.move_to_san(m) == san:
                return m
        except Exception:
            continue
    return None


def _replay_game(game: PgnGame) -> list[TrainingExample]:
    """Replay a PGN game, yielding (position, best-move) examples."""
    examples: list[TrainingExample] = []
    board = Board()
    result = game.result
    elo = game.average_elo
    white_elo = game.white_elo
    black_elo = game.black_elo

    for ply, san in enumerate(game.moves):
        fen_before = board.fen()
        move = _san_to_move(board, san)
        if move is None:
            # Illegal / unparseable SAN: stop replaying this game.
            break
        board.make_move(move)
        examples.append(
            TrainingExample(
                fen=fen_before,
                move_uci=move.uci(),
                move_san=san,
                side_to_move=WHITE if ply % 2 == 0 else BLACK,
                result=result,
                elo=elo,
                ply=ply,
                white_elo=white_elo,
                black_elo=black_elo,
            )
        )
    return examples


class ChessTrainingDataset:
    """A dataset of (position, best-move) training examples."""

    def __init__(self, examples: list[TrainingExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[TrainingExample]:
        return iter(self.examples)

    @classmethod
    def from_pgn_files(
        cls,
        paths: list[str],
        min_elo: int = 0,
        max_games: Optional[int] = None,
        require_result: bool = True,
    ) -> "ChessTrainingDataset":
        """Load examples from one or more PGN files.

        Parameters
        ----------
        paths : list[str]
            Paths to PGN files (plain .pgn, or .gz/.bz2/.zip which are
            decompressed to a temp .pgn first).
        min_elo : int
            Only keep games whose average elo >= min_elo.
        max_games : int | None
            Stop after this many games (across all files).
        require_result : bool
            If True, skip games without a decisive/draw result header.
        """
        examples: list[TrainingExample] = []
        games_seen = 0

        for path in paths:
            # Decompress if needed into a temp plain-pgn path.
            pgn_path = path
            if path.endswith((".gz", ".bz2", ".zip")):
                pgn_path = path.rsplit(".", 1)[0] + ".pgn"
                _decompress(path, pgn_path)

            games = PgnParser.parse_file(pgn_path)
            for game in games:
                if max_games is not None and games_seen >= max_games:
                    break
                if require_result and game.result not in (
                    "1-0",
                    "0-1",
                    "1/2-1/2",
                ):
                    continue
                if game.average_elo < min_elo:
                    continue
                examples.extend(_replay_game(game))
                games_seen += 1

        return cls(examples)

    @classmethod
    def from_pgn_text(
        cls,
        text: str,
        min_elo: int = 0,
    ) -> "ChessTrainingDataset":
        examples: list[TrainingExample] = []
        for game in PgnParser.parse_text(text):
            if game.average_elo < min_elo:
                continue
            examples.extend(_replay_game(game))
        return cls(examples)

    # -- transformations -----------------------------------------------------

    def shuffle(self, seed: Optional[int] = None) -> "ChessTrainingDataset":
        rng = random.Random(seed)
        rng.shuffle(self.examples)
        return self

    def filter_min_elo(self, min_elo: int) -> "ChessTrainingDataset":
        self.examples = [e for e in self.examples if e.elo >= min_elo]
        return self

    def filter_by_result(self, results: list[str]) -> "ChessTrainingDataset":
        self.examples = [e for e in self.examples if e.result in results]
        return self

    def split(self, val_frac: float = 0.1, seed: Optional[int] = None):
        """Split into (train, val) datasets."""
        data = list(self.examples)
        rng = random.Random(seed)
        rng.shuffle(data)
        n_val = int(len(data) * val_frac)
        return ChessTrainingDataset(data[n_val:]), ChessTrainingDataset(data[:n_val])

    def batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ) -> Iterator[list[TrainingExample]]:
        """Yield batches of examples."""
        data = list(self.examples)
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(data)
        for i in range(0, len(data), batch_size):
            yield data[i : i + batch_size]


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------


def filter_min_elo(dataset: ChessTrainingDataset, min_elo: int) -> ChessTrainingDataset:
    return dataset.filter_min_elo(min_elo)


def train_val_split(
    dataset: ChessTrainingDataset,
    val_frac: float = 0.1,
    seed: Optional[int] = None,
):
    return dataset.split(val_frac=val_frac, seed=seed)


# ---------------------------------------------------------------------------
# Position encoding (simple, stdlib-only feature representation)
# ---------------------------------------------------------------------------

_PLANES = 12  # 6 piece types x 2 colors


def encode_position(board: Board, include_extras: bool = True) -> list[float]:
    """Encode a board as a flat feature vector.

    Returns ``_PLANES * 64 = 768`` planes (one-hot per piece per square) plus,
    when ``include_extras`` is True, side-to-move, castling rights and an
    en-passant indicator.
    """
    planes = [0.0] * (_PLANES * 64)
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        color, ptype = piece
        plane = (ptype - 1) * 2 + (0 if color == WHITE else 1)
        planes[plane * 64 + sq] = 1.0

    if not include_extras:
        return planes

    extras: list[float] = []
    extras.append(1.0 if board.side_to_move == WHITE else 0.0)
    # castling rights: 4 bits
    for mask in (1, 2, 4, 8):
        extras.append(1.0 if board.castling_rights & mask else 0.0)
    extras.append(1.0 if board.en_passant is not None else 0.0)
    return planes + extras


def encoded_dim(include_extras: bool = True) -> int:
    return _PLANES * 64 + (6 if include_extras else 0)


def move_to_uci(move: Move) -> str:
    """Return the UCI string for a move."""
    return move.uci()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_jsonl(examples: list[TrainingExample], path: str) -> None:
    """Write examples to a JSONL file (one JSON object per line)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(
                json.dumps(
                    {
                        "fen": e.fen,
                        "move_uci": e.move_uci,
                        "move_san": e.move_san,
                        "side_to_move": e.side_to_move,
                        "result": e.result,
                        "elo": e.elo,
                        "ply": e.ply,
                        "white_elo": e.white_elo,
                        "black_elo": e.black_elo,
                    }
                )
                + "\n"
            )


def load_jsonl(path: str) -> list[TrainingExample]:
    """Load examples from a JSONL file."""
    examples: list[TrainingExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(
                TrainingExample(
                    fen=obj["fen"],
                    move_uci=obj["move_uci"],
                    move_san=obj["move_san"],
                    side_to_move=obj["side_to_move"],
                    result=obj["result"],
                    elo=obj["elo"],
                    ply=obj["ply"],
                    white_elo=obj.get("white_elo", 0),
                    black_elo=obj.get("black_elo", 0),
                )
            )
    return examples
