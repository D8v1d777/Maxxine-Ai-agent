"""UCI protocol interface — this is how Maxxine plays real chess.

UCI (Universal Chess Interface) is the standard every chess GUI and
server speaks: Lichess bots, Stockfish GUIs, Arena, cutechess, python-chess
engines. Before this module Maxxine could not play a single game anywhere
except its own scripts. Now any UCI client can drive her:

    python -m chess.uci

Commands handled: uci, isready, ucinewgame, position startpos|fen ... moves ...,
go depth N | go movetime MS, quit. Options: Depth, MoveTimeMs.
"""

from __future__ import annotations

import sys
import time
from typing import Optional

from .board import Board, WHITE
from .eval import evaluate
from .search import search

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class UCIEngine:
    def __init__(self, default_depth: int = 4, default_movetime_ms: int = 1000) -> None:
        self.board = Board()
        self.default_depth = default_depth
        self.default_movetime_ms = default_movetime_ms
        self._out = sys.stdout

    def _emit(self, line: str) -> None:
        print(line, file=self._out, flush=True)

    # -- helpers ---------------------------------------------------------------

    def _set_position(self, tokens: list[str]) -> None:
        """Apply `position startpos|fen <fen> [moves ...]` (tokens after 'position')."""
        if not tokens:
            return
        idx = 0
        if tokens[0] == "startpos":
            self.board = Board()
            idx = 1
        elif tokens[0] == "fen":
            fen_tokens = tokens[1:]
            if "moves" in fen_tokens:
                cut = fen_tokens.index("moves")
                fen_tokens, tokens = fen_tokens[:cut], tokens[1 + cut:]
            else:
                tokens = []
            self.board = Board(fen=" ".join(fen_tokens))
            idx = 0
            self._apply_moves(tokens)
            return
        else:
            return
        if idx < len(tokens) and tokens[idx] == "moves":
            self._apply_moves(tokens[idx + 1:])

    def _apply_moves(self, moves: list[str]) -> None:
        for uci in moves:
            self.board.push_uci(uci)

    def _best_move(self, depth: int, movetime_ms: Optional[int]) -> None:
        board = self.board
        start = time.time()
        result = search(board, max_depth=depth, time_limit_ms=movetime_ms)
        elapsed_ms = int((time.time() - start) * 1000)
        if result.best_move is None:
            self._emit("bestmove (none)")
            return
        # SAN for humans watching logs; UCI is what the GUI actually plays.
        try:
            san = board.move_to_san(result.best_move)
        except Exception:  # noqa: BLE001 - SAN is cosmetic, never break the protocol
            san = result.best_move.uci()
        score_kind = "cp"
        score_val = result.score
        if abs(result.score) > 29000:  # mate score encoded as 30000 - ply
            score_kind = "mate"
            plies = 30000 - abs(result.score)
            score_val = plies // 2 + 1
            if result.score < 0:
                score_val = -score_val
        self._emit(
            f"info depth {result.depth} score {score_kind} {score_val} "
            f"nodes {result.nodes} time {elapsed_ms} pv {result.best_move.uci()}",
        )
        self._emit(f"info string {san}")
        # Strict UCI: nothing after the move on the bestmove line.
        self._emit(f"bestmove {result.best_move.uci()}")

    # -- main loop ---------------------------------------------------------------

    def serve(self, stdin=None, stdout=None) -> None:  # noqa: ANN001 - stream types vary
        stdin = stdin if stdin is not None else sys.stdin
        self._out = stdout if stdout is not None else sys.stdout
        out = self._out

        def emit(line: str) -> None:
            print(line, file=out, flush=True)

        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0].lower()

            if cmd == "uci":
                emit("id name Maxxine")
                emit("id author Maxxine")
                emit("option name Depth type spin default 4 min 1 max 10")
                emit("option name MoveTimeMs type spin default 1000 min 50 max 60000")
                emit("uciok")
            elif cmd == "isready":
                emit("readyok")
            elif cmd == "ucinewgame":
                self.board = Board()
            elif cmd == "position":
                try:
                    self._set_position(parts[1:])
                except Exception as exc:  # noqa: BLE001
                    emit(f"info string error: {exc}")
            elif cmd == "setoption":
                self._set_option(parts)
            elif cmd == "go":
                depth, movetime = self._parse_go(parts[1:])
                self._best_move(depth, movetime)
            elif cmd == "eval":
                emit(f"info score cp {evaluate(self.board)}")
            elif cmd == "d":
                emit(self.board.display())
            elif cmd == "quit":
                return
            else:
                emit(f"info string unknown command: {cmd}")

    def _set_option(self, parts: list[str]) -> None:
        try:
            name_idx = parts.index("name")
            value_idx = parts.index("value")
            name = " ".join(parts[name_idx + 1:value_idx]).lower()
            value = int(parts[value_idx + 1])
        except (ValueError, IndexError):
            return
        if name == "depth":
            self.default_depth = value
        elif name == "movetimems":
            self.default_movetime_ms = value

    def _parse_go(self, tokens: list[str]) -> tuple[int, Optional[int]]:
        depth = self.default_depth
        movetime: Optional[int] = None
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "depth" and i + 1 < len(tokens):
                depth = int(tokens[i + 1]); i += 2
            elif tok == "movetime" and i + 1 < len(tokens):
                movetime = int(tokens[i + 1]); i += 2
            elif tok == "wtime" and i + 1 < len(tokens):
                movetime = max(50, int(tokens[i + 1]) // 20); i += 2
            elif tok == "btime" and i + 1 < len(tokens):
                movetime = max(50, int(tokens[i + 1]) // 20); i += 2
            else:
                i += 1
        if movetime is None:
            movetime = self.default_movetime_ms
        return depth, movetime


def main() -> None:
    UCIEngine().serve()


if __name__ == "__main__":
    main()
