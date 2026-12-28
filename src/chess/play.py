"""Play a game against Maxxine in your terminal.

    python -m chess.play                 # you are White, Maxxine is Black
    python -m chess.play --color black   # you are Black
    python -m chess.play --depth 5       # Maxxine thinks deeper (slower)
    python -m chess.play --fen <FEN>     # start from any position

Moves are entered in UCI (`e2e4`, `g1f3`, `e7e8q` to promote) or SAN
(`e4`, `Nf3`, `Qxf7#`). Type `hint` to see Maxxine's best move for you,
`undo` to take back a full round, `resign` to resign, `quit` to exit.
"""

from __future__ import annotations

import argparse
import sys

from .board import BLACK, WHITE, Board
from .search import search

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
COLOR_NAMES = {WHITE: "White", BLACK: "Black"}


def _parse_human_move(board: Board, text: str):
    """Accept UCI or SAN from the human; return the Move or None."""
    text = text.strip()
    if not text:
        return None
    # SAN first: "e4" is valid SAN but not UCI. Then UCI: "e2e4".
    try:
        return board.parse_san(text)
    except Exception:  # noqa: BLE001 - fall through to UCI
        pass
    try:
        return board.push_uci(text)
    except Exception:  # noqa: BLE001
        return None


def play(color: int = WHITE, depth: int = 4, movetime_ms: int = 2000,
         fen: str = START_FEN, stdin=None, stdout=None) -> str:
    """Play one game. Returns the result string (1-0 / 0-1 / 1/2-1/2 / *)."""
    stdin = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout

    def emit(line: str = "") -> None:
        print(line, file=out, flush=True)

    board = Board(fen=fen)
    engine_color = BLACK if color == WHITE else WHITE
    emit("Maxxine vs You")
    emit(f"You play {COLOR_NAMES[color]}. Maxxine plays {COLOR_NAMES[engine_color]}.")
    emit("Enter moves like e2e4 or Nf3. Commands: hint, undo, resign, quit.")
    emit(board.display())

    while True:
        result = board.result()
        if result != "*":
            emit(f"Game over: {result}")
            emit(board.display())
            return result

        if board.side_to_move == engine_color:
            res = search(board, max_depth=depth, time_limit_ms=movetime_ms)
            if res.best_move is None:
                return board.result()
            san = board.move_to_san(res.best_move)
            emit(f"Maxxine plays {res.best_move.uci()} ({san})  "
                 f"[depth {res.depth}, score {res.score} cp]")
            board.make_move(res.best_move)
            emit(board.display())
            continue

        # Human turn
        try:
            raw = next(stdin)
        except StopIteration:
            return "*"
        text = raw.strip()
        if text in ("quit", "exit"):
            return "*"
        if text == "resign":
            return "0-1" if color == WHITE else "1-0"
        if text == "hint":
            res = search(board, max_depth=depth, time_limit_ms=movetime_ms)
            if res.best_move is not None:
                emit(f"Hint: {res.best_move.uci()} ({board.move_to_san(res.best_move)})")
            continue
        if text == "undo":
            # Take back the human's last move and Maxxine's reply (one round).
            for _ in range(2):
                if board.move_history:
                    board.unmake_move(board.move_history[-1])
            emit(board.display())
            continue
        if text in ("board", "d"):
            emit(board.display())
            continue

        move = _parse_human_move(board, text)
        if move is None:
            emit(f"Illegal move: {text!r}. Try e2e4, Nf3, or 'hint'.")
            continue
        board.make_move(move)
        emit(board.display())


def main(argv=None) -> int:  # noqa: ANN001
    parser = argparse.ArgumentParser(description="Play chess against Maxxine")
    parser.add_argument("--color", choices=["white", "black"], default="white",
                        help="Your color (default: white)")
    parser.add_argument("--depth", type=int, default=4,
                        help="Maxxine search depth (default: 4)")
    parser.add_argument("--movetime", type=int, default=2000,
                        help="Maxxine time per move in ms (default: 2000)")
    parser.add_argument("--fen", default=START_FEN, help="Starting FEN")
    args = parser.parse_args(argv)
    color = WHITE if args.color == "white" else BLACK
    result = play(color=color, depth=args.depth, movetime_ms=args.movetime, fen=args.fen)
    print(f"Result: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
