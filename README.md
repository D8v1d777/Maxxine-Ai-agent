# Maxxine — a chess engine that comes to life

Maxxine is a chess engine written from scratch in pure Python (board, move
generation, negamax search with alpha-beta + transposition table +
quiescence, and a hand-crafted evaluation). She plays chess through the
standard UCI protocol, so any chess GUI, server, or bot adapter can drive
her — and you can play her in your terminal right now, with no API keys,
no accounts, and no heavy dependencies. The chess core uses only the
Python standard library.

```bash
pip install -e .
maxxine play                    # you are White vs Maxxine (Black)
maxxine play --color black      # play Black
maxxine play --depth 5          # think deeper (slower, stronger)
maxxine uci                     # speak UCI for GUIs / Lichess-bot
```

Moves are UCI (`e2e4`, `g1f3`, `e7e8q`) or SAN (`e4`, `Nf3`, `Qxf7#`).
In-game commands: `hint`, `undo`, `board`, `resign`, `quit`.

## Play her online (UCI)

UCI is the universal chess-engine protocol. Point any UCI client at
`maxxine uci` (e.g. Arena, cutechess, BanksiaGUI, or a Lichess-bot
adapter) and she plays full games. She also answers `go movetime`,
`go depth`, `position fen ... moves ...`, `setoption`, `eval`, and `d`.

## Library use

```python
from chess import Board, search, evaluate

board = Board()
result = search(board, max_depth=4, time_limit_ms=2000)
print(result.best_move.uci(), result.score, result.nodes)

board.push_san("e4"); board.push_san("e5"); board.push_san("Nf3")
print(board.display())
print(evaluate(board))  # centipawns, side-to-move perspective
```

## Optional LLM agent backends

Maxxine also ships thin wrappers around eight LLM agent frameworks
(LangChain, LangGraph, CrewAI, Pydantic AI, DSPy, Semantic Kernel, Agno,
OpenAI Agents). They are **optional extras** — the chess engine never
needs them, and they never fake success:

```bash
pip install -e ".[pydantic-ai]"     # just one backend
maxxine llm "What is the capital of France?" -f pydantic_ai
```

Without an API key a backend now **fails loudly** with an explanation
instead of returning simulated text. Pass `--simulate` only if you
explicitly want labelled placeholder text for a demo.

## Project structure

```
src/
  chess/            the engine that plays chess
    board.py        board, legal movegen, FEN, SAN/UCI parsing
    eval.py         material + PSTs + pawn structure + king safety + mobility
    search.py       negamax alpha-beta, TT, quiescence, iterative deepening
    uci.py          UCI protocol (plays anywhere: GUIs, Lichess-bot, ...)
    play.py         terminal game vs a human (`maxxine play`)
    agent.py        ChessMaxxineAgent (engine behind the agent interface)
    selfplay.py     engine-vs-engine games
    dataset.py      PGN parsing -> (FEN, move) training examples
  maxxine/          optional LLM agent framework wrappers
    backends.py     framework backends (fail loudly, never fake it)
    cli.py          `maxxine play | uci | llm`
tests/              perft, mate-finding, UCI, play, backend-honesty tests
experiments/        quarantined research (neural eval, bulk trainers, ...)
docs/               training research notes and the roadmap
```

## Honest status

- Move generation is verified: perft matches known values
  (startpos 20/400/8902, Kiwipete 48/2039).
- Search finds mate-in-one, respects time limits, and plays coherent
  full games against itself.
- Strength today: roughly a casual club-level tactic engine at
  depth 3-4 in pure Python (slow: ~0.5s for depth 3 from startpos).
  She is **not** titled-player strength, and claims otherwise in the
  old docs were aspirational, not measured.
- Known gaps (see `docs/ROADMAP.md`): no repetition detection yet
  (she can shuffle into a draw loop), no opening book, no neural eval
  wired into search, no rated games played online yet.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT
