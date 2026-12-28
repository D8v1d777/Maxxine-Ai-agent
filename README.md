# Maxxine — an agentic chess player (embedded brain + search engine)

Maxxine exists for one purpose: **play chess and try to defeat humans at it.**
She is an agentic chess player with two brains blended together:

1. a hand-written search engine (board, legal move generation, negamax
   alpha-beta + transposition table + quiescence, hand-crafted eval), and
2. a small embedded neural network (`chess/brain.py`, 774→256→128→1)
   trained on real grandmaster games — see the honest status below
   before believing it helps.

She plays through the standard UCI protocol locally, and online on
Lichess as a bot (`maxxine lichess-bot`, needs your bot token). The
chess core needs only the Python standard library; the neural brain
needs numpy (`pip install -e ".[neural]"`).

```bash
pip install -e .
maxxine play                    # you are White vs Maxxine (Black)
maxxine play --color black      # play Black
maxxine play --depth 5          # think deeper (slower, stronger)
maxxine uci                     # speak UCI for GUIs / Lichess-bot
LICHESS_BOT_TOKEN=... maxxine lichess-bot   # play online on Lichess (bot account required)
python -m chess.train_brain     # retrain the embedded brain on GM games in data/pgn/
python -m chess.benchmark --games 20 --neural-weight 0.5   # does the brain help? measure it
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
    brain.py        embedded neural brain (774->256->128->1, numpy)
    train_brain.py  train the brain on GM games (outcome targets)
    benchmark.py    color-balanced gauntlet: neural blend vs handcrafted
    lichess_bot.py  play online on Lichess as a bot (token required)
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

## Honest status (measured 2026-12-28, no fake numbers)

- Move generation verified: perft startpos 20/400/8902, Kiwipete 48/2039.
  Threefold-repetition detection works (search path keys + game history);
  she no longer shuffles into draw loops.
- Search: depth 3 from startpos ~0.34s, depth 4 ~1.3s (pure Python).
- Embedded brain: trained on 2,422 TWIC grandmaster games (195,746
  positions; 20,920 held-out validation positions from separate games).
  **Blunt result: it overfits.** Best early-stopped epoch still has
  validation loss 0.88 — worse than a base-rate predictor — because
  game-outcome targets are extremely noisy. The trainer now keeps the
  best-validation epoch and discards overfit later epochs.
- Gauntlet smoke test (6 games, flawed: tested side was White in all
  games) scored 75% — **invalid evidence**, recorded here only to say
  so. The benchmark now alternates colors every game. Until a
  color-balanced gauntlet (20+ games) shows the blend winning, the
  neural weight stays **0.0 (off)** by default.
- Online play: the Lichess bot adapter is real code but has **never
  played a rated game** — it needs your Lichess bot account + token.
  No rating is claimed. Chess.com automation of a human account would
  violate their terms and is not supported.
- She does **not** yet defeat strong humans. Beating titled players
  needs orders of magnitude more search speed/pruning, better
  training targets (engine evaluations / self-play TD, not raw game
  outcomes), and hundreds of measured games. See `docs/ROADMAP.md`.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT
