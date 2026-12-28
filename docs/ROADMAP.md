# Maxxine roadmap — from experiment pile to living chess engine

This file replaces the old aspirational training docs. It records what is
true today, what was broken, and the order to fix things in. Rule: no
claim without a measurement (perft, a played game, a benchmark, a rating).

## What is real today (verified 2026-12-28)

- Hand-written board + legal move generation. Perft verified:
  startpos 20 / 400 / 8902; Kiwipete 48 / 2039.
- Negamax alpha-beta search with transposition table, quiescence,
  iterative deepening, move ordering, in-check extensions.
- Hand-crafted eval: material, PSTs, pawn structure, king safety, mobility.
- UCI protocol (`maxxine uci`) — plays in any GUI / bot adapter.
- Terminal play vs a human (`maxxine play`), SAN + UCI input, hint/undo.
- Self-play games run end-to-end (120-ply demo game recorded in the audit).

## What was wrong and is now fixed

1. **No way to play.** There was no UCI, no game loop, no display. Fixed:
   `chess/uci.py`, `chess/play.py`, `Board.display()/result()`.
2. **Fake agent backends.** All 8 LLM backends returned simulated text
   with `success=True` when no key was set, and swallowed every error
   the same way. Fixed: backends raise `BackendUnavailable`;
   simulation is opt-in (`allow_simulation`) and labelled in metadata.
3. **Search ignored its time limit** (checked only between depths) and
   could keep a move from a half-finished iteration. Fixed: deadline
   checks inside negamax/quiescence, aborted iterations discarded.
4. **Eval was the bottleneck**: two full legal-move generations per
   evaluation. Fixed: pseudo-legal mobility counting.
5. **Dead/shadowed code.** `chess/training.py` was unreachable (shadowed
   by the `chess/training/` package) — renamed to `chess/dataset.py`.
   Two duplicate selfplay modules, a second search engine in research/,
   three competing training pipelines — quarantined to `experiments/`.
6. **Repo hygiene.** 19 scratch scripts, root test scripts hardcoded to
   `C:/Users/Administrator/maxxine`, committed `.pyc` and egg-info, a
   13MB PGN and a binary DB in git, Windows-only README instructions,
   no LICENSE file despite claiming MIT. All fixed or quarantined.
7. **Packaging forced ~1GB of LLM frameworks** to install a chess
   engine. Fixed: stdlib-only core; LLM backends are opt-in extras.

## Known limitations (honest)

- **No repetition detection.** In the demo self-play game she shuffles
  `Rg7+ Kb8 Rg8+ Kc7` until the move cap. Add threefold-repetition
  tracking in search and in `play`/`selfplay` before claiming draws.
- **Slow.** Pure-Python move generation: depth 3 from startpos ~0.5s,
  depth 4+ is seconds per move. No bitboards, no pruning beyond
  alpha-beta/TT/quiescence (no null-move, no LMR in the shipped engine).
- **No opening book, no endgame tablebases, no contempt/draw handling.**
- **Strength is unmeasured.** No rated games, no engine-match results,
  no Elo estimate. "World-class / beats humans online" in the old docs
  was a goal statement, not a result.

## Next steps, in order

1. Repetition detection (search + game loops) — stops the shuffle loop.
2. Benchmark harness: fixed suite of positions, nodes/sec, depth/time
   scaling, and a gauntlet vs a reference engine at fixed time.
3. Null-move pruning + late move reductions behind tests (the
   quarantined `experiments/.../optimized_search.py` is the starting
   point — port it, don't keep two engines).
4. Play rated games via a Lichess-bot adapter over UCI; record results.
   Only then quote a rating.
5. Neural eval: train on `chess.dataset` output, wire into `eval.py`
   behind a flag, and A/B it in the benchmark harness. The quarantined
   pure-Python MLP was never wired into search and its 5MB weights file
   was trained on game outcomes, not positions — treat as a prototype.
6. Speed: profile first; consider bitboards or a Cython/C extension
   only after the harness exists to prove the gain.

## Data notes

- `data/pgn/` and `data/training.db` were removed from git (13MB PGN,
  binary DB). Regenerate with `chess.dataset` (TWIC/Lichess downloads).
- Grandmaster PGNs are fine as training data with attribution;
  YouTube-transcript "strategy" injection was never connected to any
  decision the engine makes — dropped from the plan until it is.


## Update 2026-12-28 — brain + online adapter (measured, flaws included)

Done and verified:
- Threefold repetition: search path keys seeded from game history +
  `Board.repetition_count()` (board+side+castling+EP identity, NOT raw
  FEN — counters differ every repetition). Engine now declines the
  third repetition; knight-shuffle test reaches 1/2-1/2 correctly.
- Embedded brain (`chess/brain.py`): numpy MLP 774→256→128→1, sigmoid
  win-probability, blended into eval via `MAXXINE_NEURAL_WEIGHT`
  (default **0.0 = off**). Missing numpy/weights → handcrafted eval,
  never a fake brain.
- Training (`chess.train_brain`): TWIC 1676, Elo>=2400 filter → 2,422
  games / 195,746 train positions, split **by game** (no leakage).
  Targets are game outcomes (White POV). First run overfit badly
  (val loss 1.01→2.28 by epoch 10). Retrain with weight decay +
  best-epoch restore: best val loss 0.88 at epoch 1 — still worse
  than base-rate. Conclusion: outcome-only targets at this scale do
  not produce a useful eval. Next: engine-eval/self-play TD targets.
- Gauntlet (`chess.benchmark`): first 6-game run scored 75% but the
  tested side played White in every game (color bug) — discarded as
  evidence. Fixed to alternate colors. A valid verdict needs 20+
  color-balanced games at equal time controls; not yet run.
- Lichess bot (`chess.lichess_bot`, `maxxine lichess-bot`): official
  Bot API over stdlib urllib; refuses to run without
  LICHESS_BOT_TOKEN and prints setup steps. **Zero rated games
  played; no rating claimed.** Chess.com: no open bot API; automating
  a human account violates ToS — not supported, by design.

Reality check on "defeat humans": current strength is a slow
pure-Python depth-3/4 engine. Strong humans are far away. The path
is more search speed (pruning/bitboards), better targets, and
hundreds of measured games — in that order, with numbers at each step.
