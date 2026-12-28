# Experiments (quarantined)

This code was moved out of `src/chess/training/` on purpose. It is
research/prototype material, not part of the shipped engine:

- `neural/evaluator.py` — pure-Python MLP evaluator. Never wired into
  search/eval; its saved weights were trained on game outcomes.
- `research/optimized_search.py` — a second, competing search engine.
  Port its ideas (null-move, LMR) into `chess/search.py` behind tests;
  do not maintain two engines.
- `pipeline.py`, `bulk_trainer.py`, `process_pgn.py` — three overlapping
  training pipelines. The canonical dataset builder is now
  `src/chess/dataset.py`.
- `selfplay.py` — duplicate of `src/chess/selfplay.py`.
- `self_improvement.py`, `bot_opponent.py`, `deploy.py` — bot-ladder /
  "recursive self-improvement" scaffolding with no measured results.
- `online_play.py` — Lichess-bot sketch. The supported path to online
  play is now UCI (`maxxine uci`) plus a standard bot adapter.
- `fetch_transcripts.py` + `research/*.md` — strategy-note research.
  Nothing here influences a move the engine makes.

Imports inside this folder still reference the old `chess.training`
paths and will not all run as-is. That is intentional: revive a piece
by porting it into `src/` with tests, not by importing it from here.
