"""Maxxine's embedded neural brain — a small MLP evaluation function.

Honest scope (read this before trusting any number):
- This is a *low-level* model on purpose: input is the 774-feature board
  encoding from `chess.dataset.encode_position` (768 piece planes + side,
  castling, en-passant), hidden layers 256 -> 128, output is a win
  probability in [0, 1] from White's perspective.
- Training targets are **game outcomes** from real grandmaster games
  (TWIC via `chess.dataset`): 1.0 White win, 0.5 draw, 0.0 Black win,
  from the position's side-to-move perspective at training time.
  Outcome-trained nets learn "positions GMs usually win from here",
  which correlates with eval quality but is NOT engine-depth truth.
- The brain is blended with the hand-crafted eval (see `eval.py`):
  final = (1-w)*handcrafted + w*neural, w configurable, default 0
  (handcrafted only) until a benchmark proves the blend helps.
  Nothing ships enabled-by-default on vibes.
- Runtime dependency: numpy. If numpy is missing, `load_brain` returns
  None and the engine falls back to handcrafted eval. No silent fakes.

Weights file: `data/brain.npz` (gitignored; regenerate with
`python -m chess.train_brain`). Training metrics are recorded in the
file's metadata and printed by the trainer — accuracy on held-out
positions, never training-set numbers passed off as strength.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

INPUT_SIZE = 774
HIDDEN1 = 256
HIDDEN2 = 128

DEFAULT_WEIGHT = 0.0  # neural blend weight; raise only with benchmark evidence
ENV_WEIGHT = "MAXXINE_NEURAL_WEIGHT"
ENV_PATH = "MAXXINE_BRAIN_PATH"


def default_brain_path() -> Path:
    env = os.environ.get(ENV_PATH)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / "brain.npz"


def neural_weight() -> float:
    raw = os.environ.get(ENV_WEIGHT)
    if raw is None:
        return DEFAULT_WEIGHT
    try:
        return min(1.0, max(0.0, float(raw)))
    except ValueError:
        return DEFAULT_WEIGHT


class Brain:
    """Small MLP: 774 -> 256 -> 128 -> 1 (sigmoid win prob, White POV)."""

    def __init__(self, w1, b1, w2, b2, w3, b3, meta: Optional[dict] = None) -> None:
        import numpy as np

        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.w3 = np.asarray(w3, dtype=np.float64)
        self.b3 = np.asarray(b3, dtype=np.float64)
        self.meta = meta or {}

    def predict_white_winprob(self, features) -> float:  # noqa: ANN001 - array-like
        import numpy as np

        x = np.asarray(features, dtype=np.float64).ravel()
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        logit = float((h2 @ self.w3 + self.b3).ravel()[0])
        # Numerically stable sigmoid.
        if logit >= 0:
            return 1.0 / (1.0 + float(np.exp(-logit)))
        e = float(np.exp(logit))
        return e / (1.0 + e)

    def evaluate_cp(self, board) -> float:  # noqa: ANN001 - chess.board.Board
        """Neural eval in centipawns, side-to-move perspective.

        Maps win-probability (White POV) through a logit scale:
        400 cp ≈ one pawn ≈ noticeable win-chance shift. This is a
        heuristic scale for blending, not a calibrated Elo.
        """
        import math

        from .board import BLACK, WHITE
        from .dataset import encode_position

        p_white = self.predict_white_winprob(encode_position(board))
        p_white = min(0.999, max(0.001, p_white))
        logit = math.log(p_white / (1.0 - p_white))
        cp_white = 400.0 * logit
        return cp_white if board.side_to_move == WHITE else -cp_white

    def save(self, path: Path) -> None:
        import numpy as np

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2, w3=self.w3, b3=self.b3,
            meta=np.array([json.dumps(self.meta)]),
        )

    @classmethod
    def load(cls, path: Path) -> "Brain":
        import numpy as np

        data = np.load(path, allow_pickle=False)
        meta = {}
        if "meta" in data:
            try:
                meta = json.loads(str(data["meta"][0]))
            except Exception:  # noqa: BLE001 - metadata is informational
                meta = {}
        return cls(data["w1"], data["b1"], data["w2"], data["b2"],
                   data["w3"], data["b3"], meta=meta)


_brain_cache: dict[str, Optional[Brain]] = {}


def load_brain(path: Optional[Path] = None) -> Optional[Brain]:
    """Load the embedded brain, or None if unavailable (never fakes one).

    Returns None when: numpy is not installed, the weights file does
    not exist, or the file is corrupt. Callers must fall back to the
    handcrafted eval — which is the default anyway (weight 0.0).
    """
    target = Path(path) if path is not None else default_brain_path()
    key = str(target)
    if key in _brain_cache:
        return _brain_cache[key]
    brain: Optional[Brain] = None
    try:
        import numpy  # noqa: F401
    except ImportError:
        _brain_cache[key] = None
        return None
    if target.exists():
        try:
            brain = Brain.load(target)
        except Exception:  # noqa: BLE001 - corrupt weights must not crash the engine
            brain = None
    _brain_cache[key] = brain
    return brain
