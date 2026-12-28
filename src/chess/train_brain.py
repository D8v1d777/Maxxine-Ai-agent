"""Train Maxxine's embedded brain on real grandmaster games.

    python -m chess.train_brain --epochs 12 --limit 60000

Data: PGN files parsed by `chess.dataset` (TWIC/Lichess dumps in
data/pgn/). Every position from every game becomes one example:
features = encode_position(board), target = game outcome from
White's perspective (1.0 / 0.5 / 0.0). 90/10 train/validation split
**by game** (not by position — positions from one game must not leak
across the split, or validation numbers are meaningless).

This trains an outcome predictor. It does not by itself make the
engine stronger: strength claims require the benchmark gauntlet
(`python -m chess.benchmark`) with the neural blend enabled vs
disabled at equal time controls. The trainer prints held-out
validation loss/accuracy and saves them into the weights metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .board import Board
from .brain import HIDDEN1, HIDDEN2, INPUT_SIZE, Brain, default_brain_path
from .dataset import ChessTrainingDataset, PgnParser, encode_position

RESULT_TO_WHITE_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def build_examples(pgn_paths: list[Path], min_elo: int, limit_games: int):
    """Yield (features, white_outcome) per position, grouped by game."""
    games = []
    for path in pgn_paths:
        games.extend(PgnParser.parse_file(str(path)))
    games = [g for g in games if g.result in RESULT_TO_WHITE_SCORE]
    if min_elo > 0:
        games = [g for g in games if g.average_elo >= min_elo or g.average_elo == 0]
    games = games[:limit_games] if limit_games > 0 else games

    per_game = []
    for game in games:
        board = Board()
        feats = []
        ok = True
        for san in game.moves:
            feats.append(encode_position(board))
            try:
                board.push_san(san)
            except Exception:  # noqa: BLE001 - corrupt PGN line: skip whole game
                ok = False
                break
        if ok and feats:
            per_game.append((np.asarray(feats, dtype=np.float32),
                             RESULT_TO_WHITE_SCORE[game.result]))
    return per_game


def split_by_game(per_game, val_frac: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(per_game))
    n_val = max(1, int(len(per_game) * val_frac))
    val_idx = set(idx[:n_val].tolist())
    train_x, train_y, val_x, val_y = [], [], [], []
    for i, (feats, outcome) in enumerate(per_game):
        ys = np.full(len(feats), outcome, dtype=np.float32)
        if i in val_idx:
            val_x.append(feats); val_y.append(ys)
        else:
            train_x.append(feats); train_y.append(ys)
    return (np.concatenate(train_x), np.concatenate(train_y),
            np.concatenate(val_x), np.concatenate(val_y),
            len(per_game) - n_val, n_val)


class Trainer:
    def __init__(self, lr: float = 0.003, seed: int = 42, weight_decay: float = 1e-4) -> None:
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.weight_decay = weight_decay

        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float64)

        self.w1 = xavier(INPUT_SIZE, HIDDEN1); self.b1 = np.zeros(HIDDEN1)
        self.w2 = xavier(HIDDEN1, HIDDEN2); self.b2 = np.zeros(HIDDEN2)
        self.w3 = xavier(HIDDEN2, 1); self.b3 = np.zeros(1)
        # Adam state
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0

    def _params(self) -> dict:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2,
                "b2": self.b2, "w3": self.w3, "b3": self.b3}

    def _forward(self, x: np.ndarray):
        h1_pre = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, h1_pre)
        h2_pre = h1 @ self.w2 + self.b2
        h2 = np.maximum(0.0, h2_pre)
        logit = (h2 @ self.w3 + self.b3).ravel()
        return h1_pre, h1, h2_pre, h2, logit

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z, dtype=np.float64)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def train_epoch(self, x: np.ndarray, y: np.ndarray, batch: int = 512) -> float:
        rng = np.random.default_rng()
        order = rng.permutation(len(x))
        total_loss = 0.0
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            xb = x[idx].astype(np.float64); yb = y[idx].astype(np.float64)
            h1_pre, h1, h2_pre, h2, logit = self._forward(xb)
            pred = self._sigmoid(logit)
            eps = 1e-9
            loss = -np.mean(yb * np.log(pred + eps) + (1 - yb) * np.log(1 - pred + eps))
            total_loss += float(loss) * len(idx)
            # Backprop (BCE + sigmoid): dlogit = pred - y
            dlogit = ((pred - yb) / len(idx)).reshape(-1, 1)
            grads = {
                "w3": h2.T @ dlogit, "b3": dlogit.sum(axis=0),
            }
            dh2 = (dlogit @ self.w3.T) * (h2_pre > 0)
            grads["w2"] = h1.T @ dh2; grads["b2"] = dh2.sum(axis=0)
            dh1 = (dh2 @ self.w2.T) * (h1_pre > 0)
            grads["w1"] = xb.T @ dh1; grads["b1"] = dh1.sum(axis=0)
            # L2 weight decay on matrices only (not biases)
            for _k in ("w1", "w2", "w3"):
                grads[_k] = grads[_k] + self.weight_decay * self._params()[_k]
            self._adam_step(grads)
        return total_loss / len(x)

    def _adam_step(self, grads: dict) -> None:
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        params = self._params()
        for k, g in grads.items():
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g * g
            m_hat = self._m[k] / (1 - b1 ** self._t)
            v_hat = self._v[k] / (1 - b2 ** self._t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        self.w1, self.b1 = params["w1"], params["b1"]
        self.w2, self.b2 = params["w2"], params["b2"]
        self.w3, self.b3 = params["w3"], params["b3"]

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> dict:
        _, _, _, _, logit = self._forward(x.astype(np.float64))
        pred = self._sigmoid(logit)
        eps = 1e-9
        loss = float(-np.mean(y * np.log(pred + eps) + (1 - y) * np.log(1 - pred + eps)))
        # Accuracy: predicted favourite vs actual outcome class.
        pred_class = np.where(pred > 0.6, 1.0, np.where(pred < 0.4, 0.0, 0.5))
        acc = float(np.mean(pred_class == y))
        mae = float(np.mean(np.abs(pred - y)))
        return {"loss": loss, "accuracy": acc, "mae": mae}

    def to_brain(self, meta: dict) -> Brain:
        return Brain(self.w1, self.b1, self.w2, self.b2, self.w3, self.b3, meta=meta)


def main(argv=None) -> int:  # noqa: ANN001
    parser = argparse.ArgumentParser(description="Train Maxxine's embedded brain on GM games")
    parser.add_argument("--pgn", nargs="+", default=None,
                        help="PGN files (default: data/pgn/*.pgn)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit-games", type=int, default=0, help="0 = all games")
    parser.add_argument("--min-elo", type=int, default=2400)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--out", default=None, help="weights output (default: data/brain.npz)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    pgn_paths = [Path(p) for p in args.pgn] if args.pgn else sorted(
        (Path(__file__).resolve().parents[2] / "data" / "pgn").glob("*.pgn"))
    if not pgn_paths:
        print("No PGN files found. Download e.g. TWIC and put it in data/pgn/.", file=sys.stderr)
        return 1

    start = time.time()
    print(f"Parsing {[str(p) for p in pgn_paths]} (min_elo={args.min_elo}) ...", flush=True)
    per_game = build_examples(pgn_paths, args.min_elo, args.limit_games)
    print(f"Usable games: {len(per_game)}  ({time.time() - start:.1f}s)", flush=True)
    if len(per_game) < 100:
        print("Too few games to train honestly. Aborting.", file=sys.stderr)
        return 1

    x_train, y_train, x_val, y_val, n_tr, n_va = split_by_game(per_game)
    print(f"Train positions: {len(x_train)} from {n_tr} games | "
          f"Validation: {len(x_val)} from {n_va} games", flush=True)

    trainer = Trainer(lr=args.lr, seed=args.seed)
    history = []
    best_loss, best_epoch, best_params = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss = trainer.train_epoch(x_train, y_train)
        val = trainer.evaluate(x_val, y_val)
        history.append({"epoch": epoch, "train_loss": loss, **val})
        print(f"epoch {epoch:2d}  train_loss={loss:.4f}  val_loss={val['loss']:.4f}  "
              f"val_acc={val['accuracy']:.3f}  val_mae={val['mae']:.3f}  ({time.time()-t0:.1f}s)",
              flush=True)
        if val["loss"] < best_loss:  # early-stop snapshot: outcome nets overfit fast
            best_loss, best_epoch = val["loss"], epoch
            best_params = {k: v.copy() for k, v in trainer._params().items()}
    if best_params is not None:
        for _k, _v in best_params.items():
            setattr(trainer, _k, _v)
        print(f"Restored best epoch {best_epoch} (val_loss={best_loss:.4f}); later epochs overfit and were discarded.")

    final_val = history[best_epoch - 1] if best_epoch else history[-1]
    meta = {
        "architecture": f"{INPUT_SIZE}->{HIDDEN1}->{HIDDEN2}->1 sigmoid",
        "target": "game outcome White POV (1 win / 0.5 draw / 0 loss)",
        "data": [str(p) for p in pgn_paths],
        "min_elo": args.min_elo,
        "train_games": n_tr, "val_games": n_va,
        "train_positions": int(len(x_train)), "val_positions": int(len(x_val)),
        "epochs": args.epochs, "best_epoch": best_epoch, "lr": args.lr, "seed": args.seed,
        "final_val_loss": final_val["loss"],
        "final_val_accuracy": final_val["accuracy"],
        "final_val_mae": final_val["mae"],
        "history": history,
        "note": "Outcome-trained prototype. Strength requires benchmark gauntlet evidence.",
    }
    brain = trainer.to_brain(meta)
    out = Path(args.out) if args.out else default_brain_path()
    brain.save(out)
    print(f"\nSaved brain to {out}")
    print(json.dumps({k: meta[k] for k in
                      ("train_games", "val_games", "train_positions", "val_positions",
                       "final_val_loss", "final_val_accuracy", "final_val_mae")}, indent=2))
    print("\nNext: does it actually help play? Run the gauntlet:")
    print("  python -m chess.benchmark --neural-weight 0.5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
