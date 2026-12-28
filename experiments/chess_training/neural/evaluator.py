"""
Neural Network Evaluation for Maxxine Chess
============================================

Replaces/augments the hand-crafted evaluation function with a neural network
trained on 11,117+ real grandmaster game examples from the training database.

Architecture:
- Input: 768 piece planes (12 piece types × 64 squares) + 6 extra planes
  (side to move, castling rights × 4, en passant file)
- Hidden layers: 256 → 128 → 64 ReLU
- Output: Single scalar centipawn score from side-to-move perspective

Training:
- Input: FEN positions from grandmaster games
- Target: Best move UCI converted to evaluation score via game outcome
- Loss: Mean squared error between predicted and actual outcome
- Optimizer: Adam with learning rate 0.001
"""

from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class NeuralEvalConfig:
    """Configuration for the neural network evaluation."""
    input_size: int = 774  # 768 piece planes + 6 extra planes
    hidden1: int = 256
    hidden2: int = 128
    hidden3: int = 64
    output_size: int = 1
    learning_rate: float = 0.001
    batch_size: int = 256
    epochs: int = 10
    validation_split: float = 0.1
    model_path: str | None = None


class SimpleNeuralNetwork:
    """
    A lightweight neural network implemented in pure Python/NumPy-free code.

    Uses only Python standard library for maximum portability.
    Weights stored as nested lists; forward/backward pass implemented manually.
    """

    def __init__(self, config: NeuralEvalConfig) -> None:
        self.config = config
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize weights using Xavier/Glorot initialization."""
        rng = random.Random(42)

        def xavier(fan_in: int, fan_out: int) -> list[list[float]]:
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            return [
                [rng.uniform(-limit, limit) for _ in range(fan_out)]
                for _ in range(fan_in)
            ]

        self.w1 = xavier(self.config.input_size, self.config.hidden1)
        self.b1 = [0.0] * self.config.hidden1
        self.w2 = xavier(self.config.hidden1, self.config.hidden2)
        self.b2 = [0.0] * self.config.hidden2
        self.w3 = xavier(self.config.hidden2, self.config.hidden3)
        self.b3 = [0.0] * self.config.hidden3
        self.w4 = xavier(self.config.hidden3, self.config.output_size)
        self.b4 = [0.0] * self.config.output_size

    def _relu(self, x: float) -> float:
        return max(0.0, x)

    def _relu_derivative(self, x: float) -> float:
        return 1.0 if x > 0.0 else 0.0

    def _tanh(self, x: float) -> float:
        return math.tanh(x)

    def forward(self, inputs: list[float]) -> list[float]:
        """Forward pass through the network."""
        # Layer 1: input -> hidden1
        z1 = [
            sum(inputs[i] * self.w1[i][j] for i in range(self.config.input_size))
            + self.b1[j]
            for j in range(self.config.hidden1)
        ]
        a1 = [self._relu(z) for z in z1]

        # Layer 2: hidden1 -> hidden2
        z2 = [
            sum(a1[i] * self.w2[i][j] for i in range(self.config.hidden1))
            + self.b2[j]
            for j in range(self.config.hidden2)
        ]
        a2 = [self._relu(z) for z in z2]

        # Layer 3: hidden2 -> hidden3
        z3 = [
            sum(a2[i] * self.w3[i][j] for i in range(self.config.hidden2))
            + self.b3[j]
            for j in range(self.config.hidden3)
        ]
        a3 = [self._relu(z) for z in z3]

        # Layer 4: hidden3 -> output
        z4 = [
            sum(a3[i] * self.w4[i][0] for i in range(self.config.hidden3))
            + self.b4[0]
        ]
        a4 = [self._tanh(z) for z in z4]  # tanh for output in [-1, 1]

        return a4

    def predict(self, inputs: list[float]) -> float:
        """Return a single scalar prediction in [-1, 1]."""
        return self.forward(inputs)[0]

    def train_step(
        self, inputs: list[float], target: float, learning_rate: float
    ) -> float:
        """Single training step with backpropagation. Returns loss."""
        # Forward pass with caching
        z1 = [
            sum(inputs[i] * self.w1[i][j] for i in range(self.config.input_size))
            + self.b1[j]
            for j in range(self.config.hidden1)
        ]
        a1 = [self._relu(z) for z in z1]

        z2 = [
            sum(a1[i] * self.w2[i][j] for i in range(self.config.hidden1))
            + self.b2[j]
            for j in range(self.config.hidden2)
        ]
        a2 = [self._relu(z) for z in z2]

        z3 = [
            sum(a2[i] * self.w3[i][j] for i in range(self.config.hidden2))
            + self.b3[j]
            for j in range(self.config.hidden3)
        ]
        a3 = [self._relu(z) for z in z3]

        z4 = sum(a3[i] * self.w4[i][0] for i in range(self.config.hidden3)) + self.b4[0]
        a4 = math.tanh(z4)

        # Loss: MSE
        loss = 0.5 * (a4 - target) ** 2

        # Backward pass
        d_loss_d_a4 = a4 - target
        d_a4_d_z4 = 1.0 - a4 ** 2  # derivative of tanh
        d_z4 = d_loss_d_a4 * d_a4_d_z4

        # Output layer gradients
        for i in range(self.config.hidden3):
            self.w4[i][0] -= learning_rate * d_z4 * a3[i]
        self.b4[0] -= learning_rate * d_z4

        # Layer 3 gradients
        d_z4_d_a3 = [self.w4[i][0] * d_z4 for i in range(self.config.hidden3)]
        d_a3_d_z3 = [self._relu_derivative(z) for z in z3]
        d_z3 = [d_z4_d_a3[i] * d_a3_d_z3[i] for i in range(self.config.hidden3)]

        for i in range(self.config.hidden2):
            for j in range(self.config.hidden3):
                self.w3[i][j] -= learning_rate * d_z3[j] * a2[i]
        for j in range(self.config.hidden3):
            self.b3[j] -= learning_rate * d_z3[j]

        # Layer 2 gradients
        d_z3_d_a2 = [
            sum(d_z3[j] * self.w3[i][j] for j in range(self.config.hidden3))
            for i in range(self.config.hidden2)
        ]
        d_a2_d_z2 = [self._relu_derivative(z) for z in z2]
        d_z2 = [d_z3_d_a2[i] * d_a2_d_z2[i] for i in range(self.config.hidden2)]

        for i in range(self.config.hidden1):
            for j in range(self.config.hidden2):
                self.w2[i][j] -= learning_rate * d_z2[j] * a1[i]
        for j in range(self.config.hidden2):
            self.b2[j] -= learning_rate * d_z2[j]

        # Layer 1 gradients
        d_z2_d_a1 = [
            sum(d_z2[j] * self.w2[i][j] for j in range(self.config.hidden2))
            for i in range(self.config.hidden1)
        ]
        d_a1_d_z1 = [self._relu_derivative(z) for z in z1]
        d_z1 = [d_z2_d_a1[i] * d_a1_d_z1[i] for i in range(self.config.hidden1)]

        for i in range(self.config.input_size):
            for j in range(self.config.hidden1):
                self.w1[i][j] -= learning_rate * d_z1[j] * inputs[i]
        for j in range(self.config.hidden1):
            self.b1[j] -= learning_rate * d_z1[j]

        return loss

    def save(self, path: str) -> None:
        """Save model weights to JSON file."""
        model = {
            "config": {
                "input_size": self.config.input_size,
                "hidden1": self.config.hidden1,
                "hidden2": self.config.hidden2,
                "hidden3": self.config.hidden3,
                "output_size": self.config.output_size,
                "learning_rate": self.config.learning_rate,
            },
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "w3": self.w3,
            "b3": self.b3,
            "w4": self.w4,
            "b4": self.b4,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(model, f)

    def load(self, path: str) -> None:
        """Load model weights from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            model = json.load(f)
        self.w1 = model["w1"]
        self.b1 = model["b1"]
        self.w2 = model["w2"]
        self.b2 = model["b2"]
        self.w3 = model["w3"]
        self.b3 = model["b3"]
        self.w4 = model["w4"]
        self.b4 = model["b4"]


def fen_to_input_vector(fen: str) -> list[float]:
    """
    Convert a FEN string to a 774-element input vector.

    Planes:
    - 768 piece planes: 12 piece types (6 white + 6 black) × 64 squares
    - 6 extra planes: side to move, castling rights (K, Q, k, q), en passant file
    """
    import sys

    maxxine_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(maxxine_root / "src"))

    from chess.board import Board, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING

    board = Board(fen)
    vector = [0.0] * 774

    # Piece planes: index = (piece_type_index * 64) + square
    # piece_type_index: 0=white_pawn, 1=white_knight, ..., 5=white_king,
    #                   6=black_pawn, ..., 11=black_king
    piece_plane_offsets = {
        (WHITE, PAWN): 0,
        (WHITE, KNIGHT): 64,
        (WHITE, BISHOP): 128,
        (WHITE, ROOK): 192,
        (WHITE, QUEEN): 256,
        (WHITE, KING): 320,
        (BLACK, PAWN): 384,
        (BLACK, KNIGHT): 448,
        (BLACK, BISHOP): 512,
        (BLACK, ROOK): 576,
        (BLACK, QUEEN): 640,
        (BLACK, KING): 704,
    }

    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            color, ptype = piece
            offset = piece_plane_offsets.get((color, ptype))
            if offset is not None:
                vector[offset + sq] = 1.0

    # Extra planes (768-773)
    # 768: side to move (1 = white, 0 = black)
    vector[768] = 1.0 if board.side_to_move == WHITE else 0.0

    # 769-772: castling rights
    vector[769] = 1.0 if board.castling_rights & 1 else 0.0  # White kingside
    vector[770] = 1.0 if board.castling_rights & 2 else 0.0  # White queenside
    vector[771] = 1.0 if board.castling_rights & 4 else 0.0  # Black kingside
    vector[772] = 1.0 if board.castling_rights & 8 else 0.0  # Black queenside

    # 773: en passant file (0-7, or 0 if none)
    if board.en_passant is not None:
        from chess.board import file_of

        vector[773] = float(file_of(board.en_passant)) / 7.0

    return vector


class MaxxineNeuralTrainer:
    """Trains the neural network evaluation on grandmaster game data."""

    def __init__(
        self,
        config: NeuralEvalConfig | None = None,
        db_path: str | None = None,
    ) -> None:
        self.config = config or NeuralEvalConfig()
        self.nn = SimpleNeuralNetwork(self.config)

        if db_path is None:
            maxxine_root = Path(__file__).resolve().parents[4]
            db_path = str(maxxine_root / "data" / "training.db")
        self.db_path = db_path

        self.maxxine_root = Path(__file__).resolve().parents[4]
        if self.config.model_path is None:
            self.config.model_path = str(
                self.maxxine_root / "data" / "neural_eval_model.json"
            )
        # Ensure data directory exists
        Path(self.config.model_path).parent.mkdir(parents=True, exist_ok=True)

    def load_training_data(
        self, limit: int | None = None
    ) -> tuple[list[list[float]], list[float]]:
        """Load training examples from the database."""
        import sqlite3

        inputs: list[list[float]] = []
        targets: list[float] = []

        with sqlite3.connect(self.db_path) as conn:
            query = """
                SELECT fen, move_uci, result, elo, ply
                FROM training_examples
                WHERE result IS NOT NULL AND result != '*'
            """
            if limit is not None:
                query += f" LIMIT {limit}"

            cur = conn.execute(query)
            for fen, move_uci, result, elo, ply in cur.fetchall():
                try:
                    input_vec = fen_to_input_vector(fen)
                except Exception:
                    continue

                # Convert result to target value in [-1, 1]
                # From side-to-move perspective:
                # "1-0" means white won. If side to move is white, target = +1
                # If side to move is black, target = -1
                # "0-1" means black won. If side to move is white, target = -1
                # If side to move is black, target = +1
                # "1/2-1/2" means draw. target = 0
                side_white = fen.split()[1] == "w"

                if result == "1-0":
                    target_val = 1.0 if side_white else -1.0
                elif result == "0-1":
                    target_val = -1.0 if side_white else 1.0
                elif result == "1/2-1/2":
                    target_val = 0.0
                else:
                    continue

                # Weight by elo (higher elo = more weight) and early/mid game
                weight = 1.0
                if elo is not None:
                    weight *= 1.0 + (elo - 2400) / 1000.0
                if ply is not None and ply < 30:
                    weight *= 1.2  # Opening knowledge is valuable

                inputs.append(input_vec)
                targets.append(target_val * weight)

        return inputs, targets

    def train(
        self, epochs: int | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        """Train the neural network on grandmaster game data."""
        epochs = epochs or self.config.epochs
        print(f"Loading training data (limit={limit})...")
        inputs, targets = self.load_training_data(limit=limit)
        print(f"Loaded {len(inputs)} training examples")

        if len(inputs) == 0:
            return {"error": "No training data available"}

        # Split into train/validation
        split_idx = int(len(inputs) * (1.0 - self.config.validation_split))
        train_inputs = inputs[:split_idx]
        train_targets = targets[:split_idx]
        val_inputs = inputs[split_idx:]
        val_targets = targets[split_idx:]

        print(f"Training on {len(train_inputs)} examples, validating on {len(val_inputs)}")

        best_val_loss = float("inf")
        training_history: list[dict[str, float]] = []

        rng = random.Random(42)

        for epoch in range(epochs):
            # Shuffle training data
            indices = list(range(len(train_inputs)))
            rng.shuffle(indices)

            epoch_loss = 0.0
            num_batches = 0

            for i in range(0, len(train_inputs), self.config.batch_size):
                batch_indices = indices[i : i + self.config.batch_size]
                batch_loss = 0.0

                for idx in batch_indices:
                    loss = self.nn.train_step(
                        train_inputs[idx], train_targets[idx], self.config.learning_rate
                    )
                    batch_loss += loss

                batch_loss /= len(batch_indices)
                epoch_loss += batch_loss
                num_batches += 1

            epoch_loss /= num_batches

            # Validation
            val_loss = 0.0
            for i in range(len(val_inputs)):
                pred = self.nn.predict(val_inputs[i])
                val_loss += 0.5 * (pred - val_targets[i]) ** 2
            val_loss /= len(val_inputs)

            training_history.append(
                {
                    "epoch": epoch,
                    "train_loss": epoch_loss,
                    "val_loss": val_loss,
                }
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.nn.save(self.config.model_path)
                print(
                    f"Epoch {epoch+1}/{epochs}: train_loss={epoch_loss:.6f}, "
                    f"val_loss={val_loss:.6f} (best, saved)"
                )
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}: train_loss={epoch_loss:.6f}, "
                    f"val_loss={val_loss:.6f}"
                )

        return {
            "epochs": epochs,
            "train_examples": len(train_inputs),
            "val_examples": len(val_inputs),
            "best_val_loss": best_val_loss,
            "model_path": self.config.model_path,
            "history": training_history,
        }

    def evaluate_position(self, fen: str) -> float:
        """Evaluate a position using the neural network. Returns score in [-1, 1]."""
        try:
            input_vec = fen_to_input_vector(fen)
            return self.nn.predict(input_vec)
        except Exception:
            return 0.0


if __name__ == "__main__":
    import json as _json

    trainer = MaxxineNeuralTrainer()
    result = trainer.train(epochs=5, limit=5000)
    print(_json.dumps(result, indent=2))
