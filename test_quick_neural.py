import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")
from chess.training.neural.evaluator import MaxxineNeuralTrainer, NeuralEvalConfig
import json

trainer = MaxxineNeuralTrainer()
# Quick training: 1 epoch, 500 examples just to save a model
result = trainer.train(epochs=1, limit=500)
print(json.dumps(result, indent=2))

# Test the saved model
trainer.nn.load(trainer.config.model_path)
score = trainer.evaluate_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
print(f"\nStarting position evaluation: {score:.4f}")
