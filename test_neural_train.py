import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")
from chess.training.neural.evaluator import MaxxineNeuralTrainer, NeuralEvalConfig
import json

trainer = MaxxineNeuralTrainer()
result = trainer.train(epochs=5, limit=5000)
print(json.dumps(result, indent=2))
