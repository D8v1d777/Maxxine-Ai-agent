import sys, time
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")
from chess.board import Board
from chess.training.research.optimized_search import OptimizedSearch, SearchConfig

board = Board()
config = SearchConfig(max_depth=4, time_limit_ms=5000)
engine = OptimizedSearch(config)

start = time.time()
result = engine.search(board, max_depth=4, time_limit_ms=5000)
elapsed = (time.time() - start) * 1000

bm = result["best_move"]
print("Best move:", bm.uci() if bm else None)
print("Score:", result["score"])
print("Depth:", result["depth"])
print("Nodes:", result["nodes"])
print("Quiesce nodes:", result["quiesce_nodes"])
print("Cutoffs:", result["cutoffs"])
print("Null move cutoffs:", result["null_move_cutoffs"])
print("LMR reductions:", result["lmr_reductions"])
print("Time:", round(result["time_ms"], 1), "ms (actual:", round(elapsed, 1), "ms")
print("Optimized search module loaded successfully!")
