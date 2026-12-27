import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.training.bot_opponent import BotLadder, BOT_LADDER

print("Bot Ladder Levels:")
for level in BOT_LADDER:
    print(f"  Level {level.level}: {level.name} (depth {level.depth}) - "
          f"Win threshold: {level.win_threshold} games")

# Test bot selection
ladder = BotLadder()
print(f"\nCurrent level: {ladder.current_level.name}")
bot = ladder.current_bot
print(f"Bot: {bot.level.name}")

# Test that bot can select a move
from chess.board import Board
board = Board()
move = bot.select_move(board)
print(f"Bot's first move: {move.uci() if move else None}")

# Test advancement
ladder.advance_level()
print(f"After advance: {ladder.current_level.name}")
print(f"Is complete: {ladder.is_complete()}")

print("\nBot opponent framework works!")
