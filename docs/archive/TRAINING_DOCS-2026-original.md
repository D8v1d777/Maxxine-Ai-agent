"""
Maxxine Chess Training Documentation
====================================

This document describes how Maxxine is trained to become a world-class chess
player capable of beating human players on online chess platforms.

## Training Methodology

Maxxine is trained using three complementary data sources:

### 1. Grandmaster Game Data (PGN)
Real games from historic and modern grandmasters provide the foundation.
Sources:
- Lichess Database (https://database.lichess.org/) - Monthly PGN dumps
- The Week in Chess (TWIC) (https://theweekinchess.com/) - Weekly top tournament games
- Chess.com Player Archives - Public archives of registered players

Only games from 2400+ elo players with decisive results are used for training
examples. Each position is converted to a (FEN, best_move) training pair.

### 2. Strategy Transcripts (YouTube)
YouTube transcripts from world-class players provide strategic guidance:
- Bobby Fischer: Positional play, winning rules
- Garry Kasparov: Opening strategy, winning rules
- Magnus Carlsen: Endgame technique

Transcripts are fetched via agent-reach (YouTube channel) and stored as text.

### 3. Self-Play Reinforcement
Maxxine plays against itself using the chess engine core (board.py, search.py,
eval.py) to generate additional training data and improve through iteration.

## Training Data Sources

All sources are public and properly attributed. No cheating, no fake evidence.

### PGN Sources
| Source | URL | Description |
|--------|-----|-------------|
| Lichess Database | https://database.lichess.org/ | Monthly standard-rated PGN dumps |
| TWIC | https://theweekinchess.com/ | Weekly top tournament PGN archives |
| Chess.com Archives | https://api.chess.com/pub/player/{user}/games/archives | Public player archives |

### YouTube Strategy Sources
| Source | Player | Era | URL |
|--------|--------|-----|-----|
| Fischer Positional Play | Bobby Fischer | 1960s-70s | youtube.com/watch?v=mHQWhdB6QEI |
| Fischer 3 Rules to Win | Bobby Fischer | 1960s-70s | youtube.com/watch?v=2Egh77XhV38 |
| Fischer 3 Rules Unfair | Bobby Fischer | 1960s-70s | youtube.com/watch?v=Rwulqf51Ttk |
| Kasparov Opening 1.e4 | Garry Kasparov | 1980s-90s | youtube.com/watch?v=mWaCZ6t0CBs |
| Kasparov 5 Brilliant Openings | Garry Kasparov | 1980s-90s | youtube.com/watch?v=G2vdnnTrSBU |
| Kasparov 9 Rules | Garry Kasparov | 1980s-90s | youtube.com/watch?v=W9PVGSXXN_4 |
| Carlsen Endgame Technique | Magnus Carlsen | modern | youtube.com/watch?v=tzDj1sWN4ns |
| Carlsen 13 Endgames | Magnus Carlsen | modern | youtube.com/watch?v=ZMRtblOrKdc |

## Online Play Integration

Maxxine connects to online chess platforms via their bot APIs:

### Lichess Bot API
- Lichess allows bot accounts via their API
- Bot accounts must be created through the Lichess website
- API endpoint: https://lichess.org/api
- Documentation: https://lichess.org/api

### Chess.com Bot API
- Chess.com has a fair play policy for bots
- Bot accounts require approval
- API endpoint: https://api.chess.com

Maxxine uses the Lichess bot API for online play as it has the most
bot-friendly terms of service.

## Training Pipeline

1. Download PGN games from public sources
2. Parse games into (FEN, best_move) training examples
3. Filter by elo >= 2400, require decisive results
4. Incorporate YouTube strategy transcripts as strategic rules
5. Run self-play games for reinforcement
6. Train on combined dataset
7. Evaluate against engine baseline and online opponents

## Files

- src/chess/training/pipeline.py - Main training pipeline
- src/chess/training/fetch_transcripts.py - YouTube transcript fetcher
- data/training.db - SQLite database tracking all training data
- docs/training/training_plan.json - Complete training plan

## Ethical Guidelines

- No cheating: Maxxine plays within platform rules
- No fake evidence: All training data is real and attributed
- No engine assistance during online play beyond Maxxine's own search
- Respect platform rate limits and terms of service
"""
