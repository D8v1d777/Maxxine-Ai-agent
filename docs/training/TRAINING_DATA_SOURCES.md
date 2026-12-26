# Maxxine Chess Training Data Sources
======================================

This document records all training data sources used to train Maxxine,
the world-class chess AI designed to beat human players on online chess
platforms.

## Principle: No Fake Evidence

All training data is:
- Real and verifiable
- Properly attributed to its source
- Publicly available
- Collected ethically without cheating

No engine assistance is used during online play beyond Maxxine's own
search algorithm.

## PGN Game Data Sources

### 1. The Week in Chess (TWIC)
- **URL**: https://theweekinchess.com/
- **File downloaded**: `twic1676.zip` → `twic1676.pgn` (13.4 MB)
- **Location**: `C:\Users\Administrator\maxxine\data\pgn\twic1676.pgn`
- **Description**: Weekly PGN archives of top-level tournament games
- **Games parsed**: 12,839
- **Games included (2400+ elo)**: 7,262
- **Training examples created**: 11,117
- **Status**: Processed and stored in training.db

### 2. Lichess Database (planned)
- **URL**: https://database.lichess.org/
- **Description**: Monthly standard-rated PGN dumps from Lichess
- **Status**: Not yet downloaded

### 3. Chess.com Player Archives (planned)
- **URL**: https://api.chess.com/pub/player/{user}/games/archives
- **Description**: Public game archives for registered Chess.com players
- **Status**: Not yet downloaded

## YouTube Strategy Transcripts (via agent-reach)

### Bobby Fischer
| Video | URL | Player | Era | Status |
|-------|-----|--------|-----|--------|
| How to Dominate Like Bobby Fischer? (10 Rules of Positional Play) | https://www.youtube.com/watch?v=mHQWhdB6QEI | Bobby Fischer | 1960s-70s | Subtitle fetch rate-limited |
| Fischer's 3 Rules to Win [Copy His Easy Strategy] | https://www.youtube.com/watch?v=2Egh77XhV38 | Bobby Fischer | 1960s-70s | Subtitle fetch rate-limited |
| Fischer's 3 Rules To Play Chess So Well It's Almost Unfair | https://www.youtube.com/watch?v=Rwulqf51Ttk | Bobby Fischer | 1960s-70s | Subtitle fetch rate-limited |
| Fischer's 3 Rules to Prevent 90% of Your Chess Mistakes | https://www.youtube.com/watch?v=XRNpz7fra9k | Bobby Fischer | 1960s-70s | Not yet fetched |

### Garry Kasparov
| Video | URL | Player | Era | Status |
|-------|-----|--------|-----|--------|
| Kasparov Teaches How To Play The Best Chess Opening After 1.e4 | https://www.youtube.com/watch?v=mWaCZ6t0CBs | Garry Kasparov | 1980s-90s | Subtitle fetch rate-limited |
| Garry Kasparov's 5 Most Brilliant Chess Openings | https://www.youtube.com/watch?v=G2vdnnTrSBU | Garry Kasparov | 1980s-90s | Not yet fetched |
| Kasparov's 9 Simple Rules to Win [Copy His Easy Strategy] | https://www.youtube.com/watch?v=W9PVGSXXN_4 | Garry Kasparov | 1980s-90s | Subtitle fetch rate-limited |
| Garry Kasparov's Favorite Chess Openings | https://www.youtube.com/watch?v=3PAlB88-9bQ | Garry Kasparov | 1980s-90s | Not yet fetched |
| Kasparov talks Chess Strategy - The Fundamentals | https://www.youtube.com/watch?v=_l_pic4L-Ek | Garry Kasparov | 1980s-90s | Not yet fetched |

### Magnus Carlsen
| Video | URL | Player | Era | Status |
|-------|-----|--------|-----|--------|
| World Champion "Magnus Carlsen" Teaching the Endgame Technique | https://www.youtube.com/watch?v=tzDj1sWN4ns | Magnus Carlsen | modern | Not yet fetched |
| Magnus Gives an Endgame Lesson to Dubov | https://www.youtube.com/watch?v=FjjWPnoZUlg | Magnus Carlsen | modern | Not yet fetched |
| Magnus Carlsen wins one of those so-called "unwinnable" endgames | https://www.youtube.com/watch?v=vjHRsBLOOFQ | Magnus Carlsen | modern | Not yet fetched |
| Magnus teaches 13 Endgames for Every Elo | https://www.youtube.com/watch?v=ZMRtblOrKdc | Magnus Carlsen | modern | Subtitle fetch rate-limited |
| 8 Unbelievable Endgames By Magnus Carlsen | https://www.youtube.com/watch?v=tJIHFuHrZp4 | Magnus Carlsen | modern | Not yet fetched |

**Note**: YouTube subtitle downloads are currently rate-limited by YouTube (HTTP 429). agent-reach respects these limits. Retry after the rate limit window expires.

## Self-Play Training Data

Self-play games are generated using Maxxine's own chess engine (board.py,
search.py, eval.py) at configurable search depth. Each game produces:
- Game result (1-0, 0-1, 1/2-1/2)
- UCI move sequence
- FEN positions before each move

Stored in `data/training.db` (table: `self_play_games`).

## Training Database

**File**: `C:\Users\Administrator\maxxine\data\training.db`
**Tables**:
- `training_examples` - (FEN, best_move) pairs from grandmaster games
- `self_play_games` - Complete self-play games with results
- `training_runs` - Training run metadata
- `training_sources` - Source attribution

**Current stats**:
- Training examples: 11,117 (from TWIC 1676)
- Self-play games: 0 (engine fix in progress)
- Sources completed: 0

## Online Play Integration

**Platform**: Lichess (bot API)
**API**: https://lichess.org/api
**Bot account setup**: https://lichess.org/bot
**Token endpoint**: https://lichess.org/account/oauth/token

**Configuration**:
- Set `LICHESS_BOT_TOKEN` environment variable
- Set `MAXQINE_ENGINE_DEPTH` for search depth (default: 6)
- Run: `python src/chess/training/online_play.py`

**Files**:
- `src/chess/training/online_play.py` - Lichess bot client and play manager

## Training Plan

Full training plan saved at:
`C:\Users\Administrator\maxxine\docs\training\training_plan.json`

## Code Quality Improvements

The following bugs were found and fixed during training pipeline development:

1. **`chess/eval.py` - `_mobility_score`**: Was mutating `board.side_to_move`
   directly during search, corrupting board state. Fixed by using
   `board.copy()` before mutating side_to_move.

2. **`chess/search.py` - `quiesce`**: Was using `generate_moves()` (pseudo-legal)
   instead of `generate_legal_moves()`, allowing king captures that corrupted
   the board. Fixed by using `generate_legal_moves()`.

These fixes were necessary for reliable self-play training.
