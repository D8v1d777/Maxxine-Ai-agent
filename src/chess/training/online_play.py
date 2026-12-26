"""
Maxxine Online Play Integration
===============================

Connects Maxxine to online chess platforms for real gameplay against human
players. Currently supports Lichess bot API (most bot-friendly platform).

ETHICAL GUIDELINES:
- Maxxine plays within platform rules and terms of service
- No cheating, no engine assistance beyond Maxxine's own search
- Respect platform rate limits
- Bot accounts must be created and approved through the platform's official channels
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class OnlinePlayConfig:
    """Configuration for online play."""
    platform: str = "lichess"  # "lichess" or "chess.com"
    bot_token: str | None = None  # Lichess bot API token
    engine_depth: int = 6
    time_limit_ms: int = 5000  # Time per move in milliseconds
    max_concurrent_games: int = 5


class LichessBotClient:
    """
    Client for playing on Lichess as a bot.

    Lichess allows bot accounts via their API. To use:
    1. Create a Lichess account at https://lichess.org
    2. Create a bot account via https://lichess.org/bot
    3. Get an API token from https://lichess.org/account/oauth/token
    4. Set LICHESS_BOT_TOKEN environment variable

    API documentation: https://lichess.org/api
    """

    BASE_URL = "https://lichess.org/api"

    def __init__(self, token: str | None = None, engine_depth: int = 6) -> None:
        self.token = token or ""
        self.engine_depth = engine_depth
        self.maxxine_root = Path(__file__).resolve().parents[3]

    async def fetch_events(self) -> list[dict[str, Any]]:
        """Fetch incoming events from the Lichess bot API event stream."""
        import urllib.request

        if not self.token:
            print("ERROR: No Lichess bot token configured.")
            print("Set LICHESS_BOT_TOKEN environment variable.")
            return []

        try:
            req = urllib.request.Request(
                f"{self.BASE_URL}/bot/game/stream/event",
                headers={"Authorization": f"Bearer {self.token}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                events = []
                for line in resp:
                    line = line.decode("utf-8").strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                return events
        except Exception as exc:  # noqa: BLE001
            print(f"Error fetching events: {exc}")
            return []

    async def make_move(self, game_id: str, move_uci: str) -> bool:
        """Make a move in a Lichess game."""
        import urllib.request
        import urllib.error

        if not self.token:
            return False

        try:
            data = json.dumps({"move": move_uci}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.BASE_URL}/bot/game/{game_id}/move/{move_uci}",
                data=data,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            print(f"HTTP error making move: {e.code} {e.reason}")
            return False
        except Exception as exc:  # noqa: BLE001
            print(f"Error making move: {exc}")
            return False

    def get_best_move(self, fen: str) -> str | None:
        """Get Maxxine's best move for a given FEN position."""
        import sys

        sys.path.insert(0, str(self.maxxine_root / "src"))

        from chess.board import Board
        from chess.search import search

        board = Board(fen)
        result = self._search_engine(board, self.engine_depth)
        if result.best_move is None:
            return None
        return result.best_move.uci()

    def _search_engine(self, board, depth: int):
        """Run Maxxine's search engine on a position."""
        from chess.search import search
        return search(board, max_depth=depth)


class OnlinePlayManager:
    """Manages online play sessions for Maxxine."""

    def __init__(self, config: OnlinePlayConfig | None = None) -> None:
        self.config = config or OnlinePlayConfig()
        self.client = LichessBotClient(
            token=self.config.bot_token,
            engine_depth=self.config.engine_depth,
        )
        self.active_games: dict[str, dict[str, Any]] = {}

    async def run(self) -> None:
        """Run the online play loop."""
        print(f"Starting Maxxine online play on {self.config.platform}...")
        print("Bot token configured:", bool(self.config.bot_token))

        if not self.config.bot_token:
            print("\nTo play online, configure a bot token:")
            print("  1. Create a bot account at https://lichess.org/bot")
            print("  2. Get an API token at https://lichess.org/account/oauth/token")
            print("  3. Set LICHESS_BOT_TOKEN environment variable")
            print("\nRunning in dry-run mode (no online moves will be made).")
            return

        while True:
            try:
                events = await self.client.fetch_events()
                for event in events:
                    await self._handle_event(event)
            except Exception as exc:  # noqa: BLE001
                print(f"Error in play loop: {exc}")
                await asyncio.sleep(5)

    async def _handle_event(self, event: dict[str, Any]) -> None:
        """Handle a Lichess API event."""
        event_type = event.get("type")

        if event_type == "gameStart":
            game_id = event.get("game", {}).get("id")
            print(f"Game started: {game_id}")
            self.active_games[game_id] = {
                "id": game_id,
                "fen": "startpos",
                "moves": [],
            }

        elif event_type == "gameState":
            game_id = event.get("game", {}).get("id")
            fen = event.get("game", {}).get("fen")
            moves = event.get("game", {}).get("moves", "")

            if game_id and fen:
                self.active_games[game_id] = {
                    "id": game_id,
                    "fen": fen,
                    "moves": moves.split() if moves else [],
                }

                # It's Maxxine's turn - make a move
                best_move = self.client.get_best_move(fen)
                if best_move:
                    print(f"Game {game_id}: Maxxine plays {best_move}")
                    await self.client.make_move(game_id, best_move)
                else:
                    print(f"Game {game_id}: No legal move found")

        elif event_type == "gameFinish":
            game_id = event.get("game", {}).get("id")
            result = event.get("game", {}).get("status")
            print(f"Game {game_id} finished: {result}")
            self.active_games.pop(game_id, None)

    def run_sync(self) -> None:
        """Synchronous entry point for running online play."""
        asyncio.run(self.run())


if __name__ == "__main__":
    import os

    token = os.environ.get("LICHESS_BOT_TOKEN")
    depth = int(os.environ.get("MAXQINE_ENGINE_DEPTH", "6"))

    manager = OnlinePlayManager(
        OnlinePlayConfig(bot_token=token, engine_depth=depth)
    )

    print("Maxxine Online Play Manager")
    print("===========================")
    print("Platform: Lichess")
    print(f"Engine depth: {depth}")
    print(f"Bot token configured: {bool(token)}")
    print()

    try:
        manager.run_sync()
    except KeyboardInterrupt:
        print("\nStopping Maxxine online play...")
