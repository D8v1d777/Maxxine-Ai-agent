"""Lichess bot adapter — the honest path to playing chess online.

Maxxine plays on Lichess as a **bot account** through the official
Bot API. Requirements (none of these can be faked or skipped):

1. A Lichess account upgraded to a bot at https://lichess.org/bot
   (Lichess permanently forbids converting it back to a human account).
2. An OAuth token with the `bot:play` scope from
   https://lichess.org/account/oauth/token
3. This adapter running while games are offered:
       LICHESS_BOT_TOKEN=... python -m chess.lichess_bot

Behaviour: accepts incoming challenges (configurable), plays each
game with the local UCI/search engine at a fixed time per move,
resigns only on checkmate/no-moves, and never uses external engines.
Stdlib only (urllib) — no pip installs needed.

Without LICHESS_BOT_TOKEN this module exits with instructions. It
will never pretend to be online, connected, or rated.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .board import Board
from .search import search

API = "https://lichess.org/api"


@dataclass
class BotConfig:
    token: str
    depth: int = 4
    movetime_ms: int = 2000
    accept_ratings: tuple[int, int] = (0, 4000)
    accept_time_controls: tuple[str, ...] = ("rapid", "classical", "correspondence")
    auto_accept: bool = True
    max_concurrent: int = 3


class LichessBot:
    def __init__(self, config: BotConfig) -> None:
        self.cfg = config
        self.active_games: set[str] = set()

    # -- HTTP helpers ------------------------------------------------------------

    def _request(self, method: str, path: str, data: dict | None = None):
        url = API + path
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(url, data=body, method=method)
        req.add_header("Authorization", f"Bearer {self.cfg.token}")
        if body is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()

    def _get_json(self, path: str) -> dict:
        _, raw = self._request("GET", path)
        return json.loads(raw.decode() or "{}")

    def _stream_events(self):
        """Yield parsed events from the bot event stream (NDJSON)."""
        req = urllib.request.Request(f"{API}/bot/game/stream/event")
        req.add_header("Authorization", f"Bearer {self.cfg.token}")
        req.add_header("Accept", "application/x-ndjson")
        with urllib.request.urlopen(req, timeout=None) as resp:
            for line in resp:
                line = line.strip()
                if line:
                    yield json.loads(line.decode())

    def _stream_game(self, game_id: str):
        """Yield game state snapshots from a game's NDJSON stream."""
        req = urllib.request.Request(f"{API}/bot/game/stream/{game_id}")
        req.add_header("Authorization", f"Bearer {self.cfg.token}")
        req.add_header("Accept", "application/x-ndjson")
        with urllib.request.urlopen(req, timeout=None) as resp:
            for line in resp:
                line = line.strip()
                if line:
                    yield json.loads(line.decode())

    # -- challenge handling ---------------------------------------------------------

    def _challenge_ok(self, challenge: dict) -> bool:
        rated_ok = True  # accept rated and casual unless configured otherwise
        opponent = challenge.get("challenger", {})
        rating = int(opponent.get("rating", 1500) or 1500)
        if not (self.cfg.accept_ratings[0] <= rating <= self.cfg.accept_ratings[1]):
            return False
        tc = (challenge.get("timeControl") or {}).get("type", "")
        if tc and tc not in self.cfg.accept_time_controls and tc != "unlimited":
            return False
        return rated_ok

    def _handle_challenge(self, challenge: dict) -> None:
        cid = challenge.get("id")
        if not cid:
            return
        if self.cfg.auto_accept and self._challenge_ok(challenge) \
                and len(self.active_games) < self.cfg.max_concurrent:
            self._request("POST", f"/bot/game/{cid}/accept")
            print(f"Accepted challenge {cid}", flush=True)
        else:
            self._request("POST", f"/bot/game/{cid}/decline")
            print(f"Declined challenge {cid}", flush=True)

    # -- gameplay ---------------------------------------------------------------------

    def _my_move(self, board: Board, state: dict) -> str | None:
        """Return UCI move to play, or None if the game is over / not our turn."""
        moves_str = (state.get("moves") or "").strip()
        board = Board(fen=state.get("initialFen") or "startpos")
        if state.get("initialFen") in (None, "startpos"):
            board = Board()
        for uci in moves_str.split():
            board.push_uci(uci)
        if board.result() != "*":
            return None
        res = search(board, max_depth=self.cfg.depth, time_limit_ms=self.cfg.movetime_ms)
        return res.best_move.uci() if res.best_move else None

    def _play_game(self, game_id: str) -> None:
        print(f"Playing game {game_id}", flush=True)
        self.active_games.add(game_id)
        try:
            for event in self._stream_game(game_id):
                if event.get("type") != "gameFull" and "state" not in event \
                        and "moves" not in event.get("state", {}):
                    # gameFull carries full state; later events carry state.
                    state = event.get("state") or event
                else:
                    state = event.get("state") or event
                if state.get("status") not in (None, "started", "created"):
                    print(f"Game {game_id} finished: {state.get('status')}", flush=True)
                    break
                full = event if event.get("type") == "gameFull" else None
                game_state = full["state"] if full else state
                my_color = None
                if full:
                    my_color = "white" if full.get("white", {}).get("id") == self._my_id() else "black"
                board = Board()
                if full and full.get("initialFen") not in (None, "startpos"):
                    board = Board(fen=full["initialFen"])
                for uci in (game_state.get("moves") or "").split():
                    board.push_uci(uci)
                if board.result() != "*":
                    break
                turn_white = board.side_to_move == 0
                is_my_turn = (my_color == "white") == turn_white if my_color else False
                if full is None:
                    # Infer color from whose turn it is not possible without
                    # identity; gameFull always precedes, so this is a guard.
                    continue
                if not is_my_turn:
                    continue
                move = self._my_move(board, {**game_state,
                                              "initialFen": full.get("initialFen")})
                if move:
                    self._request("POST", f"/bot/game/{game_id}/move/{move}")
                    print(f"  {game_id}: played {move}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad game must not kill the bot
            print(f"Game {game_id} error: {exc}", file=sys.stderr, flush=True)
        finally:
            self.active_games.discard(game_id)

    def _my_id(self) -> str:
        return self._get_json("/account").get("id", "")

    # -- main loop ----------------------------------------------------------------------

    def run(self) -> None:
        me = self._my_id()
        print(f"Connected to Lichess as bot '{me}'. Waiting for challenges...", flush=True)
        print("Ctrl+C to stop. Maxxine plays with her own engine only.", flush=True)
        for event in self._stream_events():
            etype = event.get("type")
            if etype == "challenge":
                self._handle_challenge(event.get("challenge", {}))
            elif etype == "gameStart":
                game_id = event.get("game", {}).get("id")
                if game_id:
                    self._play_game(game_id)
            elif etype == "challengeCanceled":
                print("Challenge canceled", flush=True)


def main(argv=None) -> int:  # noqa: ANN001
    parser = argparse.ArgumentParser(description="Play chess online on Lichess as Maxxine (bot)")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--movetime", type=int, default=2000, help="ms per move")
    parser.add_argument("--no-auto-accept", action="store_true",
                        help="decline all challenges (smoke test)")
    args = parser.parse_args(argv)

    token = os.environ.get("LICHESS_BOT_TOKEN", "")
    if not token:
        print("ERROR: LICHESS_BOT_TOKEN is not set. Maxxine is NOT online.", file=sys.stderr)
        print("", file=sys.stderr)
        print("To play online on Lichess:", file=sys.stderr)
        print("  1. Create a Lichess account and upgrade it to a bot: https://lichess.org/bot", file=sys.stderr)
        print("  2. Create an OAuth token with bot:play scope: https://lichess.org/account/oauth/token", file=sys.stderr)
        print("  3. Run: LICHESS_BOT_TOKEN=<token> python -m chess.lichess_bot", file=sys.stderr)
        print("", file=sys.stderr)
        print("Chess.com has no equivalent open bot API for arbitrary engines;", file=sys.stderr)
        print("do not automate a human account there — that violates their terms.", file=sys.stderr)
        return 2

    cfg = BotConfig(token=token, depth=args.depth, movetime_ms=args.movetime,
                    auto_accept=not args.no_auto_accept)
    try:
        LichessBot(cfg).run()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
