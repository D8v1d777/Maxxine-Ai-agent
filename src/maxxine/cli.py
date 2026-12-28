"""Command-line interface for Maxxine.

Usage:
    maxxine play [--color white|black] [--depth N]     play chess vs Maxxine
    maxxine uci                                         speak UCI (for GUIs)
    maxxine llm "<prompt>" [-f FRAMEWORK] [-m MODEL]   LLM backend call
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional


def _cmd_play(args) -> int:
    from chess.play import play, START_FEN
    from chess.board import WHITE, BLACK

    color = WHITE if args.color == "white" else BLACK
    result = play(color=color, depth=args.depth,
                  movetime_ms=args.movetime, fen=args.fen)
    print(f"Result: {result}")
    return 0


def _cmd_uci(args) -> int:
    from chess.uci import UCIEngine

    UCIEngine(default_depth=args.depth).serve()
    return 0


def _cmd_lichess_bot(args) -> int:
    from chess.lichess_bot import main as lichess_main

    return lichess_main(["--depth", str(args.depth), "--movetime", str(args.movetime)])


def _cmd_llm(args) -> int:
    from maxxine import MaxxineAgent, AgentConfig

    config = AgentConfig(model=args.model, temperature=args.temperature,
                         allow_simulation=args.simulate)
    try:
        agent = MaxxineAgent(framework=args.framework, config=config)
        result = agent.run(args.prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if result.success:
        if result.metadata.get("simulated"):
            print("[simulated — no API key configured]", file=sys.stderr)
        print(result.output)
        return 0
    print(f"Error: {result.error}", file=sys.stderr)
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for the maxxine CLI."""
    from maxxine import Framework

    parser = argparse.ArgumentParser(
        prog="maxxine",
        description="Maxxine — an agentic chess player: embedded neural brain + search engine. Plays locally (play/uci) and online on Lichess (lichess-bot).",
    )
    sub = parser.add_subparsers(dest="command")

    p_play = sub.add_parser("play", help="play chess against Maxxine in the terminal")
    p_play.add_argument("--color", choices=["white", "black"], default="white")
    p_play.add_argument("--depth", type=int, default=4)
    p_play.add_argument("--movetime", type=int, default=2000)
    p_play.add_argument("--fen", default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    p_play.set_defaults(func=_cmd_play)

    p_uci = sub.add_parser("uci", help="run as a UCI chess engine (for GUIs / Lichess-bot)")
    p_uci.add_argument("--depth", type=int, default=4)
    p_uci.set_defaults(func=_cmd_uci)

    p_bot = sub.add_parser("lichess-bot", help="play online on Lichess as a bot (needs LICHESS_BOT_TOKEN)")
    p_bot.add_argument("--depth", type=int, default=4)
    p_bot.add_argument("--movetime", type=int, default=2000)
    p_bot.set_defaults(func=_cmd_lichess_bot)

    p_llm = sub.add_parser("llm", help="ask an LLM backend (needs an API key)")
    p_llm.add_argument("prompt", help="The prompt to send to the agent")
    p_llm.add_argument("--framework", "-f",
                       choices=[f.value for f in Framework], default="langchain")
    p_llm.add_argument("--model", "-m", default="gpt-4o-mini")
    p_llm.add_argument("--temperature", "-t", type=float, default=0.7)
    p_llm.add_argument("--simulate", action="store_true",
                       help="allow placeholder text instead of failing without a key")
    p_llm.set_defaults(func=_cmd_llm)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
