"""Command-line interface for Maxxine."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from maxxine import MaxxineAgent, AgentConfig, Framework


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for the maxxine CLI."""
    parser = argparse.ArgumentParser(
        description="Maxxine - Independent AI Agent Framework"
    )
    parser.add_argument(
        "prompt",
        help="The prompt to send to the agent",
    )
    parser.add_argument(
        "--framework",
        "-f",
        choices=[f.value for f in Framework],
        default="langchain",
        help="Agent framework to use (default: langchain)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="gpt-4o-mini",
        help="Model to use (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0.7,
        help="Temperature for sampling (default: 0.7)",
    )

    args = parser.parse_args(argv)

    config = AgentConfig(
        model=args.model,
        temperature=args.temperature,
    )

    try:
        agent = MaxxineAgent(framework=args.framework, config=config)
        result = agent.run(args.prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if result.success:
        print(result.output)
        return 0
    else:
        print(f"Error: {result.error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
