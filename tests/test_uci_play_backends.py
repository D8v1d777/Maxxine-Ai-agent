"""Tests for the UCI interface, the playable game, and backend honesty."""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess.board import WHITE, Board  # noqa: E402
from chess.play import play  # noqa: E402
from chess.uci import UCIEngine  # noqa: E402
from maxxine import AgentConfig, Framework, MaxxineAgent  # noqa: E402


def run_uci(script: str) -> str:
    out = io.StringIO()
    UCIEngine().serve(stdin=io.StringIO(script), stdout=out)
    return out.getvalue()


def test_uci_handshake_and_mate_in_one():
    output = run_uci(
        "uci\n"
        "isready\n"
        "position fen r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4\n"
        "go depth 3\n"
        "quit\n"
    )
    assert "id name Maxxine" in output
    assert "uciok" in output
    assert "readyok" in output
    assert "bestmove h5f7" in output


def test_uci_startpos_moves():
    output = run_uci(
        "position startpos moves e2e4 e7e5\n"
        "go depth 2\n"
        "quit\n"
    )
    assert "bestmove" in output


def test_play_scripted_game_resigns():
    # Human (White) plays e4, Maxxine replies, human resigns.
    human = io.StringIO("e4\nresign\n")
    out = io.StringIO()
    result = play(color=WHITE, depth=2, movetime_ms=500, stdin=human, stdout=out)
    text = out.getvalue()
    assert "Maxxine plays" in text
    assert result == "0-1"  # White resigned


def test_play_accepts_san_and_hint():
    human = io.StringIO("hint\ne4\nquit\n")
    out = io.StringIO()
    play(color=WHITE, depth=2, movetime_ms=500, stdin=human, stdout=out)
    text = out.getvalue()
    assert "Hint:" in text
    assert "Maxxine plays" in text


def test_chess_agent_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from chess.agent import ChessMaxxineAgent

    agent = ChessMaxxineAgent(max_depth=2)
    result = agent.run(Board().fen())
    assert result.success
    assert result.output in {m.uci() for m in Board().generate_legal_moves()}


def test_llm_backend_fails_loudly_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = MaxxineAgent(framework=Framework.LANGCHAIN, config=AgentConfig())
    result = agent.run("What is the capital of France?")
    # The old code returned fake "Simulated response" text with success=True.
    assert not result.success
    assert "OPENAI_API_KEY" in (result.error or "")


def test_llm_simulation_is_opt_in_and_labelled(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = MaxxineAgent(
        framework=Framework.LANGCHAIN,
        config=AgentConfig(allow_simulation=True),
    )
    result = agent.run("hello")
    assert result.success
    assert result.metadata.get("simulated") is True
    assert "SIMULATED" in result.output
