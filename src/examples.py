"""LLM backend examples (optional). Chess needs none of this — try:

    maxxine play
    python -m chess.play

For live LLM calls install an extra and set a key, e.g.:
    pip install -e ".[pydantic-ai]"
    set OPENAI_API_KEY=...        (Windows)  /  export OPENAI_API_KEY=... (Linux/macOS)
    python src/examples.py pydantic_ai

Without a key these now FAIL LOUDLY instead of printing fake simulated
text. Add --simulate to the CLI (`maxxine llm ... --simulate`) only for
labelled demos.
"""

from maxxine import MaxxineAgent, AgentConfig, Framework


def run_example(framework: Framework, prompt: str) -> None:
    agent = MaxxineAgent(
        framework=framework,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run(prompt)
    if result.success:
        print(f"[{result.framework}] {result.output}")
    else:
        print(f"[{result.framework}] FAILED: {result.error}")


EXAMPLES = {
    "langchain": (Framework.LANGCHAIN, "What is the capital of France?"),
    "langgraph": (Framework.LANGGRAPH, "Process this request"),
    "crewai": (Framework.CREWAI, "Research the latest AI trends"),
    "pydantic_ai": (Framework.PYDANTIC_AI, "Write a Python function to fibonacci"),
    "dspy": (Framework.DSPY, "What is 2 + 2?"),
    "semantic_kernel": (Framework.SEMANTIC_KERNEL, "Hello, how are you?"),
    "agno": (Framework.AGNO, "Tell me a joke"),
    "openai_agents": (Framework.OPENAI_AGENTS, "What is the weather like?"),
}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        name = sys.argv[1].lower()
        if name in EXAMPLES:
            framework, prompt = EXAMPLES[name]
            run_example(framework, prompt)
        else:
            print(f"Unknown example: {name}")
            print(f"Available: {', '.join(EXAMPLES)}")
    else:
        print("Maxxine LLM backend examples (chess: use `maxxine play`)")
        print("=" * 60)
        print(f"Usage: python {sys.argv[0]} <framework>")
        print(f"Available: {', '.join(EXAMPLES)}")
