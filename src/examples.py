"""
Example agents demonstrating each framework backend.
Run individually or import into your own scripts.
"""

from maxxine import MaxxineAgent, AgentConfig, Framework


def example_langchain() -> None:
    """Example using LangChain."""
    agent = MaxxineAgent(
        framework=Framework.LANGCHAIN,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("What is the capital of France?")
    print(f"[{result.framework}] {result.output}")


def example_langgraph() -> None:
    """Example using LangGraph."""
    agent = MaxxineAgent(
        framework=Framework.LANGGRAPH,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("Process this request")
    print(f"[{result.framework}] {result.output}")


def example_crewai() -> None:
    """Example using CrewAI."""
    agent = MaxxineAgent(
        framework=Framework.CREWAI,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("Research the latest AI trends")
    print(f"[{result.framework}] {result.output}")


def example_pydantic_ai() -> None:
    """Example using Pydantic AI."""
    agent = MaxxineAgent(
        framework=Framework.PYDANTIC_AI,
        config=AgentConfig(
            model="gpt-4o-mini",
            temperature=0.7,
            system_prompt="You are a precise coding assistant.",
        ),
    )
    result = agent.run("Write a Python function to fibonacci")
    print(f"[{result.framework}] {result.output}")


def example_dspy() -> None:
    """Example using DSPy."""
    agent = MaxxineAgent(
        framework=Framework.DSPY,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("What is 2 + 2?")
    print(f"[{result.framework}] {result.output}")


def example_semantic_kernel() -> None:
    """Example using Semantic Kernel."""
    agent = MaxxineAgent(
        framework=Framework.SEMANTIC_KERNEL,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("Hello, how are you?")
    print(f"[{result.framework}] {result.output}")


def example_agno() -> None:
    """Example using Agno."""
    agent = MaxxineAgent(
        framework=Framework.AGNO,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("Tell me a joke")
    print(f"[{result.framework}] {result.output}")


def example_openai_agents() -> None:
    """Example using OpenAI Agents SDK."""
    agent = MaxxineAgent(
        framework=Framework.OPENAI_AGENTS,
        config=AgentConfig(model="gpt-4o-mini", temperature=0.7),
    )
    result = agent.run("What is the weather like?")
    print(f"[{result.framework}] {result.output}")


if __name__ == "__main__":
    import sys

    examples = {
        "langchain": example_langchain,
        "langgraph": example_langgraph,
        "crewai": example_crewai,
        "pydantic_ai": example_pydantic_ai,
        "dspy": example_dspy,
        "semantic_kernel": example_semantic_kernel,
        "agno": example_agno,
        "openai_agents": example_openai_agents,
    }

    if len(sys.argv) > 1:
        name = sys.argv[1].lower()
        if name in examples:
            examples[name]()
        else:
            print(f"Unknown example: {name}")
            print(f"Available: {', '.join(examples)}")
    else:
        print("Maxxine Agent Examples")
        print("=" * 40)
        print(f"Usage: python {sys.argv[0]} <framework>")
        print(f"Available: {', '.join(examples)}")
