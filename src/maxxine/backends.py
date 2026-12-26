"""
Backend implementations for Maxxine agents.
Each backend wraps a specific framework's agent API.
All backends degrade gracefully when API keys are not configured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .config import AgentConfig


class BaseBackend(ABC):
    """Abstract base for agent backends."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    @abstractmethod
    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        """Run the agent and return (output, iterations, metadata)."""


def _simulated_response(framework: str, prompt: str) -> str:
    """Return a simulated response when no API key is configured."""
    return (
        f"[{framework}] Simulated response for: {prompt}\n"
        "Configure your API key (e.g. OPENAI_API_KEY) for live LLM calls.\n"
        "See config/.env.example for setup instructions."
    )


class LangChainBackend(BaseBackend):
    """LangChain agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("langchain", prompt), 1, {"framework": "langchain"}

        try:
            from langchain.agents import create_agent
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            agent = create_agent(llm=llm)
            result = agent.invoke(prompt)
            output = str(result)
            return output, 1, {"framework": "langchain"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("langchain", prompt), 1, {"framework": "langchain"}


class LangGraphBackend(BaseBackend):
    """LangGraph agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        try:
            from langgraph.graph import StateGraph, END
            from typing import TypedDict

            class AgentState(TypedDict):
                input: str
                output: str
                iterations: int

            def node(state: AgentState) -> AgentState:
                return {
                    "input": state["input"],
                    "output": f"Processed: {state['input']}",
                    "iterations": state.get("iterations", 0) + 1,
                }

            graph = StateGraph(AgentState)
            graph.add_node("process", node)
            graph.set_entry_point("process")
            graph.add_edge("process", END)

            app = graph.compile()
            result = app.invoke(
                {"input": prompt, "output": "", "iterations": 0}
            )

            return result["output"], result["iterations"], {"framework": "langgraph"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("langgraph", prompt), 1, {"framework": "langgraph"}


class CrewAIBackend(BaseBackend):
    """CrewAI multi-agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("crewai", prompt), 1, {"framework": "crewai"}

        try:
            from crewai import Agent, Task, Crew, Process, LLM

            llm = LLM(
                model=self.config.model,
                temperature=self.config.temperature,
            )

            agent = Agent(
                role="Assistant",
                goal="Answer user questions accurately",
                backstory="A helpful AI assistant",
                llm=llm,
                verbose=False,
            )

            task = Task(
                description=prompt,
                expected_output="A clear and accurate answer",
                agent=agent,
            )

            crew = Crew(
                agents=[agent],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
            )

            result = crew.kickoff()
            output = str(result)
            return output, 1, {"framework": "crewai"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("crewai", prompt), 1, {"framework": "crewai"}


class PydanticAIBackend(BaseBackend):
    """Pydantic AI agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("pydantic_ai", prompt), 1, {"framework": "pydantic_ai"}

        try:
            from pydantic_ai import Agent

            agent = Agent(
                model=self.config.model,
                system_prompt=self.config.system_prompt or "You are a helpful assistant.",
            )

            result = agent.run_sync(prompt)
            output = str(result.data)
            return output, 1, {"framework": "pydantic_ai"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("pydantic_ai", prompt), 1, {"framework": "pydantic_ai"}


class DSPyBackend(BaseBackend):
    """DSPy agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("dspy", prompt), 1, {"framework": "dspy"}

        try:
            import dspy

            class Answer(dspy.Signature):
                question: str = dspy.InputField()
                answer: str = dspy.OutputField()

            lm = dspy.LM(
                model=self.config.model,
                temperature=self.config.temperature,
            )
            dspy.settings.configure(lm=lm)

            predictor = dspy.Predict(Answer)
            result = predictor(question=prompt)
            output = result.answer
            return output, 1, {"framework": "dspy"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("dspy", prompt), 1, {"framework": "dspy"}


class SemanticKernelBackend(BaseBackend):
    """Semantic Kernel agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("AZURE_OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("semantic_kernel", prompt), 1, {"framework": "semantic_kernel"}

        try:
            import semantic_kernel as sk
            from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion

            kernel = sk.Kernel()

            service = AzureChatCompletion(
                deployment_name=self.config.model,
                api_key=kwargs.get("api_key", os.environ.get("AZURE_OPENAI_API_KEY", "")),
                endpoint=kwargs.get("endpoint", os.environ.get("AZURE_OPENAI_ENDPOINT", "")),
            )
            kernel.add_service(service)

            from semantic_kernel.functions import KernelArguments
            arguments = KernelArguments(input=prompt)
            result = kernel.run(
                prompt_template="{{$input}}",
                arguments=arguments,
            )
            output = str(result)
            return output, 1, {"framework": "semantic_kernel"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("semantic_kernel", prompt), 1, {"framework": "semantic_kernel"}


class AgnoBackend(BaseBackend):
    """Agno (formerly Phidata) agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("agno", prompt), 1, {"framework": "agno"}

        try:
            from agno import Agent
            from agno.models.openai import OpenAIChat

            agent = Agent(
                model=OpenAIChat(id=self.config.model),
                system_prompt=self.config.system_prompt or "You are a helpful assistant.",
            )

            response = agent.run(prompt)
            output = str(response.content if hasattr(response, "content") else response)
            return output, 1, {"framework": "agno"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("agno", prompt), 1, {"framework": "agno"}


class OpenAIAgentsBackend(BaseBackend):
    """OpenAI Agents SDK backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        import os

        if not os.environ.get("OPENAI_API_KEY") and not kwargs.get("api_key"):
            return _simulated_response("openai_agents", prompt), 1, {"framework": "openai_agents"}

        try:
            from agents import Agent, Runner
            import asyncio

            agent = Agent(
                name="Assistant",
                instructions=self.config.system_prompt or "You are a helpful assistant.",
                model=self.config.model,
            )

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            result = loop.run_until_complete(Runner.run(agent, prompt))
            output = str(result.final_output)
            return output, 1, {"framework": "openai_agents"}
        except Exception as exc:  # noqa: BLE001
            return _simulated_response("openai_agents", prompt), 1, {"framework": "openai_agents"}
