"""
Backend implementations for Maxxine agents.
Each backend wraps a specific framework's agent API.

Honesty rule (changed from the original): a backend that cannot actually
run — missing API key, missing package, framework error — raises instead
of returning a fake "[framework] Simulated response". Silent simulation
made every example look successful while doing nothing. Callers
(MaxxineAgent.run) convert the exception into AgentResult(success=False).
Set AgentConfig.allow_simulation=True only for demos that explicitly want
the placeholder text, and the result metadata will say simulated=True.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .config import AgentConfig


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot run for real (no key / no package / error)."""


class _Simulated(Exception):
    """Internal control-flow for explicit demo simulation."""

    def __init__(self, framework: str, prompt: str) -> None:
        self.framework = framework
        self.prompt = prompt


def _simulated_response(framework: str, prompt: str) -> str:
    return (
        f"[{framework}] SIMULATED (allow_simulation=True) for: {prompt}\n"
        "This is not a real model call. Configure your API key for live calls."
    )


class BaseBackend(ABC):
    """Abstract base for agent backends."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    @abstractmethod
    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        """Run the agent and return (output, iterations, metadata)."""

    def _require_key(self, env_var: str, framework: str, kwargs: dict[str, Any]) -> str:
        import os

        key = kwargs.get("api_key") or os.environ.get(env_var)
        if not key:
            raise BackendUnavailable(
                f"{framework} backend needs {env_var} (or pass api_key=...). "
                f"Copy config/.env.example to .env and set it, or use the "
                f"chess engine which needs no key: python -m chess.play"
            )
        return key

    def _maybe_simulate(self, framework: str, env_var: str, prompt: str, kwargs: dict[str, Any]) -> None:
        """Opt-in demo path: labelled placeholder text, only when explicitly enabled."""
        import os

        if self.config.allow_simulation and not os.environ.get(env_var) and not kwargs.get("api_key"):
            raise _Simulated(framework, prompt)

    def _import_or_raise(self, module: str, framework: str):
        try:
            return __import__(module)
        except ImportError as exc:
            raise BackendUnavailable(
                f"{framework} backend needs the '{module}' package. "
                f"Install the optional extra: pip install 'maxxine[{framework}]'"
            ) from exc


class LangChainBackend(BaseBackend):
    """LangChain agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("langchain", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "langchain", kwargs)
        lc_agents = self._import_or_raise("langchain.agents", "langchain")
        lc_openai = self._import_or_raise("langchain_openai", "langchain")
        try:
            llm = lc_openai.ChatOpenAI(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            agent = lc_agents.create_agent(llm=llm)
            result = agent.invoke(prompt)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"langchain backend failed: {exc}") from exc
        return str(result), 1, {"framework": "langchain", "simulated": False}


class LangGraphBackend(BaseBackend):
    """LangGraph backend: a real graph that echoes through one node.

    Kept honest and minimal: it demonstrates graph wiring only and says so
    in metadata. It does not pretend to call an LLM.
    """

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        lg = self._import_or_raise("langgraph.graph", "langgraph")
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

        graph = lg.StateGraph(AgentState)
        graph.add_node("process", node)
        graph.set_entry_point("process")
        graph.add_edge("process", lg.END)
        app = graph.compile()
        result = app.invoke({"input": prompt, "output": "", "iterations": 0})
        return result["output"], result["iterations"], {
            "framework": "langgraph",
            "simulated": False,
            "note": "graph plumbing demo only; no LLM call",
        }


class CrewAIBackend(BaseBackend):
    """CrewAI multi-agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("crewai", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "crewai", kwargs)
        crewai = self._import_or_raise("crewai", "crewai")
        try:
            llm = crewai.LLM(model=self.config.model, temperature=self.config.temperature)
            agent = crewai.Agent(
                role="Assistant",
                goal="Answer user questions accurately",
                backstory="A helpful AI assistant",
                llm=llm,
                verbose=False,
            )
            task = crewai.Task(
                description=prompt,
                expected_output="A clear and accurate answer",
                agent=agent,
            )
            crew = crewai.Crew(
                agents=[agent], tasks=[task],
                process=crewai.Process.sequential, verbose=False,
            )
            result = crew.kickoff()
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"crewai backend failed: {exc}") from exc
        return str(result), 1, {"framework": "crewai", "simulated": False}


class PydanticAIBackend(BaseBackend):
    """Pydantic AI agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("pydantic_ai", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "pydantic_ai", kwargs)
        pai = self._import_or_raise("pydantic_ai", "pydantic_ai")
        try:
            agent = pai.Agent(
                model=self.config.model,
                system_prompt=self.config.system_prompt or "You are a helpful assistant.",
            )
            result = agent.run_sync(prompt)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"pydantic_ai backend failed: {exc}") from exc
        return str(result.data), 1, {"framework": "pydantic_ai", "simulated": False}


class DSPyBackend(BaseBackend):
    """DSPy agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("dspy", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "dspy", kwargs)
        dspy = self._import_or_raise("dspy", "dspy")
        try:
            class Answer(dspy.Signature):
                question: str = dspy.InputField()
                answer: str = dspy.OutputField()

            lm = dspy.LM(model=self.config.model, temperature=self.config.temperature)
            dspy.settings.configure(lm=lm)
            result = dspy.Predict(Answer)(question=prompt)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"dspy backend failed: {exc}") from exc
        return result.answer, 1, {"framework": "dspy", "simulated": False}


class SemanticKernelBackend(BaseBackend):
    """Semantic Kernel agent backend (Azure OpenAI)."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("semantic_kernel", "AZURE_OPENAI_API_KEY", prompt, kwargs)
        self._require_key("AZURE_OPENAI_API_KEY", "semantic_kernel", kwargs)
        sk = self._import_or_raise("semantic_kernel", "semantic_kernel")
        try:
            from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
            from semantic_kernel.functions import KernelArguments

            import os
            kernel = sk.Kernel()
            service = AzureChatCompletion(
                deployment_name=self.config.model,
                api_key=kwargs.get("api_key", os.environ.get("AZURE_OPENAI_API_KEY", "")),
                endpoint=kwargs.get("endpoint", os.environ.get("AZURE_OPENAI_ENDPOINT", "")),
            )
            kernel.add_service(service)
            arguments = KernelArguments(input=prompt)
            result = kernel.run(prompt_template="{{$input}}", arguments=arguments)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"semantic_kernel backend failed: {exc}") from exc
        return str(result), 1, {"framework": "semantic_kernel", "simulated": False}


class AgnoBackend(BaseBackend):
    """Agno (formerly Phidata) agent backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("agno", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "agno", kwargs)
        agno = self._import_or_raise("agno", "agno")
        models = self._import_or_raise("agno.models.openai", "agno")
        try:
            agent = agno.Agent(
                model=models.OpenAIChat(id=self.config.model),
                system_prompt=self.config.system_prompt or "You are a helpful assistant.",
            )
            response = agent.run(prompt)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"agno backend failed: {exc}") from exc
        output = str(response.content if hasattr(response, "content") else response)
        return output, 1, {"framework": "agno", "simulated": False}


class OpenAIAgentsBackend(BaseBackend):
    """OpenAI Agents SDK backend."""

    def run(self, prompt: str, **kwargs: Any) -> tuple[str, int, dict[str, Any]]:
        kwargs["_prompt"] = prompt
        self._maybe_simulate("openai_agents", "OPENAI_API_KEY", prompt, kwargs)
        self._require_key("OPENAI_API_KEY", "openai_agents", kwargs)
        agents_mod = self._import_or_raise("agents", "openai_agents")
        try:
            import asyncio

            agent = agents_mod.Agent(
                name="Assistant",
                instructions=self.config.system_prompt or "You are a helpful assistant.",
                model=self.config.model,
            )
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            result = loop.run_until_complete(agents_mod.Runner.run(agent, prompt))
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BackendUnavailable(f"openai_agents backend failed: {exc}") from exc
        return str(result.final_output), 1, {"framework": "openai_agents", "simulated": False}
