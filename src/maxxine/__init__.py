"""
Maxxine - Independent AI Agent Framework
========================================

Base framework for building AI agents from scratch quickly.
Completely separate from the KEN project.

Provides a unified Agent interface that wraps multiple
framework backends (LangChain, LangGraph, CrewAI, Pydantic AI,
DSPy, Semantic Kernel, Agno, OpenAI Agents).

Usage:
    from maxxine import MaxxineAgent, AgentConfig
    
    agent = MaxxineAgent(
        framework="langchain",
        config=AgentConfig(model="gpt-4", temperature=0.7)
    )
    result = agent.run("What is the capital of France?")
"""

from __future__ import annotations

from typing import Any, Optional
from enum import Enum

from .backends import (
    BackendUnavailable,
    _Simulated,
    _simulated_response,
    LangChainBackend,
    LangGraphBackend,
    CrewAIBackend,
    PydanticAIBackend,
    DSPyBackend,
    SemanticKernelBackend,
    AgnoBackend,
    OpenAIAgentsBackend,
)
from .config import AgentConfig, AgentResult


class Framework(Enum):
    """Supported agent frameworks."""
    LANGCHAIN = "langchain"
    LANGGRAPH = "langgraph"
    CREWAI = "crewai"
    PYDANTIC_AI = "pydantic_ai"
    DSPY = "dspy"
    SEMANTIC_KERNEL = "semantic_kernel"
    AGNO = "agno"
    OPENAI_AGENTS = "openai_agents"


class MaxxineAgent:
    """
    Unified agent interface that works across multiple frameworks.
    
    Parameters
    ----------
    framework : Framework | str
        The agent framework to use.
    config : AgentConfig | None
        Agent configuration. Uses defaults if not provided.
    """
    
    def __init__(
        self,
        framework: Framework | str,
        config: AgentConfig | None = None,
    ) -> None:
        if isinstance(framework, str):
            try:
                framework = Framework(framework.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown framework: {framework}. "
                    f"Supported: {[f.value for f in Framework]}"
                )
        
        self.framework = framework
        self.config = config or AgentConfig()
        self._backend = self._create_backend(framework)
    
    def _create_backend(self, framework: Framework) -> Any:
        """Create the appropriate backend agent for the framework."""
        backends = {
            Framework.LANGCHAIN: LangChainBackend,
            Framework.LANGGRAPH: LangGraphBackend,
            Framework.CREWAI: CrewAIBackend,
            Framework.PYDANTIC_AI: PydanticAIBackend,
            Framework.DSPY: DSPyBackend,
            Framework.SEMANTIC_KERNEL: SemanticKernelBackend,
            Framework.AGNO: AgnoBackend,
            Framework.OPENAI_AGENTS: OpenAIAgentsBackend,
        }
        backend_class = backends.get(framework)
        if backend_class is None:
            raise ValueError(f"No backend implemented for {framework.value}")
        return backend_class(self.config)
    
    def run(self, prompt: str, **kwargs: Any) -> AgentResult:
        """
        Run the agent on a prompt.
        
        Parameters
        ----------
        prompt : str
            The user prompt / task for the agent.
        **kwargs
            Additional runtime parameters passed to the backend.
        
        Returns
        -------
        AgentResult
            The result of running the agent.
        """
        try:
            output, iterations, metadata = self._backend.run(prompt, **kwargs)
            return AgentResult(
                success=True,
                output=output,
                framework=self.framework.value,
                model=self.config.model,
                iterations=iterations,
                metadata=metadata,
            )
        except _Simulated as sim:
            return AgentResult(
                success=True,
                output=_simulated_response(sim.framework, sim.prompt),
                framework=self.framework.value,
                model=self.config.model,
                iterations=0,
                metadata={"framework": sim.framework, "simulated": True},
            )
        except Exception as exc:  # noqa: BLE001
            return AgentResult(
                success=False,
                output="",
                framework=self.framework.value,
                model=self.config.model,
                error=str(exc),
            )
    
    def __repr__(self) -> str:
        return f"MaxxineAgent(framework={self.framework.value!r}, model={self.config.model!r})"


__all__ = [
    "Framework",
    "AgentConfig",
    "AgentResult",
    "MaxxineAgent",
    "BackendUnavailable",
]
