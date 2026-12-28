"""
Configuration types for Maxxine agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class AgentConfig:
    """Configuration for a Maxxine agent."""
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    max_iterations: int = 10
    timeout_seconds: float = 60.0
    system_prompt: Optional[str] = None
    extra_params: dict[str, Any] = field(default_factory=dict)
    # Opt-in demo placeholder text when no API key is configured.
    # Default False: backends must fail loudly instead of faking success.
    allow_simulation: bool = False


@dataclass
class AgentResult:
    """Result from running an agent."""
    success: bool
    output: str
    framework: str
    model: str
    iterations: int = 0
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = ["AgentConfig", "AgentResult"]
