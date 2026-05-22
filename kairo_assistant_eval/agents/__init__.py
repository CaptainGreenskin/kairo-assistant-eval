"""Agent runner adapters."""

from .base import AgentResult, AgentRunner, AgentTurn
from .claude_cli import ClaudeCliRunner
from .kairo_assistant import KairoAssistantRunner


def get_runner(name: str) -> AgentRunner:
    """Resolve an AgentRunner by name."""
    name = name.lower()
    if name == "kairo-assistant":
        return KairoAssistantRunner()
    if name == "claude-cli":
        return ClaudeCliRunner()
    raise ValueError(f"Unknown agent: {name}. Known: kairo-assistant, claude-cli")


__all__ = [
    "AgentResult",
    "AgentRunner",
    "AgentTurn",
    "ClaudeCliRunner",
    "KairoAssistantRunner",
    "get_runner",
]
