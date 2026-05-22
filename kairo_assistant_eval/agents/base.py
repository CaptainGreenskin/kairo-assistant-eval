"""
kairo_assistant_eval.agents.base — AgentRunner interface.

An agent adapter takes a task (prompt + optional follow-up turns) and returns the full
transcript including tool calls so the scorer can grade both content and trajectory.

The interface is intentionally simpler than kairo-code-eval's: there is no repo to clone,
no patch to capture. The eval signal is the conversation text + observed tool calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class AgentTurn:
    """One turn in the transcript."""

    role: str  # "user" | "assistant" | "tool"
    content: str
    tool_name: Optional[str] = None  # populated when role == "tool"


@dataclass
class AgentResult:
    """What every AgentRunner.run returns."""

    task_id: str
    status: str  # "completed" | "timeout" | "error"
    transcript: List[AgentTurn]
    tool_calls: List[str] = field(default_factory=list)  # ordered tool names invoked
    elapsed_seconds: float = 0.0
    tokens_used: int = 0
    error_message: str = ""

    @property
    def final_assistant_text(self) -> str:
        """The final assistant response (last assistant turn), or empty string."""
        for turn in reversed(self.transcript):
            if turn.role == "assistant":
                return turn.content
        return ""

    def transcript_as_text(self) -> str:
        """Render the transcript as a flat block for the judge prompt."""
        out = []
        for t in self.transcript:
            if t.role == "tool":
                out.append(f"[TOOL: {t.tool_name}] {t.content}")
            else:
                out.append(f"[{t.role.upper()}] {t.content}")
        return "\n\n".join(out)


class AgentRunner(ABC):
    """Run a single task end-to-end against the agent under test."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(
        self,
        task_id: str,
        prompt: str,
        follow_up_turns: Optional[List[str]] = None,
        model: Optional[str] = None,
        timeout: int = 120,
        extra_env: Optional[dict] = None,
    ) -> AgentResult: ...
