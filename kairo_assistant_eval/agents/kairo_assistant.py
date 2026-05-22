"""
kairo-assistant agent adapter.

Spawns the kairo-assistant CLI in non-interactive mode and parses the structured output.
We expect the CLI to support a `--print` mode (one prompt → one final response) and a JSON
trace export. Until that lands the runner falls back to capturing stdout as the assistant
text and infers tool calls from a `[tool: X]` log convention.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from .base import AgentResult, AgentRunner, AgentTurn

_TOOL_LOG_RE = re.compile(r"^\[tool:\s*([\w_-]+)\]", re.IGNORECASE | re.MULTILINE)


class KairoAssistantRunner(AgentRunner):
    """Calls kairo-assistant CLI in print mode."""

    @property
    def name(self) -> str:
        return "kairo-assistant"

    def run(
        self,
        task_id: str,
        prompt: str,
        follow_up_turns: Optional[List[str]] = None,
        model: Optional[str] = None,
        timeout: int = 120,
        extra_env: Optional[dict] = None,
    ) -> AgentResult:
        binary = os.environ.get("KAIRO_ASSISTANT_BIN", "kairo-assistant")
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        if model:
            env.setdefault("KAIRO_MODEL", model)

        # MVP: single-shot only. Multi-turn lands when CLI supports --session-id resume.
        if follow_up_turns:
            return AgentResult(
                task_id=task_id,
                status="error",
                transcript=[AgentTurn(role="user", content=prompt)],
                error_message=(
                    "Multi-turn not yet supported by KairoAssistantRunner — "
                    "CLI needs --session-id resume flag first"
                ),
            )

        start = time.monotonic()
        try:
            proc = subprocess.run(
                [binary, "--print", prompt],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except FileNotFoundError:
            return AgentResult(
                task_id=task_id,
                status="error",
                transcript=[AgentTurn(role="user", content=prompt)],
                error_message=(
                    f"kairo-assistant binary '{binary}' not found. "
                    "Set KAIRO_ASSISTANT_BIN or add to PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return AgentResult(
                task_id=task_id,
                status="timeout",
                transcript=[AgentTurn(role="user", content=prompt)],
                elapsed_seconds=time.monotonic() - start,
            )
        elapsed = time.monotonic() - start

        if proc.returncode != 0:
            return AgentResult(
                task_id=task_id,
                status="error",
                transcript=[AgentTurn(role="user", content=prompt)],
                elapsed_seconds=elapsed,
                error_message=(proc.stderr or proc.stdout or "non-zero exit").strip()[:2000],
            )

        stdout = proc.stdout or ""
        tool_calls = _TOOL_LOG_RE.findall(stdout)
        # The final assistant reply: everything after the last [tool: ...] block, or full
        # stdout if no tool lines.
        if tool_calls:
            parts = re.split(r"^\[tool:.*?\].*?(?=\n[A-Z]|\Z)", stdout, flags=re.MULTILINE | re.DOTALL)
            final_text = (parts[-1] if parts else stdout).strip()
        else:
            final_text = stdout.strip()

        transcript = [
            AgentTurn(role="user", content=prompt),
            AgentTurn(role="assistant", content=final_text),
        ]
        for tc in tool_calls:
            transcript.append(AgentTurn(role="tool", content="", tool_name=tc))

        return AgentResult(
            task_id=task_id,
            status="completed",
            transcript=transcript,
            tool_calls=tool_calls,
            elapsed_seconds=elapsed,
        )
