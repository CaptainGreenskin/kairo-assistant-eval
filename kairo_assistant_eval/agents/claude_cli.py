"""
claude-cli baseline adapter.

Uses Anthropic's Claude Code CLI in non-interactive `-p` mode. Useful as a reference floor
for kairo-assistant scores so we can answer "is kairo-assistant catching up to Claude
Code's quality on the same tasks?"

Multi-turn intentionally stubbed (Claude Code's session resume requires a session id we
don't thread through here).
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from typing import List, Optional

from .base import AgentResult, AgentRunner, AgentTurn

_TOOL_LOG_RE = re.compile(r"^[●⏺]\s*([\w_-]+)\(", re.MULTILINE)


class ClaudeCliRunner(AgentRunner):
    @property
    def name(self) -> str:
        return "claude-cli"

    def run(
        self,
        task_id: str,
        prompt: str,
        follow_up_turns: Optional[List[str]] = None,
        model: Optional[str] = None,
        timeout: int = 120,
        extra_env: Optional[dict] = None,
    ) -> AgentResult:
        binary = os.environ.get("CLAUDE_CLI_BIN", "claude")
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)

        if follow_up_turns:
            return AgentResult(
                task_id=task_id,
                status="error",
                transcript=[AgentTurn(role="user", content=prompt)],
                error_message="Multi-turn not implemented for claude-cli runner",
            )

        start = time.monotonic()
        cmd = [binary, "-p", prompt]
        if model:
            cmd.extend(["--model", model])
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout, env=env
            )
        except FileNotFoundError:
            return AgentResult(
                task_id=task_id,
                status="error",
                transcript=[AgentTurn(role="user", content=prompt)],
                error_message=f"claude CLI '{binary}' not found",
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
        transcript = [
            AgentTurn(role="user", content=prompt),
            AgentTurn(role="assistant", content=stdout.strip()),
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
