"""
kairo-assistant agent adapter.

Calls the kairo-assistant CLI's `--print` mode (added in the CLI's
feature/cli-print-and-session branch). Output contract from the CLI:

    [tool: NAME]
    [tool: NAME2]
    ...
    <blank line>
    <final assistant response text>

We parse `[tool: ...]` markers from stdout for the trajectory check and treat
everything after the last `[tool: ...]` line as the final response. Multi-turn
is supported by feeding the same `--session-id` across subprocess calls; the
CLI persists conversation messages under `<dataDir>/sessions/<id>.jsonl` and
the framework's MemoryStore brings the prior context into the next call.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
import uuid
from typing import List, Optional

from .base import AgentResult, AgentRunner, AgentTurn

_TOOL_LOG_RE = re.compile(r"^\[tool:\s*([\w_.-]+)\]\s*$", re.MULTILINE)


class KairoAssistantRunner(AgentRunner):
    """Calls the kairo-assistant CLI in --print mode."""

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

        # One session id per task so multi-turn turns share state and parallel tasks don't
        # collide. Sanitize to match the CLI's allowed filename charset (the CLI also
        # sanitizes, but emitting clean ids keeps the on-disk JSONL readable for debugging).
        session_id = "eval-" + re.sub(r"[^A-Za-z0-9._-]", "_", task_id) + "-" + uuid.uuid4().hex[:6]

        all_prompts = [prompt] + (follow_up_turns or [])
        transcript: List[AgentTurn] = []
        all_tool_calls: List[str] = []
        total_elapsed = 0.0

        for i, p in enumerate(all_prompts):
            transcript.append(AgentTurn(role="user", content=p))
            start = time.monotonic()
            cmd = [binary, "--print", p, "--session-id", session_id]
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
                    transcript=transcript,
                    error_message=(
                        f"kairo-assistant binary '{binary}' not found. "
                        "Set KAIRO_ASSISTANT_BIN or add to PATH."
                    ),
                )
            except subprocess.TimeoutExpired:
                return AgentResult(
                    task_id=task_id,
                    status="timeout",
                    transcript=transcript,
                    elapsed_seconds=time.monotonic() - start + total_elapsed,
                )
            elapsed = time.monotonic() - start
            total_elapsed += elapsed

            if proc.returncode != 0:
                return AgentResult(
                    task_id=task_id,
                    status="error",
                    transcript=transcript,
                    elapsed_seconds=total_elapsed,
                    error_message=(proc.stderr or proc.stdout or "non-zero exit").strip()[:2000],
                )

            stdout = proc.stdout or ""
            tools = _TOOL_LOG_RE.findall(stdout)
            final_text = _strip_tool_log(stdout)

            for t in tools:
                transcript.append(AgentTurn(role="tool", content="", tool_name=t))
            transcript.append(AgentTurn(role="assistant", content=final_text))
            all_tool_calls.extend(tools)

        return AgentResult(
            task_id=task_id,
            status="completed",
            transcript=transcript,
            tool_calls=all_tool_calls,
            elapsed_seconds=total_elapsed,
        )


def _strip_tool_log(stdout: str) -> str:
    """Return everything after the last `[tool: ...]` line, stripped.

    Matches the CLI's `runOneShot` output contract: tool markers, blank line, response.
    """
    lines = stdout.splitlines()
    last_tool_idx = -1
    for i, line in enumerate(lines):
        if _TOOL_LOG_RE.match(line):
            last_tool_idx = i
    response_lines = lines[last_tool_idx + 1 :] if last_tool_idx >= 0 else lines
    return "\n".join(response_lines).strip()
