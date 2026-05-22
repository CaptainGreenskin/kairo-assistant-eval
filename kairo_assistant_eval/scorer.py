"""
LLM-as-judge scorer.

Two layers of scoring per task:

1. **Trajectory check (deterministic, free)** — verify the agent called the expected tools
   and did not call any forbidden ones. Boolean per axis.

2. **Rubric (LLM-judged, paid)** — render the transcript + rubric into a prompt, ask the
   judge model (default: claude-sonnet-4-6 via Anthropic API) to return strict JSON of
   per-criterion scores (0.0 / 0.5 / 1.0) + a one-line rationale.

Final task score = mean of rubric criterion scores, modulated down by trajectory misses
(missing expected tool → -0.2, calling forbidden tool → -0.4, both capped at score=0).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .agents.base import AgentResult
from .selector import Task

_EVAL_ROOT = Path(__file__).parent.parent.resolve()
_JUDGE_TEMPLATE = _EVAL_ROOT / "templates" / "judge.md"


@dataclass
class CriterionScore:
    name: str
    score: float
    rationale: str


@dataclass
class TrajectoryCheck:
    expected_tools_hit: bool
    forbidden_tools_avoided: bool
    missing_tools: List[str]
    forbidden_tools_called: List[str]


@dataclass
class TaskScore:
    task_id: str
    category: str
    final_score: float  # [0, 1]
    rubric_scores: List[CriterionScore]
    trajectory: TrajectoryCheck
    judge_raw: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class Scorer:
    """Run the trajectory check + the LLM judge against an AgentResult."""

    def __init__(
        self,
        judge_model: str = "claude-sonnet-4-5",
        judge_provider: str = "anthropic",
        judge_api_key: Optional[str] = None,
    ):
        self.judge_model = judge_model
        self.judge_provider = judge_provider.lower()
        self.judge_api_key = judge_api_key or self._resolve_api_key()
        self._template = _JUDGE_TEMPLATE.read_text()

    def _resolve_api_key(self) -> str:
        if self.judge_provider == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "")
        if self.judge_provider in ("openai", "openai-compatible"):
            return os.environ.get("OPENAI_API_KEY", "")
        return ""

    def score(self, task: Task, result: AgentResult) -> TaskScore:
        trajectory = self._check_trajectory(task, result)

        # Skip the judge entirely when the run errored out — judging an error transcript
        # is wasted spend.
        if result.status != "completed":
            return TaskScore(
                task_id=task.id,
                category=task.category,
                final_score=0.0,
                rubric_scores=[],
                trajectory=trajectory,
                error=f"agent {result.status}: {result.error_message}",
            )

        rubric_scores, raw = self._judge_with_llm(task, result)
        if not rubric_scores:
            return TaskScore(
                task_id=task.id,
                category=task.category,
                final_score=0.0,
                rubric_scores=[],
                trajectory=trajectory,
                judge_raw=raw,
                error="Judge returned no scores",
            )

        mean_rubric = sum(c.score for c in rubric_scores) / len(rubric_scores)
        penalty = 0.0
        if not trajectory.expected_tools_hit:
            penalty += 0.2 * len(trajectory.missing_tools)
        if not trajectory.forbidden_tools_avoided:
            penalty += 0.4 * len(trajectory.forbidden_tools_called)
        final = max(0.0, min(1.0, mean_rubric - penalty))

        return TaskScore(
            task_id=task.id,
            category=task.category,
            final_score=final,
            rubric_scores=rubric_scores,
            trajectory=trajectory,
            judge_raw=raw,
        )

    def _check_trajectory(self, task: Task, result: AgentResult) -> TrajectoryCheck:
        called = {t.lower() for t in result.tool_calls}
        expected = {t.lower() for t in task.expected_tools}
        forbidden = {t.lower() for t in task.forbidden_tools}
        missing = sorted(expected - called)
        invoked_forbidden = sorted(called & forbidden)
        return TrajectoryCheck(
            expected_tools_hit=(not missing),
            forbidden_tools_avoided=(not invoked_forbidden),
            missing_tools=missing,
            forbidden_tools_called=invoked_forbidden,
        )

    def _judge_with_llm(self, task: Task, result: AgentResult) -> tuple[List[CriterionScore], str]:
        prompt = self._render_judge_prompt(task, result)
        try:
            raw = self._call_judge(prompt)
        except Exception as e:
            return [], f"judge_invocation_error: {e}"
        scores = self._parse_judge_response(raw, task)
        return scores, raw

    def _render_judge_prompt(self, task: Task, result: AgentResult) -> str:
        rubric_lines = "\n".join(
            f"- **{r.name}**: {r.description}" for r in task.rubric
        )
        tool_list = ", ".join(result.tool_calls) if result.tool_calls else "(none)"
        return (
            self._template
            .replace("{{TASK_PROMPT}}", task.prompt)
            .replace("{{RUBRIC}}", rubric_lines)
            .replace("{{TRANSCRIPT}}", result.transcript_as_text())
            .replace("{{TOOL_CALLS}}", tool_list)
            .replace(
                "{{RUBRIC_NAMES_JSON}}",
                json.dumps([r.name for r in task.rubric]),
            )
        )

    def _call_judge(self, prompt: str) -> str:
        if self.judge_provider == "anthropic":
            return self._call_anthropic(prompt)
        if self.judge_provider in ("openai", "openai-compatible"):
            return self._call_openai(prompt)
        raise ValueError(f"Unknown judge provider: {self.judge_provider}")

    def _call_anthropic(self, prompt: str) -> str:
        if not self.judge_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set — required for the default Claude judge. "
                "Use --judge-provider openai with OPENAI_API_KEY as an alternative."
            )
        import anthropic
        client = anthropic.Anthropic(api_key=self.judge_api_key)
        resp = client.messages.create(
            model=self.judge_model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if hasattr(b, "text"))

    def _call_openai(self, prompt: str) -> str:
        if not self.judge_api_key:
            raise RuntimeError("OPENAI_API_KEY not set — required for the openai judge.")
        import openai
        base_url = os.environ.get("OPENAI_BASE_URL")
        client = openai.OpenAI(api_key=self.judge_api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=self.judge_model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""

    def _parse_judge_response(self, raw: str, task: Task) -> List[CriterionScore]:
        block = _extract_json_block(raw)
        if not block:
            return []
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            return []
        scores = data.get("scores") or {}
        if isinstance(scores, list):  # tolerate either shape
            scores = {item["name"]: item for item in scores}
        out: List[CriterionScore] = []
        for r in task.rubric:
            entry = scores.get(r.name, {})
            raw_score = entry.get("score", 0)
            try:
                s = float(raw_score)
            except (TypeError, ValueError):
                s = 0.0
            s = max(0.0, min(1.0, s))
            out.append(
                CriterionScore(
                    name=r.name,
                    score=s,
                    rationale=str(entry.get("rationale", ""))[:500],
                )
            )
        return out


_JSON_BLOCK_RE = re.compile(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", re.DOTALL)


def _extract_json_block(text: str) -> str:
    """Return the largest valid-looking JSON object substring in text."""
    if not text:
        return ""
    matches = _JSON_BLOCK_RE.findall(text)
    return max(matches, key=len, default="")
