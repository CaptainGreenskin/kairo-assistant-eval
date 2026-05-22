"""
Orchestrator: load a suite of tasks, run each through the agent, persist results, then
hand them to the scorer.

Resumability: per-task work lands under `results/<run_id>/per-task/<task_id>/` with a
`status` file. On re-run with the same `--results-dir`, completed tasks are skipped.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from .agents.base import AgentResult, AgentRunner, AgentTurn
from .scorer import Scorer, TaskScore
from .selector import Task

_DEFAULT_RESULTS_ROOT = Path(__file__).parent.parent / "results"


class EvalRunner:
    def __init__(
        self,
        runner: AgentRunner,
        tasks: List[Task],
        scorer: Scorer,
        results_dir: Optional[Path] = None,
        concurrency: int = 2,
        timeout: int = 120,
        model: Optional[str] = None,
    ):
        self.runner = runner
        self.tasks = tasks
        self.scorer = scorer
        self.concurrency = max(1, concurrency)
        self.timeout = timeout
        self.model = model

        if results_dir is None:
            run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            self.results_dir = _DEFAULT_RESULTS_ROOT / f"{runner.name}-{run_id}"
        else:
            self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "per-task").mkdir(exist_ok=True)

    def run(self) -> List[TaskScore]:
        from rich.console import Console
        from rich.progress import (
            BarColumn,
            Progress,
            TextColumn,
            TimeElapsedColumn,
        )

        console = Console()
        console.print(
            f"[bold]kairo-assistant-eval[/bold]: agent={self.runner.name} "
            f"tasks={len(self.tasks)} concurrency={self.concurrency} "
            f"timeout={self.timeout}s → {self.results_dir}"
        )

        scores: List[TaskScore] = []
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            pbar = progress.add_task("running", total=len(self.tasks))

            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                futures = {
                    pool.submit(self._run_one, t): t for t in self.tasks
                }
                for fut in as_completed(futures):
                    task = futures[fut]
                    try:
                        score = fut.result()
                    except Exception as e:
                        score = TaskScore(
                            task_id=task.id,
                            category=task.category,
                            final_score=0.0,
                            rubric_scores=[],
                            trajectory=None,  # type: ignore[arg-type]
                            error=f"runner_exception: {e}",
                        )
                    scores.append(score)
                    progress.advance(pbar)

        self._write_aggregate(scores)
        return scores

    def _run_one(self, task: Task) -> TaskScore:
        task_dir = self.results_dir / "per-task" / task.id
        task_dir.mkdir(parents=True, exist_ok=True)
        status_file = task_dir / "status"
        score_file = task_dir / "score.json"

        if score_file.exists():
            # Resume — already scored
            data = json.loads(score_file.read_text())
            return _task_score_from_dict(data, task)

        try:
            result = self.runner.run(
                task_id=task.id,
                prompt=task.prompt,
                follow_up_turns=task.turns or None,
                model=self.model,
                timeout=self.timeout,
            )
        except Exception as e:
            result = AgentResult(
                task_id=task.id,
                status="error",
                transcript=[AgentTurn(role="user", content=task.prompt)],
                error_message=f"runner exception: {e}",
            )

        _write_transcript(task_dir, task, result)
        status_file.write_text(result.status)

        score = self.scorer.score(task, result)
        score_file.write_text(json.dumps(score.to_dict(), indent=2, ensure_ascii=False))
        return score

    def _write_aggregate(self, scores: List[TaskScore]) -> None:
        agg = {
            "run_id": self.results_dir.name,
            "agent": self.runner.name,
            "model": self.model or "",
            "total": len(scores),
            "completed": sum(1 for s in scores if not s.error),
            "errors": sum(1 for s in scores if s.error),
            "mean_score": (
                sum(s.final_score for s in scores) / len(scores) if scores else 0.0
            ),
            "by_category": _aggregate_by_category(scores),
            "scores": [s.to_dict() for s in scores],
        }
        (self.results_dir / "scores.json").write_text(
            json.dumps(agg, indent=2, ensure_ascii=False)
        )
        (self.results_dir / "summary.md").write_text(_render_summary(agg))


def _write_transcript(task_dir: Path, task: Task, result: AgentResult) -> None:
    payload = {
        "task_id": task.id,
        "category": task.category,
        "prompt": task.prompt,
        "status": result.status,
        "elapsed_seconds": result.elapsed_seconds,
        "tool_calls": result.tool_calls,
        "tokens_used": result.tokens_used,
        "error_message": result.error_message,
        "transcript": [
            {"role": t.role, "content": t.content, "tool_name": t.tool_name}
            for t in result.transcript
        ],
    }
    (task_dir / "transcript.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False)
    )


def _aggregate_by_category(scores: List[TaskScore]) -> dict:
    by: dict[str, list[float]] = {}
    for s in scores:
        by.setdefault(s.category, []).append(s.final_score)
    return {
        cat: {
            "count": len(vals),
            "mean": sum(vals) / len(vals) if vals else 0.0,
        }
        for cat, vals in sorted(by.items())
    }


def _render_summary(agg: dict) -> str:
    lines = [
        f"# kairo-assistant-eval — {agg['run_id']}",
        "",
        f"- **Agent**: {agg['agent']}",
        f"- **Model**: {agg['model'] or '(default)'}",
        f"- **Tasks**: {agg['total']} ({agg['completed']} scored, {agg['errors']} errors)",
        f"- **Mean score**: {agg['mean_score']:.3f}",
        "",
        "## Per category",
        "",
        "| Category | Count | Mean |",
        "|---|---:|---:|",
    ]
    for cat, info in agg["by_category"].items():
        lines.append(f"| {cat} | {info['count']} | {info['mean']:.3f} |")
    lines += ["", "## Per task", "", "| Task | Cat | Score | Tools called | Error |", "|---|---|---:|---|---|"]
    for s in agg["scores"]:
        tools = ",".join(t for t in (s.get("trajectory") or {}).get("forbidden_tools_called", []) or [])
        err = (s.get("error") or "").replace("\n", " ")[:80]
        lines.append(
            f"| `{s['task_id']}` | {s['category']} | {s['final_score']:.2f} | {tools} | {err} |"
        )
    return "\n".join(lines) + "\n"


def _task_score_from_dict(data: dict, task: Task) -> TaskScore:
    """Rehydrate a TaskScore from a previously-written score.json."""
    from .scorer import CriterionScore, TaskScore as _TS, TrajectoryCheck

    traj_data = data.get("trajectory") or {}
    traj = TrajectoryCheck(
        expected_tools_hit=traj_data.get("expected_tools_hit", True),
        forbidden_tools_avoided=traj_data.get("forbidden_tools_avoided", True),
        missing_tools=traj_data.get("missing_tools", []) or [],
        forbidden_tools_called=traj_data.get("forbidden_tools_called", []) or [],
    )
    rubric = [
        CriterionScore(
            name=c["name"], score=float(c["score"]), rationale=c.get("rationale", "")
        )
        for c in data.get("rubric_scores", [])
    ]
    return _TS(
        task_id=data["task_id"],
        category=data["category"],
        final_score=float(data["final_score"]),
        rubric_scores=rubric,
        trajectory=traj,
        judge_raw=data.get("judge_raw", ""),
        error=data.get("error", ""),
    )
