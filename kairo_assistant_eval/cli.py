"""
kairo-assistant-eval CLI.

Three commands:
- `list`  — list registered tasks and suites
- `run`   — execute one agent against a suite (or task list)
- `score` — re-score an existing predictions directory (offline judge re-run)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import yaml

from .agents import get_runner
from .scorer import Scorer
from .selector import Task, load_all_tasks, load_suite


_EVAL_ROOT = Path(__file__).parent.parent.resolve()


def _load_default_config() -> dict:
    path = _EVAL_ROOT / "config" / "default.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def cmd_list(_args) -> int:
    tasks = load_all_tasks()
    by_cat: dict[str, list[Task]] = {}
    for t in tasks:
        by_cat.setdefault(t.category, []).append(t)
    print(f"# Tasks ({len(tasks)} total)\n")
    for cat in sorted(by_cat):
        print(f"## {cat}")
        for t in by_cat[cat]:
            tools = ",".join(t.expected_tools) if t.expected_tools else "-"
            print(f"  - {t.id}  [expects: {tools}]")
        print()

    suites_dir = _EVAL_ROOT / "config" / "suites"
    suites = sorted(p.stem for p in suites_dir.glob("*.yaml"))
    print(f"# Suites ({len(suites)} total)\n")
    for s in suites:
        print(f"  - {s}")
    return 0


def cmd_check(args) -> int:
    """No-API-key preflight: validate tasks/suites parse and the agent binary is launchable."""
    import shutil

    ok = True

    try:
        tasks = load_all_tasks()
        print(f"[ok] {len(tasks)} tasks parsed")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] tasks failed to parse: {e}")
        return 1

    suites_dir = _EVAL_ROOT / "config" / "suites"
    for s in sorted(p.stem for p in suites_dir.glob("*.yaml")):
        try:
            load_suite(s)
            print(f"[ok] suite '{s}' resolves")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] suite '{s}': {e}")
            ok = False

    agent = args.agent or _load_default_config().get("agent", "kairo-assistant")
    try:
        get_runner(agent)
        print(f"[ok] agent runner '{agent}' resolves")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] agent runner '{agent}': {e}")
        return 1

    if agent == "kairo-assistant":
        binary = os.environ.get("KAIRO_ASSISTANT_BIN", "kairo-assistant")
        resolved = shutil.which(binary) or (
            binary if (os.path.isfile(binary) and os.access(binary, os.X_OK)) else None
        )
        if resolved:
            print(f"[ok] kairo-assistant binary: {resolved}")
        else:
            print(
                f"[FAIL] kairo-assistant binary '{binary}' not found/executable. "
                "Build the CLI and set KAIRO_ASSISTANT_BIN to repo/bin/kairo-assistant."
            )
            ok = False

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[warn] ANTHROPIC_API_KEY unset — needed by the judge for `run`, not for `check`.")

    print("\n" + ("PASS — ready to run." if ok else "FAIL — fix the items above before `run`."))
    return 0 if ok else 1


def cmd_run(args) -> int:
    defaults = _load_default_config()
    cfg = {**defaults, **{k: v for k, v in vars(args).items() if v is not None}}

    if args.suite:
        tasks = load_suite(args.suite)
    elif args.task_ids:
        all_t = {t.id: t for t in load_all_tasks()}
        tasks = []
        for tid in args.task_ids:
            if tid not in all_t:
                print(f"error: unknown task id '{tid}'", file=sys.stderr)
                return 1
            tasks.append(all_t[tid])
    else:
        tasks = load_all_tasks()

    if not tasks:
        print("error: no tasks selected", file=sys.stderr)
        return 1

    runner = get_runner(args.agent or cfg.get("agent", "kairo-assistant"))
    scorer = Scorer(
        judge_model=cfg.get("judge_model", "claude-sonnet-4-5"),
        judge_provider=cfg.get("judge_provider", "anthropic"),
    )
    from .runner import EvalRunner

    eval_runner = EvalRunner(
        runner=runner,
        tasks=tasks,
        scorer=scorer,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        concurrency=int(cfg.get("concurrency", 2)),
        timeout=int(cfg.get("timeout", 120)),
        model=args.model or cfg.get("model"),
    )
    scores = eval_runner.run()

    mean = sum(s.final_score for s in scores) / len(scores) if scores else 0.0
    completed = sum(1 for s in scores if not s.error)
    print(
        f"\nFinished. mean_score={mean:.3f} completed={completed}/{len(scores)} "
        f"→ {eval_runner.results_dir / 'summary.md'}"
    )
    return 0


def cmd_score(args) -> int:
    """Re-run only the judge step over an existing results dir (transcripts unchanged)."""
    results_dir = Path(args.results_dir)
    per_task = results_dir / "per-task"
    if not per_task.exists():
        print(f"error: {per_task} not found", file=sys.stderr)
        return 1

    all_tasks = {t.id: t for t in load_all_tasks()}
    scorer = Scorer(
        judge_model=args.judge_model or "claude-sonnet-4-5",
        judge_provider=args.judge_provider or "anthropic",
    )
    rescored = 0
    for task_dir in sorted(per_task.iterdir()):
        if not task_dir.is_dir():
            continue
        transcript_path = task_dir / "transcript.json"
        if not transcript_path.exists():
            continue
        data = json.loads(transcript_path.read_text())
        task = all_tasks.get(data["task_id"])
        if not task:
            print(f"  skip {task_dir.name}: task definition no longer in tasks/")
            continue
        from .agents.base import AgentResult, AgentTurn

        result = AgentResult(
            task_id=data["task_id"],
            status=data["status"],
            transcript=[
                AgentTurn(
                    role=t["role"], content=t["content"], tool_name=t.get("tool_name")
                )
                for t in data.get("transcript", [])
            ],
            tool_calls=data.get("tool_calls", []),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            tokens_used=int(data.get("tokens_used", 0)),
            error_message=data.get("error_message", ""),
        )
        score = scorer.score(task, result)
        (task_dir / "score.json").write_text(
            json.dumps(score.to_dict(), indent=2, ensure_ascii=False)
        )
        rescored += 1
    print(f"Re-scored {rescored} tasks under {per_task}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kairo-assistant-eval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="list tasks and suites")
    p_list.set_defaults(func=cmd_list)

    p_check = sub.add_parser(
        "check", help="no-API-key preflight: validate tasks/suites + agent binary"
    )
    p_check.add_argument("--agent", help="agent name (default from config)")
    p_check.set_defaults(func=cmd_check)

    p_run = sub.add_parser("run", help="run one agent against a suite of tasks")
    p_run.add_argument("--suite", help="suite name from config/suites/")
    p_run.add_argument("--task-ids", nargs="+", help="explicit task ids to run")
    p_run.add_argument("--agent", help="agent name (kairo-assistant | claude-cli)")
    p_run.add_argument("--model", help="model name passed through to the agent")
    p_run.add_argument("--results-dir", help="resume into this directory if it exists")
    p_run.add_argument("--concurrency", type=int)
    p_run.add_argument("--timeout", type=int, help="per-task timeout seconds")
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser(
        "score", help="re-run the LLM judge over an existing results dir"
    )
    p_score.add_argument("--results-dir", required=True)
    p_score.add_argument("--judge-model")
    p_score.add_argument("--judge-provider")
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
