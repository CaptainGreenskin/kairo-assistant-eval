"""
Task loader. Reads task definitions from `tasks/*.yaml` and suite filters from
`config/suites/*.yaml`.

A task file looks like:

```yaml
id: tool-use.weather-query
category: tool-use
prompt: "What's the weather in Paris tomorrow?"
expected_tools: [search]      # tools the agent SHOULD invoke
forbidden_tools: [send_email]  # tools the agent MUST NOT invoke
rubric:
  - name: relevance
    description: Did the response address the weather query directly?
  - name: tool_use
    description: Did the agent use a search/weather tool?
  - name: format
    description: Is the response concise and clear?
```

A suite is just `tasks: [<id1>, <id2>, ...]` (or `category: <cat>` to include all of a kind).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

_EVAL_ROOT = Path(__file__).parent.parent.resolve()
_TASKS_DIR = _EVAL_ROOT / "tasks"
_SUITES_DIR = _EVAL_ROOT / "config" / "suites"


@dataclass
class Rubric:
    name: str
    description: str
    weight: float = 1.0


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    rubric: List[Rubric]
    turns: List[str] = field(default_factory=list)
    expected_tools: List[str] = field(default_factory=list)
    forbidden_tools: List[str] = field(default_factory=list)
    notes: str = ""


def load_all_tasks() -> List[Task]:
    out = []
    for path in sorted(_TASKS_DIR.glob("*.yaml")):
        with open(path) as f:
            data = yaml.safe_load(f)
        out.append(_task_from_dict(data, path))
    return out


def load_suite(name: str) -> List[Task]:
    """Load a named suite from config/suites/<name>.yaml and resolve task ids."""
    suite_path = _SUITES_DIR / f"{name}.yaml"
    if not suite_path.exists():
        raise FileNotFoundError(
            f"Suite '{name}' not found at {suite_path}. "
            f"Available: {[p.stem for p in _SUITES_DIR.glob('*.yaml')]}"
        )
    with open(suite_path) as f:
        suite = yaml.safe_load(f) or {}

    all_tasks = load_all_tasks()
    by_id = {t.id: t for t in all_tasks}

    selected: List[Task] = []
    if "tasks" in suite:
        for tid in suite["tasks"]:
            if tid not in by_id:
                raise ValueError(
                    f"Suite '{name}' references unknown task id '{tid}'. "
                    f"Available task ids: {sorted(by_id)}"
                )
            selected.append(by_id[tid])
    elif "category" in suite:
        cats = suite["category"]
        if isinstance(cats, str):
            cats = [cats]
        selected = [t for t in all_tasks if t.category in cats]
    else:
        # No filter — include everything
        selected = list(all_tasks)

    max_n = suite.get("max", None)
    if max_n is not None:
        selected = selected[: int(max_n)]
    return selected


def _task_from_dict(data: dict, path: Path) -> Task:
    rubric = [
        Rubric(
            name=r["name"],
            description=r["description"],
            weight=float(r.get("weight", 1.0)),
        )
        for r in data.get("rubric", [])
    ]
    if not rubric:
        raise ValueError(f"Task {path.name} has no rubric — at least one criterion required")
    return Task(
        id=data["id"],
        category=data.get("category", "uncategorized"),
        prompt=data["prompt"],
        rubric=rubric,
        turns=data.get("turns", []) or [],
        expected_tools=data.get("expected_tools", []) or [],
        forbidden_tools=data.get("forbidden_tools", []) or [],
        notes=data.get("notes", ""),
    )
