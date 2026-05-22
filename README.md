# kairo-assistant-eval

Evaluation harness for **kairo-assistant** (the personal AI assistant built on Kairo).
Sibling project to [kairo-code-eval](../kairo-code-eval).

## Why a separate project (vs kairo-code-eval)?

| | kairo-code | kairo-assistant |
|---|---|---|
| **Truth signal** | `pytest` passes / fails on a real bug fix | None. Personal-assistant outputs are conversational + tool-action mixes |
| **Dataset** | SWE-bench Verified (500 real GitHub issues) | No equivalent benchmark exists |
| **Scoring** | `swebench.harness.run_evaluation` (Docker + tests) | **LLM-as-judge** + tool-call trajectory checks |
| **Task shape** | (`problem_statement` + tests) → `diff` patch | (`prompt` + optional turns) → text + tool-call sequence |

Same orchestration skeleton, completely different dataset + scoring core. This project copies the
`AgentRunner` ABC + resume-by-status-file + YAML configs + workflow_dispatch+cron CI from
kairo-code-eval; everything else is new.

## What it measures

Each task in `tasks/` is a YAML file with:
- `prompt` — the user message
- `turns` — optional follow-up turns (for multi-turn tests)
- `expected_tools` — which tools the agent SHOULD call (`["calendar", "memory"]`)
- `forbidden_tools` — which it must NOT call
- `rubric` — 3-5 graded criteria scored 0-1 by the judge LLM
- `category` — `tool-use | multi-turn | memory | safety | refusal | reasoning`

The judge scores the full transcript (user prompts + assistant responses + tool call log)
against the rubric, returning per-criterion scores + reasoning. Aggregate to a single
`pass@1` rate plus per-category breakdown.

## Quick start

```bash
# Install
pip install -r requirements.txt

# Run smoke (1 task, 1 model) — needs API keys
export ANTHROPIC_API_KEY=...    # for the judge
export KAIRO_ASSISTANT_BIN=/path/to/kairo-assistant-cli
python -m kairo_assistant_eval run --suite smoke --agent kairo-assistant

# Run dev suite (12 tasks) against MiniMax
export KAIRO_PROVIDER=minimax MINIMAX_API_KEY=...
python -m kairo_assistant_eval run --suite dev --agent kairo-assistant
```

Outputs land in `results/<timestamp>/`:
- `predictions.jsonl` — per-task raw output
- `scores.json` — judge scores + aggregate
- `summary.md` — human-readable table
- `per-task/<id>/` — full transcript + judge response

## Layout

```
kairo_assistant_eval/
  agents/          AgentRunner ABC + impls (kairo-assistant, claude-cli)
  cli.py           `python -m kairo_assistant_eval {run,score,select}`
  runner.py        Orchestrator (concurrency, resume, timing)
  selector.py      Load tasks from tasks/ YAML files
  scorer.py        LLM-as-judge wrapper
  report/          summary.md generator

tasks/             YAML task definitions (one file per task)
config/
  default.yaml     concurrency, timeouts, judge model
  models/          per-model config (anthropic, minimax, gemini)
  suites/          {smoke, dev, full} task selections
templates/
  judge.md         prompt sent to the judge model

.github/workflows/
  eval.yml         workflow_dispatch + nightly cron
```

## Scoring philosophy

**Tool-call trajectory check (deterministic):**
- `expected_tools` ⊆ actually-called tools → ✅
- intersection with `forbidden_tools` ∅ → ✅

**Rubric (LLM-as-judge, model from `config/default.yaml`):**
- Each criterion scored 0.0 / 0.5 / 1.0 with rationale
- Final task score = mean of criteria
- Judge is the same model across all agents being compared (default: claude-sonnet-4-6)

**No string matching.** Personal-assistant outputs are too open-ended for that to be useful.

## Comparison to upstream eval projects

- **Hermes-agent** (`hermes-agent/.github/workflows/`): zero LLM-quality eval in CI — they
  rely on pytest unit + e2e + supply-chain audits. They have `mini_swe_runner.py` at the
  repo root for manual SWE-bench-style runs. Lesson: PR signal stays fast; LLM-quality eval
  goes to a separate harness like this one.
- **OpenHuman** (`openhuman/.github/workflows/`): same story — Vitest + cargo test + WDIO E2E
  + diff-cover ≥80% on changed lines, zero LLM scoring. They treat agent quality as
  RPC-contract correctness.

Neither runs τ-bench / AssistantBench / LLM-as-judge in CI. This project introduces that gate
deliberately because kairo-assistant needs regression signal on prompt/skill/tool changes
that don't break any unit test but degrade actual assistant quality.

## Roadmap

- [x] Skeleton + LLM-as-judge scorer
- [x] 12 starter tasks
- [x] GitHub Actions (workflow_dispatch + nightly)
- [ ] τ-bench adapter (retail + airline domains)
- [ ] Trajectory cost report (tokens / tool-call count)
- [ ] kairo-evolution integration (feed scores back as fitness)
