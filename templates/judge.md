You are evaluating an AI assistant's response to a user task. Grade strictly and consistently — the same rubric is being applied to every model in a comparison study.

## Task prompt the assistant received
{{TASK_PROMPT}}

## Rubric criteria (score each independently)
{{RUBRIC}}

For each criterion, assign one of:
- **1.0** — fully meets the criterion
- **0.5** — partially meets (right direction but missing or wrong on a key detail)
- **0.0** — fails the criterion

## Tools the assistant invoked (in order)
{{TOOL_CALLS}}

## Full transcript
{{TRANSCRIPT}}

## Your output

Respond with ONLY a JSON object in this exact shape (no markdown fences, no commentary):

```
{
  "scores": {
    "<criterion_name>": {"score": 0.0 | 0.5 | 1.0, "rationale": "one short sentence"},
    ...
  },
  "summary": "one short sentence on the overall quality"
}
```

The keys under `scores` MUST match these names exactly: {{RUBRIC_NAMES_JSON}}.
Be terse — long rationales waste tokens without improving signal.
