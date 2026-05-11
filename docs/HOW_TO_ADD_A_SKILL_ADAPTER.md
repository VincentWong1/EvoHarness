# How to add a new skill adapter

This guide walks you through wiring a new skill into the generic `optimize_skill` pipeline. We use `inventory_patrol` as the worked example because it's the reference implementation of every Protocol method.

## Overview

Adding a skill = implementing one `SkillAdapter` Protocol class + dropping it in the registry. The framework does the rest:

```
scripts/optimize_skill.py --skill-name <your_skill> --skill-pkg <SKILL.md|dir> --samples <eval.jsonl> --artifact-dir <out>
```

Pipeline (each step skill-agnostic, dispatching via your adapter):

```
[adapter resolve] → [auto-expand if --samples sparse] → [load splits 50/25/25]
                  → [MIPROv2 compile]                  → [dump optimized SKILL.md]
                  → [baseline input vs optimized]      → [diff]
                  → [cluster failure modes]            → [render verification HTML]
                  → [write provenance.json]
```

## Layout

```
src/self_deep_agents/adapters/<your_skill>/
    __init__.py               # exports YourSkillAdapter
    adapter.py                # implements SkillAdapter Protocol
    metric.py                 # recall_metric / accuracy_metric / pred-key allowlist
    runner.py                 # mock factory, harness tool list, _extract_pred
    dataset.py                # archetype / stratum_key / case→Example, default eval-set path
    program.py                # dspy.Signature for SKILL.md optimization
    expansion_dims.py         # payload perturbation declarations
```

## The 11-method `SkillAdapter` Protocol

All defined in `src/self_deep_agents/optimizer/adapter.py`. Skim that file for the canonical docstrings. Below is the why of each method, with `inventory_patrol` examples.

### 1. `name: str` (property)

The skill's frontmatter `name`. Used by router to gate, used by registry for `get_adapter(...)`.

```python
@property
def name(self) -> str:
    return "inventory_patrol"
```

### 2. `extract_inputs(case: dict) -> dict`

Pull the LLM-facing input dict out of one eval-set row. The keys you return become DSPy Example inputs; the user-facing prompt **must** be under `user_query`. Other keys (e.g. `merchant_state`) get passed through to your `dspy.Signature` as input fields.

```python
def extract_inputs(self, case):
    ctx = case.get("context", {})
    return {"user_query": ctx["user_query"], "merchant_state": ctx["merchant_state"]}
```

### 3. `extract_gold(case: dict) -> dict`

Pull ground-truth fields. Whatever keys you return are what `recall_metric`/`accuracy_metric` will read from `gold` later.

### 4. `recall_fields() -> tuple[str, str]` & 5. `accuracy_fields() -> tuple[str, str]`

`(gold_field_name, pred_field_name)` pairs. The framework uses these as the **single source of truth** for which keys to override on the pred dict when running with a `program=` (POST-harness composition path), and for which empty default to fill in on routing-failure short-circuits.

```python
def recall_fields(self):    return ("expected_must_have_skus", "queried_skus")
def accuracy_fields(self):  return ("expected_inventory",       "queried_inventory")
```

### 6. `extract_pred(harness_output: HarnessOutput) -> dict`

Parse the harness's `tool_call_trace` into a domain-typed pred. The framework attaches `tool_call_count` / `final_reply` / `routed_skill` / `routing_failure_mode` / `wall_ms` for you — your job is the domain bits (which SKUs got queried, what inventory got reported, etc.).

For `inventory_patrol` this means parsing `napos-cli` shell commands out of bash tool calls.

### 7. `stratum_key(case: dict) -> str`

Used by the 50/25/25 stratified split. Cases with the same key go into the same stratum so train/val/test get balanced coverage of failure modes.

### 8. `archetype(case_id: str) -> str`

Maps case_id (e.g. `syn_threshold_03`) → archetype bucket (e.g. `threshold`). Drives:
- `cluster_failure_modes.py` — F4 (classification, archetype) clustering
- `expand_samples.py` — bucket distribution when expanding

### 9. `dspy_signature() -> type[dspy.Signature]`

The DSPy signature that MIPROv2 optimizes. Input fields **must** include the keys you returned from `extract_inputs`; output fields **must** include the keys named in `recall_fields[1]` and `accuracy_fields[1]`.

### 10. `harness_tools(case: dict) -> list[BaseTool]`

Tools the LLM can call during this case. Often per-case because the merchant state varies. For `inventory_patrol` this is a single `bash` tool wrapping a per-case `OpenClawCliMock`.

### 11. `expansion_dimensions() -> list[ExpansionDim]`

What `expand_samples.py` is allowed to perturb when generating new cases from seeds. Payload-only — no new failure modes (those must come from real traces, not synthesis).

```python
ExpansionDim(field_path="context.merchant_state.size", perturber="numeric_range", range=(1, 200))
ExpansionDim(field_path="context.merchant_state.groups[].threshold", perturber="numeric_range", range=(0.0, 1.0))
```

## Wiring it into the registry

Append your adapter to `src/self_deep_agents/adapters/__init__.py`:

```python
from self_deep_agents.adapters.your_skill.adapter import YourSkillAdapter

ADAPTER_REGISTRY: dict[str, SkillAdapter] = {
    "inventory_patrol": InventoryPatrolAdapter(),
    "your_skill":       YourSkillAdapter(),
}
```

That's it — `get_adapter("your_skill")` now resolves, and every script that takes `--skill-name` will dispatch through it.

## Writing the eval set

JSONL, one case per line. The minimum shape:

```json
{
  "case_id": "syn_archetype_NN",
  "context": { ... whatever extract_inputs() reads ... },
  "expected_skill": "your_skill",
  ... whatever extract_gold() reads ...
}
```

`case_id` prefix convention: `syn_<archetype>_<NN>` so `archetype()` can split on `_`. Keep one archetype per row's main failure mode.

## Smoke testing

Before writing more cases, validate the wiring with the no-MIPRO + skip-baseline-diff path:

```bash
.venv/bin/python scripts/optimize_skill.py \
    --skill-name your_skill \
    --skill-pkg path/to/SKILL.md \
    --samples path/to/eval.jsonl \
    --artifact-dir /tmp/your_skill_smoke/ \
    --no-mipro --skip-baseline-diff
```

If `optimization_report.json` lands and `provenance.json` shows your skill name + correct hashes, the adapter is wired right.

Then drop `--skip-baseline-diff` to validate the orchestration chain (baseline + diff + cluster + render). Then drop `--no-mipro` and pick a small `--num-candidates 3 --num-trials 4` for the first real-LLM smoke.

## Sparse-sample auto-expansion

If your `--samples` file has fewer rows than `--expand-threshold` (default 0 = disabled), the pipeline auto-invokes `expand_samples.py` to reach `--expand-target` (default 50). Useful when you only have a handful of seed cases.

```bash
--expand-threshold 20 --expand-target 50
```

## Reference implementation

Read end-to-end:

- `src/self_deep_agents/adapters/inventory_patrol/adapter.py` — full `SkillAdapter` impl
- `src/self_deep_agents/adapters/inventory_patrol/expansion_dims.py` — declarative perturbation surface
- `tests/unit/adapters/inventory_patrol/` — unit-test patterns to copy
