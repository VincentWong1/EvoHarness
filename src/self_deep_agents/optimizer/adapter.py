"""SkillAdapter Protocol — the contract every per-skill adapter must satisfy.

Why this exists
---------------
Until v1 pivot, the optimizer pipeline (`scripts/optimize_inventory_patrol.py`,
`scripts/run_baseline.py`, `scripts/diff_skill.py`) was hard-wired to one
skill (`inventory_patrol`). To onboard new skills without touching framework
code, the per-skill pieces — gold/pred field naming, harness-output
extraction, archetype taxonomy, DSPy signature, payload-perturbation
dimensions, domain tools — are funneled through this Protocol. Framework
code accepts a `SkillAdapter` and never names a specific skill.

Boundary
--------
This Protocol covers ONLY what the framework needs to dispatch on per-skill
behavior. It deliberately does NOT cover:
- Skill package layout (handled by `optimizer/skill_package.py`, polymorphic
  on file vs dir).
- Routing logic (handled by `harness/router/skill_router.py`, frontmatter
  driven, skill-agnostic).
- LLM construction (handled by `harness/agent.py`, config driven).

Design rules followed
---------------------
1. **No metric methods on the Protocol.** Adapters declare *which fields* are
   compared (`recall_fields()`, `accuracy_fields()`); the framework owns the
   comparison logic in `optimizer/metrics/framework.py`. This keeps
   `recall_metric` / `accuracy_metric` as module-level functions in framework
   code so the rest of the framework can `from ... import recall_metric`
   without threading an adapter instance everywhere.
2. **Typed harness output.** `extract_pred` takes a `HarnessOutput` dataclass,
   not a free-form `dict[str, Any]`, so adapter and framework can't drift on
   what fields are available.
3. **Strong typing on dspy.** No `Any` shims; the framework already depends
   on dspy (uv.lock), so adapters get real type-checking.
4. **Bring your own tools.** Adapters return ready-to-bind `BaseTool`
   instances (langchain). The framework's job is `agent.bind_tools(...)`,
   not knowing what a `napos-cli` is.

Anything that isn't every-skill-needs-it (e.g. inventory_patrol's 5-version
baseline anchors `v0/v0.5/v1/v2/v3`) lives on the concrete adapter as a
plain attribute. Framework code uses `getattr(adapter, "default_skill_paths",
{})` rather than putting it on the Protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import dspy
from langchain_core.tools import BaseTool


PerturberKind = Literal["numeric_range", "categorical", "list_length"]


@dataclass(frozen=True)
class ExpansionDim:
    """One payload-axis perturbation knob exposed by an adapter.

    `expand_samples.py` reads a list of these and applies them to seed cases
    to widen coverage along the payload axis. By design this never invents a
    new failure mode / archetype — those must come from real traces (Phase 2).

    Fields
    ------
    field_path:
        Dotted path into the case dict, e.g.
        `"context.merchant_state.groups[*].skus[*].stock"`.
        The expander resolves `[*]` as "apply to every list element".
    perturber:
        One of:
        - `"numeric_range"`: replace the value with a sample from `range`
          (inclusive tuple `(low, high)` of ints or floats).
        - `"categorical"`: replace with a uniform pick from `pool`.
        - `"list_length"`: resize the target list to a length sampled from
          `range`; new entries are duplicated/truncated from existing entries.
    range:
        Used when `perturber in {"numeric_range", "list_length"}`.
    pool:
        Used when `perturber == "categorical"`.
    description:
        Human-readable note that surfaces in expanded-case provenance.
    """

    field_path: str
    perturber: PerturberKind
    range: tuple[float, float] | tuple[int, int] | None = None
    pool: tuple[str, ...] | None = None
    description: str = ""


@dataclass
class HarnessOutput:
    """Framework-neutral snapshot of one harness run, fed to
    `SkillAdapter.extract_pred()`.

    The framework runner builds this after the agent terminates (or times
    out) and hands it to the adapter so the adapter can pull skill-specific
    facts (e.g. parsing `napos-cli` JSON) without touching langgraph
    internals.

    Fields
    ------
    tool_call_trace:
        Ordered list of `{name, args, output, error}` dicts, one per tool
        call the agent made. Adapters parse this for their domain-specific
        signal (e.g. inventory_patrol parses `napos-cli shop-commodity
        group list --json` outputs into `queried_skus` / `queried_inventory`).
    final_reply:
        The agent's final assistant message (string). May be empty if the
        agent timed out or hit step_cap mid-run.
    routed_skill:
        Name of the skill the router picked, or None if the router was
        bypassed / no candidate matched.
    routing_failure_mode:
        One of `None` (router ok), `"wrong_skill_selected"`, or
        `"no_skill_matched"`. Set by the framework based on
        `routed_skill` vs `case["expected_skill"]`.
    tool_call_count:
        Convenience: `len(tool_call_trace)`. Pre-computed by the framework.
    wall_ms:
        End-to-end runtime of this case in milliseconds. Set by the runner.
    case_id:
        Echoed from the input case for provenance / debugging.
    """

    tool_call_trace: list[dict[str, Any]] = field(default_factory=list)
    final_reply: str = ""
    routed_skill: str | None = None
    routing_failure_mode: str | None = None
    tool_call_count: int = 0
    wall_ms: float | None = None
    case_id: str | None = None


@runtime_checkable
class SkillAdapter(Protocol):
    """The per-skill plug-in surface.

    Every method on this Protocol corresponds to a single thing the framework
    cannot infer on its own. Adapters live in
    `src/self_deep_agents/adapters/<skill_name>/`; the registry in
    `adapters/__init__.py` resolves names to instances.

    A minimal `FakeAdapter` implementation lives in
    `tests/unit/optimizer/conftest.py` (or per-test) for exercising the
    framework layer without standing up a real adapter.
    """

    # --- Identity ------------------------------------------------------------

    @property
    def name(self) -> str:
        """Skill name. Must match the openclaw skill folder name and the
        `expected_skill` field used by the router."""
        ...

    # --- Case schema (input + gold extraction) -------------------------------

    def extract_inputs(self, case: dict[str, Any]) -> dict[str, Any]:
        """Pull the prompt-input fields from a case. Encapsulates "where in
        the case dict the inputs live" (e.g. inventory_patrol reads
        `case["context"]["user_query"]` + `case["context"]["merchant_state"]`).

        Returns a dict that maps directly onto the DSPy program's input
        signature fields.
        """
        ...

    def extract_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        """Pull the gold/expected fields from a case. Returns a dict whose
        keys must include — at minimum — every key referenced by
        `recall_fields()[0]` and `accuracy_fields()[0]`, plus any framework
        keys like `expected_skill` if the adapter wants routing-recall to
        run.
        """
        ...

    # --- Metric field declarations (no logic — framework owns the math) ------

    def recall_fields(self) -> tuple[str, str]:
        """Field-name pair `(gold_field, pred_field)` that
        `optimizer/metrics/framework.recall_metric` compares as sets.
        For inventory_patrol: `("expected_must_have_skus", "queried_skus")`.

        The framework's recall implementation is set-membership: |gold ∩ pred| / |gold|,
        with vacuous-gold convention (empty gold → 1.0). Adapters whose
        recall semantics need something more exotic than set comparison
        should raise `NotImplementedError` here and PR a framework escape
        hatch (deferred until a second skill actually needs it).
        """
        ...

    def accuracy_fields(self) -> tuple[str, str]:
        """Field-name pair `(gold_field, pred_field)` that
        `optimizer/metrics/framework.accuracy_metric` compares as dicts.
        For inventory_patrol: `("expected_inventory", "queried_inventory")`.

        Framework's accuracy: per-key match rate when both sides have the
        key; missing keys score 0; vacuous gold → 1.0. Same escape-hatch
        comment as `recall_fields`.
        """
        ...

    # --- Harness output → metric input ---------------------------------------

    def extract_pred(self, harness_output: HarnessOutput) -> dict[str, Any]:
        """Translate a `HarnessOutput` into the `pred` dict that metrics will
        consume. Must include — at minimum — every key referenced by
        `recall_fields()[1]` and `accuracy_fields()[1]`.

        Adapters typically parse `harness_output.tool_call_trace` (e.g. find
        `napos-cli shop-commodity group list` outputs and extract
        `skuName`/`stock` entries) and may surface domain alerts via
        `harness_output.final_reply` parsing.

        The framework copies `tool_call_count`, `wall_ms`, `routed_skill`,
        `routing_failure_mode` from the HarnessOutput into the final pred
        dict after the adapter returns — adapters don't need to forward
        them.
        """
        ...

    # --- Stratification & taxonomy -------------------------------------------

    def stratum_key(self, case: dict[str, Any]) -> str:
        """Bucket key used by `_stratified_split`. Drives 50/25/25
        train/val/test partitioning so each archetype × failure-mode
        combination is represented proportionally."""
        ...

    def archetype(self, case_id: str) -> str:
        """Map a case_id (e.g. `"syn_no_required_03"`) to its archetype name
        (e.g. `"no_required"`). Used by failure-mode clusterer and expander.
        Return `"unknown"` when the case_id doesn't match the adapter's
        naming convention."""
        ...

    # --- DSPy program / harness wiring ---------------------------------------

    def dspy_signature(self) -> type[dspy.Signature]:
        """The `dspy.Signature` subclass for this skill. Used by
        `programs/framework.py:make_dspy_program` to build the optimizable
        DSPy module."""
        ...

    def harness_tools(self, case: dict[str, Any]) -> list[BaseTool]:
        """Domain-specific langchain tools to bind to the harness agent for
        a SINGLE case. Called once per case; already instantiated and ready
        for `agent.bind_tools(...)`.

        `case` is passed so adapters that need per-case mock state (e.g.
        inventory_patrol's `OpenClawCliMock(merchant_state=case["context"]
        ["merchant_state"], injected_failure=case["context"]["injected_cli_failure"])`)
        can build tools scoped to the case under test. Adapters with no
        case-scoped tools can ignore the arg and return the same list.

        Empty list means the agent runs with framework-default tools only.
        """
        ...

    # --- Sample expansion ----------------------------------------------------

    def expansion_dimensions(self) -> list[ExpansionDim]:
        """Payload-axis perturbation knobs for `scripts/expand_samples.py`.
        Empty list = expander becomes a no-op for this skill (returns seeds
        verbatim)."""
        ...

    def recompute_gold(self, case: dict[str, Any]) -> dict[str, Any]:
        """Re-derive `expected_*` gold fields from a (possibly mutated) case
        payload. Called by `scripts/expand_samples.py` after applying payload
        perturbations so the expanded case stays self-consistent (e.g. mutated
        `stock` values flow into `expected_inventory`).

        Adapters that can't safely recompute gold from payload alone should
        return the input case unchanged and rely on perturbation-axis filtering
        in their `expansion_dimensions()` (only perturb fields that don't
        affect gold).

        Returns the case (may be mutated in place or copied — the expander
        treats the return value as authoritative).
        """
        ...

    # --- Defaults (optional) -------------------------------------------------

    def default_eval_set_path(self) -> Path | None:
        """Optional default eval-set path. Used as a fallback when callers
        don't pass `--samples`. Return None if no canonical default exists."""
        ...
