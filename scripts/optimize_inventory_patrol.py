"""MIPROv2-driven SKILL.md optimizer for inventory_patrol (Phase E3).

DEPRECATED (Phase F C7, 2026-05-11): the generic, skill-agnostic entrypoint
`scripts/optimize_skill.py --skill-name inventory_patrol [...]` supersedes this
script. It resolves the InventoryPatrolAdapter from the registry and runs the
exact same MIPROv2 pipeline, plus produces verification HTML and supports
sparse-sample auto-expansion. This file is kept as-is for backward compatibility
with progress-doc command lines and existing unit tests; a `DeprecationWarning`
is emitted at module import. No new flags or behavior changes will land here —
extend `optimize_skill.py` (and the adapter) instead.

Pipeline:
    splits = load_splits()                              # 50/25/25 stratified
    llm = _create_llm(AgentConfig().llm)                # ONE BaseChatModel
    dspy.configure(lm=DspyChatLMAdapter(llm), cache=True)
    program = HarnessWrappedProgram(InventoryPatrolSkillProgram(), llm, router)
    metric = make_routing_gated_metric(expected_skill="inventory_patrol")
    compiled = MIPROv2(metric=metric,
                       num_candidates=10,
                       init_temperature=1.0).compile(
        program,
        trainset=splits.train,
        valset=splits.val,
        num_trials=20,
        minibatch=True,
        requires_permission_to_run=False,
    )
    compiled.save(<artifact_dir>/optimized_program.json)
    + final eval on splits.test (report-only, never feeds back into selection)

Why HarnessWrappedProgram
-------------------------
MIPROv2 internally evaluates each candidate by calling
`program(**example.inputs())` then `metric(example, pred)`. For the diff
"MIPROv2-optimized vs v0.5 baseline" to mean anything, every candidate
evaluation must run through the SAME path baseline does:
    user query → SkillRouter → LangGraph harness → tool-call trace → pred.

A pure dspy.Predict path would skip the router (no routed_skill in pred →
gate is vacuous) and skip the harness (no real tool-call trace → metric
absolute values not comparable to baseline). HarnessWrappedProgram solves
this by delegating `forward()` to the async runner; MIPROv2 still gets to
rewrite `program.skill.signature.instructions` (the SKILL.md body) per
candidate because the inner `InventoryPatrolSkillProgram.skill` is exposed
as a sub-module under `.skill`.

Cache is enabled (cache=True) for the LM adapter — within a trial, the
router decision and program output for repeated (instructions, query)
pairs hit the cache; across trials, each new instruction text gives a new
key. This keeps the wall-clock at "single sequential pass × num_trials"
rather than blowing up multiplicatively.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

warnings.warn(
    "scripts/optimize_inventory_patrol.py is deprecated; use "
    "`python scripts/optimize_skill.py --skill-name inventory_patrol ...` instead. "
    "This shim is kept for back-compat and will be removed in a future phase.",
    DeprecationWarning,
    stacklevel=2,
)

import dspy
from dspy.teleprompt import MIPROv2
from langchain_core.language_models import BaseChatModel

from self_deep_agents.config.models import AgentConfig
from self_deep_agents.harness.agent import _create_llm
from self_deep_agents.harness.router.skill_router import SkillRouter
from self_deep_agents.llm.dspy_adapter import DspyChatLMAdapter
from self_deep_agents.optimizer.datasets.inventory_patrol import (
    DEFAULT_EVAL_SET,
    Splits,
    load_splits,
)
from self_deep_agents.optimizer.metrics import inventory_patrol as M
from self_deep_agents.optimizer.metrics.inventory_patrol import (
    make_routing_gated_metric,
    reporting_metric,
)
from self_deep_agents.optimizer.programs.inventory_patrol_skill_program import (
    InventoryPatrolSkillProgram,
)
from self_deep_agents.optimizer.runners.inventory_patrol_runner import run_case

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_V05_PATH = REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"
DEFAULT_SKILLS_ROOT = Path(
    "/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills"
)
DEFAULT_ARTIFACT_DIR = (
    REPO_ROOT / "artifacts" / "skills" / "inventory_patrol" / "by_model" / "glm-5.1-mipro"
)


# ---------------------------------------------------------------------------
# Harness-wrapped program (MIPROv2's optimization surface)
# ---------------------------------------------------------------------------


class HarnessWrappedProgram(dspy.Module):
    """Wraps `InventoryPatrolSkillProgram` so MIPROv2 can drive the harness.

    `self.skill` is exposed as the inner program's `.skill` (a `dspy.Predict`)
    so MIPROv2's `signature_optimizer` finds it and proposes new instruction
    candidates against it. `forward()` delegates to `run_case(program=...)`
    via asyncio so the harness, router, and POST-harness program override
    all execute in one shot.

    Returns a `dspy.Prediction` carrying:
        queried_skus, queried_inventory, alerts,
        routed_skill, routing_failure_mode, tool_call_count
    — exactly the keys the gated metric reads.
    """

    def __init__(
        self,
        inner: InventoryPatrolSkillProgram,
        *,
        llm: BaseChatModel,
        router: SkillRouter | None,
        expected_skill: str = "inventory_patrol",
        per_case_timeout_s: float = 90.0,
    ) -> None:
        super().__init__()
        # MIPROv2 walks `named_predictors()` and recurses into Module-typed
        # attributes. `self.inner` (a Module) gets walked → DSPy finds and
        # surfaces `inner.skill`. We deliberately do NOT also alias the
        # Predict on `self.skill`: that alias survives `__init__` but breaks
        # mid-`compile()` when `BaseModule.deepcopy()` falls back to per-attr
        # copy on un-deepcopyable `_llm`. Once the alias breaks, the saved
        # JSON has TWO predictor entries (`inner.skill` and `skill`) and
        # MIPROv2 wastes half its trial budget optimizing the duplicate.
        self.inner = inner
        self._llm = llm
        self._router = router
        self._expected_skill = expected_skill
        self._per_case_timeout_s = per_case_timeout_s

    @property
    def skill(self) -> dspy.Predict:
        """Read-through alias to the inner Predict for callers that want a
        direct handle (e.g. `compiled.skill.signature.instructions` in the
        report). Deliberately NOT a writable attribute — see __init__."""
        return self.inner.skill

    def forward(
        self,
        user_query: str,
        merchant_state: dict,
        case_id: str | None = None,
    ) -> dspy.Prediction:
        """Run the harness for one (user_query, merchant_state) pair.

        case_id is optional; if absent we synthesize one for trace metadata
        (MIPROv2 calls us with example fields by name, so case_id may be
        passed if the Example has it as an input — for safety we read it
        defensively).
        """
        case = {
            "case_id": case_id or "mipro_candidate_eval",
            "context": {
                "user_query": user_query,
                "merchant_state": merchant_state,
            },
            "expected_skill": self._expected_skill,
        }
        # Pull the program's current description so the router gates against
        # the candidate-under-test, not a stale openclaw frontmatter row.
        program_description = getattr(self.inner, "current_description", None)

        coro = run_case(
            skill_md_text=SKILL_V05_PATH.read_text(encoding="utf-8"),
            case=case,
            llm=self._llm,
            router=self._router,
            expected_skill=self._expected_skill,
            program=self.inner,
            program_description=program_description,
        )
        try:
            pred = asyncio.run(asyncio.wait_for(coro, timeout=self._per_case_timeout_s))
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning("case timeout on %s", case["case_id"])
            pred = {
                "queried_skus": [],
                "queried_inventory": {},
                "alerts": [],
                "tool_call_count": 0,
                "tool_call_trace": [],
                "final_reply": "",
                "routed_skill": None,
                "routing_failure_mode": None,
            }
        return dspy.Prediction(**pred)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _evaluate_on_split(
    program: dspy.Module,
    split: list[dspy.Example],
    *,
    expected_skill: str,
) -> dict[str, Any]:
    """Run `program(**ex.inputs())` over a held-out split, return aggregate stats.

    Reports raw `reporting_metric` averages — NOT used to drive optimization.
    Test-split values must be appended only AFTER MIPROv2 returns its
    `compiled` program (so they cannot leak back into selection).
    """
    rows: list[dict[str, Any]] = []
    for ex in split:
        try:
            pred_obj = program(**ex.inputs())
        except Exception as e:
            logger.warning("eval failed on %s: %s", ex.case_id, e)
            rows.append({"case_id": ex.case_id, "error": str(e)})
            continue
        pred = M._pred_to_dict(pred_obj)  # noqa: SLF001 — same module, deliberate reuse
        gold = dict(ex)
        gold.setdefault("expected_skill", expected_skill)
        rep = reporting_metric(pred, gold)
        rep["case_id"] = ex.case_id
        rep["routed_skill"] = pred.get("routed_skill")
        rep["routing_failure_mode"] = pred.get("routing_failure_mode")
        rows.append(rep)

    scored = [r for r in rows if "training_score" in r]
    if not scored:
        return {"n_total": len(rows), "n_scored": 0, "rows": rows}
    return {
        "n_total": len(rows),
        "n_scored": len(scored),
        "n_errored": len(rows) - len(scored),
        "mean_recall": sum(r["recall"] for r in scored) / len(scored),
        "mean_accuracy": sum(r["accuracy"] for r in scored) / len(scored),
        "mean_training_score": sum(r["training_score"] for r in scored) / len(scored),
        "mean_routing_recall": sum(r["routing_recall"] for r in scored) / len(scored),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Router builder (mirrors run_baseline._build_router_for_version, scoped to v0.5)
# ---------------------------------------------------------------------------


def _build_router(skills_root: Path) -> SkillRouter | None:
    """Build a SkillRouter from openclaw's skills/ dir, with v0.5 swapped in
    as the inventory_patrol candidate.

    None if `skills_root` doesn't exist (test machine without the sibling repo).
    """
    from self_deep_agents.harness.router.skill_router import (
        SkillCandidate,
        discover_candidates,
        parse_frontmatter,
    )

    if not skills_root.is_dir():
        logger.warning("skills_root %s missing — disabling router", skills_root)
        return None
    cands = discover_candidates(skills_root)
    if not cands:
        return None
    fm = parse_frontmatter(SKILL_V05_PATH.read_text(encoding="utf-8")) or {}
    v05_desc = str(fm.get("description") or "巡检必选品库存").strip()
    final = []
    found = False
    for c in cands:
        if c.name == "inventory_patrol":
            final.append(
                SkillCandidate(
                    name="inventory_patrol",
                    description=v05_desc,
                    skill_path=SKILL_V05_PATH,
                )
            )
            found = True
        else:
            final.append(c)
    if not found:
        final.append(
            SkillCandidate(
                name="inventory_patrol",
                description=v05_desc,
                skill_path=SKILL_V05_PATH,
            )
        )
    return SkillRouter(final)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_optimization(args: argparse.Namespace) -> dict[str, Any]:
    """Headless entrypoint: returns a payload dict (also written to disk)."""
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    splits: Splits = load_splits(args.eval_set)
    logger.info("splits sizes: %s", splits.sizes)

    llm = _create_llm(AgentConfig().llm)
    adapter = DspyChatLMAdapter(llm)
    dspy.configure(lm=adapter, cache=args.cache)

    router = None if args.no_router else _build_router(args.skills_root)

    inner = InventoryPatrolSkillProgram()
    student = HarnessWrappedProgram(
        inner,
        llm=llm,
        router=router,
        expected_skill="inventory_patrol",
        per_case_timeout_s=args.per_case_timeout,
    )

    metric = make_routing_gated_metric(
        base_metric=M.training_metric,
        expected_skill="inventory_patrol",
        gate_threshold=args.routing_gate,
    )

    teleprompter = MIPROv2(
        metric=metric,
        num_candidates=args.num_candidates,
        init_temperature=args.init_temperature,
        auto=None,  # explicit num_candidates + num_trials
        seed=args.seed,
        log_dir=str(args.artifact_dir / "mipro_logs"),
        verbose=args.verbose,
    )

    # MIPROv2 default minibatch_size=35; our valset is 9, so clamp.
    val_size = len(splits.val)
    minibatch_size = min(args.minibatch_size, val_size) if args.minibatch else val_size
    compiled = teleprompter.compile(
        student,
        trainset=list(splits.train),
        valset=list(splits.val),
        num_trials=args.num_trials,
        minibatch=args.minibatch,
        minibatch_size=minibatch_size,
        requires_permission_to_run=False,
    )

    compiled_path = args.artifact_dir / "optimized_program.json"
    try:
        compiled.save(str(compiled_path))
    except Exception as e:
        logger.warning("compiled.save failed: %s", e)

    # Final eval on test split (report-only, never feeds back).
    test_report = _evaluate_on_split(
        compiled, list(splits.test), expected_skill="inventory_patrol"
    )

    payload = {
        "config": {
            "num_candidates": args.num_candidates,
            "num_trials": args.num_trials,
            "init_temperature": args.init_temperature,
            "routing_gate": args.routing_gate,
            "minibatch": args.minibatch,
            "seed": args.seed,
            "router_enabled": router is not None,
        },
        "splits_sizes": splits.sizes,
        "compiled_program_path": str(compiled_path),
        "final_test_eval": test_report,
        "final_instructions": compiled.skill.signature.instructions,
        "final_description": getattr(compiled.inner, "current_description", None),
    }
    out_path = args.artifact_dir / "optimization_report.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    logger.info("wrote %s", out_path)
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    parser.add_argument(
        "--no-router",
        action="store_true",
        help="Disable router (fallback path; routing gate becomes vacuous).",
    )
    parser.add_argument("--num-candidates", type=int, default=10)
    parser.add_argument("--num-trials", type=int, default=20)
    parser.add_argument("--init-temperature", type=float, default=1.0)
    parser.add_argument("--routing-gate", type=float, default=1.0)
    parser.add_argument("--minibatch", action="store_true", default=True)
    parser.add_argument("--no-minibatch", dest="minibatch", action="store_false")
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=9,
        help="Cap minibatch size (auto-clamped to len(valset); valset=9 in current splits).",
    )
    parser.add_argument("--per-case-timeout", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--cache", action="store_true", default=True)
    parser.add_argument("--no-cache", dest="cache", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    payload = _run_optimization(args)
    print(json.dumps(payload["config"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["final_test_eval"].get("n_scored"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
