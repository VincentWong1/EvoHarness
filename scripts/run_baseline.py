"""Baseline runner: score v0 and v0.5 SKILL.md on the synthetic eval set.

Usage:
    python scripts/run_baseline.py                  # full synthetic set, both versions
    python scripts/run_baseline.py --limit 10       # smoke: first 10 cases only
    python scripts/run_baseline.py --version v0     # single version

Outputs (under artifacts/skills/inventory_patrol/):
    baseline_v0.json       — per-case rows + aggregate for v0
    baseline_v0.5.json     — same for v0.5
    step_cap.json          — frozen STEP_CAP = median(v0 steps) × 2 (min 1)

Smoke-only guardrails (why this report is NOT Phase F verification):
- Ground truth in eval_set.synthetic.jsonl is synthesized, not pulled from
  business DB at trace ts (progress R4). Absolute recall/accuracy values are
  noise-biased.
- D1.3 fidelity gate still unreachable (layer-2 gap, see mock_fidelity_report.md).
  So the tool-call trace shapes agent sees here still diverge from prod.

Use this script to:
  (a) sanity-check the full pipeline end-to-end with real LLM tokens,
  (b) pin STEP_CAP so the smooth steps_score isn't free-floating,
  (c) get a first read on where v0's known_issues actually bite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from self_deep_agents.adapters import get_adapter
from self_deep_agents.config.models import AgentConfig, LLMConfig
from self_deep_agents.harness.agent import _create_llm
from self_deep_agents.harness.router.skill_router import SkillRouter, discover_candidates
from self_deep_agents.optimizer.adapter import SkillAdapter
from self_deep_agents.optimizer.metrics import framework as MF
from self_deep_agents.optimizer.metrics import inventory_patrol as M  # legacy fallback
from self_deep_agents.optimizer.runners.framework import run_case
from self_deep_agents.optimizer.skill_package import load_skill_text

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

SKILL_V0_PATH = REPO_ROOT / "openclaw_merchant_assistant" / "skills" / "inventory_patrol" / "skill.md"
# v0 lives in a sibling repo on the operator's machine; fall back to the path
# memorized in `reference_openclaw_repo.md` when run from here.
SKILL_V0_ABS = Path("/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md")
SKILL_V05_PATH = REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"
# v2 ships as a *package* (SKILL.md + references/ + examples/ + troubleshooting/);
# load_skill_text(dir) flattens it into one prompt-ready string.
SKILL_V2_PATH = REPO_ROOT / "data" / "inventory_patrol" / "skill_v2"
EVAL_SET_PATH = REPO_ROOT / "data" / "inventory_patrol" / "eval_set.synthetic.jsonl"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "skills" / "inventory_patrol"

# Router candidate set lives in the sibling openclaw repo. We point at the
# whole `skills/` dir so all peer-skill frontmatters are loaded — that's what
# makes adversarial cases like "处理一下未回复的差评" actually exercise the
# router (a v0 inventory_patrol with the wrong description should lose to
# `merchant-negative-review-handle` here).
SKILLS_ROOT = Path("/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills")


def _resolve_skill_md(
    version: str,
    *,
    v1_override: Path | None = None,
    v2_override: Path | None = None,
    v3_override: Path | None = None,
) -> Path:
    if version == "v0":
        if SKILL_V0_ABS.exists():
            return SKILL_V0_ABS
        if SKILL_V0_PATH.exists():
            return SKILL_V0_PATH
        raise FileNotFoundError(
            f"v0 skill.md not found at {SKILL_V0_ABS} or {SKILL_V0_PATH}. "
            "Either clone openclaw_merchant_assistant alongside this repo, "
            "or set the absolute path via --v0-path."
        )
    if version == "v0.5":
        if not SKILL_V05_PATH.exists():
            raise FileNotFoundError(f"v0.5 skill.md missing: {SKILL_V05_PATH}")
        return SKILL_V05_PATH
    if version == "v1":
        # MIPROv2-optimized skill produced by scripts/optimize_inventory_patrol.py
        # → scripts/dump_program_to_skill.py. Path is required (no canonical
        # default — the optimizer is keyed by model and can produce many).
        if v1_override is None:
            raise ValueError("--v1-path is required when --version includes v1")
        if not v1_override.exists():
            raise FileNotFoundError(f"v1 skill.md missing: {v1_override}")
        return v1_override
    if version == "v2":
        # v2 is a *package directory* (SKILL.md + references/ + examples/ +
        # troubleshooting/). load_skill_text(dir) handles flattening at read
        # time. Override allows pointing at experimental packages.
        path = v2_override or SKILL_V2_PATH
        if not path.exists():
            raise FileNotFoundError(f"v2 skill package missing: {path}")
        return path
    if version == "v3":
        # MIPROv2-v3 retrained on syn55+hard_v2=73 case combined set. Path is
        # required (no canonical default — produced per-model in artifacts/).
        if v3_override is None:
            raise ValueError("--v3-path is required when --version=v3")
        if not v3_override.exists():
            raise FileNotFoundError(f"v3 skill.md missing: {v3_override}")
        return v3_override
    raise ValueError(f"Unknown version: {version}")


def _load_eval_set(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"eval set missing: {path}")
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _classify_failure(
    pred: dict[str, Any],
    gold: dict[str, Any],
    error: str | None,
    *,
    adapter: SkillAdapter | None = None,
) -> str:
    """Bucket a case outcome for the aggregate report.

    Heuristic, meant for first-read orientation — NOT a metric. Mirrors the
    categories used in progress doc's Phase F failure attribution.

    Routing failures are checked FIRST so that wrong-skill cases don't show up
    as "recall_miss" (which would mis-attribute the regression to the skill
    body when the real cause is the description / router).

    The CLI-failure detector reads the adapter's recall pred field name to
    decide "didn't query anything"; without an adapter it falls back to the
    inventory_patrol legacy `queried_skus` key (preserves existing behavior
    for callers that don't pass --skill-name).
    """
    if error is not None:
        return "runner_exception"

    # Router-layer outcomes take precedence — the graph never ran here.
    rfm = pred.get("routing_failure_mode")
    if rfm == "wrong_skill_selected":
        return "routing_wrong_skill"
    if rfm == "no_skill_matched":
        return "routing_no_match"

    tool_trace = pred.get("tool_call_trace") or []
    failed = [c for c in tool_trace if c.get("error")]
    if adapter is not None:
        _, recall_pred_field = adapter.recall_fields()
        queried_anything = bool(pred.get(recall_pred_field))
    else:
        queried_anything = bool(pred.get("queried_skus"))
    if failed and not queried_anything:
        # CLI failure the agent didn't recover from
        err0 = failed[0].get("error", "")
        if "124" in err0 or "timeout" in err0:
            return "cli_timeout_unrecovered"
        if "401" in err0:
            return "cli_unauthorized_unrecovered"
        return "cli_error_unrecovered"

    if adapter is not None:
        r = MF.recall_metric(pred, gold, adapter)
        a = MF.accuracy_metric(pred, gold, adapter)
    else:
        r = M.recall_metric(pred, gold)
        a = M.accuracy_metric(pred, gold)
    if r >= 0.999 and a >= 0.999:
        return "ok"
    if r < 0.5:
        return "recall_miss"
    if a < 0.5:
        return "accuracy_miss"
    return "partial_success"


async def _run_one(
    *,
    adapter: SkillAdapter,
    skill_text: str,
    case: dict[str, Any],
    llm: BaseChatModel,
    per_case_timeout_s: float,
    router: SkillRouter | None,
) -> dict[str, Any]:
    """Run one case with a per-case timeout and exception firewall.

    Never raises — failures are captured into the row's `error` field so a
    single bad case can't tank the full run.
    """
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "case_id": case.get("case_id"),
        "error": None,
        "pred": None,
        "report": None,
        "classification": None,
        "wall_ms": None,
    }
    try:
        pred = await asyncio.wait_for(
            run_case(
                adapter=adapter,
                skill_md_text=skill_text,
                case=case,
                llm=llm,
                router=router,
                # expected_skill defaults to case["expected_skill"] inside run_case
            ),
            timeout=per_case_timeout_s,
        )
        row["pred"] = {k: v for k, v in pred.items() if k != "tool_call_trace"}
        gold = dict(adapter.extract_gold(case))
        gold.setdefault("expected_skill", case.get("expected_skill") or adapter.name)
        row["report"] = MF.reporting_metric(pred, gold, adapter)
        row["classification"] = _classify_failure(pred, gold, None, adapter=adapter)
    except asyncio.TimeoutError:
        row["error"] = f"per_case_timeout ({per_case_timeout_s}s)"
        row["classification"] = "runner_timeout"
    except Exception as exc:  # noqa: BLE001 — tabulate instead of crashing
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["classification"] = "runner_exception"
        row["traceback"] = traceback.format_exc(limit=3)
    row["wall_ms"] = int((time.perf_counter() - t0) * 1000)
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean recall/accuracy/training + median steps, plus failure histogram."""
    ok_rows = [r for r in rows if r["report"] is not None]
    recalls = [r["report"]["recall"] for r in ok_rows]
    accuracies = [r["report"]["accuracy"] for r in ok_rows]
    trainings = [r["report"]["training_score"] for r in ok_rows]
    steps = [r["report"]["steps"] for r in ok_rows]
    classes = Counter(r["classification"] for r in rows)
    return {
        "n_total": len(rows),
        "n_scored": len(ok_rows),
        "n_errored": len(rows) - len(ok_rows),
        "mean_recall": statistics.fmean(recalls) if recalls else None,
        "mean_accuracy": statistics.fmean(accuracies) if accuracies else None,
        "mean_training_score": statistics.fmean(trainings) if trainings else None,
        "median_steps": statistics.median(steps) if steps else None,
        "p90_steps": _percentile(steps, 90) if steps else None,
        "failure_attribution": dict(classes.most_common()),
    }


def _percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def _run_version(
    *,
    adapter: SkillAdapter,
    version: str,
    skill_text: str,
    cases: list[dict[str, Any]],
    llm: BaseChatModel,
    per_case_timeout_s: float,
    router: SkillRouter | None,
) -> dict[str, Any]:
    logger.info("running baseline for %s on %d cases", version, len(cases))
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        row = await _run_one(
            adapter=adapter,
            skill_text=skill_text,
            case=case,
            llm=llm,
            per_case_timeout_s=per_case_timeout_s,
            router=router,
        )
        rows.append(row)
        if i % 5 == 0 or i == len(cases):
            logger.info("  [%s] %d/%d done (last: %s)", version, i, len(cases), row["classification"])
    return {
        "version": version,
        "aggregate": _aggregate(rows),
        "rows": rows,
    }


def _build_router_for_version(
    skills_root: Path,
    version: str,
    target_skill_path: Path,
    *,
    expected_skill: str = "inventory_patrol",
    fallback_description: str = "巡检必选品库存",
) -> SkillRouter | None:
    """Build a router whose `<expected_skill>` candidate uses the version under test.

    The openclaw repo always ships v0; if we want the router to "see" v0.5's
    description on the v0.5 run, we have to swap the skill_path on that single
    candidate. All other peer-skill candidates pass through unchanged.

    `expected_skill` is the frontmatter `name` of the target skill (e.g.
    "inventory_patrol"). Defaults to inventory_patrol for back-compat;
    callers passing `--skill-name` resolve it from `adapter.name`.

    Returns None if `skills_root` doesn't exist (e.g. test machine missing the
    sibling repo). The runner falls back to no-router behavior in that case,
    which is what existing baselines did.
    """
    if not skills_root.is_dir():
        logger.warning(
            "skills root %s missing — running %s WITHOUT router (no-router baseline)",
            skills_root,
            version,
        )
        return None
    cands = discover_candidates(skills_root)
    if not cands:
        logger.warning("no candidates discovered under %s — disabling router", skills_root)
        return None
    swapped = []
    for c in cands:
        if c.name == expected_skill:
            from self_deep_agents.harness.router.skill_router import SkillCandidate
            swapped.append(
                SkillCandidate(
                    name=c.name,
                    description=c.description,
                    skill_path=target_skill_path,
                )
            )
        else:
            swapped.append(c)
    # Did we find expected_skill at all? If not, append the version under test
    # so it's at least in the candidate set.
    if not any(c.name == expected_skill for c in swapped):
        from self_deep_agents.harness.router.skill_router import (
            SkillCandidate,
            parse_frontmatter,
        )
        # load_skill_text handles both flat .md files and v2 package dirs;
        # the loader puts SKILL.md body first, so frontmatter sits at line 1.
        fm = parse_frontmatter(load_skill_text(target_skill_path)) or {}
        desc = fm.get("description", fallback_description)
        swapped.append(
            SkillCandidate(
                name=expected_skill,
                description=str(desc),
                skill_path=target_skill_path,
            )
        )
    # For v0.5 we want the *new* description in the router prompt, so re-parse
    # the frontmatter from the path under test rather than trust the openclaw
    # candidate row (which is always v0's description).
    final = []
    for c in swapped:
        if c.name == expected_skill:
            from self_deep_agents.harness.router.skill_router import (
                SkillCandidate,
                parse_frontmatter,
            )
            fm = parse_frontmatter(load_skill_text(target_skill_path)) or {}
            desc = fm.get("description") or c.description
            final.append(
                SkillCandidate(
                    name=expected_skill,
                    description=str(desc).strip(),
                    skill_path=target_skill_path,
                )
            )
        else:
            final.append(c)
    return SkillRouter(final)


def _pin_step_cap(v0_report: dict[str, Any], out_path: Path) -> int:
    """STEP_CAP = median(v0 steps) × 2, min 1. Written once; idempotent."""
    median = v0_report["aggregate"].get("median_steps") or 0
    step_cap = max(1, int(round(median * 2)))
    payload = {
        "step_cap": step_cap,
        "source": "baseline_v0",
        "median_steps_v0": median,
        "formula": "max(1, round(median_steps_v0 * 2))",
        "note": (
            "Smoke-only baseline (synthetic GT, layer-2 mock gap). Re-run once "
            "real Langfuse traces + business DB GT are online before Phase F."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return step_cap


def _dump(report: dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))


def _build_llm() -> BaseChatModel:
    """Construct LLM from env (SDA_LLM__*) / defaults.

    `LLMConfig` itself is a plain BaseModel — env reading lives on `AgentConfig`
    (which has `env_prefix="SDA_"` + nested delimiter "__"), so we pull through
    the parent. `SDA_LLM__PROVIDER=modelserver` etc. is the entry point.
    """
    cfg: LLMConfig = AgentConfig().llm
    return _create_llm(cfg)


async def main_async(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        choices=["v0", "v0.5", "v1", "v2", "v3", "both"],
        default="both",
        help="`both` runs v0+v0.5 (legacy default). Pass `v1` to score a "
        "MIPROv2-optimized SKILL.md via --v1-path. Pass `v2` to score the "
        "skill *package* (default `data/inventory_patrol/skill_v2/`, "
        "override via --v2-path). Pass `v3` to score the MIPROv2-v3 "
        "(retrained on syn55+hard_v2 combined set) flat SKILL.md via "
        "--v3-path.",
    )
    parser.add_argument(
        "--v1-path",
        type=Path,
        default=None,
        help="Required when --version=v1. Path to the optimized SKILL.md "
        "produced by scripts/dump_program_to_skill.py.",
    )
    parser.add_argument(
        "--v2-path",
        type=Path,
        default=None,
        help="Override v2 skill package directory (default: "
        "data/inventory_patrol/skill_v2/). Must be a dir containing SKILL.md.",
    )
    parser.add_argument(
        "--v3-path",
        type=Path,
        default=None,
        help="Required when --version=v3. Path to the MIPROv2-v3 optimized "
        "SKILL.md produced by scripts/dump_program_to_skill.py against the "
        "combined eval set.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke: only run first N cases")
    parser.add_argument("--per-case-timeout", type=float, default=60.0)
    parser.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument(
        "--skills-root",
        type=Path,
        default=SKILLS_ROOT,
        help="Path to openclaw skills/ dir for router candidate set. Pass a "
        "non-existent path to disable router (legacy no-router baseline).",
    )
    parser.add_argument(
        "--no-router",
        action="store_true",
        help="Skip router entirely — old behavior where SKILL.md is jammed in "
        "as system prompt unconditionally.",
    )
    parser.add_argument(
        "--skill-name",
        default="inventory_patrol",
        help="Adapter name (resolves the SkillAdapter for metrics + runner). "
        "Defaults to inventory_patrol for backward compat. Pass another name "
        "to score a different skill via its registered adapter.",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    adapter = get_adapter(args.skill_name)
    logger.info("using adapter %r (from --skill-name=%s)", adapter.name, args.skill_name)

    cases = _load_eval_set(args.eval_set)
    if args.limit:
        cases = cases[: args.limit]
    logger.info("loaded %d cases from %s", len(cases), args.eval_set)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    llm = _build_llm()

    versions = ["v0", "v0.5"] if args.version == "both" else [args.version]
    reports: dict[str, dict[str, Any]] = {}
    for v in versions:
        skill_path = _resolve_skill_md(
            v,
            v1_override=args.v1_path,
            v2_override=args.v2_path,
            v3_override=args.v3_path,
        )
        # Polymorphic load: flat .md → read_text; package dir → flatten
        # SKILL.md + sub-files. Same string is then fed to pm.set_inline.
        skill_text = load_skill_text(skill_path)
        if args.no_router:
            router = None
        else:
            router = _build_router_for_version(
                args.skills_root,
                v,
                skill_path,
                expected_skill=adapter.name,
            )
        report = await _run_version(
            adapter=adapter,
            version=v,
            skill_text=skill_text,
            cases=cases,
            llm=llm,
            per_case_timeout_s=args.per_case_timeout,
            router=router,
        )
        reports[v] = report
        _dump(report, args.artifact_dir / f"baseline_{v}.json")

    # Pin STEP_CAP iff v0 was run (else we have no anchor)
    if "v0" in reports:
        step_cap = _pin_step_cap(reports["v0"], args.artifact_dir / "step_cap.json")
        logger.info("pinned STEP_CAP = %d (median_steps_v0 × 2)", step_cap)

    # Terminal summary
    for v, rep in reports.items():
        agg = rep["aggregate"]
        print(
            f"\n== {v} =="
            f"\n  scored: {agg['n_scored']}/{agg['n_total']} (errors: {agg['n_errored']})"
            f"\n  recall: {agg['mean_recall']}"
            f"\n  accuracy: {agg['mean_accuracy']}"
            f"\n  training_score: {agg['mean_training_score']}"
            f"\n  steps (median/p90): {agg['median_steps']} / {agg['p90_steps']}"
            f"\n  failure_attribution: {agg['failure_attribution']}"
        )
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
