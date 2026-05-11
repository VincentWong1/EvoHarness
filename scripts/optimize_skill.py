"""Generic MIPROv2-driven SKILL.md optimizer for any adapter (Stage C1).

Pipeline:
    adapter = get_adapter(skill_name)                    # resolve via registry
    skill_md_text = load_skill_text(skill_pkg)           # file or dir
    splits = adapter.load_splits(samples_path)           # 50/25/25 stratified
    llm = _create_llm(AgentConfig().llm)                 # ONE BaseChatModel
    dspy.configure(lm=DspyChatLMAdapter(llm), cache=True)
    program = HarnessWrappedProgram(adapter, skill_md_text, llm, router)
    metric = make_routing_gated_metric(adapter=adapter)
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

If --no-mipro is set, skip the compile() call and jump straight to baseline eval
(useful for smoke-testing the harness + diff + verification plumbing).

Adapter resolution:
    skill_name → ADAPTER_REGISTRY[skill_name]
    → skill-specific metric, runner, dataset, program via the adapter

skill_pkg resolution:
    If --skill-pkg is a file: load it as skill_md_text
    If --skill-pkg is a dir: use skill_package.py polymorphic loader
    If --skill-pkg is omitted: use adapter.default_eval_set_path() fallback
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import dspy
from dspy.teleprompt import MIPROv2
from langchain_core.language_models import BaseChatModel

from self_deep_agents.adapters import get_adapter
from self_deep_agents.config.models import AgentConfig
from self_deep_agents.harness.agent import _create_llm
from self_deep_agents.harness.router.skill_router import SkillRouter
from self_deep_agents.llm.dspy_adapter import DspyChatLMAdapter
from self_deep_agents.optimizer.adapter import SkillAdapter
from self_deep_agents.optimizer.datasets.framework import (
    load_splits as load_splits_framework,
)
from self_deep_agents.optimizer.metrics.framework import (
    _pred_to_dict,
    make_routing_gated_metric,
    reporting_metric,
)
from self_deep_agents.optimizer.programs.framework import make_dspy_program
from self_deep_agents.optimizer.runners.framework import run_case
from self_deep_agents.optimizer.skill_package import load_skill_text

logger = logging.getLogger(__name__)


# Sibling-script entrypoint loaders. We load by file path rather than package
# import because `scripts/` is not importable (it has no __init__.py and lives
# outside the package root). Each helper caches the loaded module.
_SCRIPT_DIR = Path(__file__).resolve().parent


def _load_sibling_script(name: str) -> Any:
    """Load `scripts/<name>.py` as a module and return it."""
    path = _SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_sibling_{name}", path)
    assert spec and spec.loader, f"could not spec {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_sibling_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SKILLS_ROOT = Path(
    "/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills"
)


# ---------------------------------------------------------------------------
# Harness-wrapped program (MIPROv2's optimization surface)
# ---------------------------------------------------------------------------


class HarnessWrappedProgram(dspy.Module):
    """Wraps a SkillProgram so MIPROv2 can drive the harness.

    `self.skill` is exposed as the inner program's `.skill` (a `dspy.Predict`)
    so MIPROv2's `signature_optimizer` finds it and proposes new instruction
    candidates against it. `forward()` delegates to `run_case(adapter=...)`
    via asyncio so the harness, router, and POST-harness program override
    all execute in one shot.

    Returns a `dspy.Prediction` carrying the adapter's output fields plus
    routed_skill, routing_failure_mode, tool_call_count — exactly the keys
    the gated metric reads.
    """

    def __init__(
        self,
        inner: dspy.Module,
        *,
        adapter: SkillAdapter,
        skill_md_text: str,
        llm: BaseChatModel,
        router: SkillRouter | None,
        per_case_timeout_s: float = 90.0,
    ) -> None:
        super().__init__()
        self.inner = inner
        self._adapter = adapter
        self._skill_md_text = skill_md_text
        self._llm = llm
        self._router = router
        self._per_case_timeout_s = per_case_timeout_s

    @property
    def skill(self) -> dspy.Predict:
        """Read-through alias to the inner Predict for callers that want a
        direct handle (e.g. `compiled.skill.signature.instructions` in the
        report). Deliberately NOT a writable attribute — see __init__."""
        return self.inner.skill

    def forward(self, **inputs: Any) -> dspy.Prediction:
        """Run the harness for one case.

        Expects inputs matching the adapter's input field names
        (e.g. user_query, merchant_state for inventory_patrol).
        case_id is optional; if absent we synthesize one for trace metadata.
        """
        case_id = inputs.pop("case_id", None)
        case = {
            "case_id": case_id or "mipro_candidate_eval",
            "context": inputs,
        }
        # Pull the program's current description so the router gates against
        # the candidate-under-test, not a stale openclaw frontmatter row.
        program_description = getattr(self.inner, "current_description", None)

        coro = run_case(
            adapter=self._adapter,
            skill_md_text=self._skill_md_text,
            case=case,
            llm=self._llm,
            router=self._router,
            program=self.inner,
            program_description=program_description,
        )
        try:
            pred = asyncio.run(
                asyncio.wait_for(coro, timeout=self._per_case_timeout_s)
            )
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning("case timeout on %s", case["case_id"])
            # Vacuous pred: empty values for adapter pred fields + null framework keys.
            _, recall_pred_field = self._adapter.recall_fields()
            _, accuracy_pred_field = self._adapter.accuracy_fields()
            pred = {
                recall_pred_field: [],
                accuracy_pred_field: {},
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
    adapter: SkillAdapter,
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
        # pred_obj is a dspy.Prediction returned by HarnessWrappedProgram.forward,
        # which already called adapter.extract_pred() inside run_case. Coerce to
        # dict via framework's allowlist (which reads adapter.{recall,accuracy}_fields).
        pred = _pred_to_dict(pred_obj, adapter)
        gold = dict(ex)
        # Ensure expected_skill is set (adapter should provide a default).
        gold.setdefault("expected_skill", adapter.name)
        rep = reporting_metric(pred, gold, adapter)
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
# Router builder (generic, skill-agnostic)
# ---------------------------------------------------------------------------


def _build_router(adapter: SkillAdapter, skills_root: Path) -> SkillRouter | None:
    """Build a SkillRouter from openclaw's skills/ dir.

    Swaps in the adapter's default skill package as the candidate for
    adapter.name.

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

    default_path = adapter.default_eval_set_path()
    if not default_path or not default_path.exists():
        logger.warning(
            "adapter %s has no default skill package — disabling router", adapter.name
        )
        return None

    cands = discover_candidates(skills_root)
    if not cands:
        return None

    fm = parse_frontmatter(default_path.read_text(encoding="utf-8")) or {}
    adapter_desc = str(fm.get("description") or adapter.name).strip()
    final = []
    found = False
    for c in cands:
        if c.name == adapter.name:
            final.append(
                SkillCandidate(
                    name=adapter.name,
                    description=adapter_desc,
                    skill_path=default_path,
                )
            )
            found = True
        else:
            final.append(c)
    if not found:
        final.append(
            SkillCandidate(
                name=adapter.name,
                description=adapter_desc,
                skill_path=default_path,
            )
        )
    return SkillRouter(final)


# ---------------------------------------------------------------------------
# Pipeline orchestration helpers (Stage D1)
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str | None:
    """Hex SHA-256 of a file (or None if missing)."""
    if not path or not path.exists():
        return None
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError as e:
        logger.warning("hash failed for %s: %s", path, e)
        return None
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("ascii").strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def _count_jsonl_rows(path: Path) -> int:
    """Count non-blank lines in a JSONL file (cheap row count)."""
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _maybe_expand_samples(
    *,
    skill_name: str,
    samples: Path,
    artifact_dir: Path,
    expand_threshold: int,
    expand_target: int,
    seed: int,
) -> Path:
    """If samples row count is below threshold, expand to target via expand_samples.

    Returns the path to use for splits (either the original or the expanded file).
    """
    n = _count_jsonl_rows(samples)
    if n >= expand_threshold:
        logger.info("samples count %d ≥ threshold %d — skipping expansion", n, expand_threshold)
        return samples

    expanded_path = artifact_dir / "expanded_samples.jsonl"
    logger.info(
        "samples count %d < threshold %d, invoking expand_samples.py to reach %d",
        n, expand_threshold, expand_target,
    )
    expand_mod = _load_sibling_script("expand_samples")
    rc = expand_mod.main([
        "--skill-name", skill_name,
        "--seed-cases", str(samples),
        "--output", str(expanded_path),
        "--n", str(expand_target),
        "--seed", str(seed),
    ])
    if rc != 0 or not expanded_path.exists():
        logger.warning("expansion failed (rc=%s); falling back to original samples", rc)
        return samples
    return expanded_path


def _dump_optimized_skill(
    *,
    program_json: Path,
    output: Path,
    base_skill_md: Path | None,
) -> Path | None:
    """Render optimized SKILL.md from compiled program + base frontmatter.

    Currently relies on dump_program_to_skill which assumes a flat .md base.
    Returns None when base_skill_md is missing or is a directory (skill package).
    """
    if base_skill_md is None or not base_skill_md.is_file():
        logger.warning(
            "base_skill_md=%s is not a flat .md file — skipping optimized SKILL.md dump",
            base_skill_md,
        )
        return None
    dump_mod = _load_sibling_script("dump_program_to_skill")
    examples_out = output.parent / "examples" / "sample.md"
    try:
        out_path = dump_mod.dump(
            program_json=program_json,
            output=output,
            skill_v05_path=base_skill_md,
            include_demos=False,
            examples_out=examples_out,
        )
        return out_path
    except Exception as e:  # dump_program_to_skill is inventory_patrol-flavored
        logger.warning("dump_program_to_skill failed: %s", e)
        return None


async def _run_baseline(
    *,
    skill_name: str,
    eval_set: Path,
    artifact_dir: Path,
    version: str,
    skill_md_override: Path | None = None,
    no_router: bool = False,
) -> Path | None:
    """Invoke run_baseline.main_async for one version, return baseline JSON path.

    Writes to <artifact_dir>/baseline_<version>.json on success.
    """
    rb_mod = _load_sibling_script("run_baseline")
    argv = [
        "--skill-name", skill_name,
        "--version", version,
        "--eval-set", str(eval_set),
        "--artifact-dir", str(artifact_dir),
    ]
    if skill_md_override is not None:
        # run_baseline uses --v1-path for "arbitrary optimized SKILL.md" — only
        # valid when version=v1 (or v3, but v1 is the standard slot).
        argv += ["--v1-path", str(skill_md_override)]
    if no_router:
        argv += ["--no-router"]
    try:
        rc = await rb_mod.main_async(argv)
    except Exception as e:
        logger.warning("run_baseline failed for version=%s: %s", version, e)
        return None
    if rc != 0:
        logger.warning("run_baseline returned rc=%s for version=%s", rc, version)
        return None
    out = artifact_dir / f"baseline_{version}.json"
    return out if out.exists() else None


def _run_diff(
    *,
    skill_name: str,
    reports: list[tuple[str, Path]],
    skill_paths: list[tuple[str, Path]],
    artifact_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Invoke diff_skill.main with the given reports + skill files.

    Returns (diff_summary.md, diff_summary.json) paths.
    """
    diff_mod = _load_sibling_script("diff_skill")
    argv = [
        "--artifact-dir", str(artifact_dir),
        "--skill-name", skill_name,
    ]
    for v, p in reports:
        argv += ["--report", f"{v}={p}"]
    for v, p in skill_paths:
        argv += ["--skill", f"{v}={p}"]
    rc = diff_mod.main(argv)
    if rc != 0:
        logger.warning("diff_skill returned rc=%s", rc)
        return None, None
    md = artifact_dir / "diff_summary.md"
    js = artifact_dir / "diff_summary.json"
    return (md if md.exists() else None, js if js.exists() else None)


def _run_cluster(
    *,
    skill_name: str,
    baseline_paths: list[Path],
    output: Path,
) -> Path | None:
    cluster_mod = _load_sibling_script("cluster_failure_modes")
    argv = ["--skill-name", skill_name, "--output", str(output), "--baseline-reports"]
    argv += [str(p) for p in baseline_paths]
    try:
        rc = cluster_mod.main(argv)
    except Exception as e:
        logger.warning("cluster_failure_modes failed: %s", e)
        return None
    if rc != 0:
        logger.warning("cluster_failure_modes returned rc=%s", rc)
        return None
    return output if output.exists() else None


def _render_verification(
    *,
    skill_name: str,
    diff_json: Path,
    cluster_json: Path | None,
    output: Path,
) -> Path | None:
    rv_mod = _load_sibling_script("render_verification_report")
    argv = [
        "--diff-json", str(diff_json),
        "--output", str(output),
        "--skill-name", skill_name,
    ]
    if cluster_json:
        argv += ["--cluster-json", str(cluster_json)]
    try:
        rc = rv_mod.main(argv)
    except Exception as e:
        logger.warning("render_verification_report failed: %s", e)
        return None
    if rc != 0:
        logger.warning("render_verification_report returned rc=%s", rc)
        return None
    return output if output.exists() else None


def _write_provenance(
    *,
    artifact_dir: Path,
    args: argparse.Namespace,
    skill_pkg_path: Path | None,
    samples_used: Path,
    samples_original: Path,
    artifacts: dict[str, Path | None],
) -> Path:
    payload = {
        "git_sha": _git_sha(),
        "skill_name": args.skill_name,
        "skill_pkg_input": str(skill_pkg_path) if skill_pkg_path else None,
        "skill_pkg_input_hash": _file_sha256(skill_pkg_path) if skill_pkg_path and skill_pkg_path.is_file() else None,
        "samples_input": str(samples_original),
        "samples_input_hash": _file_sha256(samples_original),
        "samples_used": str(samples_used),
        "samples_used_hash": _file_sha256(samples_used),
        "expanded": samples_used != samples_original,
        "mipro_config": {
            "num_candidates": args.num_candidates,
            "num_trials": args.num_trials,
            "init_temperature": args.init_temperature,
            "routing_gate": args.routing_gate,
            "minibatch": args.minibatch,
            "minibatch_size": args.minibatch_size,
            "seed": args.seed,
            "enabled": not args.no_mipro,
        },
        "artifacts": {k: (str(v) if v else None) for k, v in artifacts.items()},
    }
    out = artifact_dir / "provenance.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_optimization(args: argparse.Namespace) -> dict[str, Any]:
    """Headless entrypoint: returns a payload dict (also written to disk)."""
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    # Resolve adapter and load skill package.
    adapter = get_adapter(args.skill_name)
    if args.skill_pkg:
        skill_md_text = load_skill_text(args.skill_pkg)
    else:
        default_path = adapter.default_eval_set_path()
        if not default_path:
            raise ValueError(
                f"adapter {args.skill_name} has no default skill package "
                "and --skill-pkg not provided"
            )
        skill_md_text = load_skill_text(default_path)

    # Stage D2: sparse-sample auto-expansion. Replaces args.samples in-place so
    # everything downstream (splits, baseline eval, provenance) sees the expanded
    # set. The original path is kept in `samples_original` for provenance.
    samples_original = args.samples
    args.samples = _maybe_expand_samples(
        skill_name=args.skill_name,
        samples=args.samples,
        artifact_dir=args.artifact_dir,
        expand_threshold=args.expand_threshold,
        expand_target=args.expand_target,
        seed=args.seed,
    )

    # Load splits using the adapter.
    splits = load_splits_framework(adapter, args.samples)
    logger.info("splits sizes: %s", splits.sizes)

    llm = _create_llm(AgentConfig().llm)
    dspy_adapter = DspyChatLMAdapter(llm)
    dspy.configure(lm=dspy_adapter, cache=args.cache)

    router = None if args.no_router else _build_router(adapter, args.skills_root)

    # Build the inner program using the adapter.
    inner = make_dspy_program(adapter, skill_md_text)
    student = HarnessWrappedProgram(
        inner,
        adapter=adapter,
        skill_md_text=skill_md_text,
        llm=llm,
        router=router,
        per_case_timeout_s=args.per_case_timeout,
    )

    metric = make_routing_gated_metric(
        adapter=adapter,
        gate_threshold=args.routing_gate,
    )

    # --no-mipro branch: skip optimization, jump to baseline + diff.
    if args.no_mipro:
        logger.info("--no-mipro: skipping MIPROv2 compilation, running baseline eval")
        compiled = student
        compiled_path = None
    else:
        teleprompter = MIPROv2(
            metric=metric,
            num_candidates=args.num_candidates,
            init_temperature=args.init_temperature,
            auto=None,  # explicit num_candidates + num_trials
            seed=args.seed,
            log_dir=str(args.artifact_dir / "mipro_logs"),
            verbose=args.verbose,
        )

        # MIPROv2 default minibatch_size=35; clamp to valset size.
        val_size = len(splits.val)
        minibatch_size = (
            min(args.minibatch_size, val_size) if args.minibatch else val_size
        )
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
    test_report = _evaluate_on_split(compiled, list(splits.test), adapter=adapter)

    payload = {
        "config": {
            "skill_name": args.skill_name,
            "skill_pkg": str(args.skill_pkg) if args.skill_pkg else None,
            "samples": str(args.samples),
            "num_candidates": args.num_candidates,
            "num_trials": args.num_trials,
            "init_temperature": args.init_temperature,
            "routing_gate": args.routing_gate,
            "minibatch": args.minibatch,
            "seed": args.seed,
            "router_enabled": router is not None,
            "mipro_enabled": not args.no_mipro,
        },
        "splits_sizes": splits.sizes,
        "compiled_program_path": str(compiled_path) if compiled_path else None,
        "final_test_eval": test_report,
        "final_instructions": compiled.skill.signature.instructions,
        "final_description": getattr(compiled.inner, "current_description", None),
    }
    out_path = args.artifact_dir / "optimization_report.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    logger.info("wrote %s", out_path)

    # ----- Stage D1 post-MIPRO orchestration -----
    # Render optimized SKILL.md, run baseline for both versions, diff, cluster,
    # render verification report, write provenance. Each step is best-effort —
    # failures are logged and the pipeline continues so partial artifacts still
    # land on disk.
    artifacts: dict[str, Path | None] = {
        "optimization_report": out_path,
        "compiled_program": compiled_path,
    }

    optimized_skill_md: Path | None = None
    if args.skip_baseline_diff:
        logger.info("--skip-baseline-diff: skipping baseline/diff/cluster/render")
    else:
        # 1. Dump optimized SKILL.md (only when we have a real compiled program
        #    AND the base skill_pkg is a flat .md — dump_program_to_skill is
        #    inventory_patrol-flavored and assumes flat frontmatter).
        if compiled_path is not None and args.skill_pkg is not None:
            optimized_skill_md = _dump_optimized_skill(
                program_json=compiled_path,
                output=args.artifact_dir / "optimized_skill.md",
                base_skill_md=args.skill_pkg if args.skill_pkg.is_file() else None,
            )
        artifacts["optimized_skill_md"] = optimized_skill_md

        # 2. Baselines: one for the input skill_pkg ("baseline" version), one for
        #    the optimized SKILL.md ("optimized" version). The optimized arm is
        #    only run when we actually produced a SKILL.md to score.
        # Note: run_baseline only knows the {v0, v0.5, v1, v2, v3} version slots.
        # We map: baseline_version -> args.baseline_version (default v0.5),
        #        optimized -> v1 with --v1-path=<optimized_skill.md>.
        baseline_path = asyncio.run(_run_baseline(
            skill_name=args.skill_name,
            eval_set=args.samples,
            artifact_dir=args.artifact_dir,
            version=args.baseline_version,
            no_router=args.no_router,
        ))
        artifacts["baseline_input"] = baseline_path

        optimized_path: Path | None = None
        if optimized_skill_md is not None:
            optimized_path = asyncio.run(_run_baseline(
                skill_name=args.skill_name,
                eval_set=args.samples,
                artifact_dir=args.artifact_dir,
                version="v1",
                skill_md_override=optimized_skill_md,
                no_router=args.no_router,
            ))
            # Rename to baseline_optimized.json so diff_skill picks it up clearly.
            if optimized_path is not None:
                renamed = args.artifact_dir / "baseline_optimized.json"
                optimized_path.rename(renamed)
                optimized_path = renamed
        artifacts["baseline_optimized"] = optimized_path

        # 3. Diff (only when at least one baseline arm succeeded).
        diff_md: Path | None = None
        diff_json: Path | None = None
        diff_reports: list[tuple[str, Path]] = []
        diff_skills: list[tuple[str, Path]] = []
        if baseline_path is not None:
            diff_reports.append((args.baseline_version, baseline_path))
            if args.skill_pkg and args.skill_pkg.is_file():
                diff_skills.append((args.baseline_version, args.skill_pkg))
        if optimized_path is not None:
            diff_reports.append(("optimized", optimized_path))
            if optimized_skill_md is not None:
                diff_skills.append(("optimized", optimized_skill_md))
        if diff_reports:
            diff_md, diff_json = _run_diff(
                skill_name=args.skill_name,
                reports=diff_reports,
                skill_paths=diff_skills,
                artifact_dir=args.artifact_dir,
            )
        artifacts["diff_md"] = diff_md
        artifacts["diff_json"] = diff_json

        # 4. Cluster failure modes (needs ≥1 baseline report).
        cluster_path: Path | None = None
        baseline_paths_for_cluster = [p for _, p in diff_reports]
        if baseline_paths_for_cluster:
            cluster_path = _run_cluster(
                skill_name=args.skill_name,
                baseline_paths=baseline_paths_for_cluster,
                output=args.artifact_dir / "failure_taxonomy.json",
            )
        artifacts["failure_taxonomy"] = cluster_path

        # 5. Verification HTML (needs diff_json).
        verification_html: Path | None = None
        if diff_json is not None:
            verification_html = _render_verification(
                skill_name=args.skill_name,
                diff_json=diff_json,
                cluster_json=cluster_path,
                output=args.artifact_dir / "verification_report.html",
            )
        artifacts["verification_report_html"] = verification_html

    # 6. Provenance always (last, so artifact paths are final).
    provenance_path = _write_provenance(
        artifact_dir=args.artifact_dir,
        args=args,
        skill_pkg_path=args.skill_pkg,
        samples_used=args.samples,
        samples_original=samples_original,
        artifacts=artifacts,
    )
    artifacts["provenance"] = provenance_path

    payload["pipeline_artifacts"] = {k: (str(v) if v else None) for k, v in artifacts.items()}
    # Re-write optimization_report.json so it carries the artifact map.
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill-name",
        required=True,
        help="Skill name to resolve from ADAPTER_REGISTRY (e.g. 'inventory_patrol').",
    )
    parser.add_argument(
        "--skill-pkg",
        type=Path,
        default=None,
        help="Path to skill package (file or dir). If omitted, uses adapter default.",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="Path to eval set samples (JSONL).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="Directory to write optimization artifacts.",
    )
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
        help="Cap minibatch size (auto-clamped to len(valset)).",
    )
    parser.add_argument("--per-case-timeout", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--cache", action="store_true", default=True)
    parser.add_argument("--no-cache", dest="cache", action="store_false")
    parser.add_argument(
        "--no-mipro",
        action="store_true",
        help="Skip MIPROv2 compilation; run baseline eval only (smoke test).",
    )
    parser.add_argument(
        "--expand-threshold",
        type=int,
        default=0,
        help="If --samples row count is below this, auto-invoke expand_samples "
        "to reach --expand-target. Default 0 disables auto-expansion.",
    )
    parser.add_argument(
        "--expand-target",
        type=int,
        default=50,
        help="Target row count when auto-expansion fires.",
    )
    parser.add_argument(
        "--baseline-version",
        default="v0.5",
        help="run_baseline --version slot for the input skill_pkg arm "
        "(must be one of v0/v0.5/v1/v2/v3). Default v0.5.",
    )
    parser.add_argument(
        "--skip-baseline-diff",
        action="store_true",
        help="Skip the post-MIPRO baseline/diff/cluster/render orchestration. "
        "Used by unit tests and for fast iteration on the optimization step.",
    )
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
    n_scored = payload["final_test_eval"].get("n_scored", 0)
    print(json.dumps(n_scored, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
