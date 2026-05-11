"""F1 — three-way diff harness for inventory_patrol skill versions.

Inputs: per-version baseline reports written by `run_baseline_via_claude_cli.py`
(or future `run_baseline.py`). Each is a JSON shaped:

    {
        "version": "v0",
        "skill_path": "...",
        "model": "sonnet",
        "aggregate": {... pre-aggregated convenience fields ...},
        "rows": [
            {
                "case_id": "...",
                "report": {"recall": 1.0, "accuracy": 1.0, "steps": 2,
                           "steps_score": 0.5, "training_score": ...},
                "classification": "ok" | "cli_timeout_unrecovered" | ...,
                ...
            },
            ...
        ],
    }

Output:
- `<artifact-dir>/diff_summary.json` — point estimate + 95% bootstrap CI per
  metric per version, plus pairwise deltas and a verdict against the F3 hard
  gate (recall ≥ 0.98 AND accuracy ≥ 0.98).
- `<artifact-dir>/diff_summary.md` — same data rendered as a human-readable
  table, plus unified diffs between consecutive skill versions.

Phase F bookkeeping (per progress doc):
- F1: this file (skeleton; v1 slot wired but defaults to optional).
- F2: unified diff embedded in the .md output.
- F3: hard gate is **warn-only** at this stage — Phase F formal verification
  will gate on it explicitly when the real eval set + v1 artifact land.
- F4/F5: failure-mode and known-issue accounting are TODOs flagged in the md.

C6 (`bootstrap_ci`) lives in this module so F1 can consume it directly without
adding another module just for one pure helper.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import random
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from self_deep_agents.optimizer.skill_package import load_skill_text

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "skills" / "inventory_patrol"

# F3 hard-gate thresholds (per project memory: recall ≥ 0.98, accuracy ≥ 0.98
# updated 2026-04-29 from the original 0.95).
HARD_GATE_RECALL = 0.98
HARD_GATE_ACCURACY = 0.98

# Metrics included in the diff table. Order matters — it's the column order in
# the rendered markdown. `routing_recall` lives alongside `recall` (not folded
# into training_score) so the diff shows skill-body quality and router-quality
# as separate axes; mixing them would hide regressions on either side.
SCORE_METRICS: tuple[str, ...] = (
    "recall",
    "accuracy",
    "training_score",
    "steps",
    "routing_recall",
)


# ---------------------------------------------------------------------------
# C6 — bootstrap CI
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    statistic: Callable[[Sequence[float]], float] = statistics.fmean,
) -> tuple[float | None, float | None, float | None]:
    """Percentile-bootstrap CI over a sample.

    Returns ``(point_estimate, lower, upper)``. For an empty sample, returns
    ``(None, None, None)`` — caller should treat as "no data".

    Notes:
    - Uses a fixed-seed `random.Random` so results are reproducible across runs
      and across machines (default seed is the team-wide convention from the
      datasets module).
    - For a single-value sample, the CI collapses to that value (lo == hi ==
      point), which is what we want — bootstrap can't manufacture variance.
    - The 0.6/0.3/0.1 weighting in `training_score` is *per-case* and already
      baked into the row reports, so resampling rows directly yields the
      correct distribution of the per-case mean. We resample at the *case*
      level, not the per-metric level, so that downstream callers can produce
      paired CIs by re-using the same RNG stream if they want.
    """
    if not values:
        return (None, None, None)

    arr = list(values)
    n = len(arr)
    point = statistic(arr)

    if n == 1:
        # Bootstrap of a single sample is degenerate; report point as both ends
        # so the rendered table makes sense ("CI = [x, x]" instead of NaN).
        return (point, point, point)

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [arr[rng.randrange(n)] for _ in range(n)]
        means.append(statistic(sample))
    means.sort()

    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, int(round(alpha * n_resamples)) - 1)
    hi_idx = min(n_resamples - 1, int(round((1.0 - alpha) * n_resamples)) - 1)
    return (point, means[lo_idx], means[hi_idx])


# ---------------------------------------------------------------------------
# Per-version aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricCI:
    point: float | None
    lo: float | None
    hi: float | None

    def as_dict(self) -> dict[str, float | None]:
        return {"point": self.point, "ci_lo": self.lo, "ci_hi": self.hi}

    def fmt(self) -> str:
        if self.point is None:
            return "—"
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


@dataclass(frozen=True)
class VersionSummary:
    version: str
    skill_path: str
    model: str
    n_total: int
    n_scored: int
    n_errored: int
    metrics: dict[str, MetricCI]
    failure_attribution: dict[str, int]

    def hard_gate_pass(self) -> bool:
        r = self.metrics["recall"].point
        a = self.metrics["accuracy"].point
        return (
            r is not None
            and a is not None
            and r >= HARD_GATE_RECALL
            and a >= HARD_GATE_ACCURACY
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "skill_path": self.skill_path,
            "model": self.model,
            "n_total": self.n_total,
            "n_scored": self.n_scored,
            "n_errored": self.n_errored,
            "metrics": {k: v.as_dict() for k, v in self.metrics.items()},
            "failure_attribution": self.failure_attribution,
            "hard_gate_pass": self.hard_gate_pass(),
        }


def _collect_metric_values(rows: Iterable[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        rep = row.get("report")
        if not rep:
            continue
        v = rep.get(key)
        if v is None:
            continue
        out.append(float(v))
    return out


def summarize_version(
    report: dict[str, Any],
    *,
    n_resamples: int,
    ci: float,
    seed: int,
) -> VersionSummary:
    rows = report.get("rows", [])
    scored = [r for r in rows if r.get("report") is not None]
    errored = [r for r in rows if r.get("report") is None]

    metrics: dict[str, MetricCI] = {}
    for key in SCORE_METRICS:
        values = _collect_metric_values(scored, key)
        point, lo, hi = bootstrap_ci(
            values, n_resamples=n_resamples, ci=ci, seed=seed
        )
        metrics[key] = MetricCI(point, lo, hi)

    classes = Counter(r.get("classification") for r in rows if r.get("classification"))
    return VersionSummary(
        version=report.get("version", "?"),
        skill_path=report.get("skill_path", ""),
        model=report.get("model", ""),
        n_total=len(rows),
        n_scored=len(scored),
        n_errored=len(errored),
        metrics=metrics,
        failure_attribution=dict(classes.most_common()),
    )


# ---------------------------------------------------------------------------
# F2 — unified diff
# ---------------------------------------------------------------------------


def unified_diff(a_path: Path, b_path: Path, *, label_a: str, label_b: str) -> str:
    # load_skill_text handles both flat .md files and v2 package dirs (the
    # latter is flattened to one string with `## [subdir/file.md]` headers,
    # so a v0.5.md vs v2/ diff comes out as a flat-vs-flat unified diff).
    a = load_skill_text(a_path).splitlines(keepends=True)
    b = load_skill_text(b_path).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(a, b, fromfile=label_a, tofile=label_b, n=3)
    )


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_markdown(
    summaries: list[VersionSummary],
    *,
    diffs: list[tuple[str, str, str]],
    hard_gate_recall: float = HARD_GATE_RECALL,
    hard_gate_accuracy: float = HARD_GATE_ACCURACY,
    n_resamples: int,
    ci: float,
) -> str:
    out: list[str] = []
    out.append("# inventory_patrol — three-way diff (Phase F1)\n")
    out.append(
        f"> Bootstrap CI: percentile, n_resamples={n_resamples}, ci={ci:.0%}, "
        f"seed=42 (deterministic).\n"
    )
    out.append(
        f"> Hard gate (F3): recall ≥ {hard_gate_recall} AND "
        f"accuracy ≥ {hard_gate_accuracy} — **warn-only at this skeleton stage**.\n"
    )

    out.append("\n## Score table\n")
    header = ["version", "n", "errors"] + list(SCORE_METRICS) + ["F3 gate"]
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "|".join(["---"] * len(header)) + "|")
    for s in summaries:
        cells = [
            f"`{s.version}`",
            str(s.n_total),
            str(s.n_errored),
        ]
        for key in SCORE_METRICS:
            cells.append(s.metrics[key].fmt())
        cells.append("✅" if s.hard_gate_pass() else "❌")
        out.append("| " + " | ".join(cells) + " |")

    out.append("\n## Pairwise deltas (point estimate, no paired CI yet)\n")
    if len(summaries) >= 2:
        out.append("| from → to | " + " | ".join(SCORE_METRICS) + " |")
        out.append("|" + "|".join(["---"] * (1 + len(SCORE_METRICS))) + "|")
        for prev, curr in zip(summaries, summaries[1:]):
            row = [f"`{prev.version}` → `{curr.version}`"]
            for key in SCORE_METRICS:
                p = prev.metrics[key].point
                c = curr.metrics[key].point
                if p is None or c is None:
                    row.append("—")
                else:
                    delta = c - p
                    row.append(f"{delta:+.3f}")
            out.append("| " + " | ".join(row) + " |")
    else:
        out.append("_(only one version provided; no deltas)_")

    out.append("\n## Failure attribution\n")
    cats = sorted({c for s in summaries for c in s.failure_attribution})
    if cats:
        out.append("| classification | " + " | ".join(s.version for s in summaries) + " |")
        out.append("|" + "|".join(["---"] * (1 + len(summaries))) + "|")
        for cat in cats:
            row = [f"`{cat}`"]
            for s in summaries:
                row.append(str(s.failure_attribution.get(cat, 0)))
            out.append("| " + " | ".join(row) + " |")
    else:
        out.append("_(no classifications recorded)_")

    out.append("\n## Unified diffs (F2)\n")
    if diffs:
        for label_a, label_b, body in diffs:
            out.append(f"### `{label_a}` → `{label_b}`\n")
            if body.strip():
                out.append("```diff")
                out.append(body.rstrip())
                out.append("```")
            else:
                out.append("_(no textual differences)_")
    else:
        out.append("_(skill files not provided; pass --skill-paths to enable)_")

    out.append("\n## TODO (deferred to next iteration)\n")
    out.append("- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).")
    out.append("- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.")
    out.append("- Paired bootstrap CI for the pairwise deltas (current row uses point only).")

    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="append",
        default=[],
        metavar="VERSION=PATH",
        help="Repeatable. e.g. --report v0=artifacts/.../baseline_via_cli_v0.json",
    )
    parser.add_argument(
        "--skill",
        action="append",
        default=[],
        metavar="VERSION=PATH",
        help="Repeatable. Skill markdown files for unified diff.",
    )
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(levelname)s — %(message)s")

    if not args.report:
        # Default convenience: pick up the two reports the smoke runner writes.
        for v in ("v0", "v0.5"):
            p = args.artifact_dir / f"baseline_via_cli_{v}.json"
            if p.exists():
                args.report.append(f"{v}={p}")
        if not args.report:
            parser.error("no --report flags and no default reports found in artifact-dir")

    reports: list[tuple[str, dict[str, Any]]] = []
    for spec in args.report:
        if "=" not in spec:
            parser.error(f"--report must be VERSION=PATH, got: {spec!r}")
        v, p = spec.split("=", 1)
        path = Path(p)
        if not path.exists():
            parser.error(f"report file missing: {path}")
        reports.append((v, json.loads(path.read_text())))

    summaries = [
        summarize_version(
            rep,
            n_resamples=args.n_resamples,
            ci=args.ci,
            seed=args.seed,
        )
        for _v, rep in reports
    ]

    skill_paths: dict[str, Path] = {}
    for spec in args.skill:
        if "=" not in spec:
            parser.error(f"--skill must be VERSION=PATH, got: {spec!r}")
        v, p = spec.split("=", 1)
        skill_paths[v] = Path(p)

    diffs: list[tuple[str, str, str]] = []
    versions_in_order = [v for v, _ in reports]
    for prev, curr in zip(versions_in_order, versions_in_order[1:]):
        if prev in skill_paths and curr in skill_paths:
            body = unified_diff(
                skill_paths[prev],
                skill_paths[curr],
                label_a=f"skill_{prev}.md",
                label_b=f"skill_{curr}.md",
            )
            diffs.append((prev, curr, body))

    md = render_markdown(
        summaries,
        diffs=diffs,
        n_resamples=args.n_resamples,
        ci=args.ci,
    )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    md_out = args.artifact_dir / "diff_summary.md"
    json_out = args.artifact_dir / "diff_summary.json"
    md_out.write_text(md)
    json_out.write_text(
        json.dumps(
            {
                "config": {
                    "n_resamples": args.n_resamples,
                    "ci": args.ci,
                    "seed": args.seed,
                    "hard_gate_recall": HARD_GATE_RECALL,
                    "hard_gate_accuracy": HARD_GATE_ACCURACY,
                },
                "versions": [s.as_dict() for s in summaries],
                "diffs_present": [(a, b) for a, b, _ in diffs],
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    logger.info("wrote %s", md_out)
    logger.info("wrote %s", json_out)

    # Console pulse
    for s in summaries:
        gate = "PASS" if s.hard_gate_pass() else "FAIL"
        logger.info(
            "%-6s n=%d r=%s a=%s gate=%s",
            s.version,
            s.n_total,
            s.metrics["recall"].fmt(),
            s.metrics["accuracy"].fmt(),
            gate,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
