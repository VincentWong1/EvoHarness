"""Cluster failed cases across multiple baseline reports by (classification, archetype).

Reads N `baseline_v<n>.json` reports (the JSON output of `scripts/run_baseline.py`)
and emits a `failure_taxonomy.json` summarizing where failures concentrate, so
the expander can prioritize "low-frequency but cross-version-consistent"
clusters in the next round.

Output schema:
    {
      "skill_name": "<adapter name>",
      "versions": ["v0", "v0.5", "v1", ...],     # in input order
      "totals_per_version": {"v0": {"n": 55, "n_failed": 12}, ...},
      "clusters": [
        {
          "classification": "recall_miss",
          "archetype": "threshold",
          "case_ids": ["syn_threshold_03", "syn_threshold_07", ...],  # union across versions
          "by_version": {
            "v0":   ["syn_threshold_03", "syn_threshold_07"],
            "v0.5": ["syn_threshold_03"],
            ...
          },
          "frequency": 2,                 # |case_ids|
          "cross_version_consistent": true,  # case appears as failure in >=2 versions
          "n_versions_present": 3
        },
        ...
      ]
    }

Boundary:
- `classification` comes from each baseline row's existing `classification` field
  (set by `run_baseline.py:_classify_failure`). We do NOT re-classify here.
- `archetype` comes from `adapter.archetype(case_id)` — relies on the case_id
  prefix conventions encoded by each adapter.
- Cases with classification == "ok" are SKIPPED (not failures).

Boundary on what NOT to do:
- We do not invent new failure modes. This tool is purely descriptive — it
  groups what already exists. Inventing modes is `expansion_dimensions()`'s
  job in Phase 2 (real-trace driven).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from self_deep_agents.adapters import get_adapter
from self_deep_agents.optimizer.adapter import SkillAdapter

logger = logging.getLogger(__name__)


# Classifications that count as "ok" (not a failure → excluded from clusters).
_OK_LABELS = frozenset({"ok"})


def _read_baseline(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _version_label(report: dict[str, Any], fallback: str) -> str:
    v = report.get("version")
    if isinstance(v, str) and v:
        return v
    return fallback


def cluster(
    *,
    adapter: SkillAdapter,
    reports: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Build the failure taxonomy from `reports`.

    `reports` is `[(version_label, baseline_json), ...]` in display order.

    Returns the dict described in the module docstring.
    """
    versions = [v for v, _ in reports]

    # totals per version (n_total, n_failed)
    totals: dict[str, dict[str, int]] = {}
    # cluster_key -> { version -> set(case_id) }
    grouped: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for version, report in reports:
        rows = report.get("rows") or []
        n_failed = 0
        for row in rows:
            cid = row.get("case_id")
            if not isinstance(cid, str):
                continue
            classification = row.get("classification")
            if classification in _OK_LABELS or classification is None:
                continue
            n_failed += 1
            archetype = adapter.archetype(cid)
            key = (str(classification), archetype)
            grouped[key][version].add(cid)
        totals[version] = {"n": len(rows), "n_failed": n_failed}

    clusters: list[dict[str, Any]] = []
    for (classification, archetype), per_version in grouped.items():
        union: set[str] = set()
        for s in per_version.values():
            union |= s
        # A case is "cross-version-consistent" if it appears as a failure in
        # >=2 versions (suggests the failure is structural, not noise).
        per_case_versions: dict[str, int] = defaultdict(int)
        for vers, ids in per_version.items():
            for cid in ids:
                per_case_versions[cid] += 1
        any_consistent = any(c >= 2 for c in per_case_versions.values())
        clusters.append(
            {
                "classification": classification,
                "archetype": archetype,
                "case_ids": sorted(union),
                "by_version": {v: sorted(ids) for v, ids in per_version.items()},
                "frequency": len(union),
                "cross_version_consistent": any_consistent,
                "n_versions_present": len(per_version),
            }
        )

    # Sort: most frequent first, ties broken by (classification, archetype).
    clusters.sort(key=lambda c: (-c["frequency"], c["classification"], c["archetype"]))

    return {
        "skill_name": adapter.name,
        "versions": versions,
        "totals_per_version": totals,
        "clusters": clusters,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill-name", required=True,
                   help="Adapter name (used to resolve archetype()).")
    p.add_argument(
        "--baseline-reports",
        type=Path,
        nargs="+",
        required=True,
        help="One or more baseline_v<n>.json paths (in display order).",
    )
    p.add_argument("--output", type=Path, required=True,
                   help="Output failure_taxonomy.json path.")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _run(args: argparse.Namespace) -> int:
    adapter = get_adapter(args.skill_name)
    reports: list[tuple[str, dict[str, Any]]] = []
    for path in args.baseline_reports:
        report = _read_baseline(path)
        version = _version_label(report, fallback=path.stem)
        reports.append((version, report))
        logger.info(
            "loaded %s (version=%s, rows=%d)",
            path, version, len(report.get("rows") or []),
        )
    out = cluster(adapter=adapter, reports=reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "wrote taxonomy to %s (%d clusters across %d versions)",
        args.output, len(out["clusters"]), len(out["versions"]),
    )
    print(json.dumps(
        {
            "skill_name": out["skill_name"],
            "n_versions": len(out["versions"]),
            "n_clusters": len(out["clusters"]),
            "n_cross_version_consistent": sum(
                1 for c in out["clusters"] if c["cross_version_consistent"]
            ),
            "output": str(args.output),
        },
        ensure_ascii=False,
    ))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
