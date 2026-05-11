"""Render an HTML verification report from `diff_skill.py`'s JSON output.

Consumes:
- `--diff-json <path>`        — required. The `diff_summary.json` produced by
  `scripts/diff_skill.py`. Must follow the schema documented in that script's
  module docstring (top-level: `config`, `versions`, optionally
  `comparisons` / `diffs_present`).
- `--narrative-md <path>`      — optional. Free-form markdown notes appended
  to the report under "Narrative / lessons / future work". Rendered as
  whitespace-preserving `<pre>` (no markdown→HTML conversion to avoid a
  dependency; format the .md as plain prose / lists, it'll render readably).
- `--cluster-json <path>`      — optional. The `failure_taxonomy.json` from
  `scripts/cluster_failure_modes.py`. If provided, adds a cross-version
  failure-cluster table.
- `--template <path>`          — optional. Defaults to
  `templates/verification_report.html.j2` next to the script.

Output: a single self-contained HTML file (inline CSS, no external assets)
suitable for emailing or hosting on a static path. Mirrors the structure of
the handcrafted report at
`artifacts/skills/inventory_patrol/by_model/glm-5.1-v3/skill_optimization_report.html`
(headline metrics → hard-gate verdict → CI bars → failure attribution →
narrative → provenance), but data-driven so any skill can reuse it.

Boundary:
- We do NOT compute new statistics here. Everything in the report comes from
  the input JSONs as-is. Exception: we derive simple convenience flags
  (`all_pass`, `failing`, `failure_classes` union).
- We do NOT inline charts beyond CSS bars. The handcrafted report's "bars"
  section is replicated; no JS, no external chart lib.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = REPO_ROOT / "templates" / "verification_report.html.j2"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Template helper functions (passed into Jinja env globals)
# ---------------------------------------------------------------------------


def _row_class(version: dict[str, Any]) -> str:
    """Color a metrics-table row based on hard_gate_pass."""
    if not version.get("hard_gate_pass", False):
        return "highlight-regress"
    return ""


def _fmt_metric(version: dict[str, Any], key: str) -> str:
    """Format a metric cell as 'point [lo, hi]'. Falls back to '·' if absent."""
    metrics = version.get("metrics") or {}
    m = metrics.get(key)
    if not isinstance(m, dict):
        return "·"
    point = m.get("point")
    lo = m.get("ci_lo")
    hi = m.get("ci_hi")
    if point is None:
        return "·"
    if key == "steps":
        # Steps are not [0, 1] — display as count.
        body = f"{point:.1f}"
        if lo is not None and hi is not None:
            body += f" <span class='footnote'>[{lo:.1f}, {hi:.1f}]</span>"
        return body
    body = f"{point:.3f}"
    if lo is not None and hi is not None:
        body += f" <span class='footnote'>[{lo:.3f}, {hi:.3f}]</span>"
    return body


def _bar_class(metric_key: str, point: float) -> str:
    """Pick a CSS bar color based on point value (rough heuristic)."""
    if metric_key == "training_score":
        if point >= 0.95:
            return "good"
        if point >= 0.80:
            return ""
        return "warn"
    # recall / accuracy
    if point >= 0.98:
        return "good"
    if point >= 0.80:
        return ""
    return "warn"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(
    *,
    diff: dict[str, Any],
    narrative: tuple[str, str] | None = None,
    cluster: tuple[dict[str, Any], str] | None = None,
    diff_source: str = "diff_summary.json",
    template_path: Path = DEFAULT_TEMPLATE,
    skill_name: str | None = None,
) -> str:
    """Render the HTML report and return it as a string.

    `narrative`, if given, is `(text, source_path_str)`.
    `cluster`, if given, is `(taxonomy_json, source_path_str)`.
    `skill_name` overrides the auto-derived name (from cluster or default).
    """
    versions = diff.get("versions") or []
    config = diff.get("config") or {}

    # Failure classification union across all versions, in insertion order
    # (preserves the order each version's failure_attribution was written).
    seen: dict[str, None] = {}
    for v in versions:
        for klass in (v.get("failure_attribution") or {}).keys():
            if klass != "ok":
                seen.setdefault(klass, None)
    failure_classes = list(seen.keys())
    any_failure = any(
        sum(c for k, c in (v.get("failure_attribution") or {}).items() if k != "ok") > 0
        for v in versions
    )

    failing = [v for v in versions if not v.get("hard_gate_pass", False)]
    all_pass = len(failing) == 0 and len(versions) > 0

    # Pick skill name: explicit override → cluster taxonomy → "skill"
    derived_name = skill_name
    if derived_name is None and cluster is not None:
        derived_name = cluster[0].get("skill_name")
    if not derived_name:
        derived_name = "skill"

    env = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape=select_autoescape(["html", "j2"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(
        row_class=_row_class,
        fmt_metric=_fmt_metric,
        bar_class=_bar_class,
    )
    template = env.get_template(template_path.name)

    return template.render(
        skill_name=derived_name,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        config={
            "hard_gate_recall": config.get("hard_gate_recall", 0.98),
            "hard_gate_accuracy": config.get("hard_gate_accuracy", 0.98),
            "ci": config.get("ci", 0.95),
            "n_resamples": config.get("n_resamples", 1000),
            "seed": config.get("seed", 42),
        },
        versions=versions,
        all_pass=all_pass,
        failing=failing,
        failure_classes=failure_classes,
        any_failure=any_failure,
        cluster_taxonomy=cluster[0] if cluster else None,
        cluster_source=cluster[1] if cluster else None,
        has_narrative=narrative is not None,
        narrative_text=narrative[0] if narrative else "",
        narrative_source=narrative[1] if narrative else None,
        diff_source=diff_source,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diff-json", type=Path, required=True,
                   help="diff_summary.json from diff_skill.py")
    p.add_argument("--narrative-md", type=Path, default=None,
                   help="Optional markdown narrative (rendered as <pre>).")
    p.add_argument("--cluster-json", type=Path, default=None,
                   help="Optional failure_taxonomy.json from cluster_failure_modes.py")
    p.add_argument("--output", type=Path, required=True,
                   help="Output .html path.")
    p.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE,
                   help="Jinja2 template path.")
    p.add_argument("--skill-name", default=None,
                   help="Override skill name in the report header.")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _run(args: argparse.Namespace) -> int:
    diff = _read_json(args.diff_json)
    narrative = None
    if args.narrative_md is not None:
        narrative = (_read_text(args.narrative_md), str(args.narrative_md))
    cluster = None
    if args.cluster_json is not None:
        cluster = (_read_json(args.cluster_json), str(args.cluster_json))
    html = render(
        diff=diff,
        narrative=narrative,
        cluster=cluster,
        diff_source=str(args.diff_json),
        template_path=args.template,
        skill_name=args.skill_name,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    logger.info("wrote verification report (%d bytes) to %s", len(html), args.output)
    print(json.dumps(
        {
            "output": str(args.output),
            "n_bytes": len(html),
            "n_versions": len(diff.get("versions") or []),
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
