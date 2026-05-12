"""Convert openclaw raw trajectory log → adapter-compatible JSONL eval samples.

This is the standard ingestion entry point for someone who has:

  1. A skill package (e.g. extracted from openclaw `skills/<name>/`)
  2. A chunk of openclaw raw trajectory log where users actually triggered
     that skill (`data/traces/openclaw-*.log` style — JSON-Lines transport)

It re-uses the parsing primitives in `scripts/parse_openclaw_log.py`
(`_split_records`, `_salvage`, `_build_trajectories`, `_classify`) and
adds the JSONL emission layer that matches the eval-set shape consumed
by every adapter:

    {
      "case_id": "real_<archetype>_<NN>",
      "context": {
        "user_query": "<extracted from raw_request_body.text>",
        "merchant_state": null  // PLACEHOLDER — needs business DB join
      },
      "expected_skill": "<--skill-name>",
      "expected_must_have_skus": [],   // PLACEHOLDER — needs human GT
      "expected_inventory": {},        // PLACEHOLDER — needs human GT
      "expected_alerts": [],           // PLACEHOLDER — needs human GT
      "failure_modes_observed": [...], // observed from reply heuristics
      "notes": "<auto observations + needs_gt_annotation marker>",
      "source": "openclaw_trace_v1",
      "_ingestion_provenance": {
        "source_log": "<input path>",
        "session_message_sid": "...",
        "session_session_key": "...",
        "ts_start": "...",
        "ts_end": "...",
        "latency_ms": <int>,
        "raw_reply": "<the model's reply text>",
        "raw_reply_chars": <int>,
        "needs_gt_annotation": true
      }
    }

Boundaries (Phase 1 honest scope):
  - tool_call_trace is NOT in openclaw transport-layer logs — only the
    user_query + final reply are available. Cases emitted here therefore
    cannot directly feed metric.recall_metric / accuracy_metric without
    human-supplied `expected_*` GT (or, later, business DB join). # tool_call_trace 缺失，暂时不用
  - merchant_state is left null. The adapter's harness needs a real
    merchant_state to drive its mock; until that is filled, these cases
    are inert from a training / scoring standpoint. # merchant_state 暂时不参与训练和评分
  - PII scrubbing is NOT applied. Real deployments must add a scrubbing
    pass before persisting. # PII 脱敏

The emitted JSONL is therefore a *seed* file: it carries the user_query
distribution and the visible failure-mode fingerprint, ready for human
or downstream-automated GT enrichment, after which it can be passed to
`scripts/optimize_skill.py --samples <enriched.jsonl>`.

Usage:
    .venv/bin/python scripts/ingest_openclaw_trace.py \
        --input data/traces/openclaw-2026-04-30.log \
        --output data/inventory_patrol/eval_set.from_trace.jsonl \
        --skill-name inventory_patrol \
        --skill-keywords 巡检 必选品 \
        --archetype-prefix real
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Re-use parsing primitives. Importing from scripts/ requires path injection
# because pytest discovery and direct `python scripts/...` both execute the
# file as `__main__` and don't have scripts/ on sys.path.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from parse_openclaw_log import (  # noqa: E402
    _build_trajectories,
    _classify,
    _latency_ms,
    _salvage,
    _split_records,
    _ts,
)


def _is_skill_query(text: str | None, keywords: list[str]) -> bool:
    """Heuristic: does the query plausibly belong to the target skill?

    `keywords` is a list of substrings that, if any one matches, marks
    this trajectory as a candidate. Pass adapter-specific keywords from
    the CLI. If `keywords` is empty, every non-control query passes.
    """
    if not text:
        return False
    if text.lstrip().startswith("/"):  # control command (e.g. "/清空")
        return False
    if not keywords:
        return True
    return any(kw in text for kw in keywords)


def _archetype_from_observations(failure_modes: list[str], notes: str) -> str:
    """Best-effort archetype assignment from the visible reply.

    Matches the inventory_patrol archetype taxonomy where possible; falls
    back to "unclassified" so downstream tooling can still group these.
    Concrete archetype attribution is the human annotator's job — this
    is just a hint to seed `case_id`.
    """
    if "empty_reply" in failure_modes:
        return "empty_reply"
    if "REQUIRED group absent" in notes:
        return "no_required"
    if "REQUIRED group exists but empty" in notes:
        return "empty_required"
    if "alert path triggered" in notes:
        return "single_req_threshold"
    if "no alert needed" in notes:
        return "single_req_threshold"
    return "unclassified"


def _build_case(
    *,
    traj: dict[str, Any],
    case_id: str,
    skill_name: str,
    source_log_path: str,
    source_tag: str,
) -> dict[str, Any]:
    """Render one trajectory into one JSONL eval-set row.

    Keeps the `context.user_query` real, marks every GT field as a
    placeholder, and packs everything that *was* observed (reply text,
    timing, session ids) into `_ingestion_provenance` for the human
    annotator to use as ground for filling `expected_*`.
    """
    classification = _classify(traj)
    return {
        "case_id": case_id,
        "context": {
            "user_query": traj.get("user_query", "").strip(),
            "merchant_state": None,  # TODO(human): fill from business DB join
        },
        "expected_skill": skill_name,
        "expected_must_have_skus": [],   # TODO(human): annotate from reply + DB
        "expected_inventory": {},        # TODO(human): annotate from reply + DB
        "expected_alerts": [],           # TODO(human): annotate from reply + DB
        "failure_modes_observed": classification["failure_modes_observed"],
        "notes": (
            (classification["notes"] + "; " if classification["notes"] else "")
            + "needs_gt_annotation=true (merchant_state + expected_* placeholders)"
        ),
        "source": source_tag,
        "_ingestion_provenance": {
            "source_log": source_log_path,
            "session_message_sid": traj.get("message_sid"),
            "session_session_key": traj.get("session_key"),
            "session_from": traj.get("from"),
            "ts_start": traj.get("ts_start"),
            "ts_end": traj.get("ts_end"),
            "latency_ms": _latency_ms(traj),
            "raw_reply": traj.get("reply_text"),
            "raw_reply_chars": traj.get("reply_chars"),
            "needs_gt_annotation": True,
            "ingested_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        },
    }


def ingest(
    *,
    input_path: Path,
    skill_name: str,
    skill_keywords: list[str],
    archetype_prefix: str,
    include_failures: bool,
    start_index: int,
    source_tag: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pure (testable) ingestion: log path → list of JSONL rows + stats."""
    src = input_path.read_text()
    records, bad_blocks = _split_records(src)
    for blk in bad_blocks:
        salvaged = _salvage(blk)
        if salvaged is not None:
            records.append(salvaged)
    records.sort(key=_ts)
    trajectories = _build_trajectories(records)

    rows: list[dict[str, Any]] = []
    skipped_off_skill = 0
    skipped_empty_reply = 0
    seq = start_index
    for traj in trajectories:
        if not _is_skill_query(traj.get("user_query"), skill_keywords):
            skipped_off_skill += 1
            continue
        chars = traj.get("reply_chars") or 0
        if chars == 0 and not include_failures:
            skipped_empty_reply += 1
            continue
        archetype = _archetype_from_observations(
            _classify(traj)["failure_modes_observed"],
            _classify(traj)["notes"],
        )
        case_id = f"{archetype_prefix}_{archetype}_{seq:02d}"
        rows.append(
            _build_case(
                traj=traj,
                case_id=case_id,
                skill_name=skill_name,
                source_log_path=str(input_path),
                source_tag=source_tag,
            )
        )
        seq += 1

    stats = {
        "records": len(records),
        "trajectories": len(trajectories),
        "emitted": len(rows),
        "skipped_off_skill": skipped_off_skill,
        "skipped_empty_reply": skipped_empty_reply,
    }
    return rows, stats


def write_jsonl(rows: Iterable[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="openclaw raw trajectory log")
    parser.add_argument("--output", type=Path, required=True, help="JSONL eval-set output path")
    parser.add_argument("--skill-name", required=True, help="value for `expected_skill`")
    parser.add_argument(
        "--skill-keywords",
        nargs="*",
        default=[],
        help=(
            "user_query substrings that mark a trajectory as on-skill. "
            "Empty = accept all non-control queries."
        ),
    )
    parser.add_argument(
        "--archetype-prefix",
        default="real",
        help="case_id prefix (so adapter.archetype() can split correctly)",
    )
    parser.add_argument(
        "--include-failures",
        action="store_true",
        help="emit cases with empty reply (chars=0). default: skip them.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="case_id sequence number to start from (use to merge multiple ingestions)",
    )
    parser.add_argument(
        "--source-tag",
        default="openclaw_trace_v1",
        help="value for the per-row `source` field",
    )
    args = parser.parse_args(argv)

    rows, stats = ingest(
        input_path=args.input,
        skill_name=args.skill_name,
        skill_keywords=args.skill_keywords,
        archetype_prefix=args.archetype_prefix,
        include_failures=args.include_failures,
        start_index=args.start_index,
        source_tag=args.source_tag,
    )
    write_jsonl(rows, args.output)

    print(
        f"records={stats['records']}  trajectories={stats['trajectories']}  "
        f"emitted={stats['emitted']}  skipped_off_skill={stats['skipped_off_skill']}  "
        f"skipped_empty_reply={stats['skipped_empty_reply']}"
    )
    print(f"-> {args.output}")
    if stats["emitted"]:
        print(
            "NOTE: emitted rows are SEEDS — `merchant_state` and `expected_*` "
            "are placeholders. Run human/automated GT annotation before passing "
            "to `scripts/optimize_skill.py`."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
