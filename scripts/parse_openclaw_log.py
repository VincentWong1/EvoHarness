"""Parse openclaw napos webhook log → per-session trajectory JSON files.

Why: the log file is line-wrapped at column 180 with literal newlines injected
inside JSON string values, making it invalid line-delimited JSON. We re-assemble
records by tracking brace depth and use json.loads(strict=False) to tolerate the
embedded control chars. Two records that contain `\\\\"` need a regex salvage
pass — they are recovered with the `_recovered` flag set.

Output: one `trajectory_<idx>_<session>.json` per (sessionKey, request burst)
under `data/inventory_patrol/init_sample/`, plus an `index.json` summarising
all extracted trajectories.

This is the Phase B raw-trace ingestion seam — once Langfuse traces become
available, replace this script with `scripts/pull_langfuse_traces.py`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _split_records(src: str) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    bad_blocks: list[str] = []
    buf = ""
    depth = 0
    in_str = False
    escape = False
    for ch in src:
        buf += ch
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and buf.strip():
                blk = buf.strip()
                try:
                    records.append(json.loads(blk, strict=False))
                except json.JSONDecodeError:
                    bad_blocks.append(blk)
                buf = ""
    return records, bad_blocks


def _salvage(blk: str) -> dict[str, Any] | None:
    msg_m = re.search(r'"0":"(.+?)","_meta"', blk, flags=re.DOTALL)
    if not msg_m:
        return None
    time_m = re.search(r'"time":"([^"]+)"', blk)
    msg = msg_m.group(1)
    msg = msg.replace('\\\\"', '"').replace('\\\\n', "\n").replace('\\n', "\n").replace('\\"', '"')
    return {
        "0": msg,
        "_meta": {"_recovered": True},
        "time": time_m.group(1) if time_m else None,
    }


def _ts(rec: dict[str, Any]) -> str:
    return rec.get("time") or rec.get("_meta", {}).get("date") or ""


def _msg(rec: dict[str, Any]) -> str:
    m = rec.get("0", "")
    return m if isinstance(m, str) else json.dumps(m, ensure_ascii=False)


_REQ_BODY_RE = re.compile(
    r'\[napos\] raw request body: (\{.*\})$', re.DOTALL
)
_DISPATCH_RE = re.compile(
    r"MessageSid=(\S+)"
)
_REPLY_COMPLETE_RE = re.compile(
    r'\[napos\] reply complete: (\d+) chunk\(s\), total chars=(\d+), full reply="(.*)"$',
    re.DOTALL,
)


def _build_trajectories(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group records into trajectories anchored on `webhook request received`.

    A trajectory ends at the next `reply complete` after that webhook (or at
    the next webhook if no reply ever lands).
    """
    trajectories: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for rec in records:
        msg = _msg(rec)
        ts = _ts(rec)
        if msg.startswith("[napos] webhook request received"):
            if current is not None:
                # close out previous (probably no reply landed)
                trajectories.append(current)
            current = {
                "events": [],
                "user_query": None,
                "session_key": None,
                "message_sid": None,
                "agent_id": None,
                "ts_start": ts,
                "ts_end": None,
                "reply_text": None,
                "reply_chunks": None,
                "reply_chars": None,
            }
        if current is None:
            continue
        current["events"].append({"ts": ts, "msg": msg})

        if msg.startswith("[napos] raw request body"):
            m = _REQ_BODY_RE.search(msg)
            if m:
                try:
                    body = json.loads(m.group(1), strict=False)
                    current["user_query"] = body.get("text", "").strip()
                    current["session_key"] = body.get("sessionKey")
                    current["from"] = body.get("from")
                except json.JSONDecodeError:
                    pass
        elif msg.startswith("[napos] dispatching to agent"):
            agent_m = re.search(r"agentId=(\S+)", msg)
            sid_m = _DISPATCH_RE.search(msg)
            if agent_m:
                current["agent_id"] = agent_m.group(1)
            if sid_m:
                current["message_sid"] = sid_m.group(1)
        elif msg.startswith("[napos] reply complete"):
            m = _REPLY_COMPLETE_RE.search(msg)
            if m:
                current["reply_chunks"] = int(m.group(1))
                current["reply_chars"] = int(m.group(2))
                current["reply_text"] = m.group(3)
            current["ts_end"] = ts
            trajectories.append(current)
            current = None

    if current is not None:
        trajectories.append(current)

    return trajectories


def _latency_ms(traj: dict[str, Any]) -> int | None:
    if not traj["ts_start"] or not traj["ts_end"]:
        return None
    try:
        a = datetime.fromisoformat(traj["ts_start"].replace("Z", "+00:00"))
        b = datetime.fromisoformat(traj["ts_end"].replace("Z", "+00:00"))
        return int((b - a).total_seconds() * 1000)
    except (ValueError, TypeError):
        return None


def _classify(traj: dict[str, Any]) -> dict[str, Any]:
    """Heuristic failure mode tagging from the visible reply text alone.

    NOTE: tool-call traces are not in this log (only webhook envelope events
    were captured), so this is an *observation* — not a ground truth. We
    deliberately avoid back-deriving expected_must_have_skus from the reply.
    """
    reply = (traj.get("reply_text") or "").strip()
    chars = traj.get("reply_chars") or 0
    failures: list[str] = []
    notes: list[str] = []

    if traj.get("user_query") and "巡检" not in traj["user_query"] and "必选品" not in traj["user_query"]:
        notes.append("non-inventory_patrol query (off-skill)")

    if chars == 0:
        failures.append("empty_reply")
        notes.append("agent dispatched but produced no reply (likely upstream timeout / silent failure)")
    elif "没有设置必选品分组" in reply or "没有 \"REQUIRED\"" in reply or 'NORMAL' in reply:
        notes.append("REQUIRED group absent → skill correctly aborted (issue #2 single_required_group边界 reverse)")
    elif "当前必选品分组下没有商品" in reply:
        notes.append("REQUIRED group exists but empty → skill correctly aborted (edge case)")
    elif "库存告警" in reply:
        notes.append("alert path triggered")
    elif "无需告警" in reply:
        notes.append("threshold path: no alert needed")

    return {
        "failure_modes_observed": failures,
        "notes": "; ".join(notes) if notes else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/traces/openclaw-2026-04-30.log")
    parser.add_argument("--out-dir", default="data/inventory_patrol/init_sample")
    args = parser.parse_args()

    src = Path(args.src).read_text()
    records, bad_blocks = _split_records(src)
    for blk in bad_blocks:
        salvaged = _salvage(blk)
        if salvaged is not None:
            records.append(salvaged)

    records.sort(key=_ts)
    trajectories = _build_trajectories(records)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter: only trajectories that have a parsed user_query AND the user_query
    # is plausibly an inventory_patrol invocation (contains "巡检" or "必选品").
    # The single early "session recorded" record without context is dropped.
    keepers = [
        t for t in trajectories
        if t.get("user_query") and ("巡检" in t["user_query"] or "必选品" in t["user_query"])
    ]

    index: list[dict[str, Any]] = []
    for i, traj in enumerate(keepers, 1):
        classification = _classify(traj)
        latency_ms = _latency_ms(traj)
        record = {
            "trajectory_id": f"traj_{i:03d}",
            "ts_start": traj["ts_start"],
            "ts_end": traj["ts_end"],
            "latency_ms": latency_ms,
            "session_key": traj.get("session_key"),
            "from": traj.get("from"),
            "agent_id": traj.get("agent_id"),
            "message_sid": traj.get("message_sid"),
            "user_query": traj.get("user_query"),
            "reply_text": traj.get("reply_text"),
            "reply_chunks": traj.get("reply_chunks"),
            "reply_chars": traj.get("reply_chars"),
            "failure_modes_observed": classification["failure_modes_observed"],
            "notes": classification["notes"],
            "events": traj["events"],
        }
        out = out_dir / f"{record['trajectory_id']}.json"
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        index.append(
            {k: record[k] for k in (
                "trajectory_id", "ts_start", "latency_ms", "user_query",
                "reply_chars", "failure_modes_observed", "notes",
            )}
        )

    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2))

    print(f"records: {len(records)}  trajectories: {len(trajectories)}  kept: {len(keepers)}")
    for entry in index:
        print(
            f"  {entry['trajectory_id']}  q={entry['user_query']!r}  "
            f"chars={entry['reply_chars']}  latency={entry['latency_ms']}ms  "
            f"failures={entry['failure_modes_observed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
