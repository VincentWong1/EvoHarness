"""Tests for `scripts/ingest_openclaw_trace.py` — raw trace → JSONL emitter.

Strategy: load the script as a module, build a minimal in-memory openclaw
log fixture covering the 4 archetypes we care about (success, empty-reply
failure, control command, off-skill query), and assert the emitted rows
have the right schema, provenance, and skipping behavior.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ingest_openclaw_trace.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("ingest_openclaw_trace", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["ingest_openclaw_trace"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mod():
    return _load_module()


# ---------------------------------------------------------------------------
# Fixture: synthetic openclaw log covering the 4 cases we care about
# ---------------------------------------------------------------------------


def _session_block(*, ts_iso: str, sid: str, text: str, reply: str, reply_chars: int) -> str:
    """One full webhook → reply session, JSON-Lines-encoded."""
    body = json.dumps({"from": "napos-user", "text": text, "sessionKey": "k"}, ensure_ascii=False)
    # Each event becomes one log record. Use the same minimal _meta / time pattern
    # the real openclaw logger emits.
    events = [
        f"[napos] webhook request received: method=POST url=/napos/webhook",
        f"[napos] raw request body: {body}",
        f"[napos] inbound message parsed: from=napos-user sessionKey=k text={json.dumps(text, ensure_ascii=False)}",
        "[napos] routing resolved: agentId=main sessionKey=agent:main:main accountId=default",
        "[napos] session: storePath=/x previousTimestamp=1",
        f"[napos] formatted envelope body: [NaPoS] {text}",
        f"[napos] dispatching to agent: agentId=main sessionKey=agent:main:napos:direct:napos-user MessageSid={sid}",
        "[napos] session recorded, starting reply stream",
        (
            f"[napos] reply complete: 1 chunk(s), total chars={reply_chars}, "
            f"full reply={json.dumps(reply, ensure_ascii=False)}"
        ),
    ]
    return "\n".join(
        json.dumps({"0": e, "_meta": {}, "time": ts_iso}, ensure_ascii=False)
        for e in events
    )


@pytest.fixture
def fixture_log(tmp_path: Path) -> Path:
    """4-session log: success, empty-reply, control command, off-skill."""
    blocks = [
        # 1) success: alert path
        _session_block(
            ts_iso="2026-04-29T22:28:46.460+08:00",
            sid="sid-1",
            text="帮我做必选品库存巡检\n",
            reply="**库存告警**\n商品名称：餐具包\n当前库存：23\n最大库存：1000\n请补货。",
            reply_chars=43,
        ),
        # 2) empty reply (failure)
        _session_block(
            ts_iso="2026-04-29T22:30:00.000+08:00",
            sid="sid-2",
            text="再做一下我的必选品库存巡检",
            reply="",
            reply_chars=0,
        ),
        # 3) control command: should be filtered (starts with /)
        _session_block(
            ts_iso="2026-04-29T22:31:00.000+08:00",
            sid="sid-3",
            text="/清空\n",
            reply="ok",
            reply_chars=2,
        ),
        # 4) off-skill query (no inventory_patrol keywords)
        _session_block(
            ts_iso="2026-04-29T22:32:00.000+08:00",
            sid="sid-4",
            text="今天天气怎么样？",
            reply="抱歉，我无法回答天气问题。",
            reply_chars=14,
        ),
    ]
    p = tmp_path / "openclaw.log"
    p.write_text("\n".join(blocks), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Pure ingest() behaviour
# ---------------------------------------------------------------------------


def test_ingest_default_skips_empty_reply_and_off_skill(mod, fixture_log: Path) -> None:
    rows, stats = mod.ingest(
        input_path=fixture_log,
        skill_name="inventory_patrol",
        skill_keywords=["巡检", "必选品"],
        archetype_prefix="real",
        include_failures=False,
        start_index=1,
        source_tag="openclaw_trace_v1",
    )
    # Only session 1 (success) survives default settings:
    # - session 2 is empty-reply (skipped because include_failures=False)
    # - session 3 is "/清空" (control, dropped at _is_skill_query)
    # - session 4 is off-skill (no keyword match)
    assert stats["emitted"] == 1
    assert stats["skipped_off_skill"] == 2  # control + off-skill
    assert stats["skipped_empty_reply"] == 1
    assert len(rows) == 1


def test_ingest_include_failures_picks_up_empty_reply(mod, fixture_log: Path) -> None:
    rows, stats = mod.ingest(
        input_path=fixture_log,
        skill_name="inventory_patrol",
        skill_keywords=["巡检", "必选品"],
        archetype_prefix="real",
        include_failures=True,
        start_index=1,
        source_tag="openclaw_trace_v1",
    )
    assert stats["emitted"] == 2
    assert stats["skipped_empty_reply"] == 0
    archetypes = sorted(r["case_id"].split("_")[1] for r in rows)
    # session 1 → "single_req_threshold" (alert reply); session 2 → "empty_reply"
    assert "empty" in archetypes  # "empty_reply" archetype
    assert "single" in archetypes  # "single_req_threshold" archetype


def test_emitted_row_schema_and_provenance(mod, fixture_log: Path) -> None:
    rows, _ = mod.ingest(
        input_path=fixture_log,
        skill_name="inventory_patrol",
        skill_keywords=["巡检", "必选品"],
        archetype_prefix="real",
        include_failures=False,
        start_index=7,
        source_tag="openclaw_trace_v1",
    )
    assert len(rows) == 1
    row = rows[0]

    # Adapter-compatible eval-set schema
    assert row["case_id"].startswith("real_")
    assert row["case_id"].endswith("_07")  # honors --start-index
    assert row["expected_skill"] == "inventory_patrol"
    assert row["context"]["user_query"] == "帮我做必选品库存巡检"  # trimmed
    assert row["context"]["merchant_state"] is None  # placeholder
    assert row["expected_must_have_skus"] == []
    assert row["expected_inventory"] == {}
    assert row["expected_alerts"] == []
    assert "needs_gt_annotation=true" in row["notes"]
    assert row["source"] == "openclaw_trace_v1"

    # Provenance
    prov = row["_ingestion_provenance"]
    assert prov["session_message_sid"] == "sid-1"
    assert prov["session_session_key"] == "k"
    assert prov["session_from"] == "napos-user"
    assert prov["raw_reply_chars"] == 43
    assert "餐具包" in prov["raw_reply"]
    assert prov["needs_gt_annotation"] is True
    assert prov["source_log"] == str(fixture_log)
    assert prov["ingested_at"].endswith("Z")
    assert prov["latency_ms"] is not None  # timestamps were valid


def test_empty_keywords_accepts_all_non_control(mod, fixture_log: Path) -> None:
    rows, stats = mod.ingest(
        input_path=fixture_log,
        skill_name="some_skill",
        skill_keywords=[],
        archetype_prefix="real",
        include_failures=True,
        start_index=1,
        source_tag="openclaw_trace_v1",
    )
    # All 4 sessions; control "/清空" still skipped
    assert stats["emitted"] == 3
    assert stats["skipped_off_skill"] == 1


# ---------------------------------------------------------------------------
# write_jsonl
# ---------------------------------------------------------------------------


def test_write_jsonl_roundtrip(mod, tmp_path: Path) -> None:
    out = tmp_path / "deep" / "out.jsonl"  # parent created
    rows = [{"a": 1, "中文": "保留"}, {"a": 2}]
    mod.write_jsonl(rows, out)
    assert out.exists()
    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert loaded == rows
    # Make sure unicode wasn't escaped
    assert "保留" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI main() integration
# ---------------------------------------------------------------------------


def test_main_writes_file_and_returns_zero(
    mod, fixture_log: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "result.jsonl"
    rc = mod.main(
        [
            "--input", str(fixture_log),
            "--output", str(out),
            "--skill-name", "inventory_patrol",
            "--skill-keywords", "巡检", "必选品",
        ]
    )
    assert rc == 0
    assert out.exists()
    captured = capsys.readouterr()
    assert "emitted=1" in captured.out
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["expected_skill"] == "inventory_patrol"


# ---------------------------------------------------------------------------
# _archetype_from_observations dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure_modes,notes,expected",
    [
        (["empty_reply"], "agent dispatched but produced no reply", "empty_reply"),
        ([], "REQUIRED group absent → skill correctly aborted", "no_required"),
        ([], "REQUIRED group exists but empty → skill correctly aborted", "empty_required"),
        ([], "alert path triggered", "single_req_threshold"),
        ([], "threshold path: no alert needed", "single_req_threshold"),
        ([], "totally unmatched note text", "unclassified"),
    ],
)
def test_archetype_dispatch(mod, failure_modes: list[str], notes: str, expected: str) -> None:
    assert mod._archetype_from_observations(failure_modes, notes) == expected
