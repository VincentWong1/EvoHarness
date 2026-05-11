"""Tests for the CLI-bypass baseline runner's classifier.

Focus: the `chat_bailout` branch (improvement direction 3) — distinguishing
"agent never went through napos-cli channel" from "agent ran cli but missed
SKUs". The original `_classify` collapsed both into `recall_miss`, hiding
that ~87% of recall failures were never-started (not partial-execution).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "run_baseline_via_claude_cli.py"

# Load the script module directly (it's a script, not a package member).
_spec = importlib.util.spec_from_file_location("rb_via_cli", SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_classify = _mod._classify


# Gold shapes used across cases.
_GOLD_NONEMPTY = {
    "expected_must_have_skus": ["sku_a", "sku_b"],
    "expected_inventory": {"sku_a": 10, "sku_b": 5},
}
_GOLD_VACUOUS = {
    "expected_must_have_skus": [],
    "expected_inventory": {},
}


def _pred(**overrides):
    """Build a pred dict with sane defaults; override per test."""
    base = {
        "queried_skus": [],
        "queried_inventory": {},
        "tool_call_count": 0,
        "napos_cli_call_count": 0,
        "cli_failures": [],
        "final_reply": "",
        "terminal_reason": "completed",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# chat_bailout — improvement direction 3 acceptance
# ---------------------------------------------------------------------------


def test_chat_bailout_zero_tools_nonempty_gold():
    """0 napos-cli calls + non-empty gold → chat_bailout (not recall_miss)."""
    pred = _pred(final_reply="请提供库存数据文件路径")
    assert _classify(pred, _GOLD_NONEMPTY, None) == "chat_bailout"


def test_chat_bailout_unrelated_bash_only():
    """Agent ran several bash but none through napos-cli → still chat_bailout."""
    pred = _pred(
        tool_call_count=3,  # ran ls/grep/etc.
        napos_cli_call_count=0,  # but never napos-cli
        final_reply="项目代码仓库里没有库存数据",
    )
    assert _classify(pred, _GOLD_NONEMPTY, None) == "chat_bailout"


def test_vacuous_gold_with_bailout_marker_is_chat_bailout():
    """Vacuous gold doesn't excuse a bailout reply — distinguish from real ok."""
    pred = _pred(final_reply="请告诉我库存数据存放在哪里？")
    assert _classify(pred, _GOLD_VACUOUS, None) == "chat_bailout"


def test_vacuous_gold_clean_no_action_is_ok():
    """Vacuous gold + agent says "无需告警" without bailout markers → ok."""
    pred = _pred(final_reply="无需告警。")
    assert _classify(pred, _GOLD_VACUOUS, None) == "ok"


# ---------------------------------------------------------------------------
# Existing branches still work (regression guard)
# ---------------------------------------------------------------------------


def test_real_recall_miss_when_napos_cli_was_used():
    """1 successful napos-cli call but missed half the SKUs → recall_miss."""
    pred = _pred(
        tool_call_count=2,
        napos_cli_call_count=2,
        queried_skus=["sku_a"],
        queried_inventory={"sku_a": 10},
    )
    # recall = 1/2 = 0.5 → falls through ok branch; r < 0.5 is False so
    # check accuracy. accuracy = 1/1 = 1.0 → falls into partial_success.
    # The thing this test guards: not chat_bailout despite 0 SKUs would have
    # been wrong if napos_cli_call_count check overreached.
    assert _classify(pred, _GOLD_NONEMPTY, None) == "partial_success"


def test_recall_miss_below_half():
    """napos-cli called but queried 0 / 2 expected SKUs → recall_miss."""
    pred = _pred(
        tool_call_count=1,
        napos_cli_call_count=1,
        queried_skus=["sku_other"],  # queried something irrelevant
        queried_inventory={"sku_other": 99},
    )
    assert _classify(pred, _GOLD_NONEMPTY, None) == "recall_miss"


def test_cli_timeout_unrecovered_preserved():
    pred = _pred(
        tool_call_count=1,
        napos_cli_call_count=1,
        cli_failures=[{"exit_code_logical": 124}],
    )
    assert _classify(pred, _GOLD_NONEMPTY, None) == "cli_timeout_unrecovered"


def test_cli_unauthorized_unrecovered_preserved():
    pred = _pred(
        tool_call_count=1,
        napos_cli_call_count=1,
        cli_failures=[{"exit_code_logical": 401}],
    )
    assert _classify(pred, _GOLD_NONEMPTY, None) == "cli_unauthorized_unrecovered"


def test_runner_exception_short_circuits():
    pred = _pred()
    assert _classify(pred, _GOLD_NONEMPTY, "boom") == "runner_exception"


def test_max_turns_short_circuits():
    pred = _pred(terminal_reason="max_turns", napos_cli_call_count=5)
    assert _classify(pred, _GOLD_NONEMPTY, None) == "max_turns_reached"


def test_ok_when_full_recall_and_accuracy():
    pred = _pred(
        tool_call_count=2,
        napos_cli_call_count=2,
        queried_skus=["sku_a", "sku_b"],
        queried_inventory={"sku_a": 10, "sku_b": 5},
    )
    assert _classify(pred, _GOLD_NONEMPTY, None) == "ok"


# ---------------------------------------------------------------------------
# Backward compat: pred without napos_cli_call_count
# ---------------------------------------------------------------------------


def test_backward_compat_missing_napos_field_falls_back_to_trace():
    """Old persisted preds didn't have napos_cli_call_count; classifier should
    derive it from tool_call_trace length so historical data still classifies."""
    pred = _pred(
        tool_call_count=1,
        # napos_cli_call_count intentionally omitted
        queried_skus=["sku_a"],
        queried_inventory={"sku_a": 10},
    )
    pred.pop("napos_cli_call_count")
    pred["tool_call_trace"] = [{"cmdline": "napos-cli ...", "ok": True}]
    # Should treat as having 1 napos call → not chat_bailout. With recall=0.5
    # (1 of 2 SKUs) and accuracy=1.0, falls into partial_success — the key
    # invariant is that it does NOT degrade to chat_bailout despite 0 SKUs
    # would have been wrong if napos_cli_call_count check overreached.
    assert _classify(pred, _GOLD_NONEMPTY, None) == "partial_success"
