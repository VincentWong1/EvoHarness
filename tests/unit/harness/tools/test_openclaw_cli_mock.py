"""Tests for the bash-shaped napos-cli mock (Phase D1.1).

Covers: tool shape (bash + command arg), happy paths for the two recognised
commands, unknown command refusal (no fabrication), 6 FailureMode injections,
and STALE_DATA cross-call drift.
"""

from __future__ import annotations

import json

import pytest

from self_deep_agents.contracts.failure_taxonomy import FailureMode
from self_deep_agents.harness.tools.openclaw_cli_mock import (
    CliExecutionError,
    OpenClawCliMock,
)


def _state_with_one_required() -> dict:
    return {
        "groups": [
            {
                "groupGlobalId": "gr1",
                "categoryName": "必选品",
                "categoryMode": "REQUIRED",
                "skus": [
                    {"skuName": "餐具包", "stock": 23, "maxStock": 1000},
                    {"skuName": "辣度", "stock": 10000, "maxStock": 10000},
                ],
            },
            {"groupGlobalId": "g2", "categoryName": "饮品", "categoryMode": "NORMAL"},
        ]
    }


def _make(injected: FailureMode | str | None = None) -> OpenClawCliMock:
    return OpenClawCliMock(_state_with_one_required(), injected_failure=injected)


def test_tool_signature_is_bash_with_command() -> None:
    tool = _make().as_tool()
    assert tool.name == "bash"
    schema = tool.args_schema.model_json_schema()
    assert "command" in schema["properties"]
    # Description must mention napos-cli so the planner sees the seam
    assert "napos-cli" in tool.description


def test_groups_command_returns_groups_payload() -> None:
    mock = _make()
    out = mock._bash("napos-cli shop-commodity groups --json")
    payload = json.loads(out)
    assert {g["categoryMode"] for g in payload} == {"REQUIRED", "NORMAL"}
    assert payload[0]["groupGlobalId"] == "gr1"
    # Per-call observability
    assert mock.calls[-1]["ok"] is True


def test_group_list_returns_skus_for_known_group() -> None:
    mock = _make()
    out = mock._bash("napos-cli shop-commodity group list --group-id gr1 --json")
    payload = json.loads(out)
    names = [s["skuName"] for s in payload]
    assert names == ["餐具包", "辣度"]
    assert payload[0]["stock"] == 23
    assert payload[0]["maxStock"] == 1000


def test_group_list_unknown_group_id_raises_404_no_fabrication() -> None:
    mock = _make()
    with pytest.raises(CliExecutionError) as exc:
        mock._bash("napos-cli shop-commodity group list --group-id ghost --json")
    assert exc.value.exit_code == 404
    assert "group_not_found" in exc.value.stderr


def test_group_list_missing_group_id_raises_2() -> None:
    mock = _make()
    with pytest.raises(CliExecutionError) as exc:
        mock._bash("napos-cli shop-commodity group list --json")
    assert exc.value.exit_code == 2
    assert "--group-id" in exc.value.stderr


def test_unknown_command_refused_127() -> None:
    """Hard rule: never fabricate output for unknown commands."""
    mock = _make()
    with pytest.raises(CliExecutionError) as exc:
        mock._bash("ls -la /opt")
    assert exc.value.exit_code == 127


def test_failure_timeout_raises_124() -> None:
    mock = _make(FailureMode.TIMEOUT)
    with pytest.raises(CliExecutionError) as exc:
        mock._bash("napos-cli shop-commodity groups --json")
    assert exc.value.exit_code == 124


def test_failure_unauthorized_raises_401() -> None:
    mock = _make(FailureMode.UNAUTHORIZED)
    with pytest.raises(CliExecutionError) as exc:
        mock._bash("napos-cli shop-commodity groups --json")
    assert exc.value.exit_code == 401


def test_failure_malformed_response_truncates_payload() -> None:
    mock = _make(FailureMode.MALFORMED_RESPONSE)
    out = mock._bash("napos-cli shop-commodity groups --json")
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


def test_failure_partial_result_drops_half_the_array() -> None:
    mock = _make(FailureMode.PARTIAL_RESULT)
    out = mock._bash("napos-cli shop-commodity group list --group-id gr1 --json")
    payload = json.loads(out)
    assert len(payload) < 2  # original had 2 SKUs


def test_failure_stale_data_drifts_stock_across_calls() -> None:
    mock = _make(FailureMode.STALE_DATA)
    a = json.loads(mock._bash("napos-cli shop-commodity group list --group-id gr1 --json"))
    b = json.loads(mock._bash("napos-cli shop-commodity group list --group-id gr1 --json"))
    # Same SKU, different stock between consecutive calls — that's the bug
    a_stocks = {s["skuName"]: s["stock"] for s in a if "stock" in s}
    b_stocks = {s["skuName"]: s["stock"] for s in b if "stock" in s}
    assert a_stocks != b_stocks


def test_failure_sku_mismatch_injects_alien_sku() -> None:
    mock = _make(FailureMode.SKU_MISMATCH)
    out = mock._bash("napos-cli shop-commodity group list --group-id gr1 --json")
    payload = json.loads(out)
    assert any("意外SKU" in s["skuName"] for s in payload)


def test_string_failure_value_accepted_for_jsonl_round_trip() -> None:
    """eval_set.jsonl stores failure as string; constructor must accept that."""
    mock = OpenClawCliMock(_state_with_one_required(), injected_failure="timeout")
    with pytest.raises(CliExecutionError):
        mock._bash("napos-cli shop-commodity groups --json")


def test_calls_log_records_failures() -> None:
    mock = _make(FailureMode.UNAUTHORIZED)
    with pytest.raises(CliExecutionError):
        mock._bash("napos-cli shop-commodity groups --json")
    assert mock.calls[-1]["ok"] is False
    assert mock.calls[-1]["exit_code"] == 401
