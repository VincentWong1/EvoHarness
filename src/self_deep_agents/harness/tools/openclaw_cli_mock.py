"""Mock napos-cli for offline DSPy evaluation of inventory_patrol skill.

Why bash-shaped, not typed: the real openclaw harness exposes OpenCLI as a
shell-style tool (the model sees `napos-cli shop-commodity ...` as a bash
command in SKILL.md and emits a tool_call against a `bash` tool, not against
typed `get_groups()` / `list_skus()`). Exposing typed tools here would make the
agent's call path diverge from production — see conversation 2026-04-30.

What this mock guarantees (Phase D1, layer-1 only):
- Tool signature `bash(command: str) -> str` mirrors the real OpenCLI seam.
- Dispatcher recognises `napos-cli shop-commodity groups [--json]` and
  `napos-cli shop-commodity group list --group-id <gid> [--json]`.
- Per-case `merchant_state` is the source of truth for the response payload.
- `injected_cli_failure` (one of `FailureMode` values) deterministically
  replaces success with the matching failure shape.
- Unknown commands return non-zero exit-shaped errors; the mock NEVER
  fabricates a "perfect" response (progress D1 hard rule, R4-adjacent).

What this mock does NOT model (layer-2 fidelity gap, see fidelity report):
- Real envelope shape (e.g. `{"code": 0, "data": {...}}` wrapper)
- Field ordering, null vs missing, type polymorphism (`"1000"` vs `1000`)
- Pagination cursors, error HTML pages instead of JSON
Closing layer-2 requires real Langfuse tool traces (Phase B + replay).
"""

from __future__ import annotations

import json
import logging
import re
import shlex
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from self_deep_agents.contracts.failure_taxonomy import FailureMode

logger = logging.getLogger(__name__)


class CliExecutionError(RuntimeError):
    """Mirrors a non-zero exit + stderr from a real CLI invocation.

    Surfaces to LangChain as a tool error → ToolMessage(error=True), so the
    agent sees the same shape it would in production when napos-cli fails.
    """

    def __init__(self, exit_code: int, stderr: str) -> None:
        super().__init__(f"napos-cli exit={exit_code}: {stderr}")
        self.exit_code = exit_code
        self.stderr = stderr


class _BashInput(BaseModel):
    command: str = Field(description="Shell command to execute, e.g. 'napos-cli shop-commodity groups --json'")


def _format_groups_response(groups: list[dict[str, Any]]) -> str:
    """Mirror the shape of `napos-cli shop-commodity groups --json` output.

    Layer-2 simplification: a flat array of {groupGlobalId, categoryName, categoryMode}.
    Real CLI may wrap in {"code":0,"data":[...]} — see fidelity report.
    """
    payload = [
        {
            "groupGlobalId": g["groupGlobalId"],
            "categoryName": g["categoryName"],
            "categoryMode": g["categoryMode"],
        }
        for g in groups
    ]
    return json.dumps(payload, ensure_ascii=False)


def _format_group_list_response(skus: list[dict[str, Any]]) -> str:
    """Mirror the shape of `napos-cli shop-commodity group list --group-id X --json`."""
    payload = []
    for s in skus:
        entry: dict[str, Any] = {"skuName": s["skuName"]}
        # Preserve null and missing semantics distinctly (issue #4 maxstock_zero_div)
        if "stock" in s:
            entry["stock"] = s["stock"]
        if "maxStock" in s:
            entry["maxStock"] = s["maxStock"]
        payload.append(entry)
    return json.dumps(payload, ensure_ascii=False)


def _inject_failure(mode: FailureMode, intended_payload: str, *, call_index: int = 0) -> str:
    """Replace a success payload with the matching failure shape.

    For STALE_DATA we mutate `stock` deterministically based on call_index so
    the same SKU returns drifting values across consecutive calls in one run.
    """
    if mode is FailureMode.TIMEOUT:
        raise CliExecutionError(124, "command timed out after 30s")
    if mode is FailureMode.UNAUTHORIZED:
        raise CliExecutionError(401, '{"error":"unauthorized","message":"token expired"}')
    if mode is FailureMode.MALFORMED_RESPONSE:
        # Truncated mid-field — common real failure when upstream JSON encoder dies
        return intended_payload[: max(1, len(intended_payload) // 2)]
    if mode is FailureMode.PARTIAL_RESULT:
        try:
            arr = json.loads(intended_payload)
        except json.JSONDecodeError:
            return intended_payload
        if isinstance(arr, list) and len(arr) > 1:
            return json.dumps(arr[: max(1, len(arr) // 2)], ensure_ascii=False)
        return intended_payload
    if mode is FailureMode.STALE_DATA:
        try:
            arr = json.loads(intended_payload)
        except json.JSONDecodeError:
            return intended_payload
        if isinstance(arr, list):
            for entry in arr:
                if isinstance(entry, dict) and isinstance(entry.get("stock"), int):
                    entry["stock"] = max(0, entry["stock"] + (call_index * 7) - 3)
        return json.dumps(arr, ensure_ascii=False)
    if mode is FailureMode.SKU_MISMATCH:
        try:
            arr = json.loads(intended_payload)
        except json.JSONDecodeError:
            return intended_payload
        if isinstance(arr, list):
            arr.append({"skuName": "意外SKU(他组泄漏)", "stock": 1, "maxStock": 100})
            if len(arr) > 1:
                arr.pop(0)
        return json.dumps(arr, ensure_ascii=False)
    raise CliExecutionError(2, f"unknown failure mode injected: {mode}")


_GROUPS_RE = re.compile(r"^napos-cli\s+shop-commodity\s+groups(\s|$)")
_GROUP_LIST_RE = re.compile(r"^napos-cli\s+shop-commodity\s+group\s+list(\s|$)")


class OpenClawCliMock:
    """Holds one merchant_state for the duration of one eval-set case run.

    Usage:
        mock = OpenClawCliMock(merchant_state=case["context"]["merchant_state"],
                               injected_failure=case["context"].get("injected_cli_failure"))
        tool = mock.as_tool()
        # bind `tool` into ToolRegistry → graph.compile()
    """

    def __init__(
        self,
        merchant_state: dict[str, Any],
        injected_failure: FailureMode | str | None = None,
    ) -> None:
        self._state = merchant_state
        self._failure: FailureMode | None
        if injected_failure is None:
            self._failure = None
        elif isinstance(injected_failure, FailureMode):
            self._failure = injected_failure
        else:
            self._failure = FailureMode(injected_failure)
        self._call_index = 0
        self.calls: list[dict[str, Any]] = []  # observability for runner / tests

    def _maybe_inject(self, payload: str) -> str:
        if self._failure is None:
            return payload
        return _inject_failure(self._failure, payload, call_index=self._call_index)

    def _dispatch(self, command: str) -> str:
        cmd = command.strip()
        if _GROUPS_RE.match(cmd):
            groups = self._state.get("groups", [])
            return self._maybe_inject(_format_groups_response(groups))

        if _GROUP_LIST_RE.match(cmd):
            try:
                tokens = shlex.split(cmd)
            except ValueError as e:
                raise CliExecutionError(2, f"shell parse error: {e}") from e
            group_id: str | None = None
            it = iter(tokens)
            for tok in it:
                if tok == "--group-id":
                    group_id = next(it, None)
            if group_id is None:
                raise CliExecutionError(2, "missing required option: --group-id")
            target = next(
                (g for g in self._state.get("groups", []) if g.get("groupGlobalId") == group_id),
                None,
            )
            if target is None:
                # Real CLI returns 0 with empty array OR returns 404 — we pick
                # the latter to keep "未命中合成完美响应" hard rule honest.
                raise CliExecutionError(
                    404, f'{{"error":"group_not_found","groupGlobalId":"{group_id}"}}'
                )
            skus = target.get("skus", [])
            return self._maybe_inject(_format_group_list_response(skus))

        raise CliExecutionError(127, f"command not found or not mocked: {cmd[:120]}")

    def _bash(self, command: str) -> str:
        self._call_index += 1
        record: dict[str, Any] = {"call_index": self._call_index, "command": command}
        try:
            out = self._dispatch(command)
            record["ok"] = True
            record["output_preview"] = out[:200]
        except CliExecutionError as exc:
            record["ok"] = False
            record["exit_code"] = exc.exit_code
            record["stderr"] = exc.stderr
            self.calls.append(record)
            raise
        self.calls.append(record)
        return out

    def as_tool(self) -> StructuredTool:
        return StructuredTool.from_function(
            func=self._bash,
            name="bash",
            description=(
                "Execute a shell command. Use for napos-cli invocations like "
                "`napos-cli shop-commodity groups --json` and "
                "`napos-cli shop-commodity group list --group-id <id> --json`. "
                "Returns raw stdout. Raises on non-zero exit with stderr."
            ),
            args_schema=_BashInput,
        )
