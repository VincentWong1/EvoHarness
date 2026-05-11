"""inventory_patrol-specific harness-output parser.

The LangGraph harness orchestration now lives in
`optimizer/runners/framework.py`. This file owns only the domain parsing:
walking `HarnessOutput.tool_call_trace` to extract `queried_skus` /
`queried_inventory` from `napos-cli shop-commodity group list` outputs.

Output schema (must stay aligned with `metric.py` allowlist + framework
metric field-name dispatch):
    {
        "queried_skus":         list[str],
        "queried_inventory":    dict[str, int | None],
    }

Layer-2 fidelity caveat (see data/inventory_patrol/mock_fidelity_report.md):
the mock returns simplified payloads, so `queried_inventory` is parsed from
those simplified shapes — the runner cannot pretend it understands real
napos-cli envelopes.
"""

from __future__ import annotations

import json
from typing import Any

from self_deep_agents.optimizer.adapter import HarnessOutput


def _parse_command(call: dict[str, Any]) -> str:
    """Extract the bash `command` arg from a tool_results record."""
    args = call.get("arguments") or {}
    if isinstance(args, dict):
        cmd = args.get("command", "")
        return cmd if isinstance(cmd, str) else ""
    return ""


def _safe_json_loads(payload: str) -> Any:
    if not isinstance(payload, str):
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def extract_pred(harness_output: HarnessOutput) -> dict[str, Any]:
    """Walk tool_results and assemble what the agent actually queried.

    `queried_skus` = SKUs surfaced by any successful `group list` call (set,
        deduped). Failed calls do NOT contribute — the agent observably failed
        to retrieve them, so they're recall misses.
    `queried_inventory` = per-SKU stock from the LATEST successful call for
        that SKU (later calls override earlier ones; matches what a downstream
        prompt would believe).

    Framework keys (tool_call_count, tool_call_trace, final_reply,
    routed_skill, routing_failure_mode, wall_ms) are added by framework
    runner code AFTER this function returns; the adapter only needs to
    surface domain pred fields.
    """
    queried_skus: list[str] = []
    seen_skus: set[str] = set()
    queried_inventory: dict[str, int | None] = {}

    for call in harness_output.tool_call_trace:
        if call.get("error"):
            continue
        cmd = _parse_command(call)
        if "shop-commodity group list" not in cmd:
            continue
        payload = _safe_json_loads(call.get("output") or "")
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            name = entry.get("skuName")
            if not isinstance(name, str):
                continue
            if name not in seen_skus:
                queried_skus.append(name)
                seen_skus.add(name)
            queried_inventory[name] = entry.get("stock")

    return {
        "queried_skus": queried_skus,
        "queried_inventory": queried_inventory,
    }


__all__ = ["extract_pred"]
