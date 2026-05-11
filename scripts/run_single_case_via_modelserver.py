"""End-to-end single-case smoke for the modelserver-backed harness.

This is the deepagents replacement for the (now-purged) claude-CLI bypass:
    [eval_set case] -> [LangGraph harness] -> [OpenClawCliMock tool] ->
    [ModelserverChatModel (qwen3-max via TPP)] -> [pred] -> [metric]

What it dumps to /tmp/probe_modelserver_<case_id>/:
    case.json           — the eval-set row
    pred.json           — runner output (queried_skus / inventory / etc.)
    report.json         — metrics
    final_messages.json — full LangGraph state.messages list (incl. tool_calls)
    tool_results.json   — full state.tool_results list
    error.txt           — only if the run crashed

Run with:
    .venv/bin/python scripts/run_single_case_via_modelserver.py \\
        --case-id syn_single_req_threshold_02 --skill v0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from self_deep_agents.llm.modelserver_chat import ModelserverChatModel  # noqa: E402
from self_deep_agents.optimizer.metrics import inventory_patrol as M  # noqa: E402
from self_deep_agents.optimizer.runners.inventory_patrol_runner import run_case  # noqa: E402

logger = logging.getLogger(__name__)

EVAL = REPO_ROOT / "data/inventory_patrol/eval_set.synthetic.jsonl"
SKILL_V0 = Path("/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md")
SKILL_V05 = REPO_ROOT / "data/inventory_patrol/skill_v0.5.md"
DEFAULT_CONFIG = "/Users/wigi/PycharmProjects/ebm_data_augment/config/modelserver.ini"


def _resolve_skill(version: str) -> Path:
    return SKILL_V0 if version == "v0" else SKILL_V05


def _load_case(case_id: str) -> dict[str, Any]:
    for line in EVAL.open():
        if not line.strip():
            continue
        case = json.loads(line)
        if case.get("case_id") == case_id:
            return case
    raise SystemExit(f"case_id {case_id!r} not found in {EVAL}")


def _serialize_message(msg: Any) -> dict[str, Any]:
    """LangChain messages aren't JSON-native — pull the bits we care about."""
    out: dict[str, Any] = {
        "type": getattr(msg, "type", type(msg).__name__),
        "content": msg.content if hasattr(msg, "content") else str(msg),
    }
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        out["tool_calls"] = list(msg.tool_calls)
    if hasattr(msg, "tool_call_id") and msg.tool_call_id:
        out["tool_call_id"] = msg.tool_call_id
    if hasattr(msg, "name") and msg.name:
        out["name"] = msg.name
    if hasattr(msg, "response_metadata") and msg.response_metadata:
        out["response_metadata"] = msg.response_metadata
    return out


async def _run(case_id: str, version: str, config_path: str, model_name: str, output_dir: Path) -> int:
    case = _load_case(case_id)
    skill_path = _resolve_skill(version)
    skill_text = skill_path.read_text()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=2))

    logger.info("Building ModelserverChatModel(model=%s, config=%s)", model_name, config_path)
    llm = ModelserverChatModel(
        model_name=model_name,
        config_path=config_path,
        # Sensible defaults for the smoke; tweak if needed.
        temperature=0.0,
        top_p=0.95,
        top_k=20,
        max_new_tokens=2048,
        enable_thinking=False,
        output_type="stream",
        local=True,  # required from dev machine: vipserver_pre domain not resolvable
    )

    logger.info("Running case %s on skill %s", case_id, version)
    try:
        # We call run_case but also peek into intermediate state by patching
        # the graph result. Simpler: replicate run_case here so we can pull
        # out the full message list before _extract_pred strips it.
        pred = await _run_case_with_dump(skill_text, case, llm, output_dir)
    except Exception:
        (output_dir / "error.txt").write_text(traceback.format_exc())
        logger.exception("Case %s crashed", case_id)
        return 1

    gold = {
        "expected_must_have_skus": case.get("expected_must_have_skus", []),
        "expected_inventory": case.get("expected_inventory", {}),
    }
    report = M.reporting_metric(pred, gold)

    (output_dir / "pred.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2, default=str))
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))

    print()
    print(f"== {case_id} ({version}, {model_name}) ==")
    print(f"  recall:   {report['recall']}")
    print(f"  accuracy: {report['accuracy']}")
    print(f"  steps:    {report['steps']}")
    print(f"  training: {report['training_score']:.4f}")
    print(f"  queried_skus: {pred.get('queried_skus')}")
    print(f"  tool_call_count: {pred.get('tool_call_count')}")
    print(f"  final_reply (first 200 chars): {(pred.get('final_reply') or '')[:200]!r}")
    print(f"  artifacts: {output_dir}/")
    return 0


async def _run_case_with_dump(
    skill_text: str,
    case: dict[str, Any],
    llm: Any,
    output_dir: Path,
) -> dict[str, Any]:
    """Replica of run_case that also dumps full graph state to disk.

    Kept inline to avoid adding a parameter to the production run_case
    signature (which is part of the optimizer contract).
    """
    from langchain_core.messages import HumanMessage

    from self_deep_agents.contracts.failure_taxonomy import FailureMode
    from self_deep_agents.harness.graph.builder import build_graph
    from self_deep_agents.harness.prompts.manager import PromptManager
    from self_deep_agents.harness.tools.openclaw_cli_mock import OpenClawCliMock
    from self_deep_agents.harness.tools.registry import ToolRegistry
    from self_deep_agents.optimizer.runners.inventory_patrol_runner import _extract_pred

    ctx = case.get("context") or {}
    user_query: str = ctx.get("user_query") or ""
    merchant_state: dict[str, Any] = ctx.get("merchant_state") or {}
    injected = ctx.get("injected_cli_failure")
    failure: FailureMode | None
    if injected is None:
        failure = None
    elif isinstance(injected, FailureMode):
        failure = injected
    else:
        failure = FailureMode(injected)

    mock = OpenClawCliMock(merchant_state=merchant_state, injected_failure=failure)
    registry = ToolRegistry([mock.as_tool()])

    pm = PromptManager()
    pm.set_inline("system", skill_text)
    pm.set_inline("planner", "")

    bound_llm = llm.bind_tools(registry.as_list())
    graph = build_graph(bound_llm, pm, tool_registry=registry).compile()

    initial_state = {
        "messages": [HumanMessage(content=user_query)],
        "plan": None,
        "current_step": 0,
        "tool_results": [],
        "verification_result": None,
        "metadata": {"case_id": case.get("case_id")},
    }
    result = await graph.ainvoke(initial_state)

    # Dump full trajectory before reduction.
    messages = result.get("messages") or []
    (output_dir / "final_messages.json").write_text(
        json.dumps([_serialize_message(m) for m in messages], ensure_ascii=False, indent=2)
    )
    (output_dir / "tool_results.json").write_text(
        json.dumps(list(result.get("tool_results") or []), ensure_ascii=False, indent=2, default=str)
    )

    tool_results = list(result.get("tool_results") or [])
    final_reply = ""
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "ai" and isinstance(getattr(msg, "content", None), str):
            final_reply = msg.content
            break

    return _extract_pred(tool_results, final_reply)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", default="syn_single_req_threshold_02")
    parser.add_argument("--skill", choices=["v0", "v0.5"], default="v0")
    parser.add_argument("--config-path", default=DEFAULT_CONFIG)
    parser.add_argument("--model-name", default="aliyun_qwen3-max")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: /tmp/probe_modelserver_<case_id>",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s — %(message)s")

    output_dir = Path(args.output_dir) if args.output_dir else Path(f"/tmp/probe_modelserver_{args.case_id}")
    return asyncio.run(_run(args.case_id, args.skill, args.config_path, args.model_name, output_dir))


if __name__ == "__main__":
    sys.exit(main())
