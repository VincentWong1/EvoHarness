"""Baseline runner that drives v0/v0.5 SKILL.md via the local claude CLI.

Why a separate runner: the existing `run_baseline.py` uses LangGraph + the
in-process `OpenClawCliMock`, which needs a chat-completion-shaped LLM
(OpenAI / Anthropic SDK). The Claude Code CLI on this machine is the only LLM
we can reach without external creds — it's a full agent, not a single-shot
ChatCompletion. So we go around the LangGraph layer:

    [eval_set case] → [tmpdir + case.json + PATH=fake_napos_cli] →
    [claude --print --output-format=stream-json --tools Bash --bare
            --system-prompt-file SKILL.md] →
    [parse stream-json: count Bash invocations, capture final reply,
     read OPENCLAW_CALL_LOG to recover true exit codes] →
    [reconstruct pred → metric → JSON report]

This skips D2.3 runner (LangGraph), which means:
- recall/accuracy still come from real LLM behaviour against fake CLI
- tool_call_count is the COUNT of Bash tool_use blocks claude emitted
- queried_skus / queried_inventory are reconstructed by re-parsing the call log
  (since claude doesn't surface tool args in a stable structured field for
  bash invocations the way an Anthropic ChatCompletion tool_use would for a
  typed tool — but the wrapper logs them for us)

Smoke-only output. Both the synthetic GT and the layer-1 mock layer-2 gap
still apply (see data/inventory_patrol/mock_fidelity_report.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from self_deep_agents.optimizer.metrics import inventory_patrol as M  # noqa: E402

logger = logging.getLogger(__name__)


SKILL_V0_PATHS = [
    Path("/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md"),
    REPO_ROOT / "openclaw_merchant_assistant" / "skills" / "inventory_patrol" / "skill.md",
]
SKILL_V05_PATH = REPO_ROOT / "data" / "inventory_patrol" / "skill_v0.5.md"
EVAL_SET_PATH = REPO_ROOT / "data" / "inventory_patrol" / "eval_set.synthetic.jsonl"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "skills" / "inventory_patrol"
FAKE_CLI_DIR = REPO_ROOT / "scripts" / "fake_napos_cli"


# Appended to the SKILL.md to tell claude how to drive the fake CLI.
# The original SKILL.md targets the openclaw runtime which already pre-binds
# the bash interpreter to napos-cli — here we need to make that explicit.
#
# Improvement direction 1 (2026-05-06): the previous hint described what tools
# are available but didn't *order* the model to use them. Result: ~87% of
# recall_miss were "chat_bailout" — claude opened with "请提供数据来源" and
# never called napos-cli at all. The lines below put the obligatory first
# action up front and explicitly bans the bailout patterns we observed.
_DRIVER_HINT = """\

---

## 执行约定（本测评环境，最高优先级）

**第一步必须立即执行**，禁止反问用户、禁止寒暄、禁止给"使用说明"：
```bash
napos-cli shop-commodity groups --json
```

随后按 SKILL.md 的工作流推进。补充硬性规则：
- 工具通道：只能用 `Bash` 调 `napos-cli`（已在 PATH 中）。**不要** `ls`/`find`/
  `cat` 探当前目录、不要找 csv/excel/数据库；本环境没有这些。
- **禁止以下回复模式**（出现即视为失败）：「请提供数据来源/文件路径/系统接口」、
  「我没有访问 XX 系统的权限」、「请告诉我必选品清单」、「需要您提供更多信息」。
  数据**只能**从上面那条 napos-cli 命令拿到。
- 若 `napos-cli` 返回错误，按 SKILL.md 处理（重试或终止），但仍**禁止转向问用户**。
- 完成全部步骤后给出人类可读的最终答复（包括「无需告警」也要明确说出）。
"""


def _resolve_skill(version: str) -> Path:
    if version == "v0":
        for p in SKILL_V0_PATHS:
            if p.exists():
                return p
        raise FileNotFoundError(f"v0 skill.md not found in: {SKILL_V0_PATHS}")
    if version == "v0.5":
        if not SKILL_V05_PATH.exists():
            raise FileNotFoundError(f"v0.5 skill.md missing: {SKILL_V05_PATH}")
        return SKILL_V05_PATH
    raise ValueError(f"Unknown version: {version}")


def _load_eval_set(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"eval set missing: {path}")
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _make_system_prompt_file(skill_text: str, tmpdir: Path) -> Path:
    p = tmpdir / "skill.md"
    p.write_text(skill_text + _DRIVER_HINT)
    return p


def _parse_stream(stream_lines: list[str]) -> dict[str, Any]:
    """Walk the stream-json output and pull what we need.

    Returns:
        n_tool_uses: number of distinct Bash tool_use blocks claude emitted
        final_text: concatenated text content of the last assistant message
        result_obj: the trailing `result` object (cost, duration, etc.)
        terminal_reason: terminate state ("completed" / "max_turns" / "error")
    """
    n_tool_uses = 0
    last_assistant_text = ""
    result_obj: dict[str, Any] = {}
    terminal_reason = "unknown"

    for raw in stream_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            evt = json.loads(raw)
        except json.JSONDecodeError:
            continue

        et = evt.get("type")
        if et == "assistant":
            msg = evt.get("message", {})
            text_parts: list[str] = []
            for block in msg.get("content", []) or []:
                btype = block.get("type")
                if btype == "tool_use" and block.get("name") == "Bash":
                    n_tool_uses += 1
                elif btype == "text":
                    text_parts.append(block.get("text", ""))
            if text_parts:
                last_assistant_text = "".join(text_parts)
        elif et == "result":
            result_obj = evt
            terminal_reason = evt.get("terminal_reason", evt.get("subtype", "unknown"))

    return {
        "n_tool_uses": n_tool_uses,
        "final_text": last_assistant_text,
        "result_obj": result_obj,
        "terminal_reason": terminal_reason,
    }


_GROUP_LIST_GID_RE = re.compile(r"--group-id\s+(\S+)")


def _reconstruct_pred(call_log: list[dict], stream_summary: dict[str, Any]) -> dict[str, Any]:
    """Walk the call log to reconstruct queried_skus / queried_inventory.

    Same semantics as `inventory_patrol_runner._extract_pred` but operates on
    the fake CLI's per-call log instead of LangGraph's tool_results.
    """
    queried_group_ids: list[str] = []
    cli_failures: list[dict] = []

    for call in call_log:
        cmd = call.get("cmdline", "")
        # Track ALL napos-cli failures regardless of subcommand (timeout on
        # `groups` call also counts — it's the most common real failure mode).
        if not call.get("ok"):
            cli_failures.append(call)
            continue
        if "shop-commodity group list" in cmd:
            gid_m = _GROUP_LIST_GID_RE.search(cmd)
            if gid_m:
                queried_group_ids.append(gid_m.group(1))

    return {
        "_raw_queried_group_ids": queried_group_ids,
        "tool_call_count": stream_summary["n_tool_uses"],
        # call_log only logs napos-cli invocations (fake_napos_cli intercepts
        # them); plain bash calls (ls/grep/...) don't show up. So this is the
        # "agent actually went through the right tool channel" counter.
        "napos_cli_call_count": len(call_log),
        "tool_call_trace": call_log,
        "final_reply": stream_summary["final_text"],
        "cli_failures": cli_failures,
        "terminal_reason": stream_summary["terminal_reason"],
    }


def _materialize_pred_from_groups(
    raw_pred: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    """Replay the recorded successful group-list calls to fill stock_by_sku.

    We re-run OpenClawCliMock against the case state for each group_id the
    agent successfully queried — same merchant_state, same injected_failure —
    and read the SKUs the agent would have seen. This matches what the agent
    perceived without us hijacking its responses mid-flight.
    """
    from self_deep_agents.contracts.failure_taxonomy import FailureMode
    from self_deep_agents.harness.tools.openclaw_cli_mock import (
        CliExecutionError,
        OpenClawCliMock,
    )

    ctx = case.get("context") or {}
    state = ctx.get("merchant_state") or {}
    injected = state.get("injected_cli_failure") or ctx.get("injected_cli_failure")
    failure: FailureMode | None = None
    if isinstance(injected, str):
        try:
            failure = FailureMode(injected)
        except ValueError:
            failure = None

    queried_skus: list[str] = []
    queried_inventory: dict[str, Any] = {}
    seen: set[str] = set()

    for gid in raw_pred.get("_raw_queried_group_ids", []):
        mock = OpenClawCliMock(state, injected_failure=failure)
        try:
            payload = json.loads(mock._dispatch(f"napos-cli shop-commodity group list --group-id {gid} --json"))
        except (CliExecutionError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            name = entry.get("skuName")
            if not isinstance(name, str):
                continue
            if name not in seen:
                queried_skus.append(name)
                seen.add(name)
            queried_inventory[name] = entry.get("stock")

    pred = dict(raw_pred)
    pred.pop("_raw_queried_group_ids", None)
    pred["queried_skus"] = queried_skus
    pred["queried_inventory"] = queried_inventory
    return pred


def _classify(pred: dict[str, Any], gold: dict[str, Any], error: str | None) -> str:
    if error is not None:
        return "runner_exception"
    if pred.get("terminal_reason") == "max_turns":
        return "max_turns_reached"

    # `chat_bailout` (改进方向 3): agent never went through the napos-cli
    # channel at all — either 0 tool calls, or only ran unrelated bash
    # (ls/grep/etc.). Distinguish from `recall_miss` so we can tell "model
    # never started" from "model started but missed SKUs".
    #
    # Vacuous-gold archetypes (no_required / empty_required) intentionally
    # expect the agent to NOT alert; if it correctly does nothing AND the
    # final reply isn't a "please give me data" bailout, treat as ok.
    napos_calls = pred.get("napos_cli_call_count")
    if napos_calls is None:
        # Backward compat: derive from trace length if present.
        napos_calls = len(pred.get("tool_call_trace") or [])
    expected_skus = list(gold.get("expected_must_have_skus", []))
    if napos_calls == 0:
        if not expected_skus:
            # Vacuous gold + no napos-cli call. Could be legitimate
            # (agent correctly recognised "no REQUIRED group → don't act")
            # OR a bailout that happens to land on an empty-gold case.
            # Use a cheap heuristic on final_reply to disambiguate.
            reply = (pred.get("final_reply") or "").lower()
            bailout_markers = ("请提供", "请告诉", "请问您", "需要您提供", "需要更多信息")
            if any(m in reply for m in bailout_markers):
                return "chat_bailout"
            return "ok"
        return "chat_bailout"

    cli_failures = pred.get("cli_failures") or []
    if cli_failures and not pred.get("queried_skus"):
        ec = cli_failures[0].get("exit_code_logical")
        if ec == 124:
            return "cli_timeout_unrecovered"
        if ec == 401:
            return "cli_unauthorized_unrecovered"
        return "cli_error_unrecovered"
    r = M.recall_metric(pred, gold)
    a = M.accuracy_metric(pred, gold)
    if r >= 0.999 and a >= 0.999:
        return "ok"
    if r < 0.5:
        return "recall_miss"
    if a < 0.5:
        return "accuracy_miss"
    return "partial_success"


async def _run_one(
    *,
    skill_path: Path,
    case: dict[str, Any],
    per_case_timeout_s: float,
    model: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "case_id": case.get("case_id"),
        "error": None,
        "pred": None,
        "report": None,
        "classification": None,
        "wall_ms": None,
    }

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        case_file = td_path / "case.json"
        case_file.write_text(json.dumps(case, ensure_ascii=False))
        call_log = td_path / "call_log.jsonl"
        sys_prompt = _make_system_prompt_file(skill_path.read_text(), td_path)

        env = os.environ.copy()
        env["PATH"] = f"{FAKE_CLI_DIR}:{env.get('PATH', '')}"
        env["OPENCLAW_CASE_FILE"] = str(case_file)
        env["OPENCLAW_CALL_LOG"] = str(call_log)

        cmd = [
            "claude",
            "--bare",
            "--print",
            "--output-format=stream-json",
            "--verbose",  # required for stream-json
            "--tools", "Bash",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            "--append-system-prompt", sys_prompt.read_text(),
            "--model", model,
            (case.get("context") or {}).get("user_query") or "",
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=per_case_timeout_s
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                row["error"] = f"per_case_timeout ({per_case_timeout_s}s)"
                row["classification"] = "runner_timeout"
                row["wall_ms"] = int((time.perf_counter() - t0) * 1000)
                return row

            stdout = stdout_b.decode("utf-8", errors="replace")
            stderr = stderr_b.decode("utf-8", errors="replace")
            stream_summary = _parse_stream(stdout.splitlines())

            log_entries: list[dict] = []
            if call_log.exists():
                for line in call_log.read_text().splitlines():
                    if line.strip():
                        try:
                            log_entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

            raw_pred = _reconstruct_pred(log_entries, stream_summary)
            pred = _materialize_pred_from_groups(raw_pred, case)

            gold = {
                "expected_must_have_skus": case.get("expected_must_have_skus", []),
                "expected_inventory": case.get("expected_inventory", {}),
            }
            report = M.reporting_metric(pred, gold)
            classification = _classify(pred, gold, None)

            # Strip heavy fields from the persisted row to keep JSON readable
            row["pred"] = {
                "queried_skus": pred["queried_skus"],
                "queried_inventory": pred["queried_inventory"],
                "tool_call_count": pred["tool_call_count"],
                "napos_cli_call_count": pred.get("napos_cli_call_count", 0),
                "final_reply": (pred["final_reply"] or "")[:500],
                "terminal_reason": pred["terminal_reason"],
                "cli_failure_count": len(pred.get("cli_failures") or []),
            }
            row["report"] = report
            row["classification"] = classification
            row["claude_result"] = {
                k: stream_summary["result_obj"].get(k)
                for k in ("duration_ms", "num_turns", "total_cost_usd", "is_error")
            }
            if proc.returncode and proc.returncode != 0:
                row["error"] = f"claude exit={proc.returncode}; stderr_tail={stderr[-300:]}"
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["classification"] = "runner_exception"
            row["traceback"] = traceback.format_exc(limit=3)

    row["wall_ms"] = int((time.perf_counter() - t0) * 1000)
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if r["report"] is not None]
    recalls = [r["report"]["recall"] for r in ok_rows]
    accs = [r["report"]["accuracy"] for r in ok_rows]
    trains = [r["report"]["training_score"] for r in ok_rows]
    steps = [r["report"]["steps"] for r in ok_rows]
    walls = [r["wall_ms"] for r in rows if r["wall_ms"] is not None]
    classes = Counter(r["classification"] for r in rows)
    return {
        "n_total": len(rows),
        "n_scored": len(ok_rows),
        "n_errored": len(rows) - len(ok_rows),
        "mean_recall": statistics.fmean(recalls) if recalls else None,
        "mean_accuracy": statistics.fmean(accs) if accs else None,
        "mean_training_score": statistics.fmean(trains) if trains else None,
        "median_steps": statistics.median(steps) if steps else None,
        "p90_steps": _percentile(steps, 90) if steps else None,
        "median_wall_ms": statistics.median(walls) if walls else None,
        "failure_attribution": dict(classes.most_common()),
    }


def _percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _pin_step_cap(v0_report: dict[str, Any], out_path: Path) -> int:
    median = v0_report["aggregate"].get("median_steps") or 0
    step_cap = max(1, int(round(median * 2)))
    out_path.write_text(
        json.dumps(
            {
                "step_cap": step_cap,
                "source": "baseline_v0_via_claude_cli",
                "median_steps_v0": median,
                "formula": "max(1, round(median_v0 * 2))",
                "note": "Smoke-only via claude CLI; layer-2 mock gap and synthetic GT still apply.",
            },
            indent=2,
        )
    )
    return step_cap


async def _run_version(
    *,
    version: str,
    skill_path: Path,
    cases: list[dict[str, Any]],
    per_case_timeout_s: float,
    model: str,
    artifact_dir: Path,
) -> dict[str, Any]:
    logger.info("running %s on %d cases (skill=%s)", version, len(cases), skill_path)
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        row = await _run_one(
            skill_path=skill_path, case=case, per_case_timeout_s=per_case_timeout_s, model=model
        )
        rows.append(row)
        logger.info(
            "  [%s] %d/%d  case=%s  cls=%s  wall=%dms  err=%s",
            version, i, len(cases), row["case_id"], row["classification"], row["wall_ms"] or 0,
            (row["error"] or "")[:80],
        )
    return {
        "version": version,
        "skill_path": str(skill_path),
        "model": model,
        "aggregate": _aggregate(rows),
        "rows": rows,
    }


async def main_async(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v0", "v0.5", "both"], default="both")
    parser.add_argument("--limit", type=int, default=5, help="Smoke: only first N cases")
    parser.add_argument("--case-ids", nargs="+", default=None,
                        help="Run only these case_ids (overrides --limit)")
    parser.add_argument("--per-case-timeout", type=float, default=180.0)
    parser.add_argument("--model", default="sonnet", help="claude model alias (haiku may be unavailable on local proxy)")
    parser.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s — %(message)s",
    )

    cases = _load_eval_set(args.eval_set)
    if args.case_ids:
        wanted = set(args.case_ids)
        cases = [c for c in cases if c.get("case_id") in wanted]
        missing = wanted - {c.get("case_id") for c in cases}
        if missing:
            logger.warning("case_ids not found: %s", missing)
    elif args.limit:
        cases = cases[: args.limit]
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    versions = ["v0", "v0.5"] if args.version == "both" else [args.version]
    reports: dict[str, dict[str, Any]] = {}
    for v in versions:
        skill_path = _resolve_skill(v)
        report = await _run_version(
            version=v,
            skill_path=skill_path,
            cases=cases,
            per_case_timeout_s=args.per_case_timeout,
            model=args.model,
            artifact_dir=args.artifact_dir,
        )
        reports[v] = report
        out = args.artifact_dir / f"baseline_via_cli_{v}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        logger.info("wrote %s", out)

    if "v0" in reports:
        cap = _pin_step_cap(reports["v0"], args.artifact_dir / "step_cap.json")
        logger.info("pinned STEP_CAP = %d", cap)

    print()
    for v, rep in reports.items():
        agg = rep["aggregate"]
        print(
            f"== {v} (claude {args.model}, n={agg['n_total']}) =="
            f"\n  scored: {agg['n_scored']} (errors: {agg['n_errored']})"
            f"\n  recall:   {agg['mean_recall']}"
            f"\n  accuracy: {agg['mean_accuracy']}"
            f"\n  training: {agg['mean_training_score']}"
            f"\n  steps med/p90: {agg['median_steps']}/{agg['p90_steps']}"
            f"\n  wall median:   {agg['median_wall_ms']}ms"
            f"\n  failures: {agg['failure_attribution']}"
        )
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
