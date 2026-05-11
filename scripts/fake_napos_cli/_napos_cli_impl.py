"""Fake napos-cli implementation. Invoked via the `napos-cli` bash wrapper.

Per-case state is read from env:
- OPENCLAW_CASE_FILE        path to JSON file with the eval_set case object
- OPENCLAW_CALL_LOG         (optional) path to append-each-call JSONL log

Exit codes mirror real CLI semantics. POSIX clamps exit codes to [0,255], so we
map > 255 codes (404, 401) onto a stable rotation: 401 → 41, 404 → 44, leaving
124 (timeout) and 127 (not-found) intact. The runner reads the call log to
recover the true exit code unaffected by this clamp.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from self_deep_agents.contracts.failure_taxonomy import FailureMode  # noqa: E402
from self_deep_agents.harness.tools.openclaw_cli_mock import (  # noqa: E402
    CliExecutionError,
    OpenClawCliMock,
)


# Map mock's logical exit code -> POSIX-safe shell exit code (≤255).
_POSIX_EXIT_MAP = {
    401: 41,   # unauthorized
    404: 44,   # group_not_found
}


def _to_shell_exit(code: int) -> int:
    return _POSIX_EXIT_MAP.get(code, code & 0xFF)


def _log_call(record: dict) -> None:
    log_path = os.environ.get("OPENCLAW_CALL_LOG")
    if not log_path:
        return
    record["wall_ts"] = time.time()
    with open(log_path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    case_path = os.environ.get("OPENCLAW_CASE_FILE")
    if not case_path or not os.path.exists(case_path):
        print(
            f'{{"error":"missing OPENCLAW_CASE_FILE: {case_path}"}}',
            file=sys.stderr,
        )
        return 2

    with open(case_path) as f:
        case = json.load(f)
    ctx = case.get("context") or {}
    merchant_state = ctx.get("merchant_state") or {}
    # injected_cli_failure may live either on context (legacy) or inside
    # merchant_state (synthesizer v0). Prefer the latter.
    injected = merchant_state.get("injected_cli_failure") or ctx.get("injected_cli_failure")

    failure: FailureMode | None = None
    if isinstance(injected, str):
        try:
            failure = FailureMode(injected)
        except ValueError:
            pass

    mock = OpenClawCliMock(merchant_state=merchant_state, injected_failure=failure)
    cmdline = "napos-cli " + " ".join(sys.argv[1:])

    record: dict = {
        "argv": sys.argv,
        "cmdline": cmdline,
        "case_id": case.get("case_id"),
    }

    try:
        out = mock._dispatch(cmdline)
    except CliExecutionError as exc:
        record["ok"] = False
        record["exit_code_logical"] = exc.exit_code
        record["stderr"] = exc.stderr
        _log_call(record)
        sys.stderr.write(exc.stderr)
        return _to_shell_exit(exc.exit_code)

    record["ok"] = True
    record["exit_code_logical"] = 0
    record["output_chars"] = len(out)
    _log_call(record)
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
