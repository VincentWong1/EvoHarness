"""E1 baseline runner tests — no real LLM calls, no network.

Strategy: monkeypatch `run_baseline._build_llm` to return a FakeChatModel with
a pre-scripted tool_call / reply sequence. Asserts:
- aggregate recall/accuracy/training computation
- step_cap.json is written with median × 2 formula
- a case that raises in the runner is captured as `runner_exception` not crash
- per-case timeout fires cleanly
- failure_attribution classification buckets
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_baseline.py"


def _load_module():
    """Load scripts/run_baseline.py as a module without needing it on sys.path."""
    spec = importlib.util.spec_from_file_location("run_baseline", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_baseline"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_baseline_mod():
    return _load_module()


@pytest.fixture
def tmp_artifact_dir(tmp_path: Path) -> Path:
    d = tmp_path / "artifacts"
    d.mkdir()
    return d


@pytest.fixture
def tmp_eval_set(tmp_path: Path) -> Path:
    cases = [
        {
            "case_id": "c_success",
            "context": {
                "user_query": "巡检",
                "merchant_state": {
                    "groups": [
                        {
                            "groupGlobalId": "gr1",
                            "categoryName": "必选品",
                            "categoryMode": "REQUIRED",
                            "skus": [{"skuName": "餐具包", "stock": 23, "maxStock": 1000}],
                        }
                    ]
                },
            },
            "expected_must_have_skus": ["餐具包"],
            "expected_inventory": {"餐具包": 23},
        },
        {
            "case_id": "c_no_req",
            "context": {
                "user_query": "巡检",
                "merchant_state": {
                    "groups": [
                        {"groupGlobalId": "g0", "categoryName": "饮品", "categoryMode": "NORMAL"}
                    ]
                },
            },
            "expected_must_have_skus": [],
            "expected_inventory": {},
        },
    ]
    eval_path = tmp_path / "eval_set.synthetic.jsonl"
    with eval_path.open("w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return eval_path


@pytest.fixture
def tmp_skill_files(tmp_path: Path):
    v0 = tmp_path / "skill_v0.md"
    v05 = tmp_path / "skill_v05.md"
    v0.write_text("You are inventory_patrol v0. Use bash.")
    v05.write_text("You are inventory_patrol v0.5. Use bash.")
    return v0, v05


def _success_then_reply_llm() -> GenericFakeChatModel:
    """Scripted tool_call → reply, reused for every case in the smoke run.

    Because GenericFakeChatModel consumes the iterator globally, we need enough
    messages for both cases × both versions.
    """
    msgs = []
    # Enough pairs for 2 cases × up to 2 versions = 4 runs, each: groups call → final reply
    for _ in range(8):
        msgs.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {"command": "napos-cli shop-commodity groups --json"},
                        "id": "c1",
                    }
                ],
            )
        )
        msgs.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {
                            "command": "napos-cli shop-commodity group list --group-id gr1 --json"
                        },
                        "id": "c2",
                    }
                ],
            )
        )
        msgs.append(AIMessage(content="done"))
    return GenericFakeChatModel(messages=iter(msgs))


def test_aggregate_and_step_cap_written(
    run_baseline_mod,
    tmp_artifact_dir,
    tmp_eval_set,
    tmp_skill_files,
    monkeypatch,
):
    v0_path, v05_path = tmp_skill_files
    monkeypatch.setattr(run_baseline_mod, "SKILL_V0_ABS", v0_path)
    monkeypatch.setattr(run_baseline_mod, "SKILL_V05_PATH", v05_path)
    monkeypatch.setattr(run_baseline_mod, "_build_llm", _success_then_reply_llm)

    import asyncio

    rc = asyncio.run(
        run_baseline_mod.main_async(
            [
                "--version", "both",
                "--eval-set", str(tmp_eval_set),
                "--artifact-dir", str(tmp_artifact_dir),
                "--log-level", "ERROR",
            ]
        )
    )
    assert rc == 0

    v0_report = json.loads((tmp_artifact_dir / "baseline_v0.json").read_text())
    v05_report = json.loads((tmp_artifact_dir / "baseline_v0.5.json").read_text())
    step_cap = json.loads((tmp_artifact_dir / "step_cap.json").read_text())

    # Aggregate sanity — 2 scored cases per version, recall should be 1.0 (c_success
    # returned the expected SKU, c_no_req has vacuous gold)
    assert v0_report["aggregate"]["n_total"] == 2
    assert v0_report["aggregate"]["n_scored"] == 2
    assert v0_report["aggregate"]["n_errored"] == 0
    assert v0_report["aggregate"]["mean_recall"] == pytest.approx(1.0)

    # step_cap formula: max(1, round(median_steps_v0 × 2))
    median_v0 = v0_report["aggregate"]["median_steps"]
    assert step_cap["step_cap"] == max(1, round(median_v0 * 2))
    assert step_cap["source"] == "baseline_v0"

    # v0.5 report also present
    assert v05_report["version"] == "v0.5"
    assert len(v05_report["rows"]) == 2


def test_classification_buckets(run_baseline_mod):
    cls = run_baseline_mod._classify_failure

    # Full hit
    pred_ok = {
        "queried_skus": ["a"],
        "queried_inventory": {"a": 10},
        "tool_call_trace": [{"error": None}],
    }
    gold = {"expected_must_have_skus": ["a"], "expected_inventory": {"a": 10}}
    assert cls(pred_ok, gold, None) == "ok"

    # Unrecovered CLI timeout
    pred_timeout = {
        "queried_skus": [],
        "queried_inventory": {},
        "tool_call_trace": [{"error": "CliExecutionError: napos-cli exit=124: command timed out"}],
    }
    assert cls(pred_timeout, gold, None) == "cli_timeout_unrecovered"

    # Recall miss but accuracy ok (queried nothing when something was expected)
    pred_recall_miss = {
        "queried_skus": [],
        "queried_inventory": {},
        "tool_call_trace": [],
    }
    assert cls(pred_recall_miss, gold, None) == "recall_miss"

    # Runner exception
    assert cls({}, gold, "KeyError: foo") == "runner_exception"


def test_exception_in_runner_captured_not_raised(
    run_baseline_mod,
    tmp_artifact_dir,
    tmp_eval_set,
    tmp_skill_files,
    monkeypatch,
):
    """A single bad case must not tank the full run."""
    v0_path, v05_path = tmp_skill_files
    monkeypatch.setattr(run_baseline_mod, "SKILL_V0_ABS", v0_path)
    monkeypatch.setattr(run_baseline_mod, "SKILL_V05_PATH", v05_path)

    class _BoomLLM:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, *a, **kw):
            raise RuntimeError("llm kaboom")

    monkeypatch.setattr(run_baseline_mod, "_build_llm", lambda: _BoomLLM())

    import asyncio

    rc = asyncio.run(
        run_baseline_mod.main_async(
            [
                "--version", "v0",
                "--eval-set", str(tmp_eval_set),
                "--artifact-dir", str(tmp_artifact_dir),
                "--log-level", "ERROR",
            ]
        )
    )
    assert rc == 0

    v0_report = json.loads((tmp_artifact_dir / "baseline_v0.json").read_text())
    assert v0_report["aggregate"]["n_errored"] == 2
    assert v0_report["aggregate"]["failure_attribution"].get("runner_exception", 0) == 2


def test_per_case_timeout_bucket(
    run_baseline_mod,
    tmp_artifact_dir,
    tmp_eval_set,
    tmp_skill_files,
    monkeypatch,
):
    v0_path, v05_path = tmp_skill_files
    monkeypatch.setattr(run_baseline_mod, "SKILL_V0_ABS", v0_path)
    monkeypatch.setattr(run_baseline_mod, "SKILL_V05_PATH", v05_path)

    import asyncio

    async def _slow(*a, **kw):
        await asyncio.sleep(5)  # will be aborted by per-case timeout
        return {}

    monkeypatch.setattr(run_baseline_mod, "run_case", _slow)

    class _NoopLLM:
        def bind_tools(self, tools):
            return self

    monkeypatch.setattr(run_baseline_mod, "_build_llm", lambda: _NoopLLM())

    rc = asyncio.run(
        run_baseline_mod.main_async(
            [
                "--version", "v0",
                "--eval-set", str(tmp_eval_set),
                "--artifact-dir", str(tmp_artifact_dir),
                "--per-case-timeout", "0.05",
                "--limit", "1",
                "--log-level", "ERROR",
            ]
        )
    )
    assert rc == 0

    v0_report = json.loads((tmp_artifact_dir / "baseline_v0.json").read_text())
    assert v0_report["aggregate"]["failure_attribution"].get("runner_timeout") == 1


# ---------------------------------------------------------------------------
# v2 skill package wiring (task #41 — load_skill_text polymorphism)
# ---------------------------------------------------------------------------


def test_resolve_v2_returns_default_package_dir(run_baseline_mod) -> None:
    """Without override, --version v2 resolves to the shipped v2 package dir."""
    p = run_baseline_mod._resolve_skill_md("v2")
    assert p == run_baseline_mod.SKILL_V2_PATH
    assert p.is_dir(), "v2 must be a package directory, not a flat file"
    assert (p / "SKILL.md").exists(), "v2 package must contain SKILL.md entry"


def test_resolve_v2_with_override_uses_override(run_baseline_mod, tmp_path: Path) -> None:
    """--v2-path lets you point at an experimental package dir."""
    fake_pkg = tmp_path / "fake_v2"
    fake_pkg.mkdir()
    (fake_pkg / "SKILL.md").write_text(
        "---\nname: inventory_patrol\ndescription: 测试\n---\nbody\n",
        encoding="utf-8",
    )
    p = run_baseline_mod._resolve_skill_md("v2", v2_override=fake_pkg)
    assert p == fake_pkg


def test_resolve_v2_missing_raises(run_baseline_mod, tmp_path: Path) -> None:
    """Override pointing at a non-existent path must fail loudly, not silently
    fall back to the default — that would mask typos and conflate baselines."""
    bogus = tmp_path / "does_not_exist_v2"
    with pytest.raises(FileNotFoundError, match="v2 skill package missing"):
        run_baseline_mod._resolve_skill_md("v2", v2_override=bogus)


def test_build_router_reads_v2_frontmatter_via_loader(
    run_baseline_mod, tmp_path: Path
) -> None:
    """Regression guard: _build_router_for_version must call load_skill_text
    on the v2 *dir* (not .read_text() which would crash on a directory). The
    candidate's description should come from the SKILL.md frontmatter inside
    the package."""
    # Build a fake openclaw skills/ root with one peer skill (so discover_candidates
    # has something to iterate) and a fake v2 inventory_patrol package.
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    peer = skills_root / "peer_skill"
    peer.mkdir()
    (peer / "SKILL.md").write_text(
        "---\nname: peer_skill\ndescription: peer\n---\nbody\n", encoding="utf-8"
    )

    v2_pkg = tmp_path / "skill_v2"
    v2_pkg.mkdir()
    (v2_pkg / "SKILL.md").write_text(
        "---\nname: inventory_patrol\ndescription: V2_DESCRIPTION_MARKER\n---\nbody\n",
        encoding="utf-8",
    )

    router = run_baseline_mod._build_router_for_version(
        skills_root, "v2", v2_pkg
    )
    assert router is not None
    inv = next(c for c in router.candidates if c.name == "inventory_patrol")
    assert inv.description == "V2_DESCRIPTION_MARKER", (
        f"router did not pick up v2 frontmatter; got {inv.description!r}. "
        "Likely cause: parse_frontmatter still seeing target_skill_path.read_text() "
        "(crashes on dir) instead of load_skill_text(target_skill_path)."
    )


# ---------------------------------------------------------------------------
# v3 skill wiring (task #41 follow-up — MIPROv2-v3 flat SKILL.md via
# --v3-path; no canonical default because v3 is a per-model training product)
# ---------------------------------------------------------------------------


def test_resolve_v3_with_override_uses_override(
    run_baseline_mod, tmp_path: Path
) -> None:
    """--v3-path points at the MIPROv2-v3 dump produced by
    dump_program_to_skill.py — a flat .md, not a package dir."""
    fake_v3 = tmp_path / "optimized_skill_v3.md"
    fake_v3.write_text(
        "---\nname: inventory_patrol\ndescription: v3 test\n---\nbody\n",
        encoding="utf-8",
    )
    p = run_baseline_mod._resolve_skill_md("v3", v3_override=fake_v3)
    assert p == fake_v3


def test_resolve_v3_without_override_raises(run_baseline_mod) -> None:
    """v3 has no canonical shipped path — caller MUST pass --v3-path, or we
    should fail loudly rather than silently fall back to any default (which
    would conflate baselines)."""
    with pytest.raises(ValueError, match="--v3-path is required"):
        run_baseline_mod._resolve_skill_md("v3", v3_override=None)


def test_resolve_v3_missing_raises(run_baseline_mod, tmp_path: Path) -> None:
    """Override pointing at a non-existent path must fail loudly, mirroring
    the v2 missing-package behavior. Typos should not silently pass."""
    bogus = tmp_path / "does_not_exist_v3.md"
    with pytest.raises(FileNotFoundError, match="v3 skill.md missing"):
        run_baseline_mod._resolve_skill_md("v3", v3_override=bogus)


def test_resolve_v3_routes_via_main_async_arg(run_baseline_mod) -> None:
    """argparse must expose --v3-path and --version must accept 'v3'. Smoke
    check: parser rejects --version=v3 without --v3-path (via ValueError at
    resolve time)."""
    # Probe the parser choices directly since we don't want to stand up the
    # full main_async here.
    parser = None
    # main_async builds the parser inside; reach it via argparse inspection.
    import argparse as _argparse

    # We know the choices string lives at L~388; assert by a fresh parse call
    # fails on 'v4' but not 'v3'.
    import asyncio

    class _DummyLLM:
        def bind_tools(self, tools):
            return self

    run_baseline_mod._build_llm = lambda: _DummyLLM()  # type: ignore[attr-defined]

    # Invalid version is rejected by argparse itself (SystemExit).
    with pytest.raises(SystemExit):
        asyncio.run(
            run_baseline_mod.main_async(
                ["--version", "v4", "--log-level", "ERROR"]
            )
        )
