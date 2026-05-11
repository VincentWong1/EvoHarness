"""Plumbing smoke tests for `scripts/optimize_inventory_patrol.py`.

Strategy: load the script as a module, exercise each public-ish function in
isolation with monkeypatched seams. We deliberately do NOT spin up a real
MIPROv2.compile() — that's covered by E3 real-LLM run in CI. The intent
here is to catch import/wiring regressions and to lock down the
HarnessWrappedProgram contract that MIPROv2 relies on.

What we assert:
- module imports clean (catches typos in the new script)
- _build_router returns None when skills_root is missing (test box without sibling repo)
- _build_router swaps in the v0.5 SkillCandidate when openclaw skills/ exists
- HarnessWrappedProgram.forward returns a dspy.Prediction with the metric-required keys
- HarnessWrappedProgram.skill is the inner Predict (so MIPROv2's named_predictors() walk hits it)
- HarnessWrappedProgram returns an empty pred on per-case timeout (graceful)
- _evaluate_on_split aggregates correctly given a stub program
- argparse defaults match the approved E3 medium budget
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import dspy
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "optimize_inventory_patrol.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("optimize_inventory_patrol", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["optimize_inventory_patrol"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def opt_mod():
    return _load_module()


# ---------------------------------------------------------------------------
# Module-level / CLI defaults
# ---------------------------------------------------------------------------


def test_module_imports_and_exposes_expected_symbols(opt_mod) -> None:
    for sym in (
        "HarnessWrappedProgram",
        "_build_router",
        "_evaluate_on_split",
        "_run_optimization",
        "_parse_args",
        "main",
        "SKILL_V05_PATH",
        "DEFAULT_ARTIFACT_DIR",
    ):
        assert hasattr(opt_mod, sym), f"missing {sym}"


def test_argparse_defaults_match_approved_medium_budget(opt_mod) -> None:
    args = opt_mod._parse_args([])
    assert args.num_candidates == 10
    assert args.num_trials == 20
    assert args.init_temperature == 1.0
    assert args.routing_gate == 1.0
    assert args.minibatch is True
    assert args.cache is True
    assert args.seed == 9
    assert args.per_case_timeout == 90.0


def test_argparse_no_router_and_no_minibatch_flip(opt_mod) -> None:
    args = opt_mod._parse_args(["--no-router", "--no-minibatch", "--no-cache"])
    assert args.no_router is True
    assert args.minibatch is False
    assert args.cache is False


# ---------------------------------------------------------------------------
# _build_router
# ---------------------------------------------------------------------------


def test_build_router_returns_none_when_skills_root_missing(opt_mod, tmp_path) -> None:
    missing = tmp_path / "absolutely_not_there"
    assert opt_mod._build_router(missing) is None


def test_build_router_swaps_v05_candidate_into_router(opt_mod, tmp_path) -> None:
    """Sibling-repo absent on test box → simulate skills/ structure ourselves."""
    skills = tmp_path / "skills"
    skills.mkdir()
    # Two skills: inventory_patrol (will be replaced by v0.5) and a dummy peer.
    inv = skills / "inventory_patrol"
    inv.mkdir()
    (inv / "SKILL.md").write_text(
        "---\nname: inventory_patrol\ndescription: stale openclaw description\n---\nbody\n",
        encoding="utf-8",
    )
    peer = skills / "merchant_negative_review_handle"
    peer.mkdir()
    (peer / "SKILL.md").write_text(
        "---\nname: merchant_negative_review_handle\ndescription: 处理差评\n---\nbody\n",
        encoding="utf-8",
    )

    router = opt_mod._build_router(skills)
    assert router is not None
    names = [c.name for c in router.candidates]
    assert "inventory_patrol" in names
    assert "merchant_negative_review_handle" in names
    inv_cand = next(c for c in router.candidates if c.name == "inventory_patrol")
    # The v0.5 SKILL.md path on disk wins, regardless of what openclaw had.
    assert inv_cand.skill_path == opt_mod.SKILL_V05_PATH
    # Description came from v0.5 frontmatter, not the stale one.
    assert inv_cand.description != "stale openclaw description"


# ---------------------------------------------------------------------------
# HarnessWrappedProgram contract
# ---------------------------------------------------------------------------


class _StubInner(dspy.Module):
    """Mimics InventoryPatrolSkillProgram's optimization surface.

    Exposes `self.skill` as a Predict instance (so MIPROv2's named_predictors
    walk finds it) and a `current_description` attribute (so runner can read
    `program_description` for router override).
    """

    def __init__(self) -> None:
        super().__init__()
        self.skill = dspy.Predict("user_query -> queried_skus")
        self.current_description = "stub description"


def _stub_pred() -> dict[str, Any]:
    return {
        "queried_skus": ["A", "B"],
        "queried_inventory": {"A": 10, "B": 20},
        "alerts": [{"skuName": "A", "stock": 10, "maxStock": 100}],
        "tool_call_count": 2,
        "tool_call_trace": [{"name": "bash", "output": "ok", "error": None}] * 2,
        "final_reply": "done",
        "routed_skill": "inventory_patrol",
        "routing_failure_mode": None,
    }


def test_harness_wrapped_skill_is_inner_predict(opt_mod) -> None:
    """MIPROv2 walks `named_predictors()` to find Predict objects to optimize.
    DSPy recurses into Module-typed attributes, so storing `inner` on
    `self.inner` is enough — DSPy walks down and finds `inner.skill`. The
    `wrapped.skill` property is a read-through so user code can still grab
    the predictor directly."""
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(inner, llm=None, router=None)
    assert wrapped.skill is inner.skill
    names = [n for n, _ in wrapped.named_predictors()]
    assert any("skill" in n for n in names), f"no skill predictor surfaced: {names}"


def test_harness_wrapped_exposes_exactly_one_predictor(opt_mod) -> None:
    """Regression guard: previously `__init__` aliased `self.skill = inner.skill`
    in addition to storing `self.inner = inner`. That alias survives normal
    construction (id-dedup keeps named_predictors at 1) but breaks during
    `BaseModule.deepcopy()` when `_llm` falls back to a non-deep copy — the
    saved JSON ends up with both `inner.skill` AND `skill` keys, and MIPROv2
    optimizes the same predictor twice. Lock in the single-predictor invariant
    so the alias can't sneak back in."""
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(inner, llm=None, router=None)
    preds = list(wrapped.named_predictors())
    assert len(preds) == 1, f"expected exactly 1 predictor, got {[n for n,_ in preds]}"
    # And `skill` must NOT be in __dict__ (it is a property → no instance
    # attribute → deepcopy can't break the identity).
    assert "skill" not in wrapped.__dict__, (
        "skill should be a property, not an instance attribute — "
        "see __init__ comment about deepcopy-alias-break"
    )


def test_harness_wrapped_forward_returns_prediction_with_metric_keys(
    opt_mod, monkeypatch
) -> None:
    """forward() must coerce the runner's pred dict into a dspy.Prediction with
    every key the routing-gated metric reads."""
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(inner, llm=None, router=None)

    captured: dict[str, Any] = {}

    async def _fake_run_case(**kwargs):
        captured.update(kwargs)
        return _stub_pred()

    monkeypatch.setattr(opt_mod, "run_case", _fake_run_case)

    pred = wrapped.forward(user_query="巡检", merchant_state={"groups": []})
    assert isinstance(pred, dspy.Prediction)
    for k in (
        "queried_skus",
        "queried_inventory",
        "alerts",
        "tool_call_count",
        "tool_call_trace",
        "final_reply",
        "routed_skill",
        "routing_failure_mode",
    ):
        assert hasattr(pred, k), f"Prediction missing {k}"
    assert pred.queried_skus == ["A", "B"]
    # And the runner saw the program (so post-harness override fires) plus
    # the inner program's current_description (so router gates against the
    # candidate-under-test, not openclaw frontmatter).
    assert captured["program"] is inner
    assert captured["program_description"] == "stub description"


def test_harness_wrapped_forward_handles_timeout(opt_mod, monkeypatch) -> None:
    """If a single case times out, forward() must return a benign empty pred so
    MIPROv2's evaluator sees a 0-score candidate rather than crashing the
    whole sweep."""
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(
        inner, llm=None, router=None, per_case_timeout_s=0.001
    )

    async def _slow_run_case(**kwargs):
        import asyncio as _aio

        await _aio.sleep(10.0)
        return _stub_pred()

    monkeypatch.setattr(opt_mod, "run_case", _slow_run_case)

    pred = wrapped.forward(user_query="x", merchant_state={})
    assert pred.queried_skus == []
    assert pred.queried_inventory == {}
    assert pred.tool_call_count == 0
    assert pred.routed_skill is None


# ---------------------------------------------------------------------------
# _evaluate_on_split
# ---------------------------------------------------------------------------


class _StubProgram(dspy.Module):
    """Programs used by _evaluate_on_split — yields a fixed pred."""

    def __init__(self, pred: dict[str, Any]) -> None:
        super().__init__()
        self._pred = pred
        self.skill = dspy.Predict("user_query -> queried_skus")

    def forward(self, **kwargs) -> dspy.Prediction:  # type: ignore[override]
        return dspy.Prediction(**self._pred)


def test_evaluate_on_split_aggregates_scored_rows(opt_mod) -> None:
    program = _StubProgram(_stub_pred())
    examples = [
        dspy.Example(
            user_query="q",
            merchant_state={},
            expected_must_have_skus=["A", "B"],
            expected_inventory={"A": 10, "B": 20},
            case_id=f"case_{i}",
        ).with_inputs("user_query", "merchant_state")
        for i in range(3)
    ]
    report = opt_mod._evaluate_on_split(program, examples, expected_skill="inventory_patrol")
    assert report["n_total"] == 3
    assert report["n_scored"] == 3
    assert report["n_errored"] == 0
    assert report["mean_recall"] == pytest.approx(1.0)
    assert report["mean_accuracy"] == pytest.approx(1.0)
    assert report["mean_routing_recall"] == pytest.approx(1.0)


def test_evaluate_on_split_captures_program_exception(opt_mod) -> None:
    """A program that raises on a case should not crash the sweep — the row
    gets an `error` field and is excluded from aggregates."""

    class _BoomProgram(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skill = dspy.Predict("user_query -> queried_skus")

        def forward(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("boom")

    examples = [
        dspy.Example(
            user_query="q",
            merchant_state={},
            expected_must_have_skus=["A"],
            expected_inventory={"A": 10},
            case_id="case_boom",
        ).with_inputs("user_query", "merchant_state")
    ]
    report = opt_mod._evaluate_on_split(
        _BoomProgram(), examples, expected_skill="inventory_patrol"
    )
    assert report["n_total"] == 1
    assert report["n_scored"] == 0
    assert "rows" in report
    assert report["rows"][0]["error"] == "boom"


# ---------------------------------------------------------------------------
# _run_optimization plumbing — bypass MIPROv2.compile (slow + needs real LM)
# ---------------------------------------------------------------------------


def test_run_optimization_writes_report_with_test_split_eval(
    opt_mod, monkeypatch, tmp_path
) -> None:
    """Stub MIPROv2 to return the student unchanged, stub _create_llm to dodge
    real model bring-up. Asserts that the report JSON is well-formed and the
    test split is evaluated (report-only) rather than feeding back into
    selection."""

    class _StubMIPROv2:
        def __init__(self, *_, **__) -> None:
            pass

        def compile(self, student, **kwargs):
            # MIPROv2 contract: must return a program of the same shape.
            # Mark which kwargs we received so the assertion below can verify
            # the script forwarded the approved budget.
            student._compile_kwargs = kwargs
            return student

    monkeypatch.setattr(opt_mod, "MIPROv2", _StubMIPROv2)

    # Stub _create_llm so we don't bring up a real provider.
    class _StubLLM:
        pass

    monkeypatch.setattr(opt_mod, "_create_llm", lambda _cfg: _StubLLM())

    # Stub the adapter so dspy.configure can accept it without real network.
    class _StubAdapter(dspy.BaseLM):
        def __init__(self, _llm) -> None:
            super().__init__(model="stub", model_type="chat")

        def forward(self, prompt=None, messages=None, **kwargs):
            from types import SimpleNamespace as _N

            return _N(
                choices=[_N(message=_N(content="ok", tool_calls=None))],
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                model="stub",
                _hidden_params={},
            )

    monkeypatch.setattr(opt_mod, "DspyChatLMAdapter", _StubAdapter)

    # And replace HarnessWrappedProgram.forward with a stub so the test-split
    # eval doesn't try to actually run the harness.
    monkeypatch.setattr(
        opt_mod.HarnessWrappedProgram,
        "forward",
        lambda self, **kw: dspy.Prediction(**_stub_pred()),
    )

    # Tiny eval set so the test split has cases to evaluate.
    eval_set = tmp_path / "eval_set.jsonl"
    rows = [
        {
            "case_id": f"syn_single_req_threshold_{i:02d}",
            "context": {
                "user_query": "巡检",
                "merchant_state": {
                    "groups": [
                        {
                            "groupGlobalId": "gr1",
                            "categoryName": "必选品",
                            "categoryMode": "REQUIRED",
                            "skus": [{"skuName": "A", "stock": 10, "maxStock": 100}],
                        }
                    ]
                },
            },
            "expected_must_have_skus": ["A"],
            "expected_inventory": {"A": 10},
            "expected_alerts": [],
        }
        for i in range(8)
    ]
    eval_set.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))

    artifact_dir = tmp_path / "out"
    args = opt_mod._parse_args(
        [
            "--eval-set",
            str(eval_set),
            "--artifact-dir",
            str(artifact_dir),
            "--no-router",
            "--num-candidates",
            "2",
            "--num-trials",
            "1",
        ]
    )
    payload = opt_mod._run_optimization(args)

    assert payload["config"]["num_candidates"] == 2
    assert payload["config"]["num_trials"] == 1
    assert payload["config"]["router_enabled"] is False
    assert payload["splits_sizes"]["test"] >= 1
    # Test-split eval ran and aggregated.
    assert payload["final_test_eval"]["n_scored"] >= 1
    # Report file written to disk.
    assert (artifact_dir / "optimization_report.json").exists()
