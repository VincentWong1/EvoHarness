"""Plumbing smoke tests for `scripts/optimize_skill.py` (Stage C1).

Strategy: load the script as a module, exercise each public-ish function with
monkeypatched seams. We deliberately do NOT run a real MIPROv2.compile() —
end-to-end is covered by Stage D1. The intent here is to lock in the generic
adapter-driven contract so future skills can plug in without surgery.

What we assert:
- module imports clean
- argparse requires --skill-name, --samples, --artifact-dir
- HarnessWrappedProgram.forward dispatches via adapter (uses adapter's
  recall_pred / accuracy_pred field names on timeout)
- HarnessWrappedProgram.skill is the inner Predict (single predictor invariant)
- HarnessWrappedProgram returns vacuous pred dict on per-case timeout
- _build_router returns None when skills_root is missing
- _evaluate_on_split aggregates correctly given a stub program
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import dspy
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "optimize_skill.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("optimize_skill", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["optimize_skill"] = module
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
        "DEFAULT_SKILLS_ROOT",
    ):
        assert hasattr(opt_mod, sym), f"missing {sym}"


def test_argparse_requires_skill_name_samples_artifact_dir(opt_mod) -> None:
    with pytest.raises(SystemExit):
        opt_mod._parse_args([])
    with pytest.raises(SystemExit):
        opt_mod._parse_args(["--skill-name", "inventory_patrol"])


def test_argparse_full_invocation_parses(opt_mod, tmp_path) -> None:
    samples = tmp_path / "samples.jsonl"
    samples.write_text("", encoding="utf-8")
    args = opt_mod._parse_args(
        [
            "--skill-name", "inventory_patrol",
            "--samples", str(samples),
            "--artifact-dir", str(tmp_path / "art"),
        ]
    )
    assert args.skill_name == "inventory_patrol"
    assert args.samples == samples
    assert args.artifact_dir == tmp_path / "art"
    assert args.no_mipro is False
    assert args.num_candidates == 10
    assert args.num_trials == 20
    assert args.routing_gate == 1.0


def test_argparse_no_mipro_flag(opt_mod, tmp_path) -> None:
    samples = tmp_path / "s.jsonl"
    samples.write_text("", encoding="utf-8")
    args = opt_mod._parse_args(
        [
            "--skill-name", "inventory_patrol",
            "--samples", str(samples),
            "--artifact-dir", str(tmp_path),
            "--no-mipro",
        ]
    )
    assert args.no_mipro is True


# ---------------------------------------------------------------------------
# _build_router (skill-agnostic now)
# ---------------------------------------------------------------------------


def test_build_router_returns_none_when_skills_root_missing(opt_mod, tmp_path) -> None:
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")
    missing = tmp_path / "absolutely_not_there"
    assert opt_mod._build_router(adapter, missing) is None


def test_build_router_swaps_adapter_default_into_candidates(opt_mod, tmp_path) -> None:
    """Sibling-repo absent on test box → simulate skills/ structure ourselves.
    Validates that _build_router is now adapter-driven (uses adapter.name and
    adapter.default_eval_set_path() for the swap, not hardcoded inventory_patrol)."""
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")

    skills = tmp_path / "skills"
    skills.mkdir()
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

    router = opt_mod._build_router(adapter, skills)
    assert router is not None
    names = [c.name for c in router.candidates]
    assert "inventory_patrol" in names
    assert "merchant_negative_review_handle" in names
    inv_cand = next(c for c in router.candidates if c.name == "inventory_patrol")
    assert inv_cand.skill_path == adapter.default_eval_set_path()
    assert inv_cand.description != "stale openclaw description"


# ---------------------------------------------------------------------------
# HarnessWrappedProgram contract
# ---------------------------------------------------------------------------


class _StubInner(dspy.Module):
    """Mimics SkillProgram's optimization surface. Exposes self.skill as a
    Predict (so MIPROv2 walks find it) and current_description (so router
    can read it for candidate-under-test gating)."""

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
    """Same single-predictor invariant as the inventory_patrol script — the
    wrapped program must expose exactly one predictor (the inner skill) so
    MIPROv2 doesn't waste budget optimizing a duplicate."""
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(
        inner,
        adapter=adapter,
        skill_md_text="body",
        llm=None,
        router=None,
    )
    assert wrapped.skill is inner.skill
    preds = list(wrapped.named_predictors())
    assert len(preds) == 1, f"expected exactly 1 predictor, got {[n for n,_ in preds]}"
    assert "skill" not in wrapped.__dict__


def test_harness_wrapped_forward_dispatches_via_adapter(opt_mod, monkeypatch) -> None:
    """forward() builds a case dict from inputs and passes adapter to run_case.
    Validates the generic dispatch (no skill-name hardcoding in the script)."""
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(
        inner,
        adapter=adapter,
        skill_md_text="body",
        llm=None,
        router=None,
    )

    captured: dict[str, Any] = {}

    async def _fake_run_case(**kwargs):
        captured.update(kwargs)
        return _stub_pred()

    monkeypatch.setattr(opt_mod, "run_case", _fake_run_case)

    pred = wrapped.forward(user_query="巡检", merchant_state={"groups": []})
    assert isinstance(pred, dspy.Prediction)
    assert pred.queried_skus == ["A", "B"]
    # Adapter was forwarded to run_case (so the runner can dispatch).
    assert captured["adapter"] is adapter
    assert captured["program"] is inner
    assert captured["program_description"] == "stub description"
    # The case dict was built with adapter input keys under context.
    assert captured["case"]["context"] == {
        "user_query": "巡检",
        "merchant_state": {"groups": []},
    }


def test_harness_wrapped_forward_handles_timeout(opt_mod, monkeypatch) -> None:
    """Per-case timeout: returns a vacuous pred whose empty values use the
    adapter's declared pred field names (queried_skus, queried_inventory for
    inventory_patrol). No hardcoded field names in the script."""
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")
    inner = _StubInner()
    wrapped = opt_mod.HarnessWrappedProgram(
        inner,
        adapter=adapter,
        skill_md_text="body",
        llm=None,
        router=None,
        per_case_timeout_s=0.001,
    )

    async def _slow_run_case(**kwargs):
        import asyncio as _aio
        await _aio.sleep(10.0)
        return _stub_pred()

    monkeypatch.setattr(opt_mod, "run_case", _slow_run_case)

    pred = wrapped.forward(user_query="x", merchant_state={})
    # Empty values keyed by adapter pred field names.
    assert pred.queried_skus == []
    assert pred.queried_inventory == {}
    assert pred.tool_call_count == 0
    assert pred.routed_skill is None


# ---------------------------------------------------------------------------
# _evaluate_on_split
# ---------------------------------------------------------------------------


def test_evaluate_on_split_aggregates_via_adapter(opt_mod) -> None:
    """Locks in: split eval reads pred fields via adapter (no hardcoded
    inventory_patrol fields in the script)."""
    from self_deep_agents.adapters import get_adapter
    adapter = get_adapter("inventory_patrol")

    class _StubProgram(dspy.Module):
        def forward(self, **inputs: Any) -> dspy.Prediction:
            return dspy.Prediction(**_stub_pred())

    program = _StubProgram()
    examples = [
        dspy.Example(
            user_query="q",
            merchant_state={},
            expected_must_have_skus=["A"],
            expected_inventory={"A": 10},
            case_id=f"syn_t_{i:02d}",
        ).with_inputs("user_query", "merchant_state")
        for i in range(3)
    ]
    report = opt_mod._evaluate_on_split(program, examples, adapter=adapter)
    assert report["n_total"] == 3
    assert report["n_scored"] == 3
    assert report["mean_recall"] == 1.0  # gold {A} ⊆ pred {A,B}
    assert report["mean_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# D1a: orchestration helpers
# ---------------------------------------------------------------------------


def test_count_jsonl_rows_empty(opt_mod, tmp_path) -> None:
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    assert opt_mod._count_jsonl_rows(p) == 0


def test_count_jsonl_rows_ignores_blank_lines(opt_mod, tmp_path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"a":1}\n\n{"a":2}\n   \n{"a":3}\n', encoding="utf-8")
    assert opt_mod._count_jsonl_rows(p) == 3


def test_file_sha256_returns_none_when_missing(opt_mod, tmp_path) -> None:
    assert opt_mod._file_sha256(tmp_path / "nope") is None


def test_file_sha256_is_stable_hex(opt_mod, tmp_path) -> None:
    p = tmp_path / "x.txt"
    p.write_bytes(b"hello")
    h = opt_mod._file_sha256(p)
    assert isinstance(h, str) and len(h) == 64
    # stable across calls
    assert opt_mod._file_sha256(p) == h


def test_maybe_expand_samples_skips_when_at_or_above_threshold(
    opt_mod, tmp_path, monkeypatch
) -> None:
    samples = tmp_path / "s.jsonl"
    samples.write_text('{"a":1}\n{"a":2}\n{"a":3}\n', encoding="utf-8")
    art = tmp_path / "art"
    art.mkdir()

    # Should NOT load expand_samples at all when count >= threshold.
    def _boom(name: str):
        raise AssertionError(f"should not be called, got {name}")
    monkeypatch.setattr(opt_mod, "_load_sibling_script", _boom)

    out = opt_mod._maybe_expand_samples(
        skill_name="inventory_patrol",
        samples=samples,
        artifact_dir=art,
        expand_threshold=3,
        expand_target=50,
        seed=9,
    )
    assert out == samples


def test_maybe_expand_samples_invokes_expand_when_below_threshold(
    opt_mod, tmp_path, monkeypatch
) -> None:
    samples = tmp_path / "sparse.jsonl"
    samples.write_text('{"a":1}\n', encoding="utf-8")
    art = tmp_path / "art"
    art.mkdir()
    expanded = art / "expanded_samples.jsonl"

    captured: dict[str, Any] = {}

    class _FakeExpand:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = argv
            # Parse out --output so we write to the real expected path.
            out_idx = argv.index("--output") + 1
            Path(argv[out_idx]).write_text("line1\nline2\n", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeExpand)

    out = opt_mod._maybe_expand_samples(
        skill_name="inventory_patrol",
        samples=samples,
        artifact_dir=art,
        expand_threshold=20,
        expand_target=50,
        seed=9,
    )
    assert out == expanded
    assert expanded.exists()
    assert "--skill-name" in captured["argv"]
    assert "inventory_patrol" in captured["argv"]
    assert "--n" in captured["argv"] and "50" in captured["argv"]


def test_maybe_expand_samples_falls_back_on_failure(
    opt_mod, tmp_path, monkeypatch
) -> None:
    samples = tmp_path / "sparse.jsonl"
    samples.write_text('{"a":1}\n', encoding="utf-8")
    art = tmp_path / "art"
    art.mkdir()

    class _FailExpand:
        @staticmethod
        def main(argv: list[str]) -> int:
            return 2  # rc != 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FailExpand)
    out = opt_mod._maybe_expand_samples(
        skill_name="inventory_patrol",
        samples=samples,
        artifact_dir=art,
        expand_threshold=10,
        expand_target=50,
        seed=9,
    )
    # Falls back to original samples path.
    assert out == samples


def test_dump_optimized_skill_skips_when_base_not_a_flat_file(
    opt_mod, tmp_path, monkeypatch
) -> None:
    art = tmp_path / "art"
    art.mkdir()
    pkg_dir = tmp_path / "skill_v2"
    pkg_dir.mkdir()  # directory, not a flat .md

    def _boom(name: str):
        raise AssertionError("should not be called for dir package")
    monkeypatch.setattr(opt_mod, "_load_sibling_script", _boom)

    out = opt_mod._dump_optimized_skill(
        program_json=art / "p.json",
        output=art / "optimized_skill.md",
        base_skill_md=pkg_dir,
    )
    assert out is None


def test_dump_optimized_skill_delegates_when_flat(
    opt_mod, tmp_path, monkeypatch
) -> None:
    art = tmp_path / "art"
    art.mkdir()
    base = tmp_path / "base.md"
    base.write_text("---\nname: x\n---\nbody\n", encoding="utf-8")
    program_json = art / "p.json"
    program_json.write_text("{}", encoding="utf-8")
    output = art / "optimized_skill.md"

    captured: dict[str, Any] = {}

    class _FakeDump:
        @staticmethod
        def dump(**kwargs) -> Path:
            captured.update(kwargs)
            out = kwargs["output"]
            out.write_text("---\nname: x\n---\nnew body\n", encoding="utf-8")
            return out

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeDump)
    out = opt_mod._dump_optimized_skill(
        program_json=program_json, output=output, base_skill_md=base
    )
    assert out == output
    assert captured["program_json"] == program_json
    assert captured["skill_v05_path"] == base
    assert captured["include_demos"] is False


def test_run_baseline_forwards_argv_and_returns_path(opt_mod, tmp_path, monkeypatch) -> None:
    import asyncio as _aio
    art = tmp_path / "art"
    art.mkdir()
    eval_set = tmp_path / "eval.jsonl"
    eval_set.write_text("{}\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    class _FakeRB:
        @staticmethod
        async def main_async(argv: list[str]) -> int:
            captured["argv"] = argv
            (art / "baseline_v0.5.json").write_text("{}", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeRB)

    path = _aio.run(opt_mod._run_baseline(
        skill_name="inventory_patrol",
        eval_set=eval_set,
        artifact_dir=art,
        version="v0.5",
    ))
    assert path == art / "baseline_v0.5.json"
    assert "--skill-name" in captured["argv"]
    assert "--version" in captured["argv"]
    assert "v0.5" in captured["argv"]


def test_run_baseline_forwards_v1_path_and_no_router(
    opt_mod, tmp_path, monkeypatch
) -> None:
    import asyncio as _aio
    art = tmp_path / "art"
    art.mkdir()
    eval_set = tmp_path / "e.jsonl"
    eval_set.write_text("{}\n", encoding="utf-8")
    override = tmp_path / "opt.md"
    override.write_text("---\nname: x\n---\nbody\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    class _FakeRB:
        @staticmethod
        async def main_async(argv: list[str]) -> int:
            captured["argv"] = argv
            (art / "baseline_v1.json").write_text("{}", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeRB)
    path = _aio.run(opt_mod._run_baseline(
        skill_name="inventory_patrol",
        eval_set=eval_set,
        artifact_dir=art,
        version="v1",
        skill_md_override=override,
        no_router=True,
    ))
    assert path == art / "baseline_v1.json"
    assert "--v1-path" in captured["argv"]
    assert str(override) in captured["argv"]
    assert "--no-router" in captured["argv"]


def test_run_baseline_returns_none_on_rc_nonzero(opt_mod, tmp_path, monkeypatch) -> None:
    import asyncio as _aio
    art = tmp_path / "art"; art.mkdir()

    class _FakeRB:
        @staticmethod
        async def main_async(argv: list[str]) -> int:
            return 3

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeRB)
    path = _aio.run(opt_mod._run_baseline(
        skill_name="inventory_patrol",
        eval_set=tmp_path / "e.jsonl",
        artifact_dir=art,
        version="v0.5",
    ))
    assert path is None


def test_run_diff_builds_argv_and_returns_artifact_paths(
    opt_mod, tmp_path, monkeypatch
) -> None:
    art = tmp_path / "art"; art.mkdir()
    rep_a = tmp_path / "a.json"; rep_a.write_text("{}", encoding="utf-8")
    rep_b = tmp_path / "b.json"; rep_b.write_text("{}", encoding="utf-8")
    sk_a = tmp_path / "a.md"; sk_a.write_text("x", encoding="utf-8")

    captured: dict[str, Any] = {}

    class _FakeDiff:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = argv
            (art / "diff_summary.md").write_text("md", encoding="utf-8")
            (art / "diff_summary.json").write_text("{}", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeDiff)
    md, js = opt_mod._run_diff(
        skill_name="inventory_patrol",
        reports=[("v0.5", rep_a), ("optimized", rep_b)],
        skill_paths=[("v0.5", sk_a)],
        artifact_dir=art,
    )
    assert md == art / "diff_summary.md"
    assert js == art / "diff_summary.json"
    assert "--skill-name" in captured["argv"]
    assert f"v0.5={rep_a}" in captured["argv"]
    assert f"optimized={rep_b}" in captured["argv"]
    assert f"v0.5={sk_a}" in captured["argv"]


def test_run_cluster_delegates_and_returns_path(opt_mod, tmp_path, monkeypatch) -> None:
    art = tmp_path / "art"; art.mkdir()
    out = art / "failure_taxonomy.json"
    b1 = tmp_path / "b1.json"; b1.write_text("{}", encoding="utf-8")
    captured: dict[str, Any] = {}

    class _FakeCluster:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = argv
            out.write_text("{}", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeCluster)
    path = opt_mod._run_cluster(
        skill_name="inventory_patrol",
        baseline_paths=[b1],
        output=out,
    )
    assert path == out
    assert "--skill-name" in captured["argv"]
    assert str(b1) in captured["argv"]


def test_render_verification_without_cluster(opt_mod, tmp_path, monkeypatch) -> None:
    art = tmp_path / "art"; art.mkdir()
    diff_json = tmp_path / "d.json"; diff_json.write_text("{}", encoding="utf-8")
    out = art / "verification_report.html"
    captured: dict[str, Any] = {}

    class _FakeRender:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = argv
            out.write_text("<html></html>", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeRender)
    path = opt_mod._render_verification(
        skill_name="inventory_patrol",
        diff_json=diff_json,
        cluster_json=None,
        output=out,
    )
    assert path == out
    assert "--cluster-json" not in captured["argv"]


def test_render_verification_with_cluster_adds_arg(opt_mod, tmp_path, monkeypatch) -> None:
    art = tmp_path / "art"; art.mkdir()
    diff_json = tmp_path / "d.json"; diff_json.write_text("{}", encoding="utf-8")
    cluster_json = tmp_path / "c.json"; cluster_json.write_text("{}", encoding="utf-8")
    out = art / "v.html"
    captured: dict[str, Any] = {}

    class _FakeRender:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = argv
            out.write_text("<html></html>", encoding="utf-8")
            return 0

    monkeypatch.setattr(opt_mod, "_load_sibling_script", lambda n: _FakeRender)
    path = opt_mod._render_verification(
        skill_name="inventory_patrol",
        diff_json=diff_json,
        cluster_json=cluster_json,
        output=out,
    )
    assert path == out
    assert "--cluster-json" in captured["argv"]
    assert str(cluster_json) in captured["argv"]


def test_write_provenance_shape(opt_mod, tmp_path, monkeypatch) -> None:
    import argparse as _ap, json as _json
    art = tmp_path / "art"; art.mkdir()
    pkg = tmp_path / "skill.md"; pkg.write_text("body", encoding="utf-8")
    samples = tmp_path / "s.jsonl"; samples.write_text("row\n", encoding="utf-8")
    # Simulate expansion: used differs from original.
    expanded = art / "expanded_samples.jsonl"
    expanded.write_text("a\nb\nc\n", encoding="utf-8")

    ns = _ap.Namespace(
        skill_name="inventory_patrol",
        num_candidates=5,
        num_trials=10,
        init_temperature=1.0,
        routing_gate=1.0,
        minibatch=True,
        minibatch_size=9,
        seed=9,
        no_mipro=False,
    )
    monkeypatch.setattr(opt_mod, "_git_sha", lambda: "deadbeef")

    path = opt_mod._write_provenance(
        artifact_dir=art,
        args=ns,
        skill_pkg_path=pkg,
        samples_used=expanded,
        samples_original=samples,
        artifacts={"diff_json": art / "dj.json", "missing": None},
    )
    assert path == art / "provenance.json"
    payload = _json.loads(path.read_text(encoding="utf-8"))
    assert payload["git_sha"] == "deadbeef"
    assert payload["skill_name"] == "inventory_patrol"
    assert payload["expanded"] is True
    assert payload["samples_input_hash"] is not None
    assert payload["samples_used_hash"] is not None
    assert payload["skill_pkg_input_hash"] is not None
    assert payload["mipro_config"]["num_candidates"] == 5
    assert payload["mipro_config"]["enabled"] is True
    assert payload["artifacts"]["missing"] is None
    assert payload["artifacts"]["diff_json"].endswith("dj.json")


def test_write_provenance_dir_skill_pkg_hash_none(opt_mod, tmp_path, monkeypatch) -> None:
    import argparse as _ap, json as _json
    art = tmp_path / "art"; art.mkdir()
    pkg_dir = tmp_path / "skill_v2"; pkg_dir.mkdir()
    samples = tmp_path / "s.jsonl"; samples.write_text("row\n", encoding="utf-8")

    ns = _ap.Namespace(
        skill_name="inventory_patrol",
        num_candidates=1, num_trials=1, init_temperature=1.0,
        routing_gate=1.0, minibatch=True, minibatch_size=9, seed=9,
        no_mipro=True,
    )
    monkeypatch.setattr(opt_mod, "_git_sha", lambda: None)

    path = opt_mod._write_provenance(
        artifact_dir=art, args=ns, skill_pkg_path=pkg_dir,
        samples_used=samples, samples_original=samples, artifacts={},
    )
    payload = _json.loads(path.read_text(encoding="utf-8"))
    # dir → no hash; flat-only constraint mirrored in provenance
    assert payload["skill_pkg_input_hash"] is None
    assert payload["expanded"] is False
    assert payload["git_sha"] is None
    assert payload["mipro_config"]["enabled"] is False


# ---------------------------------------------------------------------------
# D1a: new argparse flags
# ---------------------------------------------------------------------------


def test_argparse_new_flags_have_expected_defaults(opt_mod, tmp_path) -> None:
    samples = tmp_path / "s.jsonl"; samples.write_text("", encoding="utf-8")
    args = opt_mod._parse_args([
        "--skill-name", "inventory_patrol",
        "--samples", str(samples),
        "--artifact-dir", str(tmp_path),
    ])
    assert args.expand_threshold == 0
    assert args.expand_target == 50
    assert args.baseline_version == "v0.5"
    assert args.skip_baseline_diff is False


def test_argparse_new_flags_parse(opt_mod, tmp_path) -> None:
    samples = tmp_path / "s.jsonl"; samples.write_text("", encoding="utf-8")
    args = opt_mod._parse_args([
        "--skill-name", "inventory_patrol",
        "--samples", str(samples),
        "--artifact-dir", str(tmp_path),
        "--expand-threshold", "20",
        "--expand-target", "60",
        "--baseline-version", "v2",
        "--skip-baseline-diff",
    ])
    assert args.expand_threshold == 20
    assert args.expand_target == 60
    assert args.baseline_version == "v2"
    assert args.skip_baseline_diff is True
