"""Generic sample expander — widen seed cases along adapter-declared payload axes.

Refactored from `scripts/synthesize_eval_set.py` (now DEPRECATED). The
inventory_patrol-specific archetype templates from the original synthesizer
are preserved as `eval_set.synthetic.jsonl` (frozen artifact; do not
regenerate) — this script is the going-forward path for any skill.

Pipeline:
    adapter = get_adapter(skill_name)
    seeds = read_jsonl(--seed-cases)
    dims = adapter.expansion_dimensions()
    rng = random.Random(--seed)
    out = []
    while len(out) < --n:
        base = random.choice(seeds)              # round-robin over seeds
        mutated = apply_perturbations(base, dims, rng)
        mutated = adapter.recompute_gold(mutated)  # keep gold consistent
        mutated = stamp_provenance(mutated, base, axes_used)
        out.append(mutated)
    write_jsonl(--output, out)

Boundary (per plan):
- ONLY perturbs payload axes declared in `adapter.expansion_dimensions()`.
- Never invents new failure modes or new archetypes (those must come from
  real traces, Phase 2).
- Calls `adapter.recompute_gold(case)` after mutation so the expanded case
  remains internally consistent — adapters that can't safely recompute gold
  should return the case unchanged from `recompute_gold`.

Provenance:
- Each expanded case carries `_expansion_provenance: {seed_case_id, axes_mutated}`
  so downstream tools (diff_skill, verification report) can attribute
  failures back to the seed.
- case_id is rewritten as `<seed_case_id>__exp{idx:04d}` so archetype regex
  in adapter.archetype() still matches the seed's archetype.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from self_deep_agents.adapters import get_adapter
from self_deep_agents.optimizer.adapter import ExpansionDim, SkillAdapter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, cases: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Field-path resolver
# ---------------------------------------------------------------------------

# Field paths support dotted access plus `[*]` for "apply to every list
# element". E.g. `context.merchant_state.groups[*].skus[*].stock` resolves
# to "the .stock of every sku in every group". We keep this minimal — full
# JSONPath isn't needed for the declared axes.

_SEGMENT_RE = re.compile(r"([^.\[\]]+)(\[\*\])?")


def _resolve_targets(root: Any, path: str) -> list[tuple[Any, str]]:
    """Walk `path` over `root`, returning (parent_container, key) pairs for
    each leaf the path resolves to.

    For `[*]` segments, branches into every list element. The returned
    `(parent, key)` lets the caller mutate via `parent[key] = value`.

    Example: path `a.b[*].c` over `{"a": {"b": [{"c": 1}, {"c": 2}]}}`
    yields `[({"c": 1}, "c"), ({"c": 2}, "c")]`.

    Missing keys mid-path are skipped (return empty list rather than raising)
    so an axis declared on an optional sub-structure is a no-op when that
    sub-structure isn't present in this seed.
    """
    segments = _SEGMENT_RE.findall(path)
    if not segments:
        return []
    return _walk(root, segments)


def _walk(node: Any, segments: list[tuple[str, str]]) -> list[tuple[Any, str]]:
    if not segments:
        return []
    key, star = segments[0]
    rest = segments[1:]
    if not isinstance(node, dict) or key not in node:
        return []
    value = node[key]
    if star == "[*]":
        if not isinstance(value, list):
            return []
        out: list[tuple[Any, str]] = []
        for item in value:
            if not rest:
                # Path ends in [*] — caller probably wants the list itself.
                # Return parent=node, key=key once.
                return [(node, key)]
            out.extend(_walk(item, rest))
        return out
    if not rest:
        return [(node, key)]
    return _walk(value, rest)


def _resolve_lists(root: Any, path: str) -> list[tuple[Any, str]]:
    """For list_length perturber: resolve a path that ends pointing AT a list.

    Same as _resolve_targets but the leaf segment must address a list value.
    """
    return _resolve_targets(root, path)


# ---------------------------------------------------------------------------
# Perturbers
# ---------------------------------------------------------------------------


def _perturb_numeric(parent: Any, key: str, dim: ExpansionDim, rng: random.Random) -> bool:
    """Replace `parent[key]` with a sample from dim.range. Returns True if applied."""
    if dim.range is None:
        return False
    low, high = dim.range
    # If both bounds are int, sample int; else sample float.
    if isinstance(low, int) and isinstance(high, int):
        parent[key] = rng.randint(int(low), int(high))
    else:
        parent[key] = rng.uniform(float(low), float(high))
    return True


def _perturb_categorical(parent: Any, key: str, dim: ExpansionDim, rng: random.Random) -> bool:
    """Replace `parent[key]` with a uniform pick from dim.pool."""
    if not dim.pool:
        return False
    parent[key] = rng.choice(list(dim.pool))
    return True


def _perturb_list_length(parent: Any, key: str, dim: ExpansionDim, rng: random.Random) -> bool:
    """Resize `parent[key]` (a list) to a length sampled from dim.range.

    Strategy:
    - If target_len > current_len: duplicate existing entries (cycle).
    - If target_len < current_len: truncate.
    - Empty list with target > 0: insert empty dicts (degenerate but valid;
      adapter.recompute_gold sees an empty SKU and skips it).
    """
    if dim.range is None:
        return False
    current = parent.get(key)
    if not isinstance(current, list):
        return False
    low, high = dim.range
    target_len = rng.randint(int(low), int(high))
    if target_len == len(current):
        return False
    if target_len < len(current):
        parent[key] = current[:target_len]
    else:
        # Duplicate-cycle from existing entries; if list is empty, fill with {}.
        if not current:
            parent[key] = [{} for _ in range(target_len)]
        else:
            new_list = list(current)
            i = 0
            while len(new_list) < target_len:
                new_list.append(deepcopy(current[i % len(current)]))
                i += 1
            parent[key] = new_list
    return True


_PERTURBERS = {
    "numeric_range": _perturb_numeric,
    "categorical": _perturb_categorical,
    "list_length": _perturb_list_length,
}


def _apply_dim(case: dict[str, Any], dim: ExpansionDim, rng: random.Random) -> bool:
    """Apply one ExpansionDim to all targets it resolves on `case`.

    Returns True if at least one mutation was made.
    """
    targets = _resolve_targets(case, dim.field_path)
    if not targets:
        return False
    fn = _PERTURBERS.get(dim.perturber)
    if fn is None:
        logger.warning("unknown perturber %r on %s", dim.perturber, dim.field_path)
        return False
    mutated = False
    for parent, key in targets:
        if fn(parent, key, dim, rng):
            mutated = True
    return mutated


# ---------------------------------------------------------------------------
# Expansion driver
# ---------------------------------------------------------------------------


def expand(
    *,
    adapter: SkillAdapter,
    seeds: list[dict[str, Any]],
    n: int,
    seed: int,
    dims_per_case: int = 2,
) -> list[dict[str, Any]]:
    """Expand `seeds` to `n` cases by applying random perturbations.

    `dims_per_case` controls how many declared dimensions are sampled per
    output case (more = more divergence from the seed). Default 2 is a
    moderate stretch — high enough to surface coverage gaps, low enough
    to keep cases recognizably related to their seed.
    """
    if not seeds:
        raise ValueError("expand: no seeds provided")
    rng = random.Random(seed)
    dims = adapter.expansion_dimensions()
    if not dims:
        logger.warning(
            "adapter %s declares no expansion dimensions — returning seeds verbatim",
            adapter.name,
        )
        return [deepcopy(s) for s in seeds[:n]]

    out: list[dict[str, Any]] = []
    for idx in range(n):
        base = seeds[idx % len(seeds)]
        mutated = deepcopy(base)
        # Sample dims_per_case dims (with replacement is fine — independent axes).
        chosen = rng.sample(dims, k=min(dims_per_case, len(dims)))
        axes_applied: list[str] = []
        for dim in chosen:
            if _apply_dim(mutated, dim, rng):
                axes_applied.append(dim.field_path)
        # Re-derive gold from the (possibly mutated) payload.
        mutated = adapter.recompute_gold(mutated)
        # Stamp provenance + rewrite case_id (preserve archetype prefix).
        seed_case_id = base.get("case_id", "unknown")
        mutated["case_id"] = f"{seed_case_id}__exp{idx:04d}"
        mutated["_expansion_provenance"] = {
            "seed_case_id": seed_case_id,
            "axes_mutated": axes_applied,
            "expander_seed": seed,
            "expander_idx": idx,
        }
        out.append(mutated)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run(args: argparse.Namespace) -> int:
    adapter = get_adapter(args.skill_name)
    seeds = _read_jsonl(args.seed_cases)
    logger.info("loaded %d seed cases from %s", len(seeds), args.seed_cases)
    expanded = expand(
        adapter=adapter,
        seeds=seeds,
        n=args.n,
        seed=args.seed,
        dims_per_case=args.dims_per_case,
    )
    _write_jsonl(args.output, expanded)
    logger.info("wrote %d expanded cases to %s", len(expanded), args.output)
    print(json.dumps({
        "n_seeds": len(seeds),
        "n_expanded": len(expanded),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill-name", required=True)
    p.add_argument("--seed-cases", type=Path, required=True,
                   help="JSONL of seed cases to expand from.")
    p.add_argument("--output", type=Path, required=True,
                   help="JSONL output path.")
    p.add_argument("--n", type=int, required=True,
                   help="Number of expanded cases to emit.")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for reproducibility.")
    p.add_argument("--dims-per-case", type=int, default=2,
                   help="Number of dimensions to perturb per output case (default 2).")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
