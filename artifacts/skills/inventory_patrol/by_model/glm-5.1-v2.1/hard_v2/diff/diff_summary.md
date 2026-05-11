# inventory_patrol — three-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | routing_recall | F3 gate |
|---|---|---|---|---|---|---|---|---|
| `v2` | 18 | 0 | 0.981 [0.944, 1.000] | 0.944 [0.833, 1.000] | 0.937 [0.891, 0.967] | 2.222 [1.778, 2.778] | 0.944 [0.833, 1.000] | ❌ |
| `v2` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.945 [0.908, 0.966] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps | routing_recall |
|---|---|---|---|---|---|
| `v2` → `v2` | +0.019 | +0.000 | +0.008 | +0.222 | +0.000 |

## Failure attribution

| classification | v2 | v2 |
|---|---|---|
| `accuracy_miss` | 1 | 1 |
| `ok` | 15 | 16 |
| `partial_success` | 1 | 0 |
| `routing_wrong_skill` | 1 | 1 |

## Unified diffs (F2)

_(skill files not provided; pass --skill-paths to enable)_

## TODO (deferred to next iteration)

- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).
- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
