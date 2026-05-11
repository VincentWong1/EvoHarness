# inventory_patrol — N-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | routing_recall | F3 gate |
|---|---|---|---|---|---|---|---|---|
| `v0.5` | 55 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.967 [0.965, 0.969] | 1.964 [1.800, 2.145] | 1.000 [1.000, 1.000] | ✅ |
| `v1` | 55 | 0 | 0.836 [0.727, 0.927] | 0.836 [0.727, 0.927] | 0.827 [0.732, 0.907] | 1.455 [1.182, 1.709] | 0.727 [0.600, 0.836] | ❌ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps | routing_recall |
|---|---|---|---|---|---|
| `v0.5` → `v1` | -0.164 | -0.164 | -0.140 | -0.509 | -0.273 |

## Failure attribution

| classification | v0.5 | v1 |
|---|---|---|
| `cli_error_unrecovered` | 3 | 3 |
| `ok` | 52 | 37 |
| `routing_wrong_skill` | 0 | 15 |

## F4 — failure attribution by (classification, archetype)

| (classification, archetype) | v0.5 | v1 |
|---|---|---|
| `cli_error_unrecovered` / `router_attack_neg_review` | 3 | 3 |
| `routing_wrong_skill` / `cli_failure` | 0 | 3 |
| `routing_wrong_skill` / `empty_required` | 0 | 1 |
| `routing_wrong_skill` / `maxstock_edge` | 0 | 2 |
| `routing_wrong_skill` / `multi_required` | 0 | 2 |
| `routing_wrong_skill` / `no_required` | 0 | 5 |
| `routing_wrong_skill` / `router_control_inv` | 0 | 1 |
| `routing_wrong_skill` / `single_req_threshold` | 0 | 1 |

## Unified diffs (F2)

### `v0.5` → `optimized`

```diff
--- skill_v0.5.md
+++ skill_optimized.md
@@ -1,6 +1,6 @@
 ---
 name: inventory_patrol
-description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警
+description: 通过CLI命令获取获取商家菜单的所有分组信息
 ---
 
 # 必选品库存巡检
```

## TODO (deferred to next iteration)

- F5: known-issue annotation — deferred to Phase 2 (needs real-trace incidents).
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
