# inventory_patrol — three-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | F3 gate |
|---|---|---|---|---|---|---|---|
| `v0` | 50 | 0 | 0.980 [0.940, 1.000] | 0.980 [0.940, 1.000] | 0.958 [0.921, 0.977] | 1.940 [1.740, 2.160] | ✅ |
| `v0.5` | 50 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.975 [0.973, 0.978] | 1.960 [1.760, 2.160] | ✅ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps |
|---|---|---|---|---|
| `v0` → `v0.5` | +0.020 | +0.020 | +0.018 | +0.020 |

## Failure attribution

| classification | v0 | v0.5 |
|---|---|---|
| `ok` | 49 | 50 |
| `recall_miss` | 1 | 0 |

## Unified diffs (F2)

### `v0` → `v0.5`

```diff
--- skill_v0.md
+++ skill_v0.5.md
@@ -1,6 +1,6 @@
 ---
 name: inventory_patrol
-description: 处理当前商家未回复差评
+description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警
 ---
 
 # 必选品库存巡检
@@ -24,7 +24,7 @@
 库存的字段是stock，最大库存的字段是maxStock
 
 ### Step 5 - 库存告警
-如果当前商品的库存小于最大库存的10%，那么发送库存告警
+若 maxStock 为 null/缺失/≤0，则跳过该商品（不告警）；否则若库存小于最大库存的10%，发送库存告警。
 库存告警的模板为：
 ```
 商品名称：<商品名称>
@@ -33,7 +33,3 @@
 请及时补充<商品名称>的商品库存!
 ```
 若必选分组下的所有商品库存都大于最大库存的10%，则不发送库存告警，禁止输出任何内容
-
-
-
-
```

## TODO (deferred to next iteration)

- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).
- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
