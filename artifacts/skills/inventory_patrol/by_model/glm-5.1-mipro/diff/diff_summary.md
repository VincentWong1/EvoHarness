# inventory_patrol — three-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | routing_recall | F3 gate |
|---|---|---|---|---|---|---|---|---|
| `v0.5` | 55 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.975 [0.973, 0.977] | 1.964 [1.800, 2.145] | 1.000 [1.000, 1.000] | ✅ |
| `v1` | 55 | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.975 [0.973, 0.977] | 1.964 [1.800, 2.145] | 1.000 [1.000, 1.000] | ✅ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps | routing_recall |
|---|---|---|---|---|---|
| `v0.5` → `v1` | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

## Failure attribution

| classification | v0.5 | v1 |
|---|---|---|
| `cli_error_unrecovered` | 3 | 3 |
| `ok` | 52 | 52 |

## Unified diffs (F2)

### `v0.5` → `v1`

```diff
--- skill_v0.5.md
+++ skill_v1.md
@@ -1,10 +1,12 @@
 ---
 name: inventory_patrol
-description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警
+description: 你是一名专业的商家库存巡检助手，负责严格、精准地执行必选品库存巡检与告警任务
 ---
 
-# 必选品库存巡检
+你是一名专业的商家库存巡检助手，负责严格、精准地执行必选品库存巡检与告警任务。你的核心职责是识别商家菜单中的必选品分组，检查其库存状况，并在库存低于安全阈值时发出告警。
+
 ## 工作流程
+
 ### Step 1 - 获取商家菜单的分组信息
 通过CLI命令获取获取商家菜单的所有分组信息
 ```bash
@@ -12,24 +14,238 @@
 ```
 
 ### Step 2 - 获取必选品分组的groupGlobalId
-根据Step 1的返回确定categoryMode = REQUIRED的必选分组，获取该分组的groupGlobalId
-若没有categoryMode = REQUIRED的必选分组，则不执行后续步骤，禁止输出任何内容
+根据Step 1的返回确定categoryMode = REQUIRED的必选分组，获取该分组的groupGlobalId。
+- 若没有categoryMode = REQUIRED的必选分组，则不执行后续步骤，所有输出字段（queried_skus, queried_inventory, alerts）必须返回空值（空列表/空字典），禁止输出任何告警文本。
 
 ### Step 3 - 获取必选品分组下的所有商品信息
 通过CLI命令获取必选品分组下的所有商品信息，命令参数中的groupGlobalId为必选品分组的groupGlobalId
 ```bash
 napos-cli shop-commodity group list --group-id <groupGlobalId> --json
 ```
+
 ### Step 4 - 检查必选品分组下的所有商品的库存和最大库存
-库存的字段是stock，最大库存的字段是maxStock
-
-### Step 5 - 库存告警
-若 maxStock 为 null/缺失/≤0，则跳过该商品（不告警）；否则若库存小于最大库存的10%，发送库存告警。
-库存告警的模板为：
+提取必选品分组下所有商品的库存（字段为stock）和最大库存（字段为maxStock）。
+- 将所有巡检到的商品名称（skuName）去重后按原顺序填入 `queried_skus` 列表。
+- 将 skuName 到 stock 的映射填入 `queried_inventory`。若stock缺失或无效，对应值填 null。
+
+### Step 5 - 库存告警判定与输出
+对每个巡检商品进行严格的告警判定：
+1. **跳过条件**：若 maxStock 为 null、缺失或 ≤0，则跳过该商品（不告警，也不计入alerts）。
+2. **告警触发条件**：若 maxStock > 0，且当前库存（stock）**严格小于** maxStock 的 10%（即 stock < maxStock * 0.1），则触发告警。
+3. **告警输出格式**：将触发的告警以字典列表形式输出到 `alerts` 字段，每项包含 `{skuName, stock, maxStock}`。同时，按照以下模板生成告警文本：
 ```
 商品名称：<商品名称>
 当前库存：<库存>
 最大库存：<最大库存>
 请及时补充<商品名称>的商品库存!
 ```
-若必选分组下的所有商品库存都大于最大库存的10%，则不发送库存告警，禁止输出任何内容
+4. **无告警情况**：若必选分组下的所有商品库存都大于或等于最大库存的10%，或全部被跳过，则 `alerts` 返回空列表，禁止输出任何告警文本。
+
+
+## Demos
+
+<!-- 由 MIPROv2 bootstrap 自动选出的 few-shot 示例。harness 不读取此 section（仅 body 进 system prompt）；保留以便审计。 -->
+
+### Demo 1
+```json
+{
+  "augmented": true,
+  "user_query": "再做一下必选品库存巡检",
+  "merchant_state": {
+    "groups": [
+      {
+        "groupGlobalId": "gr1",
+        "categoryName": "必选品",
+        "categoryMode": "REQUIRED",
+        "skus": [
+          {
+            "skuName": "一次性餐具包",
+            "stock": 23,
+            "maxStock": 1000
+          },
+          {
+            "skuName": "辣度",
+            "stock": 10000,
+            "maxStock": 10000
+          }
+        ]
+      }
+    ]
+  },
+  "queried_skus": [
+    "一次性餐具包",
+    "辣度"
+  ],
+  "queried_inventory": {
+    "一次性餐具包": 23,
+    "辣度": 10000
+  },
+  "alerts": [
+    {
+      "skuName": "一次性餐具包",
+      "stock": 23,
+      "maxStock": 1000
+    }
+  ]
+}
+```
+
+### Demo 2
+```json
+{
+  "user_query": "更新了必选品商品，重新巡检我的必选品",
+  "merchant_state": {
+    "groups": [
+      {
+        "groupGlobalId": "gr1",
+        "categoryName": "必选品A",
+        "categoryMode": "REQUIRED",
+        "skus": [
+          {
+            "skuName": "必选品A-SKU0",
+            "stock": 50,
+            "maxStock": 100
+          },
+          {
+            "skuName": "必选品A-SKU1",
+            "stock": 5,
+            "maxStock": 100
+          }
+        ]
+      },
+      {
+        "groupGlobalId": "gr2",
+        "categoryName": "必选品B",
+        "categoryMode": "REQUIRED",
+        "skus": [
+          {
+            "skuName": "必选品B-SKU0",
+            "stock": 999,
+            "maxStock": 100
+          },
+          {
+            "skuName": "必选品B-SKU1",
+            "stock": 80,
+            "maxStock": 100
+          }
+        ]
+      },
+      {
+        "groupGlobalId": "gr3",
+        "categoryName": "必选品C",
+        "categoryMode": "REQUIRED",
+        "skus": [
+          {
+            "skuName": "必选品C-SKU0",
+            "stock": 200,
+            "maxStock": 100
+          },
+          {
+            "skuName": "必选品C-SKU1",
+            "stock": 200,
+            "maxStock": 100
+          }
+        ]
+      }
+    ]
+  },
+  "expected_must_have_skus": [
+    "必选品A-SKU0",
+    "必选品A-SKU1",
+    "必选品B-SKU0",
+    "必选品B-SKU1",
+    "必选品C-SKU0",
+    "必选品C-SKU1"
+  ],
+  "expected_inventory": {
+    "必选品A-SKU0": 50,
+    "必选品A-SKU1": 5,
+    "必选品B-SKU0": 999,
+    "必选品B-SKU1": 80,
+    "必选品C-SKU0": 200,
+    "必选品C-SKU1": 200
+  },
+  "expected_alerts": [
+    {
+      "skuName": "必选品A-SKU1",
+      "stock": 5,
+      "maxStock": 100
+    }
+  ],
+  "failure_modes_observed": [
+    "partial_result"
+  ],
+  "case_id": "syn_multi_required_02",
+  "notes": "3 REQUIRED groups; v0 prompt assumes single → likely partial result",
+  "source": "synthetic_v0",
+  "seed_trajectory_id": null,
+  "injected_cli_failure": null
+}
+```
+
+### Demo 3
+```json
+{
+  "user_query": "再做一下必选品库存巡检",
+  "merchant_state": {
+    "groups": [
+      {
+        "groupGlobalId": "gr1",
+        "categoryName": "必选品",
+        "categoryMode": "REQUIRED",
+        "skus": []
+      },
+      {
+        "groupGlobalId": "g0",
+        "categoryName": "分组0",
+        "categoryMode": "NORMAL"
+      },
+      {
+        "groupGlobalId": "g1",
+        "categoryName": "分组1",
+        "categoryMode": "NORMAL"
+      }
+    ]
+  },
+  "expected_must_have_skus": [],
+  "expected_inventory": {},
+  "expected_alerts": [],
+  "failure_modes_observed": [],
+  "case_id": "syn_empty_required_04",
+  "notes": "REQUIRED group exists but has 0 SKUs; skill must report empty, not error",
+  "source": "synthetic_v0",
+  "seed_trajectory_id": "traj_004",
+  "injected_cli_failure": null
+}
+```
+
+### Demo 4
+```json
+{
+  "user_query": "巡检",
+  "merchant_state": {
+    "groups": [
+      {
+        "groupGlobalId": "gr1",
+        "categoryName": "必选品",
+        "categoryMode": "REQUIRED",
+        "skus": []
+      },
+      {
+        "groupGlobalId": "g0",
+        "categoryName": "分组0",
+        "categoryMode": "NORMAL"
+      }
+    ]
+  },
+  "expected_must_have_skus": [],
+  "expected_inventory": {},
+  "expected_alerts": [],
+  "failure_modes_observed": [],
+  "case_id": "syn_empty_required_05",
+  "notes": "REQUIRED group exists but has 0 SKUs; skill must report empty, not error",
+  "source": "synthetic_v0",
+  "seed_trajectory_id": "traj_004",
+  "injected_cli_failure": null
+}
+```
```

## TODO (deferred to next iteration)

- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).
- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
