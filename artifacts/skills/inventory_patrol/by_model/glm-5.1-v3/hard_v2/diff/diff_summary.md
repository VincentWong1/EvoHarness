# inventory_patrol — three-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | routing_recall | F3 gate |
|---|---|---|---|---|---|---|---|---|
| `v0.5` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.946 [0.910, 0.968] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |
| `v1` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.945 [0.908, 0.966] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |
| `v2` | 18 | 0 | 0.981 [0.944, 1.000] | 0.944 [0.833, 1.000] | 0.937 [0.891, 0.967] | 2.222 [1.778, 2.778] | 0.944 [0.833, 1.000] | ❌ |
| `v2` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.945 [0.908, 0.966] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |
| `v3` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.944 [0.907, 0.966] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps | routing_recall |
|---|---|---|---|---|---|
| `v0.5` → `v1` | +0.000 | +0.000 | -0.002 | +0.000 | +0.000 |
| `v1` → `v2` | -0.019 | +0.000 | -0.008 | -0.222 | +0.000 |
| `v2` → `v2` | +0.019 | +0.000 | +0.008 | +0.222 | +0.000 |
| `v2` → `v3` | +0.000 | +0.000 | -0.001 | +0.000 | +0.000 |

## Failure attribution

| classification | v0.5 | v1 | v2 | v2 | v3 |
|---|---|---|---|---|---|
| `accuracy_miss` | 1 | 1 | 1 | 1 | 1 |
| `ok` | 16 | 16 | 15 | 16 | 16 |
| `partial_success` | 0 | 0 | 1 | 0 | 0 |
| `routing_wrong_skill` | 1 | 1 | 1 | 1 | 1 |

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
@@ -12,24 +14,29 @@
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
+提取必选品分组下所有商品的库存（字段为stock）和最大库存（字段为maxStock）。
+- 将所有巡检到的商品名称（skuName）去重后按原顺序填入 `queried_skus` 列表。
+- 将 skuName 到 stock 的映射填入 `queried_inventory`。若stock缺失或无效，对应值填 null。
 
-### Step 5 - 库存告警
-若 maxStock 为 null/缺失/≤0，则跳过该商品（不告警）；否则若库存小于最大库存的10%，发送库存告警。
-库存告警的模板为：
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
```
### `v2.1` → `v3`

```diff
--- skill_v2.1.md
+++ skill_v3.md
@@ -1,73 +1,33 @@
 ---
 name: inventory_patrol
-description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警。支持多个 REQUIRED 分组并发查询、null/0 maxStock 跳过、CLI 错误重试。
+description: You are given a `merchant_state` containing the merchant's menu group
+  data
 ---
 
-# 必选品库存巡检
+# Required Items Inventory Patrol (必选品库存巡检)
 
-## 工作流程
+You are given a `merchant_state` containing the merchant's menu group data. Your task is to inspect the inventory of all items in REQUIRED groups and output structured data for queried SKUs, their inventory, and any low-stock alerts.
 
-### Step 1 — 获取分组列表
-```bash
-napos-cli shop-commodity groups --json
-```
+## Workflow
 
-### Step 2 — 选出全部 REQUIRED 分组
-遍历 Step 1 结果，收集**所有** `categoryMode == "REQUIRED"` 的 `groupGlobalId`（可能 0 个、1 个、多个）。
-- 0 个 → 不查库存、不告警、不输出
-- ≥1 个 → 进入 Step 3，对每个 groupGlobalId **并发**调用
+### Step 1 - Identify REQUIRED Groups
+Examine the `groups` array in `merchant_state`. Identify all groups where `categoryMode` is `"REQUIRED"`. Collect their `groupGlobalId` values.
+- If there are NO groups with `categoryMode = REQUIRED`, immediately stop and output empty values: `queried_skus = []`, `queried_inventory = {}`, `alerts = []`. Do not output any alert messages.
 
-### Step 3 — 拉取每个 REQUIRED 分组下的全部 SKU
-```bash
-napos-cli shop-commodity group list --group-id <groupGlobalId> --json
-```
-**强制要求**：必须遍历每个 group 返回的全部 SKU；不得截断、不得抽样。
+### Step 2 - Extract SKUs from REQUIRED Groups
+For each REQUIRED group, extract all SKUs from its `skus` array. 
+- Collect all `skuName` values into a deduplicated list (preserving the order of first appearance) for the `queried_skus` output.
+- Build the `queried_inventory` dictionary mapping each unique `skuName` to its `stock` value. If a `skuName` appears in multiple REQUIRED groups, use the **minimum** `stock` value among those groups as the value in the dictionary. If `stock` is missing, null, or invalid (e.g., 'NaN'), map it to `null`.
 
-### Step 4 — 计算告警
-对每个 SKU 检查 `stock` 与 `maxStock`：
-- `maxStock` 为 null / 缺失 / ≤ 0 → 跳过（不告警，不进 queried_inventory 的 expected）
-- `stock < maxStock × 0.10` → 进入告警列表
+### Step 3 - Evaluate Low-Stock Alerts
+For each SKU in the REQUIRED groups, evaluate its `stock` against its `maxStock` to determine if a low-stock alert is triggered.
+- **Skip condition**: If `maxStock` is null, missing, ≤ 0, or invalid (e.g., 'NaN'), do NOT generate an alert for this SKU.
+- **Alert condition**: If `maxStock` is valid (> 0) and `stock < maxStock * 10%`, generate an alert.
+- If a `skuName` appears in multiple REQUIRED groups and triggers the alert condition in more than one, include an alert for the occurrence with the **minimum** `stock` value (or the first occurrence if stocks are equal).
+- Each alert must be an object/dictionary with the exact keys: `{"skuName": <string>, "stock": <number_or_null>, "maxStock": <number>}`.
+- If NO SKUs trigger the alert condition, output `alerts = []`. Do not output any alert messages.
 
-边界值（maxStock null/缺失/≤0）跳过该 SKU 但保留同分组其他 SKU 的告警；CLI 错误（401/124/超时）至少重试一次，仍失败则上抛 CliExecutionError。
-
-### Step 5 — 输出告警
-按 `请及时补充 <skuName> 的库存(stock=<n>, maxStock=<m>, 阈值=<10%×maxStock>)` 模板格式化每条告警。
-若告警列表为空 → 禁止输出任何内容（包括思考链文字、空字符串占位）。
-
-
-## [troubleshooting/null-maxstock.md]
-
-# 边界值：maxStock 异常
-
-## 触发条件
-Step 3 返回的 SKU 中，`maxStock` 字段为以下之一：
-- `null`（CLI 显式返回 null）
-- 缺失（key 完全不存在）
-- 数值 ≤ 0（包括 0 和负数）
-
-## 处理规则
-**跳过该 SKU**：
-- 不进入 `queried_inventory` 的 expected 比对（`pred["queried_inventory"][skuName] = None` 是允许的）
-- 不发告警
-- 不报错、不警告
-
-## 为什么
-`maxStock = null` 在 napos-cli 里语义是"该商品未配置最大库存上限"，告警阈值无法计算（10% × null 无意义）。强行赋默认值会误告警。
-
-## 反例
-
-```python
-# ❌ 错：当 null 时把 maxStock 当 0
-threshold = (maxStock or 0) * 0.10  # → 0,任何 stock > 0 都不告警,但语义错
-
-# ❌ 错：当 null 时跳过整个分组
-if any(sku["maxStock"] is None for sku in skus):
-    return  # 漏掉同分组其他 SKU 的告警
-
-# ✅ 对：单 SKU 跳过
-for sku in skus:
-    if sku.get("maxStock") in (None, 0) or sku["maxStock"] <= 0:
-        continue
-    if sku["stock"] < sku["maxStock"] * 0.10:
-        emit_alert(sku)
-```
+## Output Fields
+- `queried_skus`: A deduplicated list of `skuName` strings from all REQUIRED groups (preserve first-seen order). Empty list if no REQUIRED groups exist.
+- `queried_inventory`: A dictionary mapping each unique `skuName` to its `stock` value (use minimum `stock` if duplicated across groups; use `null` if missing/invalid). Empty dict if no REQUIRED groups exist.
+- `alerts`: A list of alert dictionaries for SKUs meeting the alert condition. Each dictionary must strictly follow the format: `{"skuName": string, "stock": number|null, "maxStock": number}`. Empty list if no alerts are triggered or no REQUIRED groups exist.
```

## TODO (deferred to next iteration)

- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).
- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
