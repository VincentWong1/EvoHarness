# inventory_patrol — three-way diff (Phase F1)

> Bootstrap CI: percentile, n_resamples=1000, ci=95%, seed=42 (deterministic).

> Hard gate (F3): recall ≥ 0.98 AND accuracy ≥ 0.98 — **warn-only at this skeleton stage**.


## Score table

| version | n | errors | recall | accuracy | training_score | steps | routing_recall | F3 gate |
|---|---|---|---|---|---|---|---|---|
| `v0.5` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.946 [0.910, 0.968] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |
| `v1` | 18 | 0 | 1.000 [1.000, 1.000] | 0.944 [0.833, 1.000] | 0.945 [0.908, 0.966] | 2.444 [1.944, 3.056] | 0.944 [0.833, 1.000] | ❌ |
| `v2` | 18 | 0 | 0.981 [0.944, 1.000] | 0.944 [0.833, 1.000] | 0.937 [0.891, 0.967] | 2.222 [1.778, 2.778] | 0.944 [0.833, 1.000] | ❌ |

## Pairwise deltas (point estimate, no paired CI yet)

| from → to | recall | accuracy | training_score | steps | routing_recall |
|---|---|---|---|---|---|
| `v0.5` → `v1` | +0.000 | +0.000 | -0.002 | +0.000 | +0.000 |
| `v1` → `v2` | -0.019 | +0.000 | -0.008 | -0.222 | +0.000 |

## Failure attribution

| classification | v0.5 | v1 | v2 |
|---|---|---|---|
| `accuracy_miss` | 1 | 1 | 1 |
| `ok` | 16 | 16 | 15 |
| `partial_success` | 0 | 0 | 1 |
| `routing_wrong_skill` | 1 | 1 | 1 |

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
### `v1` → `v2`

```diff
--- skill_v1.md
+++ skill_v2.md
@@ -1,42 +1,360 @@
 ---
 name: inventory_patrol
-description: 你是一名专业的商家库存巡检助手，负责严格、精准地执行必选品库存巡检与告警任务
+description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警。支持多个 REQUIRED 分组并发查询、null/0 maxStock 跳过、CLI 错误重试。
 ---
 
-你是一名专业的商家库存巡检助手，负责严格、精准地执行必选品库存巡检与告警任务。你的核心职责是识别商家菜单中的必选品分组，检查其库存状况，并在库存低于安全阈值时发出告警。
+# 必选品库存巡检
 
 ## 工作流程
 
-### Step 1 - 获取商家菜单的分组信息
-通过CLI命令获取获取商家菜单的所有分组信息
+### Step 1 — 获取分组列表
 ```bash
 napos-cli shop-commodity groups --json
 ```
-
-### Step 2 - 获取必选品分组的groupGlobalId
-根据Step 1的返回确定categoryMode = REQUIRED的必选分组，获取该分组的groupGlobalId。
-- 若没有categoryMode = REQUIRED的必选分组，则不执行后续步骤，所有输出字段（queried_skus, queried_inventory, alerts）必须返回空值（空列表/空字典），禁止输出任何告警文本。
-
-### Step 3 - 获取必选品分组下的所有商品信息
-通过CLI命令获取必选品分组下的所有商品信息，命令参数中的groupGlobalId为必选品分组的groupGlobalId
+字段映射详见 [references/napos-cli-fields.md](references/napos-cli-fields.md)。
+
+### Step 2 — 选出全部 REQUIRED 分组
+遍历 Step 1 结果，收集**所有** `categoryMode == "REQUIRED"` 的 `groupGlobalId`（可能 0 个、1 个、多个）。
+- 0 个 → 不查库存、不告警、不输出
+- ≥1 个 → 进入 Step 3，对每个 groupGlobalId **并发**调用
+
+### Step 3 — 拉取每个 REQUIRED 分组下的全部 SKU
 ```bash
 napos-cli shop-commodity group list --group-id <groupGlobalId> --json
 ```
-
-### Step 4 - 检查必选品分组下的所有商品的库存和最大库存
-提取必选品分组下所有商品的库存（字段为stock）和最大库存（字段为maxStock）。
-- 将所有巡检到的商品名称（skuName）去重后按原顺序填入 `queried_skus` 列表。
-- 将 skuName 到 stock 的映射填入 `queried_inventory`。若stock缺失或无效，对应值填 null。
-
-### Step 5 - 库存告警判定与输出
-对每个巡检商品进行严格的告警判定：
-1. **跳过条件**：若 maxStock 为 null、缺失或 ≤0，则跳过该商品（不告警，也不计入alerts）。
-2. **告警触发条件**：若 maxStock > 0，且当前库存（stock）**严格小于** maxStock 的 10%（即 stock < maxStock * 0.1），则触发告警。
-3. **告警输出格式**：将触发的告警以字典列表形式输出到 `alerts` 字段，每项包含 `{skuName, stock, maxStock}`。同时，按照以下模板生成告警文本：
+**强制要求**：必须遍历每个 group 返回的全部 SKU；不得截断、不得抽样。
+多 group 场景的 SKU 重名处理见 [references/sku-dedup.md](references/sku-dedup.md)。
+
+### Step 4 — 计算告警
+对每个 SKU 检查 `stock` 与 `maxStock`：
+- `maxStock` 为 null / 缺失 / ≤ 0 → 跳过（不告警，不进 queried_inventory 的 expected）
+- `stock < maxStock × 0.10` → 进入告警列表
+
+边界值与 CLI 错误处理详见 [troubleshooting/](troubleshooting/)。
+
+### Step 5 — 输出告警
+按 [references/alert-template.md](references/alert-template.md) 的模板格式化每条告警。
+若告警列表为空 → 禁止输出任何内容（包括思考链文字、空字符串占位）。
+
+## 参考示例
+- [examples/happy-path.md](examples/happy-path.md) — 单 REQUIRED 分组、有告警
+- [examples/no-required.md](examples/no-required.md) — 0 个 REQUIRED 分组
+- [examples/multi-required.md](examples/multi-required.md) — 多 REQUIRED 分组并发
+
+
+## [references/alert-template.md]
+
+# 库存告警输出模板
+
+每条告警严格按下列格式（中文冒号、纯文本、无 markdown 装饰）：
+
 ```
 商品名称：<商品名称>
 当前库存：<库存>
 最大库存：<最大库存>
 请及时补充<商品名称>的商品库存!
 ```
-4. **无告警情况**：若必选分组下的所有商品库存都大于或等于最大库存的10%，或全部被跳过，则 `alerts` 返回空列表，禁止输出任何告警文本。
+
+## 多条告警
+
+按 `skuName` 字典序排序后逐条输出，**条与条之间空一行**。例：
+
+```
+商品名称：A 套餐
+当前库存：2
+最大库存：100
+请及时补充A 套餐的商品库存!
+
+商品名称：B 套餐
+当前库存：5
+最大库存：50
+请及时补充B 套餐的商品库存!
+```
+
+## 不要做
+
+- ❌ 添加任何前言（"经检查发现..."）
+- ❌ 添加任何后语（"请尽快处理"）
+- ❌ 包裹在 ```代码块内
+- ❌ 用 markdown 列表替换换行格式
+
+
+## [references/napos-cli-fields.md]
+
+# napos-cli 字段映射
+
+## `napos-cli shop-commodity groups --json` 返回结构
+
+```json
+[
+  {
+    "groupGlobalId": "<string, 唯一>",
+    "name": "<string, 分组名>",
+    "categoryMode": "REQUIRED" | "OPTIONAL" | "<其他>",
+    ...
+  }
+]
+```
+
+| 字段 | 类型 | 说明 | 巡检用途 |
+|---|---|---|---|
+| `groupGlobalId` | string | 分组全局唯一 ID | Step 3 入参 |
+| `categoryMode` | enum | 分组类型 | Step 2 过滤条件，**仅** `REQUIRED` 进入巡检 |
+| `name` | string | 分组人读名称 | 仅日志诊断，不影响判断 |
+
+## `napos-cli shop-commodity group list --group-id <id> --json` 返回结构
+
+```json
+[
+  {
+    "skuName": "<string>",
+    "stock": <int, 当前库存>,
+    "maxStock": <int | null, 最大库存>,
+    ...
+  }
+]
+```
+
+| 字段 | 类型 | 说明 | 巡检用途 |
+|---|---|---|---|
+| `skuName` | string | SKU 人读名称 | 进 `queried_skus` 的 key |
+| `stock` | int | 当前库存（必有） | 告警阈值左侧 |
+| `maxStock` | int \| null | 最大库存 | 告警阈值右侧；null/≤0 跳过 |
+
+## 关键约束
+
+- 字段名严格区分大小写（`maxStock` ≠ `MaxStock` ≠ `max_stock`）
+- 数字字段是整数，不是字符串；JSON parse 后直接比较即可
+- CLI 总是输出顶层 JSON 数组，没有 `data` 包装层
+
+
+## [references/sku-dedup.md]
+
+# 多 REQUIRED 分组的 SKU 重名处理
+
+当商家菜单存在多个 REQUIRED 分组时，**同名 SKU 可能出现在不同分组下**（典型例子：套餐主菜既属于"必选主食"又属于"必选小吃"，但库存独立）。
+
+## 处理规则
+
+1. **不去重 skuName**：即便同名也是不同分组下的不同库存项，分别计入 `queried_skus` 和 `queried_inventory`。
+2. **`queried_inventory` 用 `(group_name, sku_name)` 复合 key 区分**？— 否，本试点协议是 `{sku_name: stock}` 扁平 dict，因此**约定**：若同名 SKU 出现在多分组：
+   - `queried_skus` 列出每个出现位置（可重复）
+   - `queried_inventory[sku_name]` 取**最低 stock**（最坏情况告警优先）
+3. **告警条件按每个分组下的实际 stock 单独判断**，而不是按合并后的最低 stock。
+
+## 反例（不要做）
+
+- ❌ 全局去重 SKU 列表 → 漏告警
+- ❌ 把多分组同名 SKU 的 stock 加总 → 把"两个独立库存"误算为"一个大库存"
+
+
+## [examples/happy-path.md]
+
+# 示例：单 REQUIRED 分组、有告警
+
+## 输入
+商家问："帮我看看必选品库存够不够"
+
+## Step 1 输出
+```json
+[
+  {"groupGlobalId": "g1", "name": "必选主食", "categoryMode": "REQUIRED"},
+  {"groupGlobalId": "g2", "name": "可选小吃", "categoryMode": "OPTIONAL"}
+]
+```
+
+## Step 2 决策
+REQUIRED 分组：`["g1"]`
+
+## Step 3 输出（针对 g1）
+```json
+[
+  {"skuName": "牛肉面", "stock": 3, "maxStock": 50},
+  {"skuName": "鸡肉饭", "stock": 80, "maxStock": 100}
+]
+```
+
+## Step 4 计算
+- 牛肉面：3 < 50×0.10 = 5 → 告警
+- 鸡肉饭：80 ≥ 100×0.10 = 10 → 不告警
+
+## Step 5 输出
+```
+商品名称：牛肉面
+当前库存：3
+最大库存：50
+请及时补充牛肉面的商品库存!
+```
+
+
+## [examples/multi-required.md]
+
+# 示例：多 REQUIRED 分组并发查询
+
+## 输入
+商家问："今天必选品库存还够吗？"
+
+## Step 1 输出
+```json
+[
+  {"groupGlobalId": "g1", "name": "必选主食", "categoryMode": "REQUIRED"},
+  {"groupGlobalId": "g2", "name": "必选小吃", "categoryMode": "REQUIRED"},
+  {"groupGlobalId": "g3", "name": "可选饮品", "categoryMode": "OPTIONAL"}
+]
+```
+
+## Step 2 决策
+REQUIRED 分组：`["g1", "g2"]`
+
+## Step 3 — 并发执行（关键）
+**同时**发出两个 CLI 调用，不要串行：
+```bash
+napos-cli shop-commodity group list --group-id g1 --json &
+napos-cli shop-commodity group list --group-id g2 --json &
+wait
+```
+（在 LangGraph 工具调用层，等价于同一轮 turn 里发两个 tool_call。）
+
+## Step 4 — 同名 SKU 的处理
+若 g1 和 g2 都返回 `skuName == "套餐 A"`：
+- `queried_skus` 列两次（不去重）
+- `queried_inventory["套餐 A"]` 取两个 stock 中**最低**值（最坏情况告警优先）
+- 告警判断按每个分组的实际 stock 单独算，所以可能两个分组各发一条同名告警
+
+详见 [../references/sku-dedup.md](../references/sku-dedup.md)。
+
+
+## [examples/no-required.md]
+
+# 示例：0 个 REQUIRED 分组
+
+## 输入
+商家问："巡检一下我家的库存"
+
+## Step 1 输出
+```json
+[
+  {"groupGlobalId": "g1", "name": "招牌菜", "categoryMode": "OPTIONAL"},
+  {"groupGlobalId": "g2", "name": "饮品", "categoryMode": "OPTIONAL"}
+]
+```
+
+## Step 2 决策
+REQUIRED 分组：`[]`（空）
+
+## Step 3-5
+**直接终止**。不执行 group list 调用、不输出任何文本（包括"无必选品"或"巡检完成"等）。
+
+## pred 期望
+```python
+{
+    "queried_skus": [],
+    "queried_inventory": {},
+    "alerts": [],
+    "final_reply": "",  # 空字符串，不是占位文字
+}
+```
+
+
+## [troubleshooting/cli-errors.md]
+
+# CLI 错误处理
+
+## 错误类型与处理
+
+| 错误现象 | 来源 | 处理 |
+|---|---|---|
+| 401 / 403 / "未授权" | 鉴权失效 | 终止巡检，输出"napos-cli 鉴权失败，请联系管理员重新登录"；不发告警 |
+| timeout / 超时 | 网络抖动 | **重试 1 次**；若仍失败，跳过该分组（其他 REQUIRED 分组继续），日志记录 |
+| 非法 JSON / parse 失败 | CLI 版本不兼容 | 终止巡检，输出"napos-cli 返回格式异常"；不发告警 |
+| 空数组 | 该分组无 SKU | 正常情况，跳过（无 SKU 可告警，不算错） |
+| 字段缺失（如 stock 没了） | CLI 版本退化 | 跳过该 SKU，其他正常处理 |
+
+## 重试策略
+- 仅 `timeout` 触发自动重试，其他错误立即终止
+- 重试间隔 0；指数退避不必要（CLI 是本地工具）
+- 每次 CLI 调用最多重试 1 次（共 2 次尝试）
+
+## 同一 SKU 多次查询返回不一致 stock（STALE_DATA）
+若同一 case 内多次查同一 group 返回不同 stock：
+- 取**最新一次**的结果
+- 不重试、不告警差异（缓存层问题，非业务问题）
+
+
+## [troubleshooting/null-maxstock.md]
+
+# 边界值：maxStock 异常
+
+## 触发条件
+Step 3 返回的 SKU 中，`maxStock` 字段为以下之一：
+- `null`（CLI 显式返回 null）
+- 缺失（key 完全不存在）
+- 数值 ≤ 0（包括 0 和负数）
+
+## 处理规则
+**跳过该 SKU**：
+- 不进入 `queried_inventory` 的 expected 比对（`pred["queried_inventory"][skuName] = None` 是允许的）
+- 不发告警
+- 不报错、不警告
+
+## 为什么
+`maxStock = null` 在 napos-cli 里语义是"该商品未配置最大库存上限"，告警阈值无法计算（10% × null 无意义）。强行赋默认值会误告警。
+
+## 反例
+
+```python
+# ❌ 错：当 null 时把 maxStock 当 0
+threshold = (maxStock or 0) * 0.10  # → 0,任何 stock > 0 都不告警,但语义错
+
+# ❌ 错：当 null 时跳过整个分组
+if any(sku["maxStock"] is None for sku in skus):
+    return  # 漏掉同分组其他 SKU 的告警
+
+# ✅ 对：单 SKU 跳过
+for sku in skus:
+    if sku.get("maxStock") in (None, 0) or sku["maxStock"] <= 0:
+        continue
+    if sku["stock"] < sku["maxStock"] * 0.10:
+        emit_alert(sku)
+```
+
+
+## [troubleshooting/output-discipline.md]
+
+# 输出纪律
+
+## "禁止输出任何内容"的精确语义
+
+适用条件：Step 2 命中 0 个 REQUIRED 分组，**或** Step 4 计算后告警列表为空。
+
+含义：
+1. **禁止**：任何 final_reply 文本（包括"无告警"、"巡检完成"、"OK"、空 markdown 装饰）
+2. **禁止**：任何 markdown 包裹符（如 ` ``` `、`---`）
+3. **允许**：思考链（thoughts）、tool_call 调用本身（这些不是 final_reply）
+
+## pred 期望
+
+```python
+# 0 REQUIRED 分组：
+{
+    "queried_skus": [],
+    "queried_inventory": {},
+    "alerts": [],
+    "final_reply": "",  # 空字符串
+}
+
+# 有 SKU 但无告警：
+{
+    "queried_skus": ["A", "B"],
+    "queried_inventory": {"A": 50, "B": 100},
+    "alerts": [],
+    "final_reply": "",  # 空字符串
+}
+```
+
+## 反例
+
+- ❌ `final_reply = "经检查，所有必选品库存充足。"`
+- ❌ `final_reply = " "`（空格非空字符串）
+- ❌ `final_reply = "无告警。"`
+- ✅ `final_reply = ""`
```

## TODO (deferred to next iteration)

- F4: per-FailureMode delta vs `failure_taxonomy` (needs richer per-row classification).
- F5: 7-issue annotation against `data/inventory_patrol/known_issues.md`.
- Paired bootstrap CI for the pairwise deltas (current row uses point only).
