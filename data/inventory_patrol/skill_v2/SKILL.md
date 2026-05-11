---
name: inventory_patrol
description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警。支持多个 REQUIRED 分组并发查询、null/0 maxStock 跳过、CLI 错误重试。
---

# 必选品库存巡检

## 工作流程

### Step 1 — 获取分组列表
```bash
napos-cli shop-commodity groups --json
```

### Step 2 — 选出全部 REQUIRED 分组
遍历 Step 1 结果，收集**所有** `categoryMode == "REQUIRED"` 的 `groupGlobalId`（可能 0 个、1 个、多个）。
- 0 个 → 不查库存、不告警、不输出
- ≥1 个 → 进入 Step 3，对每个 groupGlobalId **并发**调用

### Step 3 — 拉取每个 REQUIRED 分组下的全部 SKU
```bash
napos-cli shop-commodity group list --group-id <groupGlobalId> --json
```
**强制要求**：必须遍历每个 group 返回的全部 SKU；不得截断、不得抽样。

### Step 4 — 计算告警
对每个 SKU 检查 `stock` 与 `maxStock`：
- `maxStock` 为 null / 缺失 / ≤ 0 → 跳过（不告警，不进 queried_inventory 的 expected）
- `stock < maxStock × 0.10` → 进入告警列表

边界值（maxStock null/缺失/≤0）跳过该 SKU 但保留同分组其他 SKU 的告警；CLI 错误（401/124/超时）至少重试一次，仍失败则上抛 CliExecutionError。

### Step 5 — 输出告警
按 `请及时补充 <skuName> 的库存(stock=<n>, maxStock=<m>, 阈值=<10%×maxStock>)` 模板格式化每条告警。
若告警列表为空 → 禁止输出任何内容（包括思考链文字、空字符串占位）。
