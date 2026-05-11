# 边界值：maxStock 异常

## 触发条件
Step 3 返回的 SKU 中，`maxStock` 字段为以下之一：
- `null`（CLI 显式返回 null）
- 缺失（key 完全不存在）
- 数值 ≤ 0（包括 0 和负数）

## 处理规则
**跳过该 SKU**：
- 不进入 `queried_inventory` 的 expected 比对（`pred["queried_inventory"][skuName] = None` 是允许的）
- 不发告警
- 不报错、不警告

## 为什么
`maxStock = null` 在 napos-cli 里语义是"该商品未配置最大库存上限"，告警阈值无法计算（10% × null 无意义）。强行赋默认值会误告警。

## 反例

```python
# ❌ 错：当 null 时把 maxStock 当 0
threshold = (maxStock or 0) * 0.10  # → 0,任何 stock > 0 都不告警,但语义错

# ❌ 错：当 null 时跳过整个分组
if any(sku["maxStock"] is None for sku in skus):
    return  # 漏掉同分组其他 SKU 的告警

# ✅ 对：单 SKU 跳过
for sku in skus:
    if sku.get("maxStock") in (None, 0) or sku["maxStock"] <= 0:
        continue
    if sku["stock"] < sku["maxStock"] * 0.10:
        emit_alert(sku)
```
