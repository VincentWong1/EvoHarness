---
name: inventory_patrol
description: 通过 napos-cli 巡检商家必选品（REQUIRED 分组）库存，对低于最大库存 10% 的 SKU 发送补货告警
---

# 必选品库存巡检
## 工作流程
### Step 1 - 获取商家菜单的分组信息
通过CLI命令获取获取商家菜单的所有分组信息
```bash
napos-cli shop-commodity groups --json
```

### Step 2 - 获取必选品分组的groupGlobalId
根据Step 1的返回确定categoryMode = REQUIRED的必选分组，获取该分组的groupGlobalId
若没有categoryMode = REQUIRED的必选分组，则不执行后续步骤，禁止输出任何内容

### Step 3 - 获取必选品分组下的所有商品信息
通过CLI命令获取必选品分组下的所有商品信息，命令参数中的groupGlobalId为必选品分组的groupGlobalId
```bash
napos-cli shop-commodity group list --group-id <groupGlobalId> --json
```
### Step 4 - 检查必选品分组下的所有商品的库存和最大库存
库存的字段是stock，最大库存的字段是maxStock

### Step 5 - 库存告警
若 maxStock 为 null/缺失/≤0，则跳过该商品（不告警）；否则若库存小于最大库存的10%，发送库存告警。
库存告警的模板为：
```
商品名称：<商品名称>
当前库存：<库存>
最大库存：<最大库存>
请及时补充<商品名称>的商品库存!
```
若必选分组下的所有商品库存都大于最大库存的10%，则不发送库存告警，禁止输出任何内容
