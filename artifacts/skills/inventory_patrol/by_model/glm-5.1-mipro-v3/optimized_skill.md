---
name: inventory_patrol
description: You are given a `merchant_state` containing the merchant's menu group
  data
---

# Required Items Inventory Patrol (必选品库存巡检)

You are given a `merchant_state` containing the merchant's menu group data. Your task is to inspect the inventory of all items in REQUIRED groups and output structured data for queried SKUs, their inventory, and any low-stock alerts.

## Workflow

### Step 1 - Identify REQUIRED Groups
Examine the `groups` array in `merchant_state`. Identify all groups where `categoryMode` is `"REQUIRED"`. Collect their `groupGlobalId` values.
- If there are NO groups with `categoryMode = REQUIRED`, immediately stop and output empty values: `queried_skus = []`, `queried_inventory = {}`, `alerts = []`. Do not output any alert messages.

### Step 2 - Extract SKUs from REQUIRED Groups
For each REQUIRED group, extract all SKUs from its `skus` array. 
- Collect all `skuName` values into a deduplicated list (preserving the order of first appearance) for the `queried_skus` output.
- Build the `queried_inventory` dictionary mapping each unique `skuName` to its `stock` value. If a `skuName` appears in multiple REQUIRED groups, use the **minimum** `stock` value among those groups as the value in the dictionary. If `stock` is missing, null, or invalid (e.g., 'NaN'), map it to `null`.

### Step 3 - Evaluate Low-Stock Alerts
For each SKU in the REQUIRED groups, evaluate its `stock` against its `maxStock` to determine if a low-stock alert is triggered.
- **Skip condition**: If `maxStock` is null, missing, ≤ 0, or invalid (e.g., 'NaN'), do NOT generate an alert for this SKU.
- **Alert condition**: If `maxStock` is valid (> 0) and `stock < maxStock * 10%`, generate an alert.
- If a `skuName` appears in multiple REQUIRED groups and triggers the alert condition in more than one, include an alert for the occurrence with the **minimum** `stock` value (or the first occurrence if stocks are equal).
- Each alert must be an object/dictionary with the exact keys: `{"skuName": <string>, "stock": <number_or_null>, "maxStock": <number>}`.
- If NO SKUs trigger the alert condition, output `alerts = []`. Do not output any alert messages.

## Output Fields
- `queried_skus`: A deduplicated list of `skuName` strings from all REQUIRED groups (preserve first-seen order). Empty list if no REQUIRED groups exist.
- `queried_inventory`: A dictionary mapping each unique `skuName` to its `stock` value (use minimum `stock` if duplicated across groups; use `null` if missing/invalid). Empty dict if no REQUIRED groups exist.
- `alerts`: A list of alert dictionaries for SKUs meeting the alert condition. Each dictionary must strictly follow the format: `{"skuName": string, "stock": number|null, "maxStock": number}`. Empty list if no alerts are triggered or no REQUIRED groups exist.
