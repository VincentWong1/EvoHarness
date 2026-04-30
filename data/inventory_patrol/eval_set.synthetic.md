# eval_set.synthetic.jsonl — 合成评测样本说明

> **重要：这是 stand-in 数据，不是 Phase F 验收用的真 eval set。**

## 来源
- 4 条真实 trajectory（`init_sample/traj_*.json`，源自 `data/traces/openclaw-2026-04-30.log`）
- 7 条 known_issues（`known_issues.md`）
- 6 元 failure_taxonomy（`src/self_deep_agents/contracts/failure_taxonomy.py`）

合成脚本：`scripts/synthesize_eval_set.py`（`random.seed(42)` 固定可复现）

## 50 条 case 分布
| archetype | 条数 | 覆盖 issue / failure mode |
|---|---|---|
| `no_required` | 10 | issue #1 反向（无 REQUIRED 时正确放弃） |
| `empty_required` | 8 | 边界（REQUIRED 存在但空） — mirror traj_004 |
| `single_req_threshold` | 8 | 阈值边界 5 种（远高 / 恰高 1 / 等于 / 恰低 1 / 远低 / 0 / stock>maxStock） — mirror traj_003 |
| `maxstock_edge` | 7 | issue #4，FailureMode.MALFORMED_RESPONSE，maxStock 7 种异常 |
| `multi_required` | 5 | issue #2，FailureMode.PARTIAL_RESULT，多 REQUIRED 分组 |
| `cli_failure` | 12 | 6 元 FailureMode 全覆盖，每类 ≥2，traj_001/002 empty_reply 用 timeout 复现 |

合计 50。failure mode 覆盖率：6/6 = 100%；每类 ≥ 2 条。

## Schema（与 progress B4 对齐）
```json
{
  "case_id": "syn_<archetype>_<idx>",
  "context": {
    "user_query": "...",
    "merchant_state": {
      "groups": [{"groupGlobalId": "...", "categoryName": "...", "categoryMode": "NORMAL|REQUIRED", "skus": [...]}],
      "injected_cli_failure": "timeout|..."  // 仅 cli_failure archetype
    }
  },
  "expected_must_have_skus": ["sku1", ...],
  "expected_inventory": {"sku1": 23, ...},
  "expected_alerts": [{"skuName": "...", "stock": 23, "maxStock": 1000}, ...],
  "failure_modes_observed": ["timeout", ...],  // 与 FailureMode 枚举值对齐
  "notes": "...",
  "source": "synthetic_v0",
  "seed_trajectory_id": "traj_001|null"
}
```

## ⚠️ 与 progress R4 / B3 的关系
本文件 ground truth（`expected_*` 字段）是**人工合成**而非业务 DB 同 ts 抽取。这违反了 R4 硬规则。
- ✅ **可以用**：metric 函数单测、mock CLI 行为正确性 smoke test、DSPy 优化器 demo 池规模初探。
- ❌ **不能用**：Phase F 的 ≥0.98 recall / ≥0.98 accuracy 验收。必须等 Langfuse 真 trace + 业务 DB 真 GT 后用 `eval_set.jsonl`（无 `.synthetic.` 中缀）替代。

## 与 progress 表的对应
- 部分推进：B1（4 条 init_sample 不构成 ≥80 条 raw_traces）
- 部分推进：B4（50 条 synthetic 不构成 80~120 条真 case，且 GT 不合规）
- 不推进：B2（无 Langfuse 拉取）、B3（无业务 DB GT 取数）、B5（无 DSPy Example 包装）
