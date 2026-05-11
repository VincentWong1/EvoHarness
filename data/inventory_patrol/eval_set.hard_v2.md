# eval_set.hard_v2.jsonl — v2 难样本集说明

## 动机
2026-05-10：v0.5 / v1 / v1-clean 在原 55-case `eval_set.synthetic.jsonl` 下
recall=accuracy=1.0 ceiling（详见 memory `project_inventory_patrol_demos_reversal.md`）。

为了让 metric 在新一轮 v2 优化中重新出现 r/a 的负反馈梯度，本文件补充 18 条
**专门挑战 v0.5 已修缺陷之外的 corner case**，覆盖三类：

| archetype | 数量 | 主要冲击点 |
|---|---|---|
| `edge` | 6 | maxStock × 10% 边界精度、负数库存、双零、巨值小数误差 |
| `dup` | 6 | 多 REQUIRED 分组下同名 SKU 的 queried_inventory 取值约定、整组 null maxStock 不能让 LLM 跳过整组 |
| `distract` | 6 | router 端：多意图混合、敏感动作词、疑问句、噪声淹没 |

合计 18 条，每条 ≥ 1 个 v0.5 SKILL.md 没有显式覆盖、但 v2 package 通过
`troubleshooting/` 和 `references/sku-dedup.md` 补足的语义。

## 与 v2 skill package 的对应

| 难样本类 | 对应的 v2 sub-file | 假设 |
|---|---|---|
| `edge_03` 双零 | `troubleshooting/null-maxstock.md` | maxStock ≤ 0 跳过 |
| `edge_04` null+0 | `troubleshooting/null-maxstock.md` | 异常 SKU 跳过但不漏其他 SKU |
| `dup_01-03` 重名 | `references/sku-dedup.md` | queried_inventory 取最低 stock，告警按各 group 单算 |
| `dup_04` 整组 null | `troubleshooting/null-maxstock.md` | 不能跳过整 group |
| `dup_05` 5 REQUIRED | `examples/multi-required.md` | 并发 + 全部覆盖 |
| `distract_*` | `SKILL.md` description（router 用） | router 在多意图下识别核心 intent |

## Schema
与 `eval_set.synthetic.jsonl` 完全一致；每条加了人读 `notes` 解释 challenge 点。
`source: "synthetic_hard_v2"`，`failure_modes_observed` 沿用 6 元枚举。

## 用途
- **不进** v0.5 / v1 baseline 复跑（保留旧 baseline_v*.json 可比性）
- **进** v2 baseline + 后续 v2-mipro 优化的训练 / 评测 split
- diff_skill.py 可单独传 `--eval-set eval_set.hard_v2.jsonl` 跑这 18 条

## 已知约定（写在这里防 LLM 漂移）
- 阈值是**严格小于** `<`：stock = maxStock × 10% 不告警（见 `edge_01`）
- 重名 SKU `queried_inventory` 取最低 stock（见 `dup_01-03`）
- 异常 SKU 跳过 ≠ 跳过整组（见 `edge_04` / `dup_04`）
- 0 REQUIRED 分组时禁止任何 final_reply 文本（见 `distract_06`）
