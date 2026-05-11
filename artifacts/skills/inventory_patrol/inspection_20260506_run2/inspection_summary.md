# 必选品库存巡检 — 2026/05/06 run2

> 状态：smoke 复跑（n=10），claude sonnet via CLI；layer-2 mock 失真 + 合成 GT 不合规仍存在，**不进 Phase F 验收**。

## 跑测配置
- runner：`scripts/run_baseline_via_claude_cli.py`
- LLM：claude sonnet
- 样本：10 条（与历史 baseline 相同 case 集，覆盖 6 archetype + 2 cli_failure）
- 命令：`--version both --case-ids syn_no_required_01 syn_empty_required_01 syn_single_req_threshold_{01,03,05} syn_maxstock_edge_{01,02} syn_multi_required_01 syn_cli_failure_{01,02}`

## 聚合指标
| 版本 | recall | accuracy | training | steps median | steps p90 | wall median (ms) |
|---|---|---|---|---|---|---|
| **v0** | 0.30 | 0.30 | 0.350 | 0.0 | 7.40 | 8998 |
| **v0.5** | 0.40 | 0.40 | 0.431 | 0.0 | 8.20 | 9824 |

## 失败归因
| 类别 | v0 | v0.5 |
|---|---|---|
| `ok` | 3 | 4 |
| `recall_miss` | 7 | 6 |

## Per-case 对比
| case_id | v0 | v0.5 |
|---|---|---|
| syn_no_required_01 | ok | ok |
| syn_empty_required_01 | ok | ok |
| syn_single_req_threshold_01 | recall_miss | **ok** ✅ |
| syn_single_req_threshold_03 | recall_miss | recall_miss |
| syn_single_req_threshold_05 | recall_miss | recall_miss |
| syn_maxstock_edge_01 | ok | ok |
| syn_maxstock_edge_02 | recall_miss | recall_miss |
| syn_multi_required_01 | recall_miss | recall_miss |
| syn_cli_failure_01 | recall_miss | recall_miss |
| syn_cli_failure_02 | recall_miss | recall_miss |

## 与历史 baseline (2026/05/xx, smoke n=10) 的差异
| 指标 | 历史 | 本次 run2 | Δ |
|---|---|---|---|
| v0 recall | 0.80 | 0.30 | **-0.50** ⚠️ |
| v0.5 recall | 0.80 | 0.40 | **-0.40** ⚠️ |
| v0 ok 数 | 8 | 3 | -5 |
| v0.5 ok 数 | 8 | 4 | -4 |

**重大回归**：本次跑测 recall 大幅下降。需要排查的方向：
1. **claude sonnet 行为漂移**：模型版本 / 路由策略可能变化（本地代理）。
2. **fake_napos_cli 行为变化**：检查 `scripts/fake_napos_cli/_napos_cli_impl.py` 是否被改动。
3. **合成 eval set 漂移**：检查 `data/inventory_patrol/eval_set.synthetic.jsonl` 的 case 数据是否变更。
4. **stream-json 解析回归**：claude CLI 输出格式可能升级，导致 `_parse_stream` / `_reconstruct_pred` 漏抓 tool_use。
5. **steps median = 0** 异常：之前是 2，现在是 0。强烈暗示工具调用计数器没抓到 — **首要排查项**。

## STEP_CAP
- `step_cap.json` 写入：**STEP_CAP = 1**（median_v0=0 → max(1, round(0*2))=1）
- 该值不可信，由 steps=0 的解析回归导致，**勿用于后续 metric 锚定**。

## 结论 & 下一步
- ✅ 链路本身仍跑通（10/10 case 全部完成，无 error）。
- ⚠️ **指标级回归显著**，但归因首选解析层 bug（steps=0），不是 skill 本身退化。
- 📌 立刻：diff `scripts/run_baseline_via_claude_cli.py` 与上次产物时点的版本，重点看 `_parse_stream` / `_reconstruct_pred`；同时 diff `fake_napos_cli` 与 eval_set。
- 📌 修完解析后：复跑 + 与历史 baseline 重新对齐 STEP_CAP。
- 📌 v0.5 在 `syn_single_req_threshold_01` 上**修复了一个 v0 失败 case**（首次出现可见分歧），值得在 fix 解析层后再观察是否稳定。

## 链路验证
metric-driven self-improve 闭环：执行 → 评分 → 失败归因 → STEP_CAP pin 全段仍然跑通；产物落盘正常。
