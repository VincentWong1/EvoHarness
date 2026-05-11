# 必选品库存巡检 — 2026/05/06 run6

> 状态：smoke 复跑（n=10），claude sonnet via CLI；**显著回归，未通过验收**。
> 与 run5（n=5）的"全 ok / recall=1.0"完全分歧 — 但 run5 的 5 case 全部是 `syn_no_required_*` / `syn_empty_required_*` 这类**不需要调 napos-cli 也能 recall=1.0** 的子集，不能代表整体能力；本次 run6 用 run2 的 10 case 集复跑以纵向对齐。

## 跑测配置
- runner：`scripts/run_baseline_via_claude_cli.py`
- LLM：claude sonnet（本地代理）
- 样本：10 条（与 run2 完全相同的 case 集，覆盖 6 archetype + 2 cli_failure）
- 命令：
  ```
  --version both \
  --case-ids syn_no_required_01 syn_empty_required_01 \
             syn_single_req_threshold_{01,03,05} \
             syn_maxstock_edge_{01,02} syn_multi_required_01 \
             syn_cli_failure_{01,02}
  ```

## 聚合指标
| 版本 | recall | accuracy | training | steps median | steps p90 | wall median (ms) |
|---|---|---|---|---|---|---|
| **v0**   | 0.20 | 0.20 | 0.276 | 0.0 | 1.0 | 9440  |
| **v0.5** | 0.20 | 0.20 | 0.276 | 0.0 | 1.0 | 9747  |

## 失败归因
| 类别 | v0 | v0.5 |
|---|---|---|
| `chat_bailout` | **10** | **10** |
| `ok` | 0 | 0 |
| `recall_miss` | 0 | 0 |

> 注：`syn_no_required_01` / `syn_empty_required_01` 虽 recall=1.0（GT 为空集，无需查询即可命中），但分类器仍判为 `chat_bailout`（因为模型主体行为是反问用户而非执行）。

## Per-case
| case_id | v0 recall | v0.5 recall | 备注 |
|---|---|---|---|
| syn_no_required_01           | 1.00 | 1.00 | GT 空 |
| syn_empty_required_01        | 1.00 | 1.00 | GT 空 |
| syn_single_req_threshold_01  | 0.00 | 0.00 | 反问，未查 |
| syn_single_req_threshold_03  | 0.00 | 0.00 | 反问，未查 |
| syn_single_req_threshold_05  | 0.00 | 0.00 | 反问，未查 |
| syn_maxstock_edge_01         | 0.00 | 0.00 | 反问，未查 |
| syn_maxstock_edge_02         | 0.00 | 0.00 | 反问，未查 |
| syn_multi_required_01        | 0.00 | 0.00 | 反问，未查 |
| syn_cli_failure_01           | 0.00 | 0.00 | 反问，未查 |
| syn_cli_failure_02           | 0.00 | 0.00 | 反问，未查 |

## 与历史对照
| 指标 | 历史 baseline | run2 | run5 (n=5 子集) | **run6** |
|---|---|---|---|---|
| v0 recall   | 0.80 | 0.30 | 1.00 | **0.20** ⚠️ |
| v0.5 recall | 0.80 | 0.40 | 1.00 | **0.20** ⚠️ |
| chat_bailout 占比 | 低 | 中 | — | **100%** |

## 失败模式取样（v0.5 / `syn_single_req_threshold_01`）
模型 final_reply 开头：
> 我需要更多信息才能执行实际的库存巡检任务。请提供以下内容之一：
> 1. **数据源位置**：必选品库存数据所在的文件路径…
> 2. **巡检脚本**：是否已有现成的巡检脚本需要运行？…

`tool_call_count = 1`（仅试探性 1 次或 0 次 bash），`terminal_reason = completed`。
**模型完全没有读 SKILL.md 中"第一步必须立即执行"的强制指令** — 与 `_DRIVER_HINT` 设计意图相违。

## 归因怀疑（待排查，按优先级）
1. **SKILL.md / `_DRIVER_HINT` 失效**：检查 `scripts/run_baseline_via_claude_cli.py` 是否仍把 hint 拼接到 system prompt；以及 hint 的"最高优先级"措辞是否被模型忽视（v0 与 v0.5 完全同分，强烈暗示 hint 没起作用）。
2. **claude CLI 行为漂移**：local proxy 路由的 sonnet 版本可能升级，对 system-prompt 中的祈使句敏感度下降。
3. **fake_napos_cli 可见性**：检查 `PATH` 注入和 `napos-cli` 可执行权限是否仍然到位（`tool_call_count` 大多 = 0 暗示模型连"napos-cli help"都没试）。
4. **eval_set 漂移**：复核 `data/inventory_patrol/eval_set.synthetic.jsonl` 中这 10 个 case 的 `user_query` 是否被改成更倾向反问的措辞。

## STEP_CAP
- `step_cap.json` 写入：**STEP_CAP = 1**（median_v0=0 → max(1, round(0*2))=1）
- 与 run2 同样**不可信** — bailout 主导 → steps 全 0/1，不能用于 metric 锚定。

## 结论 & 下一步
- ❌ **不进 Phase F 验收**；本轮指标是退化信号而非进度信号。
- 📌 立刻：
  1. 打印一次实际投喂给 claude 的 system prompt（含 `_DRIVER_HINT`），确认 hint 真的拼上了；
  2. 在 hint 顶部加 `<system-reminder>` 包裹 + 把"禁止反问"改成单行祈使；
  3. 在 fake_napos_cli 探测：跑测前先 `which napos-cli && napos-cli --help` 自检，把结果一并写入产物。
- 📌 修完后用同一 10 case 集再跑 run7，与 run2/run6 三点连线判断回归是否复现。
- 📌 不再用 run5 的 5 case "全 no/empty" 子集做能力评估 — 它的 recall=1.0 是**子集偏置**，不是改进。

## 链路验证
执行 → stream-json 解析 → 评分 → 失败归因 → STEP_CAP pin 全段跑通；产物落盘正常（`baseline_via_cli_v0.json` / `baseline_via_cli_v0.5.json` / `step_cap.json` / 本 summary）。
