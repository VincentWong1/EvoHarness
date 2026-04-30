# init_sample/ — openclaw 真实 trajectory 提取

来源：`data/traces/openclaw-2026-04-30.log`（aone-sandbox 上 openclaw 跑 `inventory_patrol/skill_v0.5.md`，模型 glm5）

提取脚本：`scripts/parse_openclaw_log.py`（多行 JSON 重组 + 列宽 180 换行修复 + `\\"` 转义 salvage）

## 4 条 trajectory 摘要

| trajectory_id | user_query | reply_chars | latency_ms | failure_modes | 含义 |
|---|---|---|---|---|---|
| traj_001 | "帮我在做一下必选品库存巡检" | 0 | 12,797 | `empty_reply` | agent 收到请求 12.8 s 后产出 0 字节回复（疑似上游 napos-cli timeout 或 model 静默失败） |
| traj_002 | "再做一下我的\n必选品库存巡检" | 0 | 17,949 | `empty_reply` | 同上，更长 17.9 s。两次连续 empty 强烈暗示 timeout 或 silent failure 是稳定失败模式 |
| traj_003 | "重新巡检我的必选品库存" | 96 | 13,433 | — | 成功路径：返回告警「一次性餐具包 23/1000」+ 「辣度 10000/10000 无需告警」。**13.4 s 延迟印证文档「执行慢」反馈**。 |
| traj_004 | "更新了必选品商品，重新巡检我的必选品" | 43 | 10,848 | — | 边界正常路径：商家更新后 REQUIRED 分组下没有商品 → skill 正确返回「无法巡检」。 |

## 已知数据缺陷

1. **缺 tool-call trace**：日志只捕获了 napos webhook 层（请求入参 + agent 最终回复），没有 napos-cli 子调用、模型 reasoning、工具结果。失败归因（timeout vs malformed vs partial）无法直接证实，只能从 reply 结果反推。
2. **缺 ground truth**：商家真实必选品清单与库存值未关联进来。要做 recall/accuracy 评测必须从业务 DB 在 trace 同 ts 取（progress R4 / B3 硬约束）。**禁止从 reply 反推 ground truth**。
3. **样本极少**：4 条远低于 progress B4 要求的 80~120。本 init_sample 仅作为合成种子，不是 eval set。
4. **traj_001 / traj_002 的 empty reply 没有错误码**：只能凭"agent dispatched but reply_chars=0"推断 timeout，可能是其他原因（model 拒答 / RAG 失败 / token 超限）。

## 用途

- **直接用**：作为 `scripts/synthesize_eval_set.py` 的 5 个真实场景 seed（成功告警 / REQUIRED 不存在 / REQUIRED 空 / empty_reply ×2）。
- **不要用**：当 Phase F 的 verification 数据。Phase F 必须等 Langfuse 拉到 ≥80 条真实 trace + 业务 DB 真 GT 后才有结论意义。

## 同目录衍生物

- `index.json` — 4 条 trajectory 的元信息汇总
- `traj_*.json` — 单条 trajectory 完整事件流（含每个 napos webhook 中间事件，便于以后排查）
- `../eval_set.synthetic.jsonl` — 50 条合成评测样本（基于本目录的 4 条 seed + known_issues + failure_taxonomy）
