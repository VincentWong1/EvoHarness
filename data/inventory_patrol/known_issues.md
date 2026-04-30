# inventory_patrol skill.md — Known Issues (v0)

静态审计自 `/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md`（40 行）。

本文件承担两个用途：
1. **failure_taxonomy 来源**：每条 issue 标注其对应的 `FailureMode`（见 `src/self_deep_agents/contracts/failure_taxonomy.py`），D1 mock 失败采样器据此覆盖。
2. **Phase F checklist**：v1 报告必须对照本表逐条标注 `resolved` / `accepted` / `regressed`。

CLI-边界的 6 个失败模式由 `FailureMode` 枚举（见 `failure_taxonomy.py`）：`TIMEOUT` / `PARTIAL_RESULT` / `STALE_DATA` / `MALFORMED_RESPONSE` / `SKU_MISMATCH` / `UNAUTHORIZED`。
非 CLI 边界的 issue（路由错配、提示语歧义、并发 hint 缺失）用 `category` 标注，不进入 mock 失败采样器，但仍在 Phase F checklist 中跟踪。

| # | issue_id | 位置 | 问题 | 影响 metric | category | 关联 FailureMode | v0.5 是否修 |
|---|---|---|---|---|---|---|---|
| 1 | desc_mismatch | frontmatter `description` | 写成"处理当前商家未回复差评"，与本 skill 业务无关 → router 选不中 | recall | ROUTING | — | ✅ |
| 2 | single_required_group | Step 2 | 假设只有一个 REQUIRED 分组；多分组场景未定义 | recall | CLI_BOUNDARY | `PARTIAL_RESULT` | ❌（留给 DSPy） |
| 3 | sku_enumeration_loose | Step 4 | 未强制遍历必选品分组下**全部 SKU** | recall | CLI_BOUNDARY | `SKU_MISMATCH` | ❌ |
| 4 | maxstock_zero_div | Step 5 阈值 | `库存 < 最大库存 × 10%` 未处理 `maxStock = 0 / null`（除零 / 语义无效） | accuracy | CLI_BOUNDARY | `MALFORMED_RESPONSE` | ✅ |
| 5 | no_parallel_hint | 全流程 | 多个 REQUIRED 分组场景未提示可并发 Step 3 | latency (steps) | LATENCY | — | ❌ |
| 6 | cli_error_unhandled | 全流程 | CLI 报错（401 / timeout / 非法 JSON）处理缺失 | accuracy + recall | CLI_BOUNDARY | `TIMEOUT`, `UNAUTHORIZED`, `MALFORMED_RESPONSE` | ❌ |
| 7 | no_output_ambiguous | Step 2 / Step 5 | "禁止输出任何内容"语义模糊（思考链 / 工具调用是否也禁止？） | LLM 行为漂移 | PROMPT_AMBIGUITY | — | ❌ |

> `STALE_DATA` 当前不绑定具体 issue —— 它来自 OpenCLI 缓存层的真实 trace 现象（同一 SKU 多次查询返回不一致 stock），由 D1 mock 的失败采样器从 trace 频率注入，prompt 是否在 v1 中显式处理它由 DSPy 决定。

## 三方基线对照口径

| 版本 | 定义 | 修复范围 |
|---|---|---|
| v0 | `openclaw_merchant_assistant/skills/inventory_patrol/skill.md` 当前内容 | 不动 |
| v0.5 | `data/inventory_patrol/skill_v0.5.md` | 仅修 #1 + #4，作为 DSPy 优化下限 |
| v1 | `artifacts/skills/inventory_patrol/skill.md`（Phase E 产物） | DSPy 优化结果 |

> **关键约定**：v1 ≈ v0.5 是合法结论 —— 说明 DSPy 没贡献，本试点价值变为「闭环 + 暴露 skill 写作质量问题」。不要把 v0 → v0.5 的修复成果误算到 DSPy 头上。
