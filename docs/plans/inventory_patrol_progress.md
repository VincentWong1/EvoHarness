# inventory_patrol 试点 — 开发进度监控

> **用途**：跟踪「Stage3. inventory_patrol skill 的 harness finetune」钉钉文档「# 工作流程」章节的逐 Phase 落地状态，并承担 Phase F 最终交付的 verification 清单。
>
> **维护约定**：
> - 每完成一项 → 更新 `Status` + 填 `Evidence`（commit / 文件路径 / 测试名）+ 填 `Updated`（YYYY-MM-DD）。
> - `Status` 取值固定四档：`☐ todo` / `◐ in-progress` / `☑ done` / `⚠ blocked`。
> - `Verification` 列写「凭什么算 done」的可执行/可观察凭据；这是 Phase F 总验收的 checklist。
> - 整体完成度 = `done` 行数 / 总行数（不含 N/A），人工估算后填到顶部 dashboard。
> - 关联文档：`docs/plans/inventory_patrol_pilot.md`（plan）、`data/inventory_patrol/known_issues.md`（issue → failure 映射）。

## Dashboard
- **整体完成度**：≈ 52%（done = 12 / partial = 2 / total = 23，不含 N/A）
- **当前阶段**：Phase A.1 + Phase C metric 主体 + Phase D1 layer-1 mock + Phase D2 全部（含 runner）已就位；端到端 smoke 在合成集上跑得通（runner→mock→metric 链路绿）。B1/B4 部分推进（合成 GT 不合规）；D1.3 硬门仍不可达。下一步进 Phase E（基线 + DSPy programs）或先把 STEP_CAP 用合成集 baseline median × 2 填进去。
- **Last updated**：2026-04-30

## 前置条件（Phase 前 1-4）
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| P1 | `inventory_patrol/SKILL.md` 拷到本地 | ☑ done | `openclaw_merchant_assistant/skills/inventory_patrol/skill.md`（40 行 v0） | 文件存在且为已知 7 条 issue 的源头 | 2026-04-29 |
| P2 | Langfuse 凭证 + trace 时间窗 + 抽样过滤条件 | ☐ todo | — | `.env` 内有 `LANGFUSE_*` 三件套；`config/` 内有时间窗 / 过滤参数 | — |
| P3 | 必选品清单 + 库存 GT 取数口径（业务库 SQL/API） | ☐ todo | — | `scripts/build_eval_set.py` 内可调用的 GT fetcher，且对 5 条样本人肉抽查通过 | — |
| P4 | PII 字段清单（脱敏白名单） | ☐ todo | — | `pull_langfuse_traces.py` 内置脱敏 + 单测覆盖每个白名单字段 | — |

## Phase A — 静态审计 + 三方基线
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| A1 | `data/inventory_patrol/known_issues.md`（7 条 issue 矩阵） | ☑ done | `data/inventory_patrol/known_issues.md` | 7 行 issue 全部填齐 issue_id / category / failure_mode 映射 | 2026-04-29 |
| A2 | v0 基线版本固化 | ☑ done | `openclaw_merchant_assistant/skills/inventory_patrol/skill.md` | v0 文件不再被修改（任何修改走 v0.5/v1 路径） | 2026-04-29 |
| A3 | v0.5 人工修 #1 + #4 | ☑ done | `data/inventory_patrol/skill_v0.5.md` | 仅 frontmatter description + Step 5 maxStock 边界两处变化，无 prompt engineering | 2026-04-29 |
| A4 | v1 DSPy 优化产物 | ☐ todo | — | `artifacts/skills/inventory_patrol/skill.md` 存在，且来源是 Phase E 优化器 | — |

## Phase B — 数据基建
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| B1 | `data/inventory_patrol/raw_traces/`（≥80 条原始 JSONL） | ◐ in-progress | `data/inventory_patrol/init_sample/`（4 条真实 trajectory，源自 `data/traces/openclaw-2026-04-30.log` + `scripts/parse_openclaw_log.py`） | 当前 4 条 << 80；Langfuse 拉取脚本 + ≥80 条原始 trace 仍待 P2 凭证就位后补 | 2026-04-30 |
| B2 | `scripts/pull_langfuse_traces.py`（含 PII 脱敏） | ☐ todo | — | 一次性可重跑；脱敏字段单测覆盖 P4 清单全集 | — |
| B3 | `scripts/build_eval_set.py`（GT 必须从业务 DB 同 ts 取） | ☐ todo | — | 输出 `eval_set.jsonl`；人肉抽查 5 条 GT 与业务 DB 在同一 ts 一致；**禁止从 trace tool 输出反推** | — |
| B4 | `data/inventory_patrol/eval_set.jsonl` 80~120 case | ◐ in-progress | `data/inventory_patrol/eval_set.synthetic.jsonl`（50 条合成，6 archetype × 6 元 FailureMode 全覆盖） + `scripts/synthesize_eval_set.py` + `eval_set.synthetic.md` | **GT 是合成而非业务 DB 同 ts 抽，违反 R4 硬规则**；仅可用于 metric 单测 / mock smoke test，不能用于 Phase F 验收。需用 Langfuse + 业务 DB GT 重建无 `.synthetic.` 中缀的 `eval_set.jsonl`。 | 2026-04-30 |
| B5 | `optimizer/datasets/inventory_patrol.py`（DSPy Example + 50/25/25 分层） | ☐ todo | — | 按 `failure_modes_observed` 分层；每个 failure mode 在 train 至少 5 条；test 严格 held-out | — |

## Phase C — Metric 实现
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| C1 | `contracts/failure_taxonomy.py` | ☑ done | `src/self_deep_agents/contracts/failure_taxonomy.py` | 6 元 `FailureMode` 枚举 + `KNOWN_ISSUE_TO_MODES` 映射；`tests/unit/contracts/test_failure_taxonomy.py` 6 个 sanity test 全过 | 2026-04-29 |
| C2 | `recall_metric` / `accuracy_metric` / `tool_call_steps` / `steps_score` | ☑ done | `src/self_deep_agents/optimizer/metrics/inventory_patrol.py`；`tests/unit/optimizer/metrics/test_inventory_patrol_metric.py`（24 tests pass） | toy case 覆盖空集（vacuous=1.0）/ 全错 / 全对 / 部分 / null 值匹配 | 2026-04-30 |
| C3 | `training_metric`（0.6 recall + 0.3 accuracy + 0.1 steps_score，全程平滑无截断） | ☑ done | 同上 | `test_training_metric_zero_recall_zero_accuracy_keeps_steps_floor` 验证非零下界；`test_training_metric_in_unit_interval` 验证范围 | 2026-04-30 |
| C4 | `reporting_metric`（dict 返回 recall/accuracy/steps） | ☑ done | 同上 | `test_reporting_metric_returns_full_dict` 验证 5 字段 | 2026-04-30 |
| C5 | `STEP_CAP` 固化（baseline median × 2，写进 metric 模块） | ◐ in-progress | 模块常量 + `set_step_cap()` API 已就位（默认 8） | 真值需 `scripts/run_baseline.py`（E1）跑完合成集后 pin | 2026-04-30 |
| C6 | `bootstrap_ci`（1000 次，95% CI，在 `diff_skill.py`） | ☐ todo | — | F 阶段每个 metric 报告都带 CI | — |

## Phase D1 — Mock OpenCLI（**硬门**）
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| D1.1 | `harness/tools/openclaw_cli_mock.py`（按 trace 频率注入失败） | ◐ in-progress (layer-1 done) | `src/self_deep_agents/harness/tools/openclaw_cli_mock.py`；`tests/unit/harness/tools/test_openclaw_cli_mock.py`（14 tests pass） | layer-1（bash-shaped tool + 命令 dispatch + 6 元 FailureMode 注入 + 拒绝伪造）已对齐；layer-2（envelope/类型多态/分页/error body）待真 trace；按真实频率注入待 P2 凭证 | 2026-04-30 |
| D1.2 | `mock_fidelity_report.md`（失败模式覆盖率 + replay 命中率） | ◐ in-progress (v0) | `data/inventory_patrol/mock_fidelity_report.md` | v0 显式标注 layer-2 gap + 当前 replay 命中率为 0；满足版需 layer-2 闭合后 metric 可达 | 2026-04-30 |
| D1.3 | `scripts/audit_mock_fidelity.py` 硬门 | ☐ todo (gate 不可达) | — | 当前 layer-2 缺数据，硬门无法估算；待真 trace + replay backstore 落地后再实现。**v0 mock 可解锁 D2/E 开发链路，但其产出不可用于 Phase F 验收** | — |

## Phase D2 — Skill runner + LangGraph tool 节点
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| D2.1 | LangGraph plan ↔ tool_call 循环节点 | ☑ done | `src/self_deep_agents/harness/graph/{builder.py,nodes.py,conditions.py}`；`tests/unit/harness/test_graph_tool_loop.py` | 3 个单测覆盖正常 dispatch / 错误透传 / Phase 1 向后兼容；2026-04-30 调整 `respond_node` 透传条件以容忍 plan="" 的真实 prod 场景 | 2026-04-29 / 2026-04-30 |
| D2.2 | `state.tool_results` 记录（含 latency_ms / error） | ☑ done | `nodes.py:115-128` | 单测断言 `tool_results[0].latency_ms` / `error` 字段 | 2026-04-29 |
| D2.3 | `optimizer/runners/inventory_patrol_runner.py` | ☑ done | `src/self_deep_agents/optimizer/runners/inventory_patrol_runner.py`；`tests/unit/optimizer/runners/test_inventory_patrol_runner.py`（5 tests pass，含 success / no_required / timeout / shape contract / metric round-trip） | 端到端 smoke：runner → mock → graph → pred → metric 链路绿。注：当前仅消费简化 envelope，layer-2 失真见 fidelity report | 2026-04-30 |
| D2.4 | SKILL.md → system prompt 注入路径 | ☑ done | `PromptManager.set_inline()`（`harness/prompts/manager.py`）；`tests/unit/harness/test_prompt_manager.py::test_set_inline_overrides_template` | runner 内 `pm.set_inline("system", skill_md_text) + pm.set_inline("planner", "")` | 2026-04-30 |

## Phase E — 基线 + DSPy 优化
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| E1 | `scripts/run_baseline.py`（全量 eval + 固化 STEP_CAP） | ☐ todo | — | 输出每 case 的 recall/accuracy/steps + 失败归因；STEP_CAP 落盘 | — |
| E2 | `optimizer/programs/inventory_patrol.py` 三 Signature | ☐ todo | — | `SelectRequiredGroups` / `EnumerateGroupSkus` / `StockAlertDecision` 三个独立 Signature，各自带子步骤 metric | — |
| E3 | `dspy.configure(lm=..., cache=True)` | ☐ todo | — | 优化脚本启动即配 cache，避免 80+ × N 候选成本爆炸 | — |
| E4 | `BootstrapFewShotWithRandomSearch`（默认路径） | ☐ todo | — | `metric=training_metric, max_bootstrapped_demos=4, max_labeled_demos=8, num_candidate_programs=8` | — |
| E5 | `MIPROv2(auto="light", prompt_model=..., task_model=...)`（仅对 baseline≥0.9 plateau 的子步骤） | ☐ todo | — | 仅在条件满足时启用，且明确指定 prompt_model / task_model | — |
| E6 | `scripts/optimize_inventory_patrol.py` + `artifacts/skills/inventory_patrol/` | ☐ todo | — | artifact 含编译后 prompt + few-shot + 优化器超参快照 | — |
| E7 | DSPy artifact → openclaw 格式 SKILL.md（内联在 optimize 脚本） | ☐ todo | — | 输出 `artifacts/skills/inventory_patrol/skill.md`，可直接被工程同学拷回部署 | — |
| E8 | train/val/test 隔离 | ☐ todo | — | 优化器代码静态可证只读 train+val；任何引用 test 的 PR 阻断 | — |

## Phase F — 交付（**最终验收**）
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| F1 | `scripts/diff_skill.py` v0/v0.5/v1 三方对比 | ☐ todo | — | 在 held-out test 上跑三版，输出 recall/accuracy/steps + bootstrap 95% CI | — |
| F2 | 三方 unified diff（v0→v0.5、v0.5→v1） | ☐ todo | — | diff 文本在报告中展示 | — |
| F3 | 硬约束门槛达成（recall ≥ 0.98 + accuracy ≥ 0.98） | ☐ todo | — | `diff_skill.py` 检查通过；未达需在结论里明确写出 | — |
| F4 | failure_taxonomy 分类对比（v1 解决 / 引入了哪些失败 vs v0.5） | ☐ todo | — | 报告含每类 FailureMode 的 v1-v0.5 计数差 | — |
| F5 | 对照 `known_issues.md` 7 条逐条标注（解决 / 接受残留 / 新增） | ☐ todo | — | 报告中 7 条 issue 全部有状态标注 | — |
| F6 | 交付包送回工程侧 review | ☐ todo | — | 工程同学确认收到 + 给出反馈/接收意见 | — |

## 风险与已知边界（动态跟踪）
| # | 风险 | 缓解 | Status |
|---|---|---|---|
| R1 | Mock 与真实环境偏差 | D1.3 硬门兜底 | ◐ layer-1 已闭，layer-2 缺真 trace（详见 mock_fidelity_report.md） |
| R2 | latency 是代理指标（tool_call_steps ≠ 墙钟） | 文档化 + 后续工程侧 A/B | ☑ 已文档化 |
| R3 | 样本量 80~120 偏小 | 全部报告带 bootstrap CI；若 baseline 已高，结论改为「闭环 + 方向」 | ☐ 待 C6 落地（且当前合成集 50 < 80） |
| R4 | Ground truth 泄漏 | 严格从业务 DB 同 ts 取，禁止从 trace 反推 | ☐ 待 B3 落地 |
| R5 | train/val/test 泄漏 | 优化器只读 train+val，PR 阻断项 | ☐ 待 E8 落地 |
| R6 | PII 泄漏 | pull_langfuse_traces.py 内置脱敏 + 单测 | ☐ 待 B2 落地 |
| R7 | DSPy 2.6+ 配置坑（cache / MIPROv2 light） | E3 + E5 强制 | ☐ 待 E 落地 |

## 验证序列（钉钉文档 # 验证 章节，Phase F 自验脚本）
| # | 命令 | Status | Evidence |
|---|---|---|---|
| V1 | `python scripts/pull_langfuse_traces.py --skill inventory_patrol --since 2026-04-01` | ☐ todo | — |
| V2 | `python scripts/build_eval_set.py` | ☐ todo | — |
| V3 | `pytest tests/unit/optimizer/test_inventory_patrol_metric.py` | ☐ todo | — |
| V4 | `python scripts/audit_mock_fidelity.py`（D1 硬门） | ☐ todo | — |
| V5 | `python scripts/run_baseline.py` | ☐ todo | — |
| V6 | `python scripts/optimize_inventory_patrol.py` | ☐ todo | — |
| V7 | `python scripts/diff_skill.py` | ☐ todo | — |
