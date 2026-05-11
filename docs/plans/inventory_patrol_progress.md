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
- **整体完成度**：≈ 84%（v2.1 trim + v3 MIPROv2 重训均落地；v2.1 解决了 v2 dup_03 噪声、v3 反而在 syn55 引入 −0.018 recall 回归 → 合成 GT 路线已彻底用尽）
- **当前阶段**：**v2.1 trim + v3-MIPROv2（合并训练集 73 case）双轮真跑** 完成。**核心数字**：① **v2.1 dup_03 回血**：hard_v2 上 r=0.981→1.000，partial_success:1 → 0，证实 v2 的 `references/sku-dedup.md` 子文件 inline 是噪声源，trim 后与 v0.5/v1 同分；② **v3 syn55 反而退步**：MIPROv2 在 73-case 合并集（syn55+hard_v2，50/25/25 split=36/18/19）上跑 25 trials，best full=40.46，dump 出的 v3 SKILL.md 在 syn55 上 r=a=0.982（v0.5/v1/v2/v2.1 均 1.000，新增 1 例 `syn_maxstock_edge_02` recall_miss）；③ **v3 hard_v2 持平**：r=1.000 a=0.944 training=0.944 与 v0.5/v1/v2.1 完全一致（dup_03 回到 ok），ceiling 仍 0.944。**关键反演**：从 v0.5(1.5KB)→v1(2.5KB)→v2(9KB)→v2.1(2.7KB)→v3(2.8KB) 五版迭代后，**所有 prompt 路径在合成 GT 上都摸到天花板**；v3 优化器甚至在 train/val 高分（40+）的程序在 unseen syn55 上反吃 −1.8% recall，证明合成 GT 的剩余 1 case 残差是评测噪声而非可优化梯度。**下一步**（Phase F 必须前置）：① P2 Langfuse 凭证 + 时间窗、② P3 业务 DB GT、③ B2/B3 真 trace + GT 重建 `eval_set.jsonl` —— 没有这三步，任何 prompt 优化（手工 trim 或 MIPROv2）都无法再提升数字。
- **Last updated**：2026-05-11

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
| A3 | v0.5 人工修 #1 + #4 | ☑ done (compact 重做) | `data/inventory_patrol/skill_v0.5.md`（紧凑版，1476B vs v0 1336B）；旧 bloat 版备份在 `skill_v0.5.bloat.md`（1773B） | 仅 frontmatter description + Step 5 maxStock 边界两处变化；description 写「通过 napos-cli ...」保留执行指令属性；Step 5 单行表达 maxStock null/≤0 跳过逻辑，不引入「内部记录」副作用 | 2026-05-06 |
| A4 | v1 DSPy 优化产物 | ☑ done (v1 + v2 + v2.1 + v3 四产物) | v1：`artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/optimized_skill.md`（MIPROv2 medium budget on syn55）；v2：`data/inventory_patrol/skill_v2/`（手工 package 化原版，9KB，已 git stash 保留快照）；**v2.1**：原地 trim 后 `data/inventory_patrol/skill_v2/`（SKILL.md + troubleshooting/null-maxstock.md，2.7KB inlined）；**v3**：`artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro-v3/optimized_skill.md`（MIPROv2 medium budget on syn55+hard_v2 combined=73 case，best full=40.46） | v1/v3 来自 MIPROv2，v2/v2.1 是手工 package 路径；五方 baseline 见 E5/E5.v2/E5.v2.1+v3 行 | 2026-05-11 |

## Phase B — 数据基建
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| B1 | `data/inventory_patrol/raw_traces/`（≥80 条原始 JSONL） | ◐ in-progress | `data/inventory_patrol/init_sample/`（4 条真实 trajectory，源自 `data/traces/openclaw-2026-04-30.log` + `scripts/parse_openclaw_log.py`） | 当前 4 条 << 80；Langfuse 拉取脚本 + ≥80 条原始 trace 仍待 P2 凭证就位后补 | 2026-04-30 |
| B2 | `scripts/pull_langfuse_traces.py`（含 PII 脱敏） | ☐ todo | — | 一次性可重跑；脱敏字段单测覆盖 P4 清单全集 | — |
| B3 | `scripts/build_eval_set.py`（GT 必须从业务 DB 同 ts 取） | ☐ todo | — | 输出 `eval_set.jsonl`；人肉抽查 5 条 GT 与业务 DB 在同一 ts 一致；**禁止从 trace tool 输出反推** | — |
| B4 | `data/inventory_patrol/eval_set.jsonl` 80~120 case | ◐ in-progress | `data/inventory_patrol/eval_set.synthetic.jsonl`（**55 条合成 = 50 原 + 5 router 对抗，6 archetype × 6 元 FailureMode 全覆盖；新增 syn_router_attack_neg_review_01/02/03 + syn_router_control_inv_01/02**） + `scripts/synthesize_eval_set.py` + `eval_set.synthetic.md`；50 条原 case 全部 backfill `expected_skill="inventory_patrol"` | **GT 是合成而非业务 DB 同 ts 抽，违反 R4 硬规则**；仅可用于 metric 单测 / mock smoke test / router 验证，不能用于 Phase F 验收。需用 Langfuse + 业务 DB GT 重建无 `.synthetic.` 中缀的 `eval_set.jsonl`。 | 2026-05-07 |
| B5 | `optimizer/datasets/inventory_patrol.py`（DSPy Example + 50/25/25 分层） | ☑ done (合成集) | `src/self_deep_agents/optimizer/datasets/inventory_patrol.py`；`tests/unit/optimizer/datasets/test_inventory_patrol_dataset.py`（11 tests pass，含 `test_split_sizes_roughly_50_25_25` 已更新到 55 case） | 分层 key = `failure_modes_observed` 或 archetype（9 种）；deterministic seed=42。**合成集 55 条 < 文档 80~120，train 每 failure 类仍 1-5 条未达「≥5」要求** — 实跑 DSPy 前需 Langfuse eval_set 替代 | 2026-05-07 |

## Phase C — Metric 实现
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| C1 | `contracts/failure_taxonomy.py` | ☑ done | `src/self_deep_agents/contracts/failure_taxonomy.py` | 6 元 `FailureMode` 枚举 + `KNOWN_ISSUE_TO_MODES` 映射；`tests/unit/contracts/test_failure_taxonomy.py` 6 个 sanity test 全过 | 2026-04-29 |
| C2 | `recall_metric` / `accuracy_metric` / `tool_call_steps` / `steps_score` | ☑ done | `src/self_deep_agents/optimizer/metrics/inventory_patrol.py`；`tests/unit/optimizer/metrics/test_inventory_patrol_metric.py`（24 tests pass） | toy case 覆盖空集（vacuous=1.0）/ 全错 / 全对 / 部分 / null 值匹配 | 2026-04-30 |
| C3 | `training_metric`（0.6 recall + 0.3 accuracy + 0.1 steps_score，全程平滑无截断） | ☑ done | 同上 | `test_training_metric_zero_recall_zero_accuracy_keeps_steps_floor` 验证非零下界；`test_training_metric_in_unit_interval` 验证范围 | 2026-04-30 |
| C4 | `reporting_metric`（dict 返回 recall/accuracy/steps + routing_recall） | ☑ done | 同上；`tests/unit/optimizer/metrics/test_inventory_patrol_metric.py::TestRoutingRecall`（6 个新单测含 `test_routing_recall_not_in_training_metric` 回归守门） | `test_reporting_metric_returns_full_dict` 验证 6 字段（含 routing_recall）；`routing_recall` 故意 **不进 training_metric**，防止 DSPy bootstrap 把 description 当成可调维度去交易掉 SKU recall | 2026-05-07 |
| C5 | `STEP_CAP` 固化（baseline median × 2，写进 metric 模块） | ☑ done | `artifacts/skills/inventory_patrol/step_cap.json`（step_cap=4，median_steps_v0=2.0×2） | modelserver 主路径全 50 case v0 baseline median=2 → cap=4；写盘 + 单测 API `set_step_cap()` | 2026-05-07 |
| C6 | `bootstrap_ci`（1000 次，95% CI，在 `diff_skill.py`） | ☑ done | `scripts/diff_skill.py::bootstrap_ci`；`tests/unit/scripts/test_diff_skill.py`（6/8 单测覆盖 empty/single/constant/bracketing/seed-determinism/custom-statistic） | percentile bootstrap，默认 n_resamples=1000 / ci=0.95 / seed=42；`statistic` 可注入（默认 fmean，已验 median）；F1 直接消费 | 2026-05-05 |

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
| D2.3 | `optimizer/runners/inventory_patrol_runner.py` | ☑ done (含 router 接入) | `src/self_deep_agents/optimizer/runners/inventory_patrol_runner.py`；`tests/unit/optimizer/runners/test_inventory_patrol_runner.py`（9 tests pass，含 success / no_required / timeout / shape contract / metric round-trip + 4 个 router 集成：correct_pick / wrong_pick / no_match / case_expected_skill） | 端到端 smoke：runner → router → mock → graph → pred → metric 链路绿。**Router 短路语义**：路由失败时直接返回 `_empty_pred(routed_skill, routing_failure_mode)`，graph 不跑（避免合成不存在的 tool trace）；路由成功时 swap 入 router 选中的 skill_text。pred 字段恒携带 `routed_skill` / `routing_failure_mode`（即使 router=None 也是 None/None） | 2026-05-07 |
| D2.4 | SKILL.md → system prompt 注入路径 | ☑ done | `PromptManager.set_inline()`（`harness/prompts/manager.py`）；`tests/unit/harness/test_prompt_manager.py::test_set_inline_overrides_template` | runner 内 `pm.set_inline("system", skill_md_text) + pm.set_inline("planner", "")` | 2026-04-30 |
| D2.5 | classification 增加 `chat_bailout` 分类（区分「未启动」vs「漏查」） | ☑ done | `scripts/run_baseline_via_claude_cli.py::_classify` + `_reconstruct_pred` 新增 `napos_cli_call_count` 字段；`tests/unit/scripts/test_run_baseline_via_cli.py`（12 tests pass）。改进方向 3 落地 | 新分类抓出 v0 实际有 46/50 case 完全没调 napos-cli（之前混在 recall_miss 16 + 假 ok 16 里）；vacuous gold + bailout marker 启发式从假 ok 救出 16 个真 chat_bailout | 2026-05-06 |

## Phase E — 基线 + DSPy MIPROv2 优化
> **2026-05-07 路线重写**：用户决策放弃自定义子步骤拆分（旧 E2-E5 的 `optimizer/programs/inventory_patrol.py` 三 Signature 路径），改用 **MIPROv2 直接寻优 SKILL.md body + frontmatter.description**，初始 program 仅以 v0.5 注入（v0 因 baseline 已确认有明显缺陷被排除）。下表为新路线的子项（E0~E5），旧 E1（baseline）与 E8（split 隔离）保留作前置条件；旧 E2 三 Signature 模块仍在 repo（`optimizer/programs/inventory_patrol.py`）作为 Phase 2 LLM finetune 资产，本 phase 不再扩展。

| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| E1 (前置) | `scripts/run_baseline.py`（全量 eval + 固化 STEP_CAP） | ☑ done (router 接入 + glm-5.1 全 55) | `scripts/run_baseline.py`（LangGraph 主路径 + `SDA_LLM__PROVIDER=modelserver` + `--skills-root` / `--no-router` flag + `_build_router_for_version` 按版本 swap inventory_patrol candidate）；产物 `artifacts/skills/inventory_patrol/by_model/{qwen3-max,glm-5.1,glm-5.1-router,glm-5.1-router-smoke}/`；`scripts/run_single_case_via_modelserver.py` 单 case smoke 配套；旧 `scripts/run_baseline_via_claude_cli.py` 旁路保留作历史 | **glm-5.1-router 全 55 case**：v0 28 ok / 24 routing_wrong_skill / 3 cli_error_unrecovered，recall=acc=0.691，routing_recall=0.564，training=0.708，F3 ❌；v0.5 52 ok / 3 cli_error_unrecovered（3 条 negreview attack 撞 mock 127，预期），recall=acc=routing_recall=1.000，training=0.975，F3 ✅。STEP_CAP=2（median_steps_v0=1×2）。**重大行为变化**：恢复 router 后 v0 description 错误首次产生可量化伤害（24 例 router 把 inventory_patrol 类查询错送给 business-data-query/merchant-helper 等），v0→v0.5 delta 终于非 trivial | 2026-05-07 |
| E0 | `DspyChatLMAdapter`（DSPy ↔ LangChain BaseChatModel 适配器） | ☑ done | `src/self_deep_agents/llm/dspy_adapter.py`（继承 `dspy.BaseLM`，OpenAI-shaped 响应包装，`tool` role NotImplementedError）；`tests/unit/llm/test_dspy_adapter.py`（7 tests pass） | DSPy `messages: list[{role, content}]` → LangChain `SystemMessage/HumanMessage/AIMessage` 映射；`forward()` 不参与工具循环（adapter 只跑纯 LLM 推理，工具循环仍在 LangGraph）；`cache=False` 默认，E3 在 `dspy.configure` 中开启 | 2026-05-07 |
| E1' | `InventoryPatrolSkillProgram`（SKILL.md-as-Program，MIPROv2 优化对象） | ☑ done | `src/self_deep_agents/optimizer/programs/inventory_patrol_skill_program.py`；`tests/unit/optimizer/programs/test_inventory_patrol_skill_program.py`（20 tests pass） | `InventoryPatrolSkillSignature` 结构契约（输入 user_query/merchant_state，输出 queried_skus/queried_inventory/alerts）；v0.5 SKILL.md body 在 import 时通过 `with_instructions()` 注入；`_split_instruction_to_description_and_body` 边界（空、单句、多段，max_chars=80）；`set_instructions()` 同步更新 `current_description`；DummyLM 端到端 smoke | 2026-05-07 |
| E2' | runner 接入 program 模式（POST-harness 组合） | ☑ done | `src/self_deep_agents/optimizer/runners/inventory_patrol_runner.py` 增加 `program` / `program_description` 可选参数 + `_router_with_overridden_description` helper；`tests/unit/optimizer/runners/test_inventory_patrol_runner.py` +4 程序模式用例（13 tests total pass） | `program is None` 路径回归 0 改动（既有 9 个测试仍跑）；`program is not None` 时跑 LangGraph 拿 trace、再跑 program 覆写 `queried_skus/queried_inventory/alerts`、harness 字段（tool_call_*/final_reply/routed_skill）保留；`dspy.configure(lm=...)` 缺失时 `RuntimeError`；`program_description` 通过 `dataclasses.replace` 克隆 router（caller's router 不变） | 2026-05-07 |
| E3 | MIPROv2 优化脚本 + Routing Hard Constraint metric | ☑ done (medium budget 联机已跑完) | `scripts/optimize_inventory_patrol.py`（`HarnessWrappedProgram` 包内层 program，`forward()` 走 `asyncio.run(asyncio.wait_for(run_case(...), timeout))`，`skill` 改为 `@property` 防 deepcopy 别名断裂；新增 `--minibatch-size` 参数自动 clamp 到 `len(valset)`，默认 9）；`src/self_deep_agents/optimizer/metrics/inventory_patrol.py::make_routing_gated_metric`；`tests/unit/optimizer/metrics/test_routing_gated_metric.py`（14 tests pass）；`tests/unit/scripts/test_optimize_inventory_patrol.py`（11 tests pass）。CLI 默认 medium budget（num_candidates=10, num_trials=20, init_temperature=1.0, gate_threshold=1.0, minibatch=True, minibatch_size=9, cache=True, seed=9）。**真跑产物**：`artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/{optimized_program.json,optimization_report.json,run.log,mipro_logs/}` | `routing_recall < 1.0` candidate 直接判 0.0（hard constraint），routing 通过则跑 `training_metric`；`test_routing_recall_not_in_training_metric` 守门测试仍 ✅；`HarnessWrappedProgram.skill` 是 read-through `@property`（MIPROv2 `named_predictors()` walk 仅命中 `inner.skill` 一个 predictor，避免 `_llm` 不可 deepcopy 时别名断裂导致的双 predictor 浪费）；MIPROv2 medium budget 跑完 25 trials，best full eval=54.44；test split (n=19) 报告 mean_recall=1.0、mean_accuracy=1.0、mean_training_score=0.978、mean_routing_recall=0.895、n_errored=0；`RuntimeError("dspy.configure")` 守门 program-mode | 2026-05-08 |
| E4 | dump compiled program → optimized SKILL.md + 全 55 case diff | ☑ done | `scripts/dump_program_to_skill.py`（`render_optimized_skill_md` 纯函数 + `dump()` IO wrapper；extractor 兼容 `inner.skill` 与 `skill` 两种 key）；`scripts/run_baseline.py` 新增 `--version v1 --v1-path` 入口；`tests/unit/scripts/test_dump_program_to_skill.py`（13 tests pass）。**真跑产物**：`artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/{optimized_skill.md,baseline_v0.5.json,baseline_v1.json,diff/diff_summary.{md,json}}` | `_REWRITABLE_FRONTMATTER_KEYS = {"description"}`（其他 v0.5 frontmatter 字节级保留）；body = MIPROv2 完整 instructions（不切段）；4 条 bootstrap demos 渲染 `## Demos` 段（informational，harness 不读）；空 instructions 直接 `ValueError`；55 case 全量 diff 显示 v0.5/v1 全部 r=a=routing_recall=1.000（point estimate 持平），v1 description 由 v0.5 的"通过 napos-cli 巡检..."重写为"你是一名专业的商家库存巡检助手..."，body 各 Step 改写为更结构化的"输出字段必须返回空值/严格小于"等显式约束 | 2026-05-08 |
| E5 | 验收 + progress 回写 + memory 沉淀 | ☑ done | progress 表已更新；`memory/project_inventory_patrol_miprov2_v1.md` 已更新 final 数字 | **真跑结论**：MIPROv2 在 v0.5 baseline 已经触顶（r=a=1.0、routing_recall=1.0）的前提下，找到的 top program 在 55 case 全量评估上点估计与 v0.5 持平（差异落在 bootstrap CI 内），但生成了 4 条 informational demos + 一份显式约束更强的 body。**未跑出 r/a 提升属预期**：合成 eval set ceiling 已抵达，需 Langfuse 真 trace + 业务 DB GT 才能真正区分 v0.5 / v1。F3 hard gate v0.5/v1 均 PASS。277 unit tests pass | 2026-05-08 |
| E5.v2 | v2 skill package 三方 baseline + hard_v2 对照 | ☑ done | `scripts/run_baseline.py` + `scripts/diff_skill.py` 接 polymorphic loader (`tasks #43/#44`)；`tests/unit/scripts/test_run_baseline.py` 8 tests pass（含 4 个 v2 wiring 测）；`SkillRouter.get_skill_text` 改走 `load_skill_text` 让 v2 dir 不再 `IsADirectoryError`；产物 `artifacts/skills/inventory_patrol/by_model/glm-5.1-v2/{syn55,hard_v2}/` + `glm-5.1-{v0.5,v1}/hard_v2/` + 两份 `diff/diff_summary.{md,json}`（321 unit tests pass，55+18 case 全跑无 runner_exception） | **三方对比要点**：① syn55 三方 r=a=1.000 持平、failure_attribution 都是 ok:52/cli_error:3，v2 training 0.967 比 v0.5/v1 (0.975) 微低 −0.008（latency 项被 ≈9KB inlined prompt 拖），ceiling 已抵达；② hard_v2 18 case：v0.5/v1 r=1.000 a=0.944 training=0.946（同分），**v2 r=0.981 a=0.944 training=0.937 partial:1**，单 case 回归 `syn_hard_dup_03`（重名 SKU recall 1.0→0.67），子文件 `references/sku-dedup.md` inline 注入噪声反而损害召回；③ v2 p90 steps 4→3（efficiency 微正）。**结论**：v2 package 化未破 ceiling，反而在 hard 场景上引入噪声；下一轮要么剪子文件、要么走 v2-MIPROv2 让优化器在 hard_v2+syn55 合训练集上重新找梯度 | 2026-05-10 |
| E5.v2.1 | v2.1 trim baseline（验证 v2 子文件噪声假设） | ☑ done | 物理 trim：`data/inventory_patrol/skill_v2/` 删 references/×3 + examples/×3 + troubleshooting/{cli-errors,output-discipline}.md，保留 SKILL.md（清理 7 处 cross-ref，inline 关键边界规则）+ troubleshooting/null-maxstock.md，2.7KB inlined（vs v2 9KB）；产物 `artifacts/skills/inventory_patrol/by_model/glm-5.1-v2.1/{syn55,hard_v2}/baseline_v2.json` + `hard_v2/diff/diff_summary.{md,json}`（v2 vs v2.1 双方对比）；`tests/unit/optimizer/test_skill_package.py` 已更新 v2.1 layout 期望（保留 `[troubleshooting/null-maxstock.md]`，禁止 `[references/`/`[examples/`/已删 troubleshooting 子文件回归） | **关键回血**：hard_v2 v2.1 r=1.000 a=0.944 training=0.945，**`syn_hard_dup_03` recall 0.667→1.000，partial:1 → 0**（与 v0.5/v1 同分），证实 v2 的 `references/sku-dedup.md` inline 是噪声源，trim 是 net win；syn55 v2.1 r=a=1.000 training=0.966 与 v2 (0.967) 几乎相同（latency 由 prompt 体积决定，trim 后仍受 inline troubleshooting 拖累）。**结论**：sub-file inline 不是 free lunch，应只保留对 boundary case 关键的最小集合（如 null-maxstock.md） | 2026-05-11 |
| E5.v3 | v3 MIPROv2 重训（合并训练集 73 case） + 五方 diff | ☑ done | `data/inventory_patrol/eval_set.combined_v3.jsonl`（73=55+18 disk concat）；`scripts/run_baseline.py` 加 `--v3-path` 与 `v3` choices（4 处 wiring + 4 个新单测，325 tests pass）；MIPROv2 medium budget on combined_v3（num_candidates=10 num_trials=20 init_temperature=1.0 minibatch_size=12 seed=9，best full=40.46）；`scripts/dump_program_to_skill.py` 输出 v3 SKILL.md 2.8KB；产物 `artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro-v3/{optimized_program.json,optimization_report.json,optimized_skill.md,run.log,mipro_logs/}` + `glm-5.1-v3/{syn55,hard_v2}/{baseline_v3.json,diff/diff_summary.{md,json}}`（五方 diff: v0.5/v1/v2/v2.1/v3） | **五方 diff 关键数字**：① syn55 — v0.5/v1/v2/v2.1 全部 r=a=1.000，**v3 反而 r=a=0.982**（n=55 95%CI [0.945, 1.000]，新增 1 例 `syn_maxstock_edge_02` recall_miss，agent 直接 0 步返回未调 napos-cli），training 0.949 vs v0.5/v1 0.975；② hard_v2 — v0.5/v1/v2.1/v3 全部 r=1.000 a=0.944 training≈0.944 完全持平（同 case 同结果），仅 v2 一家 r=0.981；③ median_steps 五方都=2、p90 v3=2（最低）。**关键反演**：v3 train/val 上 best full=40.46（高于其他 candidate）但 unseen syn55 上反吃 −1.8% recall，说明 MIPROv2 在 73-case 合并集上找到的"最优"prompt 在合成评测上是 over-fit 噪声而非真知识。**最终结论**：所有 prompt 路径（手工 v0.5/v2.1、MIPROv2 v1/v3）在合成 GT 下已彻底用尽，**Phase F 必须前置 P2 Langfuse + P3 业务 DB GT** —— 没有真分布，任何后续 skill 优化都不可能再涨数字 | 2026-05-11 |
| E8 (前置) | train/val/test 隔离 | ☑ done | `src/self_deep_agents/optimizer/datasets/inventory_patrol.py::Splits`（frozen dataclass，50/25/25 stratified by failure_modes_observed/archetype）；`tests/unit/optimizer/datasets/test_inventory_patrol_dataset.py`（11 tests pass） | `Splits.test` 仅在 `scripts/diff_skill.py` + `scripts/optimize_inventory_patrol.py::_evaluate_on_split`（report-only final eval）+ tests 中读取；optimizer/runner/metric 静态不引用 `.test` 属性 | 2026-05-07 |

## Phase F — 交付（**最终验收**）
| # | 项 | Status | Evidence | Verification | Updated |
|---|---|---|---|---|---|
| F1 | `scripts/diff_skill.py` v0/v0.5/v1 三方对比 | ☑ done (v0.5/v1 双方对比已落地；v0 仍可拉历史报告做三方) | `scripts/diff_skill.py`（已加 `routing_recall` 列）+ `artifacts/skills/inventory_patrol/by_model/glm-5.1-router/diff_summary.{md,json}`（v0/v0.5）+ `artifacts/skills/inventory_patrol/by_model/glm-5.1-mipro/diff/diff_summary.{md,json}`（v0.5/v1） | v0/v0.5 表 + 95% bootstrap CI + 失败归因 + routing_recall 列；v0→v0.5 表内 5 列全部正向（recall +0.309、accuracy +0.309、training +0.267、routing_recall +0.436）；v0.5→v1 表内 5 列全部 +0.000（合成 GT ceiling），失败归因均 52 ok / 3 cli_error_unrecovered | 2026-05-08 |
| F2 | 三方 unified diff（v0→v0.5、v0.5→v1） | ☑ done (v0→v0.5) | 同 F1 (`diff_summary.md` Unified diffs 段) | v0→v0.5 unified diff 已渲染（description 重写 + Step 5 maxStock 边界） | 2026-05-07 |
| F3 | 硬约束门槛达成（recall ≥ 0.98 + accuracy ≥ 0.98） | ⚠ split (合成 GT) | `diff_summary.md` 标注 v0 ❌ / v0.5 ✅；CLI `v0 gate=FAIL / v0.5 gate=PASS` | **router 接入后**：v0 recall=acc=0.691 ❌（24 例 routing_wrong_skill）、v0.5 recall=acc=1.000 ✅。但 GT 是合成集（违反 R4），仍不能算 Phase F 终验，需 Langfuse 真 trace + 业务 DB GT 重跑 | 2026-05-07 |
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
| R8 | 底层 claude CLI / 模型 / proxy 行为漂移导致 baseline 不可重现 | 锁 claude CLI 版本 + 固定 model id + 启用 prompt cache + 重要 baseline 跑多次取 CI；DSPy 路径前置依赖 | ⚠ 2026-05-06 已观察到 v0 在 5 天窗内 recall 0.867→0.360 大幅漂移 |
| R9 | claude 在当前漂移状态下完全忽略 driver hint（chat_bailout 主导失败） | 改进方向 1（强化 hint）已验证无效（chat_bailout 反升 28→46）。后续候选：① few-shot 示范工具调用（首条 user message 前 inject 一对 sample turn）② 显式约束 SDK 路径（`--allowed-tools` 限只 napos）③ 工程侧 openclaw runtime 直接 hardcode 第一步 ④ 等漂移恢复 | ⚠ 2026-05-06 改进 1 实测无效已记录在案 |
| R10 | 单 case probe 与 batch 全量跑结果不一致（同 cmd / 同 sys_prompt / 同 model id） | 同一 case `syn_single_req_threshold_02`：单跑 100% ok（probe×3 全 2 calls + num_turns=3）；batch 内同 case 100% chat_bailout（num_turns=1）。但用 batch runner `--case-ids` 单跑也 ok → **不是 runner 代码差异，是 batch 顺跑的累积效应**。时序分析否决了「速率限制」假设：v0.5 batch n=50 中 chat_bailout 在 idx 1~50 均匀分布（不是后段集中），且 47/50 num_turns=1 是开局即短路、不是限流后逐渐退化 | ⚠ 2026-05-06 现象已锁定，根因待查（候选：proxy session 隔离 bug / token cache 命中 / 上游 LLM 端 batch 速率自适应） |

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
