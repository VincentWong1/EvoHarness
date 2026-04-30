# OpenClaw CLI Mock — Fidelity Report (v0)

> **状态**：Phase D1.2 v0 草稿。**D1.3 硬门当前不可达**（replay 命中率为 0），仅承载 layer-1 保真度，用于解锁 D2 runner 与 metric smoke test。Layer-2 等真实 trace 到位后再补。

## 两层保真度模型

| 层 | 维度 | v0 是否对齐 | 失真后果 |
|---|---|---|---|
| **Layer 1: tool 接口形态** | agent 调用工具的方式（tool name / args schema / 命令字符串） | ✅ 已对齐 | 不对齐时 agent 行为路径与生产分叉 → 评测失真不可恢复 |
| **Layer 2: response 数据形态** | CLI 响应的字段顺序 / 包装外壳 / 类型多态 / null vs missing / 分页 / error body 格式 | ❌ 未对齐 | 影响 prompt 对响应解析的健壮性评测，但路径正确 |

## Layer 1 — 已对齐项
| 维度 | 实现 | 证据 |
|---|---|---|
| Tool name | `bash`（与 OpenCLI 假设一致，待工程同学确认） | `openclaw_cli_mock.py: as_tool()` |
| Args schema | `{command: str}` 单字段 | `_BashInput` |
| 命令识别 | `napos-cli shop-commodity groups [--json]` 与 `napos-cli shop-commodity group list --group-id <id> [--json]` | `_GROUPS_RE` / `_GROUP_LIST_RE` |
| 错误传播 | 非零 exit → `CliExecutionError(exit_code, stderr)` → LangChain `ToolMessage(error=True)` | `test_calls_log_records_failures` |
| 拒绝伪造 | unknown command → exit 127；unknown group_id → exit 404（**不返回成功的空数组**） | `test_unknown_command_refused_127`、`test_group_list_unknown_group_id_raises_404_no_fabrication` |
| 6 类 FailureMode 注入 | timeout/unauthorized/malformed/partial/stale/sku_mismatch 均可触发 | 6 个对应单测全 pass |

## Layer 2 — 已知 gap（**等真 trace 才能闭合**）
| Gap | 当前 mock 行为 | 真实 napos-cli 可能行为 | 风险 |
|---|---|---|---|
| 响应外壳 | 直接返回 `[{...}]` 数组 | 大概率 `{"code":0,"data":[...]}` 包装 | prompt 学到「直接 parse 顶层数组」，到生产解析不到 |
| 字段顺序 | dict 字面量顺序 | 服务端可能不固定 | 如 prompt 强依赖位置（不该如此但要验证） |
| 类型多态 | `stock`/`maxStock` 始终 int | 可能字符串 `"1000"` 或 `1000.0` | issue #4 maxStock 边界处理是否还能兜住 |
| null vs missing | `_format_group_list_response` 区分 `"stock" in s` vs `s["stock"] is None` | 真实 CLI 哪种更频繁未知 | 影响 maxStock 边界 case 命中率 |
| 分页 cursor | 不支持 | 大菜单可能分页 | 多 SKU 时 prompt 不会触发翻页逻辑 |
| Error body | stderr 是 JSON / 纯文本混合 | 401 可能是 HTML 错误页 | malformed_response 注入与真实 401 形态可能不同 |
| latency 形态 | 无延迟 | 真实有 wall-clock | 不影响 metric（用 tool_call_steps 代理）但影响 prompt 对超时的感知 |

## 当前 D1.3 硬门状态
| 指标 | 文档要求 | 当前值 | Gap |
|---|---|---|---|
| 失败模式覆盖率（mock 各类频率 vs 真实 trace） | 差值 ≤ 10% | **N/A**（缺 trace 频率基线） | 需 ≥80 条真实 Langfuse trace 后估计每类频率，再校准 mock 注入概率 |
| Replay 命中率 | ≥ 60% | **0%** | 当前 mock 完全是合成 dispatch，未做真实 trace 输入→响应的 key-value replay |

**结论**：D1.3 硬门**当前不可达**。文档说「不达标禁止进 D2」，但实际工程权衡：
- ✅ Layer 1 已对齐，agent 行为路径与生产一致 → D2 runner 跑出来的 `tool_call_count`、错误处理路径、循环次数都是有效信号
- ⚠️ Layer 2 失真 → metric 的绝对值不可信（recall/accuracy 的真实值可能 ±0.X）
- 因此：**v0 mock 可以解锁 D2/E 的开发链路（让 DSPy 跑起来），但 v0 产出的 v1 SKILL.md 不能进 Phase F 验收**

## 下一步（按依赖顺序）
1. 跟工程同学要：
   - openclaw harness 实际暴露给模型的 tool definitions JSON（确认 tool name 是否真是 `bash`）
   - 一份完整的 napos-cli 真实响应样本（含成功 + 至少 1 类失败），以便修正 Layer 2 envelope
   - 下次 sandbox run 把 napos-cli 子进程的 stdin/stdout/exit_code 一起 log
2. P2 凭证就位 → Langfuse 拉 ≥80 条真实 trace
3. 用真实 trace 校准 failure 频率，把 mock 升到 v1（含 replay backstore + 频率匹配的失败采样器）
4. 重跑 D1.3，正式过硬门后才能在 Phase F 报告里使用其产出
