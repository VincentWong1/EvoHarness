> 📘 **配套阅读**：项目设计与解读文档 → [`docs/guidance.html`](docs/guidance.html)（在浏览器打开，含架构图 + 流程图 + 接口说明 + 故障排查）

# 训练日志获取

> 走[opencli](https://github.com/jackwener/opencli)创建新的adaptor: Write new adapters end-to-end with opencli browser + the opencli-adapter-author skill, which guides from first recon through field decoding, code, and opencli browser verify.

## 步骤
1. 本地安装OpenCLI：
```shell
npm install -g @jackwener/opencli
```
2. 本地安装浏览器桥接扩展程序：
    - Download the latest opencli-extension-v{version}.zip from the GitHub Releases page.
    - Unzip it, open chrome://extensions, and enable Developer mode.c. 
    - Click Load unpacked and select the unzipped folder.
3. 验证安装成功：
```shell
opencli doctor
```
4. for human 执行操作：
```shell
opencli list
opencli hackernews top --limit 5
opencli bilibili hot --limit 5
```

5. **for agent** 执行操作
- 安装 skill

 ```shell
 npx skills add jackwener/opencli

 # or install only what you need:
npx skills add jackwener/opencli --skill opencli-adapter-author
npx skills add jackwener/opencli --skill opencli-autofix
npx skills add jackwener/opencli --skill opencli-browser
npx skills add jackwener/opencli --skill opencli-usage
npx skills add jackwener/opencli --skill smart-search
 ```

- 如何使用
```markdonw
The agent handles all the opencli browser commands internally — you just describe what you want done in natural language.
```

## 数据结果存储信息

|数据说明|存储地址|
|:--|:--|
|skill v0|/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md|
|skill v0.5|data/inventory_patrol/skill_v0.5.md|
|raw testset|`data/inventory_patrol/eval_set.synthetic.jsonl`|
|skill.v0 50 case result|`artifacts/skills/inventory_patrol/baseline_v0.json`|
|skill.v0.5 50 case result|`artifacts/skills/inventory_patrol/baseline_v0.5.json`|

---

# Skill Self-Improve Pipeline — 操作指引

本节描述如何从线上 OpenCLaw 拉取新 skill 和对应的 raw trajectory samples，完成端到端的 self-improve 全流程（MIPROv2 优化 → 基线对比 → 失败模式聚类 → 可视化验证报告）。

## 总体流程

```
[1] 准备 skill 包 & 样本集
    ↓
[2] 样本集规范化（JSONL + adapter 契约）
    ↓
[3] 如果新 skill，实现 SkillAdapter Protocol
    ↓
[4] 烟雾测试（wiring 验证，无 MIPRO）
    ↓
[5] 完整 self-improve 运行（MIPROv2 + 验证链路）
    ↓
[6] 解读产物 & 交付决策
```

### 前置条件

- Python 3.10+，已安装依赖：`pip install -e .`
- 已配置 LLM provider（modelserver 或其他）；详见下面 [Step 5] 环境变量配置
- 已了解 SkillAdapter Protocol；参考 `docs/HOW_TO_ADD_A_SKILL_ADAPTER.md`

---

## Step 1：准备 Skill 包 & 样本集

### 1a. 从 OpenCLaw 拉取 Skill 包

从线上 OpenCLaw 仓库复制目标 skill：

```bash
# 示例：从 openclaw_merchant_assistant 获取 skill 包
# 源路径：/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/<skill_name>/

# 方式 1：复制到本地数据目录（推荐新 skill）
mkdir -p data/<skill_name>
cp -r /Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/<skill_name>/* data/<skill_name>/

# 方式 2：直接使用源路径（如果不需要本地修改）
# 后续 --skill-pkg 指向源仓库即可
```

**Skill 包目录结构约定**：
```
data/<skill_name>/
  ├─ skill.md 或 SKILL.md    # 核心 skill 定义（frontmatter + 指令 + demos）
  ├─ schema.json              # 可选：输入/输出 schema
  └─ ...                       # 其他支撑文件
```

### 1b. 准备 Raw Trajectory 样本集

从线上采集的原始 trace 需要转换为 JSONL 格式，**仅包含** adapter 的 `extract_inputs()` 和 `extract_gold()` 所需的字段。

**JSONL 行结构**（最小形式）：
```json
{
  "case_id": "<archetype-prefix>_<archetype>_<NN>",
  "context": { "...": "whatever extract_inputs() reads from case['context']" },
  "expected_skill": "<skill_name>",
  "expected_*": "whatever extract_gold() reads"
}
```

`case_id` 命名约定 `<prefix>_<archetype>_<NN>` —— 合成种子用 `syn_*`，真 trace 转换出来用 `real_*`，扩展派生用原种子的 `<seed_id>__exp{idx:04d}`。框架按下划线切分提取 archetype，所以 archetype 名本身不能再含下划线。

**示例**（inventory_patrol）：
```json
{"case_id": "syn_threshold_01", "context": {"user_query": "库存查询", "merchant_state": {"size": 100, "threshold": 0.8}}, "expected_skill": "inventory_patrol", "expected_must_have_skus": ["SKU_A"], "expected_inventory": {"SKU_A": 50}}
{"case_id": "syn_stock_edge_01", "context": {"user_query": "最后一件", "merchant_state": {"size": 200, "maxStock": 1}}, "expected_skill": "inventory_patrol", "expected_must_have_skus": ["SKU_B"], "expected_inventory": {"SKU_B": 1}}
```

样本集保存路径约定：`data/<skill_name>/eval_set.<variant>.jsonl`（如 `eval_set.synthetic.jsonl`、`eval_set.from_trace.jsonl`）。

### 1c. 从 OpenCLaw raw trajectory log 一键 ingest 成 JSONL 样本集

线上拿到的 openclaw trajectory log 是 JSON-Lines 格式（每行 `{"0": "<message>", "_meta": {...}, "time": "..."}`，参见 `data/traces/openclaw-2026-04-30.log`），由 webhook → routing → dispatching → reply 多条事件组成一个会话。`scripts/ingest_openclaw_trace.py` 把它直接转换为 1b 的 JSONL 样本集格式（**含 user_query 与 provenance**，但 `merchant_state` / `expected_*` 字段是占位符，需后续 GT 标注）：

```bash
.venv/bin/python scripts/ingest_openclaw_trace.py \
    --input data/traces/openclaw-2026-04-30.log \
    --output data/inventory_patrol/eval_set.from_trace.jsonl \
    --skill-name inventory_patrol \
    --skill-keywords 巡检 必选品 \
    --archetype-prefix real
```

**关键参数**：
- `--skill-keywords` —— 用户问句中只要包含任一关键词就算"该 skill 命中"。空列表表示不过滤（除控制命令 `/...` 外全部接受）
- `--include-failures` —— 默认丢弃 `chars=0` 的空回复 case；加此 flag 会保留它们（标为 `empty_reply` archetype）。空回复多半是上游超时/沉默失败，作为 GT 价值不高但有助于 failure mode 覆盖
- `--archetype-prefix` —— `case_id` 前缀（建议与合成集 `syn_*` 区分，用 `real_*`）
- `--start-index` —— 序号起点（多次 ingest 合并时避免冲突）

**输出每行新增 `_ingestion_provenance`** 字段：包含 source_log、session_message_sid、ts_start/end、latency_ms、raw_reply、`needs_gt_annotation: true`。GT 标注完成后建议清掉此字段（或保留作为审计）。

**重要边界**（Phase 2 才会自动化补齐）：
- **`context.merchant_state` 是 `null`**：openclaw log 不含商家状态，需 join 业务 DB 才能填。在 inventory_patrol 这类需要 mock 商家状态的 skill 中，未填 `merchant_state` 的 case **无法**被 harness 真跑评估
- **`expected_must_have_skus` / `expected_inventory` 是 `[]` / `{}`**：log 只有最终回复，没有 tool call trace，所以 ground-truth 必须人工标注或脚本从业务库回查
- **未做 PII 脱敏**：原始 log 可能含 sessionKey / 用户输入等敏感信息。生产场景需先跑脱敏 pipeline 再持久化 ingest 结果

ingest 完成后的典型工作流：
1. 跑 ingest，得到 `eval_set.from_trace.jsonl`（每行 `needs_gt_annotation=true`）
2. 人工或脚本补齐 `merchant_state` / `expected_*` 字段（参考 `_ingestion_provenance.raw_reply` 反推 GT）
3. 删除（或保留）`_ingestion_provenance` 字段
4. 把补全后的 JSONL 喂给 `scripts/optimize_skill.py --samples ...`

---

## Step 2：样本集验证 & 稀疏扩展（可选）

如果样本集行数少于 20（sparse），框架可自动生成合成变体扩展到 50，**仅扰动 payload 维度**（不生成新 failure mode）。

### 检查样本集行数

```bash
wc -l data/<skill_name>/eval_set.*.jsonl
# 输出示例：55 data/inventory_patrol/eval_set.synthetic.jsonl
```

### 手工扩展（可选测试）

```bash
.venv/bin/python scripts/expand_samples.py \
    --skill-name <skill_name> \
    --seed-cases data/<skill_name>/eval_set.sparse.jsonl \
    --output /tmp/<skill_name>_expanded.jsonl \
    --n 50 \
    --seed 42
```

扩展后的 JSONL 会在每行新增 `_expansion_provenance` 字段，记录哪些 payload 维度被扰动。**新生成的 case_id** 格式为 `<seed_case_id>__exp{idx:04d}`（如 `syn_threshold_01__exp0042`）。

---

## Step 3：实现 SkillAdapter（新 Skill 时）

如果接入的是**全新 skill**（非 inventory_patrol），需实现 `SkillAdapter` Protocol。

### 快速检查清单

- [ ] Skill 包路径确认
- [ ] 样本集 JSONL 验证通过（每行有 `case_id`、`context`、预期字段）
- [ ] 已读 `docs/HOW_TO_ADD_A_SKILL_ADAPTER.md`
- [ ] 在 `src/self_deep_agents/adapters/<skill_name>/` 下创建 6 个文件：
  - `__init__.py` — 导出 adapter 类
  - `adapter.py` — 实现 11-method Protocol
  - `metric.py` — 定义 recall & accuracy 指标
  - `runner.py` — harness mock factory + extract_pred 实现
  - `dataset.py` — archetype / stratum_key / case→Example 映射
  - `program.py` — dspy.Signature 定义
  - `expansion_dims.py` — payload 扰动维度声明
- [ ] 在 `src/self_deep_agents/adapters/__init__.py` 的 `ADAPTER_REGISTRY` 中注册

### 参考实现

复制 inventory_patrol adapter 作为模板：

```bash
cp -r src/self_deep_agents/adapters/inventory_patrol src/self_deep_agents/adapters/<skill_name>
```

然后替换所有 `inventory_patrol` / `InventoryPatrol` 为新 skill 名；实现 11 个方法的域逻辑。

---

## Step 4：冒烟测试（Wiring 验证）

运行无 MIPRO 和无基线对比的轻量验证，快速确认 adapter wiring 正确：

```bash
.venv/bin/python scripts/optimize_skill.py \
    --skill-name <skill_name> \
    --skill-pkg data/<skill_name>/skill.md \
    --samples data/<skill_name>/eval_set.synthetic.jsonl \
    --artifact-dir /tmp/<skill_name>_smoke/ \
    --no-mipro \
    --skip-baseline-diff
```

**期待输出**：
- `optimization_report.json`（轻量，仅含 50/25/25 split 统计）
- `provenance.json`（含 git_sha、skill_pkg_input_hash、samples_input_hash）

如果此步失败，检查：
1. Adapter 是否注册：`get_adapter("<skill_name>")` 能否找到
2. `extract_inputs()` / `extract_gold()` 是否返回正确字段
3. JSONL 行格式是否匹配预期字段集

**进阶烟雾测试**（跳过 MIPRO 但跑完整链路）：

```bash
.venv/bin/python scripts/optimize_skill.py \
    --skill-name <skill_name> \
    --skill-pkg data/<skill_name>/skill.md \
    --samples data/<skill_name>/eval_set.synthetic.jsonl \
    --artifact-dir /tmp/<skill_name>_smoke_full/ \
    --no-mipro
    # 不加 --skip-baseline-diff，让 baseline + diff + render 跑完
```

预期产物额外包含：
- `baseline_v0.5.json`（输入 skill 的基线评估）
- `diff_summary.{md,json}`
- `verification_report.html`
- `failure_taxonomy.json`

---

## Step 5：完整 Self-Improve 运行

### 环境变量配置

使用 modelserver LLM provider（需 VPN 接通 vipserver_pre）：

```bash
export SDA_LLM__PROVIDER=modelserver
export SDA_LLM__MODEL=aliyun_glm-5.1      # 或其他可用模型
export SDA_LLM__CONFIG_PATH=/path/to/modelserver.ini
export SDA_LLM__LOCAL=true                # 开发机必须开启
```

**获取 modelserver.ini**：见 `/Users/wigi/PycharmProjects/ebm_data_augment/config/modelserver.ini`（需 VPN）。

### 主命令

```bash
.venv/bin/python scripts/optimize_skill.py \
    --skill-name <skill_name> \
    --skill-pkg data/<skill_name>/skill.md \
    --samples data/<skill_name>/eval_set.synthetic.jsonl \
    --artifact-dir artifacts/optimized_skills/<skill_name>/v_trial1/ \
    --num-candidates 10 \
    --num-trials 20 \
    --baseline-version v0.5
```

**关键参数解释**：
- `--num-candidates N`：每轮 MIPROv2 候选程序数（典型 5-15）
- `--num-trials M`：每候选的尝试轮数（典型 10-30；样本少时自动下调）
- `--baseline-version v0.5`：输入 skill 版本号标签（影响输出文件名和 provenance）

### 稀疏样本自动扩展

如果样本 < 20 行，自动触发扩展：

```bash
.venv/bin/python scripts/optimize_skill.py \
    --skill-name <skill_name> \
    --skill-pkg data/<skill_name>/skill.md \
    --samples data/<skill_name>/eval_set.sparse.jsonl \
    --artifact-dir artifacts/optimized_skills/<skill_name>/v_trial1/ \
    --expand-threshold 20 \
    --expand-target 50 \
    --num-candidates 10 \
    --num-trials 20
```

日志会打印 `"samples count 5 < threshold 20, invoking expand_samples.py to reach 50"`。扩展后的样本临时保存在 artifact dir，用于 MIPROv2 训练。

### 长时间运行管理

完整运行通常 10-30 分钟（取决于 budget + 并发 LLM 调用）。建议后台运行：

```bash
nohup bash -c '
export SDA_LLM__PROVIDER=modelserver SDA_LLM__MODEL=aliyun_glm-5.1 SDA_LLM__CONFIG_PATH=... SDA_LLM__LOCAL=true
.venv/bin/python scripts/optimize_skill.py ... > /tmp/optimize.log 2>&1
' &

# 监测进度
tail -f /tmp/optimize.log
```

---

## Step 6：解读产物

### 产物清单

成功运行在 artifact dir 产生 9 个文件：

| 文件 | 用途 | 何时查看 |
|:--|:--|:--|
| `optimization_report.json` | MIPROv2 运行统计（候选数、评估 case 数、wall-clock 时间） | 快速验证 MIPROv2 是否跑通 |
| `optimized_skill.md` | 优化后的 skill frontmatter + 指令 + demos | 作为输出交付物 |
| `optimized_program.json` | 已编译 DSPy program 的 JSON 序列化 | 技术调试（不需要看） |
| `baseline_v0.5.json` | 输入 skill 在 55 样本上的评估详情（per-case 预测、指标、failure mode） | baseline 数字对标 |
| `baseline_optimized.json` | 优化后 skill 在同 55 样本上的评估详情 | 对标优化效果 |
| `diff_summary.md` | 人可读的基线 vs 优化对比（F1 change、failure clustering） | 快速决策 |
| `diff_summary.json` | 上述数据的 JSON 格式（含 bootstrap CI） | 完整统计分析 |
| `failure_taxonomy.json` | 按 (classification, archetype) 二维聚类的失败 case 树 | 找出重现率高的 bug |
| `verification_report.html` | 图表化验证报告（TL;DR、headline KPI、failure 分布、case study） | **主决策文件** — 打开浏览器查看 |
| `provenance.json` | 运行元数据（git_sha、input/output 哈希、mipro 配置、all artifact paths） | 复现性和审计 |

### 关键指标位置

**数字对标** — 打开 `baseline_v0.5.json` 和 `baseline_optimized.json`，搜索：
```json
{
  "summary": {
    "recall": 0.98,
    "accuracy": 0.96,
    "steps_score": 0.85,
    "latency_score": 0.92,
    "efficiency": 0.88,
    ...
  }
}
```

**failure 聚类** — 打开 `failure_taxonomy.json`，查看：
```json
{
  "clusters": [
    {
      "classification": "routing_wrong_skill",
      "archetype": "edge_case_01",
      "count": 3,
      "cross_version_consistent": true,
      "cases": ["syn_edge_case_01", ...]
    }
  ]
}
```

`cross_version_consistent: true` 表示该失败模式在 baseline 和 optimized 版本中都出现，表明问题稳定存在（可能需要数据扩展或新 failure mode archetype）。

**可视化汇总** — **最重要**：用浏览器打开 `verification_report.html`。内容包括：
- **TL;DR** — 一句话总结（通过/失败，关键数字）
- **Headline KPI** — recall / accuracy / steps / latency 四象限对比
- **CI bars** — bootstrap 置信区间
- **Failure attribution** — top-N failure mode 及其频率
- **Case studies** — 精选 baseline vs optimized 的对比 case
- **Lessons** — 通常由用户补充的分析洞察
- **Future work** — Phase 2 改进方向

---

## Step 7：交付决策

### Hard Gate 检查

定义 Phase 1 可交付的充要条件（默认）：
```
recall >= 0.98 AND accuracy >= 0.98
```

打开 `verification_report.html` 的 Headline KPI 段落，检查数字是否绿色（pass）。

### 策略决策树

```
failure_taxonomy.json 有多个 cross_version_consistent 的 cluster
  │
  ├─ YES（如 inventory_patrol 的 threshold + edge_case）
  │   → 这些失败模式是稳定的系统性问题，需要新 archetype / 更多数据来覆盖
  │   → 决策：接受当前 optimized SKILL.md 作为 v1，计划 Phase 2 引入真 trace
  │
  └─ NO（失败模式零散，难以聚类）
      → 样本集可能太小或 archetypeSchema 不合理
      → 决策：扩展样本集到 100+，重跑
```

### 交付

如果通过 hard gate：

```bash
# 1. 复制优化后 skill 回线上仓库
cp artifacts/optimized_skills/<skill_name>/v_trial1/optimized_skill.md \
   /Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/<skill_name>/skill_v1.md

# 2. 附带 verification 报告和 provenance
cp artifacts/optimized_skills/<skill_name>/v_trial1/verification_report.html \
   /Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/<skill_name>/verification_v1.html

cp artifacts/optimized_skills/<skill_name>/v_trial1/provenance.json \
   /Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/<skill_name>/provenance_v1.json

# 3. 提交到 openclaw 仓库
cd /Users/wigi/PycharmProjects/openclaw_merchant_assistant
git add skills/<skill_name>/skill_v1.md ...
git commit -m "skill_optimizer: <skill_name> v1 self-improve via MIPROv2 (recall=X, accuracy=Y)"
git push
```

---

## 常见问题 & 故障排除

### Q1: 烟雾测试时 adapter 找不到

**症状**：`KeyError: '<skill_name>' not in ADAPTER_REGISTRY`

**解决**：
1. 检查 `src/self_deep_agents/adapters/__init__.py` 是否注册：`"<skill_name>": <YourAdapter>()`
2. 检查 adapter 类是否继承 `SkillAdapter` Protocol 的所有 11 方法
3. 重新 import：`python -c "from self_deep_agents.adapters import get_adapter; print(get_adapter('<skill_name>'))"` 应无错

### Q2: 样本集转换后 extract_inputs 找不到字段

**症状**：`KeyError: 'user_query'` 或类似

**解决**：
1. 检查 JSONL 每行是否有 `context` 字段（假设 `extract_inputs` 从 `case['context']` 读）
2. 检查 adapter 的 `extract_inputs(case)` 实现是否与 JSONL 格式匹配
3. 手工验证：`python -c "import json; row = json.loads(open('data/<skill_name>/eval_set.jsonl').readline()); print(row['context'].keys())"`

### Q3: MIPROv2 耗时过长

**症状**：30+ 分钟仍未完成，或内存爆升

**解决**：
1. 减少 budget：`--num-candidates 5 --num-trials 10`（instead of 10/20）
2. 检查是否陷入某个 LLM 调用超时：看日志中 `scored=N/M` 是否远小于样本数，表示网络问题
3. 检查 `--minibatch-size`：默认自动下调到 valset 大小，如手工过高会内存溢出

### Q4: Verification HTML 打开后图表空白

**症状**：`verification_report.html` 文件存在但 KPI bars 不显示

**解决**：
1. 检查 `diff_summary.json` 是否存在且非空
2. 检查浏览器控制台（F12）是否有 JS 错误
3. 手工验证 JSON：`python -c "import json; print(json.load(open('artifacts/.../diff_summary.json')))"`

### Q5: 样本自动扩展失败

**症状**：`"samples count 5 < threshold 20, ... expand_samples.py failed with rc=1"`

**解决**：
1. 检查 adapter 的 `expansion_dimensions()` 是否返回非空列表
2. 检查样本的 case_id 是否遵循 `syn_<archetype>_<NN>` 约定（扩展器通过 `archetype()` 按 archetype bucket 均衡采样）
3. 手工测试扩展：`python scripts/expand_samples.py --skill-name <skill> --seed-cases ... --output /tmp/test_expanded.jsonl --n 10`

---

## Phase 2 规划（当前不支持）

以下功能在 Phase 2 实现，当前工作流仍需手工处理：

1. **Langfuse trace ingestion** — 自动从 Langfuse 导出 trace（当前需手工导出 openclaw raw log 后用 `scripts/ingest_openclaw_trace.py` 转换；Step 1c）
2. **业务 DB GT join + PII 脱敏** — `ingest_openclaw_trace.py` 把 GT 字段标为占位符，仍需手工/脚本补齐 `merchant_state` 与 `expected_*`，并在持久化前脱敏
3. **Layer-2 mock fidelity** — 当前 mock 实现（如 OpenClawCliMock）仅模拟 layer-1；layer-2 真实数据库交互需集成
4. **F3 gate 解耦真 trace replay** — 当前 hard gate 基于合成样本；Phase 2 引入真 trace 重放以验证 gate 准确性
5. **新 archetype 自动生成** — 当前 `expand_samples.py` 仅扰动已有 archetype 的 payload；新 failure mode 必须来自真 trace，不合成

---

## 总结

本指引覆盖了从线上 skill + raw trace → self-improve 优化 → 交付决策的完整流程。核心三步：

1. **准备** — skill 包 + JSONL 样本集（或稀疏 + 自动扩展）
2. **优化** — `scripts/optimize_skill.py`（MIPROv2 + 验证链路）
3. **决策** — 打开 `verification_report.html`，检查 hard gate，交付或迭代

具体细节请参考 `docs/HOW_TO_ADD_A_SKILL_ADAPTER.md`（新 skill adapter 实现）和各脚本的 `--help`。