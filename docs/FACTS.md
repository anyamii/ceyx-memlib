# Ceyx 公开版事实底稿

Ceyx 是长期个人对话助手的记忆系统。助手与前代记忆方案的私有部署已日常运行约半年。Ceyx 的写入、召回与夜跑自 2026 年 10 月底起重构，11 月接入真实对话，历史记录回填覆盖 113 天。公开版是私有版的脱敏导出。

## 架构

| 部分 | 导出版实际行为 | 导出源码 |
| --- | --- | --- |
| 召回入口 | `ceyx recall` 从 SQLite 读取当前有效修订，筛出所有节均为通用域的场景，再运行离线召回。显式开启 `--latest-linked-sections` 时按节召回并查找最新关联节。 | [cli.py:64](../src/ceyx/cli.py#L64)、[synthetic_cli.py:54](../src/ceyx/synthetic_cli.py#L54) |
| 关键词与向量粗筛 → 精排 | 首阶段使用词法排名与向量相似度排名，按 RRF 融合。公开 CLI 与离线包装默认索引正文和摘要，独立标题、cues 默认关闭。直接构造 FirstLayerBackend 保留兼容默认（标题及 cues 可索引）。Markdown 正文的 ## 标题仍可检索；未索引不构成隐私保护。候选池经筛选后进入有截止时间的精排。离线命令使用确定性的 fake 编码和精排模型。 | [snapshot_ranking.py:180](../src/ceyx/snapshot_ranking.py#L180)、[inject.py:673](../src/ceyx/inject.py#L673)、[synthetic_backend.py:54](../src/ceyx/synthetic_backend.py#L54) |
| 节证据核验 → 递送打包 | 打包先检查节是否可递送，合成来源的引文再核对节、修订、可见性、时间及原文区间。合格项可带引文，随后渲染召回块。`ceyx recall` 的临时场景没有导入消息证据。 | [delivery_pack.py:5](../src/ceyx/delivery_pack.py#L5)、[synthetic_backend.py:21](../src/ceyx/synthetic_backend.py#L21)、[evidence.py:10](../src/ceyx/evidence.py#L10)、[recall_render.py:29](../src/ceyx/recall_render.py#L29)、[cli.py:64](../src/ceyx/cli.py#L64) |
| 最新关联节与短节 | 仅生产方标记 section_complete 的完整无摘要短节可用正文递送一次。最新关联节查询默认关闭，由可信调用方提供数据库、owner 与业务日期上界，使用当前修订而非历史快照（修订及挂接时刻不作为截止条件）。先选最新有效节再做隐私校验，隐私节不回退。排序为业务日期降序、节 ordinal 降序、挂接创建时间降序、节 ID 升序（跨日印象也先比较 ordinal）。附件正文去首尾空白后 1–199 字优先于摘要，否则用摘要。最多两条且与最终主命中去重，Relay 二次检查，预算不足优先舍弃最新附件。父标题的二次校验只在同一进程内有效；附件跨进程序列化后，调用方须自行携带父标题再做隐私校验。 | [attached_cards.py](../src/ceyx/integrations/attached_cards.py)、[delivery_pack.py](../src/ceyx/delivery_pack.py)、[relay.py](../src/ceyx/integrations/relay.py)、[recall_render.py](../src/ceyx/recall_render.py) |
| 写入 | SQLite 修订库存储场景、节、证据和审计记录。stdio MCP 提供写、编辑、读、列表、状态变更、绑定证据、链接与跳过线索卡、设置导语摘要（`ceyx_set_lead_summary`）和设置节域（`ceyx_set_section_domain`），共 10 个工具。独立入口默认拒绝未经配置来源的消息证据。 | [write/store.py:85](../src/ceyx/write/store.py#L85)、[write/schema.sql:1](../src/ceyx/write/schema.sql#L1)、[write/mcp_tools.py:59](../src/ceyx/write/mcp_tools.py#L59)、[write/mcp_tools.py:327](../src/ceyx/write/mcp_tools.py#L327) |
| 夜跑调度 | `ceyx nightly` 读取 JSON 作业清单，可打印计划或按名执行一项，处理进程锁、运行时限和收尾步骤。无配置时清单为空。私有侧合成验收覆盖入库、绑证据、查漏、判卷和夜报，导出版附带历史的 2 场景、4 题合成样例。 | [nightly.py:76](../src/ceyx/nightly.py#L76)、[nightly.py:108](../src/ceyx/nightly.py#L108)、[settings.py:9](../src/ceyx/settings.py#L9)、[合成夜报](../fixtures/nightly/nightly.md) |
| 夜跑文本接口 | `TextModel.generate` 统一接收提示、模型名、超时和可选 schema，返回文本、用量及错误。私有夜跑使用的三个适配方式是 Codex CLI、兼容 Chat Completions 的 HTTP 和按提示摘要查表的确定性回放。导出版含后两者。作业的 token 预算守卫在模型接口外，调度器另管墙钟时限。 | [text_model.py:19](../src/ceyx/text_model.py#L19)、[text_model.py:36](../src/ceyx/text_model.py#L36)、[openai_http.py:69](../src/ceyx/openai_http.py#L69)、[nightly.py:33](../src/ceyx/nightly.py#L33)、`REPORT-P320-nightly-step03-http-adapter-20261214.md:7–10`、`REPORT-P186-ceyx-nightly-hard-caps-20261203.md:13,19` |
| 隐私策略插件 | 默认策略 fail-closed，候选池与递送拒绝放行。合成命令显式装入通用场景策略；敏感内容封存相关的私人策略插件与配置留在私有部署。 | [delivery_policy.py:23](../src/ceyx/delivery_policy.py#L23)、[delivery_policy.py:90](../src/ceyx/delivery_policy.py#L90)、[delivery_pack.py:5](../src/ceyx/delivery_pack.py#L5)、[synthetic_cli.py:28](../src/ceyx/synthetic_cli.py#L28) |

## 命令与实测输出

在干净虚拟环境安装公开版 wheel 后执行。以下示例使用合成数据与确定性 fake 后端。可在空目录运行。

```sh
ceyx-demo --require-vector
```

```text
[Ceyx Recall]
- 2030-05-01 · The observatory telescope was calibrated in the west dome.
[/Ceyx Recall]
```

```sh
ceyx-exam
ceyx-exam --embedder fake
```

两次各 13/13（原四题 4/4，新增负例 9/9），JSON 一致。默认已经使用 fake。首题输出片段：

```json
{
    "id": "positive",
    "first": true,
    "final": true,
    "delivered_without_answer": false,
    "passed": true
}
```

```sh
ceyx-mcp --help
```

```text
usage: ceyx-mcp [-h] --database DATABASE --owner OWNER --cards CARDS

Serve Ceyx write tools over stdio.
```

MCP 客户端可以用 `ceyx-mcp --database mcp.db --owner synthetic --cards .` 启动 stdio 服务。实测列出工具并调用 `ceyx_write_scene` 和 `ceyx_read`，客户端输出：

```text
MCP stdio write/read passed
```

```sh
cat > scenes.jsonl <<'JSON'
{"id":"observatory","day":"2030-05-01","title":"Observatory log","body":"The observatory telescope was calibrated in the west dome.","cues":["telescope"]}
JSON
ceyx --database example.db --owner synthetic ingest scenes.jsonl
ceyx --database example.db --owner synthetic recall 'Where was the observatory telescope calibrated?' --at 2030-05-05T12:00:00+00:00
```

```text
[Ceyx Recall]
- 2030-05-01 · The observatory telescope was calibrated in the west dome.
[/Ceyx Recall]
```

```sh
ceyx nightly --plan
```

```json
{
  "jobs": {}
}
```

```sh
cat > nightly.json <<'JSON'
{"jobs":{"synthetic-exam":{"cwd":".","timeout_seconds":30,"steps":[{"argv":["ceyx-exam","--embedder","fake"]}]}}}
JSON
ceyx nightly --plan --config nightly.json
ceyx nightly synthetic-exam --config nightly.json
```

配置后的计划输出开头：

```text
{
  "jobs": {
    "synthetic-exam": {
      "cwd": ".",
      "timeout_seconds": 30,
```

作业退出码为 0，实际输出与 `ceyx-exam --embedder fake` 一致，短句负例片段：

```json
{
    "id": "short-negative",
    "first": false,
    "final": false,
    "delivered_without_answer": false,
    "passed": true
}
```

## 可公开引用的数字

私有测量的样本与口径见 [BENCHMARK.md](BENCHMARK.md)，夜跑预算和故障记录见 [OPERATIONS.md](OPERATIONS.md)。下表的报告名与行号用于定位内部档案。

| 口径 | 数字 | 档案出处 |
| --- | --- | --- |
| 私有冻结卷检索消融 | 仅关键词前五 21/76，融合前五 33/76。混合组加重排后，最终包命中 27/76 → 24/76，P50 273 → 1252 ms，P95 1359 → 3070 ms。 | `REPORT-P185-ceyx-retrieval-ablation-20261203.md:15,25,30` |
| 私有线上召回 | 841 个有记录轮次，P50 1.65 s，P95 5.00 s，192/841 超时（22.8%）。 | `REPORT-P181-ceyx-latency-cost-cooldown-20261203.md:7,20`、`REPORT-P195b-ceyx-readme-cost-benchmark-20261204.md:19` |
| 私有合并评分 | 计入线卡后全卷 27/76 → 29/76，隐式题维持 4/16，开发者手判抽检可比的 9 题一致。 | `REPORT-P195b-ceyx-readme-cost-benchmark-20261204.md:20` |
| 私有判卷校准 | 与开发者手判一致的数量由 26/40 增至 37/40。 | `REPORT-P195b-ceyx-readme-cost-benchmark-20261204.md:21` |
| 私有扩充卷回归 | 隐式合并命中 4/25 → 7/25，非隐式 23/60 → 23/60。 | `REPORT-P207c-ceyx-implicit-fixes-regressions-20261208.md:25,27` |
| 私有夜间模型用量与费用 | 旧方案一晚完整记账 43.7 万 token，另一失败夜已记账超过 1454 万。绑原话连续实测每晚 6.5 万–11.4 万 token，计入查漏与判卷估算上界后，常规一晚约 6.5 万–18.7 万 token，约合 0.05–0.19 美元，属 API 等价估算。 | `REPORT-P195b-ceyx-readme-cost-benchmark-20261204.md:14–15` |
| 公开版 | 合成卷默认和显式 fake 各 13/13，包括 2 道中英文正例与 11 道负例，公开版测试 209 项。 | 公开版 wheel 与 pytest 实测 |

## 公开版怎么来的

从固定的私有源码提交按白名单导出，加上覆盖层里的文档、打包资料和合成数据。导出器做敏感扫描，对两次独立落盘的路径、模式和内容计算摘要并核对一致。本批连续 10 字原文重合检查的状态、行数和裁决见 [EXPORT_MANIFEST.json](../EXPORT_MANIFEST.json) 的 `original_text_overlap`。

## 与私有部署的差异

- 离线命令把召回模型替换为确定性 fake，实际检索效果会比私有模型差，合成分数只验证流程。
- 私有 relay 注入接线留在私有部署。公开版保留通用递送和渲染辅助代码，由 CLI 或 MCP 提供应用侧入口。
- 私人策略插件、策略配置和真实数据留在私有部署。夜跑真实作业及调度配置也留在私有部署。

顶层 `Store`、`Recall`、`Options`、`Gate` 和 `KeytermGate` 供原型及其兼容测试使用。P62 CLI 经 `SnapshotBackend` 与 `DeliveryPolicy` 处理召回。
