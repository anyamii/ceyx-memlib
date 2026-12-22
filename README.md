# Ceyx

一个长期个人对话助手的记忆系统：把每天的对话整理成可以检索的记录，在下一次对话需要的时候递回去，不需要的时候闭嘴。

助手与前代记忆方案的私有部署已日常运行约半年。Ceyx 的写入、召回与夜跑自 2026 年 10 月底起重构，11 月接入真实对话，历史记录回填覆盖 113 天。公开版是私有版的**脱敏导出**，保留共用代码，省去私人策略、真实数据与部署接线。

![Ceyx 总览](docs/architecture/overview.svg)

完整架构见 [docs/architecture/architecture-map.svg](docs/architecture/architecture-map.svg)。

---

## 它要解决的问题

长期对话助手会“忘”。用户三周前说过的事，今天再提，助手接不上；或者反过来，用户只是随口一句，助手却把不相干的旧事翻出来，答偏了。

所以 Ceyx 有一条最先定下的原则：**先学会不说话。**没有足够把握的时候，宁可什么都不递。递错一条，比漏掉一条更伤。

围绕这条原则，系统分成三条线：白天写，对话前召回，夜里整理。

## 三条线

### 1. 写：把一天写成“日印象”

对话里，助手可以通过 MCP 工具把一天写成一篇日印象：按事情分节，可为每节写一行摘要。每一节可以绑定到原话（证据），也可以挂到一张长期的“线索卡”上，比如“实习”“某个爱好”。所有改动都存成修订，旧版本不丢，改标题、改正文时，绑好的证据和线索卡会按规则跟着进新修订。

![写入与治理](docs/architecture/write.svg)

代码：`src/ceyx/write/`（修订存储和 MCP 工具）。

### 2. 召回：每轮对话前决定递不递

用户每说一句，召回按这个顺序走：

1. **粗筛**：关键词排名和向量相似度排名，用 RRF 融合。公开 CLI 和离线包装默认索引日印象正文和摘要，独立标题与 cues 默认不进入关键词索引。直接构造底层 FirstLayerBackend 仍保留兼容默认，可索引这些字段。Markdown 正文里的 ## 标题仍可检索。未进入索引不构成隐私保护。关键词一个都没对上时，向量那一路照样会跑，但低于相似度下限的候选直接丢掉。
2. **精排**：交叉编码器重新打分，有截止时间；超时就退回粗筛结果，但退回的路上也要过门槛。
3. **核验**：要递的那一节必须可见、修订对得上；要带原话的，原话的时间、位置都得核对过。
4. **隐私策略**：策略是插件。**没配置的时候一律拒绝**，不是放行。
5. **递送**：渲染成一小块文字，交给对话程序。

![召回](docs/architecture/recall.svg)

细节见 [召回全链路](docs/architecture/recall-detail.svg)。

代码：`src/ceyx/inject.py`、`src/ceyx/snapshot_ranking.py`、`src/ceyx/delivery_pack.py`、`src/ceyx/delivery_policy.py`、`src/ceyx/evidence.py`。

### 3. 夜里整理：为什么不在白天做

夜跑包括入库、给日印象绑原话、挂线索卡、查漏、判卷和出夜报。绑原话、挂卡、查漏、判卷等作业会调用大模型。

它们放在夜里单独跑，是一个取舍：**整理和对话抢的是同一份资源。**放在白天、放在对话里做，就会吃掉对话的时间和额度。挪到夜里，第二天早上直接用结果，对话那条链路只用来对话。

夜里没人看着，所以有几条护栏：

- 每个作业有自己的 token 预算，**调用模型之前**先检查，超了就停，并且留下“因预算停下”的标记，而不是假装完成。
- 每个作业有墙钟时限，被杀掉也不会留下半截结果。
- 早上出一份夜报，哪个作业跑了、花了多少、在哪里停下，一眼能看出来。

![夜跑](docs/architecture/nightly.svg)

细节见 [夜跑作业依赖图](docs/architecture/nightly-detail.svg)。

大模型调用统一走一个接口（给提示，拿回文字和用量），预算守卫放在接口外面，所以换模型不用动预算逻辑。导出版带两种实现：兼容 Chat Completions 的 HTTP，和一个按提示摘要查表的确定性回放（测试用）。

代码：`src/ceyx/nightly.py`、`src/ceyx/text_model.py`、`src/ceyx/openai_http.py`。运行细节和事故复盘见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

---

## 跑起来

需要 Python 3.10 及以上。安装可能需要联网获取依赖。下列运行示例使用合成数据和确定性的假模型，运行时不联网、不下载模型。

```sh
pip install .
```

要运行测试，先安装测试依赖。

```sh
pip install ".[test]"
python -m pytest
```

**看一次召回：**

```sh
ceyx-demo --require-vector
```

```text
[Ceyx Recall]
- 2030-05-01 · The observatory telescope was calibrated in the west dome.
[/Ceyx Recall]
```

#### 评测与回填

![评测与回填](docs/architecture/eval.svg)

**跑合成考卷**（13 题，含 2 道中英文正例与 11 道负例）：

```sh
ceyx-exam
```

每道题在输出的 JSON 数组中占一项，`passed` 要求的不只是“找到了那一节”，而是**递出去的文字里真的有答案**：

```json
{"id": "positive", "first": true, "final": true, "delivered_without_answer": false, "passed": true}
```

**用自己的数据：**

```sh
cat > scenes.jsonl <<'JSON'
{"id":"observatory","day":"2030-05-01","title":"Observatory log","body":"The observatory telescope was calibrated in the west dome.","cues":["telescope"]}
JSON
ceyx --database example.db --owner me ingest scenes.jsonl
ceyx --database example.db --owner me recall 'Where was the observatory telescope calibrated?' --at 2030-05-05T12:00:00+00:00
```

**短节与最新关联节：**

由生产方标记 section_complete 的完整节正文不足 200 字且缺摘要时，可直接用正文参与召回，递送时只显示一次。长节仍需摘要；隐私及可见性门槛照常检查。

默认 CLI 沿用原有场景召回。需要按节查找同一线索卡的最新进展时，给 `recall` 加 `--latest-linked-sections`。它复用命令行的 `--database`、`--owner` 和 `--at`（未指定时间则取当前时间），只读查询当前有效关联。以业务日期为截止上界，内容取当前修订，即使修订或挂卡时间晚于查询时刻也可见。这是日历上界查询，不是历史快照。命中旧节时，最多附两条不同的最新节，显示日期、标题及短正文或摘要。最新节若已作为最终主命中递送、不可递送或超出日期上界，则省略附件。预算紧张优先舍弃最新节附件。

Python 调用方可向 `p62_shadow_pack` 显式传入可信的 `db_path`、`owner_id`、`as_of`，并在同一递送策略上下文中用 `Relay.deliver_wire` 消费返回的附件。缺少配置时默认关闭该查询。旧别名卡仍可经原有附件接口递送。

**写入工具（MCP，stdio）：**

```sh
ceyx-mcp --database mcp.db --owner me --cards .
```

供 MCP 客户端通过 stdio 启动，直接运行会等待标准输入。

提供 10 个工具，覆盖写入、编辑、读取、列表、改状态、绑定原话、挂线索卡、跳过线索卡、设置导语摘要（`ceyx_set_lead_summary`）和设置节域（`ceyx_set_section_domain`）。默认拒绝来源没配置过的原话证据。

**夜跑：**

```sh
cat > nightly.json <<'JSON'
{"jobs":{"synthetic-exam":{"cwd":".","timeout_seconds":30,"steps":[{"argv":["ceyx-exam","--embedder","fake"]}]}}}
JSON
ceyx nightly --plan --config nightly.json
ceyx nightly synthetic-exam --config nightly.json
```

作业清单是一个 JSON，每次跑一个作业；挂到自己的 cron 上即可。私有部署用的是同一条命令，只是由 systemd 定时器触发。

### 接到自己的对话程序

这个仓库提供召回文本与 Relay 渲染接口，接入对话后端的部署接线留在私有部署。接法很简单：每轮对话前调用 `ceyx recall`（或直接调 Python 接口），把输出的那一块放进模型的上下文；写入用 MCP 工具。

---

## 怎么量效果

公开仓里的合成考卷只证明**流程是通的**，假模型的检索效果比真模型差，分数没有参考意义。

真实效果是在私有数据上量的，数字和口径都在 [docs/BENCHMARK.md](docs/BENCHMARK.md)，每个数字都能追到内部报告。几个要点：

- **加精排不一定更好。**在私有冻结卷上，关键词加向量融合后前五命中 33/76；再加精排，最终递送命中反而从 27/76 降到 24/76，延迟中位数从 273 ms 涨到 1252 ms。所以精排后来加了截止时间和超时回退，而不是无条件信任。
- **判卷员要先被校准。**用模型自动判“递出去的东西有没有被用上”，一开始和人工判断只有 26/40 一致，它会把“提到了”当成“用上了”。改了判卷口径以后到 37/40。
- **隐式题是短板。**用户没点名、只是暗指某件旧事的问题，合并命中只有 7/25。这一块还没解决。
- **线上延迟：**841 个有记录的轮次，P50 1.65 s，P95 5.00 s，其中 22.8% 超时。
- **夜里的成本：**常规一晚约 6.5 万到 18.7 万 token；旧方案一晚 43.7 万，有一晚失败时记账超过 1454 万——这就是现在那几条预算护栏的来历。

另外，考卷本身也被审查过：两个模型交叉审这个仓库时指出，旧考卷只看“找到的那一节对不对”，不看“递出去的文字能不能回答问题”。公开考卷已经改成按后者判分；私有那份 85 题的考卷还在补这一列。

## 试过又放弃的路

以下是私有部署的历史实验。导出版使用确定性的合成召回，原话仅在通过证据核验后随节递送。

下表中的 `REPORT-Pxxx` 编号指向内部报告档案。

| 想法 | 结果 | 决定 |
|---|---|---|
| 放宽卡片门 | 该闭嘴的 16/19 闭对了，但误拦了 12 道问现状的题 | 当时留了更严的版本：14/19，误拦 0 |
| 用小模型 / 35B 模型改写查询 | 明确回忆最终递到 1/5 → 4/5（调参集），留出集 0/5 → 1/5（`REPORT-P118-explicit-recall-implicit-exam-20261127.md:5–17`） | 放弃 |
| 普通轮换五种查询拼法 | 隐式题没有明显提升，还多出一张私密片 | 放弃 |
| 先抽“说法”再当检索单元 | 739 节里只有 43 节有能用的说法，隐式答案覆盖 0/16 | 当时保留按节 + 原话检索 |
| 原话路对所有轮开放 | 44 条原话：21 条跑题，6 条隐私漏筛 | 当时只记影子，等待完善过滤和绑定 |
| 把证据候选截到 220 字 | 用户证据覆盖 97.1% → 69.3% | 当时保留整条消息 |

隐式召回（用户从没说“还记得”）仍然是弱项：私有扩充卷中，隐式题合并命中 7/25（`ceyx-exam-20261209.md:36`）。

---

## 公开版是怎么来的

公开仓不单独维护代码。每次发布都是从私有源码的某个固定提交导出：

1. 只按**白名单**取文件，私人策略、真实数据、部署接线不在名单里；
2. 敏感扫描：私人词表、别名、日期锚点、路径、主机、IP、凭据、高熵串，有一条没裁决就失败；
3. **原文重合检查**：把候选和真实对话、日印象逐段比对，连续 10 个字以上重合的行全部人工裁决。本批结果见 [EXPORT_MANIFEST.json](EXPORT_MANIFEST.json) 的 `original_text_overlap`。
4. 同一个提交导出两次，结果必须逐字节一致；
5. 干净环境从安装包装起来，跑完测试和合成考卷才发布。

## 和私有部署的差异

- 模型换成了确定性的假实现，检索效果会差。
- 不带“塞进对话”的接线，见上文。
- 不带私人策略插件（比如敏感内容封存的名单）、真实数据、夜跑的真实作业配置。

## 文档

- [docs/OPERATIONS.md](docs/OPERATIONS.md)：夜里跑什么、预算和护栏、事故复盘
- [docs/BENCHMARK.md](docs/BENCHMARK.md)：私有评测的口径和数字
- [docs/DEVLOG.md](docs/DEVLOG.md)：开发记录，包括试过又放弃的方案
- [docs/FACTS.md](docs/FACTS.md)：每个模块在哪个文件、每条命令的实测输出

## License

见 [LICENSE](LICENSE)。
