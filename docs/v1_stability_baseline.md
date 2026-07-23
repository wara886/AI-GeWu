# AGI-Saber 1.x 稳定化基线

冻结日期：2026-07-20
基线提交：`c309985`
稳定化分支：`stabilize/1.x-retrieval-skill`

## 范围

在以下门禁全部通过前不进入 2.0，也不新增 Skill、管理台或数据飞轮功能：

1. 联网检索的通用问题拆分、多查询召回、相关性重排、证据覆盖和逐问题回答。
2. 论文日报的独立持久 Worker、多来源合法全文、质量选择、补缺重试和 Word 交付。
3. 两条链路共用的持久日志、状态语义、用户隔离和客户端断线提示。

## 冻结失败样本

### WEB-BASE-001：多主题动态事实

输入：

> 梅西在世界杯踢球吗？进决赛了没有？世界杯今年谁夺冠了？夜曲是哪首专辑里的歌，谁唱的？

当前原子查询：

1. `梅西在世界杯踢球吗？`
2. `梅西 世界杯 进决赛了没有？`
3. `世界杯今年谁夺冠了？`
4. `夜曲是哪首专辑里的歌，谁唱的？`

已确认故障位于拆分之后：Tavily 返回了页面，但相关性过滤把 FIFA 女足冠军杯、历史奖杯页面和旧 Reuters 页面视作有效来源；系统只在原始结果为空时放宽域名，没有在“结果存在但不回答问题”时定向重试。

后续门禁：禁止通过新增“梅西、世界杯、夜曲”等实体特判修复。必须由实体、事件、关系、时间约束和证据覆盖的通用结构通过测试。

### PAPER-BASE-001：四篇论文仅获得两篇

任务：`skill_396b7b8debc64022a1dd993f6cd93503`

- Agent：2/2
- 非成像光学：0/2
- Semantic Scholar：HTTP 429 后熔断
- arXiv：429/超时后熔断
- 多个出版商 PDF：403、HTML 伪装 PDF 或无效直链
- 结果：`failed`，未进入 LLM 分析和 Word 生成

OpenAlex 的 `645` 是多查询和多个时间窗累计的原始候选数，不是唯一、主题合格且可下载的 PDF 数。后续必须分别记录原始、唯一、主题合格、OA 可解析和 PDF 校验成功数量。

### PAPER-BASE-002：期刊等级误判

`International Journal of Advanced Research in Science, Communication and Technology` 因期刊名包含 `science` 被误标为 `A*`。后续等级匹配必须使用规范化期刊/会议 ID 或精确名单，禁止子字符串包含判断。

## 2026-07-20 稳定化结果

### 联网检索

- 复合问题先拆成独立原子问题，并为每个问题生成受控查询变体；动态年份按当前日期校正。
- 每个原子问题独立召回、规范化 URL、去重、相关性与来源质量排序，禁止跨问题复用证据。
- Tavily 超时或限流使用有界退避；只有原始查询允许高级重试，避免查询爆炸。
- 每个问题都执行证据覆盖检查；无足够证据时明确说明未确认，不以相邻问题来源补答。
- 冻结黑盒 `WEB-BASE-001` 从 72.22 秒降至 18.94 秒，拆为 2 个原子问题、4 个查询、7 个有效来源；未加入梅西、世界杯或歌曲实体特判。

### 论文日报 Skill

- 自然语言“使用论文下载 skill”可直接命中，无需 `$paper-daily-digest`；“每个领域各 1 篇”正确解析为 `per_track=1`。
- 检索漏斗记录每个来源的原始候选、唯一候选、主题合格、下载尝试、PDF 成功和拒绝原因。
- OpenAlex、Semantic Scholar、arXiv 和 Unpaywall 支持多来源退避与熔断；单一来源 429 不阻断任务。
- PDF 下载尝试多个合法 OA 地址，并校验 `%PDF`、EOF、页数、解析器、大小与 SHA-256。
- 重试使用新的不可变任务目录；旧任务标记 `superseded`，已下载且有效的部分 PDF 可安全复用。
- 真实任务 `skill_1605f263acf44f5cb807a832c3b9f2cb` 在 Semantic Scholar 429 时仍完成：2/2 正式同行评审论文、2 个合法 PDF、`analysis.json`、`digest.json` 和 Word 日报。
- Word 下载接口返回内容与磁盘产物 SHA-256 一致；标题黑体 26 pt、各级小标题黑体 14 pt、正文宋体 12 pt、英文/数字 Times New Roman 12 pt；每篇均有“这篇论文值得看的地方”，有 1 张核验数据重绘图，另一篇明确记录未生成原因。
- 真实任务总耗时 225.3 秒：发现 61 秒、分析 164 秒、报告 1 秒；任务状态完整经过 discovery、analysis、report、completed。

### 最终门禁

- Python：`565 passed`，可直接运行 `.venv/bin/pytest -q`，无需额外设置 `PYTHONPATH`。
- Vue：`6 passed`。
- Vue production build：通过，1,800 modules transformed。
- PostgreSQL、Milvus、Elasticsearch、Kafka、Neo4j：connected；`/readyz=200`；Docker sandbox available。
- Client Smoke、Trace/Recovery、Skill Lifecycle、Research Workflow、Release Acceptance：全部通过。
- `RELEASE_GATE_OK`；`git diff --check` 和密钥模式扫描通过。

## 已知非阻断项

- Semantic Scholar 在本次真实任务中返回 HTTP 429，已由来源熔断与 OpenAlex/arXiv 降级覆盖。
- LibreOffice 对 macOS 的“黑体/宋体”字体别名无法正确替换；同一 DOCX 经 macOS Quick Look 可完整显示中文，OOXML 字体与字号结构审计通过。这是 QA 渲染器差异，不是 Word 产物丢字。
- `pymilvus` 的 `pkg_resources`、`environs` 版本属性和 PyPDF2 仍有依赖弃用警告，不影响本轮 565 条测试和运行结果。

## 数据集隔离

- `development`：允许调试与查看错误。
- `validation`：阶段门禁，可重复运行，不得逐题硬编码。
- `final`：封存，仅在发布门禁运行一次。

任何实体别名表只能来自通用实体规范化组件或版本化公共词表；不得因某条 validation/final 问题直接写入业务代码。
