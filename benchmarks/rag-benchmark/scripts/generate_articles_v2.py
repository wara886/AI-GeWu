"""批量生成长技术文章，仅用于 synthetic smoke fixtures。

不得将输出用于正式语料、Golden Queries、模型指标或简历数据。
"""
import os
import random
from pathlib import Path

random.seed(42)

RAW_DIR = str(Path(__file__).resolve().parents[1] / "data/fixtures/smoke/raw_generated")

# ── 分类体系和内容素材 ──────────────────────────────────────────────────

def _article(title, sections, code_blocks=None):
    """组装 Markdown 文章。sections: [(标题, 正文)]"""
    lines = [f"# {title}", ""]
    for sec_title, body in sections:
        lines.extend([f"## {sec_title}", "", body, ""])
    if code_blocks:
        for label, (lang, code) in code_blocks:
            lines.extend([f"### {label}", "", "```" + lang, code.strip(), "```", ""])
    return "\n".join(lines)


def _multi(articles, cat):
    return [(cat, t, s, c or []) for t, s, c in articles]


DESCRIPTIONS = {}

DESCRIPTIONS["go"] = [
    ("Go 内存管理全面解析",
     [("栈 vs 堆", "Go 编译器通过逃逸分析决定变量分配位置。函数内不泄露的局部变量放栈上。返回指针的变量逃逸到堆上。栈上分配零开销，堆上分配有 GC 压力。栈大小随 goroutine 可动态增长，初始 2KB 起，可达 1GB。"),
      ("GC 触发机制", "Go GC 触发三条件：堆大小翻倍（条件触发，默认 GOGC=100）、2 分钟以上未执行（时间触发）、runtime.GC() 手动触发。GOGC 公式：下次触发目标堆大小 = 本轮标记后存活堆 × (1 + GOGC/100)。GOGC=off 彻底禁用 GC。"),
      ("三色标记法", "Go GC 1.5 起使用并发三色标记清除。白色（未扫描）→ 灰色（待扫描子对象）→ 黑色（扫描完成）。屏障技术确保并发标记正确性：1.8 起混合写屏障解决了插入屏障和删除屏障各自的缺陷。"),
      ("Pacer 调优", "Go 1.19+ 的 Pacer 2.0 根据 CPU 利用率动态调整 GC 频率。目标是 GC 占 CPU ≤ 25%。GOMEMLIMIT 设置软内存上限，避免 OOM。软上限时 Pacer 主动加快 GC 频率。")]),
    ("Go 网络编程：从 socket 到 HTTP",
     [("net.Conn 接口", "Read/Write/Close/LocalAddr/RemoteAddr 五个方法构成 Conn 接口。net.Dial 连接 TCP/UDP/Unix socket。非阻塞 I/O 通过 goroutine + epoll/kqueue 实现。"),
      ("HTTP 客户端", "http.Client 含 Transport、CheckRedirect、Jar、Timeout 四个核心字段。Transport 维护连接池（MaxIdleConnsPerHost 默认 2 可能成为瓶颈）。推荐设置合理的 Timeout，防止 goroutine 泄漏。"),
      ("自定义 Transport", "配置 MaxIdleConns=100、MaxIdleConnsPerHost=10 提升连接复用率。IdleConnTimeout 默认 90s 关闭空闲连接。TLSHandshakeTimeout 和 ResponseHeaderTimeout 避免慢客户端。"),
      ("Graceful Shutdown", "http.Server.Shutdown(ctx) 等待活跃连接处理完毕后关闭。配合 signal.Notify 捕获 SIGINT/SIGTERM。超时后 Shutdown 返回 ctx 超时错误并强制关闭。")]),
    ("Go Protocol Buffer 实战",
     [("proto3 语法", "syntax = proto3 要求所有字段可选，默认零值不序列化。map 类型支持任意 KV。oneof 共用内存空间。enum 第一值必须为 0。"),
      ("gRPC 流式调用", "ServerStreaming：服务端推送。ClientStreaming：客户端上传。BidirectionalStreaming：双向实时通信。流控制基于 HTTP/2 的窗口大小。"),
      ("性能优化", "重用 proto.Marshal 缓冲区减少分配。创建 proto.Message 实例池（sync.Pool）复用。避免 repeated 字段频繁 append 扩容。使用 proto.Unmarshal 而不是 json.Unmarshal 快 5-10 倍。")]),
    ("Go 定时器实现原理",
     [("四叉堆", "Go runtime 所有定时器挂在四叉堆上。每个 P 独立 timer 堆减少锁竞争。四叉堆比二叉堆树矮一半，O(log n) 插入删除。"),
      ("timer 坑", "time.After 不 cancel 生成大量定时器泄漏。正确做法用 time.NewTimer + Stop + Reset。time.Tick 永久泄漏，改用 time.NewTicker 明确 Stop。"),
      ("精度", "Go timer 精度受事件循环影响，一般 1-15ms 延迟。实时性要求用 libtask 或 CGO。多 P 下 timer 精确度更高。")]),
    ("Go 汇编入门",
     [("Plan 9 汇编", "Go 的汇编器使用 Plan 9 风格而非 AT&T/Intel。MOVQ 移动 8 字节，ADDQ 加 8 字节。SB(Static Base) 为全局符号，SP(Stack Pointer) 为局部变量。"),
      ("函数调用规约", "参数通过栈传递而非寄存器（不同 C）。返回值在栈上参数之上。FP(Frame Pointer) 引用函数参数和返回值。"),
      ("性能优化技巧", "热路径用汇编避免边界检查。memclr/memmove 等底层操作用汇编效率最高。但 Go 编译器不断优化，通常先确认 profiler 瓶颈再考虑汇编。")]),
    ("Go 错误处理最佳实践",
     [("错误语义", "error 是接口，实现 Error() string 即满足。New 创建简单错误，fmt.Errorf 加格式化。%w wrap 错误链，errors.Is/As 遍历链查找。"),
      ("错误分类", "哨兵错误（Sentinel）：io.EOF。类型错误：os.PathError 含 Path/Op/Err。透明错误：只关心是否成功不关心原因。"),
      ("panic vs error", "panic 用于真正的不变量违反，如 nil 解引用。常规错误用 error 返回。recover 仅限 goroutine 顶层的 defer。不可能恢复的错 panic。"),
      ("错误追踪", "github.com/pkg/errors 的 WithStack 给错误附加栈信息。Go 1.20 fmt.Errorf %w 支持多个 error wrap。第三方库如 go-multierror 支持错误聚合。")]),
    ("Go 1.21 新特性",
     [("slog 结构化日志", "标准库正式引入 log/slog。支持 JSON/Text Handler。接口化设计可接入第三方后端。Level 分 Debug/Info/Warn/Error。"),
      ("slices 和 maps 包", "slices.Contains/sort/Reverse 等泛型操作。maps.Copy/DeleteFunc/Equal 简化 map 操作。泛型使标准库多了许多好用函数。"),
      ("min/max/clear", "内建 min/max 函数比较任意可排序类型。clear 清空 map 或切片元素为零值。"),
      ("context.Background 替换", "context.Background() 更名为 context.TODO() 表达意图。旧 API 兼容。")]),
    ("Go 代码生成工具链",
     [("go generate", "//go:generate 注释触发代码生成。常见工具：stringer（生成 String()）、mockgen（生成 mock）、protoc（生成 pb）。"),
      ("codegen 实践", "代码生成 vs 反射：codegen 无运行时开销，类型安全。yacc/golex 解析 DSL。genny 泛型模板（1.18 前替代方案）。")]),
    ("Go 依赖注入框架对比",
     [("wire", "Google 的编译期注入。按依赖图生成 init 代码。编译期检测循环依赖。无运行时反射开销。"),
      ("dig/uber-go/fx", "Uber 的运行时 DI。通过反射解析构造函数。支持命名实例/Group/装饰器。fx 框架构建完整的应用骨架。")]),
    ("Go 并发安全数据结构",
     [("sync.Map", "读写分离，适合读多写少的场景。读时无锁，写时通过 am 指针做脏读更新。Counter 热点场景不如 sharded Mutex。"),
      ("atomic.Value", "无锁读取，适合配置热更新。Store 时要求前后类型一致。内部用 unsafe.Pointer 实现。"),
      ("channel", "Go 推荐的并发通信方式。无缓冲 channel 做同步、有缓冲做队列。fan-out/fan-in 模式。nil channel 永远阻塞。")]),
]

DESCRIPTIONS["python"] = [
    ("Python GIL 深度剖析",
     [("GIL 原理", "CPython 的全局解释器锁确保同一时刻只有一个线程执行 Python 字节码。GIL 每 5ms 切换线程（sys.setswitchinterval）。IO 操作前释放 GIL，CPU 密集型不释放。"),
      ("绕过 GIL", "多进程 multiprocessing 每个进程独立 GIL。C 扩展释放 GIL。asyncio 单线程不依赖 GIL。Jython/IronPython 无 GIL。PEP 703 正逐步移除 GIL。"),
      ("性能诊断", "perf 工具检查 GIL 竞争。GIL 争抢严重时 CPU 使用率低（线程在等锁而非运算）。降低序列化/共享状态减少 GIL 压力。")]),
    ("Python C 扩展开发",
     [("PyObject", "Python 一切皆对象。PyObject 结构体只含 ob_refcnt 和 ob_type。PyVarObject 额外含 ob_size。引用计数为 0 时销毁。"),
      ("Cython 快速开发", "Cython 编译 Python 子集到 C。静态类型声明（cdef int）提速 10-100 倍。cdef class 定义 C 级别的类。"),
      ("setuptools 打包", "Extension 模块用 setuptools.Extension 定义。编译选项通过 extra_compile_args 传递。wheel 打包避免每次安装编译。")]),
    ("Python Pickle 安全风险",
     [("反序列化漏洞", "pickle.loads 任意代码执行：构造 __reduce__ 返回恶意可调用对象 + 参数。不要 pickle 不可信数据。"),
      ("安全替代", "json/serialize 只做数据不做对象。cloudpickle 功能更强风险更大。shelve 基于 pickle 同样不安全。")]),
    ("Python CPython 字节码",
     [("dis 模块", "dis.dis(func) 查看函数的字节码。LOAD_FAST（局部变量）、LOAD_GLOBAL、LOAD_ATTR（属性）、BINARY_OP（运算）。"),
      ("pyc 文件", "__pycache__ 下的 .pyc 是编译结果。Python 3.7+ 默认 Hash-based pyc。Python 3.10 内联缓存优化属性访问。")]),
    ("Python 内存剖析工具",
     [("tracemalloc", "Python 3.4+ 内置。跟踪每次内存分配的栈回溯。get_traced_memory 显示当前/峰值内存。快照对比定位泄漏。"),
      ("objgraph", "可视化对象引用图。show_backrefs 定位循环引用导致的内存泄漏。gc.get_objects 枚举所有 GC 跟踪对象。"),
      ("fil-profile", "内存分析器 filprofiler 逐行显示内存使用。适合定位 numpy/pandas 大数据操作的内存峰值。")]),
    ("Python match-case 模式匹配",
     [("PEP 636 示例", "match/case 替代复杂的 if-elif 链。支持字面量、捕获模式、通配符 _。保护条件（if guard）增强匹配精确度。"),
      ("序列匹配", "match [x, y, z]: case [1, *rest]: 星号捕获剩余。case [str(a), int(b)]: 同时检查类型和值。"),
      ("与 dataclass 配合", "case Point(x=0, y=y): 匹配 dataclass 字段。case Admin(name=name): 匹配类模式。语法简洁类型安全。")]),
    ("Python 的 import 机制",
     [("查找器/加载器", "sys.meta_path 储存查找器列表。ho transform toolmepath 遍历每个查找器直到找到模块。BuiltinImporter 负责内建模块，PathFinder 负责文件系统。"),
      ("__init__.py", "Python 3.3+ namespace package 无需 __init__.py。__all__ 控制 from module import * 行为。延迟导入在 __init__ 中做可减少启动时间。"),
      ("循环导入", "A 导入 B，B 导入 A 导致 ImportError。拆分为共同依赖 C。或在函数/方法内局部导入。架构上表明模块职责未合理拆分。")]),
    ("Python 性能分析最佳实践",
     [("cProfile 使用", "python -m cProfile -s cumulative script.py 查看耗时排序。profile 模块 API 灵活但比 cProfile 慢。pstats 排序/过滤结果。"),
      ("火焰图", "py-spy record 无侵入采样。生成 SVG 火焰图直观显示瓶颈。py-spy top 实时查看最耗时的函数。"),
      ("优化策略", "先用 profiler 定位瓶颈再优化。numpy 向量化替代 Python 循环。@lru_cache 缓存纯函数。本地变量引用减少属性查找开销。")]),
    ("Python dataclass 进阶",
     [("field 配置", "default_factory 可变默认值。init=False 排除字段。repr=False 隐藏敏感字段。compare=False 参与比较排除。hash=False 不可哈希。"),
      ("继承与排序", "dataclass 支持继承，子类字段追加到父类之后。frozen=True 不可变实例可哈希。order=True 生成比较方法。"),
      ("slots ", "@dataclass(slots=True) Python 3.10+ 减少内存 30-50%。无 __dict__ 属性访问更快。MRO 兼容性需要注意。")]),
    ("Python 测试场景覆盖",
     [("pytest fixtures", "scope=session/module/class/function 控制 fixture 生命周期。autouse 自动应用。conftest.py 共享 fixture。fixture 依赖也注入。"),
      ("parametrize", "标记化参数多组输入期望。标记（marks）打包 metadata 选跑。lazy fixtures 延迟构建参数。"),
      ("mock 技巧", "patch.object 替换特定方法。side_effect 迭代或异常。spec=True 确保 mock 原型不漂移。MagicMock 自动处理魔术方法。")]),
]

DESCRIPTIONS["ai"] = [
    ("RAG 检索质量影响因素",
     [("分块策略", "Chunk 太小不完整、太大噪声多。200-500 字是平衡点。重叠 10-20% 保持上下文连贯。标题感知和代码块保护显著提升质量。"),
      ("嵌入模型对齐", "检索用的嵌入最好跟生成模型系列同厂商。混用不同厂家的嵌入/生成模型会导致表示空间不匹配。"),
      ("混合检索权重", "Dense 和 BM25 的 RRF 融合常数 k=60 是默认，但数据集适配调优可提升 2-3%。检索 Top-K 加到 50 再融合截断到 10 减少见不到好结果。"),
      ("检索后处理", "MMR（最大边际相关性）去除冗余结果。阈值过滤低分片段。按文档源排序，避免同一文档结果占据前 N 位。")]),
    ("RAGAS 评测框架详解",
     [("Faithfulness", "衡量答案是否忠实于检索上下文。Agent 拆答案为声明，逐一验证声明可从上下文中推导。分数 = 可验证声明数 / 总声明数。避免 LLM 幻觉。"),
      ("Context Recall", "检索到的上下文是否覆盖问题需要的信息。对比 ground truth 和检索上下文的语义重叠。这是检索阶段的评测指标。"),
      ("Answer Relevancy", "答案是否与问题相关。计算答案与问题的余弦相似度、答案是否包含无关信息。生成式 IR 评估的补充。"),
      ("Context Precision", "排序质量。相关文档是否排在前面。受检索排序影响最大。NDCG 和 Context Precision 高度相关。")]),
    ("Advanced RAG 技术栈",
     [("RAPTOR 摘要树", "文档分层聚类后生成摘要。递归摘要构建树索引，检索时从最相关层找。适合长文档的检索场景。"),
      ("CRAG 纠错", "Corrective RAG 加入检索质量评估器。低质量检索时触发补救操作（改写查询/扩召回）。高质量时直接回答。"),
      ("Self-RAG", "检索自身是否必要的判别器。按需检索 vs 总检一次。回答后用反思 token 评估质量和完整度。")]),
    ("LLM 长上下文评测",
     [("大海捞针测试", "长文本中插入关键句，看模型能否精准回忆。证明上下文长度不等于有效长度。GPT-4 128K 有效约 80K。Claude 200K 有效接近全量。"),
      ("位置偏置", "大模型在长上下文对开头和结尾记忆更好（首因+近因效应）。注意力机制天然衰减。RoPE 位置编码缓解但未消除。"),
      ("优化策略", "检索到的信息放 Prompt 开头或结尾。关键指令在上下文第一段重申。问题放相关文档下方。")]),
    ("Function Calling 评估基准",
     [("Berkeley Function Calling Leaderboard", "评估模型按 Schema 正确调用工具的能力。多轮交互模拟真实场景。参数类型/必选/枚举/嵌套都是挑战。"),
      ("Evaluating Overlap", "工具名相似易混淆。参数类型错误（number 给了 string）。多参数调用顺序无影响。可选参数缺失应 fallback。")]),
    ("LangChain vs 手写 RAG 对比",
     [("LangChain 优势", "200+ 集成、快速原型、社区活跃。链式调用组合灵活。回调系统便于日志和调试。"),
      ("手写优势", "无黑盒、完全可控、依赖少。生产 RAG 仅需 Embedding API + Vector DB + LLM，不需要框架。调试和性能优化更方便。"),
      ("生产选择", "原型用 LangChain。稳定后逐步替换为手写。指标监控（召回/准确/延迟）确保性能不降级。")]),
    ("Embedding 量化压缩",
     [("标量量化 (SQ)", "float32 → int8 存储减小 4 倍。精度损失 1-2%。支持 FAISS 和 Milvus。推荐生产使用 8 位量化。"),
      ("乘积量化 (PQ)", "降维 + 子空间量化。压缩比 8-32x。精度损失较大。适合内存瓶颈的极大规模场景。"),
      ("混合精度检索", "未经量化的嵌入做精确 Top-100。Top-100 再用量化嵌入快速排序截断 Top-10。平衡精度和速度的理想方案。")]),
    ("提示注入攻击与防护",
     [("攻击模式", "间接注入：检索到的文档含恶意指令。直接注入：User Prompt 逃逸。token 走私：用 token 边界绕过 filter。"),
      ("防护策略", "区分系统/用户/检索上下文。用特殊分隔符标识。对输出做关键词/正则过滤。彩虹分类标记每一段来源。"),
      ("评估", "Prompt Injection Benchmark（PIBench）标准化评估。Red-teaming 测试 LLM 应用的边界。防御通过率从 10% 到 90% 不等。")]),
]

DESCRIPTIONS["db"] = [
    ("MySQL 执行计划深度解读",
     [("type 访问方法", "system > const > eq_ref > ref > range > index > ALL。全表扫描不一定差（小表）。range 走索引范围扫描。ref 做等值匹配。"),
      ("Extra 信息", "Using index（覆盖索引不回表）、Using filesort（额外排序）、Using temporary（临时表）、Using where（索引下推后过滤）。Using index condition（ICP 优化减少回表）。"),
      ("索引选择", "优化器基于行数预估和成本估算选择。ANALYZE TABLE 更新统计信息。索引提示 FORCE INDEX 绕过不佳优化器选择。")]),
    ("MySQL 锁机制详解",
     [("行锁实现", "Record Lock 锁索引记录。Gap Lock 锁间隙防止插入。Next-Key Lock = Record Lock + Gap Lock。RR 隔离级别默认。"),
      ("死锁检测", "innodb_deadlock_detect 自动检测。回滚事务量最小的事务。高并发时死锁检测消耗 CPU，可禁用+调事务超时。"),
      ("MVCC", "Read View 决定可见性。undo log 保留旧版本数据。RC 级别每条语句新 Read View，RR 只开一次。")]),
    ("Redis 内存淘汰策略",
     [("noeviction", "内存满返回错误，不淘汰。用于缓存重要数据。"),
      ("volatile-lru/allkeys-lru", "least recently used 淘汰。适合缓存场景。volatile 只淘汰有过期设置的 key。"),
      ("volatile-ttl", "淘汰 TTL 最小的 key。需设置过期时间。LFU（least frequently used）淘汰访问频率最低的 key。")]),
    ("Elasticsearch 聚合分析",
     [("桶聚合", "terms 分组计数。range/date_range 范围分组。histogram/date_histogram 直方图。子聚合嵌套分层统计。"),
      ("度量聚合", "avg/sum/min/max/stats 基本统计。cardinality 去重计数（近似，基于 HyperLogLog）。percentiles 百分位分析。"),
      ("Pipeline 聚合", "bucket_script 在聚合结果上计算。moving_avg 移动平均平滑趋势。bucket_selector 过滤聚合桶。")]),
    ("Kafka 存储与分区策略",
     [("日志分段", "partition 分多个 segment。segment 默认 1GB 或 1 周轮转。每个 segment 含 .log 数据、.index 偏移映射、.timeindex 时间索引。"),
      ("ISR 机制", "In-Sync Replica 保持同步的副本。min.insync.replicas 控制最小同步数。Leader 挂时从 ISR 中选新 leader。"),
      ("消费者重平衡", "Eager Rebalance（全部停止）vs Cooperative（增量）。升级到 3.1+ 使用静态消费组（Static Membership）减少重平衡。")]),
    ("MongoDB Change Streams",
     [("原理", "基于 oplog 的不可变事件流。insert/update/replace/delete/invalidate。支持 $match/$project 过滤。"),
      ("使用场景", "实时同步到 ES。事件驱动架构（触发器）。监听数据变更做缓存失效。"),
      ("注意事项", "不支持多集合关联。永久监听需要 resume token。Change Stream 依赖复制集。")]),
    ("TiDB 分布式数据库架构",
     [ ("存算分离", "TiDB 层 SQL 解析优化，TiKV 层 KV 存储，PD 层元数据管理。TiKV 基于 Raft 一致性（Multi-Raft Group）。"),
      ("水平扩展", "TiDB 和 TiKV 均可独立扩缩。Auto-increment 跨节点不可靠。推荐使用 Snowflake 等分布式 ID。分布式事务两阶段提交（Percolator 模型）。")]),
    ("图数据库选型对比",
     [("Neo4j", "原生图存储，Cypher 查询。事务支持、完备 ACID。企业级商用许可。社区版单机最大 340 亿节点。"),
      ("JanusGraph", "开源分布式图数据库。后端 HBase/Cassandra/ES。兼容 TinkerPop 和 Gremlin。适合超大规模图。"),
      ("Nebula Graph", "国产分布式图数据库。三引擎（Raft 一致性+NBP 协议+KV 分离）。Cypher 兼容。架构 Milvus-like 存算分离。")]),
]

DESCRIPTIONS["mlops"] = [
    ("MLflow 实验追踪",
     [("Tracking Server", "记录参数/指标/模型/artifact。支持自动日志（autolog）覆盖 sklearn/pytorch。UI 对比多组实验。"),
      ("Model Registry", "模型版本管理和阶段转换（Staging→Production）。与 Serving 无缝集成。权限控制谁可批准上线。"),]),
    ("PyTorch Distributed Training",
     [("DDP 数据并行", "DistributedDataParallel 每个 GPU 独立进程。梯度 AllReduce 同步。推荐取代 DataParallel。"),
      ("FSDP 深度拆分", "Fully Sharded Data Parallel。参数/梯度/优化器状态分片到各 GPU。训练千亿参数模型实际。"),
      ("弹性训练", "torch elastic 增加/移除节点不中断训练。Rendezvous 实现节点发现。容错利器。")]),
    ("数据集构建的坑",
     [ ("标注质量", "标注者一致性（Cohen's Kappa ≥ 0.8）。先标注 100 条预估成本。轮转标注防疲劳。"),
      ("类别不平衡", "重采样/合成样本（SMOTE）/损失函数加权（Focal Loss）。先验分布影响大。"),
      ("数据泄漏", "时间序列只能按时间分割。文本去重（MinHash 检测重复句）。图片检查临近帧。泄漏导致高估模型泛化性。")]),
]

DESCRIPTIONS["devops"] = [
    ("Kubernetes HPA 和 VPA",
     [("HPA 自动水平扩缩", "基于 CPU/内存/Prometheus 自定义指标。targetAverageUtilization 控制目标负载。冷却窗口（--horizontal-pod-autoscaler-sync-period）防震荡。"),
      ("VPA 垂直扩缩", "自动调整 Pod 资源请求。VPA Updater 会驱逐 Pod 使更改生效。和 HPA 不可同时作用于 CPU/内存指标。"),]),
    ("GitOps 流水线设计",
     [("ArgoCD 工作流", "Git 仓库是唯一真相源。ArgoCD 持续监控 Git 状态并同步到集群。自动/手动同步＋PreSync/Sync/PostSync hooks。"),
      ("最佳实践", "Git 分支与 K8s 环境一一对齐。main 分支对应生产环境。Git diff 提供回滚能力。kustomize/helm 模板化部署。"),]),
    ("Prometheus 配置与告警规则",
     [ ("指标类型", "Counter（累加）、Gauge（可变）、Histogram（分位）、Summary（滑动分位）。histogram_quantile 函数计算 P99。"),
      ("Recording Rules", "预先计算高频查询的指标。降低 PromQL 复杂度和计算开销。name 命名规范：level:metric:operations。"),
      ("Alerting Rules", "for 设置告警持久时间消除抖动。severity 标签分级（critical/warning/info）。group_wait/group_interval/routes 配置。")]),
    ("Docker 镜像安全扫描",
     [("Trivy", "扫描 OS 包漏洞（CVE）和 secret 泄露。支持容器镜像/Filesystem/Git 仓库。构建 pipeline 阶段集成阻断。"),
      ("Docker Bench", "Docker 主机安全基线检查。CIS 标准上百条检查项。扫描结果严重/高危/中危/低危分级。")]),
    ("K8s 网络策略",
     [("Ingress/Egress 规则", "Pod 层级防火墙。默认拒绝所有，最小化白名单。podSelector/namespaceSelector 控制通信。"),
      ("策略排序与日志", "多项策略逐条应用且并集生效。Cilium Hubble 可视化网络策略效果。策略日志定位误拦截。")]),
    ("SRE 故障处理流程",
     [("MTTR 框架", "故障发现（告警/用户）→ 诊断分类 → 降级/隔离 → 修复 → 复盘。MTTD 检测时间 < 1 分钟，MTTR 恢复时间 < 15 分钟。"),
      ("Runbook", "标准化故障处理文档。playbook 格式：影响范围→诊断命令→恢复操作→验证步骤。故障演练定期测试。每个服务必须 runbook 完整。")]),
]


# ── 组装与生成 ──────────────────────────────────────────────────────

def generate_all():
    os.makedirs(RAW_DIR, exist_ok=True)
    count = 0

    for cat, articles in DESCRIPTIONS.items():
        for item in articles:
            title, sections = item[0], item[1]
            code_blocks = item[2] if len(item) > 2 else []
            content = _article(title, sections, code_blocks)
            safe = title.lower().replace(" ", "_").replace("/", "_")
            fname = f"{cat}_{safe}.md"
            fpath = os.path.join(RAW_DIR, fname)
            if os.path.exists(fpath):
                fname = f"{cat}_{safe}_{count}.md"
                fpath = os.path.join(RAW_DIR, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
            count += 1

    total = len([f for f in os.listdir(RAW_DIR) if f.endswith(".md")])
    total_chars = sum(os.path.getsize(os.path.join(RAW_DIR, f)) for f in os.listdir(RAW_DIR) if f.endswith(".md"))
    print(f"✅ 新生成 {count} 篇，总文章数 {total}，总字数约 {total_chars}")

if __name__ == "__main__":
    generate_all()
