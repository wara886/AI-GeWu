"""批量生成技术文章，仅用于 synthetic smoke fixtures。

不得将输出用于正式语料、Golden Queries、模型指标或简历数据。
"""
import os
import random
from pathlib import Path

random.seed(42)

RAW_DIR = str(Path(__file__).resolve().parents[1] / "data/fixtures/smoke/raw_generated")

# ── 文章模板分类 ──────────────────────────────────────────────────────
# 每个分类包含多个 (标题, 内容模板函数) 对

def _make_article(title, sections, code_blocks=None):
    """组装一篇 Markdown 文章。"""
    lines = [f"# {title}", ""]
    for sec_title, sec_body in sections:
        lines.append(f"## {sec_title}")
        lines.append("")
        lines.append(sec_body)
        lines.append("")
    if code_blocks:
        for cb_title, cb_code in code_blocks:
            lines.append(f"### {cb_title}")
            lines.append("")
            lines.append("```" + cb_code[0])
            lines.append(cb_code[1])
            lines.append("```")
            lines.append("")
    return "\n".join(lines)


# ── 分类 1: Go 编程 ─────────────────────────────────────────────────
GO_ARTICLES = [
    ("Go Context 使用指南",
     [("Context 树结构", "Go 的 context 包用于传递截止时间、取消信号和请求范围的值。context.Background() 是根节点，context.WithCancel、WithTimeout、WithValue 派生子 context。"),
      ("超时控制", "使用 context.WithTimeout 设置自动取消时间。http.Request 的 Context 会在客户端断开连接时自动取消。"),
      ("传递值", "context.WithValue 可传递请求范围的元数据，但不应替代函数参数传递业务数据。")],
     [("创建带超时的 Context", "go"),
      ('ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)\ndefer cancel()', "go")]),

    ("Go 垃圾回收机制",
     [("GC 演进", "Go 1.5 采用并发标记清除（CMS），1.8 引入混合写屏障，1.12 改善了标记终止阶段的延迟。Go 的 GC 目标是 STW 时间 < 10ms。"),
      ("GC 触发条件", "堆大小翻倍、超过 2 分钟未 GC、或通过 runtime.GC() 手动触发。GOGC 环境变量控制 GC 触发频率。"),
      ("优化建议", "避免在热路径中分配对象；使用 sync.Pool 复用临时对象；减少指针数量以降低根节点扫描成本。")]),

    ("Go Module 与依赖管理",
     [("Module 基础", "Go Module 自 1.11 引入，1.16 起成为默认。go.mod 文件声明模块路径和依赖版本，go.sum 验证依赖完整性。"),
      ("版本选择", "Go 使用最小版本选择（MVS）算法，在所有依赖的约束中选择最旧的兼容版本，避免破坏性变更。"),
      ("私有仓库", "通过 GOPRIVATE 环境变量跳过代理和校验和数据库。GONOSUMCHECK 和 GONOSUMDB 可单独配置。")],
     [("go.mod 示例", "go"),
      ("module github.com/user/project\n\ngo 1.22\n\nrequire (\n\tgithub.com/gin-gonic/gin v1.9.0\n)", "go")]),

    ("Go 测试最佳实践",
     [("Table-Driven Test", "Go 推荐使用表格驱动的测试风格。定义一系列输入期望对，循环执行测试。"),
      ("Mock 与 Interface", "Go 通过接口实现 mock。定义小接口，测试时传入 mock 实现。gomock 和 testify/mock 是常用 mock 库。"),
      ("覆盖率", "go test -cover 查看覆盖率。单元测试应覆盖所有公开函数，集成测试覆盖主要链路。")],
     [("Table-Driven Test 示例", "go"),
      ("func TestAdd(t *testing.T) {\n\ttests := []struct{ a, b, want int }{\n\t\t{1, 2, 3},\n\t\t{0, 0, 0},\n\t\t{-1, 1, 0},\n\t}\n\tfor _, tt := range tests {\n\t\tif got := Add(tt.a, tt.b); got != tt.want {\n\t\t\tt.Errorf(…) }}}", "go")]),

    ("Go HTTP 路由库对比",
     [("标准库 net/http", "Go 1.22 起增强了 ServeMux，支持方法匹配和路径参数。轻量但功能有限。"),
      ("Gin", "最流行的第三方路由库。支持中间件链、参数绑定、校验和分组路由。性能优先。"),
      ("Echo 和 Fiber", "Echo 提供类似功能但 API 略有差异。Fiber 仿 Express.js 风格，基于 Go 的 fasthttp 实现。")]),

    ("Go 反射原理",
     [("Type 和 Value", "reflect.TypeOf 获取类型信息，reflect.ValueOf 获取值信息。通过 Value.Kind() 可判断底层类型。"),
      ("读写字段", "reflect.Value 可以通过 Field 方法访问结构体字段，Elem() 解引用指针。可设置性要求字段可导出且 Value 可寻址。"),
      ("性能影响", "反射操作比直接调用慢 10-100 倍。应仅在初始化、序列化、mock 等对性能不敏感的路径中使用。")]),
]

# ── 分类 2: Python 编程 ──────────────────────────────────────────────
PYTHON_ARTICLES = [
    ("Python 装饰器深入理解",
     [("装饰器基础", "Python 装饰器是高阶函数，接收函数作为参数并返回增强版函数。@decorator 语法糖等价于 func = decorator(func)。"),
      ("带参数的装饰器", "需要嵌套三层函数：外层接收参数，中层接收原函数，内层接收原函数参数并包装调用。"),
      ("functools.wraps", "使用 @functools.wraps 保持原函数的元信息（__name__、__doc__）不变，否则调试困难。")],
     [("计时装饰器", "python"),
      ("import time\n\ndef timer(func):\n\t@functools.wraps(func)\n\tdef wrapper(*args, **kwargs):\n\t\tstart = time.time()\n\t\tresult = func(*args, **kwargs)\n\t\tprint(f'{func.__name__} took {time.time()-start:.2f}s')\n\t\treturn result\n\treturn wrapper", "python")]),

    ("Python 生成器与协程",
     [("yield 关键字", "生成器函数在每次 yield 时暂停，下次调用 __next__ 从暂停点继续。用于惰性求值和大数据流处理。"),
      ("yield from", "yield from 委托部分操作到子生成器。在协程中用于等待子协程完成。"),
      ("协程演进", "PEP 342 增加 send/throw/close 使生成器可双向通信。PEP 380 增加 yield from。asyncio 基于协程实现异步 I/O。")]),

    ("Python 元类实践",
     [("type 与元类", "元类是创建类的类。默认元类是 type。自定义元类继承 type 并重写 __new__ 来调整类创建行为。"),
      ("常用场景", "ORM（SQLAlchemy 用 DeclarativeMeta 注册模型）、验证框架（Pydantic 重写 __init_subclass__）、单例模式。"),
      ("替代方案", "元类强大但复杂，多数场景可用类装饰器或 __init_subclass__ 替代。优先选简单方案。")]),

    ("Pandas 性能优化",
     [("向量化操作", "避免逐行迭代（iterrows、apply）。使用向量化操作（groupby、merge）利用底层 C 实现通常快 100-1000x。"),
      ("数据类型优化", "category 类型用于有限取值的字符串列，可大幅降低内存并加速 groupby。float64 降级为 float32 在精度允许时节省一半内存。")]),

    ("Python 包管理工具对比",
     [("pip + venv", "Python 标准工具。pip 安装包，venv 创建虚拟环境。适合简单项目。依赖解析是贪心的（无回溯）。"),
      ("Poetry", "pyproject.toml 统一配置。lock 文件确保可复现构建。依赖解析使用 SAT 求解器，更准确但慢。"),
      ("Conda", "跨语言包管理。擅长科学计算生态（CUDA、OpenCV）。环境管理更强大但包体积大。")]),

    ("Python 异步 API 设计",
     [("异步上下文管理器", "__aenter__ 和 __aexit__ 替代 __enter__/__exit__。用于数据库连接、HTTP Session 等需异步初始化的资源。"),
      ("异步迭代器", "__aiter__ 和 __anext__ 替代 __iter__/__next__。处理分页 API 或流式响应时很有用。")]),
]

# ── 分类 3: AI / LLM ────────────────────────────────────────────────
AI_ARTICLES = [
    ("Transformer 注意力机制",
     [("Self-Attention", "Scaled Dot-Product Attention：Q 和 K 做点积、除以 sqrt(d_k) 缩放、Softmax 归一化后与 V 加权求和。缩放防止大维度下梯度消失。"),
      ("Multi-Head Attention", "将 Q/K/V 拆为 h 个头，各头独立计算注意力后拼接。每个头关注不同的语义子空间。"),
      ("位置编码", "Transformer 没有时序概念，需注入位置编码。正弦余弦函数在绝对位置上编码相对位置信息。")]),

    ("LoRA 微调原理",
     [("低秩适配", "LoRA 冻结原权重 W，插入低秩矩阵 BA（rank 通常 4-64）。只训练 BA 约 0.1% 参数，与全量微调效果接近。"),
      ("部署优势", "原模型权重不变，多任务仅需存储小 adapter 权重矩阵。切换任务时热替换 adapter，无需加载多份模型。")]),

    ("Prompt Engineering 技巧",
     [("Few-Shot 示例", "在提示中给出 2-5 个输入输出示例，引导 LLM 按模式回答。示例的数量和质量影响很大。"),
      ("Chain-of-Thought", "引导模型逐步推理后再给出答案。在数学和逻辑任务上显著提升准确率。可结合 Zero-shot CoT（Let's think step by step）。"),
      ("角色设定", "Prefix prompt 设定角色（你是资深工程师/老师/客服）影响回复风格和质量。角色设定中包含领域约束效果最好。")]),

    ("Embedding 模型选型指南",
     [("维度权衡", "高维度（2048+）理论上容量更大但计算成本和存储更大。低维度（384-768）速度快但可能丢失细节。中文场景 1024 维是常见选择。"),
      ("MTEB 基准", "MTEB 包含 8 类 56 个评测集。BGE 系列在分类和聚类任务领先，E5 在检索任务略优。")]),

    ("RLHF 训练流程",
     [("三阶段流程", "SFT（监督微调）→ Reward Model（奖励模型）→ PPO（强化学习优化）。PPO 阶段 RM 为生成结果打分，策略网络据此更新。"),
      ("DPO 替代", "Direct Preference Optimization 无需显式 RM。直接基于偏好对优化策略。训练更稳定、资源更少。")]),

    ("向量数据库选型对比",
     [("Milvus/Zilliz", "分布式向量数据库，支持亿级向量。HNSW/IVF_FLAT 索引。支持标量过滤和混合搜索。生产级推荐。"),
      ("Qdrant", "Rust 实现的高性能向量 DB。过滤性能出色，Golden Retrieval 能力强。单机部署简单。"),
      ("Chroma", "轻量级嵌入数据库。pip install 即可用。适合原型验证和小型项目，不擅长大规模集群。"),
      ("FAISS (本地)", "Meta 的向量相似度搜索库。批量构建、精确检索。内存索引，适合评测和单机场景。")]),
]

# ── 分类 4: 数据库 ──────────────────────────────────────────────────
DB_ARTICLES = [
    ("MySQL 索引优化全解",
     [("B+Tree 原理", "MySQL InnoDB 使用 B+Tree 索引。非叶子节点只存键值，叶子节点存完整行数据。高度 3-4 层可支持亿级数据。"),
      ("联合索引", "按最左前缀原则使用。where a=1 and b=2 走 (a,b) 索引。跳过多列的条件可能导致索引失效。"),
      ("查询优化器", "EXPLAIN 查看执行计划。type 列从 ALL->index->range->ref->eq_ref->const 依次更好。rows 列预估扫描行数。")]),

    ("PostgreSQL 物理存储",
     [("页面结构", "PG 存储以 8KB 页面为单位。每个页面包含行数据、空闲空间和行指针数组。VACUUM 回收更新/删除产生的空闲空间。"),
      ("MVCC 实现", "每个行头标有 xmin/xmax 两个事务 ID。INSERT 设 xmin=当前事务，DELETE 设 xmax。SELECT 通过事务快照判断可见性。"),
      ("TOAST 机制", "大字段（>2KB）自动压缩到 TOAST 表。查询不涉及大字段时只读主表，避免 IO 开销。")]),

    ("Redis 集群方案",
     [("Redis Cluster", "数据分 16384 个 slot，分布在多个节点上。客户端可直连任意节点，节点间通过 gossip 协议交换元信息。不支持多键事务。"),
      ("Redis Sentinel", "提供高可用。Sentinel 集群监控主节点，主故障时自动选举新主。客户端通过 Sentinel 获取当前主节点地址。")]),

    ("MongoDB Aggregation Pipeline",
     [("Stage 链", "$match 过滤→$group 聚合→$sort 排序→$project 投影。$match 应尽量前置减少后续处理量。"),
      ("$lookup 关联", "类似 SQL JOIN。在聚合管道的单 stage 中执行左外连接。大数据量性能差，建议在应用层关联。")]),

    ("数据库主从同步",
     [("半同步复制", "主库等待至少一个从库确认收到 binlog 后才提交事务。在性能和一致性之间权衡。MySQL 5.7 起增强。"),
      ("逻辑复制", "PG 10+ 支持逻辑复制。发布者将 WAL 转逻辑变更，订阅者按需订阅。支持不同版本间同步。")]),

    ("SQL 优化常见的十大误区",
     [("索引失效", "对索引列使用函数（WHERE DATE(create_time)='2024-01-01'）导致索引失效。LIKE 前缀模糊也失效。"),
      ("回表过多", "SELECT * 可能迫使回表查询不走覆盖索引。只查需要的列在索引包含时避免回表。"),
      ("分页偏移", "LIMIT 100000, 10 需要扫描 100010 个行。用 WHERE id>? LIMIT 10 的游标分页替代。")]),
]

# ── 分类 5: DevOps ──────────────────────────────────────────────────
DEVOPS_ARTICLES = [
    ("Kubernetes Pod 生命周期",
     [("Pod Phase", "Pending → Running → Succeeded/Failed。Init 容器、ReadinessProbe、LivenessProbe 影响 Pod 状态转换。"),
      ("优雅终止", "Pod 删除时 1) 执行 preStop hook 2) SIGTERM 发送主进程 3) 等待 terminationGracePeriodSeconds（默认 30s）4) SIGKILL。")]),

    ("Dockerfile 最佳实践",
     [("多阶段构建", "第一阶段编译，第二阶段只 COPY 产物。最终镜像仅含运行时依赖。Go 编译的镜像可从 1.2GB 降到 15MB。"),
      ("减少层数", "RUN 命令用 && 合并。不必要的包安装后用 rm -rf 清理。.dockerignore 排除无关文件。")],
     [("多阶段 Dockerfile", "dockerfile"),
      ("FROM golang:1.22 AS builder\nWORKDIR /app\nCOPY . .\nRUN go build -o /app/server\n\nFROM alpine:3.19\nCOPY --from=builder /app/server /server\nCMD [\"/server\"]", "dockerfile")]),

    ("CI/CD 流水线设计模式",
     [("并行阶段", "测试（单元/集成/E2E）可并行执行。静态检查、lint、安全扫描也在同一阶段运行，不阻塞编译。"),
      ("门控机制", "PR 合并前自动运行验证流水线。code review 通过 + 流水线通过 = 可合并。失败时自动通知。"),
      ("部署策略", "蓝绿部署：新旧版本同时运行，流量一键切换。滚动更新：逐个替换 Pod，逐步切换流量。金丝雀：小比例用户先用新版本。")]),

    ("Terraform 基础设施即代码",
     [("声明式配置", "Terraform 用 HCL 声明期望状态。plan 预览变更，apply 执行。state 文件保存当前状态用于 diff。"),
      ("模块化", "module 复用基础设施组件。inputs/outputs 定义接口。远程 backend（S3/PG）存储 state，支持团队协作。")]),

    ("监控体系设计",
     [("指标四象限", "Google SRE 黄金指标：延迟、流量、错误数、饱和度。RED 方法（Rate/Errors/Duration）用于微服务监控。"),
      ("Prometheus + Grafana", "Pull 模型采集指标。Alertmanager 管理告警路由和静默。Grafana 可视化，支持 SQL/PromQL/LogQL 混合查询。")]),

    ("容器网络 CNI 比较",
     [("Flannel", "VXLAN 覆盖网络。简单易用，性能约物理网络的 85%。适合中小集群。"),
      ("Calico", "BGP 路由模式，无封装开销。性能接近物理网络。网络策略支持 Kubernetes NetworkPolicy 完整语义。"),
      ("Cilium", "基于 eBPF 的新一代 CNI。性能佳，安全策略丰富（L3-L7）。Hubble 提供网络可观测性。")]),
]

# ── 分类 6: 系统设计 ────────────────────────────────────────────────
SYSDESIGN_ARTICLES = [
    ("微服务拆分原则",
     [("限界上下文", "每个服务对应 DDD 中的一个 Bounded Context。服务边界 = 业务边界。上下文间通过防腐层隔离。"),
      ("数据独立性", "每个服务拥有独家数据库，其他服务只能通过 API 访问。不共享数据库实例。"),
      ("服务间通信", "同步调用用 gRPC。异步事件用 Kafka/RabbitMQ。避免异步回调链过长。")]),

    ("分布式事务方案对比",
     [("2PC (两阶段提交)", "准备阶段 + 提交阶段。强一致性但协调者单点、阻塞问题、性能差。少用。"),
      ("Saga", "每个操作有补偿操作。失败时按逆序执行补偿。Choreography（事件驱动）和 Orchestration（协调者）两种模式。"),
      ("BASE 柔性事务", "最终一致性。本地消息表 + 定时重试。适用于大多数业务场景。")]),

    ("缓存系统设计",
     [("缓存穿透", "查询一个不存在的数据。解决方案：布隆过滤器过滤非法 key，或缓存空值（短 TTL）。"),
      ("缓存击穿", "热点 key 过期后大量并发查询 DB。解决方案：互斥锁更新缓存，或设置热点 key 永不过期。"),
      ("缓存雪崩", "大量缓存同时过期导致 DB 被压垮。解决方案：基础过期时间 + 随机偏移量，或缓存集群做高可用。")]),

    ("限流算法对比",
     [("令牌桶", "固定速率向桶中放令牌。请求消耗令牌。突发流量可消耗积累的令牌。Golang rate.Limiter 的实现方式。"),
      ("漏桶", "固定速率从桶中漏出请求。超出桶容量的请求丢弃。适合平滑流出场景。"),
      ("滑动窗口", "将时间切为小窗口，统计窗口内请求数。比固定窗口更精确避免突发。Sentinel 的实现方式。")]),

    ("ID 生成器设计",
     [("Snowflake", "Twitter 雪花算法：1bit 保留 + 41bit 毫秒时间戳 + 10bit 机器 ID + 12bit 序列号。单机每毫秒 4096 ID。"),
      ("UUID v4", "128bit 随机 ID。无需协调，适合分布式场景。缺点是无序、不易存储（36 字符字符串）。"),
      ("Leaf 方案", "美团 Leaf 支持 Segment（号段模式）和 Snowflake 两种模式。Segment 模式预取号段到内存。")]),

    ("消息队列选型对比",
     [("Kafka", "高吞吐（百万级/秒）、持久化、分区有序。适合日志收集、事件流、大数据管道。"),
      ("RabbitMQ", "支持 AMQP、灵活的路由（直连/主题/扇形）。Erlang 实现，延迟低。适合业务消息。"),
      ("Pulsar", "存算分离架构。支持多租户和 Geo-Replication。BookKeeper 存储层保证可靠性。比 Kafka 更云原生。")]),
]

# ── 分类 7: 云原生 ──────────────────────────────────────────────────
CLOUD_ARTICLES = [
    ("Serverless 架构实战",
     [("FaaS 特点", "函数即服务。无服务器需管理。自动弹性伸缩，按调用计费。冷启动是主要挑战。"),
      ("冷启动优化", "预置并发（Lambda Provisioned Concurrency）、预留实例（Cloud Functions）。减少依赖体积。"),
      ("适用场景", "Webhook、定时任务、图片处理、数据处理管道。不适合长连接和有状态服务。")]),

    ("gRPC vs REST 对比",
     [("Protocol Buffers", "gRPC 使用 protobuf 序列化，比 JSON 小 3-10 倍，序列化快 20-100 倍。.proto 文件同时是接口文档。"),
      ("流式传输", "gRPC 支持 Server Streaming、Client Streaming、Bidirectional Streaming。适合实时推送和大量数据传输。"),
      ("HTTP/2 优势", "多路复用减少连接开销，头部压缩（HPACK）降低传输量，服务器推送预下发资源。")]),

    ("Service Mesh 架构",
     [("Sidecar 模式", "在每个 Pod 中注入代理容器（Envoy），接管所有流量。应用无感知实现重试、超时、熔断和可观测性。"),
      ("Istio 组件", "Pilot 下发路由规则，Mixer/Citadel 处理策略和证书，Envoy 做数据面。控制面和数据面分离。")]),

    ("混沌工程实践",
     [("原则", "在生产环境中最薄弱的环节引入故障。持续验证系统弹性。Chaos Monkey、Gremlin 等工具可自动注入故障。"),
      ("常用实验", "杀死随机 Pod、模拟网络延迟/分区、CPU 打满、磁盘写满。LitmusChaos 支持 Kubernetes 原生实验编排。")]),

    ("Kustomize 与 Helm 对比",
     [("Kustomize", "kubectl 原生覆盖式配置。无模板语法，纯 YAML。base + overlay 模式。适合有原生 Kubernetes 经验的团队。"),
      ("Helm", "模板引擎 + Chart 仓库。Go template 语法。一个 Chart 包含配置模板和默认值。适合分发复杂应用。")]),
]

# ── 分类 8: 安全性 ──────────────────────────────────────────────────
SECURITY_ARTICLES = [
    ("OAuth 2.0 四种授权模式",
     [("授权码模式", "最完整的模式：客户端将用户重定向到授权服务器，授权服务器返回 code，客户端用 code 换 token。刷新时可换新的 access token。"),
      ("隐式模式", "直接返回 access token。安全性低，已不再推荐。PKCE 增强版可替代。"),
      ("密码模式和客户端凭证", "密码模式适合第一方应用。客户端凭证模式适合机器对机器的 API 调用。")]),

    ("JWT 安全使用指南",
     [("结构", "Header.Payload.Signature。Header 包含算法（alg）和类型（typ）。Payload 含 Claims（iss/sub/exp/iat 等）。"),
      ("常见漏洞", "alg=none 攻击：服务端未校验算法使攻击者伪造 token。密钥泄露：HS256 共享密钥泄露可伪造任意 token。"),
      ("安全建议", "使用 RS256/ES256 非对称算法。设置合理 exp（不超过 1 小时）。不在 Payload 中存储敏感信息。")]),

    ("SQL 注入防御",
     [("参数化查询", "唯一的可靠防御。预编译 + 参数绑定使输入永远不被当作 SQL 语法。ORM 通常内置此保护。"),
      ("WAF 补充", "SQL 注入检测规则可作为第二道防线。但不能替代参数化查询。")]),

    ("API 安全设计规范",
     [("认证", "JWT 或 OAuth 2.0 Bearer Token。Token 带过期时间，过期后刷新。HTTPS 全程。"),
      ("速率限制", "按用户/IP 限流。关键接口（登录、注册）限流更严格。429 Too Many Requests。"),
      ("输入验证", "白名单而非黑名单。校验类型/长度/格式。拒绝意外输入。")]),
]

# ── 分类 9: 前端 ────────────────────────────────────────────────────
FRONTEND_ARTICLES = [
    ("React 18 并发特性",
     [("自动批处理", "多个 setState 自动合并为一次重渲染。React 18 在 Promise/setTimeout 中也批处理。"),
      ("Suspense 架构", "Suspense 组件包裹异步子组件的加载态。配合 use 和 lazy，声明式处理 loading/error。"),
      ("useTransition", "标记非紧急更新。低优先级更新可被中断，保持 UI 响应。适合搜索联想等频繁更新场景。")]),

    ("Next.js 渲染模式对比",
     [("SSG（静态生成）", "构建时生成 HTML。CDN 缓存。适合博客/文档站。最快 TTFB。"),
      ("SSR（服务器渲染）", "每次请求生成 HTML。SEO 友好。适合频繁更新内容的页面。"),
      ("ISR（增量静态再生）", "静态 + 按需更新。设置 revalidate 间隔，首次请求触发后台重建。平衡速度与实时性。")]),

    ("CSS 布局进化史",
     [("Flexbox", "一维布局，适合导航/工具栏/居中对齐。主轴/交叉轴概念。justify-content 和 align-items 控制对齐。"),
      ("Grid", "二维布局，适合整体页面。grid-template-rows/columns 定义行列。gap 控制间距。grid-area 命名区域。")]),

    ("TypeScript 高级类型",
     [("条件类型", "T extends U ? X : Y 类型层面做条件判断。常用于实现类型安全 API 和推导。"),
      ("模板字面量类型", "`${Prefix}${Suffix}` 形式组合字符串字面量类型。实现类型安全的 URL 路径和事件名。"),
      ("infer 关键字", "在条件类型中推导类型变量。ReturnType、Parameters 等内置类型基于 infer 实现。")]),
]

# ── 分类 10: 数据结构与算法 ──────────────────────────────────────────
ALGO_ARTICLES = [
    ("排序算法对比",
     [("快速排序", "平均 O(n log n)，最差 O(n²)。原地排序。选取 Pivot 后分区。Go 的 sort.Slice 使用改进版快排。"),
      ("归并排序", "稳定、O(n log n)。需要 O(n) 额外空间。适合外部排序（磁盘数据排序）。"),
      ("Timsort", "归并 + 插入的混合排序。Python sorted() 和 Java Arrays.sort() 的默认算法。对部分有序数据表现优异。")]),

    ("布隆过滤器原理",
     [("数据结构", "一个位数组 + k 个哈希函数。插入时将 k 个哈希位置置 1。查询时如果任一位为 0 则一定不存在。"),
      ("误判率", "所有位都为 1 时才可能误判。调整位数组大小和哈希函数数可控制误判率在 1% 以下。")]),

    ("时间轮算法",
     [("层级时间轮", "Netty 和 Kafka 使用。外层时间轮每个槽间隔较大，内层较小。任务从外层降级到内层。O(1) 插入和删除。"),
      ("应用场景", "Kafka 延迟队列、HTTP 请求超时、分布式定时任务。相比最小堆，时间轮更适合大量定时任务。")]),

    ("跳表 SkipList",
     [("结构", "多层有序链表。底层链表包含所有元素，上层是下层索引。查找时从顶层开始向右/向下搜索。"),
      ("复杂度", "概率平衡（不用像红黑树那样旋转），期望 O(log n) 查找/插入/删除。Redis Sorted Set 的底层实现之一。")]),
]

ALL_CATEGORIES = [
    ("go", GO_ARTICLES),
    ("python", PYTHON_ARTICLES),
    ("ai", AI_ARTICLES),
    ("db", DB_ARTICLES),
    ("devops", DEVOPS_ARTICLES),
    ("sysdesign", SYSDESIGN_ARTICLES),
    ("cloud", CLOUD_ARTICLES),
    ("security", SECURITY_ARTICLES),
    ("frontend", FRONTEND_ARTICLES),
    ("algo", ALGO_ARTICLES),
]

def main():
    os.makedirs(RAW_DIR, exist_ok=True)

    article_idx = 0
    # 先清空 data/raw/ 下已有的 .md 文件（保留已生成的 19 篇人工文章）
    # 直接追加新文件，不覆盖

    for cat_name, articles in ALL_CATEGORIES:
        for title, sections, *rest in articles:
            code_blocks = rest[0] if rest else None
            content = _make_article(title, sections, code_blocks)
            safe_title = title.lower().replace(" ", "_").replace("/", "_")
            fname = f"{cat_name}_{safe_title}.md"
            fpath = os.path.join(RAW_DIR, fname)

            # 避免重名覆盖已存在的文件
            if os.path.exists(fpath):
                fname = f"{cat_name}_{safe_title}_{article_idx}.md"
                fpath = os.path.join(RAW_DIR, fname)

            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
            article_idx += 1

    total = len([f for f in os.listdir(RAW_DIR) if f.endswith(".md")])
    print(f"✅ 生成完成：总 {total} 篇技术文章 ({len(ALL_CATEGORIES)} 个分类)")


if __name__ == "__main__":
    main()
