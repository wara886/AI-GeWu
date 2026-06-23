"""Generate long synthetic articles for smoke fixtures only.

These records must never enter the formal corpus or benchmark metrics.
"""
import os, random
from pathlib import Path
random.seed(42)

RAW_DIR = str(Path(__file__).resolve().parents[1] / "data/fixtures/smoke/raw_generated")

def article(title, sections, code=None):
    """sections: [(section_title, [para1, para2, ...])]"""
    lines = [f"# {title}", ""]
    for st, pars in sections:
        lines.append(f"## {st}")
        lines.append("")
        for p in pars:
            lines.append(p)
            lines.append("")
    if code:
        lines.append("```")
        lines.append(code.strip())
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


DATA = [
  ("go", "Go GMP 调度器详解", [
    ("M:P:G 模型", [
        "Go 使用 M:N 调度模型，M 个 goroutine 映射到 N 个 OS 线程。P（Processor）代表逻辑处理器，数量由 GOMAXPROCS 控制。P 是调度的关键——每个 P 有一个本地 goroutine 队列。",
        "goroutine 创建时先放 P 的本地队列（无锁 CAS 入队）。本地队列满时（256 个），一半 goroutine 移到全局队列。P 遍历本地队列顺序执行 goroutine。",
        "系统调用（syscall）阻塞 M 时，P 与 M 解绑并转移到另一个 M。系统调用结束后 goroutine 重新入队。netpoller 用 epoll/kqueue 实现网络 I/O 的异步化。",
    ]),
    ("Work Stealing", [
        "当 P 的本地队列为空时，优先从全局队列取 goroutine。全局队列为空时，从其他 P 偷取 goroutine。偷取目标随机，一次偷取一半（最多 128 个）。",
        "Work Stealing 保证负载均衡。计算密集型任务的 goroutine 分布均匀。频繁阻塞的 goroutine 也不会累积在单 P 上。",
    ]),
    ("抢占调度", [
        "Go 1.14 前协作式抢占：goroutine 在函数调用/GC 点时检查抢占标记。长时间循环可能饿死其他 P。Go 1.14 signal-based 抢占：每个 M 收到 SIGURG 信号触发当前 goroutine 挂起。",
        "Go 1.21 的定时器周期 10ms，检查所有运行超过 10ms 的 goroutine 并发起抢占。STW 阶段 GC worker 不受抢占。确保了公平调度。",
    ]),
  ]),
  ("go", "Go 内存模型与 happens-before", [
    ("happens-before 规则", [
        "Go 内存模型定义了 goroutine 间对共享变量读写的可见性规则。happens-before 偏序关系确保：A happens-before B，则 A 的写入对 B 的读取可见。",
        "单个 goroutine 中程序顺序就是 happens-before 顺序。sync.Mutex 的 Unlock happens-before 另一个 goroutine 的 Lock。sync.RWMutex 写锁释放 happens-before 后续所有读锁获取。",
        "sync.WaitGroup 的 Done happens-before Wait 返回。once.Do 的 doBody 函数返回 happens-before 所有 Do 调用返回。channel 的 send happens-before recv。",
    ]),
    ("数据竞争检测", [
        "go run -race 在编译时插入竞争检测代码。检测器记录所有内存访问的事件，构建 happens-before 图。检测到无 happens-before 保证的并发读写时上报。",
        "运行时开销约 5-10x 减慢，内存使用增 2-5x。集成测试应 always -race。go test -race ./... 检查整个模块。ci pipeline 中强制 race 检测。",
    ]),
  ]),
  ("go", "Go 泛型使用指南", [
    ("类型参数语法", [
        "Go 1.18 引入泛型。方括号声明类型参数 [T any]。泛型函数/类型/接口都支持。constraints 包提供常用约束。",
        "泛型类型可以嵌套（Slice[Slice[int]]）。方法不能有额外的类型参数。~int 表示底层类型为 int 的所有类型。comparable 约束可比较的类型。",
        "接口约束 vs type set：~int | ~string 等联合约束。一个接口可以作为约束的类型集合。any 是空接口的别名。constraints.Ordered 包含所有可排序类型。",
    ]),
    ("使用场景", [
        "容器类型：slice/map 的封装。类型安全的排序/映射/过滤函数。集合/堆/队列数据结构。避免 interface{} 的类型断言。",
        "不适合的场景：不同类型方法的调用需要反射。泛型函数无法做类型断言。复杂约束降低代码可读性。",
    ]),
  ]),
  ("py", "Python __dunder__ 方法详解", [
    ("对象创建与销毁", [
        "__new__ 是真正的构造方法，返回实例。cls 参数，控制单例/池化/不可变对象。__init__ 初始化实例属性。__del__ 在引用计数归零时调用，资源清理。",
        "__new__ 和 __init__ 签名须一致。__new__ 返回值类型须是 cls。__del__ 的调用时机不可预测，不应在里面做重要操作。上下文管理器 __enter__/__exit__ 是更好的资源管理。",
    ]),
    ("运算符重载", [
        "__add__ / __sub__ / __mul__ / __truediv__ 对应算术运算符。__eq__ / __ne__ / __lt__ / __gt__ 对应比较。__iadd__（+=）就地操作。",
        "__getitem__ / __setitem__ / __delitem__ 索引/切片赋值和删除。__contains__ for x in obj 的成员判断。__iter__ 和 __next__ 使对象可迭代。",
    ]),
    ("字符串表示", [
        "__repr__ 开发者调试用，应包含足够重建对象的信息。__str__ 用户友好，print 和 str() 调用。__format__ 自定义格式化。__bytes__ 返回字节表示。",
        "reprlib 处理递归调用。ast.literal_eval 可安全求值 repr 输出的简单类型。f'{obj!r}' 等价于 repr(obj)。f'{obj!s}' 等价于 str(obj)。",
    ]),
  ]),
  ("py", "Python 协程与 asyncio 性能调优", [
    ("asyncio 锁与并发", [
        "asyncio.Lock 协程间互斥锁。与 threading.Lock 不同，await lock.acquire() 不阻塞事件循环。但错误用锁可能导致其他协程超时或饿死。",
        "asyncio.Semaphore 限制并发数。常用于限制并发 HTTP 请求或数据库连接。BoundedSemaphore 固定上限。超时用 asyncio.wait_for。",
        "gather 中如果一个协程抛出异常，其他协程不受影响但结果不返回。return_exceptions=True 捕获异常到结果列表。TaskGroup（3.11+）结构化。",
    ]),
    ("事件循环调优", [
        "loop.set_default_executor(concurrent.futures.ProcessPoolExecutor) 把 CPU 密集型任务交多进程。省得卡事件循环。asyncio.run 自动管理事件循环生命周期。",
        "uvloop 替代 asyncio 的默认事件循环（libuv 实现）。性能提升 2-4x。uvloop 只支持 Unix。Windows 用 proactor 事件循环。",
    ]),
  ]),
  ("ai", "RAG 架构的检索阶段设计模式", [
    ("查询处理", [
        "HyDE（Hypothetical Document Embedding）：让 LLM 先根据问题生成假设文档，用假设文档做向量检索。问题 vs 答案嵌入不在同一空间时效果好。",
        "Query Rewrite：LLM 把模糊/缩写/指代的问题改写为完整查询。多查询扩展（query expansion）生成多个视角的查询，合并检索结果。",
        "引号强制精确匹配、减号排除术语。Lucene 语法可传递给 ES BM25。查询转换对 Hybrid 检索的 BM25 路特别有用（语义匹配外增加精确命中）。",
    ]),
    ("多级召回", [
        "一级召回（粗筛）：快速用小模型/低精度索引找到候选集。速度优先，包括大量噪声。二级召回（精排）：用更好的模型/重排序从候选中排序。",
        "两级索引开源自监督：检索数据的向量空间不匹配时效果下降。ColBERT 的 late interaction 更鲁棒但计算量大。保持检索和嵌入空间一致的训练。",
    ]),
  ]),
  ("ai", "RAG 评估指标详解与对比", [
    ("检索指标", [
        "Recall@K 是最直观的：前 K 个结果中包含相关文档的比例。反映检索系统覆盖了多少相关信息。不关心排序位置。适合评估检索系统",
        "MRR 只关心第一个相关文档的位置。适合只有一个正确答案的场景。如问题只有一个对应的 Chunk。不反映整体排序质量。",
        "NDCG@K 是排序评测的金标准。使用分级相关性（2=完全相关 1=部分相关 0=不相关）。DCG 按位置折损（log2）。IDCG 是理想排序的 DCG。NDCG 对排序质量变化敏感。",
        "HitRate@K 非相关即不相关的二值指标。比 Recall 对相关性判定宽松。反映模型「是否能找到」相关信息。阈值偏低的场景可用。",
    ]),
    ("生成指标", [
        "RAGAS Faithfulness：将答案拆成声明，逐一检查是否可被检索上下文支撑。反 LLM 幻觉的关键指标。自动评分与人工评分相关性 0.8+。",
        "Answer Relevancy：答案与问题的语义相似度。答案跑题的原因可能是检索结果很糢糊或 Agent 指令不清晰。",
        "Context Precision：相关 Chunk 是否排在前列。排序质量的生成视角。Context Recall：检索到的上下文中包含多少答案所需信息。",
    ]),
  ]),
  ("db", "MySQL 索引原理与优化实战", [
    ("B+Tree 数据结构", [
        "MySQL InnoDB 使用 B+Tree 作为索引结构。非叶子节点只存键值和子节点指针。叶子节点存全部列数据（聚簇索引）或索引列+主键（二级索引）。",
        "B+Tree 高度 3-4 层可支撑亿级数据。叶子节点双向链表连接支持范围扫描。每页默认 16KB，非叶子节点一分页可存数百到数千个键值。",
        "InnoDB 聚簇索引（主键索引）的叶子节点直接存完整行数据。二级索引的叶子节点存主键值，需回表查聚簇索引。覆盖索引（Covering Index）包含所有需查询列时不必回表。",
    ]),
    ("索引优化策略", [
        "联合索引的列顺序：选择性高的列在前面。等值条件（=）的列在前面，范围条件（><）的列在后面。最左前缀原则决定联合索引是否能命中。",
        "索引下推（Index Condition Pushdown, ICP）：5.6+ 特性。过滤条件下推到存储引擎层。减少回表行数。Extra 为 Using index condition。",
        "MRR（Multi-Range Read）：回表前先对主键排序再批量查找。减少随机 I/O。适合大范围扫描。与 ICP 配合使用效果更好。",
    ]),
    ("查询优化案例", [
        "慢查询日志记录执行时间超过 long_query_time 的 SQL。pt-query-digest 分析慢查询模式。索引建议工具（MySQL Tuner / pt-index-usage）。",
        "SELECT * 只包含需要的列。WHERE 条件中函数包索引列导致索引失效。ORDER BY + LIMIT 找最小主键后的数据避免全排序。JOIN 中小表驱动大表。",
    ]),
  ]),
  ("db", "MongoDB Replica Set 运维指南", [
    ("选举机制", [
        "Replica Set 最多 50 个成员，最多 7 个投票者。Primary 挂后触发选举，优先级 0-100 决定谁先成为 Primary。心跳每 2s 一次。",
        "多数派要求：3 节点 Replica Set 至少 2 个存活。w:majority 写确认等待多数节点写入。写延拓场景使用 w:1 牺牲可靠性换取可用性。",
    ]),
    ("Oplog 管理", [
        "oplog 是 capped collection。副本节点同步通过拉取 primary 的 oplog。oplog 大小默认 5% 磁盘，最小 990MB。建议 1-2 小时数据量的足够窗口。",
        "oplog 太小导致副本跟不上被迫全量重新同步。oplog 太大浪费磁盘。监控 repllag 延迟选择合适大小。延迟超过 oplog Window 触发 resync。",
    ]),
  ]),
  ("devops", "Kubernetes 存储方案对比", [
    ("CSI 存储插件", [
        "CSI（Container Storage Interface）标准统一了 Kubernetes 的存储接入。AWS EBS CSI Driver、GCP PD CSI、Azure Disk CSI 是云上主流。",
        "PV/PVC 绑定流程：用户创建 PVC 声明存储需求 → provisioner 创建 PV 并绑定 → Pod 使用 PVC。StorageClass 定义存储模板。",
        "访问模式：ReadWriteOnce（单节点读写）、ReadOnlyMany（多节点只读）、ReadWriteMany（多节点读写）。ReadWriteMany 需要 NFS/CephFS。",
    ]),
    ("有状态应用部署", [
        "StatefulSet 确保 Pod 有序启动/关闭、稳定网络标识和持久化存储。索引号 0-N-1。滚动更新有序。删除不删 PVC，防止数据丢失。",
        "Operator 接管复杂有状态应用的部署/运维。etcd Operator / TiDB Operator / Strimzi (Kafka Operator)。自定义 CRD 表达应用级语义。",
    ]),
  ]),
  ("devops", "Git 分支策略详解", [
    ("GitFlow", [
        "Vincent Driessen 的经典模型。main（生产）+ develop（开发）+ feature/*（功能）+ release/*（发布）+ hotfix/*（紧急修复）。适合发布周期固定的产品。",
        "缺点：分支复杂，频繁合并。CD 场景下多余步骤。GitHub Flow（单 main + PR）更适合持续部署。Trunk-based（单主干+短特性分支）+ 特性开关最简洁。",
    ]),
    ("语义化版本", [
        "MAJOR.MINOR.PATCH。不兼容 API 修改加 MAJOR。向下兼容新功能加 MINOR。向下兼容 Bug 修复加 PATCH。预发布标签 -alpha/-beta/-rc.1。",
        "版本号与分支策略配合：MAJOR 分支维护重大版本。Tag 标记发布点。Changelog 自动生成基于约定提交（Conventional Commits）。",
    ]),
    ("大仓库 vs 单仓库", [
        "Monorepo（单仓库）：Google/Meta 模式。统一依赖管理和 CI/CD。需要强大的工具支持（Bazel/Turborepo/Nx）。不适合小型团队。",
        "Polyrepo（多仓库）：隔离性好、独立部署。缺点是跨仓库变更较麻烦。API 版本保证兼容性、通过包管理共享 SDK。",
    ]),
  ]),
  ("cloud", "Serverless 架构冷启动优化", [
    ("冷启动原因", [
        "冷启动：函数实例从零创建的过程。包含下载代码（S3/GCR）、创建沙箱、导入依赖、执行初始化代码。AWS Lambda 冷启动约 200ms-1s。",
        "Java/Go 的冷启动较重（虚拟机/runtime 初始化）。Node/Python 较轻。依赖包大小影响冷启动时长。优化包大小减小启动时间。",
        "网络/Filesystem 冷启动 VPC 环境下更长，因为 ENI 创建延迟。VPC 代理或预置并发可缓解。容器镜像冷启动比 zip 包慢 2-5x。",
    ]),
    ("优化方案", [
        "预置并发（Provisioned Concurrency）：预留一定数量的热实例。始终可用但按预配额计费。适用于延迟敏感的业务。",
        "SnapStart（Lambda）：启动时做快照保存内存和 CPU 状态。后续从快照恢复跳过初始化时间。Java 场景冷启动从 6s 降到 1s。",
        "异步初始化 / 懒加载：将非关键初始化放到首次请求时做而不是函数启动时做。Global scope vs Handler scope。冷启动时已超时边缘。",
    ]),
  ]),
  ("cloud", "gRPC 和 Protobuf 最佳实践", [
    ("服务定义", [
        "proto3 syntax。package 防止命名冲突。import 跨文件引用。option go_package 指定 Go 包路径。service 定义 RPC 方法。",
        "unary RPC（一元请求响应）、server streaming（服务端流）、client streaming（客户端流）、bidirectional streaming（双向流）。",
        "deadline/timeout 用 context.WithDeadline 设置 RPC 超时。客户端超时自动 cancel server 端流。metadata 传递追踪 ID/认证 Token。",
    ]),
    ("性能与兼容性", [
        "Protobuf 序列化大小仅为 JSON 的 1/3-1/10。Go protobuf v2 API（google.golang.org/protobuf）更高效。fast reflection + 代码生成。",
        "向后兼容规则：不能修改已有字段编号。不再用的字段 reserved 保留编号。新加 optional 字段兼容旧客户端。oneof 增长不影响 wire format。",
        "gRPC 流控基于 HTTP/2 的 SETTINGS frame。客户端 BDP 带宽延迟积流控。unary 请求间隔建议 http2 max concurrent streams 调大。",
    ]),
  ]),
  ("security", "零信任网络架构设计", [
    ("核心原则", [
        "永不信任、始终验证。不基于网络位置（内网 vs 外网）判断信任。每次请求独立认证和授权。假设网络已被攻破。",
        "Google BeyondCorp：基于身份和设备做访问控制而非网络位置。所有访问都经过代理。TLS 互相认证（mTLS）确保端对端加密。",
    ]),
    ("微隔离", [
        "Kubernetes NetworkPolicy + Calico/Cilium 实现 Pod 级微隔离。默认拒绝所有入站流量，白名单放行。Cilium 基于 eBPF 实现 L7 可见性。",
        "Service Mesh（Istio + mTLS）：Sidecar 代理做 L4 加密和 L7 策略。Envoy 每秒处理百万级请求。AuthorizationPolicy 定义条件和动作。",
    ]),
  ]),
  ("security", "密码存储与认证安全最佳实践", [
    ("哈希算法选择", [
        "bcrypt：目前验证密码的黄金标准。salt 内置，work factor 可调。验证慢（可调 50-200ms）防止暴力破解。适合大多数应用。",
        "scrypt：抗 GPU/ASIC 更强。需要配置 CPU 和内存参数。加密钱包和 PoW 场景使用。argon2：2015 年密码哈希竞赛冠军。最推荐算法。",
    ]),
    ("Session 管理", [
        "会话 ID 用加密随机生成。存储哈希后的 session ID。设置过期时间和 max-age。HttpOnly+Secure+SameSite Cookie 安全属性。",
        "JWKS（JSON Web Key Set）实现多服务共享认证。Refresh Token 旋转（每次使用或达到时间更换）。Token 黑名单在退出/修改密码时失效。",
    ]),
  ]),
  ("algo", "跳表 Skiplist 的设计与实现", [
    ("数据结构", [
        "多层链表，每层以一定概率选择上层。查找从顶层开始，向右移动到最大不大于 target 的值，然后向下一层继续。多层结构近似二分搜索。",
        "Redis 的 ZSET 使用跳表（而不是平衡树）。原因：跳表实现简单、范围查询方便（链表链接）、插入无需结构变更。",
    ]),
    ("复杂度分析", [
        "查找 O(log n) 期望。插入/删除也是 O(log n)。跳表高度 O(log n) 期望。空间 O(n)。概率保证而不是摊还保证。",
        "相比红黑树：跳表实现代码短（约 1/3）、无旋转逻辑、支持 O(log n) 的区间遍历。但实际性能与红黑树接近。",
    ]),
  ]),
  ("algo", "LRU 缓存实现与优化", [
    ("哈希 + 双向链表", [
        "标准 LRU：哈希表 O(1) 查找 + 双向链表 O(1) 插入/删除。get 时将节点移至表头。put 时设置新节点并 evict 表尾。",
        "Go 实现用 container/list + map。Python 用 collections.OrderedDict（move_to_end）。自定义链表消除 List.Element 交叉存储。",
        "并发 LRU：sync.RWMutex 保护读写。分片 LRU（shard LRU）多组小 LRU 减少锁竞争。groupcache 的 LRU 是经典参考。",
    ]),
  ]),
  ("sysdesign", "API 网关设计与选型", [
    ("功能对比", [
        "Kong：基于 OpenResty，插件生态丰富。认证/限流/日志/转换。企业版额外功能。性能优秀。适合需要 L7 路由复杂策略的场景。",
        "APISIX：国产高性能网关。支持 etcd 热重载。丰富的路由规则和插件。比 Kong 性能更好。",
        "Envoy：C++ 实现，L4/L7 代理。Service Mesh 的数据面。xDS API 动态配置。V8 引擎支持 Wasm/Lua 过滤。性能最强。",
    ]),
    ("API 版本管理", [
        "URI 版本（/v1/users）：最简单，新旧并存。Header 版本（Accept: application/vnd.api+json;version=2）：更 RESTful。Query 版本（?version=2）：容易实现，不易规范保持。",
        "版本向后兼容策略。旧版本维护期（6 个月/1 年）。Deprecation 头通知迁移。版本切换频率低于大版本线启动。",
    ]),
  ]),
  ("front", "React 自定义 Hooks 设计模式", [
    ("状态 Hooks", [
        "useLocalStorage：序列化/反序列化 + 跨标签页同步（StorageEvent）。useDebounce/useThrottle。useToggle。useReducer + Context Provider 集中状态。",
        "自定义 Hook 命名须 use 前缀。Hook 只应在组件顶层调用。条件/循环里不行。依赖数组正确声明以避免 stale closure。",
    ]),
    ("效应 Hooks", [
        "useEffect 的清理函数防内存泄漏。useLayoutEffect 在 DOM 变更后同步执行。useInsertionEffect CSS-in-JS 注入样式。effect 事件 + useRef 整合旧版 API。",
    ]),
  ]),
  ("front", "构建工具从 Webpack 到 Vite", [
    ("ESM 开发服务器", [
        "Vite 基于 ESM 的开发模式。只编译请求到的模块。冷启动极快（毫秒级）。HMR 也基于 ESM 的文件级替换。大项目 HMR < 50ms。",
        "相比 Webpack 的 bundle 模式（全部打包再服务），Vite 跳过 bundle 步骤。但生产构建用 Rollup 做 Tree Shaking 打包。",
    ]),
  ]),
]

def generate():
    os.makedirs(RAW_DIR, exist_ok=True)
    count = 0
    for prefix, title, sections in DATA:
        content = article(title, sections)
        fname = f"{prefix}_{count}.md"
        fpath = os.path.join(RAW_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
        count += 1

    total = len([f for f in os.listdir(RAW_DIR) if f.endswith(".md")])
    total_chars = sum(os.path.getsize(os.path.join(RAW_DIR, f)) for f in os.listdir(RAW_DIR) if f.endswith(".md"))
    print(f"✅ 新增 {count} 篇，总文章数 {total}，总字数 {total_chars}")

if __name__ == "__main__":
    generate()
