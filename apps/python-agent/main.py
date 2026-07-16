# AI-Saber — AI learning assistant backend (Python)
#
# 启动入口：
# - 加载配置（路径与 cwd 解耦）
# - 初始化基础设施
# - 构建统一智能体
# - 注册 HTTP 路由
# - 启动 FastAPI 服务
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# 优先级：shell > 应用 .env > 仓库 .env。override=False 保证已有值不被覆盖。
APP_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = APP_ROOT.parents[1]
load_dotenv(APP_ROOT / ".env", override=False)
load_dotenv(REPOSITORY_ROOT / ".env", override=False)

# 把 Python agent 目录加入 sys.path，让 `config.config` / `internal.*` 可被绝对导入
PROJECT_ROOT = str(APP_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 默认前端目录指向 final/frontend，避免 cwd 不在项目根时挂载失败
os.environ.setdefault("FRONTEND_DIR", os.path.join(PROJECT_ROOT, "frontend"))

from config.config import default_config  # noqa: E402
from internal.agent.agent import UnifiedAgent  # noqa: E402
from internal.handler.handler import setup_routes  # noqa: E402
from internal.infra.infra import Infrastructure  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    cfg = default_config()

    logger.info("🔧 正在连接基础设施...")
    inf = Infrastructure(cfg)

    try:
        agent = UnifiedAgent(cfg, inf)
        app = setup_routes(agent, inf, cfg)
        print_banner(cfg, inf)

        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=int(cfg.server_port))
    finally:
        runner = getattr(locals().get("agent", None), "paper_daily_runner", None)
        if runner is not None and hasattr(runner, "shutdown"):
            runner.shutdown()
        inf.close()


def print_banner(cfg, inf):
    addr = f":{cfg.server_port}"
    print("========================================")
    print("AI-Saber 助手启动成功")
    print("========================================")
    print(f"[INFO] Service       http://localhost{addr}")
    print(f"[INFO] 通用模型           {cfg.llm_model}")
    print(f"[INFO] Embedding     {cfg.embedding_model}")
    print("----------------------------------------")
    print(f"[INFO] Milvus        {inf.ready.milvus}")
    print(f"[INFO] PostgreSQL    {cfg.pg_host}:{cfg.pg_port}")
    print(f"[INFO] ElasticSearch {inf.ready.elasticsearch}")
    print(f"[INFO] Kafka         {inf.ready.kafka}")
    print(f"[INFO] Neo4j         {inf.ready.neo4j}")
    print("----------------------------------------")
    print("[READY] 道阻且长，行则将至。")
    print("========================================")


if __name__ == "__main__":
    main()
