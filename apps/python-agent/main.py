# AI-GeWu — AI learning and research assistant backend (Python)
#
# 启动入口：
# - 加载配置（路径与 cwd 解耦）
# - 初始化基础设施
# - 构建统一智能体
# - 注册 HTTP 路由
# - 启动 FastAPI 服务
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# 优先级：shell > 应用 .env > 仓库 .env。override=False 保证已有值不被覆盖。
APP_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(
    os.environ.get("AGI_REPOSITORY_ROOT")
    or (APP_ROOT.parents[1] if len(APP_ROOT.parents) > 1 else APP_ROOT)
)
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
from internal.security import SensitiveDataFilter  # noqa: E402

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_PATH = Path(os.environ.get("AGI_LOG_PATH") or APP_ROOT / "logs" / "agi-saber.log").expanduser()
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
_log_handlers = [
    logging.StreamHandler(),
    RotatingFileHandler(LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"),
]
for _handler in _log_handlers:
    _handler.addFilter(SensitiveDataFilter())
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    handlers=_log_handlers,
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
        shutdown = getattr(locals().get("agent", None), "shutdown", None)
        if callable(shutdown):
            shutdown()
        runner = getattr(locals().get("agent", None), "paper_daily_runner", None)
        if runner is not None and hasattr(runner, "shutdown"):
            runner.shutdown()
        inf.close()


def print_banner(cfg, inf):
    addr = f":{cfg.server_port}"
    print("========================================")
    print("AI-GeWu 助手启动成功")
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
    try:
        main()
    except KeyboardInterrupt:
        # Uvicorn/uvloop may re-raise the captured SIGINT after completing its
        # graceful shutdown. Treat an operator-requested stop as a clean exit
        # instead of printing a misleading application traceback.
        logger.info("服务已由操作者停止")
