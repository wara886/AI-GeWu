# Superpowers 在 AI-Saber 中的专属适配

真实调用链：原生 JS `frontend/index.html::deleteDocument` → FastAPI `handler.py::delete_document` → `infra.py::delete_uploaded_document_status` → `_process_delete_consistency_job` / `_delete_external_strict` → PostgreSQL、Elasticsearch、Milvus、Neo4j；Kafka记录审计。不得改写成 Vue/React、MySQL 或不存在的函数。

- 服务证据来自 `/healthz`、`/readyz`、当前 Uvicorn 终端输出；不要假设独立日志文件。
- 删除接口是 `DELETE /api/documents/{doc_id}`。`rag_consistency_jobs` 列为 `id, operation, doc_id, payload, status, attempts, last_error, created_at, updated_at`；步骤状态来自接口响应，不得虚构其他列。
- 删除先入队再同步处理；未读代码不得声称它是异步任务、存在 `deleting` 状态或唯一约束。
- 重复请求同时检查前端禁用/乐观更新和后端按 `doc_id` 幂等；不能只建议防抖。
- 输出：复现证据、根因、单一验证假设、修复后测试。优先复用现有测试；只要求分析时不得改代码。
