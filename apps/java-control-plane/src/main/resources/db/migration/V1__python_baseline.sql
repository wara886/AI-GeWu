CREATE TABLE IF NOT EXISTS schema_migrations (
            version INT PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TIMESTAMP NOT NULL DEFAULT NOW()
        );

CREATE TABLE IF NOT EXISTS users (
                id            SERIAL PRIMARY KEY,
                username      TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TIMESTAMP DEFAULT NOW(),
                last_login_at TIMESTAMP
            );

CREATE TABLE IF NOT EXISTS user_preferences (
                user_id    TEXT NOT NULL,
                key        TEXT NOT NULL,
                value      TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, key)
            );

CREATE TABLE IF NOT EXISTS task_snapshots (
                task_id    TEXT PRIMARY KEY,
                state      JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS agent_runs (
                run_id       TEXT PRIMARY KEY,
                user_id      TEXT NOT NULL,
                status       TEXT NOT NULL,
                phase        TEXT NOT NULL DEFAULT '',
                executor_version TEXT NOT NULL DEFAULT 'runtime-v1',
                snapshot     JSONB NOT NULL,
                lease_owner  TEXT NOT NULL DEFAULT '',
                lease_expires_at TIMESTAMP,
                created_at   TIMESTAMP DEFAULT NOW(),
                updated_at   TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS agent_run_events (
                run_id       TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                seq          BIGINT NOT NULL,
                event        TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (run_id, seq)
            );

CREATE TABLE IF NOT EXISTS agent_checkpoints (
                run_id       TEXT PRIMARY KEY REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                checkpoint_version TEXT NOT NULL DEFAULT 'graph-runtime-v1',
                state        JSONB NOT NULL,
                created_at   TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS background_run_queue (
                run_id       TEXT PRIMARY KEY,
                kind         TEXT NOT NULL,
                user_id      TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                status       TEXT NOT NULL DEFAULT 'queued',
                attempts     INT NOT NULL DEFAULT 0,
                lease_owner  TEXT NOT NULL DEFAULT '',
                lease_expires_at TIMESTAMP,
                last_error   TEXT NOT NULL DEFAULT '',
                result       JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                updated_at   TIMESTAMP DEFAULT NOW()
            );

ALTER TABLE background_run_queue ADD COLUMN IF NOT EXISTS result JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE TABLE IF NOT EXISTS background_run_events (
                run_id       TEXT NOT NULL REFERENCES background_run_queue(run_id) ON DELETE CASCADE,
                seq          BIGINT NOT NULL,
                event        TEXT NOT NULL,
                payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at   TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (run_id, seq)
            );

CREATE TABLE IF NOT EXISTS workspace_files (
                file_id       TEXT PRIMARY KEY,
                user_id       TEXT NOT NULL,
                kind          TEXT NOT NULL DEFAULT 'upload',
                filename      TEXT NOT NULL,
                content_type  TEXT NOT NULL DEFAULT 'application/octet-stream',
                sha256        TEXT NOT NULL,
                size_bytes    BIGINT NOT NULL,
                storage_path  TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'staged',
                document_id   TEXT NOT NULL DEFAULT '',
                error         TEXT NOT NULL DEFAULT '',
                metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                updated_at    TIMESTAMP DEFAULT NOW(),
                UNIQUE (user_id, kind, sha256)
            );

CREATE TABLE IF NOT EXISTS chat_history (
                id         SERIAL PRIMARY KEY,
                user_id    TEXT NOT NULL DEFAULT 'default_user',
                session_id TEXT NOT NULL DEFAULT 'default',
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS attachment_contexts (
                attachment_id TEXT NOT NULL,
                user_id       TEXT NOT NULL,
                session_id    TEXT NOT NULL,
                context       JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                updated_at    TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, session_id, attachment_id)
            );

CREATE TABLE IF NOT EXISTS conversation_summaries (
                user_id       TEXT NOT NULL,
                session_id    TEXT NOT NULL DEFAULT 'default',
                version       INT NOT NULL,
                covered_until INT NOT NULL DEFAULT 0,
                summary       TEXT NOT NULL,
                token_count   INT NOT NULL DEFAULT 0,
                coverage_mode TEXT NOT NULL DEFAULT 'legacy',
                compression_count INT NOT NULL DEFAULT 0,
                trigger_reason TEXT NOT NULL DEFAULT '',
                compressed_message_count INT NOT NULL DEFAULT 0,
                tokens_before INT NOT NULL DEFAULT 0,
                tokens_after INT NOT NULL DEFAULT 0,
                structured JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, session_id, version)
            );

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS compression_count INT NOT NULL DEFAULT 0;

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS trigger_reason TEXT NOT NULL DEFAULT '';

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS compressed_message_count INT NOT NULL DEFAULT 0;

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS tokens_before INT NOT NULL DEFAULT 0;

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS tokens_after INT NOT NULL DEFAULT 0;

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS structured JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE TABLE IF NOT EXISTS rag_consistency_jobs (
                id          TEXT PRIMARY KEY,
                operation   TEXT NOT NULL,
                doc_id      TEXT NOT NULL,
                payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
                status      TEXT NOT NULL DEFAULT 'pending',
                attempts    INT NOT NULL DEFAULT 0,
                last_error  TEXT,
                created_at  TIMESTAMP DEFAULT NOW(),
                updated_at  TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS usage_events (
                id            BIGSERIAL PRIMARY KEY,
                user_id       TEXT NOT NULL,
                kind          TEXT NOT NULL,
                input_tokens  BIGINT NOT NULL DEFAULT 0,
                output_tokens BIGINT NOT NULL DEFAULT 0,
                units         BIGINT NOT NULL DEFAULT 0,
                cost          DOUBLE PRECISION NOT NULL DEFAULT 0,
                metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at    TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS quality_feedback_events (
                feedback_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                payload JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            );

CREATE INDEX IF NOT EXISTS idx_quality_feedback_owner_created
                ON quality_feedback_events(owner_id, created_at DESC);

CREATE TABLE IF NOT EXISTS quality_feedback_tombstones (
                feedback_id TEXT PRIMARY KEY REFERENCES quality_feedback_events(feedback_id) ON DELETE CASCADE,
                owner_id TEXT NOT NULL,
                deleted_at TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS quality_cases (
                case_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                payload JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW(),
                UNIQUE(owner_id, fingerprint)
            );

CREATE TABLE IF NOT EXISTS user_skills (
                user_id     TEXT NOT NULL,
                skill_id    TEXT NOT NULL,
                enabled     BOOLEAN NOT NULL DEFAULT TRUE,
                version     TEXT NOT NULL DEFAULT '1.0.0',
                installed_at BIGINT NOT NULL,
                path        TEXT,
                PRIMARY KEY (user_id, skill_id)
            );

CREATE TABLE IF NOT EXISTS long_term_memory (
                id          SERIAL PRIMARY KEY,
                user_id     TEXT NOT NULL DEFAULT 'default_user',
                content     TEXT NOT NULL,
                importance  FLOAT NOT NULL DEFAULT 0.5,
                embedding   JSONB,
                created_at  TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS rag_chunks (
                id          SERIAL PRIMARY KEY,
                doc_hash    TEXT NOT NULL,
                chunk_idx   INT NOT NULL,
                content     TEXT NOT NULL,
                embedding   JSONB,
                created_at  TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS documents (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL,
                doc_type    TEXT NOT NULL DEFAULT 'note',
                source      TEXT NOT NULL DEFAULT 'agent_generated',
                status      TEXT NOT NULL DEFAULT 'active',
                created_by  TEXT NOT NULL DEFAULT 'agent',
                created_at  TIMESTAMP DEFAULT NOW(),
                updated_at  TIMESTAMP DEFAULT NOW()
            );

CREATE TABLE IF NOT EXISTS document_versions (
                id          TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                version     INT NOT NULL,
                content_md  TEXT NOT NULL,
                summary     TEXT,
                metadata    JSONB,
                created_at  TIMESTAMP DEFAULT NOW(),
                UNIQUE(document_id, version)
            );

ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'default_user';

ALTER TABLE chat_history ADD COLUMN IF NOT EXISTS session_id TEXT NOT NULL DEFAULT 'default';

ALTER TABLE conversation_summaries ADD COLUMN IF NOT EXISTS coverage_mode TEXT NOT NULL DEFAULT 'legacy';

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'default_user';

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded_by INT;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS superseded_at TIMESTAMP;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS supersedes JSONB;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS quarantined BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS quarantine_reason TEXT;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS category TEXT NOT NULL DEFAULT 'general';

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS tags JSONB;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS slot_hint TEXT;

ALTER TABLE long_term_memory ADD COLUMN IF NOT EXISTS last_accessed TIMESTAMP;

DO $$
               BEGIN
                 IF EXISTS (
                   SELECT 1
                   FROM pg_constraint
                   WHERE conrelid = 'attachment_contexts'::regclass
                     AND conname = 'attachment_contexts_pkey'
                     AND pg_get_constraintdef(oid) = 'PRIMARY KEY (attachment_id)'
                 ) THEN
                   ALTER TABLE attachment_contexts DROP CONSTRAINT attachment_contexts_pkey;
                   ALTER TABLE attachment_contexts
                     ADD CONSTRAINT attachment_contexts_pkey
                     PRIMARY KEY (user_id, session_id, attachment_id);
                 END IF;
               END
               $$;

CREATE INDEX IF NOT EXISTS chat_history_user_created_idx ON chat_history (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS chat_history_user_session_created_idx ON chat_history (user_id, session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS attachment_contexts_user_session_updated_idx ON attachment_contexts (user_id, session_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS conversation_summaries_user_version_idx ON conversation_summaries (user_id, session_id, version DESC);

CREATE INDEX IF NOT EXISTS rag_consistency_jobs_status_idx ON rag_consistency_jobs (status, updated_at);

CREATE INDEX IF NOT EXISTS usage_events_user_day_idx ON usage_events (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS agent_runs_user_updated_idx ON agent_runs (user_id, updated_at DESC);

ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS lease_owner TEXT NOT NULL DEFAULT '';

ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMP;

CREATE INDEX IF NOT EXISTS agent_runs_lease_idx ON agent_runs (status, lease_expires_at);

CREATE INDEX IF NOT EXISTS agent_run_events_run_seq_idx ON agent_run_events (run_id, seq);

CREATE INDEX IF NOT EXISTS background_run_queue_claim_idx ON background_run_queue (kind, status, created_at);

CREATE INDEX IF NOT EXISTS workspace_files_user_updated_idx ON workspace_files (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS workspace_files_document_idx ON workspace_files (user_id, document_id);

CREATE INDEX IF NOT EXISTS user_skills_user_idx ON user_skills (user_id, installed_at DESC);

CREATE INDEX IF NOT EXISTS long_term_memory_user_id_idx ON long_term_memory (user_id, id);

CREATE INDEX IF NOT EXISTS long_term_memory_user_category_idx ON long_term_memory (user_id, category, id);

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS external_chunk_id TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS doc_id TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS title TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS source_path TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS source_url TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS language TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS domain TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS parent_content TEXT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS parent_chunk_idx INT;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS metadata JSONB;

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS owner_id TEXT NOT NULL DEFAULT 'shared';

ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS visible BOOLEAN NOT NULL DEFAULT TRUE;

CREATE INDEX IF NOT EXISTS rag_chunks_owner_idx ON rag_chunks (owner_id, id);

CREATE UNIQUE INDEX IF NOT EXISTS rag_chunks_external_chunk_id_uidx ON rag_chunks (external_chunk_id);

CREATE INDEX IF NOT EXISTS rag_chunks_source_created_idx ON rag_chunks (source_path, created_at DESC);

CREATE INDEX IF NOT EXISTS rag_chunks_doc_chunk_idx ON rag_chunks (doc_id, chunk_idx);

CREATE INDEX IF NOT EXISTS rag_chunks_logical_source_idx ON rag_chunks ((metadata->>'logical_source_id'));

CREATE INDEX IF NOT EXISTS rag_chunks_section_path_idx ON rag_chunks USING GIN ((metadata->'section_title_path'));

CREATE INDEX IF NOT EXISTS document_versions_document_idx ON document_versions (document_id, version DESC);

ALTER TABLE agent_checkpoints ALTER COLUMN checkpoint_version SET DEFAULT 'graph-runtime-v1';
