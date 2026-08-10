ALTER TABLE agent_runs
    ADD COLUMN runtime_owner TEXT NOT NULL DEFAULT 'python',
    ADD COLUMN row_version BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN writer_version TEXT NOT NULL DEFAULT 'python-runtime-v1',
    ADD COLUMN last_event_seq BIGINT NOT NULL DEFAULT 0;

ALTER TABLE agent_runs
    ADD CONSTRAINT agent_runs_runtime_owner_check
        CHECK (runtime_owner IN ('python', 'java')),
    ADD CONSTRAINT agent_runs_row_version_check
        CHECK (row_version >= 0),
    ADD CONSTRAINT agent_runs_last_event_seq_check
        CHECK (last_event_seq >= 0);

UPDATE agent_runs AS run
SET last_event_seq = COALESCE((
    SELECT MAX(event.seq)
    FROM agent_run_events AS event
    WHERE event.run_id = run.run_id
), 0);

ALTER TABLE agent_checkpoints
    ADD COLUMN writer_version TEXT NOT NULL DEFAULT 'python-runtime-v1';

CREATE TABLE idempotency_records (
    owner_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    response JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMP NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, scope, idempotency_key)
);

CREATE INDEX idempotency_records_run_idx
    ON idempotency_records (run_id);
