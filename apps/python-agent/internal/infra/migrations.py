"""Minimal versioned PostgreSQL schema migration runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple


class SchemaMigrationError(RuntimeError):
    pass


class SchemaValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SchemaMigration:
    version: int
    name: str
    statements: Tuple[str, ...]


class PostgresSchemaMigrator:
    _CREATE_VERSION_TABLE = """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INT PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TIMESTAMP NOT NULL DEFAULT NOW()
        )
    """

    def __init__(self, connection) -> None:
        self.connection = connection

    def apply(self, migrations: Sequence[SchemaMigration]) -> Tuple[int, ...]:
        ordered = self._validate(migrations)
        applied = self._applied_versions()
        newly_applied = []
        for migration in ordered:
            if migration.version in applied:
                continue
            previous_autocommit = getattr(self.connection, "autocommit", None)
            try:
                if previous_autocommit is not None:
                    self.connection.autocommit = False
                with self.connection.cursor() as cursor:
                    for statement in migration.statements:
                        cursor.execute(statement)
                    cursor.execute(
                        "INSERT INTO schema_migrations (version, name) VALUES (%s, %s)",
                        (migration.version, migration.name),
                    )
                commit = getattr(self.connection, "commit", None)
                if callable(commit):
                    commit()
            except Exception as exc:
                try:
                    self.connection.rollback()
                except Exception:
                    pass
                raise SchemaMigrationError(
                    f"schema migration v{migration.version} ({migration.name}) failed"
                ) from exc
            finally:
                if previous_autocommit is not None:
                    self.connection.autocommit = previous_autocommit
            newly_applied.append(migration.version)
        return tuple(newly_applied)

    def current_version(self) -> int:
        applied = self._applied_versions()
        return max(applied, default=0)

    def _applied_versions(self) -> set[int]:
        with self.connection.cursor() as cursor:
            cursor.execute(self._CREATE_VERSION_TABLE)
            cursor.execute("SELECT version FROM schema_migrations ORDER BY version")
            return {int(row[0]) for row in (cursor.fetchall() or [])}

    @staticmethod
    def _validate(migrations: Iterable[SchemaMigration]) -> Tuple[SchemaMigration, ...]:
        ordered = tuple(sorted(migrations, key=lambda item: item.version))
        versions = [item.version for item in ordered]
        if any(version <= 0 for version in versions):
            raise ValueError("schema migration versions must be positive")
        if len(versions) != len(set(versions)):
            raise ValueError("schema migration versions must be unique")
        if any(not item.name.strip() for item in ordered):
            raise ValueError("schema migration names must not be empty")
        if any(not item.statements for item in ordered):
            raise ValueError("schema migrations must contain statements")
        return ordered


class PostgresSchemaValidator:
    """Read-only validation used after Flyway becomes the schema authority."""

    REQUIRED_COLUMNS = {
        "agent_runs": {
            "run_id",
            "user_id",
            "status",
            "runtime_owner",
            "row_version",
            "writer_version",
            "last_event_seq",
            "lease_owner",
            "lease_expires_at",
        },
        "agent_run_events": {"run_id", "seq", "event", "payload"},
        "agent_checkpoints": {
            "run_id",
            "checkpoint_version",
            "writer_version",
            "state",
        },
        "idempotency_records": {
            "owner_id",
            "scope",
            "idempotency_key",
            "request_hash",
            "run_id",
            "status",
            "response",
        },
    }

    def __init__(self, connection) -> None:
        self.connection = connection

    def validate(self) -> None:
        tables = tuple(sorted(self.REQUIRED_COLUMNS))
        with self.connection.cursor() as cursor:
            cursor.execute(
                """SELECT table_name, column_name
                   FROM information_schema.columns
                   WHERE table_schema = current_schema()
                     AND table_name = ANY(%s)
                   ORDER BY table_name, ordinal_position""",
                (list(tables),),
            )
            rows = cursor.fetchall() or []
            cursor.execute(
                """SELECT column_default
                   FROM information_schema.columns
                   WHERE table_schema = current_schema()
                     AND table_name = 'agent_checkpoints'
                     AND column_name = 'checkpoint_version'"""
            )
            default_row = cursor.fetchone()

        actual = {table: set() for table in tables}
        for table, column in rows:
            if table in actual:
                actual[table].add(str(column))
        missing = {
            table: sorted(columns - actual[table])
            for table, columns in self.REQUIRED_COLUMNS.items()
            if columns - actual[table]
        }
        if missing:
            raise SchemaValidationError(f"PostgreSQL schema missing required columns: {missing}")
        checkpoint_default = str((default_row or [""])[0] or "")
        if "graph-runtime-v1" not in checkpoint_default:
            raise SchemaValidationError(
                "agent_checkpoints.checkpoint_version default must be graph-runtime-v1"
            )
