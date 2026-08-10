from pathlib import Path
from types import SimpleNamespace

import pytest

from config.config import default_config
from internal.infra.migrations import (
    PostgresSchemaMigrator,
    PostgresSchemaValidator,
    SchemaMigration,
    SchemaMigrationError,
    SchemaValidationError,
)
from internal.infra.infra import CHECKPOINT_DEFAULT_MIGRATION, CHECKPOINT_VERSION_DEFAULT


class Cursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, params=None):
        normalized = " ".join(str(statement).split())
        self.connection.executed.append((normalized, params))
        if self.connection.fail_on and self.connection.fail_on in normalized:
            raise RuntimeError("database detail that must stay internal")
        if normalized.startswith("INSERT INTO schema_migrations"):
            self.connection.applied.add(int(params[0]))

    def fetchall(self):
        return [(version,) for version in sorted(self.connection.applied)]


class Connection:
    def __init__(self, applied=(), fail_on=""):
        self.applied = set(applied)
        self.fail_on = fail_on
        self.executed = []
        self.rollbacks = 0
        self.commits = 0
        self.autocommit = True

    def cursor(self):
        return Cursor(self)

    def rollback(self):
        self.rollbacks += 1

    def commit(self):
        self.commits += 1


def migration(version=1, *statements):
    return SchemaMigration(
        version=version,
        name=f"migration_{version}",
        statements=tuple(statements or (f"CREATE TABLE t{version} (id INT)",)),
    )


def test_migrator_applies_pending_versions_in_order_and_records_them():
    connection = Connection()

    applied = PostgresSchemaMigrator(connection).apply((migration(2), migration(1)))

    assert applied == (1, 2)
    assert connection.applied == {1, 2}
    assert connection.commits == 2
    assert connection.autocommit is True
    inserts = [params for statement, params in connection.executed if statement.startswith("INSERT")]
    assert inserts == [(1, "migration_1"), (2, "migration_2")]


def test_migrator_skips_already_applied_version():
    connection = Connection(applied=(1,))

    applied = PostgresSchemaMigrator(connection).apply((migration(1, "ALTER TABLE hidden ADD x INT"),))

    assert applied == ()
    assert not any("ALTER TABLE hidden" in statement for statement, _params in connection.executed)


def test_migrator_rolls_back_and_exposes_only_migration_identity_on_failure():
    connection = Connection(fail_on="BROKEN")

    with pytest.raises(SchemaMigrationError) as captured:
        PostgresSchemaMigrator(connection).apply((migration(3, "BROKEN SECRET SQL"),))

    assert str(captured.value) == "schema migration v3 (migration_3) failed"
    assert "SECRET" not in str(captured.value)
    assert connection.rollbacks == 1
    assert 3 not in connection.applied


def test_migrator_rejects_duplicate_or_empty_migrations_before_execution():
    connection = Connection()

    with pytest.raises(ValueError, match="unique"):
        PostgresSchemaMigrator(connection).apply((migration(1), migration(1)))
    with pytest.raises(ValueError, match="statements"):
        PostgresSchemaMigrator(connection).apply((
            SchemaMigration(version=2, name="empty", statements=()),
        ))

    assert connection.executed == []


def test_checkpoint_default_migration_repairs_existing_v1_database():
    connection = Connection(applied=(1,))

    applied = PostgresSchemaMigrator(connection).apply((
        migration(1),
        CHECKPOINT_DEFAULT_MIGRATION,
    ))

    assert CHECKPOINT_VERSION_DEFAULT == "graph-runtime-v1"
    assert applied == (2,)
    executed = [statement for statement, _params in connection.executed]
    assert any(
        "ALTER TABLE agent_checkpoints ALTER COLUMN checkpoint_version "
        "SET DEFAULT 'graph-runtime-v1'" in statement
        for statement in executed
    )
    assert connection.applied == {1, 2}


def test_checkpoint_default_migration_matches_frozen_sql_contract():
    repository_root = Path(__file__).resolve().parents[3]
    contract_sql = repository_root.joinpath(
        "contracts/database/v2/normalize-checkpoint-default.sql"
    ).read_text(encoding="utf-8")

    normalize = lambda value: " ".join(value.strip().rstrip(";").split())
    assert normalize(contract_sql) == normalize(CHECKPOINT_DEFAULT_MIGRATION.statements[0])


class ValidationCursor:
    def __init__(self, connection):
        self.connection = connection
        self.query_index = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, params=None):
        normalized = " ".join(str(statement).split())
        self.connection.executed.append((normalized, params))
        self.query_index += 1

    def fetchall(self):
        assert self.query_index == 1
        return [
            (table, column)
            for table, columns in PostgresSchemaValidator.REQUIRED_COLUMNS.items()
            for column in columns
            if (table, column) not in self.connection.omitted_columns
        ]

    def fetchone(self):
        assert self.query_index == 2
        return (self.connection.checkpoint_default,)


class ValidationConnection:
    def __init__(self, *, omitted_columns=(), checkpoint_default="'graph-runtime-v1'::text"):
        self.omitted_columns = set(omitted_columns)
        self.checkpoint_default = checkpoint_default
        self.executed = []

    def cursor(self):
        return ValidationCursor(self)


def test_schema_validator_is_read_only_and_accepts_flyway_v2_contract():
    connection = ValidationConnection()

    PostgresSchemaValidator(connection).validate()

    assert len(connection.executed) == 2
    assert all(statement.startswith("SELECT") for statement, _params in connection.executed)


def test_schema_validator_rejects_missing_columns_and_wrong_checkpoint_default():
    missing = ValidationConnection(omitted_columns={("agent_runs", "runtime_owner")})
    with pytest.raises(SchemaValidationError, match="runtime_owner"):
        PostgresSchemaValidator(missing).validate()

    wrong_default = ValidationConnection(checkpoint_default="'legacy'::text")
    with pytest.raises(SchemaValidationError, match="graph-runtime-v1"):
        PostgresSchemaValidator(wrong_default).validate()


@pytest.mark.parametrize("mode", ("bootstrap", "validate", "disabled"))
def test_schema_mode_accepts_explicit_supported_values(monkeypatch, mode):
    monkeypatch.setenv("GEWU_SCHEMA_MODE", mode.upper())

    assert default_config().schema_mode == mode


def test_schema_mode_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("GEWU_SCHEMA_MODE", "migrate")

    with pytest.raises(ValueError, match="GEWU_SCHEMA_MODE"):
        default_config()


def test_internal_api_secret_requires_32_bytes_when_configured(monkeypatch):
    monkeypatch.setenv("GEWU_INTERNAL_API_SECRET", "too-short")
    with pytest.raises(ValueError, match="32 bytes"):
        default_config()

    monkeypatch.setenv("GEWU_INTERNAL_API_SECRET", "x" * 32)
    assert default_config().internal_api_secret == "x" * 32


def test_infrastructure_schema_mode_selects_only_one_authority(monkeypatch):
    from internal.infra.infra import Infrastructure

    infrastructure = Infrastructure.__new__(Infrastructure)
    infrastructure.cfg = SimpleNamespace(schema_mode="bootstrap")
    infrastructure._pg = ValidationConnection()
    bootstrap_calls = []
    monkeypatch.setattr(infrastructure, "_init_pg_schema", lambda: bootstrap_calls.append(True))

    infrastructure._apply_pg_schema_mode()
    assert bootstrap_calls == [True]
    assert infrastructure._pg.executed == []

    infrastructure.cfg.schema_mode = "validate"
    infrastructure._apply_pg_schema_mode()
    assert all(statement.startswith("SELECT") for statement, _ in infrastructure._pg.executed)

    before = list(infrastructure._pg.executed)
    infrastructure.cfg.schema_mode = "disabled"
    infrastructure._apply_pg_schema_mode()
    assert infrastructure._pg.executed == before
