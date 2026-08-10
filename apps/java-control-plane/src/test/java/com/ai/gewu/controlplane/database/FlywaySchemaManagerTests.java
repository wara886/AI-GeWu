package com.ai.gewu.controlplane.database;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.InputStream;
import java.security.MessageDigest;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.flywaydb.core.Flyway;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.testcontainers.containers.PostgreSQLContainer;

import com.ai.gewu.controlplane.database.JavaRuntimeRepository.EventWrite;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.IdempotencyResult;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.PendingEvent;
import com.ai.gewu.controlplane.runtime.RuntimeStatus;

class FlywaySchemaManagerTests {

	private static final PostgreSQLContainer<?> POSTGRES =
			new PostgreSQLContainer<>("postgres:15");

	@BeforeAll
	static void startPostgres() {
		POSTGRES.start();
	}

	@AfterAll
	static void stopPostgres() {
		POSTGRES.stop();
	}

	@BeforeEach
	void resetDatabase() throws Exception {
		try (Connection connection = connection(); Statement statement = connection.createStatement()) {
			statement.execute("DROP SCHEMA public CASCADE");
			statement.execute("CREATE SCHEMA public");
		}
	}

	@Test
	void frozenV1MigrationMatchesPythonBaselineDigest() throws Exception {
		try (InputStream sql = getClass().getResourceAsStream("/db/migration/V1__python_baseline.sql")) {
			assertThat(sql).isNotNull();
			String digest = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(sql.readAllBytes()));
			assertThat(digest).isEqualTo("eb072bb07c1fe65e34aa93734646846ca4e222697cd4354b9c402558b7cb9963");
		}
	}

	@Test
	void freshDatabaseAppliesPythonBaselineAndJavaOwnershipMigration() throws Exception {
		new FlywaySchemaManager(properties(DatabaseProperties.Action.MIGRATE, false)).run(null);

		assertThat(queryLong("SELECT COUNT(*) FROM flyway_schema_history WHERE success")).isEqualTo(2);
		assertThat(queryLong("SELECT COUNT(*) FROM information_schema.columns "
				+ "WHERE table_name = 'agent_runs' AND column_name IN "
				+ "('runtime_owner', 'row_version', 'writer_version', 'last_event_seq')"))
				.isEqualTo(4);
		assertThat(queryLong("SELECT COUNT(*) FROM information_schema.table_constraints "
				+ "WHERE table_name = 'idempotency_records' AND constraint_type = 'PRIMARY KEY'"))
				.isEqualTo(1);
	}

	@Test
	void verifiedExistingPythonDatabaseBaselinesAtV1AndBackfillsEventSequence() throws Exception {
		Flyway.configure()
				.dataSource(POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword())
				.locations("classpath:db/migration")
				.target("1")
				.load()
				.migrate();
		try (Connection connection = connection(); Statement statement = connection.createStatement()) {
			statement.execute("DROP TABLE flyway_schema_history");
			statement.execute("INSERT INTO agent_runs "
					+ "(run_id, user_id, status, snapshot) VALUES ('legacy-run', 'owner-a', 'running', '{}')");
			statement.execute("INSERT INTO agent_run_events (run_id, seq, event) "
					+ "VALUES ('legacy-run', 2, 'step_started'), ('legacy-run', 7, 'step_finished')");
		}

		new FlywaySchemaManager(properties(DatabaseProperties.Action.BASELINE, true)).run(null);

		assertThat(queryString("SELECT runtime_owner FROM agent_runs WHERE run_id = 'legacy-run'"))
				.isEqualTo("python");
		assertThat(queryLong("SELECT last_event_seq FROM agent_runs WHERE run_id = 'legacy-run'"))
				.isEqualTo(7);
		assertThat(queryString("SELECT version FROM flyway_schema_history "
				+ "WHERE type = 'BASELINE' ORDER BY installed_rank LIMIT 1"))
				.isEqualTo("1");
		assertThat(queryLong("SELECT COUNT(*) FROM flyway_schema_history WHERE version = '2' AND success"))
				.isEqualTo(1);
	}

	@Test
	void existingDatabaseBaselineRequiresExplicitOperatorConfirmation() {
		assertThatThrownBy(() -> new FlywaySchemaManager(
				properties(DatabaseProperties.Action.BASELINE, false)).run(null))
				.isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("GEWU_DATABASE_BASELINE_CONFIRMED=true");
	}

	@Test
	void existingDatabaseBaselineRejectsIncompatibleCheckpointContract() throws Exception {
		Flyway.configure()
				.dataSource(POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword())
				.locations("classpath:db/migration")
				.target("1")
				.load()
				.migrate();
		try (Connection connection = connection(); Statement statement = connection.createStatement()) {
			statement.execute("DROP TABLE flyway_schema_history");
			statement.execute("ALTER TABLE agent_checkpoints ALTER COLUMN checkpoint_version "
					+ "SET DEFAULT 'runtime-v1'");
		}

		assertThatThrownBy(() -> new FlywaySchemaManager(
				properties(DatabaseProperties.Action.BASELINE, true)).run(null))
				.isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("checkpoint_version default");
	}

	@Test
	void javaWriterRequiresRuntimeOwnerUserLeaseAndExpectedRowVersion() throws Exception {
		DatabaseProperties properties = properties(DatabaseProperties.Action.MIGRATE, false);
		new FlywaySchemaManager(properties).run(null);
		JavaRuntimeRepository repository = new JavaRuntimeRepository(properties);
		repository.createRun(
				"java-run", "owner-a", "{}", "worker-a", Duration.ofMinutes(1));

		EventWrite first = repository.appendEvent(
				"java-run", "owner-a", "worker-a", 0, "step_started", "{}");
		assertThat(first.sequence()).isEqualTo(1);
		assertThat(first.rowVersion()).isEqualTo(1);
		assertThatThrownBy(() -> repository.appendEvent(
				"java-run", "owner-a", "worker-a", 0, "stale", "{}"))
				.isInstanceOf(RuntimeWriteRejectedException.class);
		assertThatThrownBy(() -> repository.appendEvent(
				"java-run", "owner-b", "worker-a", 1, "wrong_owner", "{}"))
				.isInstanceOf(RuntimeWriteRejectedException.class);
		assertThatThrownBy(() -> repository.appendEvent(
				"java-run", "owner-a", "worker-b", 1, "wrong_lease", "{}"))
				.isInstanceOf(RuntimeWriteRejectedException.class);

		long checkpointVersion = repository.saveCheckpoint(
				"java-run", "owner-a", "worker-a", 1, "graph-runtime-v2", "{}");
		assertThat(checkpointVersion).isEqualTo(2);
		long runningVersion = repository.transitionStatus(
				"java-run",
				"owner-a",
				"worker-a",
				2,
				RuntimeStatus.CREATED,
				RuntimeStatus.RUNNING);
		assertThat(runningVersion).isEqualTo(3);
		assertThat(queryString("SELECT writer_version FROM agent_checkpoints WHERE run_id = 'java-run'"))
				.isEqualTo(JavaRuntimeRepository.WRITER_VERSION);
		assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events WHERE run_id = 'java-run'"))
				.isEqualTo(1);
		try (Connection connection = connection(); Statement statement = connection.createStatement()) {
			statement.execute("UPDATE agent_runs SET runtime_owner = 'python' WHERE run_id = 'java-run'");
		}
		assertThatThrownBy(() -> repository.appendEvent(
				"java-run", "owner-a", "worker-a", 3, "wrong_runtime", "{}"))
				.isInstanceOf(RuntimeWriteRejectedException.class);
	}

	@Test
	void eventSequenceRemainsGapFreeUnderOptimisticConcurrency() throws Exception {
		DatabaseProperties properties = properties(DatabaseProperties.Action.MIGRATE, false);
		new FlywaySchemaManager(properties).run(null);
		JavaRuntimeRepository repository = new JavaRuntimeRepository(properties);
		repository.createRun(
				"concurrent-run", "owner-a", "{}", "worker-a", Duration.ofMinutes(1));
		ExecutorService executor = Executors.newFixedThreadPool(6);
		try {
			List<Callable<EventWrite>> writes = new ArrayList<>();
			for (int index = 0; index < 12; index++) {
				int eventIndex = index;
				writes.add(() -> appendWithOptimisticRetry(repository, eventIndex));
			}
			List<Long> sequences = new ArrayList<>();
			for (Future<EventWrite> result : executor.invokeAll(writes)) {
				sequences.add(result.get().sequence());
			}
			sequences.sort(Comparator.naturalOrder());
			assertThat(sequences).containsExactly(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L);
			assertThat(queryLong("SELECT last_event_seq FROM agent_runs WHERE run_id = 'concurrent-run'"))
					.isEqualTo(12);
			assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events WHERE run_id = 'concurrent-run'"))
					.isEqualTo(12);
		} finally {
			executor.shutdownNow();
		}
	}

	@Test
	void idempotencyKeyIsScopedByOwnerAndRejectsChangedPayload() throws Exception {
		DatabaseProperties properties = properties(DatabaseProperties.Action.MIGRATE, false);
		new FlywaySchemaManager(properties).run(null);
		JavaRuntimeRepository repository = new JavaRuntimeRepository(properties);

		assertThat(repository.reserveIdempotency(
				"owner-a", "simple_analysis", "key-1", "hash-a", "run-a").result())
				.isEqualTo(IdempotencyResult.CREATED);
		assertThat(repository.reserveIdempotency(
				"owner-a", "simple_analysis", "key-1", "hash-a", "run-ignored").result())
				.isEqualTo(IdempotencyResult.REPLAY);
		assertThat(repository.reserveIdempotency(
				"owner-a", "simple_analysis", "key-1", "hash-b", "run-ignored").result())
				.isEqualTo(IdempotencyResult.CONFLICT);
		assertThat(repository.reserveIdempotency(
				"owner-b", "simple_analysis", "key-1", "hash-b", "run-b").result())
				.isEqualTo(IdempotencyResult.CREATED);
		assertThat(queryLong("SELECT COUNT(*) FROM idempotency_records WHERE idempotency_key = 'key-1'"))
				.isEqualTo(2);
	}

	@Test
	void terminalWriteRollsBackRunCheckpointEventAndIdempotencyTogether() throws Exception {
		DatabaseProperties properties = properties(DatabaseProperties.Action.MIGRATE, false);
		new FlywaySchemaManager(properties).run(null);
		JavaRuntimeRepository repository = new JavaRuntimeRepository(properties);
		repository.createIdempotentRun(
				"owner-a",
				"simple_analysis",
				"atomic-key",
				"request-hash",
				"atomic-run",
				"{\"input\":\"atomic\"}",
				"worker-a",
				Duration.ofMinutes(1));
		long runningVersion = repository.transitionStatus(
				"atomic-run",
				"owner-a",
				"worker-a",
				0,
				RuntimeStatus.CREATED,
				RuntimeStatus.RUNNING);

		assertThatThrownBy(() -> repository.finalizeRun(
				"atomic-run",
				"owner-a",
				"worker-a",
				runningVersion,
				"simple_analysis",
				"wrong-key",
				RuntimeStatus.COMPLETED,
				"graph-runtime-v2",
				"{}",
				List.of(new PendingEvent("done", "{}")),
				"{}"))
				.isInstanceOf(RuntimeWriteRejectedException.class);

		assertThat(queryString("SELECT status FROM agent_runs WHERE run_id = 'atomic-run'"))
				.isEqualTo("running");
		assertThat(queryLong("SELECT last_event_seq FROM agent_runs WHERE run_id = 'atomic-run'"))
				.isZero();
		assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events WHERE run_id = 'atomic-run'"))
				.isZero();
		assertThat(queryLong("SELECT COUNT(*) FROM agent_checkpoints WHERE run_id = 'atomic-run'"))
				.isZero();
		assertThat(queryString("SELECT status FROM idempotency_records WHERE run_id = 'atomic-run'"))
				.isEqualTo("reserved");
	}

	private EventWrite appendWithOptimisticRetry(JavaRuntimeRepository repository, int eventIndex)
			throws Exception {
		for (int attempt = 0; attempt < 100; attempt++) {
			long rowVersion = repository.findRun("concurrent-run", "owner-a").orElseThrow().rowVersion();
			try {
				return repository.appendEvent(
						"concurrent-run",
						"owner-a",
						"worker-a",
						rowVersion,
						"event_" + eventIndex,
						"{}");
			} catch (RuntimeWriteRejectedException ignored) {
				Thread.onSpinWait();
			}
		}
		throw new IllegalStateException("optimistic event append did not converge");
	}

	private DatabaseProperties properties(DatabaseProperties.Action action, boolean baselineConfirmed) {
		DatabaseProperties properties = new DatabaseProperties();
		properties.setEnabled(true);
		properties.setUrl(POSTGRES.getJdbcUrl());
		properties.setUsername(POSTGRES.getUsername());
		properties.setPassword(POSTGRES.getPassword());
		properties.setAction(action);
		properties.setBaselineConfirmed(baselineConfirmed);
		return properties;
	}

	private Connection connection() throws Exception {
		return DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
	}

	private long queryLong(String sql) throws Exception {
		try (Connection connection = connection();
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(sql)) {
			result.next();
			return result.getLong(1);
		}
	}

	private String queryString(String sql) throws Exception {
		try (Connection connection = connection();
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(sql)) {
			result.next();
			return result.getString(1);
		}
	}
}
