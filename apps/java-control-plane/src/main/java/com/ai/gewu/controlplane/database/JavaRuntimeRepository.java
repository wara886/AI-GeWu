package com.ai.gewu.controlplane.database;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Timestamp;
import java.time.Duration;
import java.time.Instant;
import java.util.Optional;

import org.springframework.stereotype.Repository;

import com.ai.gewu.controlplane.runtime.RuntimeStateMachine;
import com.ai.gewu.controlplane.runtime.RuntimeStatus;

@Repository
public class JavaRuntimeRepository {

	public static final String WRITER_VERSION = "java-control-plane-v1";

	private final DatabaseProperties properties;
	private final RuntimeStateMachine stateMachine = new RuntimeStateMachine();

	public JavaRuntimeRepository(DatabaseProperties properties) {
		this.properties = properties;
	}

	public JavaRun createRun(
			String runId,
			String ownerId,
			String snapshotJson,
			String leaseOwner,
			Duration leaseDuration) throws SQLException {
		String sql = """
				INSERT INTO agent_runs (
				    run_id, user_id, status, phase, executor_version, snapshot,
				    lease_owner, lease_expires_at, runtime_owner, writer_version
				) VALUES (?, ?, 'created', 'planning', ?, ?::jsonb, ?, ?, 'java', ?)
				RETURNING status, row_version, last_event_seq
				""";
		try (Connection connection = connection(); PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, runId);
			statement.setString(2, ownerId);
			statement.setString(3, WRITER_VERSION);
			statement.setString(4, snapshotJson);
			statement.setString(5, leaseOwner);
			statement.setTimestamp(6, Timestamp.from(Instant.now().plus(leaseDuration)));
			statement.setString(7, WRITER_VERSION);
			try (ResultSet result = statement.executeQuery()) {
				result.next();
				return new JavaRun(
						runId,
						ownerId,
						RuntimeStatus.fromValue(result.getString("status")),
						result.getLong("row_version"),
						result.getLong("last_event_seq"));
			}
		}
	}

	public Optional<JavaRun> findRun(String runId, String ownerId) throws SQLException {
		String sql = """
				SELECT status, row_version, last_event_seq
				FROM agent_runs
				WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
				""";
		try (Connection connection = connection(); PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, runId);
			statement.setString(2, ownerId);
			try (ResultSet result = statement.executeQuery()) {
				if (!result.next()) {
					return Optional.empty();
				}
				return Optional.of(new JavaRun(
						runId,
						ownerId,
						RuntimeStatus.fromValue(result.getString("status")),
						result.getLong("row_version"),
						result.getLong("last_event_seq")));
			}
		}
	}

	public EventWrite appendEvent(
			String runId,
			String ownerId,
			String leaseOwner,
			long expectedRowVersion,
			String event,
			String payloadJson) throws SQLException {
		String claimSql = """
				UPDATE agent_runs
				SET last_event_seq = last_event_seq + 1,
				    row_version = row_version + 1,
				    writer_version = ?,
				    updated_at = NOW()
				WHERE run_id = ?
				  AND user_id = ?
				  AND runtime_owner = 'java'
				  AND lease_owner = ?
				  AND lease_expires_at >= NOW()
				  AND row_version = ?
				RETURNING last_event_seq, row_version
				""";
		String eventSql = """
				INSERT INTO agent_run_events (run_id, seq, event, payload)
				VALUES (?, ?, ?, ?::jsonb)
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				long sequence;
				long rowVersion;
				try (PreparedStatement claim = connection.prepareStatement(claimSql)) {
					claim.setString(1, WRITER_VERSION);
					claim.setString(2, runId);
					claim.setString(3, ownerId);
					claim.setString(4, leaseOwner);
					claim.setLong(5, expectedRowVersion);
					try (ResultSet result = claim.executeQuery()) {
						if (!result.next()) {
							throw new RuntimeWriteRejectedException("append event");
						}
						sequence = result.getLong("last_event_seq");
						rowVersion = result.getLong("row_version");
					}
				}
				try (PreparedStatement insert = connection.prepareStatement(eventSql)) {
					insert.setString(1, runId);
					insert.setLong(2, sequence);
					insert.setString(3, event);
					insert.setString(4, payloadJson);
					insert.executeUpdate();
				}
				connection.commit();
				return new EventWrite(sequence, rowVersion);
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	public long saveCheckpoint(
			String runId,
			String ownerId,
			String leaseOwner,
			long expectedRowVersion,
			String checkpointVersion,
			String stateJson) throws SQLException {
		String claimSql = guardedVersionIncrementSql();
		String checkpointSql = """
				INSERT INTO agent_checkpoints (run_id, checkpoint_version, writer_version, state)
				VALUES (?, ?, ?, ?::jsonb)
				ON CONFLICT (run_id) DO UPDATE SET
				    checkpoint_version = EXCLUDED.checkpoint_version,
				    writer_version = EXCLUDED.writer_version,
				    state = EXCLUDED.state,
				    created_at = NOW()
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				long rowVersion = incrementGuardedVersion(
						connection, claimSql, runId, ownerId, leaseOwner, expectedRowVersion, "save checkpoint");
				try (PreparedStatement checkpoint = connection.prepareStatement(checkpointSql)) {
					checkpoint.setString(1, runId);
					checkpoint.setString(2, checkpointVersion);
					checkpoint.setString(3, WRITER_VERSION);
					checkpoint.setString(4, stateJson);
					checkpoint.executeUpdate();
				}
				connection.commit();
				return rowVersion;
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	public long transitionStatus(
			String runId,
			String ownerId,
			String leaseOwner,
			long expectedRowVersion,
			RuntimeStatus current,
			RuntimeStatus target) throws SQLException {
		stateMachine.transition(current, target);
		String sql = """
				UPDATE agent_runs
				SET status = ?, row_version = row_version + 1, writer_version = ?, updated_at = NOW()
				WHERE run_id = ?
				  AND user_id = ?
				  AND runtime_owner = 'java'
				  AND lease_owner = ?
				  AND lease_expires_at >= NOW()
				  AND row_version = ?
				  AND status = ?
				RETURNING row_version
				""";
		try (Connection connection = connection(); PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, target.value());
			statement.setString(2, WRITER_VERSION);
			statement.setString(3, runId);
			statement.setString(4, ownerId);
			statement.setString(5, leaseOwner);
			statement.setLong(6, expectedRowVersion);
			statement.setString(7, current.value());
			try (ResultSet result = statement.executeQuery()) {
				if (!result.next()) {
					throw new RuntimeWriteRejectedException("transition status");
				}
				return result.getLong("row_version");
			}
		}
	}

	public IdempotencyDecision reserveIdempotency(
			String ownerId,
			String scope,
			String idempotencyKey,
			String requestHash,
			String runId) throws SQLException {
		String insertSql = """
				INSERT INTO idempotency_records (
				    owner_id, scope, idempotency_key, request_hash, run_id, status
				) VALUES (?, ?, ?, ?, ?, 'reserved')
				ON CONFLICT (owner_id, scope, idempotency_key) DO NOTHING
				""";
		String selectSql = """
				SELECT request_hash, run_id, status, response::text
				FROM idempotency_records
				WHERE owner_id = ? AND scope = ? AND idempotency_key = ?
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				boolean created;
				try (PreparedStatement insert = connection.prepareStatement(insertSql)) {
					insert.setString(1, ownerId);
					insert.setString(2, scope);
					insert.setString(3, idempotencyKey);
					insert.setString(4, requestHash);
					insert.setString(5, runId);
					created = insert.executeUpdate() == 1;
				}
				try (PreparedStatement select = connection.prepareStatement(selectSql)) {
					select.setString(1, ownerId);
					select.setString(2, scope);
					select.setString(3, idempotencyKey);
					try (ResultSet result = select.executeQuery()) {
						if (!result.next()) {
							throw new SQLException("idempotency record disappeared after reservation");
						}
						IdempotencyResult outcome = created
								? IdempotencyResult.CREATED
								: requestHash.equals(result.getString("request_hash"))
										? IdempotencyResult.REPLAY
										: IdempotencyResult.CONFLICT;
						IdempotencyDecision decision = new IdempotencyDecision(
								outcome,
								result.getString("run_id"),
								result.getString("status"),
								result.getString("response"));
						connection.commit();
						return decision;
					}
				}
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	private long incrementGuardedVersion(
			Connection connection,
			String sql,
			String runId,
			String ownerId,
			String leaseOwner,
			long expectedRowVersion,
			String operation) throws SQLException {
		try (PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, WRITER_VERSION);
			statement.setString(2, runId);
			statement.setString(3, ownerId);
			statement.setString(4, leaseOwner);
			statement.setLong(5, expectedRowVersion);
			try (ResultSet result = statement.executeQuery()) {
				if (!result.next()) {
					throw new RuntimeWriteRejectedException(operation);
				}
				return result.getLong("row_version");
			}
		}
	}

	private String guardedVersionIncrementSql() {
		return """
				UPDATE agent_runs
				SET row_version = row_version + 1, writer_version = ?, updated_at = NOW()
				WHERE run_id = ?
				  AND user_id = ?
				  AND runtime_owner = 'java'
				  AND lease_owner = ?
				  AND lease_expires_at >= NOW()
				  AND row_version = ?
				RETURNING row_version
				""";
	}

	private Connection connection() throws SQLException {
		if (!properties.isEnabled()) {
			throw new IllegalStateException("Java runtime persistence is disabled");
		}
		return DriverManager.getConnection(
				properties.getUrl(), properties.getUsername(), properties.getPassword());
	}

	public record JavaRun(
			String runId,
			String ownerId,
			RuntimeStatus status,
			long rowVersion,
			long lastEventSequence) {
	}

	public record EventWrite(long sequence, long rowVersion) {
	}

	public enum IdempotencyResult {
		CREATED,
		REPLAY,
		CONFLICT
	}

	public record IdempotencyDecision(
			IdempotencyResult result,
			String runId,
			String status,
			String responseJson) {
	}
}
