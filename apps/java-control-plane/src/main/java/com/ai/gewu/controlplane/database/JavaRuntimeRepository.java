package com.ai.gewu.controlplane.database;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Timestamp;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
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
		try (Connection connection = connection()) {
			return insertRun(connection, runId, ownerId, snapshotJson, leaseOwner, leaseDuration);
		}
	}

	public IdempotentRunDecision createIdempotentRun(
			String ownerId,
			String scope,
			String idempotencyKey,
			String requestHash,
			String runId,
			String snapshotJson,
			String leaseOwner,
			Duration leaseDuration) throws SQLException {
		String insertIdempotency = """
				INSERT INTO idempotency_records (
				    owner_id, scope, idempotency_key, request_hash, run_id, status
				) VALUES (?, ?, ?, ?, ?, 'reserved')
				ON CONFLICT (owner_id, scope, idempotency_key) DO NOTHING
				""";
		String selectIdempotency = """
				SELECT request_hash, run_id
				FROM idempotency_records
				WHERE owner_id = ? AND scope = ? AND idempotency_key = ?
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				boolean created;
				try (PreparedStatement insert = connection.prepareStatement(insertIdempotency)) {
					insert.setString(1, ownerId);
					insert.setString(2, scope);
					insert.setString(3, idempotencyKey);
					insert.setString(4, requestHash);
					insert.setString(5, runId);
					created = insert.executeUpdate() == 1;
				}
				if (created) {
					JavaRun run = insertRun(
							connection, runId, ownerId, snapshotJson, leaseOwner, leaseDuration);
					connection.commit();
					return new IdempotentRunDecision(IdempotencyResult.CREATED, runId, run);
				}
				try (PreparedStatement select = connection.prepareStatement(selectIdempotency)) {
					select.setString(1, ownerId);
					select.setString(2, scope);
					select.setString(3, idempotencyKey);
					try (ResultSet result = select.executeQuery()) {
						if (!result.next()) {
							throw new SQLException("idempotency record disappeared after conflict");
						}
						String existingRunId = result.getString("run_id");
						IdempotencyResult outcome = requestHash.equals(result.getString("request_hash"))
								? IdempotencyResult.REPLAY
								: IdempotencyResult.CONFLICT;
						connection.commit();
						return new IdempotentRunDecision(outcome, existingRunId, null);
					}
				}
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	private JavaRun insertRun(
			Connection connection,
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
		try (PreparedStatement statement = connection.prepareStatement(sql)) {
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

	public List<RunEvent> listEvents(String runId, String ownerId, long afterSequence) throws SQLException {
		String sql = """
				SELECT event.seq, event.event, event.payload::text
				FROM agent_run_events AS event
				JOIN agent_runs AS run ON run.run_id = event.run_id
				WHERE event.run_id = ?
				  AND run.user_id = ?
				  AND run.runtime_owner = 'java'
				  AND event.seq > ?
				ORDER BY event.seq
				LIMIT 1000
				""";
		try (Connection connection = connection(); PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, runId);
			statement.setString(2, ownerId);
			statement.setLong(3, Math.max(0, afterSequence));
			try (ResultSet result = statement.executeQuery()) {
				List<RunEvent> events = new ArrayList<>();
				while (result.next()) {
					events.add(new RunEvent(
							result.getLong("seq"),
							result.getString("event"),
							result.getString("payload")));
				}
				return List.copyOf(events);
			}
		}
	}

	public void completeIdempotency(
			String ownerId,
			String scope,
			String idempotencyKey,
			String runId,
			RuntimeStatus status,
			String responseJson) throws SQLException {
		String sql = """
				UPDATE idempotency_records
				SET status = ?, response = ?::jsonb, updated_at = NOW()
				WHERE owner_id = ? AND scope = ? AND idempotency_key = ? AND run_id = ?
				""";
		try (Connection connection = connection(); PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, status.value());
			statement.setString(2, responseJson);
			statement.setString(3, ownerId);
			statement.setString(4, scope);
			statement.setString(5, idempotencyKey);
			statement.setString(6, runId);
			if (statement.executeUpdate() != 1) {
				throw new RuntimeWriteRejectedException("complete idempotency record");
			}
		}
	}

	public TerminalWrite finalizeRun(
			String runId,
			String ownerId,
			String leaseOwner,
			long expectedRowVersion,
			String scope,
			String idempotencyKey,
			RuntimeStatus target,
			String checkpointVersion,
			String checkpointJson,
			List<PendingEvent> events,
			String responseJson) throws SQLException {
		stateMachine.transition(RuntimeStatus.RUNNING, target);
		if (events == null || events.isEmpty()) {
			throw new IllegalArgumentException("terminal write requires at least one event");
		}
		String claimSql = """
				UPDATE agent_runs
				SET status = ?,
				    last_event_seq = last_event_seq + ?,
				    row_version = row_version + 1,
				    writer_version = ?,
				    lease_owner = '',
				    lease_expires_at = NULL,
				    updated_at = NOW()
				WHERE run_id = ?
				  AND user_id = ?
				  AND runtime_owner = 'java'
				  AND lease_owner = ?
				  AND lease_expires_at >= NOW()
				  AND row_version = ?
				  AND status = 'running'
				RETURNING last_event_seq, row_version
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				long lastSequence;
				long rowVersion;
				try (PreparedStatement claim = connection.prepareStatement(claimSql)) {
					claim.setString(1, target.value());
					claim.setInt(2, events.size());
					claim.setString(3, WRITER_VERSION);
					claim.setString(4, runId);
					claim.setString(5, ownerId);
					claim.setString(6, leaseOwner);
					claim.setLong(7, expectedRowVersion);
					try (ResultSet result = claim.executeQuery()) {
						if (!result.next()) {
							throw new RuntimeWriteRejectedException("finalize run");
						}
						lastSequence = result.getLong("last_event_seq");
						rowVersion = result.getLong("row_version");
					}
				}

				if (checkpointVersion != null && !checkpointVersion.isBlank()) {
					upsertCheckpoint(connection, runId, checkpointVersion, checkpointJson);
				}

				long firstSequence = lastSequence - events.size() + 1;
				List<RunEvent> committedEvents = new ArrayList<>();
				for (int index = 0; index < events.size(); index++) {
					PendingEvent event = events.get(index);
					long sequence = firstSequence + index;
					insertEvent(connection, runId, sequence, event.event(), event.payloadJson());
					committedEvents.add(new RunEvent(sequence, event.event(), event.payloadJson()));
				}

				updateIdempotency(
						connection, ownerId, scope, idempotencyKey, runId, target, responseJson);
				connection.commit();
				return new TerminalWrite(List.copyOf(committedEvents), rowVersion);
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	public CancelDecision cancelRun(
			String runId,
			String ownerId,
			String scope,
			String eventPayloadJson,
			String responseJson) throws SQLException {
		String selectSql = """
				SELECT status, row_version, last_event_seq
				FROM agent_runs
				WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
				FOR UPDATE
				""";
		String updateSql = """
				UPDATE agent_runs
				SET status = 'cancelled',
				    last_event_seq = last_event_seq + 1,
				    row_version = row_version + 1,
				    writer_version = ?,
				    lease_owner = '',
				    lease_expires_at = NULL,
				    updated_at = NOW()
				WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
				  AND row_version = ? AND status = ?
				RETURNING row_version, last_event_seq
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				RuntimeStatus current;
				long rowVersion;
				long lastSequence;
				try (PreparedStatement select = connection.prepareStatement(selectSql)) {
					select.setString(1, runId);
					select.setString(2, ownerId);
					try (ResultSet result = select.executeQuery()) {
						if (!result.next()) {
							connection.commit();
							return new CancelDecision(CancelResult.NOT_FOUND, null, null);
						}
						current = RuntimeStatus.fromValue(result.getString("status"));
						rowVersion = result.getLong("row_version");
						lastSequence = result.getLong("last_event_seq");
					}
				}
				if (current == RuntimeStatus.CANCELLED) {
					connection.commit();
					return new CancelDecision(
							CancelResult.ALREADY_CANCELLED,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							null);
				}
				if (stateMachine.terminal(current)) {
					connection.commit();
					return new CancelDecision(
							CancelResult.TERMINAL_CONFLICT,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							null);
				}
				stateMachine.transition(current, RuntimeStatus.CANCELLED);
				try (PreparedStatement update = connection.prepareStatement(updateSql)) {
					update.setString(1, WRITER_VERSION);
					update.setString(2, runId);
					update.setString(3, ownerId);
					update.setLong(4, rowVersion);
					update.setString(5, current.value());
					try (ResultSet result = update.executeQuery()) {
						if (!result.next()) {
							throw new RuntimeWriteRejectedException("cancel run");
						}
						rowVersion = result.getLong("row_version");
						lastSequence = result.getLong("last_event_seq");
					}
				}
				insertEvent(connection, runId, lastSequence, "run_cancelled", eventPayloadJson);
				updateIdempotency(
						connection,
						ownerId,
						scope,
						"",
						runId,
						RuntimeStatus.CANCELLED,
						responseJson);
				connection.commit();
				return new CancelDecision(
						CancelResult.CANCELLED,
						new JavaRun(runId, ownerId, RuntimeStatus.CANCELLED, rowVersion, lastSequence),
						new RunEvent(lastSequence, "run_cancelled", eventPayloadJson));
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
			}
		}
	}

	public RecoveryDecision recoverExpiredRun(
			String runId,
			String ownerId,
			String scope,
			String newLeaseOwner,
			Duration leaseDuration,
			String interruptionPayloadJson,
			String interruptionResponseJson) throws SQLException {
		String selectSql = """
				SELECT status, row_version, last_event_seq, lease_expires_at,
				       COALESCE(snapshot->>'input', '') AS input
				FROM agent_runs
				WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
				FOR UPDATE
				""";
		try (Connection connection = connection()) {
			connection.setAutoCommit(false);
			try {
				RuntimeStatus current;
				long rowVersion;
				long lastSequence;
				Timestamp leaseExpiresAt;
				String input;
				try (PreparedStatement select = connection.prepareStatement(selectSql)) {
					select.setString(1, runId);
					select.setString(2, ownerId);
					try (ResultSet result = select.executeQuery()) {
						if (!result.next()) {
							connection.commit();
							return new RecoveryDecision(RecoveryResult.NOT_FOUND, null, "", "");
						}
						current = RuntimeStatus.fromValue(result.getString("status"));
						rowVersion = result.getLong("row_version");
						lastSequence = result.getLong("last_event_seq");
						leaseExpiresAt = result.getTimestamp("lease_expires_at");
						input = result.getString("input");
					}
				}

				if (stateMachine.terminal(current)) {
					connection.commit();
					return new RecoveryDecision(
							RecoveryResult.TERMINAL,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							input,
							"");
				}
				if (current == RuntimeStatus.INTERRUPTED) {
					connection.commit();
					return new RecoveryDecision(
							RecoveryResult.RECONCILIATION_REQUIRED,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							input,
							"");
				}
				if (leaseExpiresAt != null && leaseExpiresAt.toInstant().isAfter(Instant.now())) {
					connection.commit();
					return new RecoveryDecision(
							RecoveryResult.ACTIVE_LEASE,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							input,
							"");
				}

				if (current == RuntimeStatus.CREATED) {
					String reclaimSql = """
							UPDATE agent_runs
							SET lease_owner = ?, lease_expires_at = ?,
							    row_version = row_version + 1, writer_version = ?, updated_at = NOW()
							WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
							  AND status = 'created' AND row_version = ?
							RETURNING row_version, last_event_seq
							""";
					try (PreparedStatement reclaim = connection.prepareStatement(reclaimSql)) {
						reclaim.setString(1, newLeaseOwner);
						reclaim.setTimestamp(2, Timestamp.from(Instant.now().plus(leaseDuration)));
						reclaim.setString(3, WRITER_VERSION);
						reclaim.setString(4, runId);
						reclaim.setString(5, ownerId);
						reclaim.setLong(6, rowVersion);
						try (ResultSet result = reclaim.executeQuery()) {
							if (!result.next()) {
								throw new RuntimeWriteRejectedException("reclaim created run");
							}
							rowVersion = result.getLong("row_version");
							lastSequence = result.getLong("last_event_seq");
						}
					}
					connection.commit();
					return new RecoveryDecision(
							RecoveryResult.RECLAIMED_CREATED,
							new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
							input,
							newLeaseOwner);
				}

				if (current == RuntimeStatus.RUNNING) {
					stateMachine.transition(current, RuntimeStatus.INTERRUPTED);
					String interruptSql = """
							UPDATE agent_runs
							SET status = 'interrupted',
							    last_event_seq = last_event_seq + 1,
							    row_version = row_version + 1,
							    writer_version = ?, lease_owner = '', lease_expires_at = NULL,
							    updated_at = NOW()
							WHERE run_id = ? AND user_id = ? AND runtime_owner = 'java'
							  AND status = 'running' AND row_version = ?
							RETURNING row_version, last_event_seq
							""";
					try (PreparedStatement interrupt = connection.prepareStatement(interruptSql)) {
						interrupt.setString(1, WRITER_VERSION);
						interrupt.setString(2, runId);
						interrupt.setString(3, ownerId);
						interrupt.setLong(4, rowVersion);
						try (ResultSet result = interrupt.executeQuery()) {
							if (!result.next()) {
								throw new RuntimeWriteRejectedException("interrupt expired running run");
							}
							rowVersion = result.getLong("row_version");
							lastSequence = result.getLong("last_event_seq");
						}
					}
					insertEvent(
							connection,
							runId,
							lastSequence,
							"reconciliation_required",
							interruptionPayloadJson);
					updateIdempotency(
							connection,
							ownerId,
							scope,
							"",
							runId,
							RuntimeStatus.INTERRUPTED,
							interruptionResponseJson);
					connection.commit();
					return new RecoveryDecision(
							RecoveryResult.INTERRUPTED_UNKNOWN,
							new JavaRun(
									runId,
									ownerId,
									RuntimeStatus.INTERRUPTED,
									rowVersion,
									lastSequence),
							input,
							"");
				}

				connection.commit();
				return new RecoveryDecision(
						RecoveryResult.UNSUPPORTED_STATE,
						new JavaRun(runId, ownerId, current, rowVersion, lastSequence),
						input,
						"");
			} catch (SQLException | RuntimeException exception) {
				connection.rollback();
				throw exception;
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
				SET status = ?,
				    row_version = row_version + 1,
				    writer_version = ?,
				    lease_owner = CASE WHEN ? THEN '' ELSE lease_owner END,
				    lease_expires_at = CASE WHEN ? THEN NULL ELSE lease_expires_at END,
				    updated_at = NOW()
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
			boolean releaseLease = target != RuntimeStatus.RUNNING;
			statement.setBoolean(3, releaseLease);
			statement.setBoolean(4, releaseLease);
			statement.setString(5, runId);
			statement.setString(6, ownerId);
			statement.setString(7, leaseOwner);
			statement.setLong(8, expectedRowVersion);
			statement.setString(9, current.value());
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

	private void upsertCheckpoint(
			Connection connection,
			String runId,
			String checkpointVersion,
			String checkpointJson) throws SQLException {
		String sql = """
				INSERT INTO agent_checkpoints (run_id, checkpoint_version, writer_version, state)
				VALUES (?, ?, ?, ?::jsonb)
				ON CONFLICT (run_id) DO UPDATE SET
				    checkpoint_version = EXCLUDED.checkpoint_version,
				    writer_version = EXCLUDED.writer_version,
				    state = EXCLUDED.state,
				    created_at = NOW()
				""";
		try (PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, runId);
			statement.setString(2, checkpointVersion);
			statement.setString(3, WRITER_VERSION);
			statement.setString(4, checkpointJson);
			statement.executeUpdate();
		}
	}

	private void insertEvent(
			Connection connection,
			String runId,
			long sequence,
			String event,
			String payloadJson) throws SQLException {
		String sql = """
				INSERT INTO agent_run_events (run_id, seq, event, payload)
				VALUES (?, ?, ?, ?::jsonb)
				""";
		try (PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, runId);
			statement.setLong(2, sequence);
			statement.setString(3, event);
			statement.setString(4, payloadJson);
			statement.executeUpdate();
		}
	}

	private void updateIdempotency(
			Connection connection,
			String ownerId,
			String scope,
			String idempotencyKey,
			String runId,
			RuntimeStatus status,
			String responseJson) throws SQLException {
		boolean selectByRun = idempotencyKey == null || idempotencyKey.isBlank();
		String sql = selectByRun
				? """
						UPDATE idempotency_records
						SET status = ?, response = ?::jsonb, updated_at = NOW()
						WHERE owner_id = ? AND scope = ? AND run_id = ?
						"""
				: """
						UPDATE idempotency_records
						SET status = ?, response = ?::jsonb, updated_at = NOW()
						WHERE owner_id = ? AND scope = ? AND idempotency_key = ? AND run_id = ?
						""";
		try (PreparedStatement statement = connection.prepareStatement(sql)) {
			statement.setString(1, status.value());
			statement.setString(2, responseJson);
			statement.setString(3, ownerId);
			statement.setString(4, scope);
			if (selectByRun) {
				statement.setString(5, runId);
			} else {
				statement.setString(5, idempotencyKey);
				statement.setString(6, runId);
			}
			if (statement.executeUpdate() != 1) {
				throw new RuntimeWriteRejectedException("complete idempotency record");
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

	public record RunEvent(long sequence, String event, String payloadJson) {
	}

	public record PendingEvent(String event, String payloadJson) {
	}

	public record TerminalWrite(List<RunEvent> events, long rowVersion) {
	}

	public enum CancelResult {
		CANCELLED,
		ALREADY_CANCELLED,
		NOT_FOUND,
		TERMINAL_CONFLICT
	}

	public record CancelDecision(CancelResult result, JavaRun run, RunEvent event) {
	}

	public enum RecoveryResult {
		RECLAIMED_CREATED,
		INTERRUPTED_UNKNOWN,
		RECONCILIATION_REQUIRED,
		ACTIVE_LEASE,
		TERMINAL,
		NOT_FOUND,
		UNSUPPORTED_STATE
	}

	public record RecoveryDecision(
			RecoveryResult result,
			JavaRun run,
			String input,
			String leaseOwner) {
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

	public record IdempotentRunDecision(
			IdempotencyResult result,
			String runId,
			JavaRun createdRun) {
	}
}
