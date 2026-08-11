package com.ai.gewu.controlplane.analysis;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.sql.SQLException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.UUID;

import com.ai.gewu.controlplane.database.DatabaseProperties;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.EventWrite;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.IdempotencyResult;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.JavaRun;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.PendingEvent;
import com.ai.gewu.controlplane.runtime.AiProvider;
import com.ai.gewu.controlplane.runtime.RuntimeStatus;
import com.ai.gewu.controlplane.runtime.ShadowCheckpointCodec;
import com.ai.gewu.controlplane.runtime.ShadowOptions;
import com.ai.gewu.controlplane.runtime.ShadowResult;
import com.ai.gewu.controlplane.runtime.SimpleAnalysisShadowRuntime;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;
import reactor.core.scheduler.Schedulers;
import tools.jackson.databind.ObjectMapper;

@Service
public class SimpleAnalysisRunService {

	public static final String SCOPE = "simple_analysis";

	private final SimpleAnalysisProperties properties;
	private final DatabaseProperties databaseProperties;
	private final JavaRuntimeRepository repository;
	private final SimpleAnalysisShadowRuntime runtime;
	private final ShadowCheckpointCodec checkpointCodec;
	private final PythonAiProvider providerFactory;
	private final ObjectMapper objectMapper;

	public SimpleAnalysisRunService(
			SimpleAnalysisProperties properties,
			DatabaseProperties databaseProperties,
			JavaRuntimeRepository repository,
			SimpleAnalysisShadowRuntime runtime,
			ShadowCheckpointCodec checkpointCodec,
			PythonAiProvider providerFactory,
			ObjectMapper objectMapper) {
		this.properties = properties;
		this.databaseProperties = databaseProperties;
		this.repository = repository;
		this.runtime = runtime;
		this.checkpointCodec = checkpointCodec;
		this.providerFactory = providerFactory;
		this.objectMapper = objectMapper;
	}

	public PreparedRun prepare(String ownerId, String input, String idempotencyKey) throws SQLException {
		ensureEnabled();
		if (!properties.admits(ownerId)) {
			throw new SimpleAnalysisCanaryRejectedException();
		}
		String normalizedKey = idempotencyKey == null ? "" : idempotencyKey.trim();
		if (!normalizedKey.matches("^[A-Za-z0-9._:-]{8,128}$")) {
			throw new IllegalArgumentException("Idempotency-Key must contain 8-128 safe characters");
		}
		String runId = "run_" + UUID.randomUUID().toString().replace("-", "");
		String leaseOwner = "java_" + UUID.randomUUID().toString().replace("-", "");
		String requestHash = requestHash(input);
		String snapshot = canonicalJson(Map.of(
				"capability", SCOPE,
				"input", input,
				"created_at", Instant.now().toString()));
		var decision = repository.createIdempotentRun(
				ownerId,
				SCOPE,
				normalizedKey,
				requestHash,
				runId,
				snapshot,
				leaseOwner,
				properties.leaseDuration());
		if (decision.result() == IdempotencyResult.CONFLICT) {
			throw new IdempotencyConflictException(decision.runId());
		}
		if (decision.result() == IdempotencyResult.REPLAY) {
			JavaRun existing = repository.findRun(decision.runId(), ownerId)
					.orElseThrow(() -> new IllegalStateException("idempotent Java run is missing"));
			return new PreparedRun(existing, ownerId, input, normalizedKey, "", true);
		}
		return new PreparedRun(
				decision.createdRun(), ownerId, input, normalizedKey, leaseOwner, false);
	}

	public Flux<RunStreamEvent> stream(PreparedRun prepared) {
		if (prepared.replay()) {
			return Flux.defer(() -> {
				try {
					return Flux.fromIterable(repository.listEvents(
							prepared.run().runId(), prepared.ownerId(), 0))
							.map(event -> new RunStreamEvent(
									event.sequence(), event.event(), event.payloadJson()));
				} catch (SQLException exception) {
					return Flux.error(exception);
				}
			});
		}
		return Flux.create(sink -> Schedulers.boundedElastic().schedule(
				() -> execute(prepared, sink::next, sink::complete)));
	}

	public JavaRun findRun(String runId, String ownerId) throws SQLException {
		ensureEnabled();
		return repository.findRun(runId, ownerId).orElse(null);
	}

	public List<RunStreamEvent> listEvents(String runId, String ownerId, long afterSequence)
			throws SQLException {
		ensureEnabled();
		return repository.listEvents(runId, ownerId, afterSequence).stream()
				.map(event -> new RunStreamEvent(event.sequence(), event.event(), event.payloadJson()))
				.toList();
	}

	private void execute(
			PreparedRun prepared,
			java.util.function.Consumer<RunStreamEvent> emit,
			Runnable complete) {
		long[] rowVersion = {prepared.run().rowVersion()};
		RuntimeStatus[] databaseStatus = {RuntimeStatus.CREATED};
		try {
			rowVersion[0] = repository.transitionStatus(
					prepared.run().runId(),
					prepared.ownerId(),
					prepared.leaseOwner(),
					rowVersion[0],
					RuntimeStatus.CREATED,
					RuntimeStatus.RUNNING);
			databaseStatus[0] = RuntimeStatus.RUNNING;
			AiProvider provider = providerFactory.forRun(prepared.run().runId());
			ShadowResult result = runtime.execute(
					prepared.input(),
					provider,
					ShadowOptions.fresh(properties.maxAttempts()),
					event -> rowVersion[0] = persistRuntimeEvent(prepared, rowVersion[0], event, emit));

			String checkpointJson = checkpointCodec.canonicalJson(
					result.status(),
					result.nodeStatuses(),
					result.attempts(),
					result.normalizedInput(),
					result.output());
			Map<String, Object> terminal = new LinkedHashMap<>();
			terminal.put("status", result.status().value());
			terminal.put("checkpoint_hash", result.checkpointHash());
			terminal.put("provider_calls", result.providerCalls());
			List<PendingEvent> terminalEvents = new ArrayList<>();
			if (!result.output().isBlank()) {
				terminalEvents.add(new PendingEvent(
						"response", eventPayload(prepared, Map.of("output", result.output()))));
			}
			terminalEvents.add(new PendingEvent("done", eventPayload(prepared, terminal)));
			String idempotencyResponse = canonicalJson(Map.of(
					"status", result.status().value(),
					"output", result.output(),
					"checkpoint_hash", result.checkpointHash(),
					"provider_calls", result.providerCalls()));
			var terminalWrite = repository.finalizeRun(
					prepared.run().runId(),
					prepared.ownerId(),
					prepared.leaseOwner(),
					rowVersion[0],
					SCOPE,
					prepared.idempotencyKey(),
					result.status(),
					ShadowCheckpointCodec.VERSION,
					checkpointJson,
					terminalEvents,
					idempotencyResponse);
			rowVersion[0] = terminalWrite.rowVersion();
			databaseStatus[0] = result.status();
			emitCommitted(terminalWrite.events(), emit);
			complete.run();
		} catch (Exception exception) {
			handleExecutionFailure(prepared, rowVersion, databaseStatus, exception, emit, complete);
		}
	}

	private long persistRuntimeEvent(
			PreparedRun prepared,
			long rowVersion,
			String runtimeEvent,
			java.util.function.Consumer<RunStreamEvent> emit) {
		String[] parts = runtimeEvent.split(":", 2);
		Map<String, Object> payload = new LinkedHashMap<>();
		if (parts.length == 2) {
			payload.put("detail", parts[1]);
		}
		return persist(prepared, rowVersion, parts[0], payload, emit);
	}

	private long persist(
			PreparedRun prepared,
			long rowVersion,
			String event,
			Map<String, ?> payload,
			java.util.function.Consumer<RunStreamEvent> emit) {
		try {
			String payloadJson = eventPayload(prepared, payload);
			EventWrite write = repository.appendEvent(
					prepared.run().runId(),
					prepared.ownerId(),
					prepared.leaseOwner(),
					rowVersion,
					event,
					payloadJson);
			emit.accept(new RunStreamEvent(write.sequence(), event, payloadJson));
			return write.rowVersion();
		} catch (SQLException exception) {
			throw new IllegalStateException("cannot persist Java runtime event", exception);
		}
	}

	private String eventPayload(PreparedRun prepared, Map<String, ?> payload) {
		Map<String, Object> envelope = new LinkedHashMap<>();
		envelope.put("run_id", prepared.run().runId());
		envelope.putAll(payload);
		return canonicalJson(envelope);
	}

	private void emitCommitted(
			List<JavaRuntimeRepository.RunEvent> events,
			java.util.function.Consumer<RunStreamEvent> emit) {
		for (var event : events) {
			emit.accept(new RunStreamEvent(event.sequence(), event.event(), event.payloadJson()));
		}
	}

	private void handleExecutionFailure(
			PreparedRun prepared,
			long[] rowVersion,
			RuntimeStatus[] databaseStatus,
			Exception exception,
			java.util.function.Consumer<RunStreamEvent> emit,
			Runnable complete) {
		try {
			if (databaseStatus[0] == RuntimeStatus.RUNNING) {
				String errorPayload = eventPayload(
						prepared, Map.of("code", "java_runtime_failure"));
				var terminalWrite = repository.finalizeRun(
						prepared.run().runId(),
						prepared.ownerId(),
						prepared.leaseOwner(),
						rowVersion[0],
						SCOPE,
						prepared.idempotencyKey(),
						RuntimeStatus.FAILED,
						"",
						"",
						List.of(new PendingEvent("error", errorPayload)),
						canonicalJson(Map.of("status", "failed", "error", "java_runtime_failure")));
				rowVersion[0] = terminalWrite.rowVersion();
				databaseStatus[0] = RuntimeStatus.FAILED;
				emitCommitted(terminalWrite.events(), emit);
			}
		} catch (Exception suppressed) {
			exception.addSuppressed(suppressed);
		}
		complete.run();
	}

	public JavaRuntimeRepository.CancelDecision cancel(String runId, String ownerId)
			throws SQLException {
		ensureEnabled();
		return repository.cancelRun(
				runId,
				ownerId,
				SCOPE,
				canonicalJson(Map.of("run_id", runId, "status", "cancelled")),
				canonicalJson(Map.of("status", "cancelled")));
	}

	public JavaRuntimeRepository.RecoveryDecision recover(String runId, String ownerId)
			throws SQLException {
		ensureEnabled();
		String leaseOwner = "java_recovery_" + UUID.randomUUID().toString().replace("-", "");
		var decision = repository.recoverExpiredRun(
				runId,
				ownerId,
				SCOPE,
				leaseOwner,
				properties.leaseDuration(),
				canonicalJson(Map.of(
						"run_id", runId,
						"code", "lease_expired_outcome_unknown")),
				canonicalJson(Map.of(
						"status", "interrupted",
						"error", "lease_expired_outcome_unknown")));
		if (decision.result() == JavaRuntimeRepository.RecoveryResult.RECLAIMED_CREATED) {
			PreparedRun prepared = new PreparedRun(
					decision.run(), ownerId, decision.input(), "", decision.leaseOwner(), false);
			Schedulers.boundedElastic().schedule(
					() -> execute(prepared, ignored -> { }, () -> { }));
		}
		return decision;
	}

	private void ensureEnabled() {
		if (!properties.enabled() || !databaseProperties.isEnabled()) {
			throw new SimpleAnalysisDisabledException();
		}
	}

	private String canonicalJson(Object value) {
		try {
			return objectMapper.writeValueAsString(value);
		} catch (Exception exception) {
			throw new IllegalStateException("cannot serialize simple analysis payload", exception);
		}
	}

	private String requestHash(String input) {
		var request = new TreeMap<String, Object>();
		request.put("capability", SCOPE);
		request.put("input", input);
		return sha256(canonicalJson(request));
	}

	private String sha256(String value) {
		try {
			return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
					.digest(value.getBytes(StandardCharsets.UTF_8)));
		} catch (Exception exception) {
			throw new IllegalStateException("SHA-256 is unavailable", exception);
		}
	}

	public record PreparedRun(
			JavaRun run,
			String ownerId,
			String input,
			String idempotencyKey,
			String leaseOwner,
			boolean replay) {
	}

	public record RunStreamEvent(long sequence, String event, String dataJson) {
	}

	public static final class SimpleAnalysisDisabledException extends RuntimeException {
	}

	public static final class SimpleAnalysisCanaryRejectedException extends RuntimeException {
	}

	public static final class IdempotencyConflictException extends RuntimeException {
		private final String existingRunId;

		public IdempotencyConflictException(String existingRunId) {
			super("Idempotency-Key is already used for a different request");
			this.existingRunId = existingRunId;
		}

		public String existingRunId() {
			return existingRunId;
		}
	}
}
