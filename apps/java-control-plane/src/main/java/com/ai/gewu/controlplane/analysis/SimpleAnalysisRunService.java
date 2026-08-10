package com.ai.gewu.controlplane.analysis;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.sql.SQLException;
import java.time.Instant;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import com.ai.gewu.controlplane.database.DatabaseProperties;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.EventWrite;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.IdempotencyResult;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.JavaRun;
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
		String normalizedKey = idempotencyKey == null ? "" : idempotencyKey.trim();
		if (!normalizedKey.matches("^[A-Za-z0-9._:-]{8,128}$")) {
			throw new IllegalArgumentException("Idempotency-Key must contain 8-128 safe characters");
		}
		String runId = "run_" + UUID.randomUUID().toString().replace("-", "");
		String leaseOwner = "java_" + UUID.randomUUID().toString().replace("-", "");
		String requestHash = sha256(canonicalJson(Map.of("capability", SCOPE, "input", input)));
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

			if (!result.output().isBlank()) {
				rowVersion[0] = persist(
						prepared, rowVersion[0], "response", Map.of("output", result.output()), emit);
			}
			String checkpointJson = checkpointCodec.canonicalJson(
					result.status(),
					result.nodeStatuses(),
					result.attempts(),
					result.normalizedInput(),
					result.output());
			rowVersion[0] = repository.saveCheckpoint(
					prepared.run().runId(),
					prepared.ownerId(),
					prepared.leaseOwner(),
					rowVersion[0],
					ShadowCheckpointCodec.VERSION,
					checkpointJson);
			Map<String, Object> terminal = new LinkedHashMap<>();
			terminal.put("status", result.status().value());
			terminal.put("checkpoint_hash", result.checkpointHash());
			terminal.put("provider_calls", result.providerCalls());
			rowVersion[0] = persist(prepared, rowVersion[0], "done", terminal, emit);
			rowVersion[0] = repository.transitionStatus(
					prepared.run().runId(),
					prepared.ownerId(),
					prepared.leaseOwner(),
					rowVersion[0],
					RuntimeStatus.RUNNING,
					result.status());
			databaseStatus[0] = result.status();
			repository.completeIdempotency(
					prepared.ownerId(),
					SCOPE,
					prepared.idempotencyKey(),
					prepared.run().runId(),
					result.status(),
					canonicalJson(Map.of(
							"status", result.status().value(),
							"output", result.output(),
							"checkpoint_hash", result.checkpointHash(),
							"provider_calls", result.providerCalls())));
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
			Map<String, Object> envelope = new LinkedHashMap<>();
			envelope.put("run_id", prepared.run().runId());
			envelope.putAll(payload);
			String payloadJson = canonicalJson(envelope);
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

	private void handleExecutionFailure(
			PreparedRun prepared,
			long[] rowVersion,
			RuntimeStatus[] databaseStatus,
			Exception exception,
			java.util.function.Consumer<RunStreamEvent> emit,
			Runnable complete) {
		try {
			if (databaseStatus[0] == RuntimeStatus.RUNNING) {
				rowVersion[0] = persist(
						prepared,
						rowVersion[0],
						"error",
						Map.of("code", "java_runtime_failure"),
						emit);
				rowVersion[0] = repository.transitionStatus(
						prepared.run().runId(),
						prepared.ownerId(),
						prepared.leaseOwner(),
						rowVersion[0],
						RuntimeStatus.RUNNING,
						RuntimeStatus.FAILED);
				repository.completeIdempotency(
						prepared.ownerId(),
						SCOPE,
						prepared.idempotencyKey(),
						prepared.run().runId(),
						RuntimeStatus.FAILED,
						canonicalJson(Map.of("status", "failed", "error", "java_runtime_failure")));
			}
		} catch (Exception suppressed) {
			exception.addSuppressed(suppressed);
		}
		complete.run();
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
