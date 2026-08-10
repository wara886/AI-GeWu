package com.ai.gewu.controlplane.analysis;

import java.security.Principal;
import java.time.Duration;
import java.util.Map;

import com.ai.gewu.controlplane.analysis.SimpleAnalysisRunService.IdempotencyConflictException;
import com.ai.gewu.controlplane.analysis.SimpleAnalysisRunService.PreparedRun;
import com.ai.gewu.controlplane.analysis.SimpleAnalysisRunService.SimpleAnalysisCanaryRejectedException;
import com.ai.gewu.controlplane.analysis.SimpleAnalysisRunService.SimpleAnalysisDisabledException;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.CancelResult;
import com.ai.gewu.controlplane.database.JavaRuntimeRepository.RecoveryResult;
import com.ai.gewu.controlplane.security.OwnerContextResolver;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

@RestController
public class SimpleAnalysisController {

	private final SimpleAnalysisRunService service;
	private final OwnerContextResolver ownerResolver;

	public SimpleAnalysisController(
			SimpleAnalysisRunService service, OwnerContextResolver ownerResolver) {
		this.service = service;
		this.ownerResolver = ownerResolver;
	}

	@PostMapping(
			value = "/api/v2/agent-runs/simple-analysis/stream",
			produces = MediaType.TEXT_EVENT_STREAM_VALUE)
	public Mono<ResponseEntity<Flux<ServerSentEvent<String>>>> stream(
			@Valid @RequestBody SimpleAnalysisRequest request,
			@RequestHeader("Idempotency-Key") String idempotencyKey,
			ServerWebExchange exchange) {
		return authenticatedOwner(exchange)
				.flatMap(authenticated -> Mono.fromCallable(() -> {
					var owner = ownerResolver.resolve(exchange, authenticated);
					return service.prepare(owner.ownerId(), request.input(), idempotencyKey);
				}).subscribeOn(Schedulers.boundedElastic()))
				.map(prepared -> response(prepared, service.stream(prepared)))
				.onErrorMap(SimpleAnalysisDisabledException.class, ignored ->
						new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "simple analysis is disabled"))
				.onErrorMap(SimpleAnalysisCanaryRejectedException.class, ignored ->
						new ResponseStatusException(
								HttpStatus.SERVICE_UNAVAILABLE,
								"owner is not admitted to the Java canary"))
				.onErrorMap(IdempotencyConflictException.class, conflict ->
						new ResponseStatusException(
								HttpStatus.CONFLICT,
								"Idempotency-Key conflicts with run " + conflict.existingRunId()))
				.onErrorMap(IllegalArgumentException.class, invalid ->
						new ResponseStatusException(HttpStatus.BAD_REQUEST, invalid.getMessage()));
	}

	@GetMapping("/api/v2/agent-runs/{runId}")
	public Mono<ResponseEntity<Object>> getRun(
			@PathVariable String runId, ServerWebExchange exchange) {
		return authenticatedOwner(exchange)
				.flatMap(authenticated -> Mono.fromCallable(() -> {
					var owner = ownerResolver.resolve(exchange, authenticated);
					return service.findRun(runId, owner.ownerId());
				}).subscribeOn(Schedulers.boundedElastic()))
				.map(run -> run == null
						? ResponseEntity.<Object>notFound().build()
						: ResponseEntity.ok((Object) Map.of(
								"run_id", run.runId(),
								"status", run.status().value(),
								"row_version", run.rowVersion(),
								"last_event_seq", run.lastEventSequence())))
				.defaultIfEmpty(ResponseEntity.<Object>notFound().build())
				.onErrorMap(SimpleAnalysisDisabledException.class, ignored ->
						new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "simple analysis is disabled"));
	}

	@GetMapping("/api/v2/agent-runs/{runId}/events")
	public Mono<ResponseEntity<Object>> getEvents(
			@PathVariable String runId,
			@RequestParam(defaultValue = "0") long afterSeq,
			ServerWebExchange exchange) {
		return authenticatedOwner(exchange)
				.flatMap(authenticated -> Mono.fromCallable(() -> {
					var owner = ownerResolver.resolve(exchange, authenticated);
					if (service.findRun(runId, owner.ownerId()) == null) {
						return null;
					}
					return service.listEvents(runId, owner.ownerId(), afterSeq);
				}).subscribeOn(Schedulers.boundedElastic()))
				.map(events -> events == null
						? ResponseEntity.<Object>notFound().build()
						: ResponseEntity.ok((Object) Map.of("run_id", runId, "events", events)))
				.defaultIfEmpty(ResponseEntity.<Object>notFound().build())
				.onErrorMap(SimpleAnalysisDisabledException.class, ignored ->
						new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "simple analysis is disabled"));
	}

	@PostMapping("/api/v2/agent-runs/{runId}/cancel")
	public Mono<ResponseEntity<Object>> cancel(
			@PathVariable String runId, ServerWebExchange exchange) {
		return authenticatedOwner(exchange)
				.flatMap(authenticated -> Mono.fromCallable(() -> {
					var owner = ownerResolver.resolve(exchange, authenticated);
					return service.cancel(runId, owner.ownerId());
				}).subscribeOn(Schedulers.boundedElastic()))
				.map(decision -> {
					if (decision.result() == CancelResult.NOT_FOUND) {
						return ResponseEntity.<Object>notFound().build();
					}
					if (decision.result() == CancelResult.TERMINAL_CONFLICT) {
						return ResponseEntity.status(HttpStatus.CONFLICT).body((Object) Map.of(
								"run_id", runId,
								"status", decision.run().status().value(),
								"error", "terminal_run_cannot_be_cancelled"));
					}
					return ResponseEntity.ok((Object) Map.of(
							"run_id", runId,
							"status", "cancelled",
							"already_cancelled", decision.result() == CancelResult.ALREADY_CANCELLED));
				})
				.onErrorMap(SimpleAnalysisDisabledException.class, ignored ->
						new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "simple analysis is disabled"));
	}

	@PostMapping("/api/v2/agent-runs/{runId}/recover")
	public Mono<ResponseEntity<Object>> recover(
			@PathVariable String runId, ServerWebExchange exchange) {
		return authenticatedOwner(exchange)
				.flatMap(authenticated -> Mono.fromCallable(() -> {
					var owner = ownerResolver.resolve(exchange, authenticated);
					return service.recover(runId, owner.ownerId());
				}).subscribeOn(Schedulers.boundedElastic()))
				.map(decision -> recoveryResponse(runId, decision.result(), decision.run()))
				.onErrorMap(SimpleAnalysisDisabledException.class, ignored ->
						new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "simple analysis is disabled"));
	}

	private ResponseEntity<Object> recoveryResponse(
			String runId,
			RecoveryResult result,
			com.ai.gewu.controlplane.database.JavaRuntimeRepository.JavaRun run) {
		return switch (result) {
			case NOT_FOUND -> ResponseEntity.notFound().build();
			case ACTIVE_LEASE -> ResponseEntity.status(HttpStatus.CONFLICT).body(Map.of(
					"run_id", runId, "status", run.status().value(), "error", "lease_is_active"));
			case UNSUPPORTED_STATE -> ResponseEntity.status(HttpStatus.CONFLICT).body(Map.of(
					"run_id", runId, "status", run.status().value(), "error", "unsupported_state"));
			case RECLAIMED_CREATED -> ResponseEntity.accepted().body(Map.of(
					"run_id", runId, "status", "created", "recovery", "started"));
			case INTERRUPTED_UNKNOWN, RECONCILIATION_REQUIRED -> ResponseEntity.ok(Map.of(
					"run_id", runId,
					"status", "interrupted",
					"recovery", "reconciliation_required"));
			case TERMINAL -> ResponseEntity.ok(Map.of(
					"run_id", runId, "status", run.status().value(), "recovery", "not_required"));
		};
	}

	private ResponseEntity<Flux<ServerSentEvent<String>>> response(
			PreparedRun prepared, Flux<SimpleAnalysisRunService.RunStreamEvent> stream) {
		Flux<ServerSentEvent<String>> body = stream.map(event -> ServerSentEvent.<String>builder()
				.id(prepared.run().runId() + ":" + event.sequence())
				.event(event.event())
				.data(event.dataJson())
				.retry(Duration.ofSeconds(2))
				.build());
		return ResponseEntity.ok()
				.header("X-Task-ID", prepared.run().runId())
				.header("X-Runtime-Owner", "java")
				.header("X-Idempotent-Replay", Boolean.toString(prepared.replay()))
				.header(HttpHeaders.CACHE_CONTROL, "no-cache")
				.header("X-Accel-Buffering", "no")
				.contentType(MediaType.TEXT_EVENT_STREAM)
				.body(body);
	}

	private Mono<String> authenticatedOwner(ServerWebExchange exchange) {
		return exchange.getPrincipal()
				.map(Principal::getName)
				.defaultIfEmpty("");
	}

	public record SimpleAnalysisRequest(
			@NotBlank @Size(max = 12000) String input) {
	}
}
