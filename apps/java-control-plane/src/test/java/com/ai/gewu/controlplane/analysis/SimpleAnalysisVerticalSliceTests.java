package com.ai.gewu.controlplane.analysis;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.time.Duration;
import java.util.HexFormat;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import com.ai.gewu.controlplane.database.JavaRuntimeRepository;
import com.ai.gewu.controlplane.runtime.RuntimeStatus;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.testcontainers.containers.PostgreSQLContainer;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class SimpleAnalysisVerticalSliceTests {

	private static final PostgreSQLContainer<?> POSTGRES = startPostgres();
	private static final FakePythonAi PYTHON_AI = FakePythonAi.start();
	private static final String INTERNAL_TOKEN = "vertical-slice-internal-secret-at-least-32-bytes";
	private static final String SESSION = "anonymous-session-fixture";

	@DynamicPropertySource
	static void properties(DynamicPropertyRegistry registry) {
		registry.add("gewu.database.enabled", () -> "true");
		registry.add("gewu.database.url", POSTGRES::getJdbcUrl);
		registry.add("gewu.database.username", POSTGRES::getUsername);
		registry.add("gewu.database.password", POSTGRES::getPassword);
		registry.add("gewu.database.action", () -> "migrate");
		registry.add("gewu.runtime.simple-analysis.enabled", () -> "true");
		registry.add("gewu.runtime.simple-analysis.internal-token", () -> INTERNAL_TOKEN);
		registry.add("gewu.runtime.simple-analysis.max-attempts", () -> "2");
		registry.add("gewu.runtime.simple-analysis.canary-percent", () -> "100");
		registry.add("gewu.python.base-url", PYTHON_AI::baseUrl);
	}

	@LocalServerPort
	private int port;
	@Autowired
	private JavaRuntimeRepository repository;
	private final HttpClient client = HttpClient.newBuilder()
			.connectTimeout(Duration.ofSeconds(3))
			.build();
	private final ObjectMapper objectMapper = new ObjectMapper();

	@AfterAll
	static void stopDependencies() {
		PYTHON_AI.close();
		POSTGRES.stop();
	}

	@Test
	void executesJavaOwnedRunStreamsSseAndSupportsIdempotentReplay() throws Exception {
		int callsBefore = PYTHON_AI.calls();
		HttpResponse<String> first = post("slice-key-success", "Analyze Agent Runtime");

		assertThat(first.statusCode()).isEqualTo(200);
		assertThat(first.headers().firstValue("X-Runtime-Owner")).contains("java");
		assertThat(first.headers().firstValue("X-Idempotent-Replay")).contains("false");
		String runId = first.headers().firstValue("X-Task-ID").orElseThrow();
		assertThat(first.body()).contains("event:run_started");
		assertThat(first.body()).contains("event:node_started");
		assertThat(first.body()).contains("event:response");
		assertThat(first.body()).contains("event:done");
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(1);
		assertDatabaseRun(runId, "completed", 1);
		assertThat(queryString("SELECT request_hash FROM idempotency_records WHERE run_id = '"
				+ runId + "'"))
				.isEqualTo("b7f56e55bf7fdb87f076d9356cc2b0f924c39d665d5059d1c0d486ec9f5848b2");

		HttpResponse<String> replay = post("slice-key-success", "Analyze Agent Runtime");
		assertThat(replay.statusCode()).isEqualTo(200);
		assertThat(replay.headers().firstValue("X-Task-ID")).contains(runId);
		assertThat(replay.headers().firstValue("X-Idempotent-Replay")).contains("true");
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(1);

		HttpResponse<String> conflict = post("slice-key-success", "Different request");
		assertThat(conflict.statusCode()).isEqualTo(409);
	}

	@Test
	void retriesOnlySafeFailuresAndInterruptsUnknownProviderOutcome() throws Exception {
		int callsBefore = PYTHON_AI.calls();
		HttpResponse<String> retried = post("slice-key-retry", "retry once");
		String retriedRun = retried.headers().firstValue("X-Task-ID").orElseThrow();
		assertThat(retried.body()).contains("event:retry_scheduled");
		assertDatabaseRun(retriedRun, "completed", 2);

		HttpResponse<String> unknown = post("slice-key-unknown", "unknown outcome");
		String unknownRun = unknown.headers().firstValue("X-Task-ID").orElseThrow();
		assertThat(unknown.body()).contains("event:reconciliation_required");
		assertThat(unknown.body()).doesNotContain("event:retry_scheduled");
		assertDatabaseRun(unknownRun, "interrupted", 1);
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(3);
	}

	@Test
	void runAndEventReadsAreOwnerScoped() throws Exception {
		HttpResponse<String> created = post("slice-key-owner", "owner scoped run");
		String runId = created.headers().firstValue("X-Task-ID").orElseThrow();

		HttpResponse<String> owned = get("/api/v2/agent-runs/" + runId, SESSION);
		assertThat(owned.statusCode()).isEqualTo(200);
		JsonNode body = objectMapper.readTree(owned.body());
		assertThat(body.path("status").asText()).isEqualTo("completed");
		HttpResponse<String> events = get(
				"/api/v2/agent-runs/" + runId + "/events?afterSeq=0", SESSION);
		assertThat(events.statusCode()).isEqualTo(200);
		assertThat(events.body()).contains("run_started").contains("done");

		assertThat(get("/api/v2/agent-runs/" + runId, "different-anonymous-session").statusCode())
				.isEqualTo(404);
		assertThat(get("/readyz", SESSION).statusCode()).isEqualTo(200);
	}

	@Test
	void cancellationIsOwnerScopedIdempotentAndFencesTheRunningWorker() throws Exception {
		HttpResponse<InputStream> stream = postStreaming("slice-key-cancel", "slow cancellation");
		String runId = stream.headers().firstValue("X-Task-ID").orElseThrow();

		assertThat(postAction(runId, "cancel", "different-anonymous-session").statusCode())
				.isEqualTo(404);
		HttpResponse<String> cancelled = postAction(runId, "cancel", SESSION);
		assertThat(cancelled.statusCode()).isEqualTo(200);
		assertThat(cancelled.body()).contains("\"status\":\"cancelled\"");
		assertThat(postAction(runId, "cancel", SESSION).body())
				.contains("\"already_cancelled\":true");
		stream.body().close();

		Thread.sleep(700);
		assertThat(queryString("SELECT status FROM agent_runs WHERE run_id = '" + runId + "'"))
				.isEqualTo("cancelled");
		assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events WHERE run_id = '" + runId
				+ "' AND event = 'run_cancelled'"))
				.isEqualTo(1);
		assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events WHERE run_id = '" + runId
				+ "' AND event = 'done'"))
				.isZero();
		assertThat(queryString("SELECT status FROM idempotency_records WHERE run_id = '" + runId + "'"))
				.isEqualTo("cancelled");
	}

	@Test
	void recoveryReclaimsOnlyCreatedRunsAndNeverReplaysExpiredRunningAi() throws Exception {
		String owner = expectedAnonymousOwner();
		int callsBefore = PYTHON_AI.calls();
		repository.createIdempotentRun(
				owner,
				SimpleAnalysisRunService.SCOPE,
				"recovery-created-key",
				"created-hash",
				"recovery-created-run",
				"{\"input\":\"recover safely\"}",
				"crashed-worker",
				Duration.ofMillis(1));
		Thread.sleep(10);

		HttpResponse<String> reclaimed = postAction("recovery-created-run", "recover", SESSION);
		assertThat(reclaimed.statusCode()).isEqualTo(202);
		awaitStatus("recovery-created-run", "completed");
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(1);

		repository.createIdempotentRun(
				owner,
				SimpleAnalysisRunService.SCOPE,
				"recovery-running-key",
				"running-hash",
				"recovery-running-run",
				"{\"input\":\"must not replay\"}",
				"unknown-worker",
				Duration.ofMinutes(1));
		repository.transitionStatus(
				"recovery-running-run",
				owner,
				"unknown-worker",
				0,
				RuntimeStatus.CREATED,
				RuntimeStatus.RUNNING);
		assertThat(postAction("recovery-running-run", "recover", SESSION).statusCode())
				.isEqualTo(409);
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(1);
		execute("UPDATE agent_runs SET lease_expires_at = NOW() - INTERVAL '1 second' "
				+ "WHERE run_id = 'recovery-running-run'");

		HttpResponse<String> interrupted = postAction("recovery-running-run", "recover", SESSION);
		assertThat(interrupted.statusCode()).isEqualTo(200);
		assertThat(interrupted.body()).contains("reconciliation_required");
		assertThat(queryString(
				"SELECT status FROM agent_runs WHERE run_id = 'recovery-running-run'"))
				.isEqualTo("interrupted");
		assertThat(queryLong("SELECT COUNT(*) FROM agent_run_events "
				+ "WHERE run_id = 'recovery-running-run' AND event = 'reconciliation_required'"))
				.isEqualTo(1);
		assertThat(PYTHON_AI.calls() - callsBefore).isEqualTo(1);
	}

	private HttpResponse<String> post(String idempotencyKey, String input) throws Exception {
		String body = objectMapper.writeValueAsString(java.util.Map.of("input", input));
		HttpRequest request = HttpRequest.newBuilder()
				.uri(URI.create(baseUrl() + "/api/v2/agent-runs/simple-analysis/stream"))
				.timeout(Duration.ofSeconds(10))
				.header("Content-Type", "application/json")
				.header("Accept", "text/event-stream")
				.header("X-Anonymous-Session", SESSION)
				.header("Idempotency-Key", idempotencyKey)
				.POST(HttpRequest.BodyPublishers.ofString(body))
				.build();
		return client.send(request, HttpResponse.BodyHandlers.ofString());
	}

	private HttpResponse<InputStream> postStreaming(String idempotencyKey, String input)
			throws Exception {
		String body = objectMapper.writeValueAsString(java.util.Map.of("input", input));
		HttpRequest request = HttpRequest.newBuilder()
				.uri(URI.create(baseUrl() + "/api/v2/agent-runs/simple-analysis/stream"))
				.timeout(Duration.ofSeconds(10))
				.header("Content-Type", "application/json")
				.header("Accept", "text/event-stream")
				.header("X-Anonymous-Session", SESSION)
				.header("Idempotency-Key", idempotencyKey)
				.POST(HttpRequest.BodyPublishers.ofString(body))
				.build();
		return client.send(request, HttpResponse.BodyHandlers.ofInputStream());
	}

	private HttpResponse<String> postAction(String runId, String action, String session)
			throws Exception {
		HttpRequest request = HttpRequest.newBuilder()
				.uri(URI.create(baseUrl() + "/api/v2/agent-runs/" + runId + "/" + action))
				.timeout(Duration.ofSeconds(5))
				.header("X-Anonymous-Session", session)
				.POST(HttpRequest.BodyPublishers.noBody())
				.build();
		return client.send(request, HttpResponse.BodyHandlers.ofString());
	}

	private HttpResponse<String> get(String path, String session) throws Exception {
		HttpRequest request = HttpRequest.newBuilder()
				.uri(URI.create(baseUrl() + path))
				.timeout(Duration.ofSeconds(5))
				.header("X-Anonymous-Session", session)
				.GET()
				.build();
		return client.send(request, HttpResponse.BodyHandlers.ofString());
	}

	private String baseUrl() {
		return "http://127.0.0.1:" + port;
	}

	private void assertDatabaseRun(String runId, String status, int providerCalls) throws Exception {
		try (Connection connection = DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(
						"SELECT run.user_id, run.status, run.runtime_owner, run.lease_owner, "
								+ "run.lease_expires_at, checkpoint.writer_version, "
								+ "record.response->>'provider_calls' AS idempotency_provider_calls "
								+ "FROM agent_runs run "
								+ "JOIN agent_checkpoints checkpoint ON checkpoint.run_id = run.run_id "
								+ "JOIN idempotency_records record ON record.run_id = run.run_id "
								+ "WHERE run.run_id = '" + runId + "'")) {
			assertThat(result.next()).isTrue();
			assertThat(result.getString("user_id")).isEqualTo(expectedAnonymousOwner());
			assertThat(result.getString("status")).isEqualTo(status);
			assertThat(result.getString("runtime_owner")).isEqualTo("java");
			assertThat(result.getString("writer_version")).isEqualTo("java-control-plane-v1");
			assertThat(result.getString("lease_owner")).isEmpty();
			assertThat(result.getTimestamp("lease_expires_at")).isNull();
			assertThat(result.getInt("idempotency_provider_calls")).isEqualTo(providerCalls);
		}
		try (Connection connection = DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(
						"SELECT payload->>'provider_calls' FROM agent_run_events "
								+ "WHERE run_id = '" + runId + "' AND event = 'done'")) {
			assertThat(result.next()).isTrue();
			assertThat(result.getInt(1)).isEqualTo(providerCalls);
		}
	}

	private String expectedAnonymousOwner() throws Exception {
		String hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
				.digest(SESSION.getBytes(StandardCharsets.UTF_8)));
		return "anon_" + hash.substring(0, 32);
	}

	private void awaitStatus(String runId, String expected) throws Exception {
		for (int attempt = 0; attempt < 100; attempt++) {
			if (expected.equals(queryString("SELECT status FROM agent_runs WHERE run_id = '" + runId + "'"))) {
				return;
			}
			Thread.sleep(20);
		}
		throw new AssertionError("run did not reach status " + expected);
	}

	private String queryString(String sql) throws Exception {
		try (Connection connection = DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(sql)) {
			result.next();
			return result.getString(1);
		}
	}

	private long queryLong(String sql) throws Exception {
		try (Connection connection = DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
				Statement statement = connection.createStatement();
				ResultSet result = statement.executeQuery(sql)) {
			result.next();
			return result.getLong(1);
		}
	}

	private void execute(String sql) throws Exception {
		try (Connection connection = DriverManager.getConnection(
				POSTGRES.getJdbcUrl(), POSTGRES.getUsername(), POSTGRES.getPassword());
				Statement statement = connection.createStatement()) {
			statement.execute(sql);
		}
	}

	private static PostgreSQLContainer<?> startPostgres() {
		PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:15");
		postgres.start();
		return postgres;
	}

	private static final class FakePythonAi implements AutoCloseable {

		private final HttpServer server;
		private final ExecutorService executor;
		private final AtomicInteger calls = new AtomicInteger();

		private FakePythonAi(HttpServer server, ExecutorService executor) {
			this.server = server;
			this.executor = executor;
		}

		static FakePythonAi start() {
			try {
				HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
				ExecutorService executor = Executors.newCachedThreadPool();
				FakePythonAi fake = new FakePythonAi(server, executor);
				server.createContext("/", fake::handle);
				server.setExecutor(executor);
				server.start();
				return fake;
			} catch (IOException exception) {
				throw new IllegalStateException("cannot start fake Python AI", exception);
			}
		}

		String baseUrl() {
			return "http://127.0.0.1:" + server.getAddress().getPort();
		}

		int calls() {
			return calls.get();
		}

		private void handle(HttpExchange exchange) throws IOException {
			calls.incrementAndGet();
			String request = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
			String response;
			if (request.contains("slow cancellation")) {
				try {
					Thread.sleep(500);
				} catch (InterruptedException exception) {
					Thread.currentThread().interrupt();
				}
			}
			if (request.contains("unknown outcome")) {
				response = result(false, "", "read_timeout", "UNKNOWN", "RECONCILE_REQUIRED");
			} else if (request.contains("retry once") && request.contains("\"attempt\":1")) {
				response = result(false, "", "connect_timeout", "NOT_STARTED", "SAFE_TO_RETRY");
			} else {
				response = result(true, "python analysis", "", "COMPLETED", "DO_NOT_RETRY");
			}
			byte[] bytes = response.getBytes(StandardCharsets.UTF_8);
			exchange.getResponseHeaders().set("Content-Type", "application/json");
			exchange.sendResponseHeaders(200, bytes.length);
			exchange.getResponseBody().write(bytes);
			exchange.close();
		}

		private String result(
				boolean success, String data, String error, String outcome, String retry) {
			return "{\"success\":" + success
					+ ",\"data\":\"" + data
					+ "\",\"error_code\":\"" + error
					+ "\",\"execution_outcome\":\"" + outcome
					+ "\",\"retry_disposition\":\"" + retry
					+ "\",\"provider_request_id\":\"provider-request\"}";
		}

		@Override
		public void close() {
			server.stop(0);
			executor.shutdownNow();
		}
	}
}
