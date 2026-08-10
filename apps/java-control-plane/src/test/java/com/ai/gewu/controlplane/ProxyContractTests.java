package com.ai.gewu.controlplane;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.core.io.buffer.DataBufferUtils;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatusCode;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.test.StepVerifier;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class ProxyContractTests {

    private static final TestUpstream UPSTREAM = TestUpstream.start();

    @DynamicPropertySource
    static void pythonRuntime(DynamicPropertyRegistry registry) {
        registry.add("gewu.python.base-url", UPSTREAM::baseUrl);
    }

    @LocalServerPort
    private int port;

    private WebClient client;

    @BeforeEach
    void createClient() {
        client = WebClient.builder().baseUrl("http://127.0.0.1:" + port).build();
        UPSTREAM.reset();
    }

    @AfterAll
    static void stopUpstream() {
        UPSTREAM.close();
    }

    @Test
    void proxiesMethodQueryBodyIdentityAndResponseMetadataWithoutWritingRuntimeState() {
        URI requestUri = URI.create(
                "http://127.0.0.1:" + port + "/api/proxy-contract?topic=agent%20runtime&tag=a%2Fb");
        ClientResult result = client
                .method(HttpMethod.PATCH)
                .uri(requestUri)
                .header(HttpHeaders.AUTHORIZATION, "Bearer fixture-token")
                .header("X-Anonymous-Session", "anonymous-session-fixture")
                .header(HttpHeaders.COOKIE, "session=fixture")
                .header("X-Request-ID", "request-fixture")
                .header(HttpHeaders.CONTENT_TYPE, "application/json")
                .bodyValue("{\"message\":\"hello\"}")
                .exchangeToMono(response -> response.bodyToMono(String.class)
                        .map(body -> new ClientResult(
                                response.statusCode(), response.headers().asHttpHeaders(), body)))
                .block(Duration.ofSeconds(5));

        assertThat(result).isNotNull();
        assertThat(result.status().value()).isEqualTo(207);
        assertThat(result.headers().getFirst("X-Upstream-Header")).isEqualTo("preserved");
        assertThat(result.headers().get(HttpHeaders.SET_COOKIE)).containsExactly("runtime=python; Path=/");
        assertThat(result.headers().getFirst("X-Request-ID")).isEqualTo("request-fixture");
        assertThat(result.headers().getFirst("X-Trace-ID")).isNotBlank();
        assertThat(result.body()).isEqualTo("{\"proxied\":true}");

        RequestSnapshot received = UPSTREAM.lastRequest();
        assertThat(received.method()).isEqualTo("PATCH");
        assertThat(received.rawPath()).isEqualTo("/api/proxy-contract");
        assertThat(received.rawQuery()).isEqualTo("topic=agent%20runtime&tag=a%2Fb");
        assertThat(received.body()).isEqualTo("{\"message\":\"hello\"}");
        assertThat(received.header(HttpHeaders.AUTHORIZATION)).isEqualTo("Bearer fixture-token");
        assertThat(received.header("X-Anonymous-Session")).isEqualTo("anonymous-session-fixture");
        assertThat(received.header(HttpHeaders.COOKIE)).isEqualTo("session=fixture");
        assertThat(received.header("X-Request-ID")).isEqualTo("request-fixture");
        assertThat(received.header("X-Trace-ID")).isNotBlank();
    }

	@Test
	void hardRollbackDisablesJavaRunsWithoutBreakingThePythonProxy() {
		ClientResult disabled = client.post()
				.uri("/api/v2/agent-runs/simple-analysis/stream")
				.header("Idempotency-Key", "rollback-check-key")
				.header("X-Anonymous-Session", "rollback-anonymous-session")
				.header(HttpHeaders.CONTENT_TYPE, "application/json")
				.bodyValue("{\"input\":\"rollback\"}")
				.exchangeToMono(response -> response.bodyToMono(String.class)
						.map(body -> new ClientResult(
								response.statusCode(), response.headers().asHttpHeaders(), body)))
				.block(Duration.ofSeconds(5));

		assertThat(disabled).isNotNull();
		assertThat(disabled.status().value()).isEqualTo(503);
		assertThat(UPSTREAM.requestCount()).isZero();

		ClientResult proxied = client.patch()
				.uri("/api/proxy-contract")
				.bodyValue("{}")
				.exchangeToMono(response -> response.bodyToMono(String.class)
						.map(body -> new ClientResult(
								response.statusCode(), response.headers().asHttpHeaders(), body)))
				.block(Duration.ofSeconds(5));
		assertThat(proxied).isNotNull();
		assertThat(proxied.status().value()).isEqualTo(207);
		assertThat(proxied.body()).isEqualTo("{\"proxied\":true}");
	}

    @Test
    void streamsFirstSseBlockBeforeUpstreamCompletes() {
        StreamControl stream = UPSTREAM.prepareStream();
        AtomicReference<HttpStatusCode> status = new AtomicReference<>();
        AtomicReference<HttpHeaders> headers = new AtomicReference<>();
        Flux<String> chunks = client.post()
                .uri("/api/chat/stream")
                .header("X-Anonymous-Session", "anonymous-stream-fixture")
                .bodyValue("{\"message\":\"stream\"}")
                .exchangeToFlux(response -> {
                    status.set(response.statusCode());
                    headers.set(response.headers().asHttpHeaders());
                    return response.bodyToFlux(DataBuffer.class).map(buffer -> {
                        byte[] bytes = new byte[buffer.readableByteCount()];
                        buffer.read(bytes);
                        DataBufferUtils.release(buffer);
                        return new String(bytes, StandardCharsets.UTF_8);
                    });
                });

        StepVerifier.create(chunks)
                .assertNext(first -> {
                    assertThat(first).contains("event: start");
                    assertThat(stream.firstFlushed().getCount()).isZero();
                    stream.allowFinish().countDown();
                })
                .thenConsumeWhile(ignored -> true)
                .verifyComplete();

        assertThat(status.get().value()).isEqualTo(200);
        assertThat(headers.get().getFirst(HttpHeaders.CONTENT_TYPE)).startsWith("text/event-stream");
        assertThat(headers.get().getFirst("X-Accel-Buffering")).isEqualTo("no");
        assertThat(UPSTREAM.lastRequest().header("X-Anonymous-Session"))
                .isEqualTo("anonymous-stream-fixture");
    }

    @Test
    void preservesAllFourFrozenSseV1FixturesByteForByte() throws Exception {
        Path fixtureRoot = Path.of("..", "..", "contracts", "sse", "v1");
        for (String name : List.of(
                "chat-success.sse",
                "chat-error.sse",
                "chat-cancel.sse",
                "chat-background.sse")) {
            byte[] expected = Files.readAllBytes(fixtureRoot.resolve(name));
            UPSTREAM.prepareSseFixture(expected);

            byte[] actual = client.post()
                    .uri("/api/chat/stream")
                    .header("X-Anonymous-Session", "anonymous-sse-parity")
                    .bodyValue("{}")
                    .exchangeToMono(response -> {
                        assertThat(response.statusCode().value()).isEqualTo(200);
                        assertThat(response.headers().contentType().orElseThrow().toString())
                                .startsWith("text/event-stream");
                        assertThat(response.headers().header("X-Task-ID"))
                                .containsExactly("fixture-task");
                        return response.bodyToMono(byte[].class);
                    })
                    .block(Duration.ofSeconds(5));

            assertThat(actual).isEqualTo(expected);
        }
    }

    @Test
    void keepsJavaLivenessNativeAndReflectsPythonReadiness() {
        String liveness = client.get().uri("/healthz")
                .retrieve().bodyToMono(String.class).block(Duration.ofSeconds(5));
        assertThat(liveness).isEqualTo("ok");
        assertThat(UPSTREAM.requestCount()).isZero();

        UPSTREAM.readiness(503, "not ready: postgresql");
        ClientResult readiness = client.get().uri("/readyz")
                .exchangeToMono(response -> response.bodyToMono(String.class)
                        .map(body -> new ClientResult(
                                response.statusCode(), response.headers().asHttpHeaders(), body)))
                .block(Duration.ofSeconds(5));
        assertThat(readiness.status().value()).isEqualTo(503);
        assertThat(readiness.body()).isEqualTo("not ready: postgresql");
    }

    @Test
    void preservesPythonHealthResponseShape() {
        ClientResult health = client.get().uri("/health")
                .exchangeToMono(response -> response.bodyToMono(String.class)
                        .map(body -> new ClientResult(
                                response.statusCode(), response.headers().asHttpHeaders(), body)))
                .block(Duration.ofSeconds(5));

        assertThat(health.status().value()).isEqualTo(200);
        assertThat(health.body()).contains("\"status\":\"ok\"");
        assertThat(health.body()).contains("\"postgresql\":\"connected\"");
        assertThat(health.body()).contains("\"degraded_dependencies\":[]");
    }

    private record ClientResult(HttpStatusCode status, HttpHeaders headers, String body) {
    }

    private record RequestSnapshot(
            String method,
            String rawPath,
            String rawQuery,
            String body,
            com.sun.net.httpserver.Headers headers) {

        String header(String name) {
            return headers.getFirst(name);
        }
    }

    private record StreamControl(CountDownLatch firstFlushed, CountDownLatch allowFinish) {
    }

    private static final class TestUpstream implements AutoCloseable {

        private static final String HEALTH_BODY = """
                {"status":"ok","postgresql":"connected","milvus":"memory-mode",\
                "elasticsearch":"memory-mode","kafka":"memory-mode","neo4j":"disabled",\
                "configured":{},"degraded_dependencies":[]}
                """;

        private final HttpServer server;
        private final ExecutorService executor;
        private final AtomicReference<RequestSnapshot> lastRequest = new AtomicReference<>();
        private final AtomicReference<StreamControl> streamControl = new AtomicReference<>();
        private final AtomicReference<byte[]> sseFixture = new AtomicReference<>();
        private final AtomicInteger requestCount = new AtomicInteger();
        private final AtomicInteger readinessStatus = new AtomicInteger(200);
        private final AtomicReference<String> readinessBody = new AtomicReference<>("ready");

        private TestUpstream(HttpServer server, ExecutorService executor) {
            this.server = server;
            this.executor = executor;
        }

        static TestUpstream start() {
            try {
                HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
                ExecutorService executor = Executors.newCachedThreadPool();
                TestUpstream upstream = new TestUpstream(server, executor);
                server.setExecutor(executor);
                server.createContext("/", upstream::handle);
                server.start();
                return upstream;
            } catch (IOException exception) {
                throw new IllegalStateException("cannot start test Python Runtime", exception);
            }
        }

        String baseUrl() {
            return "http://127.0.0.1:" + server.getAddress().getPort();
        }

        void reset() {
            lastRequest.set(null);
            streamControl.set(null);
            sseFixture.set(null);
            requestCount.set(0);
            readiness(200, "ready");
        }

        void readiness(int status, String body) {
            readinessStatus.set(status);
            readinessBody.set(body);
        }

        StreamControl prepareStream() {
            StreamControl control = new StreamControl(new CountDownLatch(1), new CountDownLatch(1));
            streamControl.set(control);
            return control;
        }

        void prepareSseFixture(byte[] fixture) {
            streamControl.set(null);
            sseFixture.set(fixture.clone());
        }

        RequestSnapshot lastRequest() {
            return lastRequest.get();
        }

        int requestCount() {
            return requestCount.get();
        }

        private void handle(HttpExchange exchange) throws IOException {
            requestCount.incrementAndGet();
            byte[] requestBody = exchange.getRequestBody().readAllBytes();
            lastRequest.set(new RequestSnapshot(
                    exchange.getRequestMethod(),
                    exchange.getRequestURI().getRawPath(),
                    exchange.getRequestURI().getRawQuery(),
                    new String(requestBody, StandardCharsets.UTF_8),
                    exchange.getRequestHeaders()));
            try {
                switch (exchange.getRequestURI().getPath()) {
                    case "/api/proxy-contract" -> proxyContract(exchange);
                    case "/api/chat/stream" -> stream(exchange);
                    case "/health" -> respond(exchange, 200, "application/json", HEALTH_BODY);
                    case "/readyz" -> respond(
                            exchange, readinessStatus.get(), "text/plain", readinessBody.get());
                    default -> respond(exchange, 404, "text/plain", "not found");
                }
            } finally {
                exchange.close();
            }
        }

        private void proxyContract(HttpExchange exchange) throws IOException {
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.getResponseHeaders().add("X-Upstream-Header", "preserved");
            exchange.getResponseHeaders().add("X-Request-ID", "upstream-must-not-replace-entry-id");
            exchange.getResponseHeaders().add("X-Trace-ID", "upstream-must-not-replace-entry-trace");
            exchange.getResponseHeaders().add("Set-Cookie", "runtime=python; Path=/");
            byte[] body = "{\"proxied\":true}".getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(207, body.length);
            exchange.getResponseBody().write(body);
        }

        private void stream(HttpExchange exchange) throws IOException {
            byte[] fixture = sseFixture.getAndSet(null);
            if (fixture != null) {
                exchange.getResponseHeaders().add("Content-Type", "text/event-stream");
                exchange.getResponseHeaders().add("Cache-Control", "no-cache");
                exchange.getResponseHeaders().add("X-Accel-Buffering", "no");
                exchange.getResponseHeaders().add("X-Task-ID", "fixture-task");
                exchange.sendResponseHeaders(200, fixture.length);
                exchange.getResponseBody().write(fixture);
                return;
            }
            StreamControl control = streamControl.get();
            if (control == null) {
                throw new IllegalStateException("stream control was not prepared");
            }
            exchange.getResponseHeaders().add("Content-Type", "text/event-stream");
            exchange.getResponseHeaders().add("Cache-Control", "no-cache");
            exchange.getResponseHeaders().add("X-Accel-Buffering", "no");
            exchange.sendResponseHeaders(200, 0);
            exchange.getResponseBody().write(
                    "event: start\ndata: {\"task_id\":\"fixture\"}\n\n"
                            .getBytes(StandardCharsets.UTF_8));
            exchange.getResponseBody().flush();
            control.firstFlushed().countDown();
            try {
                if (!control.allowFinish().await(3, TimeUnit.SECONDS)) {
                    throw new IllegalStateException("proxy buffered the first SSE block");
                }
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("stream test interrupted", exception);
            }
            exchange.getResponseBody().write(
                    "event: done\ndata: {\"success\":true}\n\n"
                            .getBytes(StandardCharsets.UTF_8));
        }

        private void respond(HttpExchange exchange, int status, String contentType, String value)
                throws IOException {
            byte[] body = value.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", contentType);
            exchange.sendResponseHeaders(status, body.length);
            exchange.getResponseBody().write(body);
        }

        @Override
        public void close() {
            server.stop(0);
            executor.shutdownNow();
        }
    }
}
