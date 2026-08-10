package com.ai.gewu.controlplane.security;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.Base64;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import reactor.core.publisher.Mono;
import tools.jackson.databind.ObjectMapper;

class LegacyTokenAuthenticationFilterTests {

    private static final String SECRET = "fixture-secret-that-is-at-least-32-bytes";
    private final ObjectMapper objectMapper = new ObjectMapper();
    private final LegacyTokenAuthenticationFilter filter = new LegacyTokenAuthenticationFilter(
            new LegacyHmacTokenValidator(
                    new LegacyAuthProperties(SECRET),
                    objectMapper,
                    Clock.fixed(Instant.ofEpochSecond(2_000), ZoneOffset.UTC)),
            objectMapper);

    @Test
    void rejectsInvalidTokensBeforeProxyingWithThePythonErrorShape() {
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest
                .get("/api/tasks/private")
                .header(HttpHeaders.AUTHORIZATION, "Bearer invalid")
                .build());
        AtomicBoolean proxied = new AtomicBoolean();

        filter.filter(exchange, ignored -> {
            proxied.set(true);
            return Mono.empty();
        }).block();

        assertThat(proxied).isFalse();
        assertThat(exchange.getResponse().getStatusCode()).isEqualTo(HttpStatus.UNAUTHORIZED);
        assertThat(exchange.getResponse().getBodyAsString().block())
                .contains("\"code\":\"invalid_token\"")
                .contains("无效的访问令牌");
    }

    @Test
    void acceptsPythonCompatibleTokensAndDoesNotRequireAuthForAnonymousRequests() throws Exception {
        AtomicBoolean authenticatedProxied = new AtomicBoolean();
        MockServerWebExchange authenticated = MockServerWebExchange.from(MockServerHttpRequest
                .get("/api/tasks/private")
                .header(HttpHeaders.AUTHORIZATION, "Bearer " + token())
                .build());
        filter.filter(authenticated, ignored -> {
            authenticatedProxied.set(true);
            return Mono.empty();
        }).block();

        AtomicBoolean anonymousProxied = new AtomicBoolean();
        MockServerWebExchange anonymous = MockServerWebExchange.from(MockServerHttpRequest
                .get("/api/chat")
                .header("X-Anonymous-Session", "anonymous-session-fixture")
                .build());
        filter.filter(anonymous, ignored -> {
            anonymousProxied.set(true);
            return Mono.empty();
        }).block();

        assertThat(authenticatedProxied).isTrue();
        assertThat(anonymousProxied).isTrue();
    }

    private String token() throws Exception {
        byte[] json = objectMapper.writeValueAsBytes(Map.of("sub", "owner-1", "exp", 2_001));
        String payload = Base64.getUrlEncoder().withoutPadding().encodeToString(json);
        Mac mac = Mac.getInstance("HmacSHA256");
        mac.init(new SecretKeySpec(SECRET.getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
        String signature = Base64.getUrlEncoder().withoutPadding()
                .encodeToString(mac.doFinal(payload.getBytes(StandardCharsets.US_ASCII)));
        return payload + "." + signature;
    }
}
