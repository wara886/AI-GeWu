package com.ai.gewu.controlplane.security;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;

import org.junit.jupiter.api.Test;
import org.springframework.http.ResponseCookie;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;

class OwnerContextResolverTests {

	private final OwnerContextResolver resolver = new OwnerContextResolver();

	@Test
	void anonymousOwnerMatchesThePythonSessionHashContract() throws Exception {
		String session = "anonymous-session-fixture";
		MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest
				.get("/api/v2/agent-runs/run-1")
				.header(OwnerContextResolver.ANONYMOUS_HEADER, session)
				.build());

		var owner = resolver.resolve(exchange, "");

		String hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
				.digest(session.getBytes(StandardCharsets.UTF_8)));
		assertThat(owner.ownerId()).isEqualTo("anon_" + hash.substring(0, 32));
		assertThat(owner.generated()).isFalse();
		assertThat(exchange.getResponse().getCookies()).isEmpty();
	}

	@Test
	void authenticatedOwnerWinsAndMissingAnonymousSessionGetsARecoverableCookie() {
		MockServerWebExchange authenticated = MockServerWebExchange.from(
				MockServerHttpRequest.get("/").build());
		assertThat(resolver.resolve(authenticated, "owner-1").ownerId()).isEqualTo("owner-1");

		MockServerWebExchange anonymous = MockServerWebExchange.from(
				MockServerHttpRequest.get("/").build());
		var generated = resolver.resolve(anonymous, "");
		ResponseCookie cookie = anonymous.getResponse().getCookies()
				.getFirst(OwnerContextResolver.ANONYMOUS_COOKIE);
		assertThat(generated.ownerId()).startsWith("anon_");
		assertThat(generated.generated()).isTrue();
		assertThat(cookie).isNotNull();
		assertThat(cookie.isHttpOnly()).isTrue();
	}
}
