package com.ai.gewu.controlplane.security;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.UUID;
import java.util.regex.Pattern;

import org.springframework.http.ResponseCookie;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;

@Component
public class OwnerContextResolver {

	public static final String ANONYMOUS_HEADER = "X-Anonymous-Session";
	public static final String ANONYMOUS_COOKIE = "agi_anon_session";
	private static final Pattern SAFE_SESSION = Pattern.compile("^[A-Za-z0-9_-]{16,128}$");

	public OwnerContext resolve(ServerWebExchange exchange, String authenticatedOwner) {
		if (authenticatedOwner != null && !authenticatedOwner.isBlank()) {
			return new OwnerContext(authenticatedOwner, "", false);
		}
		String supplied = exchange.getRequest().getHeaders().getFirst(ANONYMOUS_HEADER);
		if (supplied == null && exchange.getRequest().getCookies().getFirst(ANONYMOUS_COOKIE) != null) {
			supplied = exchange.getRequest().getCookies().getFirst(ANONYMOUS_COOKIE).getValue();
		}
		String session = normalize(supplied);
		boolean generated = session.isBlank();
		if (generated) {
			session = UUID.randomUUID().toString().replace("-", "");
			exchange.getResponse().addCookie(ResponseCookie.from(ANONYMOUS_COOKIE, session)
					.httpOnly(true)
					.sameSite("Lax")
					.path("/")
					.build());
		}
		return new OwnerContext("anon_" + sha256(session).substring(0, 32), session, generated);
	}

	private String normalize(String value) {
		String candidate = value == null ? "" : value.trim();
		return SAFE_SESSION.matcher(candidate).matches() ? candidate : "";
	}

	private String sha256(String value) {
		try {
			return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
					.digest(value.getBytes(StandardCharsets.UTF_8)));
		} catch (Exception exception) {
			throw new IllegalStateException("SHA-256 is unavailable", exception);
		}
	}

	public record OwnerContext(String ownerId, String anonymousSession, boolean generated) {
	}
}
