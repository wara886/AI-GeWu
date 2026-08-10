package com.ai.gewu.controlplane.security;

import com.ai.gewu.controlplane.security.LegacyHmacTokenValidator.InvalidLegacyTokenException;
import tools.jackson.databind.ObjectMapper;
import java.util.Map;

import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.context.ReactiveSecurityContextHolder;
import org.springframework.security.core.context.SecurityContextImpl;
import org.springframework.web.server.ServerWebExchange;
import org.springframework.web.server.WebFilter;
import org.springframework.web.server.WebFilterChain;
import reactor.core.publisher.Mono;

public final class LegacyTokenAuthenticationFilter implements WebFilter {

    private final LegacyHmacTokenValidator validator;
    private final ObjectMapper objectMapper;

    public LegacyTokenAuthenticationFilter(
            LegacyHmacTokenValidator validator, ObjectMapper objectMapper) {
        this.validator = validator;
        this.objectMapper = objectMapper;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, WebFilterChain chain) {
        String authorization = exchange.getRequest().getHeaders().getFirst(HttpHeaders.AUTHORIZATION);
        if (!validator.validationEnabled() || authorization == null || authorization.isBlank()
                || isTokenIssuancePath(exchange.getRequest().getPath().value())) {
            return chain.filter(exchange);
        }
        if (!authorization.regionMatches(true, 0, "Bearer ", 0, 7)) {
            return invalid(exchange, "无效的 Authorization 头");
        }
        try {
            Map<String, Object> payload = validator.validate(authorization.substring(7).trim());
            String owner = String.valueOf(payload.getOrDefault("sub", ""));
            var authentication = UsernamePasswordAuthenticationToken.authenticated(
                    owner, authorization, java.util.List.of());
            return chain.filter(exchange)
                    .contextWrite(ReactiveSecurityContextHolder.withSecurityContext(
                            Mono.just(new SecurityContextImpl(authentication))));
        } catch (InvalidLegacyTokenException exception) {
            return invalid(exchange, exception.getMessage());
        }
    }

    private Mono<Void> invalid(ServerWebExchange exchange, String message) {
        try {
            byte[] body = objectMapper.writeValueAsBytes(Map.of(
                    "detail", Map.of("code", "invalid_token", "error", message)));
            exchange.getResponse().setStatusCode(HttpStatus.UNAUTHORIZED);
            exchange.getResponse().getHeaders().setContentType(MediaType.APPLICATION_JSON);
            DataBuffer buffer = exchange.getResponse().bufferFactory().wrap(body);
            return exchange.getResponse().writeWith(Mono.just(buffer));
        } catch (Exception exception) {
            return Mono.error(exception);
        }
    }

    private static boolean isTokenIssuancePath(String path) {
        return "/api/auth/login".equals(path) || "/api/auth/register".equals(path);
    }
}
