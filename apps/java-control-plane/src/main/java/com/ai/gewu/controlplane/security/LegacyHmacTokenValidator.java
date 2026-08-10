package com.ai.gewu.controlplane.security;

import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.time.Clock;
import java.util.Base64;
import java.util.Map;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

@Component
public class LegacyHmacTokenValidator {

    private static final TypeReference<Map<String, Object>> PAYLOAD_TYPE = new TypeReference<>() {};

    private final LegacyAuthProperties properties;
    private final ObjectMapper objectMapper;
    private final Clock clock;

    @Autowired
    public LegacyHmacTokenValidator(LegacyAuthProperties properties, ObjectMapper objectMapper) {
        this(properties, objectMapper, Clock.systemUTC());
    }

    LegacyHmacTokenValidator(
            LegacyAuthProperties properties, ObjectMapper objectMapper, Clock clock) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        this.clock = clock;
    }

    public boolean validationEnabled() {
        return properties.validationEnabled();
    }

    public Map<String, Object> validate(String token) {
        if (token == null || token.isBlank()) {
            throw new InvalidLegacyTokenException("缺少访问令牌");
        }
        String[] parts = token.split("\\.", -1);
        if (parts.length != 2) {
            throw new InvalidLegacyTokenException("无效的访问令牌");
        }
        String expected = Base64.getUrlEncoder().withoutPadding().encodeToString(sign(parts[0]));
        if (!java.security.MessageDigest.isEqual(
                expected.getBytes(StandardCharsets.US_ASCII),
                parts[1].getBytes(StandardCharsets.US_ASCII))) {
            throw new InvalidLegacyTokenException("无效的访问令牌");
        }
        try {
            byte[] payloadBytes = Base64.getUrlDecoder().decode(pad(parts[0]));
            Map<String, Object> payload = objectMapper.readValue(payloadBytes, PAYLOAD_TYPE);
            long expiresAt = Long.parseLong(String.valueOf(payload.getOrDefault("exp", 0)));
            if (expiresAt < clock.instant().getEpochSecond()) {
                throw new InvalidLegacyTokenException("访问令牌已过期");
            }
            return payload;
        } catch (InvalidLegacyTokenException exception) {
            throw exception;
        } catch (Exception exception) {
            throw new InvalidLegacyTokenException("无效的访问令牌");
        }
    }

    private byte[] sign(String payload) {
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(
                    properties.secret().getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
            return mac.doFinal(payload.getBytes(StandardCharsets.US_ASCII));
        } catch (Exception exception) {
            throw new IllegalStateException("cannot initialize legacy token validator", exception);
        }
    }

    private static String pad(String value) {
        return value + "=".repeat((4 - value.length() % 4) % 4);
    }

    public static final class InvalidLegacyTokenException extends RuntimeException {
        public InvalidLegacyTokenException(String message) {
            super(message);
        }
    }
}
