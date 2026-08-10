package com.ai.gewu.controlplane.security;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.ai.gewu.controlplane.security.LegacyHmacTokenValidator.InvalidLegacyTokenException;
import tools.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.Base64;
import java.util.Map;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

import org.junit.jupiter.api.Test;

class LegacyHmacTokenValidatorTests {

    private static final String SECRET = "fixture-secret-that-is-at-least-32-bytes";
    private static final Clock CLOCK = Clock.fixed(Instant.ofEpochSecond(2_000), ZoneOffset.UTC);
    private final ObjectMapper objectMapper = new ObjectMapper();

    @Test
    void validatesTheExistingPythonTwoPartHmacTokenContract() throws Exception {
        LegacyHmacTokenValidator validator = new LegacyHmacTokenValidator(
                new LegacyAuthProperties(SECRET), objectMapper, CLOCK);

        Map<String, Object> payload = validator.validate(token(Map.of(
                "sub", "owner-1", "username", "alice", "exp", 2_001)));

        assertThat(payload).containsEntry("sub", "owner-1");
        assertThat(payload).containsEntry("username", "alice");
    }

    @Test
    void rejectsTamperedAndExpiredTokensWithPythonCompatibleMessages() throws Exception {
        LegacyHmacTokenValidator validator = new LegacyHmacTokenValidator(
                new LegacyAuthProperties(SECRET), objectMapper, CLOCK);
        String valid = token(Map.of("sub", "owner-1", "exp", 2_001));

        assertThatThrownBy(() -> validator.validate(valid + "x"))
                .isInstanceOf(InvalidLegacyTokenException.class)
                .hasMessage("无效的访问令牌");
        assertThatThrownBy(() -> validator.validate(valid + "="))
                .isInstanceOf(InvalidLegacyTokenException.class)
                .hasMessage("无效的访问令牌");
        assertThatThrownBy(() -> validator.validate(token(Map.of("sub", "owner-1", "exp", 1_999))))
                .isInstanceOf(InvalidLegacyTokenException.class)
                .hasMessage("访问令牌已过期");
    }

    @Test
    void leavesValidationDelegatedToPythonWhenNoSharedSecretIsConfigured() {
        LegacyHmacTokenValidator validator = new LegacyHmacTokenValidator(
                new LegacyAuthProperties(""), objectMapper, CLOCK);

        assertThat(validator.validationEnabled()).isFalse();
    }

    private String token(Map<String, Object> payload) throws Exception {
        byte[] json = objectMapper.writeValueAsBytes(payload);
        String encodedPayload = Base64.getUrlEncoder().withoutPadding().encodeToString(json);
        Mac mac = Mac.getInstance("HmacSHA256");
        mac.init(new SecretKeySpec(SECRET.getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
        String signature = Base64.getUrlEncoder().withoutPadding()
                .encodeToString(mac.doFinal(encodedPayload.getBytes(StandardCharsets.US_ASCII)));
        return encodedPayload + "." + signature;
    }
}
