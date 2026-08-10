package com.ai.gewu.controlplane.security;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "gewu.auth")
public record LegacyAuthProperties(String secret) {

    public LegacyAuthProperties {
        secret = secret == null ? "" : secret;
    }

    public boolean validationEnabled() {
        return !secret.isBlank();
    }
}
