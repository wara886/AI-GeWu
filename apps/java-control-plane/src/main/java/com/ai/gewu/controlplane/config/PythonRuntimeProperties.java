package com.ai.gewu.controlplane.config;

import java.net.URI;
import java.time.Duration;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

@ConfigurationProperties(prefix = "gewu.python")
public record PythonRuntimeProperties(
        URI baseUrl,
        @DefaultValue("3s") Duration connectTimeout,
        @DefaultValue("180s") Duration readTimeout) {

    public PythonRuntimeProperties {
        if (baseUrl == null || baseUrl.getScheme() == null || baseUrl.getHost() == null) {
            throw new IllegalArgumentException("gewu.python.base-url must be an absolute HTTP(S) URI");
        }
        String scheme = baseUrl.getScheme();
        if (!"http".equalsIgnoreCase(scheme) && !"https".equalsIgnoreCase(scheme)) {
            throw new IllegalArgumentException("gewu.python.base-url must use HTTP or HTTPS");
        }
        if (baseUrl.getQuery() != null || baseUrl.getFragment() != null) {
            throw new IllegalArgumentException("gewu.python.base-url must not contain query or fragment");
        }
        String path = baseUrl.getPath();
        if (path != null && !path.isEmpty() && !"/".equals(path)) {
            throw new IllegalArgumentException("gewu.python.base-url must not contain a path");
        }
        connectTimeout = positive(connectTimeout, Duration.ofSeconds(3), "connect-timeout");
        readTimeout = positive(readTimeout, Duration.ofSeconds(180), "read-timeout");
    }

    private static Duration positive(Duration value, Duration defaultValue, String name) {
        Duration resolved = value == null ? defaultValue : value;
        if (resolved.isZero() || resolved.isNegative()) {
            throw new IllegalArgumentException("gewu.python." + name + " must be positive");
        }
        return resolved;
    }
}
