package com.ai.gewu.controlplane.config;

import java.net.URI;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "gewu.python")
public record PythonRuntimeProperties(URI baseUrl) {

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
    }
}
