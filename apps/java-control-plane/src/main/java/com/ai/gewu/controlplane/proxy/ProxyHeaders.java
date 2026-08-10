package com.ai.gewu.controlplane.proxy;

import java.util.Locale;
import java.util.Set;

import org.springframework.http.HttpHeaders;

final class ProxyHeaders {

    private static final Set<String> HOP_BY_HOP = Set.of(
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade");

    private ProxyHeaders() {
    }

    static void copyEndToEnd(HttpHeaders source, HttpHeaders target, boolean request) {
        source.forEach((name, values) -> {
            String normalized = name.toLowerCase(Locale.ROOT);
            if (HOP_BY_HOP.contains(normalized) || (request && "host".equals(normalized))) {
                return;
            }
            target.put(name, values);
        });
    }
}
