package com.ai.gewu.controlplane.proxy;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;

class ProxyHeadersTests {

    @Test
    void forwardsIdentityAndApplicationHeadersButRemovesRequestTransportHeaders() {
        HttpHeaders source = new HttpHeaders();
        source.set(HttpHeaders.HOST, "java-control-plane:8081");
        source.set(HttpHeaders.CONNECTION, "keep-alive");
        source.set(HttpHeaders.TRANSFER_ENCODING, "chunked");
        source.setBearerAuth("fixture-token");
        source.set("X-Anonymous-Session", "anonymous-fixture");
        source.set(HttpHeaders.COOKIE, "session=fixture");
        source.set("X-Request-ID", "request-fixture");

        HttpHeaders target = new HttpHeaders();
        ProxyHeaders.copyEndToEnd(source, target, true);

        assertThat(target.containsHeader(HttpHeaders.HOST)).isFalse();
        assertThat(target.containsHeader(HttpHeaders.CONNECTION)).isFalse();
        assertThat(target.containsHeader(HttpHeaders.TRANSFER_ENCODING)).isFalse();
        assertThat(target.getFirst(HttpHeaders.AUTHORIZATION)).isEqualTo("Bearer fixture-token");
        assertThat(target.getFirst("X-Anonymous-Session")).isEqualTo("anonymous-fixture");
        assertThat(target.getFirst(HttpHeaders.COOKIE)).isEqualTo("session=fixture");
        assertThat(target.getFirst("X-Request-ID")).isEqualTo("request-fixture");
    }

    @Test
    void preservesResponseCookiesAndSseHeadersButRemovesTransportHeaders() {
        HttpHeaders source = new HttpHeaders();
        source.set(HttpHeaders.CONNECTION, "keep-alive");
        source.set(HttpHeaders.TRANSFER_ENCODING, "chunked");
        source.add(HttpHeaders.SET_COOKIE, "runtime=python; Path=/");
        source.set("X-Accel-Buffering", "no");

        HttpHeaders target = new HttpHeaders();
        ProxyHeaders.copyEndToEnd(source, target, false);

        assertThat(target.containsHeader(HttpHeaders.CONNECTION)).isFalse();
        assertThat(target.containsHeader(HttpHeaders.TRANSFER_ENCODING)).isFalse();
        assertThat(target.get(HttpHeaders.SET_COOKIE)).containsExactly("runtime=python; Path=/");
        assertThat(target.getFirst("X-Accel-Buffering")).isEqualTo("no");
    }
}
