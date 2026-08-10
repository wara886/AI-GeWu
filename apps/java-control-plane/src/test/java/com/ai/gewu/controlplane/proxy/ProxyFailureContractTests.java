package com.ai.gewu.controlplane.proxy;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import com.ai.gewu.controlplane.config.PythonRuntimeProperties;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.ResponseEntity;
import org.springframework.mock.http.server.reactive.MockServerHttpResponse;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import reactor.core.publisher.Flux;

class ProxyFailureContractTests {

    @Test
    void mapsConnectionFailureToUnknownOutcomeGatewayError() {
        PythonRuntimeProxy proxy = new PythonRuntimeProxy(
                WebClient.builder().build(),
                new PythonRuntimeProperties(
                        URI.create("http://127.0.0.1:0"),
                        Duration.ofSeconds(1),
                        Duration.ofSeconds(1)));
        AtomicReference<WebClientRequestException> failure = new AtomicReference<>();

        proxy.forward(
                        HttpMethod.POST,
                        URI.create("http://java-control-plane/api/chat"),
                        new HttpHeaders(),
                        Flux.empty(),
                        new MockServerHttpResponse())
                .doOnError(WebClientRequestException.class, failure::set)
                .onErrorComplete()
                .block(Duration.ofSeconds(2));

        assertThat(failure.get()).isNotNull();
        ResponseEntity<Map<String, Object>> response =
                new ProxyErrorHandler().upstreamUnavailable(failure.get());
        assertThat(response.getStatusCode().value()).isEqualTo(502);
        assertThat(response.getBody()).containsEntry("success", false);
        assertThat(response.getBody()).containsEntry("error_code", "python_runtime_unavailable");
        assertThat(response.getBody().get("message").toString()).contains("outcome is unknown");
    }
}
