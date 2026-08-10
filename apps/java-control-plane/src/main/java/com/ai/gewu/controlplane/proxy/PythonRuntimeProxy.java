package com.ai.gewu.controlplane.proxy;

import java.net.URI;

import com.ai.gewu.controlplane.config.PythonRuntimeProperties;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.server.reactive.ServerHttpResponse;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.util.UriComponentsBuilder;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

@Service
public class PythonRuntimeProxy {

    private final WebClient webClient;
    private final PythonRuntimeProperties properties;

    public PythonRuntimeProxy(
            @Qualifier("pythonRuntimeWebClient") WebClient webClient,
            PythonRuntimeProperties properties) {
        this.webClient = webClient;
        this.properties = properties;
    }

    public Mono<Void> forward(
            HttpMethod method,
            URI incomingUri,
            HttpHeaders incomingHeaders,
            Flux<DataBuffer> incomingBody,
            ServerHttpResponse outgoingResponse) {
        URI target = targetUri(incomingUri);
        return webClient
                .method(method)
                .uri(target)
                .headers(headers -> ProxyHeaders.copyEndToEnd(incomingHeaders, headers, true))
                .body(BodyInserters.fromDataBuffers(incomingBody))
                .exchangeToMono(response -> {
                    outgoingResponse.setStatusCode(response.statusCode());
                    ProxyHeaders.copyEndToEnd(
                            response.headers().asHttpHeaders(), outgoingResponse.getHeaders(), false);
                    return outgoingResponse.writeWith(response.bodyToFlux(DataBuffer.class));
                });
    }

    URI targetUri(URI incomingUri) {
        return UriComponentsBuilder.fromUri(properties.baseUrl())
                .replacePath(incomingUri.getRawPath())
                .replaceQuery(incomingUri.getRawQuery())
                .build(true)
                .toUri();
    }
}
