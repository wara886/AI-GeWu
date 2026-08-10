package com.ai.gewu.controlplane.proxy;

import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.http.server.reactive.ServerHttpRequest;
import org.springframework.http.server.reactive.ServerHttpResponse;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

@RestController
public class PythonProxyController {

    private final PythonRuntimeProxy proxy;

    public PythonProxyController(PythonRuntimeProxy proxy) {
        this.proxy = proxy;
    }

    @RequestMapping("/api/**")
    public Mono<Void> proxy(
            ServerHttpRequest request,
            ServerHttpResponse response,
            @RequestBody(required = false) Flux<DataBuffer> body) {
        Flux<DataBuffer> requestBody = body == null ? Flux.empty() : body;
        return proxy.forward(
                request.getMethod(), request.getURI(), request.getHeaders(), requestBody, response);
    }
}
