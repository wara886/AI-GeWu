package com.ai.gewu.controlplane.health;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.ai.gewu.controlplane.config.PythonRuntimeProperties;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

@RestController
public class HealthController {

    private final WebClient webClient;
    private final PythonRuntimeProperties properties;
    private final JavaDatabaseReadiness javaDatabaseReadiness;

    @Autowired
    public HealthController(
            @Qualifier("pythonRuntimeWebClient") WebClient webClient,
            PythonRuntimeProperties properties,
            JavaDatabaseReadiness javaDatabaseReadiness) {
        this.webClient = webClient;
        this.properties = properties;
        this.javaDatabaseReadiness = javaDatabaseReadiness;
    }

    HealthController(WebClient webClient, PythonRuntimeProperties properties) {
        this(webClient, properties, JavaDatabaseReadiness.disabled());
    }

    @GetMapping(value = "/healthz", produces = MediaType.TEXT_PLAIN_VALUE)
    public String healthz() {
        return "ok";
    }

    @GetMapping(value = "/readyz", produces = MediaType.TEXT_PLAIN_VALUE)
    public Mono<ResponseEntity<String>> readyz() {
        return Mono.fromCallable(javaDatabaseReadiness::ready)
                .subscribeOn(Schedulers.boundedElastic())
                .flatMap(ready -> ready
                        ? textHealth("/readyz")
                        : Mono.just(ResponseEntity.status(503)
                                .contentType(MediaType.TEXT_PLAIN)
                                .body("not ready: java-runtime-database")))
                .onErrorResume(WebClientRequestException.class, ignored -> Mono.just(
                        ResponseEntity.status(503)
                                .contentType(MediaType.TEXT_PLAIN)
                                .body("not ready: python-runtime")));
    }

    @GetMapping(value = "/health", produces = MediaType.APPLICATION_JSON_VALUE)
    public Mono<ResponseEntity<Object>> health() {
        return webClient.get()
                .uri(properties.baseUrl().resolve("/health"))
                .exchangeToMono(response -> response.bodyToMono(Object.class)
                        .defaultIfEmpty(Map.of())
                        .map(body -> ResponseEntity.status(response.statusCode()).body(body)))
                .onErrorResume(WebClientRequestException.class, ignored ->
                        Mono.just(ResponseEntity.status(200).body(degradedHealth())));
    }

    private Mono<ResponseEntity<String>> textHealth(String path) {
        return webClient.get()
                .uri(properties.baseUrl().resolve(path))
                .exchangeToMono(response -> response.bodyToMono(String.class)
                        .defaultIfEmpty("")
                        .map(body -> ResponseEntity.status(response.statusCode())
                                .contentType(MediaType.TEXT_PLAIN)
                                .body(body)));
    }

    private Map<String, Object> degradedHealth() {
        Map<String, Object> health = new LinkedHashMap<>();
        health.put("status", "degraded");
        health.put("postgresql", "unknown");
        health.put("milvus", "unknown");
        health.put("elasticsearch", "unknown");
        health.put("kafka", "unknown");
        health.put("neo4j", "unknown");
        health.put("configured", Map.of());
        health.put("degraded_dependencies", List.of("python-runtime"));
        return health;
    }
}
