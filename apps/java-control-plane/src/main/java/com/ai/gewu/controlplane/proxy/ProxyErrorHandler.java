package com.ai.gewu.controlplane.proxy;

import java.util.Map;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.reactive.function.client.WebClientRequestException;

@RestControllerAdvice
public class ProxyErrorHandler {

    @ExceptionHandler(WebClientRequestException.class)
    ResponseEntity<Map<String, Object>> upstreamUnavailable(WebClientRequestException exception) {
        return ResponseEntity.status(HttpStatus.BAD_GATEWAY).body(Map.of(
                "success", false,
                "error_code", "python_runtime_unavailable",
                "message", "Python Runtime is unavailable; task outcome is unknown."));
    }
}
