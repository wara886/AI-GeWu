package com.ai.gewu.controlplane.config;

import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.time.Duration;

import org.junit.jupiter.api.Test;

class PythonRuntimePropertiesTests {

    @Test
    void rejectsNonHttpOrPathScopedRuntimeTargets() {
        assertThatIllegalArgumentException()
                .isThrownBy(() -> properties("file:///tmp/runtime"));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> properties("http://localhost:8080/prefix"));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> properties("http://localhost:8080?q=1"));
    }

    @Test
    void appliesBoundedProxyTimeoutDefaults() {
        PythonRuntimeProperties properties =
                properties("http://localhost:8080");

        assertThat(properties.connectTimeout()).isEqualTo(Duration.ofSeconds(3));
        assertThat(properties.readTimeout()).isEqualTo(Duration.ofSeconds(180));
        assertThatIllegalArgumentException().isThrownBy(() -> new PythonRuntimeProperties(
                URI.create("http://localhost:8080"), Duration.ZERO, Duration.ofSeconds(1)));
    }

    private static PythonRuntimeProperties properties(String uri) {
        return new PythonRuntimeProperties(
                URI.create(uri), Duration.ofSeconds(3), Duration.ofSeconds(180));
    }
}
