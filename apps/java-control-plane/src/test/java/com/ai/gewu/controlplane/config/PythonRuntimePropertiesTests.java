package com.ai.gewu.controlplane.config;

import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

import java.net.URI;

import org.junit.jupiter.api.Test;

class PythonRuntimePropertiesTests {

    @Test
    void rejectsNonHttpOrPathScopedRuntimeTargets() {
        assertThatIllegalArgumentException()
                .isThrownBy(() -> new PythonRuntimeProperties(URI.create("file:///tmp/runtime")));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> new PythonRuntimeProperties(URI.create("http://localhost:8080/prefix")));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> new PythonRuntimeProperties(URI.create("http://localhost:8080?q=1")));
    }
}
