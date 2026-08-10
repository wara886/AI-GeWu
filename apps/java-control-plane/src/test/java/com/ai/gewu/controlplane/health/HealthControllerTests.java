package com.ai.gewu.controlplane.health;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.time.Duration;
import java.util.List;
import java.util.Map;

import com.ai.gewu.controlplane.analysis.SimpleAnalysisProperties;
import com.ai.gewu.controlplane.config.PythonRuntimeProperties;
import com.ai.gewu.controlplane.database.DatabaseProperties;
import org.junit.jupiter.api.Test;
import org.springframework.http.ResponseEntity;
import org.springframework.web.reactive.function.client.WebClient;

class HealthControllerTests {

	@Test
	void javaRuntimeReadinessFailsClosedWhenItsDatabaseIsDisabled() {
		DatabaseProperties database = new DatabaseProperties();
		SimpleAnalysisProperties simpleAnalysis = new SimpleAnalysisProperties(
				true,
				"readiness-internal-secret-at-least-32-bytes",
				2,
				Duration.ofMinutes(5),
				100,
				"");

		assertThat(new JavaDatabaseReadiness(database, simpleAnalysis).ready()).isFalse();
	}

    @Test
    void reportsUnavailablePythonRuntimeWithoutClaimingJavaIsDead() {
        HealthController controller = new HealthController(
                WebClient.builder().build(),
                new PythonRuntimeProperties(
                        URI.create("http://127.0.0.1:0"),
                        Duration.ofSeconds(1),
                        Duration.ofSeconds(1)));

        ResponseEntity<String> readiness = controller.readyz().block(Duration.ofSeconds(2));
        ResponseEntity<Object> health = controller.health().block(Duration.ofSeconds(2));

        assertThat(readiness).isNotNull();
        assertThat(readiness.getStatusCode().value()).isEqualTo(503);
        assertThat(readiness.getBody()).isEqualTo("not ready: python-runtime");
        assertThat(health).isNotNull();
        assertThat(health.getStatusCode().value()).isEqualTo(200);
        assertThat(health.getBody()).isInstanceOf(Map.class);
        Map<?, ?> body = (Map<?, ?>) health.getBody();
        assertThat(body.get("status")).isEqualTo("degraded");
        assertThat(body.get("degraded_dependencies")).isEqualTo(List.of("python-runtime"));
        assertThat(controller.healthz()).isEqualTo("ok");
    }
}
