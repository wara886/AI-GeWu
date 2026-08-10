package com.ai.gewu.controlplane.runtime;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

class SimpleAnalysisShadowContractTests {

    private static final Path CONTRACT_ROOT = Path.of("..", "..", "contracts");
    private final ObjectMapper objectMapper = new ObjectMapper();
    private final ShadowCheckpointCodec checkpointCodec = new ShadowCheckpointCodec(objectMapper);
    private final SimpleAnalysisShadowRuntime runtime = new SimpleAnalysisShadowRuntime(checkpointCodec);

    @Test
    void matchesAllTenPythonGoldenCasesAcrossFiftyDeterministicExecutions() throws Exception {
        JsonNode contract = objectMapper.readTree(Files.readAllBytes(
                CONTRACT_ROOT.resolve("shadow/v1/simple-analysis.json")));

        List<String> topology = new ArrayList<>();
        contract.path("topological_order").forEach(node -> topology.add(node.asText()));
        assertThat(topology).containsExactly(
                SimpleAnalysisShadowRuntime.VALIDATE,
                SimpleAnalysisShadowRuntime.GENERATE,
                SimpleAnalysisShadowRuntime.FINALIZE);
        int executions = 0;
        for (JsonNode fixture : contract.path("cases")) {
            for (int repeat = 0; repeat < 5; repeat++) {
                ShadowResult result = executeFixture(fixture);
                assertThat(result.status().value()).isEqualTo(fixture.path("expected_status").asText());
                assertThat(result.providerCalls()).isEqualTo(fixture.path("expected_provider_calls").asInt());
                assertThat(result.productionSideEffects()).isZero();
                assertThat(result.checkpointHash()).hasSize(64);
                if ("unknown_outcome".equals(fixture.path("name").asText())) {
                    assertThat(result.events()).anyMatch(event -> event.startsWith("reconciliation_required:"));
                    assertThat(result.events()).noneMatch(event -> event.startsWith("retry_scheduled:"));
                }
                executions++;
            }
        }

        assertThat(contract.path("cases").size()).isEqualTo(10);
        assertThat(executions).isEqualTo(50);
    }

    @Test
    void emitsTheSameCanonicalV2CheckpointBytesAndHashAsPython() throws Exception {
        JsonNode golden = objectMapper.readTree(Files.readAllBytes(
                CONTRACT_ROOT.resolve("checkpoint/v2/golden/simple-analysis.json")));
        Map<String, NodeStatus> statuses = new LinkedHashMap<>();
        statuses.put(SimpleAnalysisShadowRuntime.VALIDATE, NodeStatus.DONE);
        statuses.put(SimpleAnalysisShadowRuntime.GENERATE, NodeStatus.DONE);
        statuses.put(SimpleAnalysisShadowRuntime.FINALIZE, NodeStatus.DONE);
        Map<String, Integer> attempts = Map.of(
                SimpleAnalysisShadowRuntime.VALIDATE, 1,
                SimpleAnalysisShadowRuntime.GENERATE, 1,
                SimpleAnalysisShadowRuntime.FINALIZE, 1);

        String canonical = checkpointCodec.canonicalJson(
                RuntimeStatus.COMPLETED,
                statuses,
                attempts,
                "analyze agent runtime",
                "recorded analysis");
        String hash = checkpointCodec.hash(
                RuntimeStatus.COMPLETED,
                statuses,
                attempts,
                "analyze agent runtime",
                "recorded analysis");

        assertThat(canonical).isEqualTo(golden.path("canonical_json").asText());
        assertThat(hash).isEqualTo(golden.path("sha256").asText());
    }

    @Test
    void liveObserverReceivesTheExactPersistableRuntimeEventOrder() {
        List<String> observed = new ArrayList<>();

        ShadowResult result = runtime.execute(
                "Analyze Agent Runtime",
                new RecordedAiProvider(List.of(AiExecutionResult.completed("answer"))),
                ShadowOptions.fresh(1),
                observed::add);

        assertThat(observed).containsExactlyElementsOf(result.events());
        assertThat(observed).containsSubsequence(
                "run_started",
                "node_started:validate_and_normalize",
                "node_finished:validate_and_normalize",
                "node_started:generate_analysis",
                "node_finished:generate_analysis",
                "node_started:finalize_result",
                "node_finished:finalize_result",
                "run_completed");
    }

    private ShadowResult executeFixture(JsonNode fixture) {
        List<AiExecutionResult> plan = new ArrayList<>();
        for (JsonNode item : fixture.path("provider_plan")) {
            plan.add(switch (item.asText()) {
                case "completed" -> AiExecutionResult.completed("recorded analysis");
                case "safe_to_retry" -> AiExecutionResult.safeToRetry("connect_timeout");
                case "failed" -> AiExecutionResult.failed("invalid_request");
                case "unknown" -> AiExecutionResult.unknown("read_timeout");
                default -> throw new IllegalArgumentException("unknown provider fixture: " + item.asText());
            });
        }
        ResumeMode resumeMode = ResumeMode.valueOf(fixture.path("resume_mode").asText("NONE"));
        ShadowOptions options = new ShadowOptions(
                fixture.path("cancel_before_start").asBoolean(false),
                resumeMode,
                fixture.path("max_attempts").asInt());
        return runtime.execute(fixture.path("input").asText(), new RecordedAiProvider(plan), options);
    }
}
