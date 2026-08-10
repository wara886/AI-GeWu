package com.ai.gewu.controlplane.runtime;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import org.springframework.stereotype.Component;

@Component
public class SimpleAnalysisShadowRuntime {

    public static final String VALIDATE = "validate_and_normalize";
    public static final String GENERATE = "generate_analysis";
    public static final String FINALIZE = "finalize_result";

    private final RuntimeStateMachine stateMachine = new RuntimeStateMachine();
    private final ShadowCheckpointCodec checkpointCodec;
    private final List<String> order;

    public SimpleAnalysisShadowRuntime(ShadowCheckpointCodec checkpointCodec) {
        this.checkpointCodec = checkpointCodec;
        this.order = new DeterministicGraph(List.of(
                        new GraphNodeDefinition(VALIDATE, List.of()),
                        new GraphNodeDefinition(GENERATE, List.of(VALIDATE)),
                        new GraphNodeDefinition(FINALIZE, List.of(GENERATE))))
                .topologicalOrder();
    }

    public ShadowResult execute(
            String input, AiProvider provider, ShadowOptions options) {
        return execute(input, provider, options, RuntimeEventObserver.NOOP);
    }

    public ShadowResult execute(
            String input,
            AiProvider provider,
            ShadowOptions options,
            RuntimeEventObserver observer) {
        Map<String, NodeStatus> nodes = initialNodeStatuses();
        Map<String, Integer> attempts = new LinkedHashMap<>();
        List<String> executed = new ArrayList<>();
        List<String> events = new ArrayList<>();
        RuntimeStatus status = RuntimeStatus.CREATED;
        String normalized = "";
        String output = "";

        if (options.cancelBeforeStart()) {
            status = stateMachine.transition(status, RuntimeStatus.CANCELLED);
            nodes.replaceAll((ignored, nodeStatus) -> NodeStatus.CANCELLED);
            record(events, observer, "run_cancelled");
            return result(status, nodes, attempts, executed, events, provider, normalized, output);
        }

        if (options.resumeMode() != ResumeMode.NONE) {
            status = RuntimeStatus.INTERRUPTED;
            normalized = normalize(input);
            nodes.put(VALIDATE, NodeStatus.DONE);
            attempts.put(VALIDATE, 1);
            if (options.resumeMode() == ResumeMode.RUNNING_SAFE) {
                nodes.put(GENERATE, NodeStatus.RUNNING);
                attempts.put(GENERATE, 1);
                nodes.put(GENERATE, NodeStatus.PENDING);
                record(events, observer, "running_node_reset_after_not_started");
            } else if (options.resumeMode() == ResumeMode.DONE_SKIP) {
                nodes.put(GENERATE, NodeStatus.DONE);
                attempts.put(GENERATE, 1);
                output = "recorded analysis";
            }
            status = stateMachine.transition(status, RuntimeStatus.RUNNING);
            record(events, observer, "run_resumed");
        } else {
            status = stateMachine.transition(status, RuntimeStatus.RUNNING);
            record(events, observer, "run_started");
        }

        for (String nodeId : order) {
            if (nodes.get(nodeId) == NodeStatus.DONE) {
                record(events, observer, "node_skipped_done:" + nodeId);
                continue;
            }
            nodes.put(nodeId, NodeStatus.RUNNING);
            executed.add(nodeId);
            record(events, observer, "node_started:" + nodeId);

            if (VALIDATE.equals(nodeId)) {
                attempts.merge(nodeId, 1, Integer::sum);
                normalized = normalize(input);
                if (normalized.isBlank()) {
                    nodes.put(nodeId, NodeStatus.FAILED);
                    status = stateMachine.transition(status, RuntimeStatus.FAILED);
                    record(events, observer, "node_failed:empty_input");
                    return result(status, nodes, attempts, executed, events, provider, normalized, output);
                }
                nodes.put(nodeId, NodeStatus.DONE);
                record(events, observer, "node_finished:" + nodeId);
                continue;
            }

            if (GENERATE.equals(nodeId)) {
                AiExecutionResult aiResult = null;
                while (attempts.getOrDefault(nodeId, 0) < options.maxAttempts()) {
                    int attempt = attempts.merge(nodeId, 1, Integer::sum);
                    aiResult = provider.generate(normalized, attempt);
                    if (aiResult.success()) {
                        output = aiResult.data();
                        nodes.put(nodeId, NodeStatus.DONE);
                        record(events, observer, "node_finished:" + nodeId);
                        break;
                    }
                    if (aiResult.executionOutcome() == ExecutionOutcome.UNKNOWN) {
                        nodes.put(nodeId, NodeStatus.FAILED);
                        status = stateMachine.transition(status, RuntimeStatus.INTERRUPTED);
                        record(events, observer, "reconciliation_required:" + aiResult.errorCode());
                        return result(status, nodes, attempts, executed, events, provider, normalized, output);
                    }
                    if (aiResult.retryDisposition() == RetryDisposition.SAFE_TO_RETRY
                            && attempt < options.maxAttempts()) {
                        record(events, observer, "retry_scheduled:" + attempt);
                        continue;
                    }
                    nodes.put(nodeId, NodeStatus.FAILED);
                    status = stateMachine.transition(status, RuntimeStatus.FAILED);
                    record(events, observer, "node_failed:" + aiResult.errorCode());
                    return result(status, nodes, attempts, executed, events, provider, normalized, output);
                }
                if (nodes.get(nodeId) != NodeStatus.DONE) {
                    nodes.put(nodeId, NodeStatus.FAILED);
                    status = stateMachine.transition(status, RuntimeStatus.FAILED);
                    record(events, observer, "node_failed:attempts_exhausted");
                    return result(status, nodes, attempts, executed, events, provider, normalized, output);
                }
                continue;
            }

            attempts.merge(nodeId, 1, Integer::sum);
            nodes.put(nodeId, NodeStatus.DONE);
            record(events, observer, "node_finished:" + nodeId);
        }

        status = stateMachine.transition(status, RuntimeStatus.COMPLETED);
        record(events, observer, "run_completed");
        return result(status, nodes, attempts, executed, events, provider, normalized, output);
    }

    private ShadowResult result(
            RuntimeStatus status,
            Map<String, NodeStatus> nodes,
            Map<String, Integer> attempts,
            List<String> executed,
            List<String> events,
            AiProvider provider,
            String normalized,
            String output) {
        String hash = checkpointCodec.hash(status, nodes, attempts, normalized, output);
        return new ShadowResult(
                status,
                Map.copyOf(nodes),
                Map.copyOf(attempts),
                List.copyOf(executed),
                List.copyOf(events),
                provider.calls(),
                0,
                normalized,
                output,
                hash);
    }

    private static Map<String, NodeStatus> initialNodeStatuses() {
        Map<String, NodeStatus> nodes = new LinkedHashMap<>();
        nodes.put(VALIDATE, NodeStatus.PENDING);
        nodes.put(GENERATE, NodeStatus.PENDING);
        nodes.put(FINALIZE, NodeStatus.PENDING);
        return nodes;
    }

    private static void record(
            List<String> events, RuntimeEventObserver observer, String event) {
        events.add(event);
        observer.onEvent(event);
    }

    private static String normalize(String input) {
        return String.valueOf(input == null ? "" : input).trim().replaceAll("\\s+", " ")
                .toLowerCase(Locale.ROOT);
    }
}
