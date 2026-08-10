package com.ai.gewu.controlplane.runtime;

import java.util.List;
import java.util.Map;

public record ShadowResult(
        RuntimeStatus status,
        Map<String, NodeStatus> nodeStatuses,
        Map<String, Integer> attempts,
        List<String> executedNodes,
        List<String> events,
        int providerCalls,
        int productionSideEffects,
        String normalizedInput,
        String output,
        String checkpointHash) {
}
