package com.ai.gewu.controlplane.runtime;

import java.util.ArrayDeque;
import java.util.List;
import java.util.Queue;

public final class RecordedAiProvider {

    private final Queue<AiExecutionResult> results;
    private int calls;

    public RecordedAiProvider(List<AiExecutionResult> results) {
        this.results = new ArrayDeque<>(results == null ? List.of() : results);
    }

    public AiExecutionResult generate(String normalizedInput, int attempt) {
        calls++;
        AiExecutionResult result = results.poll();
        if (result == null) {
            throw new IllegalStateException("recorded provider fixture exhausted");
        }
        return result;
    }

    public int calls() {
        return calls;
    }
}
