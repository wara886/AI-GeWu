package com.ai.gewu.controlplane.runtime;

import java.util.Map;
import java.util.Set;

public final class RuntimeStateMachine {

    private static final Map<RuntimeStatus, Set<RuntimeStatus>> ALLOWED = Map.of(
            RuntimeStatus.CREATED, Set.of(RuntimeStatus.RUNNING, RuntimeStatus.CANCELLED),
            RuntimeStatus.RUNNING, Set.of(
                    RuntimeStatus.COMPLETED,
                    RuntimeStatus.FAILED,
                    RuntimeStatus.CANCELLED,
                    RuntimeStatus.INTERRUPTED),
            RuntimeStatus.INTERRUPTED, Set.of(
                    RuntimeStatus.RUNNING, RuntimeStatus.CANCELLED, RuntimeStatus.FAILED),
            RuntimeStatus.WAITING_FOR_USER, Set.of(RuntimeStatus.RUNNING, RuntimeStatus.CANCELLED));

    public RuntimeStatus transition(RuntimeStatus current, RuntimeStatus target) {
        if (!ALLOWED.getOrDefault(current, Set.of()).contains(target)) {
            throw new IllegalStateException(
                    "illegal runtime status transition: " + current.value() + " -> " + target.value());
        }
        return target;
    }

    public boolean terminal(RuntimeStatus status) {
        return status == RuntimeStatus.COMPLETED
                || status == RuntimeStatus.FAILED
                || status == RuntimeStatus.CANCELLED;
    }
}
