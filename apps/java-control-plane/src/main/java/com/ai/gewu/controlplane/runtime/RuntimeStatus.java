package com.ai.gewu.controlplane.runtime;

import java.util.Arrays;

public enum RuntimeStatus {
    CREATED("created"),
    RUNNING("running"),
    COMPLETED("completed"),
    FAILED("failed"),
    CANCELLED("cancelled"),
    INTERRUPTED("interrupted"),
    WAITING_FOR_USER("waiting_for_user");

    private final String value;

    RuntimeStatus(String value) {
        this.value = value;
    }

    public String value() {
        return value;
    }

    public static RuntimeStatus fromValue(String value) {
        return Arrays.stream(values())
                .filter(status -> status.value.equals(value))
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException("unknown runtime status: " + value));
    }
}
