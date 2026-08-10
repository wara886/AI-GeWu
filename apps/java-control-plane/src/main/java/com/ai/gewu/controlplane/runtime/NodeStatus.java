package com.ai.gewu.controlplane.runtime;

public enum NodeStatus {
    PENDING("pending"),
    RUNNING("running"),
    DONE("done"),
    FAILED("failed"),
    CANCELLED("cancelled");

    private final String value;

    NodeStatus(String value) {
        this.value = value;
    }

    public String value() {
        return value;
    }
}
