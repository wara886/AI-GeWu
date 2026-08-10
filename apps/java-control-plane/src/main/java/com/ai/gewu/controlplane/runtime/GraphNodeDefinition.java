package com.ai.gewu.controlplane.runtime;

import java.util.List;

public record GraphNodeDefinition(String id, List<String> dependsOn) {

    public GraphNodeDefinition {
        if (id == null || id.isBlank()) {
            throw new IllegalArgumentException("node id cannot be empty");
        }
        dependsOn = dependsOn == null ? List.of() : List.copyOf(dependsOn);
    }
}
