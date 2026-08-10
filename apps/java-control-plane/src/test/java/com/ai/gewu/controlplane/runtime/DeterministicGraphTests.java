package com.ai.gewu.controlplane.runtime;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

import java.util.List;

import org.junit.jupiter.api.Test;

class DeterministicGraphTests {

    @Test
    void sortsReadyNodesAndRejectsInvalidDependencies() {
        DeterministicGraph graph = new DeterministicGraph(List.of(
                new GraphNodeDefinition("finalize", List.of("alpha", "beta")),
                new GraphNodeDefinition("beta", List.of()),
                new GraphNodeDefinition("alpha", List.of())));

        assertThat(graph.topologicalOrder()).containsExactly("alpha", "beta", "finalize");
        assertThatIllegalArgumentException().isThrownBy(() -> new DeterministicGraph(List.of(
                new GraphNodeDefinition("orphan", List.of("missing")))));
        assertThatIllegalArgumentException().isThrownBy(() -> new DeterministicGraph(List.of(
                new GraphNodeDefinition("a", List.of("b")),
                new GraphNodeDefinition("b", List.of("a")))));
    }
}
