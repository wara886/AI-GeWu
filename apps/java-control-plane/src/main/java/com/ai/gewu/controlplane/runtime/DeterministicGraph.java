package com.ai.gewu.controlplane.runtime;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.TreeMap;

public final class DeterministicGraph {

    private final Map<String, GraphNodeDefinition> nodes;

    public DeterministicGraph(List<GraphNodeDefinition> definitions) {
        TreeMap<String, GraphNodeDefinition> indexed = new TreeMap<>();
        for (GraphNodeDefinition definition : definitions) {
            if (indexed.putIfAbsent(definition.id(), definition) != null) {
                throw new IllegalArgumentException("duplicate node id: " + definition.id());
            }
        }
        for (GraphNodeDefinition node : indexed.values()) {
            for (String dependency : node.dependsOn()) {
                if (!indexed.containsKey(dependency)) {
                    throw new IllegalArgumentException(
                            "node " + node.id() + " depends on missing node " + dependency);
                }
                if (node.id().equals(dependency)) {
                    throw new IllegalArgumentException("node " + node.id() + " cannot depend on itself");
                }
            }
        }
        this.nodes = Map.copyOf(indexed);
        topologicalOrder();
    }

    public List<String> topologicalOrder() {
        Map<String, Integer> inDegree = new HashMap<>();
        Map<String, Set<String>> children = new HashMap<>();
        nodes.keySet().forEach(id -> {
            inDegree.put(id, 0);
            children.put(id, new HashSet<>());
        });
        nodes.values().forEach(node -> node.dependsOn().forEach(dependency -> {
            inDegree.compute(node.id(), (ignored, value) -> value + 1);
            children.get(dependency).add(node.id());
        }));

        PriorityQueue<String> ready = new PriorityQueue<>();
        inDegree.forEach((id, degree) -> {
            if (degree == 0) {
                ready.add(id);
            }
        });
        List<String> order = new ArrayList<>();
        while (!ready.isEmpty()) {
            String current = ready.remove();
            order.add(current);
            children.get(current).stream().sorted().forEach(child -> {
                int degree = inDegree.compute(child, (ignored, value) -> value - 1);
                if (degree == 0) {
                    ready.add(child);
                }
            });
        }
        if (order.size() != nodes.size()) {
            throw new IllegalArgumentException(
                    "task graph contains a cycle: processed " + order.size() + "/" + nodes.size());
        }
        return List.copyOf(order);
    }
}
