package com.ai.gewu.controlplane.runtime;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Map;
import java.util.TreeMap;

import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.SerializationFeature;

@Component
public class ShadowCheckpointCodec {

    public static final String VERSION = "graph-runtime-v2";
    private final ObjectMapper canonicalMapper;

    public ShadowCheckpointCodec(ObjectMapper objectMapper) {
        this.canonicalMapper = objectMapper;
    }

    public byte[] canonicalBytes(
            RuntimeStatus status,
            Map<String, NodeStatus> nodeStatuses,
            Map<String, Integer> attempts,
            String normalizedInput,
            String output) {
        try {
            Map<String, String> serializedStatuses = new TreeMap<>();
            nodeStatuses.forEach((id, nodeStatus) -> serializedStatuses.put(id, nodeStatus.value()));
            Map<String, Object> checkpoint = new TreeMap<>();
            checkpoint.put("attempts", new TreeMap<>(attempts));
            checkpoint.put("capability", "simple_analysis");
            checkpoint.put("checkpoint_version", VERSION);
            checkpoint.put("node_statuses", serializedStatuses);
            checkpoint.put("normalized_input", normalizedInput == null ? "" : normalizedInput);
            checkpoint.put("output", output == null ? "" : output);
            checkpoint.put("run_status", status.value());
            return canonicalMapper.writer(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS)
                    .writeValueAsBytes(checkpoint);
        } catch (Exception exception) {
            throw new IllegalStateException("cannot serialize shadow checkpoint", exception);
        }
    }

    public String hash(
            RuntimeStatus status,
            Map<String, NodeStatus> nodeStatuses,
            Map<String, Integer> attempts,
            String normalizedInput,
            String output) {
        try {
            byte[] bytes = canonicalBytes(status, nodeStatuses, attempts, normalizedInput, output);
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (Exception exception) {
            throw new IllegalStateException("cannot hash shadow checkpoint", exception);
        }
    }

    public String canonicalJson(
            RuntimeStatus status,
            Map<String, NodeStatus> nodeStatuses,
            Map<String, Integer> attempts,
            String normalizedInput,
            String output) {
        return new String(
                canonicalBytes(status, nodeStatuses, attempts, normalizedInput, output),
                StandardCharsets.UTF_8);
    }
}
