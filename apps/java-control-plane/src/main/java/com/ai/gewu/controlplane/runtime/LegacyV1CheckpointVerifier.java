package com.ai.gewu.controlplane.runtime;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import org.springframework.stereotype.Component;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.SerializationFeature;

@Component
public class LegacyV1CheckpointVerifier {

    private final ObjectMapper canonicalMapper;

    public LegacyV1CheckpointVerifier(ObjectMapper objectMapper) {
        this.canonicalMapper = objectMapper;
    }

    public JsonNode parseAndVerify(byte[] checkpointBytes) {
        try {
            JsonNode root = canonicalMapper.readTree(checkpointBytes);
            if (!"graph-runtime-v1".equals(root.path("checkpoint_version").asText())) {
                throw new IllegalArgumentException("unsupported legacy checkpoint version");
            }
            String expected = root.path("graph_fingerprint").asText();
            String actual = graphFingerprint(root);
            if (!MessageDigest.isEqual(
                    expected.getBytes(StandardCharsets.US_ASCII),
                    actual.getBytes(StandardCharsets.US_ASCII))) {
                throw new IllegalArgumentException("graph checkpoint fingerprint mismatch");
            }
            return root;
        } catch (IllegalArgumentException exception) {
            throw exception;
        } catch (Exception exception) {
            throw new IllegalArgumentException("invalid legacy checkpoint", exception);
        }
    }

    String graphFingerprint(JsonNode root) throws Exception {
        List<Map<String, Object>> definitions = new ArrayList<>();
        for (JsonNode node : root.path("graph").path("nodes")) {
            Map<String, Object> definition = new TreeMap<>();
            definition.put("id", node.path("id").asText());
            definition.put("name", node.path("name").asText());
            definition.put("executor", node.path("executor").asText());
            definition.put("params", canonicalMapper.treeToValue(node.path("params"), Object.class));
            definition.put(
                    "depends_on", canonicalMapper.treeToValue(node.path("depends_on"), Object.class));
            definition.put("race_group", node.path("race_group").asText());
            definition.put("side_effecting", node.path("side_effecting").asBoolean());
            definition.put("idempotency_key", node.path("idempotency_key").asText());
            definitions.add(definition);
        }
        definitions.sort(Comparator.comparing(item -> String.valueOf(item.get("id"))));
        Map<String, Object> payload = new TreeMap<>();
        payload.put("executor_version", root.path("executor_version").asText());
        payload.put("nodes", definitions);
        byte[] canonical = canonicalMapper.writer(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS)
                .writeValueAsBytes(payload);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(canonical));
    }
}
