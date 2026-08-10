package com.ai.gewu.controlplane.runtime;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.ObjectMapper;

class LegacyV1CheckpointVerifierTests {

    private static final Path FIXTURE_ROOT = Path.of("..", "..", "contracts", "checkpoint", "v1");
    private final LegacyV1CheckpointVerifier verifier =
            new LegacyV1CheckpointVerifier(new ObjectMapper());

    @Test
    void parsesAndVerifiesAllFrozenPythonV1Fingerprints() throws Exception {
        for (String name : List.of("simple.json", "retry.json", "race.json", "replan.json", "side-effect.json")) {
            byte[] bytes = Files.readAllBytes(FIXTURE_ROOT.resolve(name));
            assertThat(verifier.parseAndVerify(bytes).path("checkpoint_version").asText())
                    .isEqualTo("graph-runtime-v1");
        }
    }

    @Test
    void rejectsAValidJsonCheckpointWhoseGraphDefinitionWasChanged() throws Exception {
        String checkpoint = Files.readString(FIXTURE_ROOT.resolve("simple.json"))
                .replace("contract fixture", "tampered fixture");

        assertThatIllegalArgumentException()
                .isThrownBy(() -> verifier.parseAndVerify(checkpoint.getBytes(java.nio.charset.StandardCharsets.UTF_8)))
                .withMessage("graph checkpoint fingerprint mismatch");
    }
}
