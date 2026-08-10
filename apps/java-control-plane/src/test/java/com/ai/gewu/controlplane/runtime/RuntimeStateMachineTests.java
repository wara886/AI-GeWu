package com.ai.gewu.controlplane.runtime;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;

import org.junit.jupiter.api.Test;

class RuntimeStateMachineTests {

    private final RuntimeStateMachine machine = new RuntimeStateMachine();

    @Test
    void usesTheExistingPythonStatusValuesAndAllowsOnlyFrozenTransitions() {
        assertThat(RuntimeStatus.CREATED.value()).isEqualTo("created");
        assertThat(RuntimeStatus.WAITING_FOR_USER.value()).isEqualTo("waiting_for_user");
        assertThat(RuntimeStatus.fromValue("interrupted")).isEqualTo(RuntimeStatus.INTERRUPTED);
        assertThat(machine.transition(RuntimeStatus.CREATED, RuntimeStatus.RUNNING))
                .isEqualTo(RuntimeStatus.RUNNING);
        assertThat(machine.transition(RuntimeStatus.INTERRUPTED, RuntimeStatus.RUNNING))
                .isEqualTo(RuntimeStatus.RUNNING);
        assertThatIllegalStateException()
                .isThrownBy(() -> machine.transition(RuntimeStatus.COMPLETED, RuntimeStatus.RUNNING));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> RuntimeStatus.fromValue("queued"));
    }

    @Test
    void rejectsUnsafeUnknownOutcomeRetryCombinations() {
        assertThatIllegalArgumentException().isThrownBy(() -> new AiExecutionResult(
                false,
                "",
                "read_timeout",
                ExecutionOutcome.UNKNOWN,
                RetryDisposition.SAFE_TO_RETRY,
                "provider-request"));
        assertThat(AiExecutionResult.unknown("read_timeout").retryDisposition())
                .isEqualTo(RetryDisposition.RECONCILE_REQUIRED);
    }
}
