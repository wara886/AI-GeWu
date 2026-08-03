from dataclasses import FrozenInstanceError

import pytest

from internal.sandbox import (
    SANDBOX_MAX_COMMAND_CHARS,
    SandboxConfig,
    SandboxPolicySnapshot,
    exec_command_sandbox,
)


def test_policy_snapshot_preserves_normalized_config_and_is_immutable():
    cfg = SandboxConfig(
        backend="mock",
        timeout_s=17,
        max_output=2345,
        memory_mb=192,
        cpu_percent=25,
        max_pids=12,
    )

    policy = SandboxPolicySnapshot.from_obj(cfg)

    assert policy.backend == "mock"
    assert policy.timeout_s == 17
    assert policy.max_output == 2345
    assert policy.memory_mb == 192
    assert policy.cpu_percent == 25
    assert policy.max_pids == 12
    assert policy.max_command_chars == SANDBOX_MAX_COMMAND_CHARS
    with pytest.raises(FrozenInstanceError):
        policy.timeout_s = 99


def test_executor_and_validator_share_the_policy_command_limit():
    cfg = SandboxConfig(backend="mock", timeout_s=9)

    accepted = exec_command_sandbox({"command": "x" * SANDBOX_MAX_COMMAND_CHARS}, cfg)
    rejected = exec_command_sandbox({"command": "x" * (SANDBOX_MAX_COMMAND_CHARS + 1)}, cfg)

    # The boundary-sized command reaches allowlist validation; the larger one
    # is rejected earlier by the shared length policy.
    assert "最大长度" not in accepted.validation.reason
    assert "500" in rejected.validation.reason
    assert rejected.exit_code == -1
