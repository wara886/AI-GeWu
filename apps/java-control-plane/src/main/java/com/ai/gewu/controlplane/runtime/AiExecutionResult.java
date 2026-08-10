package com.ai.gewu.controlplane.runtime;

public record AiExecutionResult(
        boolean success,
        String data,
        String errorCode,
        ExecutionOutcome executionOutcome,
        RetryDisposition retryDisposition,
        String providerRequestId) {

    public AiExecutionResult {
        data = data == null ? "" : data;
        errorCode = errorCode == null ? "" : errorCode;
        providerRequestId = providerRequestId == null ? "" : providerRequestId;
        if (executionOutcome == null || retryDisposition == null) {
            throw new IllegalArgumentException("execution outcome and retry disposition are required");
        }
        if (retryDisposition == RetryDisposition.SAFE_TO_RETRY
                && executionOutcome != ExecutionOutcome.NOT_STARTED) {
            throw new IllegalArgumentException("only NOT_STARTED outcomes are safe to retry");
        }
        if (executionOutcome == ExecutionOutcome.UNKNOWN
                && retryDisposition != RetryDisposition.RECONCILE_REQUIRED) {
            throw new IllegalArgumentException("UNKNOWN outcomes require reconciliation");
        }
        if (success && executionOutcome != ExecutionOutcome.COMPLETED) {
            throw new IllegalArgumentException("successful AI execution must be COMPLETED");
        }
    }

    public static AiExecutionResult completed(String data) {
        return new AiExecutionResult(
                true, data, "", ExecutionOutcome.COMPLETED, RetryDisposition.DO_NOT_RETRY, "recorded");
    }

    public static AiExecutionResult safeToRetry(String errorCode) {
        return new AiExecutionResult(
                false,
                "",
                errorCode,
                ExecutionOutcome.NOT_STARTED,
                RetryDisposition.SAFE_TO_RETRY,
                "");
    }

    public static AiExecutionResult failed(String errorCode) {
        return new AiExecutionResult(
                false,
                "",
                errorCode,
                ExecutionOutcome.NOT_STARTED,
                RetryDisposition.DO_NOT_RETRY,
                "");
    }

    public static AiExecutionResult unknown(String errorCode) {
        return new AiExecutionResult(
                false,
                "",
                errorCode,
                ExecutionOutcome.UNKNOWN,
                RetryDisposition.RECONCILE_REQUIRED,
                "provider-outcome-unknown");
    }
}
