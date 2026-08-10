package com.ai.gewu.controlplane.runtime;

public enum RetryDisposition {
    SAFE_TO_RETRY,
    DO_NOT_RETRY,
    RECONCILE_REQUIRED
}
