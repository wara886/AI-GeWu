package com.ai.gewu.controlplane.runtime;

public record ShadowOptions(boolean cancelBeforeStart, ResumeMode resumeMode, int maxAttempts) {

    public ShadowOptions {
        resumeMode = resumeMode == null ? ResumeMode.NONE : resumeMode;
        if (maxAttempts < 1) {
            throw new IllegalArgumentException("maxAttempts must be positive");
        }
    }

    public static ShadowOptions fresh(int maxAttempts) {
        return new ShadowOptions(false, ResumeMode.NONE, maxAttempts);
    }
}
