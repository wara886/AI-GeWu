package com.ai.gewu.controlplane.runtime;

@FunctionalInterface
public interface RuntimeEventObserver {

	RuntimeEventObserver NOOP = ignored -> { };

	void onEvent(String event);
}
