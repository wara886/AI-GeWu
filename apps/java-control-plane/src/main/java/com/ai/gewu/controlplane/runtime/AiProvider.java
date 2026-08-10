package com.ai.gewu.controlplane.runtime;

public interface AiProvider {

	AiExecutionResult generate(String normalizedInput, int attempt);

	int calls();
}
