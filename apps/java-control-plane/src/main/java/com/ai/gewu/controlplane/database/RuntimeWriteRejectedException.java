package com.ai.gewu.controlplane.database;

public class RuntimeWriteRejectedException extends RuntimeException {

	public RuntimeWriteRejectedException(String operation) {
		super("Java runtime write rejected by owner, lease, or row-version guard: " + operation);
	}
}
