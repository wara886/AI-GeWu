package com.ai.gewu.controlplane.analysis;

import java.time.Duration;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

@ConfigurationProperties("gewu.runtime.simple-analysis")
public record SimpleAnalysisProperties(
		@DefaultValue("false") boolean enabled,
		@DefaultValue("") String internalToken,
		@DefaultValue("2") int maxAttempts,
		@DefaultValue("5m") Duration leaseDuration) {

	public SimpleAnalysisProperties {
		internalToken = internalToken == null ? "" : internalToken.trim();
		if (maxAttempts < 1 || maxAttempts > 3) {
			throw new IllegalArgumentException("simple analysis max-attempts must be between 1 and 3");
		}
		if (leaseDuration == null || leaseDuration.isNegative() || leaseDuration.isZero()) {
			throw new IllegalArgumentException("simple analysis lease-duration must be positive");
		}
		if (enabled && internalToken.getBytes(java.nio.charset.StandardCharsets.UTF_8).length < 32) {
			throw new IllegalArgumentException(
					"GEWU_INTERNAL_API_SECRET must contain at least 32 bytes when simple analysis is enabled");
		}
	}
}
