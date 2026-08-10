package com.ai.gewu.controlplane.analysis;

import java.time.Duration;
import java.util.Arrays;
import java.util.Set;
import java.util.stream.Collectors;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

@ConfigurationProperties("gewu.runtime.simple-analysis")
public record SimpleAnalysisProperties(
		@DefaultValue("false") boolean enabled,
		@DefaultValue("") String internalToken,
		@DefaultValue("2") int maxAttempts,
		@DefaultValue("5m") Duration leaseDuration,
		@DefaultValue("0") int canaryPercent,
		@DefaultValue("") String canaryOwners) {

	public SimpleAnalysisProperties {
		internalToken = internalToken == null ? "" : internalToken.trim();
		if (maxAttempts < 1 || maxAttempts > 3) {
			throw new IllegalArgumentException("simple analysis max-attempts must be between 1 and 3");
		}
		if (leaseDuration == null || leaseDuration.isNegative() || leaseDuration.isZero()) {
			throw new IllegalArgumentException("simple analysis lease-duration must be positive");
		}
		if (canaryPercent < 0 || canaryPercent > 100) {
			throw new IllegalArgumentException("simple analysis canary-percent must be between 0 and 100");
		}
		canaryOwners = canaryOwners == null ? "" : canaryOwners.trim();
		if (enabled && internalToken.getBytes(java.nio.charset.StandardCharsets.UTF_8).length < 32) {
			throw new IllegalArgumentException(
					"GEWU_INTERNAL_API_SECRET must contain at least 32 bytes when simple analysis is enabled");
		}
	}

	public boolean admits(String ownerId) {
		if (!enabled) {
			return false;
		}
		String owner = ownerId == null ? "" : ownerId.trim();
		if (owner.isBlank()) {
			return false;
		}
		if (ownerAllowlist().contains(owner)) {
			return true;
		}
		return canaryPercent == 100
				|| (canaryPercent > 0 && Math.floorMod(owner.hashCode(), 100) < canaryPercent);
	}

	Set<String> ownerAllowlist() {
		return Arrays.stream(canaryOwners.split(","))
				.map(String::trim)
				.filter(value -> !value.isBlank())
				.collect(Collectors.toUnmodifiableSet());
	}
}
