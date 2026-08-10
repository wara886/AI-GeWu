package com.ai.gewu.controlplane.analysis;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.time.Duration;

import org.junit.jupiter.api.Test;

class SimpleAnalysisPropertiesTests {

	private static final String TOKEN = "simple-analysis-properties-secret-32-bytes";

	@Test
	void canaryAllowsExplicitOwnersWhenPercentageIsZero() {
		SimpleAnalysisProperties properties = new SimpleAnalysisProperties(
				true, TOKEN, 2, Duration.ofMinutes(5), 0, "alice, bob");

		assertThat(properties.admits("alice")).isTrue();
		assertThat(properties.admits("bob")).isTrue();
		assertThat(properties.admits("charlie")).isFalse();
	}

	@Test
	void fullCanaryAdmitsEveryOwnerAndHardDisableRejectsEveryone() {
		SimpleAnalysisProperties enabled = new SimpleAnalysisProperties(
				true, TOKEN, 2, Duration.ofMinutes(5), 100, "");
		SimpleAnalysisProperties disabled = new SimpleAnalysisProperties(
				false, "", 2, Duration.ofMinutes(5), 100, "");

		assertThat(enabled.admits("any-owner")).isTrue();
		assertThat(enabled.admits("")).isFalse();
		assertThat(disabled.admits("any-owner")).isFalse();
	}

	@Test
	void invalidCanaryPercentageFailsAtStartup() {
		assertThatThrownBy(() -> new SimpleAnalysisProperties(
				true, TOKEN, 2, Duration.ofMinutes(5), 101, ""))
				.isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("canary-percent");
	}
}
