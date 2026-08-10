package com.ai.gewu.controlplane.database;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties("gewu.database")
public class DatabaseProperties {

	public enum Action {
		MIGRATE,
		VALIDATE,
		BASELINE
	}

	private boolean enabled;
	private String url = "";
	private String username = "";
	private String password = "";
	private Action action = Action.MIGRATE;
	private boolean baselineConfirmed;

	public boolean isEnabled() {
		return enabled;
	}

	public void setEnabled(boolean enabled) {
		this.enabled = enabled;
	}

	public String getUrl() {
		return url;
	}

	public void setUrl(String url) {
		this.url = url;
	}

	public String getUsername() {
		return username;
	}

	public void setUsername(String username) {
		this.username = username;
	}

	public String getPassword() {
		return password;
	}

	public void setPassword(String password) {
		this.password = password;
	}

	public Action getAction() {
		return action;
	}

	public void setAction(Action action) {
		this.action = action;
	}

	public boolean isBaselineConfirmed() {
		return baselineConfirmed;
	}

	public void setBaselineConfirmed(boolean baselineConfirmed) {
		this.baselineConfirmed = baselineConfirmed;
	}
}
