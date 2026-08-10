package com.ai.gewu.controlplane.health;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;

import com.ai.gewu.controlplane.analysis.SimpleAnalysisProperties;
import com.ai.gewu.controlplane.database.DatabaseProperties;
import org.springframework.stereotype.Component;

@Component
public class JavaDatabaseReadiness {

	private final DatabaseProperties database;
	private final SimpleAnalysisProperties simpleAnalysis;
	private final boolean forceReady;

	public JavaDatabaseReadiness(
			DatabaseProperties database, SimpleAnalysisProperties simpleAnalysis) {
		this.database = database;
		this.simpleAnalysis = simpleAnalysis;
		this.forceReady = false;
	}

	private JavaDatabaseReadiness() {
		this.database = null;
		this.simpleAnalysis = null;
		this.forceReady = true;
	}

	static JavaDatabaseReadiness disabled() {
		return new JavaDatabaseReadiness();
	}

	public boolean ready() {
		if (forceReady || !simpleAnalysis.enabled()) {
			return true;
		}
		if (!database.isEnabled()) {
			return false;
		}
		String sql = """
				SELECT COUNT(*)
				FROM flyway_schema_history
				WHERE version = '2' AND success
				""";
		try (Connection connection = DriverManager.getConnection(
				database.getUrl(), database.getUsername(), database.getPassword());
				PreparedStatement statement = connection.prepareStatement(sql);
				ResultSet result = statement.executeQuery()) {
			return result.next() && result.getLong(1) == 1;
		} catch (Exception exception) {
			return false;
		}
	}
}
