package com.ai.gewu.controlplane.database;

import java.sql.Connection;
import java.sql.DatabaseMetaData;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

final class ExistingSchemaVerifier {

	private static final Set<String> REQUIRED_TABLES = Set.of(
			"agent_checkpoints",
			"agent_run_events",
			"agent_runs",
			"attachment_contexts",
			"background_run_events",
			"background_run_queue",
			"chat_history",
			"conversation_summaries",
			"document_versions",
			"documents",
			"long_term_memory",
			"quality_cases",
			"quality_feedback_events",
			"quality_feedback_tombstones",
			"rag_chunks",
			"rag_consistency_jobs",
			"schema_migrations",
			"task_snapshots",
			"usage_events",
			"user_preferences",
			"user_skills",
			"users",
			"workspace_files"
	);

	void verify(Connection connection) throws SQLException {
		Set<String> actual = new HashSet<>();
		DatabaseMetaData metadata = connection.getMetaData();
		String schema = connection.getSchema();
		try (ResultSet tables = metadata.getTables(
				connection.getCatalog(), schema, "%", new String[] {"TABLE"})) {
			while (tables.next()) {
				actual.add(tables.getString("TABLE_NAME").toLowerCase(Locale.ROOT));
			}
		}
		Set<String> missing = new HashSet<>(REQUIRED_TABLES);
		missing.removeAll(actual);
		if (!missing.isEmpty()) {
			throw new IllegalStateException("Cannot baseline incomplete Python schema; missing tables: " + missing);
		}
		verifyColumn(connection, "agent_checkpoints", "checkpoint_version");
		verifyColumn(connection, "agent_runs", "lease_owner");
		verifyColumn(connection, "agent_runs", "lease_expires_at");
		verifyCheckpointDefault(connection);
	}

	private void verifyColumn(Connection connection, String table, String column) throws SQLException {
		try (ResultSet columns = connection.getMetaData().getColumns(
				connection.getCatalog(), connection.getSchema(), table, column)) {
			if (!columns.next()) {
				throw new IllegalStateException(
						"Cannot baseline incomplete Python schema; missing column: " + table + "." + column);
			}
		}
	}

	private void verifyCheckpointDefault(Connection connection) throws SQLException {
		String sql = """
				SELECT column_default
				FROM information_schema.columns
				WHERE table_schema = current_schema()
				  AND table_name = 'agent_checkpoints'
				  AND column_name = 'checkpoint_version'
				""";
		try (PreparedStatement statement = connection.prepareStatement(sql);
				ResultSet result = statement.executeQuery()) {
			if (!result.next()) {
				throw new IllegalStateException(
						"Cannot baseline Python schema with an incompatible checkpoint_version default");
			}
			String defaultValue = result.getString("column_default");
			if (defaultValue == null || !defaultValue.contains("graph-runtime-v1")) {
				throw new IllegalStateException(
						"Cannot baseline Python schema with an incompatible checkpoint_version default");
			}
		}
	}
}
