package com.ai.gewu.controlplane.database;

import java.sql.Connection;
import java.sql.DriverManager;

import org.flywaydb.core.Flyway;
import org.flywaydb.core.api.MigrationVersion;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.stereotype.Component;
import org.springframework.util.StringUtils;

@Component
public class FlywaySchemaManager implements ApplicationRunner {

	private final DatabaseProperties properties;

	public FlywaySchemaManager(DatabaseProperties properties) {
		this.properties = properties;
	}

	@Override
	public void run(ApplicationArguments args) throws Exception {
		if (!properties.isEnabled()) {
			return;
		}
		if (!StringUtils.hasText(properties.getUrl())) {
			throw new IllegalStateException("GEWU_DATABASE_URL is required when Java schema management is enabled");
		}

		Flyway flyway = Flyway.configure()
				.dataSource(properties.getUrl(), properties.getUsername(), properties.getPassword())
				.locations("classpath:db/migration")
				.cleanDisabled(true)
				.baselineOnMigrate(false)
				.load();

		switch (properties.getAction()) {
			case MIGRATE -> flyway.migrate();
			case VALIDATE -> flyway.validate();
			case BASELINE -> baselineExistingDatabase(flyway);
		}
	}

	private void baselineExistingDatabase(Flyway flyway) throws Exception {
		if (!properties.isBaselineConfirmed()) {
			throw new IllegalStateException(
					"Existing database baseline requires GEWU_DATABASE_BASELINE_CONFIRMED=true");
		}
		try (Connection connection = DriverManager.getConnection(
				properties.getUrl(), properties.getUsername(), properties.getPassword())) {
			new ExistingSchemaVerifier().verify(connection);
		}
		Flyway baselineFlyway = Flyway.configure()
				.dataSource(properties.getUrl(), properties.getUsername(), properties.getPassword())
				.locations("classpath:db/migration")
				.cleanDisabled(true)
				.baselineVersion(MigrationVersion.fromVersion("1"))
				.baselineDescription("verified Python schema baseline")
				.load();
		baselineFlyway.baseline();
		baselineFlyway.migrate();
	}
}
