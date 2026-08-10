package com.ai.gewu.controlplane;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

@SpringBootApplication
@ConfigurationPropertiesScan
public class GeWuControlPlaneApplication {

	public static void main(String[] args) {
		SpringApplication.run(GeWuControlPlaneApplication.class, args);
	}

}
