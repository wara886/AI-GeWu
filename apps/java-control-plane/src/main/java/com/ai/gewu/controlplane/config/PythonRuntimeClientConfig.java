package com.ai.gewu.controlplane.config;

import io.netty.channel.ChannelOption;
import java.time.Duration;

import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.netty.http.client.HttpClient;

@Configuration
public class PythonRuntimeClientConfig {

    @Bean
    @Qualifier("pythonRuntimeWebClient")
    WebClient pythonRuntimeWebClient(WebClient.Builder builder, PythonRuntimeProperties properties) {
        HttpClient httpClient = HttpClient.create()
                .option(
                        ChannelOption.CONNECT_TIMEOUT_MILLIS,
                        Math.toIntExact(Math.min(properties.connectTimeout().toMillis(), Integer.MAX_VALUE)))
                .responseTimeout(nonZeroMillis(properties.readTimeout()));
        return builder.clientConnector(new ReactorClientHttpConnector(httpClient)).build();
    }

    private static Duration nonZeroMillis(Duration duration) {
        return Duration.ofMillis(Math.max(1, duration.toMillis()));
    }
}
