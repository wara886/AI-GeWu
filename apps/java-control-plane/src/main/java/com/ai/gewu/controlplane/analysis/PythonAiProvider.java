package com.ai.gewu.controlplane.analysis;

import java.net.ConnectException;
import java.util.Map;
import java.util.concurrent.TimeoutException;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.ai.gewu.controlplane.config.PythonRuntimeProperties;
import com.ai.gewu.controlplane.runtime.AiExecutionResult;
import com.ai.gewu.controlplane.runtime.AiProvider;
import com.ai.gewu.controlplane.runtime.ExecutionOutcome;
import com.ai.gewu.controlplane.runtime.RetryDisposition;
import io.netty.channel.ConnectTimeoutException;
import io.netty.handler.timeout.ReadTimeoutException;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.stereotype.Component;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.reactive.function.client.WebClientResponseException;

@Component
public class PythonAiProvider {

	private final WebClient webClient;
	private final PythonRuntimeProperties pythonProperties;
	private final SimpleAnalysisProperties properties;

	public PythonAiProvider(
			@Qualifier("pythonRuntimeWebClient") WebClient webClient,
			PythonRuntimeProperties pythonProperties,
			SimpleAnalysisProperties properties) {
		this.webClient = webClient;
		this.pythonProperties = pythonProperties;
		this.properties = properties;
	}

	public AiProvider forRun(String runId) {
		return new RunProvider(runId);
	}

	private final class RunProvider implements AiProvider {

		private final String runId;
		private int calls;

		private RunProvider(String runId) {
			this.runId = runId;
		}

		@Override
		public AiExecutionResult generate(String normalizedInput, int attempt) {
			calls++;
			String executionId = runId + ":generate_analysis:" + attempt;
			try {
				PythonAiResponse response = webClient.post()
						.uri(pythonProperties.baseUrl().resolve("/internal/v1/ai/simple-analysis"))
						.header("X-GeWu-Internal-Token", properties.internalToken())
						.bodyValue(Map.of(
								"execution_id", executionId,
								"input", normalizedInput,
								"attempt", attempt))
						.retrieve()
						.bodyToMono(PythonAiResponse.class)
						.block();
				if (response == null) {
					return AiExecutionResult.unknown("empty_internal_response");
				}
				return response.toExecutionResult();
			} catch (WebClientRequestException exception) {
				Throwable cause = exception.getCause();
				if (cause instanceof ConnectException || cause instanceof ConnectTimeoutException) {
					return AiExecutionResult.safeToRetry("python_connect_failed");
				}
				if (cause instanceof ReadTimeoutException || cause instanceof TimeoutException) {
					return AiExecutionResult.unknown("python_response_timeout");
				}
				return AiExecutionResult.unknown("python_connection_lost");
			} catch (WebClientResponseException exception) {
				int status = exception.getStatusCode().value();
				if (status == 408 || status == 429) {
					return AiExecutionResult.safeToRetry("python_http_" + status);
				}
				if (status >= 400 && status < 500) {
					return AiExecutionResult.failed("python_http_" + status);
				}
				return AiExecutionResult.unknown("python_http_" + status);
			}
		}

		@Override
		public int calls() {
			return calls;
		}
	}

	private record PythonAiResponse(
			boolean success,
			String data,
			@JsonProperty("error_code")
			String errorCode,
			@JsonProperty("execution_outcome")
			ExecutionOutcome executionOutcome,
			@JsonProperty("retry_disposition")
			RetryDisposition retryDisposition,
			@JsonProperty("provider_request_id")
			String providerRequestId) {

		AiExecutionResult toExecutionResult() {
			return new AiExecutionResult(
					success,
					data,
					errorCode,
					executionOutcome,
					retryDisposition,
					providerRequestId);
		}
	}
}
