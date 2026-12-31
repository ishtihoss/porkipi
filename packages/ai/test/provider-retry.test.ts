import { afterEach, describe, expect, it, vi } from "vitest";
import type { AssistantMessage, ProviderResponse } from "../src/types.ts";
import { isRetryableNetworkError, retryProviderRequest } from "../src/utils/provider-retry.ts";
import { isRetryableAssistantError } from "../src/utils/retry.ts";

function providerError(status: number | undefined, headers?: Record<string, string>): Error {
	return Object.assign(new Error(`Provider error: ${status}`), {
		status,
		headers: new Headers(headers),
	});
}

describe("provider request retries", () => {
	afterEach(() => {
		vi.useRealTimers();
	});

	it("retries retryable provider errors", async () => {
		vi.useFakeTimers();
		const request = vi
			.fn<() => Promise<string>>()
			.mockRejectedValueOnce(providerError(429, { "retry-after-ms": "1000" }))
			.mockResolvedValue("ok");

		const result = retryProviderRequest(request, { maxRetries: 1 });
		await vi.advanceTimersByTimeAsync(999);
		expect(request).toHaveBeenCalledTimes(1);
		await vi.advanceTimersByTimeAsync(1);

		await expect(result).resolves.toBe("ok");
		expect(request).toHaveBeenCalledTimes(2);
	});

	it("does not retry errors the provider marks as non-retryable", async () => {
		const error = providerError(429, { "x-should-retry": "false" });
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(error);

		await expect(retryProviderRequest(request, { maxRetries: 2 })).rejects.toBe(error);
		expect(request).toHaveBeenCalledTimes(1);
	});

	it("does not retry statuses listed in noRetryStatuses", async () => {
		const error = providerError(504, { "retry-after-ms": "0" });
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(error);

		await expect(retryProviderRequest(request, { maxRetries: 2, noRetryStatuses: [504] })).rejects.toBe(error);
		expect(request).toHaveBeenCalledTimes(1);
	});

	it("rejects a provider-requested retry delay above the limit", async () => {
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(providerError(429, { "retry-after": "277403" }));

		await expect(retryProviderRequest(request, { maxRetries: 1, maxRetryDelayMs: 1000 })).rejects.toThrow(
			"Server requested 277403s retry delay (max: 1s)",
		);
		expect(request).toHaveBeenCalledTimes(1);
	});

	it("allows disabling the provider-requested retry delay cap", async () => {
		vi.useFakeTimers();
		const request = vi
			.fn<() => Promise<string>>()
			.mockRejectedValueOnce(providerError(429, { "retry-after": "2" }))
			.mockResolvedValue("ok");

		const result = retryProviderRequest(request, { maxRetries: 1, maxRetryDelayMs: 0 });
		await vi.advanceTimersByTimeAsync(1999);
		expect(request).toHaveBeenCalledTimes(1);
		await vi.advanceTimersByTimeAsync(1);

		await expect(result).resolves.toBe("ok");
		expect(request).toHaveBeenCalledTimes(2);
	});

	it("aborts a provider-requested retry delay", async () => {
		vi.useFakeTimers();
		const controller = new AbortController();
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(providerError(429, { "retry-after": "277403" }));

		const result = retryProviderRequest(request, { maxRetries: 2, maxRetryDelayMs: 0, signal: controller.signal });
		await vi.advanceTimersByTimeAsync(0);
		expect(request).toHaveBeenCalledTimes(1);
		expect(vi.getTimerCount()).toBe(1);

		controller.abort();

		await expect(result).rejects.toMatchObject({ name: "AbortError" });
		expect(request).toHaveBeenCalledTimes(1);
		expect(vi.getTimerCount()).toBe(0);
	});
});

// #12376
describe("provider request error responses", () => {
	it("reports each failed attempt's status and headers before retrying", async () => {
		const responses: ProviderResponse[] = [];
		const request = vi
			.fn<() => Promise<string>>()
			.mockRejectedValueOnce(providerError(429, { "retry-after-ms": "0" }))
			.mockRejectedValueOnce(providerError(503, { "retry-after-ms": "0" }))
			.mockResolvedValue("ok");

		const result = await retryProviderRequest(request, {
			maxRetries: 2,
			onErrorResponse: (response) => void responses.push(response),
		});

		expect(result).toBe("ok");
		expect(responses).toEqual([
			{ status: 429, headers: { "retry-after-ms": "0" } },
			{ status: 503, headers: { "retry-after-ms": "0" } },
		]);
	});

	it("reports the final non-retryable failure", async () => {
		const responses: ProviderResponse[] = [];
		const error = providerError(400, { "x-request-id": "req-1" });
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(error);

		await expect(
			retryProviderRequest(request, { maxRetries: 2, onErrorResponse: (response) => void responses.push(response) }),
		).rejects.toBe(error);
		expect(responses).toEqual([{ status: 400, headers: { "x-request-id": "req-1" } }]);
	});

	it("does not report failures without an HTTP status", async () => {
		const onErrorResponse = vi.fn();
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(new Error("Connection error."));

		await expect(retryProviderRequest(request, { onErrorResponse })).rejects.toThrow("Connection error.");
		expect(onErrorResponse).not.toHaveBeenCalled();
	});

	it("fails the request with the callback's error when the callback throws", async () => {
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(providerError(429, { "retry-after-ms": "0" }));

		await expect(
			retryProviderRequest(request, {
				maxRetries: 2,
				onErrorResponse: () => {
					throw new Error("callback failed");
				},
			}),
		).rejects.toThrow("callback failed");
		expect(request).toHaveBeenCalledTimes(1);
	});

	it("does not report a failure after the request was aborted", async () => {
		const controller = new AbortController();
		const onErrorResponse = vi.fn();
		const request = vi.fn<() => Promise<string>>().mockImplementation(async () => {
			controller.abort();
			throw providerError(429);
		});

		await expect(retryProviderRequest(request, { signal: controller.signal, onErrorResponse })).rejects.toMatchObject(
			{
				name: "AbortError",
			},
		);
		expect(onErrorResponse).not.toHaveBeenCalled();
	});
});

describe("bare transport/socket error retries", () => {
	afterEach(() => {
		vi.useRealTimers();
	});

	it("classifies bare socket, undici, and fetch errors as retryable while rejecting non-network errors", () => {
		expect(isRetryableNetworkError(new Error("terminated: read ECONNRESET"))).toBe(true);
		expect(isRetryableNetworkError(new TypeError("fetch failed"))).toBe(true);
		const nestedCause = new TypeError("fetch failed", {
			cause: Object.assign(new Error("socket closed"), { code: "ECONNRESET" }),
		});
		expect(isRetryableNetworkError(nestedCause)).toBe(true);
		for (const code of [
			"ECONNRESET",
			"ECONNREFUSED",
			"ETIMEDOUT",
			"EPIPE",
			"EAI_AGAIN",
			"ENOTFOUND",
			"ERR_SOCKET_CLOSED",
			"UND_ERR_SOCKET",
		]) {
			expect(isRetryableNetworkError(Object.assign(new Error("socket failure"), { code }))).toBe(true);
		}
		expect(isRetryableNetworkError(new Error("ERR_SOCKET_CLOSED"))).toBe(true);
		expect(isRetryableNetworkError(new SyntaxError("Unterminated string in JSON at position 42"))).toBe(false);
		expect(isRetryableNetworkError(new Error("Invalid JSON schema"))).toBe(false);
		const abortErr = new Error("Request aborted");
		abortErr.name = "AbortError";
		expect(isRetryableNetworkError(abortErr)).toBe(false);
		expect(isRetryableNetworkError(new TypeError("fetch failed", { cause: abortErr }))).toBe(false);
	});

	it("uses the 30s backoff ceiling when maxRetryDelayMs is 0 (unlimited)", async () => {
		vi.useFakeTimers();
		const randomSpy = vi.spyOn(Math, "random").mockReturnValue(0);
		try {
			let calls = 0;
			const request = vi.fn<() => Promise<string>>().mockImplementation(async () => {
				calls++;
				if (calls <= 6) {
					throw new Error("terminated: read ECONNRESET");
				}
				return "ok";
			});

			const promise = retryProviderRequest(request, { maxRetries: 6, maxRetryDelayMs: 0 });
			// Attempt delays for retryIndex 0..4: 0.5s, 1s, 2s, 4s, 8s (total 15.5s). RetryIndex 5 should wait 16s (> 8s cap).
			await vi.advanceTimersByTimeAsync(15_500 + 8_500);
			expect(calls).toBe(6);
			await vi.advanceTimersByTimeAsync(8_000);
			await expect(promise).resolves.toBe("ok");
			expect(calls).toBe(7);
		} finally {
			randomSpy.mockRestore();
		}
	});

	it("survives 5 consecutive bare ECONNRESET errors and completes on attempt 6", async () => {
		vi.useFakeTimers();
		const onErrorResponse = vi.fn();
		let calls = 0;
		const request = vi.fn<() => Promise<string>>().mockImplementation(async () => {
			calls++;
			if (calls <= 5) {
				throw new Error("terminated: read ECONNRESET");
			}
			return "recovered";
		});

		const promise = retryProviderRequest(request, {
			maxRetries: 8,
			maxRetryDelayMs: 120_000,
			onErrorResponse,
		});
		await vi.runAllTimersAsync();

		await expect(promise).resolves.toBe("recovered");
		expect(request).toHaveBeenCalledTimes(6);
		expect(onErrorResponse).not.toHaveBeenCalled();
	});

	it("does not retry non-network bare errors", async () => {
		const error = new Error("Invalid request payload");
		const request = vi.fn<() => Promise<string>>().mockRejectedValue(error);

		await expect(retryProviderRequest(request, { maxRetries: 8 })).rejects.toBe(error);
		expect(request).toHaveBeenCalledTimes(1);
	});

	it("classifies mid-stream truncated SSE JSON, LAN/stream codes, and Cloudflare/408 statuses as retryable while fast-failing deterministic 4xx errors", () => {
		const assistantErr = (errorMessage: string): AssistantMessage => ({
			role: "assistant",
			content: [],
			api: "openai-completions",
			provider: "pgx",
			model: "muse-glimmer-1.5",
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage,
			timestamp: Date.now(),
		});

		for (const code of ["EHOSTUNREACH", "ENETUNREACH", "ERR_STREAM_PREMATURE_CLOSE", "ERR_HTTP2_GOAWAY_SESSION"]) {
			expect(isRetryableNetworkError(Object.assign(new Error("transport drop"), { code }))).toBe(true);
			expect(isRetryableAssistantError(assistantErr(`connect ${code}`))).toBe(true);
		}
		for (const retryableMsg of [
			"Error reading response: malformed server-sent event JSON.",
			"Malformed SSE JSON in stream: Unexpected end of JSON input",
			"Could not parse Anthropic SSE event: Unexpected EOF",
			"Invalid Codex SSE JSON: truncated",
			"408 Request Time-out",
			"521 Web server is down",
			"523 Origin is unreachable",
			"529 status code (no body)",
		]) {
			expect(isRetryableAssistantError(assistantErr(retryableMsg))).toBe(true);
		}
		for (const nonRetryable4xx of [
			"400 Bad Request: Unterminated string in JSON",
			"400 Bad Request: Invalid schema property 'timeout_ms'",
			"403 Forbidden: Account terminated",
			"400 Bad Request (request_id: req-502-abc)",
			'{"status":422,"message":"Validation error"}',
		]) {
			expect(isRetryableAssistantError(assistantErr(nonRetryable4xx))).toBe(false);
		}
	});
});
