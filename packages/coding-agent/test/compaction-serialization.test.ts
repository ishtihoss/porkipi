import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent, type StreamFn } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, Context, Message, Model, SimpleStreamOptions } from "@earendil-works/pi-ai";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import { describe, expect, it, vi } from "vitest";
import { AgentSession } from "../src/core/agent-session.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import {
	buildPostStagePrewarmMessages,
	buildStagedCompactionCheckpoint,
	compact,
	computeMaxInstantStagedDeltaTokens,
	computePrefixForkTtftTimeoutMs,
	DEFAULT_COMPACTION_SETTINGS,
	generateSummaryWithUsage,
	isLocalOpenAiSummarizationModel,
	isPgxPrefixForkModel,
	PGX_FALLBACK_SUMMARY_MAX_TOKENS,
	PGX_FOREGROUND_PREFIX_FORK_TTFT_TIMEOUT_MS,
	PGX_MAX_PREFIX_FORK_TTFT_TIMEOUT_MS,
	PGX_PREFIX_FORK_TTFT_TIMEOUT_MS,
	prepareCompaction,
	prepareCompactionForStaging,
	resolveCompactionWithStage,
	resolveSessionEffortHeader,
} from "../src/core/compaction/compaction.ts";
import { serializeConversation, stripFormattedFileOperations } from "../src/core/compaction/utils.ts";
import type { ExtensionAPI } from "../src/core/extensions/types.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { SYSTEM_PROMPT_APPEND_FILE_HEADER } from "../src/extensions/porkipi/helpers.ts";
import porkipiExtension from "../src/extensions/porkipi/index.ts";
import { createModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

describe("serializeConversation", () => {
	it("should truncate long tool results", () => {
		const longContent = "x".repeat(5000);
		const messages: Message[] = [
			{
				role: "toolResult",
				toolCallId: "tc1",
				toolName: "read",
				content: [{ type: "text", text: longContent }],
				isError: false,
				timestamp: Date.now(),
			},
		];

		const result = serializeConversation(messages);

		expect(result).toContain("[Tool result]:");
		expect(result).toContain("[... 3000 more characters truncated]");
		expect(result).not.toContain("x".repeat(3000));
		// First 2000 chars should be present
		expect(result).toContain("x".repeat(2000));
	});

	it("should not truncate short tool results", () => {
		const shortContent = "x".repeat(1500);
		const messages: Message[] = [
			{
				role: "toolResult",
				toolCallId: "tc1",
				toolName: "read",
				content: [{ type: "text", text: shortContent }],
				isError: false,
				timestamp: Date.now(),
			},
		];

		const result = serializeConversation(messages);

		expect(result).toBe(`[Tool result]: ${shortContent}`);
		expect(result).not.toContain("truncated");
	});

	it("should not truncate assistant or user messages", () => {
		const longText = "y".repeat(5000);
		const messages: Message[] = [
			{
				role: "user",
				content: [{ type: "text", text: longText }],
				timestamp: Date.now(),
			},
			{
				role: "assistant",
				content: [{ type: "text", text: longText }],
				api: "anthropic",
				provider: "anthropic",
				model: "test",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "stop",
				timestamp: Date.now(),
			},
		];

		const result = serializeConversation(messages);

		expect(result).not.toContain("truncated");
		expect(result).toContain(longText);
	});

	it("should omit thinking", () => {
		const messages: Message[] = [
			{
				role: "assistant",
				content: [
					{ type: "thinking", thinking: "private reasoning", thinkingSignature: "sig" },
					{ type: "text", text: "visible reply" },
					{ type: "toolCall", id: "tc1", name: "read", arguments: { path: "a.ts" } },
				],
				api: "anthropic",
				provider: "anthropic",
				model: "test",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "toolUse",
				timestamp: Date.now(),
			},
		];

		const result = serializeConversation(messages);

		expect(result).toBe('[Assistant]: visible reply\n\n[Assistant tool calls]: read(path="a.ts")');
	});

	it("should truncate huge write/edit tool call arguments while keeping short args intact", () => {
		const bigBody = "z".repeat(4000);
		const messages: Message[] = [
			{
				role: "assistant",
				content: [
					{
						type: "toolCall",
						id: "tc2",
						name: "write",
						arguments: { path: "src/big.ts", content: bigBody },
					},
				],
				api: "openai-completions",
				provider: "pgx",
				model: "muse-glimmer-1.5-30b-unbound-fp8",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "toolUse",
				timestamp: Date.now(),
			},
		];

		const result = serializeConversation(messages);
		expect(result).toContain('path="src/big.ts"');
		expect(result).toContain("3400 more characters truncated");
		expect(result).not.toContain("z".repeat(1000));
	});

	it("prunes superseded duplicate or pre-edit full file reads while keeping distinct slices and latest reads", () => {
		const zeroUsage = {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const staleBody = "STALE_CONTENT_".repeat(100);
		const sliceABody = "SLICE_A_".repeat(60);
		const sliceBBody = "SLICE_B_".repeat(60);
		const freshBody = "FRESH_CONTENT_".repeat(100);

		const messages: Message[] = [
			{
				role: "assistant",
				content: [
					{ type: "toolCall", id: "r1", name: "read", arguments: { path: "src/app.ts" } },
					{ type: "toolCall", id: "s1", name: "read", arguments: { path: "src/big.ts", offset: 1, limit: 50 } },
				],
				api: "openai-completions",
				provider: "pgx",
				model: "test",
				usage: zeroUsage,
				stopReason: "toolUse",
				timestamp: 1,
			},
			{
				role: "toolResult",
				toolCallId: "r1",
				toolName: "read",
				content: [{ type: "text", text: staleBody }],
				isError: false,
				timestamp: 2,
			},
			{
				role: "toolResult",
				toolCallId: "s1",
				toolName: "read",
				content: [{ type: "text", text: sliceABody }],
				isError: false,
				timestamp: 3,
			},
			{
				role: "assistant",
				content: [
					{
						type: "toolCall",
						id: "e1",
						name: "edit",
						arguments: { path: "src/app.ts", oldText: "a", newText: "b" },
					},
					{ type: "toolCall", id: "s2", name: "read", arguments: { path: "src/big.ts", offset: 51, limit: 50 } },
					{ type: "toolCall", id: "r2", name: "read", arguments: { path: "src/app.ts" } },
				],
				api: "openai-completions",
				provider: "pgx",
				model: "test",
				usage: zeroUsage,
				stopReason: "toolUse",
				timestamp: 4,
			},
			{
				role: "toolResult",
				toolCallId: "s2",
				toolName: "read",
				content: [{ type: "text", text: sliceBBody }],
				isError: false,
				timestamp: 5,
			},
			{
				role: "toolResult",
				toolCallId: "r2",
				toolName: "read",
				content: [{ type: "text", text: freshBody }],
				isError: false,
				timestamp: 6,
			},
		];

		const serialized = serializeConversation(messages);
		expect(serialized).toContain("stale read of src/app.ts");
		expect(serialized).not.toContain("STALE_CONTENT_");
		expect(serialized).toContain(sliceABody);
		expect(serialized).toContain(sliceBBody);
		expect(serialized).toContain(freshBody);
	});

	it("prunes older non-error tool dumps (>8 back) to 320 chars while keeping errors and recent results at 2000 chars", () => {
		const messages: Message[] = [];
		// Old error result (should keep 2000 chars even when >8 back)
		messages.push({
			role: "toolResult",
			toolCallId: "err-old",
			toolName: "bash",
			content: [{ type: "text", text: "E".repeat(1800) }],
			isError: true,
			timestamp: 1,
		});
		// Old non-error result (should prune to 320 chars)
		messages.push({
			role: "toolResult",
			toolCallId: "ok-old",
			toolName: "bash",
			content: [{ type: "text", text: "O".repeat(1800) }],
			isError: false,
			timestamp: 2,
		});
		// 8 recent results (should keep 1500 chars verbatim)
		for (let i = 0; i < 8; i++) {
			messages.push({
				role: "toolResult",
				toolCallId: `recent-${i}`,
				toolName: "bash",
				content: [{ type: "text", text: "R".repeat(1500) }],
				isError: false,
				timestamp: 10 + i,
			});
		}

		const serialized = serializeConversation(messages);
		expect(serialized).toContain("E".repeat(1800));
		expect(serialized).toContain("O".repeat(320));
		expect(serialized).not.toContain("O".repeat(350));
		expect(serialized).toContain("R".repeat(1500));
	});

	it("does not prune an earlier valid read when a later edit or re-read failed with isError=true", () => {
		const zeroUsage = {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const validBody = "VALID_ORIGINAL_CONTENT_".repeat(20);
		const messages: Message[] = [
			{
				role: "assistant",
				content: [{ type: "toolCall", id: "r1", name: "read", arguments: { path: "src/keep.ts" } }],
				api: "openai-completions",
				provider: "pgx",
				model: "test",
				usage: zeroUsage,
				stopReason: "toolUse",
				timestamp: 1,
			},
			{
				role: "toolResult",
				toolCallId: "r1",
				toolName: "read",
				content: [{ type: "text", text: validBody }],
				isError: false,
				timestamp: 2,
			},
			{
				role: "assistant",
				content: [
					{
						type: "toolCall",
						id: "e-fail",
						name: "edit",
						arguments: { path: "src/keep.ts", oldText: "x", newText: "y" },
					},
					{ type: "toolCall", id: "r-fail", name: "read", arguments: { path: "src/keep.ts" } },
				],
				api: "openai-completions",
				provider: "pgx",
				model: "test",
				usage: zeroUsage,
				stopReason: "toolUse",
				timestamp: 3,
			},
			{
				role: "toolResult",
				toolCallId: "e-fail",
				toolName: "edit",
				content: [{ type: "text", text: "oldText not found" }],
				isError: true,
				timestamp: 4,
			},
			{
				role: "toolResult",
				toolCallId: "r-fail",
				toolName: "read",
				content: [{ type: "text", text: "EACCES" }],
				isError: true,
				timestamp: 5,
			},
		];

		const serialized = serializeConversation(messages);
		expect(serialized).toContain(validBody);
		expect(serialized).not.toContain("stale read of src/keep.ts");
	});

	it("stripFormattedFileOperations removes only trailing XML file-operation blocks", () => {
		const input =
			"## Notes\nDiscussed `<read-files>\nexample\n</read-files>` format in prose.\n\n<read-files>\nsrc/a.ts\n</read-files>\n\n<modified-files>\nsrc/b.ts\n</modified-files>\n";
		expect(stripFormattedFileOperations(input)).toBe(
			"## Notes\nDiscussed `<read-files>\nexample\n</read-files>` format in prose.",
		);
	});
});

describe("Idle background compaction staging & instant swap", () => {
	const zeroUsage = {
		input: 100,
		output: 50,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 150,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};

	const pgxModel: Model<"openai-completions"> = {
		id: "muse-glimmer-1.5-30b-unbound-fp8",
		name: "Muse Glimmer 1.5 30B Unbound-FP8 (PGX)",
		api: "openai-completions",
		provider: "pgx",
		baseUrl: "http://127.0.0.1:8432/v1",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 262144,
		maxTokens: 49152,
		thinkingLevelMap: {
			off: "none",
			low: "low",
			medium: "medium",
			high: "high",
			xhigh: "xhigh",
		},
	};

	function populateSession(sm: SessionManager, turns: number, charsPerMsg = 6000): void {
		for (let i = 0; i < turns; i++) {
			sm.appendMessage({
				role: "user",
				content: [{ type: "text", text: `Turn ${i} user request ${"u".repeat(charsPerMsg)}` }],
				timestamp: 1000 + i * 2,
			});
			sm.appendMessage({
				role: "assistant",
				content: [
					{ type: "text", text: `Turn ${i} assistant reply ${"a".repeat(charsPerMsg)}` },
					{ type: "toolCall", id: `tc-${i}`, name: "read", arguments: { path: `src/file_${i}.ts` } },
				],
				api: "openai-completions",
				provider: "pgx",
				model: pgxModel.id,
				usage: zeroUsage,
				stopReason: "stop",
				timestamp: 1001 + i * 2,
			});
		}
	}

	it("stages older turns, resolves instant 0-call swap for <=28k delta, and delta-merges for >28k delta", () => {
		const sm = SessionManager.inMemory();
		populateSession(sm, 8, 6000); // ~24,000 tokens total
		const settings = { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 6000 };

		const plan = prepareCompactionForStaging(sm.getBranch(), settings);
		expect(plan).toBeDefined();
		expect(plan).not.toBe("already_fresh");
		if (!plan || plan === "already_fresh") throw new Error("expected plan");

		const staged = buildStagedCompactionCheckpoint(plan, {
			summary: "## Goal\nStaged summary\n\n<read-files>\nsrc/file_0.ts\n</read-files>",
			firstKeptEntryId: plan.preparation.firstKeptEntryId,
			tokensBefore: plan.preparation.tokensBefore,
			usage: zeroUsage,
		});
		expect(stripFormattedFileOperations(staged.rawSummary)).toBe("## Goal\nStaged summary");
		expect(staged.formattedSummary).toContain("<read-files>");

		// Re-staging immediately reports "already_fresh"
		expect(prepareCompactionForStaging(sm.getBranch(), settings, staged)).toBe("already_fresh");

		// Add 2 normal turns (~6,000 tokens <= 28,000 instant budget) -> resolves as "instant"
		populateSession(sm, 2, 6000);
		const instantRes = resolveCompactionWithStage(sm.getBranch(), settings, staged);
		expect(instantRes?.kind).toBe("instant");

		// Add 10 huge turns (~45,000 tokens > 28,000 instant budget) -> resolves as "delta" summarizing ONLY new turns
		populateSession(sm, 10, 9000);
		const deltaRes = resolveCompactionWithStage(sm.getBranch(), settings, staged);
		expect(deltaRes?.kind).toBe("delta");
		if (deltaRes?.kind === "delta") {
			expect(deltaRes.plan.preparation.previousSummary).toBe("## Goal\nStaged summary");
			// 12 messages were already summarized in `staged` (out of 38 total before cut), leaving only the 26 new delta messages!
			expect(deltaRes.plan.preparation.messagesToSummarize.length).toBe(26);
		}
	});

	it("disables <think> on OpenAI/PGX summarization, aborts in-flight background staging on prompt(), and swaps instantly at compact()", async () => {
		const tempDir = join(tmpdir(), `pi-staged-compact-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		try {
			const sm = SessionManager.inMemory();
			populateSession(sm, 6, 8000);
			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
			});
			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);

			let streamCalls = 0;
			const seenReasoningEfforts: Array<unknown> = [];
			const seenMaxTokens: Array<unknown> = [];
			let holdBackgroundCall = true;
			let sawBackgroundAbort = false;

			const customStreamFn = (_model: Model<any>, _ctx: any, opts: any) => {
				streamCalls += 1;
				seenReasoningEfforts.push(opts?.reasoning);
				seenMaxTokens.push(opts?.maxTokens);
				const stream = createAssistantMessageEventStream();
				if (holdBackgroundCall) {
					opts?.signal?.addEventListener("abort", () => {
						sawBackgroundAbort = true;
						const errMsg: AssistantMessage = {
							role: "assistant",
							content: [],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "aborted",
							errorMessage: "aborted",
							timestamp: Date.now(),
						};
						stream.push({ type: "error", reason: "aborted", error: errMsg });
					});
					return stream;
				}
				queueMicrotask(() => {
					const okMsg: AssistantMessage = {
						role: "assistant",
						content: [{ type: "text", text: "## Goal\nPre-staged fast summary" }],
						api: "openai-completions",
						provider: "pgx",
						model: pgxModel.id,
						usage: zeroUsage,
						stopReason: "stop",
						timestamp: Date.now(),
					};
					stream.push({ type: "done", reason: "stop", message: okMsg });
				});
				return stream;
			};

			const agent = new Agent({
				streamFn: customStreamFn as any,
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: "Test",
					tools: [],
				},
			});

			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader(),
			});

			// 1. Start background staging and immediately abort via abortBackgroundCompaction() (as Enter/prompt does)
			const inFlightPromise = session.stageBackgroundCompaction();
			await new Promise((r) => setTimeout(r, 10));
			expect(session.getStagedCompactionStatus().inFlight).toBe(true);
			session.abortBackgroundCompaction();
			expect(await inFlightPromise).toBe(false);
			expect(sawBackgroundAbort).toBe(true);
			expect(session.getStagedCompactionStatus().staged).toBe(false);
			// Verify reasoning was disabled ("off" -> options.reasoning === undefined) despite session thinkingLevel === "xhigh",
			// and maxTokens has 16384 headroom so summaries never hit the old 4096 length cap!
			expect(seenReasoningEfforts[0]).toBeUndefined();
			expect(seenMaxTokens[0]).toBe(16384);

			// 2. Complete background staging while idle, then verify session.compact() swaps with 0 extra LLM calls!
			holdBackgroundCall = false;
			const callsBeforeStage = streamCalls;
			expect(await session.stageBackgroundCompaction()).toBe(true);
			expect(streamCalls).toBe(callsBeforeStage + 1);
			expect(session.getStagedCompactionStatus().staged).toBe(true);

			const callsBeforeCompact = streamCalls;
			const compactRes = await session.compact();
			expect(streamCalls).toBe(callsBeforeCompact); // 0 LLM calls during foreground compact()!
			expect(compactRes.summary).toContain("Pre-staged fast summary");
			expect(session.getStagedCompactionStatus().staged).toBe(false);

			session.dispose();
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("scopes greedy local summarization options to local/LAN providers and scales instant delta to contextWindow", () => {
		expect(isLocalOpenAiSummarizationModel(pgxModel)).toBe(true);
		expect(
			isLocalOpenAiSummarizationModel({
				...pgxModel,
				provider: "custom-lan",
				baseUrl: "http://thinkstationpgx.local:8432/v1",
			}),
		).toBe(true);
		expect(
			isLocalOpenAiSummarizationModel({
				...pgxModel,
				provider: "openai",
				id: "o3",
				baseUrl: "https://api.openai.com/v1",
			}),
		).toBe(false);
		expect(
			isLocalOpenAiSummarizationModel({
				...pgxModel,
				api: "anthropic-messages",
				provider: "anthropic",
				baseUrl: "https://api.anthropic.com",
				samplingParams: { temperature: 1.0 },
			}),
		).toBe(false);

		expect(computeMaxInstantStagedDeltaTokens(262_144)).toBe(28_000);
		expect(computeMaxInstantStagedDeltaTokens(65_536)).toBe(7_864);
		expect(computeMaxInstantStagedDeltaTokens(32_768)).toBe(3_932);
	});

	it("handles split-turn deltas cleanly for both overflow/foreground compaction and background whole-turn roll-forward", () => {
		const sm = SessionManager.inMemory();
		// Seed 4 normal turns then stage the older prefix
		populateSession(sm, 4, 6000);
		const settings = { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 4500 };
		const initialPlan = prepareCompactionForStaging(sm.getBranch(), settings);
		expect(initialPlan).toBeDefined();
		expect(initialPlan).not.toBe("already_fresh");
		if (!initialPlan || initialPlan === "already_fresh") throw new Error("expected initial staging plan");

		const staged = buildStagedCompactionCheckpoint(initialPlan, {
			summary: "## Goal\nInitial staged summary",
			firstKeptEntryId: initialPlan.preparation.firstKeptEntryId,
			tokensBefore: initialPlan.preparation.tokensBefore,
			usage: zeroUsage,
		});

		// Add 2 more settled whole turns, then 1 giant multi-step split turn (user + 6 large assistant/tool steps)
		populateSession(sm, 2, 6000);
		sm.appendMessage({
			role: "user",
			content: [{ type: "text", text: `Giant split turn start ${"g".repeat(12_000)}` }],
			timestamp: 5000,
		});
		for (let step = 0; step < 6; step++) {
			sm.appendMessage({
				role: "assistant",
				content: [
					{ type: "text", text: `Split step ${step} ${"s".repeat(12_000)}` },
					{ type: "toolCall", id: `split-${step}`, name: "read", arguments: { path: `src/split_${step}.ts` } },
				],
				api: "openai-completions",
				provider: "pgx",
				model: pgxModel.id,
				usage: zeroUsage,
				stopReason: "toolUse",
				timestamp: 5001 + step * 2,
			});
			sm.appendMessage({
				role: "toolResult",
				toolCallId: `split-${step}`,
				toolName: "read",
				content: [{ type: "text", text: `Result ${step} ${"r".repeat(12_000)}` }],
				isError: false,
				timestamp: 5002 + step * 2,
			});
		}

		// Background roll-forward must clamp to clean whole-turn boundary so built checkpoint validates immediately!
		const rollPlan = prepareCompactionForStaging(sm.getBranch(), settings, staged, 4000);
		expect(rollPlan).toBeDefined();
		expect(rollPlan).not.toBe("already_fresh");
		if (!rollPlan || rollPlan === "already_fresh") throw new Error("expected roll-forward plan");
		expect(rollPlan.preparation.isSplitTurn).toBe(false);
		expect(rollPlan.preparation.turnPrefixMessages).toHaveLength(0);

		const rolledStage = buildStagedCompactionCheckpoint(rollPlan, {
			summary: "## Goal\nRolled whole-turn summary",
			firstKeptEntryId: rollPlan.preparation.firstKeptEntryId,
			tokensBefore: rollPlan.preparation.tokensBefore,
			usage: zeroUsage,
		});
		// Rolled stage must resolve cleanly (previously failed prefix/firstKeptEntryId invariant)
		const afterRollBg = prepareCompactionForStaging(sm.getBranch(), settings, rolledStage, 4000);
		expect(afterRollBg).toBe("already_fresh");

		// Overflow resolution (maxInstantDeltaTokens = -1) must NEVER take "instant" over the giant split turn;
		// it must emit a split-turn delta summarizing the giant turn's prefix while reusing rolledStage.rawSummary.
		const overflowRes = resolveCompactionWithStage(sm.getBranch(), settings, rolledStage, -1);
		expect(overflowRes?.kind).toBe("delta");
		if (overflowRes?.kind === "delta") {
			expect(overflowRes.plan.preparation.isSplitTurn).toBe(true);
			expect(overflowRes.plan.preparation.messagesToSummarize).toHaveLength(0);
			expect(overflowRes.plan.preparation.turnPrefixMessages.length).toBeGreaterThan(0);
			expect(overflowRes.plan.preparation.previousSummary).toBe("## Goal\nRolled whole-turn summary");
		}
	});

	it("preserves recovery omission suffix even when keepRecentTokens >= 4000", () => {
		const sm = SessionManager.inMemory();
		populateSession(sm, 3, 8000);
		const lastUserId = sm.appendMessage({
			role: "user",
			content: [{ type: "text", text: `Prompt that overflowed ${"p".repeat(20_000)}` }],
			timestamp: 9000,
		});
		const failedAsstId = sm.appendMessage({
			role: "assistant",
			content: [{ type: "text", text: "partial overflow" }],
			api: "openai-completions",
			provider: "pgx",
			model: pgxModel.id,
			usage: zeroUsage,
			stopReason: "error",
			errorMessage: "context length exceeded",
			timestamp: 9001,
		});
		sm.appendContextEdit(failedAsstId, null);

		const prep = prepareCompaction(sm.getBranch(), { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 4500 });
		expect(prep).toBeDefined();
		// Cut must advance past lastUserId (onto failedAsstId) rather than snapping back to lastUserId
		expect(prep?.firstKeptEntryId).not.toBe(lastUserId);
		expect(prep?.firstKeptEntryId).toBe(failedAsstId);
	});

	it("uses Prefix-Aligned KV Fork on PGX Muse models (preserving SystemMessage + tools) and falls back on cloud/delta", async () => {
		expect(isPgxPrefixForkModel(pgxModel)).toBe(true);
		expect(
			isPgxPrefixForkModel({
				...pgxModel,
				id: "qwen3.8-27b",
			}),
		).toBe(false);
		expect(
			isPgxPrefixForkModel({
				...pgxModel,
				provider: "openai",
				baseUrl: "https://api.openai.com/v1",
			}),
		).toBe(false);
		expect(resolveSessionEffortHeader(pgxModel, "xhigh")).toBe("xhigh");
		expect(resolveSessionEffortHeader(pgxModel, "off")).toBe("none");

		const sm = SessionManager.inMemory();
		sm.appendMessage({
			role: "system",
			content: "Live PorkiPi System Prompt",
			toolsAdded: [
				{
					name: "read",
					description: "Read file",
					parameters: { type: "object", properties: { path: { type: "string" } } } as any,
				},
			],
			timestamp: 900,
		});
		populateSession(sm, 6, 8000);

		const settings = { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 8000 };
		const prep = prepareCompaction(sm.getBranch(), settings);
		expect(prep?.prefixForkMessages).toBeDefined();
		expect(prep?.prefixForkMessages?.[0]?.role).toBe("system");

		const capturedCalls: Array<{ ctx: any; opts: any }> = [];
		const mockStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
			capturedCalls.push({ ctx, opts });
			const stream = createAssistantMessageEventStream();
			queueMicrotask(() => {
				stream.push({
					type: "done",
					reason: "stop",
					message: {
						role: "assistant",
						content: [{ type: "text", text: "## Goal\nForked KV summary" }],
						api: "openai-completions",
						provider: "pgx",
						model: pgxModel.id,
						usage: zeroUsage,
						stopReason: "stop",
						timestamp: Date.now(),
					},
				});
			});
			return stream;
		};

		// 1. PGX Muse model with live SystemMessage -> prefix-aligned KV fork
		await compact(
			prep!,
			pgxModel,
			"test-key",
			undefined,
			undefined,
			undefined,
			"off",
			mockStreamFn as any,
			undefined,
			undefined,
			undefined,
			undefined,
			"xhigh",
		);
		expect(capturedCalls).toHaveLength(1);
		const pgxCall = capturedCalls[0];
		expect(pgxCall.ctx.messages[0].role).toBe("system");
		expect(pgxCall.ctx.messages[0].content).toBe("Live PorkiPi System Prompt");
		expect(pgxCall.ctx.messages[0].toolsAdded).toHaveLength(1);
		expect(pgxCall.ctx.messages.length).toBeGreaterThan(2);
		expect(pgxCall.opts.toolChoice).toBe("none");
		expect(pgxCall.opts.temperature).toBe(0);
		expect(pgxCall.opts.maxTokens).toBe(1536);
		expect(pgxCall.opts.reasoning).toBeUndefined();
		expect(pgxCall.opts.headers["X-PorkiPi-Compaction-Fork"]).toBe("1");
		expect(pgxCall.opts.headers["X-PorkiPi-Session-Effort"]).toBe("xhigh");
		// Full-live-prefix fork includes all 6 turns (1 + 12 + 1 = 14 messages) + recentBoundaryAnchor
		expect(pgxCall.ctx.messages).toHaveLength(14);
		expect(pgxCall.ctx.messages[13].content[0].text).toContain("Recent-tail cut boundary:");

		// 2. Cloud model -> falls back to standalone serialized summarization context (no fork headers)
		const cloudModel: Model<"openai-completions"> = {
			...pgxModel,
			provider: "openai",
			id: "gpt-4o",
			baseUrl: "https://api.openai.com/v1",
		};
		await compact(
			prep!,
			cloudModel,
			"test-key",
			undefined,
			undefined,
			undefined,
			"low",
			mockStreamFn as any,
			undefined,
			undefined,
			undefined,
			undefined,
			"xhigh",
		);
		expect(capturedCalls).toHaveLength(2);
		const cloudCall = capturedCalls[1];
		expect(cloudCall.ctx.messages).toHaveLength(2); // SUMMARIZATION_SYSTEM_PROMPT + serialized user prompt
		expect(cloudCall.opts.toolChoice).toBeUndefined();
		expect(cloudCall.opts.headers?.["X-PorkiPi-Compaction-Fork"]).toBeUndefined();

		// 3. Build post-stage prewarm messages matching exact post-appendCompaction projection
		const stagePlan = prepareCompactionForStaging(sm.getBranch(), settings);
		expect(stagePlan).toBeDefined();
		expect(stagePlan).not.toBe("already_fresh");
		if (!stagePlan || stagePlan === "already_fresh") throw new Error("expected stage plan");
		const staged = buildStagedCompactionCheckpoint(stagePlan, {
			summary: "## Goal\nStaged summary",
			firstKeptEntryId: stagePlan.preparation.firstKeptEntryId,
			tokensBefore: stagePlan.preparation.tokensBefore,
			usage: zeroUsage,
		});
		const prewarmMsgs = buildPostStagePrewarmMessages(sm.getBranch(), staged);
		expect(prewarmMsgs).toBeDefined();
		expect(prewarmMsgs?.[0]?.role).toBe("system");
		expect(prewarmMsgs?.[1]?.role).toBe("compactionSummary");
		expect(prewarmMsgs!.length).toBeGreaterThan(2);
	});

	it("fires idle post-stage KV pre-warm after 1500ms on PGX Muse and aborts it cleanly on user input", async () => {
		const tempDir = join(tmpdir(), `pi-prewarm-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		try {
			const sm = SessionManager.inMemory();
			sm.appendMessage({
				role: "system",
				content: "Live PorkiPi System Prompt",
				timestamp: 900,
			});
			populateSession(sm, 6, 8000);
			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
			});
			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);

			const prewarmCalls: Array<{ opts: any; ctx: any }> = [];
			let holdPrewarm = false;
			let sawPrewarmAbort = false;

			const customStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
				const isPrewarm = opts?.headers?.["X-PorkiPi-Prewarm"] === "1";
				if (isPrewarm) prewarmCalls.push({ opts, ctx });
				const stream = createAssistantMessageEventStream();
				if (isPrewarm && holdPrewarm) {
					opts?.signal?.addEventListener("abort", () => {
						sawPrewarmAbort = true;
						stream.push({
							type: "error",
							reason: "aborted",
							error: {
								role: "assistant",
								content: [],
								api: "openai-completions",
								provider: "pgx",
								model: pgxModel.id,
								usage: zeroUsage,
								stopReason: "aborted",
								errorMessage: "aborted",
								timestamp: Date.now(),
							},
						});
					});
					return stream;
				}
				queueMicrotask(() => {
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: isPrewarm ? "ok" : "## Goal\nPre-staged summary" }],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			};

			const agent = new Agent({
				streamFn: customStreamFn as any,
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: "Live PorkiPi System Prompt",
					tools: [],
				},
			});

			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader(),
			});

			// 1. Stage succeeds, then 1500ms later idle pre-warm fires automatically
			expect(await session.stageBackgroundCompaction()).toBe(true);
			expect(session.getStagedCompactionStatus().prewarmed).toBe(false);
			await new Promise((r) => setTimeout(r, 1750));
			expect(prewarmCalls).toHaveLength(1);
			expect(prewarmCalls[0].opts.maxTokens).toBe(1);
			expect(prewarmCalls[0].opts.toolChoice).toBe("none");
			expect(prewarmCalls[0].opts.headers["X-PorkiPi-Prewarm"]).toBe("1");
			expect(prewarmCalls[0].opts.headers["X-PorkiPi-Compaction-Fork"]).toBe("1");
			expect(prewarmCalls[0].opts.headers["X-PorkiPi-Session-Effort"]).toBe("xhigh");
			expect(session.getStagedCompactionStatus().prewarmed).toBe(true);

			// 2. Abort an in-flight prewarm synchronously via abortBackgroundCompaction()
			session.clearStagedCompaction();
			holdPrewarm = true;
			expect(await session.stageBackgroundCompaction()).toBe(true);
			await new Promise((r) => setTimeout(r, 1650));
			expect(session.getStagedCompactionStatus().prewarmInFlight).toBe(true);
			session.abortBackgroundCompaction();
			expect(sawPrewarmAbort).toBe(true);
			expect(session.getStagedCompactionStatus().prewarmInFlight).toBe(false);

			session.dispose();
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("projects forced transformContext systemPrompt identically onto compaction forks and post-stage pre-warms", async () => {
		const tempDir = join(tmpdir(), `pi-forced-sys-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		try {
			const sm = SessionManager.inMemory();
			// Transcript stores stock built-in system prompt, while live turns apply forced custom prompt via transformContext
			sm.appendMessage({
				role: "system",
				content: "You are a coding assistant running inside pi, a coding agent harness.",
				toolsAdded: [
					{
						name: "bash",
						description: "Execute bash",
						parameters: { type: "object", properties: { command: { type: "string" } } } as any,
					},
				],
				timestamp: 900,
			});
			populateSession(sm, 6, 8000);

			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
			});
			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);

			const seenSystemHeaders: Array<{ kind: string; content: string; toolsCount: number }> = [];
			const customStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
				const kind =
					opts?.headers?.["X-PorkiPi-Prewarm"] === "1"
						? "prewarm"
						: opts?.headers?.["X-PorkiPi-Compaction-Fork"] === "1"
							? "fork"
							: "live";
				const sys = ctx.messages[0];
				seenSystemHeaders.push({
					kind,
					content: typeof sys?.content === "string" ? sys.content : JSON.stringify(sys?.content),
					toolsCount: sys?.toolsAdded?.length ?? 0,
				});
				const stream = createAssistantMessageEventStream();
				queueMicrotask(() => {
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nAligned summary" }],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			};

			const forcedPrompt =
				"You are a direct, technical coding assistant operating in the user's current working directory.";
			const agent = new Agent({
				streamFn: customStreamFn as any,
				transformContext: async (messages) => {
					const sys = messages.find((m) => m.role === "system") as any;
					return [
						{
							role: "system",
							content: forcedPrompt,
							...(sys?.toolsAdded ? { toolsAdded: sys.toolsAdded } : {}),
							timestamp: sys?.timestamp ?? 900,
						},
						...messages.filter((m) => m.role !== "system"),
					];
				},
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: forcedPrompt,
					tools: [],
				},
			});

			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader(),
			});

			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
			await new Promise((r) => setTimeout(r, 600));
			expect(session.getStagedCompactionStatus().prewarmed).toBe(true);
			expect(seenSystemHeaders).toEqual([
				{ kind: "fork", content: forcedPrompt, toolsCount: 1 },
				{ kind: "prewarm", content: forcedPrompt, toolsCount: 1 },
			]);

			// Calling stageBackgroundCompaction again when already fresh & prewarmed is a no-op
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(false);
			expect(seenSystemHeaders).toHaveLength(2);

			// If an earlier prewarm was aborted before completion, the next already-fresh call resumes prewarm
			session.clearStagedCompaction();
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
			// Abort immediately before the 350ms prewarm timer fires
			session.abortBackgroundCompaction();
			expect(session.getStagedCompactionStatus().staged).toBe(true);
			expect(session.getStagedCompactionStatus().prewarmed).toBe(false);
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(false);
			await new Promise((r) => setTimeout(r, 550));
			expect(session.getStagedCompactionStatus().prewarmed).toBe(true);
			expect(seenSystemHeaders.filter((h) => h.kind === "prewarm")).toHaveLength(2);

			session.dispose();
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("pre-warms live prefix on session_resume and after default compaction, skips redundant pre-warm on exact pre-warmed instant swap, and records stage/prewarm telemetry", async () => {
		const tempDir = join(tmpdir(), `pi-live-prewarm-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		try {
			const sm = SessionManager.inMemory();
			sm.appendMessage({
				role: "system",
				content: "Live PorkiPi System Prompt",
				timestamp: 900,
			});
			populateSession(sm, 6, 8000);

			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
			});
			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);

			const prewarmCalls: Array<{ opts: any; ctx: any }> = [];
			let holdStage = false;
			let holdPrewarm = false;

			const customStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
				const isPrewarm = opts?.headers?.["X-PorkiPi-Prewarm"] === "1";
				if (isPrewarm) prewarmCalls.push({ opts, ctx });
				const stream = createAssistantMessageEventStream();
				if ((isPrewarm && holdPrewarm) || (!isPrewarm && holdStage)) {
					opts?.signal?.addEventListener("abort", () => {
						stream.push({
							type: "error",
							reason: "aborted",
							error: {
								role: "assistant",
								content: [],
								api: "openai-completions",
								provider: "pgx",
								model: pgxModel.id,
								usage: zeroUsage,
								stopReason: "aborted",
								errorMessage: "Request was aborted",
								timestamp: Date.now(),
							},
						});
					});
					return stream;
				}
				queueMicrotask(() => {
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nCompacted summary" }],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			};

			const agent = new Agent({
				streamFn: customStreamFn as any,
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: "Live PorkiPi System Prompt",
					tools: [],
				},
			});

			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader(),
			});

			// 1. Resumed session live-prefix pre-warm parks KV and records session_resume telemetry
			expect(await session.prewarmLivePrefix({ delayMs: 20, source: "session_resume" })).toBe(true);
			expect(prewarmCalls).toHaveLength(1);
			expect(session.getStagedCompactionStatus().lastPrewarmSource).toBe("session_resume");
			expect(session.getStagedCompactionStatus().lastPrewarmOutcome).toBe("parked");

			// 2. Aborting an in-flight resumed-session pre-warm records "aborted" and resolves false
			holdPrewarm = true;
			const abortedPrewarmPromise = session.prewarmLivePrefix({ delayMs: 10, source: "session_resume" });
			await new Promise((r) => setTimeout(r, 40));
			session.abortBackgroundCompaction("user_input");
			expect(await abortedPrewarmPromise).toBe(false);
			expect(session.getStagedCompactionStatus().lastPrewarmOutcome).toBe("aborted");
			holdPrewarm = false;

			// 3. Aborting an in-flight background stage records exact abort reason ("tool_exit")
			holdStage = true;
			const abortedStagePromise = session.stageBackgroundCompaction({ allowDuringToolExecution: true });
			await new Promise((r) => setTimeout(r, 30));
			session.abortBackgroundCompaction("tool_exit");
			expect(await abortedStagePromise).toBe(false);
			expect(session.getStagedCompactionStatus().lastStageAbortReason).toBe("tool_exit");
			holdStage = false;

			// 4. Foreground compact() with no stage records stageResolution="no_stage" and fires post_compact pre-warm after 650ms
			prewarmCalls.length = 0;
			const unstageCompact = await session.compact();
			expect(unstageCompact.stageResolution).toBe("no_stage");
			expect(unstageCompact.prewarmedAtSwap).toBe(false);
			expect(prewarmCalls).toHaveLength(0);
			await new Promise((r) => setTimeout(r, 800));
			expect(prewarmCalls).toHaveLength(1);
			expect(session.getStagedCompactionStatus().lastPrewarmSource).toBe("post_compact");
			expect(session.getStagedCompactionStatus().lastPrewarmOutcome).toBe("parked");

			// 5. Add more turns, verify reverse preemption (post_stage cancels pending live timer cleanly) and forward yield
			// (prewarmLivePrefix yields while a post_stage timer is armed - 47da4c3 invariant),
			// then stage + pre-warm -> compact() -> stageResolution="instant", prewarmedAtSwap=true, 0 redundant post_compact pre-warms
			populateSession(sm, 6, 8000);
			prewarmCalls.length = 0;
			const pendingLivePrewarm = session.prewarmLivePrefix({ delayMs: 5000, source: "session_resume" });
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
			expect(await pendingLivePrewarm).toBe(false);
			// While the 350ms post_stage pre-warm timer is armed, prewarmLivePrefix must return false and preserve the post_stage timer!
			expect(await session.prewarmLivePrefix({ delayMs: 0, source: "session_resume" })).toBe(false);
			expect(prewarmCalls).toHaveLength(0);
			await new Promise((r) => setTimeout(r, 500));
			expect(prewarmCalls).toHaveLength(1);
			expect(session.getStagedCompactionStatus().prewarmed).toBe(true);
			expect(session.getStagedCompactionStatus().lastPrewarmSource).toBe("post_stage");

			const instantCompact = await session.compact();
			expect(instantCompact.stageResolution).toBe("instant");
			expect(instantCompact.prewarmedAtSwap).toBe(true);
			expect(instantCompact.prewarmHeadMismatch).toBe(false);
			await new Promise((r) => setTimeout(r, 800));
			expect(prewarmCalls).toHaveLength(1); // No redundant post_compact prewarm when exact branch was already parked

			// 6. When a small message appends after post_stage pre-warm parks (within maxInstantDelta),
			// compact() still swaps instantly (stageResolution="instant") while flagging prewarmHeadMismatch=true
			// and scheduling a post_compact pre-warm for the updated head.
			populateSession(sm, 6, 8000);
			prewarmCalls.length = 0;
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
			await new Promise((r) => setTimeout(r, 500));
			expect(prewarmCalls).toHaveLength(1);
			expect(session.getStagedCompactionStatus().prewarmed).toBe(true);
			sm.appendMessage({
				role: "user",
				content: [{ type: "text", text: "tiny post-prewarm follow-up note" }],
				timestamp: Date.now(),
			});
			const mismatchCompact = await session.compact();
			expect(mismatchCompact.stageResolution).toBe("instant");
			expect(mismatchCompact.prewarmedAtSwap).toBe(false);
			expect(mismatchCompact.prewarmHeadMismatch).toBe(true);
			await new Promise((r) => setTimeout(r, 800));
			expect(prewarmCalls).toHaveLength(2);
			expect(session.getStagedCompactionStatus().lastPrewarmSource).toBe("post_compact");

			session.dispose();
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("aligns saved /system replace and append overrides through real ExtensionRunner.emitContext (context_with_system) across live turns, idle stages, pre-warms, and foreground compact()", async () => {
		for (const mode of ["replace", "append"] as const) {
			const tempDir = join(tmpdir(), `pi-real-ext-sys-${mode}-${Date.now()}`);
			mkdirSync(tempDir, { recursive: true });
			vi.stubEnv("PI_CODING_AGENT_DIR", tempDir);
			try {
				const customText =
					mode === "replace"
						? "Custom 500-tok PorkiPi prompt override replacing stock 7.5k system prompt."
						: "Always keep answers direct and preserve token-0 KV prefix parity.";
				const promptFileContent =
					mode === "replace" ? `${customText}\n` : `${SYSTEM_PROMPT_APPEND_FILE_HEADER}\n\n${customText}\n`;
				writeFileSync(join(tempDir, "porkipi-system-prompt.md"), promptFileContent, "utf-8");

				const basePrompt = "Built-in default coding-agent system prompt header.";
				const sm = SessionManager.inMemory();
				sm.appendMessage({
					role: "system",
					content: basePrompt,
					toolsAdded: [
						{
							name: "bash",
							description: "Execute bash",
							parameters: { type: "object", properties: { command: { type: "string" } } } as any,
						},
					],
					timestamp: 900,
				});
				populateSession(sm, 3, 8000);
				// Mid-session system patch adds a second tool declaration (e.g. MCP tool)
				sm.appendMessage({
					role: "system",
					content: "",
					toolsAdded: [
						{
							name: "read",
							description: "Read file",
							parameters: { type: "object", properties: { path: { type: "string" } } } as any,
						},
					],
					timestamp: 950,
				});
				populateSession(sm, 3, 8000);

				const settingsManager = SettingsManager.inMemory({
					compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
				});
				const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
				await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
				const modelRegistry = await createModelRegistry(authStorage, tempDir);
				modelRegistry.registerProvider("pgx", {
					baseUrl: pgxModel.baseUrl,
					apiKey: "test-key",
					api: "openai-completions",
				});

				const seenCalls: Array<{ kind: string; sysContent: string; toolNames: string[] }> = [];
				const customStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
					const kind =
						opts?.headers?.["X-PorkiPi-Prewarm"] === "1"
							? "prewarm"
							: opts?.headers?.["X-PorkiPi-Compaction-Fork"] === "1"
								? "fork"
								: "live";
					const sys = ctx.messages[0];
					seenCalls.push({
						kind,
						sysContent: typeof sys?.content === "string" ? sys.content : JSON.stringify(sys?.content),
						toolNames: (sys?.toolsAdded ?? []).map((t: { name: string }) => t.name),
					});
					const stream = createAssistantMessageEventStream();
					queueMicrotask(() => {
						stream.push({
							type: "done",
							reason: "stop",
							message: {
								role: "assistant",
								content: [{ type: "text", text: "## Goal\nToken-0 aligned checkpoint" }],
								api: "openai-completions",
								provider: "pgx",
								model: pgxModel.id,
								usage: zeroUsage,
								stopReason: "stop",
								timestamp: Date.now(),
							},
						});
					});
					return stream;
				};

				const extensionsResult = await createTestExtensionsResult([porkipiExtension], tempDir);
				const sessionRef: { current?: AgentSession } = {};
				const agent = new Agent({
					streamFn: customStreamFn as any,
					transformContext: async (messages) => {
						const runner = sessionRef.current?.extensionRunner;
						return runner ? runner.emitContext(messages) : messages;
					},
					initialState: {
						model: pgxModel,
						thinkingLevel: "xhigh",
						systemPrompt: basePrompt,
						tools: [],
					},
				});

				const session = new AgentSession({
					agent,
					cwd: tempDir,
					sessionManager: sm,
					settingsManager,
					modelRuntime: getModelRuntime(modelRegistry),
					resourceLoader: createTestResourceLoader({ extensionsResult }),
				});
				sessionRef.current = session;
				await session.bindExtensions({});

				// 1. Idle session_resume pre-warm (outside any active agent run!)
				expect(await session.prewarmLivePrefix({ delayMs: 0, source: "session_resume" })).toBe(true);

				// 2. Active live agent turn (before_agent_start + _runSystemPromptOptions active)
				await session.prompt("Verify live turn system prompt");

				// 3. Early tool-downtime stage with skipPrewarm=true (banks checkpoint, 0 post-stage pre-warms)
				const prewarmCountBeforeSkipStage = seenCalls.filter((c) => c.kind === "prewarm").length;
				expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true, skipPrewarm: true })).toBe(
					true,
				);
				await new Promise((r) => setTimeout(r, 450));
				expect(session.getStagedCompactionStatus().staged).toBe(true);
				expect(session.getStagedCompactionStatus().prewarmed).toBe(false);
				expect(seenCalls.filter((c) => c.kind === "prewarm")).toHaveLength(prewarmCountBeforeSkipStage);

				// 4. Idle stage + post-stage pre-warm after clearing stage (outside active run!)
				session.clearStagedCompaction();
				expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
				await new Promise((r) => setTimeout(r, 450));
				expect(session.getStagedCompactionStatus().prewarmed).toBe(true);

				// 5. Foreground compact() with no stage (outside active run!)
				session.clearStagedCompaction();
				const fgCompact = await session.compact();
				expect(fgCompact.stageResolution).toBe("no_stage");

				const liveHeader = seenCalls.find((c) => c.kind === "live");
				expect(liveHeader).toBeDefined();
				expect(liveHeader!.sysContent).toContain(customText);
				if (mode === "replace") {
					expect(liveHeader!.sysContent).toBe(customText);
				} else {
					expect(liveHeader!.sysContent).toContain("You are a coding assistant running inside pi");
					expect(liveHeader!.sysContent).toContain("## Custom Instructions (PorkiPi /system)");
				}

				// Every single fork and pre-warm call (idle or active) MUST match the live turn's token-0 system prompt byte-for-byte
				for (const call of seenCalls) {
					expect(call.sysContent).toBe(liveHeader!.sysContent);
				}
				// Idle pre-live calls before session.prompt() also preserved both aggregated tools from system_0 + system_patch_2
				expect(seenCalls[0].toolNames).toEqual(["bash", "read"]);

				session.dispose();
			} finally {
				vi.unstubAllEnvs();
				rmSync(tempDir, { recursive: true, force: true });
			}
		}
	});

	it("aborts stalled >=48k PGX prefix-fork cold KV misses after post-HTTP-200 TTFT ceiling and falls back to plain-text serialization without false-triggering on pre-start model wake", async () => {
		expect(PGX_PREFIX_FORK_TTFT_TIMEOUT_MS).toBe(12_000);
		const testTtftTimeoutMs = 70;
		const multimodalPgxModel: Model<"openai-completions"> = {
			...pgxModel,
			input: ["text", "image"],
		};
		const sm = SessionManager.inMemory();
		sm.appendMessage({
			role: "system",
			content: "PorkiPi Custom System Prompt",
			timestamp: 900,
		});
		// Populate > 60k tokens plus an inline base64 image toolResult
		populateSession(sm, 6, 15_000);
		sm.appendMessage({
			role: "assistant",
			content: [{ type: "toolCall", id: "tc-img", name: "read", arguments: { path: "/tmp/chart.jpg" } }],
			api: "openai-completions",
			provider: "pgx",
			model: multimodalPgxModel.id,
			usage: {
				...zeroUsage,
				input: 1200,
				cacheRead: 72_000,
				totalTokens: 73_200,
			},
			stopReason: "toolUse",
			timestamp: 8000,
		});
		sm.appendMessage({
			role: "toolResult",
			toolCallId: "tc-img",
			toolName: "read",
			content: [
				{ type: "text", text: "Read image file /tmp/chart.jpg [image/jpeg]" },
				{ type: "image", data: "AAAA".repeat(1024), mimeType: "image/jpeg" },
			],
			isError: false,
			timestamp: 8001,
		});
		populateSession(sm, 2, 15_000);

		const prep = prepareCompaction(sm.getBranch(), { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 12_000 });
		expect(prep).toBeDefined();

		// 1. Cold KV miss after HTTP 200 ("start" arrives, then 0 tokens past TTFT ceiling) -> aborts fork and completes via text-only fallback
		const seenRequests: Array<{ isFork: boolean; hasImage: boolean; aborted: boolean }> = [];
		const stalledForkStreamFn = (_model: Model<any>, ctx: any, opts: any) => {
			const isFork = opts?.headers?.["X-PorkiPi-Compaction-Fork"] === "1";
			const hasImage = ctx.messages.some(
				(m: any) => Array.isArray(m.content) && m.content.some((b: any) => b?.type === "image"),
			);
			const rec = { isFork, hasImage, aborted: false };
			seenRequests.push(rec);
			const stream = createAssistantMessageEventStream();
			if (isFork) {
				queueMicrotask(() => {
					stream.push({
						type: "start",
						partial: {
							role: "assistant",
							content: [],
							api: "openai-completions",
							provider: "pgx",
							model: multimodalPgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				opts?.signal?.addEventListener("abort", () => {
					rec.aborted = true;
					stream.push({
						type: "error",
						reason: "aborted",
						error: {
							role: "assistant",
							content: [],
							api: "openai-completions",
							provider: "pgx",
							model: multimodalPgxModel.id,
							usage: zeroUsage,
							stopReason: "aborted",
							errorMessage: "Request was aborted",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			}
			queueMicrotask(() => {
				stream.push({
					type: "done",
					reason: "stop",
					message: {
						role: "assistant",
						content: [{ type: "text", text: "## Goal\nFast text-only fallback checkpoint" }],
						api: "openai-completions",
						provider: "pgx",
						model: multimodalPgxModel.id,
						usage: zeroUsage,
						stopReason: "stop",
						timestamp: Date.now(),
					},
				});
			});
			return stream;
		};

		const summaryRes = await generateSummaryWithUsage(
			prep!.messagesToSummarize,
			multimodalPgxModel,
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			prep!.previousSummary,
			"off",
			stalledForkStreamFn as any,
			undefined,
			{ enabled: false, maxRetries: 0, baseDelayMs: 0 },
			undefined,
			undefined,
			{
				messages: prep!.prefixForkMessages!,
				sessionThinkingLevel: "xhigh",
				includesPreviousSummary: prep!.prefixIncludesPreviousSummary,
				recentBoundaryAnchor: prep!.prefixRecentBoundaryAnchor,
				ttftTimeoutMs: testTtftTimeoutMs,
			},
		);

		expect(summaryRes.text).toContain("Fast text-only fallback checkpoint");
		expect(summaryRes.forkFallback).toBe("ttft_timeout");
		expect(seenRequests).toHaveLength(2);
		expect(seenRequests[0]).toEqual({ isFork: true, hasImage: true, aborted: true });
		expect(seenRequests[1]).toEqual({ isFork: false, hasImage: false, aborted: false });

		// 2. Slow gate.py model wake BEFORE HTTP 200 ("start" delayed 2x longer than ttftTimeoutMs), followed by fast KV-hit TTFT -> does NOT trigger fallback
		let wakeCallCount = 0;
		const slowWakeStreamFn = (_model: Model<any>, _ctx: any, _opts: any) => {
			wakeCallCount += 1;
			const stream = createAssistantMessageEventStream();
			setTimeout(() => {
				stream.push({
					type: "start",
					partial: {
						role: "assistant",
						content: [],
						api: "openai-completions",
						provider: "pgx",
						model: multimodalPgxModel.id,
						usage: zeroUsage,
						stopReason: "stop",
						timestamp: Date.now(),
					},
				});
				setTimeout(() => {
					stream.push({
						type: "text_delta",
						contentIndex: 0,
						delta: "## Goal\nWarm KV fork",
						partial: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nWarm KV fork" }],
							api: "openai-completions",
							provider: "pgx",
							model: multimodalPgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nWarm KV fork" }],
							api: "openai-completions",
							provider: "pgx",
							model: multimodalPgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				}, 10);
			}, testTtftTimeoutMs * 2);
			return stream;
		};

		const wakeRes = await generateSummaryWithUsage(
			prep!.messagesToSummarize,
			multimodalPgxModel,
			undefined,
			"test-key",
			undefined,
			undefined,
			undefined,
			prep!.previousSummary,
			"off",
			slowWakeStreamFn as any,
			undefined,
			{ enabled: false, maxRetries: 0, baseDelayMs: 0 },
			undefined,
			undefined,
			{
				messages: prep!.prefixForkMessages!,
				sessionThinkingLevel: "xhigh",
				ttftTimeoutMs: testTtftTimeoutMs,
			},
		);

		expect(wakeRes.text).toBe("## Goal\nWarm KV fork");
		expect(wakeCallCount).toBe(1);
	});

	it("trims trailing unprefilled tool results and aborted assistant entries inside the kept tail from prefixForkMessages while preserving entries before cutIndex", () => {
		const sm = SessionManager.inMemory();
		sm.appendMessage({
			role: "system",
			content: "Live PorkiPi System Prompt",
			timestamp: 900,
		});
		populateSession(sm, 6, 8000);

		// Simulate turn_end auto-compact: last completed assistant emits 3 parallel tool calls,
		// 3 large toolResults (~30k chars) return, and turn_end aborts before the next LLM turn.
		sm.appendMessage({
			role: "assistant",
			content: [
				{ type: "toolCall", id: "tc-s1", name: "brave_web_search", arguments: { query: "cbca s 263" } },
				{
					type: "toolCall",
					id: "tc-s2",
					name: "brave_web_search",
					arguments: { query: "cbca director residency" },
				},
				{ type: "toolCall", id: "tc-s3", name: "brave_web_search", arguments: { query: "bc namex fee" } },
			],
			api: "openai-completions",
			provider: "pgx",
			model: pgxModel.id,
			usage: { ...zeroUsage, cacheRead: 180_000, input: 40, output: 606, totalTokens: 180_646 },
			stopReason: "toolUse",
			timestamp: 9100,
		});
		for (const id of ["tc-s1", "tc-s2", "tc-s3"]) {
			sm.appendMessage({
				role: "toolResult",
				toolCallId: id,
				toolName: "brave_web_search",
				// Exceed keepRecentTokens (3 x 32k chars = ~24k tok > 20k) so trailing aborted assistant
				// would hijack firstKeptEntryId unless aborted/error assistants are excluded from cutPoints.
				content: [{ type: "text", text: `UNPREFILLED_SEARCH_DUMP_${id}_${"x".repeat(32_000)}` }],
				isError: false,
				timestamp: 9101,
			});
		}
		const abortedEntryId = sm.appendMessage({
			role: "assistant",
			content: [],
			api: "openai-completions",
			provider: "pgx",
			model: pgxModel.id,
			usage: { ...zeroUsage, input: 0, output: 0, totalTokens: 0 },
			stopReason: "aborted",
			errorMessage: "Operation aborted",
			timestamp: 9102,
		});

		const prep = prepareCompaction(sm.getBranch(), { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 20_000 });
		expect(prep?.prefixForkMessages).toBeDefined();
		expect(prep!.firstKeptEntryId).not.toBe(abortedEntryId);
		const forkMsgs = prep!.prefixForkMessages!;
		// Must end right at the last completed assistant (tc-s1..tc-s3) without any of the 3 unprefilled toolResults or aborted assistant
		const lastForkMsg = forkMsgs[forkMsgs.length - 1];
		expect(lastForkMsg.role).toBe("assistant");
		expect(
			forkMsgs.some(
				(m) =>
					m.role === "toolResult" &&
					m.content.some((b) => b.type === "text" && b.text.includes("UNPREFILLED_SEARCH_DUMP_")),
			),
		).toBe(false);
	});

	it("preserves split-turn prefix messages, enforces 2048 fallback cap + concise directive, and logs fork_fallback=ttft_timeout on TTFT fallback", async () => {
		const tempDir = join(tmpdir(), `pi-split-fallback-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		vi.stubEnv("PI_CODING_AGENT_DIR", tempDir);
		try {
			const sm = SessionManager.create(tempDir);
			sm.appendMessage({
				role: "system",
				content: "Live PorkiPi System Prompt",
				timestamp: 900,
			});
			// Older whole turns (>= 48k tokens total so TTFT fallback guard is active)
			populateSession(sm, 4, 24_000);
			// Giant multi-step turn that will be split mid-turn: early steps write Articles 2-5, late steps write Articles 6-10
			sm.appendMessage({
				role: "user",
				content: [{ type: "text", text: "Write articles 2 through 10 sequentially" }],
				timestamp: 5000,
			});
			for (let art = 2; art <= 10; art++) {
				sm.appendMessage({
					role: "assistant",
					content: [
						{
							type: "toolCall",
							id: `tc-art-${art}`,
							name: "write",
							arguments: {
								path: `seo_automation/articles/0${art}.mdx`,
								content: `ARTICLE_${art}_SENTINEL ${"w".repeat(14_000)}`,
							},
						},
					],
					api: "openai-completions",
					provider: "pgx",
					model: pgxModel.id,
					usage: {
						...zeroUsage,
						cacheRead: 100_000 + art * 4000,
						input: 40,
						output: 1900,
						totalTokens: 102_000 + art * 4000,
					},
					stopReason: "toolUse",
					timestamp: 5000 + art * 2,
				});
				sm.appendMessage({
					role: "toolResult",
					toolCallId: `tc-art-${art}`,
					toolName: "write",
					content: [{ type: "text", text: `Wrote seo_automation/articles/0${art}.mdx` }],
					isError: false,
					timestamp: 5001 + art * 2,
				});
			}

			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 16_000 },
			});
			const prepCheck = prepareCompaction(sm.getBranch(), {
				...DEFAULT_COMPACTION_SETTINGS,
				keepRecentTokens: 16_000,
			});
			expect(prepCheck?.isSplitTurn).toBe(true);
			expect(prepCheck!.turnPrefixMessages.length).toBeGreaterThan(0);

			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);
			modelRegistry.registerProvider("pgx", {
				baseUrl: pgxModel.baseUrl,
				apiKey: "test-key",
				api: "openai-completions",
			});

			let fallbackPromptText = "";
			let fallbackMaxTokens: number | undefined;
			const stalledStreamFn: StreamFn = (_model: Model<Api>, ctx: Context, opts?: SimpleStreamOptions) => {
				const isFork = Boolean(opts?.headers?.["X-PorkiPi-Compaction-Fork"]);
				const stream = createAssistantMessageEventStream();
				if (isFork) {
					queueMicrotask(() => {
						stream.push({
							type: "start",
							partial: {
								role: "assistant",
								content: [],
								api: "openai-completions",
								provider: "pgx",
								model: pgxModel.id,
								usage: zeroUsage,
								stopReason: "stop",
								timestamp: Date.now(),
							},
						});
						// Stalls after "start" with 0 tokens until the 50ms TTFT guard aborts the fork
					});
					opts?.signal?.addEventListener("abort", () => {
						stream.push({
							type: "error",
							reason: "aborted",
							error: {
								role: "assistant",
								content: [],
								api: "openai-completions",
								provider: "pgx",
								model: pgxModel.id,
								usage: zeroUsage,
								stopReason: "aborted",
								errorMessage: "Request was aborted",
								timestamp: Date.now(),
							},
						});
					});
					return stream;
				}
				const lastUser = ctx.messages[ctx.messages.length - 1];
				if (lastUser?.role === "user") {
					if (typeof lastUser.content === "string") {
						fallbackPromptText = lastUser.content;
					} else {
						const firstBlock = lastUser.content[0];
						fallbackPromptText = firstBlock?.type === "text" ? firstBlock.text : "";
					}
				}
				fallbackMaxTokens = opts?.maxTokens;
				queueMicrotask(() => {
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nFallback summary with split-turn articles" }],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			};

			let capturedCompactEventFallback: string | undefined;
			const fastTimeoutExt = (pi: ExtensionAPI) => {
				pi.on("session_before_compact", (ev) => {
					ev.preparation.prefixForkTtftTimeoutMs = 50;
				});
				pi.on("session_compact", (ev) => {
					capturedCompactEventFallback = ev.forkFallback;
				});
			};
			const extensionsResult = await createTestExtensionsResult([porkipiExtension, fastTimeoutExt], tempDir);
			const agent = new Agent({
				streamFn: stalledStreamFn,
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: "Live PorkiPi System Prompt",
					tools: [],
				},
			});
			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader({ extensionsResult }),
			});
			await session.bindExtensions({});

			const compactRes = await session.compact();

			expect(compactRes.forkFallback).toBe("ttft_timeout");
			expect(capturedCompactEventFallback).toBe("ttft_timeout");
			expect(fallbackMaxTokens).toBe(PGX_FALLBACK_SUMMARY_MAX_TOKENS);
			expect(fallbackPromptText).toContain("~180-320 words total");
			// Crucial regression assertion: split-turn prefix messages (Articles 2-5) MUST be present in the fallback serialized prompt!
			expect(fallbackPromptText).toContain("ARTICLE_2_SENTINEL");
			expect(fallbackPromptText).toContain("ARTICLE_3_SENTINEL");
			// And worklog recorded fork_fallback=ttft_timeout
			const worklogRaw = readFileSync(join(tempDir, "porkipi-worklog", "current.jsonl"), "utf-8");
			expect(worklogRaw).toContain("fork_fallback=ttft_timeout");

			session.dispose();
		} finally {
			vi.unstubAllEnvs();
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("marks background stages and pre-warms with X-PorkiPi-Background: 1 while leaving foreground compact() unthrottled and scaling TTFT timeout", async () => {
		const sm = SessionManager.inMemory();
		sm.appendMessage({
			role: "system",
			content: "Live PorkiPi System Prompt",
			timestamp: 900,
		});
		populateSession(sm, 6, 8000);
		const cleanMsgs = sm.buildSessionProjection().messages;
		expect(computePrefixForkTtftTimeoutMs(cleanMsgs, "background")).toBe(PGX_PREFIX_FORK_TTFT_TIMEOUT_MS);
		expect(computePrefixForkTtftTimeoutMs(cleanMsgs, "foreground")).toBe(PGX_FOREGROUND_PREFIX_FORK_TTFT_TIMEOUT_MS);

		const withUncachedTail = [
			...cleanMsgs,
			{
				role: "user" as const,
				content: [{ type: "text" as const, text: "u".repeat(40_000) }],
				timestamp: 9999,
			},
		];
		expect(computePrefixForkTtftTimeoutMs(withUncachedTail, "foreground")).toBe(PGX_MAX_PREFIX_FORK_TTFT_TIMEOUT_MS);

		const tempDir = join(tmpdir(), `pi-fg-vs-bg-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
		try {
			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false, reserveTokens: 16384, keepRecentTokens: 8000 },
			});
			const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
			await authStorage.modify("pgx", async () => ({ type: "api_key", key: "test-key" }));
			const modelRegistry = await createModelRegistry(authStorage, tempDir);

			const seenHeaders: Array<{ fork?: string | null; bg?: string | null; prewarm?: string | null }> = [];
			const streamFn: StreamFn = (_model: Model<Api>, _ctx: Context, opts?: SimpleStreamOptions) => {
				seenHeaders.push({
					fork: opts?.headers?.["X-PorkiPi-Compaction-Fork"],
					bg: opts?.headers?.["X-PorkiPi-Background"],
					prewarm: opts?.headers?.["X-PorkiPi-Prewarm"],
				});
				const stream = createAssistantMessageEventStream();
				queueMicrotask(() => {
					stream.push({
						type: "done",
						reason: "stop",
						message: {
							role: "assistant",
							content: [{ type: "text", text: "## Goal\nSummary" }],
							api: "openai-completions",
							provider: "pgx",
							model: pgxModel.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						},
					});
				});
				return stream;
			};

			const agent = new Agent({
				streamFn,
				initialState: {
					model: pgxModel,
					thinkingLevel: "xhigh",
					systemPrompt: "Live PorkiPi System Prompt",
					tools: [],
				},
			});
			const session = new AgentSession({
				agent,
				cwd: tempDir,
				sessionManager: sm,
				settingsManager,
				modelRuntime: getModelRuntime(modelRegistry),
				resourceLoader: createTestResourceLoader(),
			});

			// 1. Background stage + post-stage pre-warm both carry X-PorkiPi-Background: "1"
			expect(await session.stageBackgroundCompaction({ allowDuringToolExecution: true })).toBe(true);
			await new Promise((r) => setTimeout(r, 450));
			expect(seenHeaders).toHaveLength(2);
			expect(seenHeaders[0]).toEqual({ fork: "1", bg: "1", prewarm: undefined });
			expect(seenHeaders[1]).toEqual({ fork: "1", bg: "1", prewarm: "1" });

			// 2. Foreground compact() with no stage omits X-PorkiPi-Background so mengine uses full 4096-tok prefill chunks
			session.clearStagedCompaction();
			seenHeaders.length = 0;
			await session.compact();
			expect(seenHeaders[0]).toEqual({ fork: "1", bg: undefined, prewarm: undefined });

			session.dispose();
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});
});
