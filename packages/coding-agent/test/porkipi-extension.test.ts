import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import { CombinedAutocompleteProvider } from "@earendil-works/pi-tui";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
	RegisteredCommand,
} from "../src/core/extensions/types.ts";
import { BUILTIN_SLASH_COMMANDS } from "../src/core/slash-commands.ts";
import { PORKIPI_GITHUB_RELEASES_API, PORKIPI_VERSION } from "../src/extensions/porkipi/helpers.ts";
import porkipiExtension from "../src/extensions/porkipi/index.ts";

interface WidgetRecord {
	factory: unknown;
	component?: { render(width: number): string[]; invalidate?(): void };
}

interface FakeTheme {
	fg(_color: string, text: string): string;
	bg(_color: string, text: string): string;
	bold(text: string): string;
}

const plainTheme: FakeTheme = {
	fg: (_color, text) => text,
	bg: (_color, text) => text,
	bold: (text) => text,
};

interface FakeHarnessOptions {
	hasUI?: boolean;
	thinkingLevel?: ThinkingLevel;
	contextTokens?: number;
	contextWindow?: number;
	modelCostInput?: number;
	modelCostOutput?: number;
	modelId?: string;
	modelProvider?: string;
	reasoning?: boolean;
	branchEntries?: Array<Record<string, unknown>>;
	sessionFile?: string;
	isIdle?: boolean;
	hasPendingMessages?: boolean;
}

function createFakeExtensionHarness(opts: FakeHarnessOptions = {}) {
	const handlers = new Map<string, Array<(...args: any[]) => any>>();
	const commands = new Map<string, Omit<RegisteredCommand, "name">>();
	const widgets = new Map<string, WidgetRecord>();
	const notifications: Array<{ message: string; level: string }> = [];
	const workingMessages: Array<string | undefined> = [];
	const sentUserMessages: string[] = [];
	let thinkingLevel: ThinkingLevel = opts.thinkingLevel ?? "high";
	let isIdleState = opts.isIdle ?? true;
	let hasPendingMessagesState = opts.hasPendingMessages ?? false;
	let contextTokens = opts.contextTokens ?? 130_000;
	const contextWindow = opts.contextWindow ?? 262_144;
	const branchEntries: Array<Record<string, unknown>> = opts.branchEntries ?? [];
	let customDialogHandler:
		| ((tui: { requestRender(): void }, thm: FakeTheme, kb: unknown, done: (val: any) => void) => any)
		| undefined;
	let customDialogDriver: ((comp: any, done: (val: any) => void) => void) | undefined;

	let stagedStatus: Record<string, any> = {
		staged: false,
		inFlight: false,
		prewarmInFlight: false,
		prewarmed: false,
		summarizedEntries: 0,
		lastPrewarmSeq: 0,
		lastStageAbortSeq: 0,
	};

	const stageBackgroundCompaction = vi.fn(async (_stageOpts?: { allowDuringToolExecution?: boolean }) => true);
	const abortBackgroundCompaction = vi.fn((reason?: string) => {
		if (stagedStatus.inFlight && reason) {
			stagedStatus.lastStageAbortReason = reason;
			stagedStatus.lastStageDurationMs = 12_400;
			stagedStatus.lastStageAbortSeq = (stagedStatus.lastStageAbortSeq ?? 0) + 1;
		}
		if (stagedStatus.prewarmInFlight) {
			stagedStatus.lastPrewarmSource = stagedStatus.lastPrewarmSource ?? "post_stage";
			stagedStatus.lastPrewarmOutcome = "aborted";
			stagedStatus.lastPrewarmTokens = stagedStatus.lastPrewarmTokens ?? 38_000;
			stagedStatus.lastPrewarmDurationMs = 950;
			stagedStatus.lastPrewarmSeq = (stagedStatus.lastPrewarmSeq ?? 0) + 1;
		}
		stagedStatus.inFlight = false;
		stagedStatus.prewarmInFlight = false;
	});
	const prewarmLivePrefix = vi.fn(async (_prewarmOpts?: { delayMs?: number; source?: string }) => true);
	const compact = vi.fn((compactOpts?: { onComplete?: (r: any) => void; onError?: (e: any) => void }) => {
		compactOpts?.onComplete?.({ estimatedTokensAfter: 30_000 });
	});
	const abort = vi.fn();
	const navigateTree = vi.fn(async (_targetId: string) => ({ cancelled: false }));
	const renderRequests = vi.fn();
	const tui = { requestRender: renderRequests };

	const ui = {
		notify: vi.fn((message: string, level = "info") => {
			notifications.push({ message, level });
		}),
		setFooter: vi.fn(),
		setHiddenThinkingLabel: vi.fn(),
		setWorkingMessage: vi.fn((message?: string) => {
			workingMessages.push(message);
		}),
		setWidget: vi.fn((id: string, factory: unknown) => {
			if (!factory) {
				widgets.delete(id);
				return;
			}
			const component =
				typeof factory === "function"
					? (factory as (t: unknown, thm: FakeTheme) => any)(tui, plainTheme)
					: undefined;
			widgets.set(id, { factory, component });
		}),
		custom: vi.fn(async (factory: any) => {
			customDialogHandler = factory;
			return await new Promise((resolve) => {
				let settled = false;
				const done = (val: any) => {
					if (settled) return;
					settled = true;
					resolve(val);
				};
				const comp = factory(tui, plainTheme, {}, done);
				if (customDialogDriver) {
					customDialogDriver(comp, done);
				} else {
					done(undefined);
				}
			});
		}),
	};

	const ctx = {
		hasUI: opts.hasUI ?? true,
		cwd: "/tmp/porkipi-harness",
		ui,
		model: {
			id: opts.modelId ?? "muse-glimmer-1.5-30b-unbound-fp8",
			provider: opts.modelProvider ?? "pgx",
			contextWindow,
			reasoning: opts.reasoning ?? true,
			cost: {
				input: opts.modelCostInput ?? 0,
				output: opts.modelCostOutput ?? 0,
				cacheRead: 0,
				cacheWrite: 0,
			},
		},
		sessionManager: {
			getSessionId: () => "sess-harness-01",
			getSessionFile: () => opts.sessionFile,
			getBranch: () => branchEntries,
			getEntries: () => branchEntries,
		},
		getSystemPrompt: () => "You are PorkiPi.",
		getContextUsage: () => ({
			tokens: contextTokens,
			contextWindow,
			percent: contextWindow > 0 ? (contextTokens / contextWindow) * 100 : 0,
		}),
		isIdle: () => isIdleState,
		hasPendingMessages: () => hasPendingMessagesState,
		stageBackgroundCompaction,
		abortBackgroundCompaction,
		prewarmLivePrefix,
		getStagedCompactionStatus: () => ({ ...stagedStatus }),
		compact,
		abort,
		navigateTree,
	} as unknown as ExtensionCommandContext;

	const pi = {
		on(eventName: string, handler: (...args: any[]) => any) {
			const list = handlers.get(eventName) ?? [];
			list.push(handler);
			handlers.set(eventName, list);
		},
		registerCommand(name: string, options: Omit<RegisteredCommand, "name">) {
			commands.set(name, options);
		},
		registerToolRenderer: vi.fn(),
		getThinkingLevel: () => thinkingLevel,
		setThinkingLevel: vi.fn((level: ThinkingLevel) => {
			thinkingLevel = level;
		}),
		getActiveTools: () => ["read", "bash", "edit", "write", "web_fetch"],
		sendUserMessage: vi.fn((msg: string) => {
			sentUserMessages.push(msg);
		}),
	} as unknown as ExtensionAPI;

	porkipiExtension(pi);

	const emit = async (eventName: string, event: Record<string, unknown> = {}) => {
		const list = handlers.get(eventName) ?? [];
		let lastResult: any;
		for (const fn of list) {
			lastResult = await fn(event, ctx as ExtensionContext);
		}
		return lastResult;
	};

	const runCommand = async (name: string, args = "") => {
		const cmd = commands.get(name);
		if (!cmd) throw new Error(`Command not registered: ${name}`);
		return await cmd.handler(args, ctx);
	};

	return {
		pi,
		ctx,
		emit,
		runCommand,
		widgets,
		notifications,
		workingMessages,
		sentUserMessages,
		stageBackgroundCompaction,
		abortBackgroundCompaction,
		prewarmLivePrefix,
		compact,
		abort,
		navigateTree,
		renderWidget: (id: string, width = 140) => widgets.get(id)?.component?.render(width) ?? [],
		setContextTokens: (tokens: number) => {
			contextTokens = tokens;
		},
		setIdle: (idle: boolean) => {
			isIdleState = idle;
		},
		setHasPendingMessages: (pending: boolean) => {
			hasPendingMessagesState = pending;
		},
		setStagedStatus: (patch: Partial<typeof stagedStatus>) => {
			stagedStatus = { ...stagedStatus, ...patch };
		},
		setCustomDialogDriver: (driver: (comp: any, done: (val: any) => void) => void) => {
			customDialogDriver = driver;
		},
		getCustomDialogHandler: () => customDialogHandler,
		getThinkingLevel: () => thinkingLevel,
	};
}

describe("PorkiPi extension synthetic-event harness (index.ts)", () => {
	let tempAgentDir: string;
	const origAgentDir = process.env.PI_CODING_AGENT_DIR;
	const origEnableUpdateInTest = process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST;
	const origNoUpdateCheck = process.env.PORKIPI_NO_UPDATE_CHECK;

	beforeEach(() => {
		tempAgentDir = mkdtempSync(join(tmpdir(), "porkipi-ext-test-"));
		process.env.PI_CODING_AGENT_DIR = tempAgentDir;
		delete process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST;
		delete process.env.PORKIPI_NO_UPDATE_CHECK;
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-12-29T20:00:00.000Z"));
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.restoreAllMocks();
		if (origAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = origAgentDir;
		if (origEnableUpdateInTest === undefined) delete process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST;
		else process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST = origEnableUpdateInTest;
		if (origNoUpdateCheck === undefined) delete process.env.PORKIPI_NO_UPDATE_CHECK;
		else process.env.PORKIPI_NO_UPDATE_CHECK = origNoUpdateCheck;
		rmSync(tempAgentDir, { recursive: true, force: true });
	});

	it("stages background compaction during bash runs (>=45% early 6s debounce, >=55% 1.2s debounce) and aborts cleanly on tool end", async () => {
		// 48% of 262,144 -> early tool-downtime band (45%..54% uses 6s debounce)
		const h = createFakeExtensionHarness({ contextTokens: 126_000, contextWindow: 262_144 });
		let resolveStage!: (ok: boolean) => void;
		h.stageBackgroundCompaction.mockImplementation(() => {
			h.setStagedStatus({ inFlight: true });
			return new Promise<boolean>((resolve) => {
				resolveStage = resolve;
			});
		});

		await h.emit("session_start");
		await h.emit("tool_execution_start", {
			toolCallId: "tc-bash-1",
			toolName: "bash",
			args: { command: "pytest -q tests/" },
		});

		// Not triggered before the 6s early-band debounce expires
		await vi.advanceTimersByTimeAsync(5900);
		expect(h.stageBackgroundCompaction).not.toHaveBeenCalled();

		// Fires at 6000ms and shows "gpu compacting while bash runs" in working message + tool widget
		await vi.advanceTimersByTimeAsync(200);
		expect(h.stageBackgroundCompaction).toHaveBeenCalledTimes(1);
		expect(h.stageBackgroundCompaction).toHaveBeenCalledWith({ allowDuringToolExecution: true });
		expect(h.workingMessages).toContain("gpu compacting while bash runs");

		const toolLines = h.renderWidget("porkipi-tool");
		expect(toolLines.join("\n")).toContain("gpu compacting while bash runs");

		// Stream partial output updates live tool widget lines
		await h.emit("tool_execution_update", {
			toolCallId: "tc-bash-1",
			partialResult: { content: [{ type: "text", text: "\x1b[32m37 passed in 4.2s\x1b[0m\n" }] },
		});
		expect(h.renderWidget("porkipi-tool").join("\n")).toContain("37 passed in 4.2s");

		// Ending the last tool releases any in-flight GPU compaction before the next LLM turn
		await h.emit("tool_execution_end", { toolCallId: "tc-bash-1", toolName: "bash" });
		expect(h.abortBackgroundCompaction).toHaveBeenCalled();
		expect(h.workingMessages[h.workingMessages.length - 1]).toBeUndefined();
		expect(h.widgets.has("porkipi-tool")).toBe(false);

		resolveStage(false);
		await h.emit("session_shutdown");
	});

	it("defers tool-downtime GPU compaction while pgx-imagegen is actively rendering on PGX", async () => {
		const h = createFakeExtensionHarness({ contextTokens: 160_000, contextWindow: 262_144 });
		await h.emit("session_start");
		await h.emit("tool_execution_start", {
			toolCallId: "tc-img-1",
			toolName: "bash",
			args: { command: 'pgx-imagegen "editorial diagram" --out ./hero.png' },
		});

		await vi.advanceTimersByTimeAsync(10_000);
		expect(h.stageBackgroundCompaction).not.toHaveBeenCalled();

		await h.emit("tool_execution_end", { toolCallId: "tc-img-1", toolName: "bash" });
		await h.emit("session_shutdown");
	});

	it("stages idle background compaction on agent_settled starting at 45% (catching 48% idle pauses before long autonomous runs)", async () => {
		const h = createFakeExtensionHarness({ contextTokens: 126_661, contextWindow: 262_144 });
		await h.emit("session_start");
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "stop",
				content: [{ type: "text", text: "Ready for next batch." }],
				usage: { input: 67, output: 565, cacheRead: 126_029, cacheWrite: 0 },
			},
		});
		await h.emit("agent_settled");
		await vi.advanceTimersByTimeAsync(400);
		expect(h.stageBackgroundCompaction).not.toHaveBeenCalled();
		await vi.advanceTimersByTimeAsync(100);
		expect(h.stageBackgroundCompaction).toHaveBeenCalledTimes(1);
		await h.emit("session_shutdown");
	});

	it("uses faster 1.2s debounce at >=55%, banks early text checkpoints with skipPrewarm in 20%..44% (>=36k tok), gives near-threshold tool_exit completion grace, and skips below 20% or on paid cloud models", async () => {
		// Below 20% (17.2%): should NOT stage
		const low = createFakeExtensionHarness({ contextTokens: 45_000, contextWindow: 262_144 });
		await low.emit("session_start");
		await low.emit("tool_execution_start", { toolCallId: "tc-low", toolName: "bash", args: { command: "sleep 10" } });
		await vi.advanceTimersByTimeAsync(7000);
		expect(low.stageBackgroundCompaction).not.toHaveBeenCalled();
		await low.emit("session_shutdown");

		// Early 22% band (57k / 262k): stages text checkpoint after 6s debounce with skipPrewarm=true so RAM branch slots are not churned early
		const early = createFakeExtensionHarness({ contextTokens: 57_000, contextWindow: 262_144 });
		await early.emit("session_start");
		await early.emit("tool_execution_start", {
			toolCallId: "tc-early",
			toolName: "bash",
			args: { command: "sleep 180" },
		});
		await vi.advanceTimersByTimeAsync(5900);
		expect(early.stageBackgroundCompaction).not.toHaveBeenCalled();
		await vi.advanceTimersByTimeAsync(200);
		expect(early.stageBackgroundCompaction).toHaveBeenCalledTimes(1);
		expect(early.stageBackgroundCompaction).toHaveBeenCalledWith({
			allowDuringToolExecution: true,
			skipPrewarm: true,
		});
		await early.emit("tool_execution_end", { toolCallId: "tc-early", toolName: "bash" });
		await early.emit("session_shutdown");

		// Paid cloud model at 60%: should NOT stage
		const cloud = createFakeExtensionHarness({
			contextTokens: 158_000,
			contextWindow: 262_144,
			modelCostInput: 3,
			modelCostOutput: 15,
		});
		await cloud.emit("session_start");
		await cloud.emit("tool_execution_start", {
			toolCallId: "tc-cloud",
			toolName: "bash",
			args: { command: "npm test" },
		});
		await vi.advanceTimersByTimeAsync(7000);
		expect(cloud.stageBackgroundCompaction).not.toHaveBeenCalled();
		await cloud.emit("session_shutdown");

		// Local free model at 58% (>=55% band): triggers at 1200ms with full pre-warming enabled
		const warm = createFakeExtensionHarness({ contextTokens: 152_000, contextWindow: 262_144 });
		await warm.emit("session_start");
		await warm.emit("tool_execution_start", {
			toolCallId: "tc-warm",
			toolName: "bash",
			args: { command: "cargo test" },
		});
		await vi.advanceTimersByTimeAsync(1100);
		expect(warm.stageBackgroundCompaction).not.toHaveBeenCalled();
		await vi.advanceTimersByTimeAsync(200);
		expect(warm.stageBackgroundCompaction).toHaveBeenCalledTimes(1);
		expect(warm.stageBackgroundCompaction).toHaveBeenCalledWith({ allowDuringToolExecution: true });
		await warm.emit("session_shutdown");

		// Near-threshold (68% >= 62% grace band) with stage already past initial prefill (>= 1.5s elapsed):
		// tool_execution_end waits up to bounded grace window so in-flight decode banks the checkpoint instead of aborting 2s early
		const near = createFakeExtensionHarness({ contextTokens: 178_258, contextWindow: 262_144 });
		let finishNearStage!: (ok: boolean) => void;
		near.stageBackgroundCompaction.mockImplementation(() => {
			near.setStagedStatus({ inFlight: true, staged: false });
			return new Promise<boolean>((resolve) => {
				finishNearStage = (ok) => {
					near.setStagedStatus({ inFlight: false, staged: ok, summarizedEntries: ok ? 42 : 0 });
					resolve(ok);
				};
			});
		});
		await near.emit("session_start");
		near.abortBackgroundCompaction.mockClear();
		await near.emit("tool_execution_start", {
			toolCallId: "tc-near",
			toolName: "bash",
			args: { command: "npm run check" },
		});
		// 1.2s debounce starts stage, +2.0s elapsed puts stage past initial TTFT into summary decode
		await vi.advanceTimersByTimeAsync(3200);
		expect(near.stageBackgroundCompaction).toHaveBeenCalledTimes(1);

		let endSettled = false;
		const endPromise = near.emit("tool_execution_end", { toolCallId: "tc-near", toolName: "bash" }).then(() => {
			endSettled = true;
		});
		await vi.advanceTimersByTimeAsync(1000);
		expect(endSettled).toBe(false);
		expect(near.abortBackgroundCompaction).not.toHaveBeenCalled();

		// Stage finishes decoding 2.2s after tool exit -> banked cleanly before next turn begins!
		finishNearStage(true);
		await vi.advanceTimersByTimeAsync(50);
		await endPromise;
		expect(endSettled).toBe(true);
		expect(near.ctx.getStagedCompactionStatus?.().staged).toBe(true);
		await near.emit("session_shutdown");
	});

	it("manages compaction widget lifecycle across session_before_compact, progress, complete, and failure", async () => {
		const h = createFakeExtensionHarness({ contextTokens: 185_000, contextWindow: 262_144 });
		await h.emit("session_start");

		await h.emit("session_before_compact", {
			reason: "manual",
			preparation: {
				tokensBefore: 185_000,
				messagesToSummarize: [{ role: "user" }, { role: "assistant" }],
				turnPrefixMessages: [],
				isSplitTurn: false,
				settings: { keepRecentTokens: 20_000 },
			},
		});
		expect(h.abortBackgroundCompaction).toHaveBeenCalled();
		expect(h.widgets.has("porkipi-compact")).toBe(true);

		await h.emit("session_compact_progress", {
			reason: "manual",
			phase: "summarizing",
			elapsedMs: 1200,
			tokensBefore: 185_000,
			keepRecentTokens: 20_000,
			messagesCount: 2,
			passIndex: 1,
			totalPasses: 1,
			thinkingChars: 120,
			summaryChars: 840,
			currentSection: "Active Tasks",
		});
		const rendered = h.renderWidget("porkipi-compact").join("\n");
		expect(rendered.length).toBeGreaterThan(0);

		await h.emit("session_compact", {
			reason: "manual",
			compactionEntry: {
				id: "cmp-1",
				tokensBefore: 185_000,
				firstKeptEntryId: "keep-1",
				summary: "Concise structured summary of prior work.",
			},
		});
		expect(h.widgets.has("porkipi-compact")).toBe(false);

		// Failure path also clears widget cleanly
		await h.emit("session_before_compact", {
			reason: "manual",
			preparation: {
				tokensBefore: 185_000,
				messagesToSummarize: [{ role: "user" }],
				turnPrefixMessages: [],
				isSplitTurn: false,
				settings: { keepRecentTokens: 20_000 },
			},
		});
		expect(h.widgets.has("porkipi-compact")).toBe(true);
		await h.emit("session_compact_failed", { aborted: true });
		expect(h.widgets.has("porkipi-compact")).toBe(false);
		await h.emit("session_shutdown");
	});

	it("pauses a mid-task tool loop at >=70% on turn_end, compacts on agent_settled, and auto-resumes", async () => {
		const h = createFakeExtensionHarness({ contextTokens: 190_000, contextWindow: 262_144 });
		await h.emit("session_start");

		await h.emit("turn_end", { toolResults: [{ toolCallId: "tc-1", toolName: "bash" }] });
		expect(h.abort).toHaveBeenCalledTimes(1);

		await h.emit("agent_settled");
		expect(h.compact).toHaveBeenCalledTimes(1);
		expect(h.sentUserMessages.length).toBe(1);
		expect(h.sentUserMessages[0]).toContain("Continue the in-progress task");
		await h.emit("session_shutdown");
	});

	it("detects reasoning loops (warn and auto modes) and 30s stream stalls, clearing stall on next delta", async () => {
		const h = createFakeExtensionHarness();
		await h.emit("session_start");

		// Start a request so tickTimer runs
		await h.emit("before_provider_request");
		await h.emit("message_update", {
			assistantMessageEvent: { type: "text_delta", delta: "Starting analysis..." },
		});
		expect(h.widgets.has("porkipi-alert")).toBe(false);

		// 30s silence triggers stall watchdog alert
		await vi.advanceTimersByTimeAsync(31_000);
		expect(h.widgets.has("porkipi-alert")).toBe(true);
		expect(h.renderWidget("porkipi-alert").join("\n")).toContain("Stream silent");

		// Next token delta clears stall alert
		await h.emit("message_update", {
			assistantMessageEvent: { type: "text_delta", delta: " resumed!" },
		});
		expect(h.widgets.has("porkipi-alert")).toBe(false);

		// Switch watchdog to auto and feed a repeating thinking loop
		await h.runCommand("porkipi", "watchdog auto");
		const repeating = "Let me check the same config line again carefully. ".repeat(12);
		await h.emit("message_update", {
			assistantMessageEvent: { type: "thinking_delta", delta: repeating },
		});
		expect(h.widgets.has("porkipi-alert")).toBe(true);
		expect(h.abort).toHaveBeenCalledTimes(1);
		expect(h.notifications.some((n) => n.message.includes("auto-aborted a reasoning loop"))).toBe(true);
		await h.emit("session_shutdown");
	});

	it("applies 1-turn @xhigh input effort override, restores on agent_settled, and trims noisy bash tool results", async () => {
		const h = createFakeExtensionHarness({ thinkingLevel: "low" });
		await h.emit("session_start");

		const inputRes = await h.emit("input", { source: "user", text: "@xhigh inspect the cache bug" });
		expect(inputRes).toEqual({ action: "transform", text: "inspect the cache bug" });
		expect(h.getThinkingLevel()).toBe("xhigh");

		await h.emit("agent_settled");
		expect(h.getThinkingLevel()).toBe("low");

		const noisy = `\x1b[31mERROR\x1b[0m ${"line-of-output\n".repeat(1500)}`;
		const trimmed = await h.emit("tool_result", {
			toolCallId: "tc-trim",
			toolName: "bash",
			isError: false,
			content: [{ type: "text", text: noisy }],
		});
		expect(trimmed).toBeDefined();
		expect(trimmed.content[0].text).not.toContain("\x1b[31m");
		expect(trimmed.content[0].text.length).toBeLessThan(noisy.length);
		await h.emit("session_shutdown");
	});

	it("re-checks GitHub releases periodically with ETag caching on long-running sessions and cleans up on shutdown", async () => {
		process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST = "1";
		const fetchMock = vi
			.fn()
			.mockResolvedValueOnce({
				ok: true,
				status: 200,
				headers: new Headers({ etag: '"etag-v1"' }),
				json: async () => ({ tag_name: `v${PORKIPI_VERSION}` }),
			})
			.mockResolvedValueOnce({
				ok: false,
				status: 304,
				headers: new Headers({ etag: '"etag-v1"' }),
				json: async () => ({}),
			})
			.mockResolvedValueOnce({
				ok: true,
				status: 200,
				headers: new Headers({ etag: '"etag-v2"' }),
				json: async () => ({ tag_name: "v9.9.9" }),
			});
		vi.stubGlobal("fetch", fetchMock);

		const h = createFakeExtensionHarness();
		await h.emit("session_start");
		await Promise.resolve();
		await Promise.resolve();

		expect(fetchMock).toHaveBeenCalledTimes(1);
		expect(fetchMock.mock.calls[0][0]).toBe(PORKIPI_GITHUB_RELEASES_API);

		// 10 minutes later: throttled by 15-minute GitHub cadence (no extra network call)
		await vi.advanceTimersByTimeAsync(10 * 60_000);
		expect(fetchMock).toHaveBeenCalledTimes(1);

		// At 15 minutes: re-checks with If-None-Match ETag and handles 304 cleanly
		await vi.advanceTimersByTimeAsync(5 * 60_000);
		expect(fetchMock).toHaveBeenCalledTimes(2);
		expect((fetchMock.mock.calls[1][1]?.headers as Record<string, string>)?.["If-None-Match"]).toBe('"etag-v1"');

		// At 30 minutes: receives newer release v9.9.9 and exposes it in /porkipi status
		await vi.advanceTimersByTimeAsync(15 * 60_000);
		expect(fetchMock).toHaveBeenCalledTimes(3);

		await h.runCommand("porkipi", "status");
		const statusMsg = h.notifications[h.notifications.length - 1]?.message ?? "";
		expect(statusMsg).toContain("new update available (v9.9.9)");

		// Shutdown clears the interval so no further fetches occur
		await h.emit("session_shutdown");
		await vi.advanceTimersByTimeAsync(30 * 60_000);
		expect(fetchMock).toHaveBeenCalledTimes(3);
	});

	it("persists /porkipi config updates and rewinds to selected entry parent via /prune", async () => {
		const h = createFakeExtensionHarness({
			branchEntries: [
				{
					id: "e1",
					parentId: null,
					type: "message",
					message: { role: "user", content: [{ type: "text", text: "short prompt" }] },
				},
				{
					id: "e2",
					parentId: "e1",
					type: "message",
					message: {
						role: "toolResult",
						toolName: "bash",
						content: [{ type: "text", text: "huge log payload ".repeat(400) }],
					},
				},
			],
		});
		await h.emit("session_start");

		await h.runCommand("porkipi", "compact 65");
		await h.runCommand("porkipi", "trim off");
		const saved = JSON.parse(readFileSync(join(tempAgentDir, "porkipi.json"), "utf8"));
		expect(saved.autoCompactPercent).toBe(65);
		expect(saved.trimChars).toBe(0);

		// Drive /prune interactive dialog: default sort is heaviest first (e2), pressing Enter rewinds before e2 (parentId e1)
		h.setCustomDialogDriver((comp, _done) => {
			const lines = comp.render(120);
			expect(lines.join("\n")).toContain("PORKIPI CONTEXT WEIGHT INSPECTOR");
			comp.handleInput("\r");
		});
		await h.runCommand("prune");
		expect(h.navigateTree).toHaveBeenCalledWith("e1");
		expect(h.notifications.some((n) => n.message.includes("Branched cleanly before #2"))).toBe(true);
		await h.emit("session_shutdown");
	});

	it("pre-warms live prefix on resumed session_start, dedupes in-flight stage logs, and records stage abort + resolution telemetry", async () => {
		const sessionFile = join(tempAgentDir, "session.jsonl");
		// 1. Fresh empty session does NOT pre-warm on session_start
		const fresh = createFakeExtensionHarness({ branchEntries: [] });
		await fresh.emit("session_start");
		expect(fresh.prewarmLivePrefix).not.toHaveBeenCalled();
		await fresh.emit("session_shutdown");

		// 2. Resumed session (>=2 entries) fires prewarmLivePrefix(session_resume) and logs [PREWARM]
		const h = createFakeExtensionHarness({
			sessionFile,
			contextTokens: 155_000,
			contextWindow: 262_144,
			branchEntries: [
				{
					id: "e1",
					parentId: null,
					type: "message",
					message: { role: "user", content: [{ type: "text", text: "resume check" }] },
				},
				{
					id: "e2",
					parentId: "e1",
					type: "message",
					message: { role: "assistant", content: [{ type: "text", text: "ready" }] },
				},
			],
		});
		h.prewarmLivePrefix.mockImplementation(async () => {
			h.setStagedStatus({
				lastPrewarmSeq: 1,
				lastPrewarmSource: "session_resume",
				lastPrewarmOutcome: "parked",
				lastPrewarmTokens: 155_000,
				lastPrewarmDurationMs: 410,
			});
			return true;
		});

		await h.emit("session_start");
		await Promise.resolve();
		await Promise.resolve();
		expect(h.prewarmLivePrefix).toHaveBeenCalledWith({ delayMs: 500, source: "session_resume" });

		// 3. Dedupe "gpu compacting while bash runs" across overlapping tool calls and log exact abort reason on tool exit
		let resolveStage!: (ok: boolean) => void;
		h.stageBackgroundCompaction.mockImplementation(() => {
			h.setStagedStatus({ inFlight: true });
			return new Promise<boolean>((resolve) => {
				resolveStage = resolve;
			});
		});

		await h.emit("tool_execution_start", {
			toolCallId: "tc-a",
			toolName: "bash",
			args: { command: "pytest -q" },
		});
		await vi.advanceTimersByTimeAsync(1300);
		expect(h.stageBackgroundCompaction).toHaveBeenCalledTimes(1);

		// Second parallel bash tool starts while stage is already in flight -> must not emit duplicate start log
		await h.emit("tool_execution_start", {
			toolCallId: "tc-b",
			toolName: "bash",
			args: { command: "tsc --noEmit" },
		});
		await vi.advanceTimersByTimeAsync(1500);

		await h.emit("tool_execution_end", { toolCallId: "tc-a", toolName: "bash" });
		await h.emit("tool_execution_end", { toolCallId: "tc-b", toolName: "bash" });
		expect(h.abortBackgroundCompaction).toHaveBeenCalledWith("tool_exit");
		resolveStage(false);
		await Promise.resolve();
		await Promise.resolve();

		// 4. session_compact logs stageResolution and accurate KV prewarm status
		await h.emit("session_compact", {
			reason: "threshold",
			willRetry: false,
			stageResolution: "instant",
			prewarmedAtSwap: true,
			compactionEntry: {
				id: "cmp-instant",
				tokensBefore: 184_000,
				firstKeptEntryId: "e2",
				summary: "Instant staged summary",
			},
		});

		const worklogRaw = readFileSync(join(tempAgentDir, "porkipi-worklog", "current.jsonl"), "utf8");
		const entries = worklogRaw
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { k: string; t: string });

		const stageStarts = entries.filter((e) => e.t.includes("[STAGE] gpu compacting while bash runs"));
		expect(stageStarts).toHaveLength(1);
		expect(entries.some((e) => e.t.includes("[PREWARM] Parked") && e.t.includes("session_resume"))).toBe(true);
		expect(
			entries.some((e) => e.t.includes("[STAGE] Background stage aborted") && e.t.includes("reason=tool_exit")),
		).toBe(true);
		expect(
			entries.some((e) => e.t.includes("stage=instant") && e.t.includes("pre-warmed NVFP4 KV branch active")),
		).toBe(true);

		// 5. Subsequent skipped/already_fresh stage returning false must NOT re-log stale abort reason
		h.stageBackgroundCompaction.mockImplementation(async () => false);
		await h.emit("tool_execution_start", {
			toolCallId: "tc-skip",
			toolName: "bash",
			args: { command: "echo ok" },
		});
		await vi.advanceTimersByTimeAsync(1500);
		await h.emit("tool_execution_end", { toolCallId: "tc-skip", toolName: "bash" });
		const entriesAfterSkip = readFileSync(join(tempAgentDir, "porkipi-worklog", "current.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { k: string; t: string });
		expect(entriesAfterSkip.filter((e) => e.t.includes("[STAGE] Background stage aborted"))).toHaveLength(1);

		await h.emit("session_shutdown");
	});

	it("prioritizes /resume ahead of /reset when autocompleting /res while keeping exact /reset first", async () => {
		const provider = new CombinedAutocompleteProvider([...BUILTIN_SLASH_COMMANDS], process.cwd());
		const controller = new AbortController();

		const resSuggestions = await provider.getSuggestions(["/res"], 0, 4, { signal: controller.signal });
		const resNames = (resSuggestions?.items ?? []).map((item) => item.value);
		expect(resNames.indexOf("resume")).toBeGreaterThanOrEqual(0);
		expect(resNames.indexOf("reset")).toBeGreaterThan(resNames.indexOf("resume"));

		const exactReset = await provider.getSuggestions(["/reset"], 0, 6, { signal: controller.signal });
		expect(exactReset?.items[0]?.value).toBe("reset");
	});

	it("correlates PREWARM to next TURN, retries aborted resume pre-warm only on unparked aborted turns, logs pw_head_mismatch, and keeps cross-turn redundancy warn-only", async () => {
		const sessionFile = join(tempAgentDir, "session-corr.jsonl");
		let resolveInitialPrewarm!: (ok: boolean) => void;
		const h = createFakeExtensionHarness({
			sessionFile,
			contextTokens: 80_000,
			contextWindow: 262_144,
			branchEntries: [
				{
					id: "e1",
					parentId: null,
					type: "message",
					message: { role: "user", content: [{ type: "text", text: "prior turn" }] },
				},
				{
					id: "e2",
					parentId: "e1",
					type: "message",
					message: {
						role: "assistant",
						content: [{ type: "text", text: "prior answer" }],
						// Historical persisted 99.8% KV hit must NOT trick session_resume retry into thinking live VRAM is hot!
						usage: { input: 100, output: 120, cacheRead: 66_000, cacheWrite: 0 },
					},
				},
			],
		});

		// Enable watchdog=auto to prove cross-turn redundancy never auto-aborts a turn
		h.prewarmLivePrefix
			.mockImplementationOnce(() => {
				h.setStagedStatus({
					prewarmInFlight: true,
					lastPrewarmSource: "session_resume",
					lastPrewarmTokens: 66_100,
				});
				return new Promise<boolean>((resolve) => {
					resolveInitialPrewarm = resolve;
				});
			})
			.mockImplementationOnce(async () => {
				h.setStagedStatus({
					prewarmInFlight: false,
					lastPrewarmSeq: 2,
					lastPrewarmSource: "session_resume",
					lastPrewarmOutcome: "parked",
					lastPrewarmTokens: 66_100,
					lastPrewarmDurationMs: 420,
				});
				return true;
			});

		await h.emit("session_start");
		await h.runCommand("porkipi", "watchdog auto");
		expect(h.prewarmLivePrefix).toHaveBeenCalledTimes(1);

		// User starts typing/submitting Turn 1 before resume pre-warm finishes -> pre-warm aborts
		await h.emit("before_agent_start", { systemPrompt: "Base prompt" });
		resolveInitialPrewarm(false);
		await Promise.resolve();
		await Promise.resolve();

		// User cancels Turn 1 mid-prefill (stopReason = "aborted", 0 KV verified)
		await h.emit("before_provider_request", {});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "aborted",
				content: [],
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			},
		});
		await h.emit("agent_settled");
		await Promise.resolve();
		await Promise.resolve();

		// agent_settled retries session_resume pre-warm once because Turn 1 aborted before parking the prefix
		expect(h.prewarmLivePrefix).toHaveBeenCalledTimes(2);
		expect(h.prewarmLivePrefix).toHaveBeenLastCalledWith({ delayMs: 650, source: "session_resume" });

		// Now run a completed Turn 2 with server think/visible DFlash span timings + reasoning scratchpad
		const scratchpad = [
			"First we inspected packages/coding-agent/src/core/agent-session.ts around line 3590 to trace staged compaction resolution.",
			"Next we verified that wasStagedPrewarmedHeadId must match currentHeadId before marking prewarmedAtSwap true during instant cutover.",
			"Finally we confirmed that post_compact prewarmLivePrefix schedules an idle maxTokens 1 request when no queued messages remain.",
			"Therefore the root cause of stale swap pre-warms is head advancement between post-stage pre-warm and auto-compaction trigger.",
		].join(" ");
		await h.emit("before_provider_request", {});
		await h.emit("message_update", {
			assistantMessageEvent: { type: "thinking_delta", delta: scratchpad },
		});
		await h.emit("message_update", {
			assistantMessageEvent: { type: "text_delta", delta: "Implemented the fix cleanly." },
		});
		await h.emit("provider_stream_event", {
			data: {
				timings: {
					prompt_n: 90,
					prompt_reused_n: 66_100,
					predicted_n: 240,
					reasoning_n: 160,
					predicted_ms: 6_000,
					predicted_per_second: 40.0,
					ttft_ms: 480,
					dflash_rounds: 60,
					dflash_drafted: 480,
					dflash_accepted: 180,
					dflash_think_rounds: 48,
					dflash_think_drafted: 384,
					dflash_think_accepted: 112,
					think_decode_ms: 4_600,
					dflash_vis_rounds: 12,
					dflash_vis_drafted: 96,
					dflash_vis_accepted: 68,
					vis_decode_ms: 1_400,
				},
			},
		});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "stop",
				content: [{ type: "text", text: "Implemented the fix cleanly." }],
				usage: { input: 90, output: 240, cacheRead: 66_100, cacheWrite: 0 },
			},
		});
		await h.emit("agent_settled");
		// Completed turn must NOT schedule any further prewarmLivePrefix retry
		expect(h.prewarmLivePrefix).toHaveBeenCalledTimes(2);

		// Turn 3 re-derives the exact same scratchpad under watchdog=auto -> warn-only ALERT + th_dup, zero ctx.abort()!
		await h.emit("before_provider_request", {});
		await h.emit("message_update", {
			assistantMessageEvent: { type: "thinking_delta", delta: `${scratchpad} Checking one extra line.` },
		});
		expect(h.abort).not.toHaveBeenCalled();
		await h.emit("message_update", {
			assistantMessageEvent: { type: "text_delta", delta: "Verified." },
		});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "stop",
				content: [{ type: "text", text: "Verified." }],
				usage: { input: 40, output: 180, cacheRead: 66_430, cacheWrite: 0 },
			},
		});

		// session_compact with prewarmHeadMismatch=true logs pw_head_mismatch
		await h.emit("session_compact", {
			reason: "threshold",
			willRetry: false,
			stageResolution: "instant",
			prewarmedAtSwap: false,
			prewarmHeadMismatch: true,
			prewarmScheduled: true,
			compactionEntry: {
				id: "cmp-head-mismatch",
				tokensBefore: 184_000,
				firstKeptEntryId: "e2",
				summary: "Instant swap with head mismatch",
			},
		});

		const records = readFileSync(join(tempAgentDir, "porkipi-worklog", "current.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { k: string; t: string; m?: Record<string, any> });

		const turnRecords = records.filter((r) => r.k === "TURN");
		expect(turnRecords.length).toBeGreaterThanOrEqual(2);
		const turn2 = turnRecords[0];
		expect(turn2.m?.pw_src).toBe("session_resume");
		expect(turn2.m?.pw_ok).toBe("parked");
		expect(turn2.m?.kv).toBeGreaterThan(99);
		expect(turn2.m?.df_th).toBeCloseTo((112 + 48) / 48, 2);
		expect(turn2.m?.df_vis).toBeCloseTo((68 + 12) / 12, 2);
		expect(turn2.m?.a_th).toBeLessThan(turn2.m?.a_vis);
		expect(turn2.m?.tps_th).toBeGreaterThan(30);
		expect(turn2.m?.tps_vis).toBeGreaterThan(50);

		const turn3 = turnRecords[1];
		expect(turn3.m?.th_dup).toBeGreaterThanOrEqual(70);
		expect(records.some((r) => r.k === "ALERT" && r.t.includes("Cross-turn reasoning redundancy"))).toBe(true);
		expect(records.some((r) => r.k === "COMPACT" && r.t.includes("pw_head_mismatch"))).toBe(true);

		// Verify post_stage pre-warm during bash does NOT mis-correlate onto a pre-swap live turn,
		// and instead correlates onto the post-swap turn after session_compact(prewarmedAtSwap=true).
		h.setStagedStatus({
			lastPrewarmSeq: 3,
			lastPrewarmSource: "post_stage",
			lastPrewarmOutcome: "parked",
			lastPrewarmTokens: 28_000,
			lastPrewarmDurationMs: 310,
		});
		await h.emit("before_provider_request", {});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "stop",
				content: [{ type: "text", text: "Pre-swap live turn." }],
				usage: { input: 35, output: 40, cacheRead: 66_600, cacheWrite: 0 },
			},
		});
		await h.emit("session_compact", {
			reason: "threshold",
			willRetry: false,
			stageResolution: "instant",
			prewarmedAtSwap: true,
			prewarmHeadMismatch: false,
			prewarmScheduled: false,
			compactionEntry: {
				id: "cmp-swap-ok",
				tokensBefore: 184_000,
				firstKeptEntryId: "e2",
				summary: "Exact head instant swap",
			},
		});
		// Aborted thinking turn right after swap must NOT overwrite previousTurnThinkingText with partial scratchpad
		const freshProblemScratchpad = [
			"Checking a brand new subsystem in packages/tui/src/autocomplete.ts to inspect prefix ranking behavior across slash commands.",
			"Next we trace how fuzzy score weights interact with exact prefix prioritization when multiple commands share three characters.",
			"Then we verify cursor column clamping when tab completion replaces a short prefix with a longer command token in place.",
			"Finally we confirm unit test assertions cover exact match preservation alongside prefix ordering overrides.",
		].join(" ");
		await h.emit("before_provider_request", {});
		await h.emit("message_update", {
			assistantMessageEvent: { type: "thinking_delta", delta: freshProblemScratchpad },
		});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "aborted",
				content: [],
				usage: { input: 20, output: 90, cacheRead: 28_000, cacheWrite: 0 },
			},
		});
		// Immediate retry of the same fresh problem succeeds with zero false-positive redundancy alert
		const alertCountBeforeRetry = readFileSync(join(tempAgentDir, "porkipi-worklog", "current.jsonl"), "utf8")
			.trim()
			.split("\n")
			.filter((l) => (JSON.parse(l) as { k: string }).k === "ALERT").length;
		await h.emit("before_provider_request", {});
		await h.emit("message_update", {
			assistantMessageEvent: { type: "thinking_delta", delta: freshProblemScratchpad },
		});
		await h.emit("message_end", {
			message: {
				role: "assistant",
				stopReason: "stop",
				content: [{ type: "text", text: "Post-swap retry done." }],
				usage: { input: 25, output: 95, cacheRead: 28_020, cacheWrite: 0 },
			},
		});

		const finalRecords = readFileSync(join(tempAgentDir, "porkipi-worklog", "current.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { k: string; t: string; m?: Record<string, any> });
		const finalTurns = finalRecords.filter((r) => r.k === "TURN");
		// finalTurns: [turn2, turn3, preSwapTurn, postSwapAbortedTurn, postSwapRetryTurn]
		expect(finalTurns[2].m?.pw_src).toBeUndefined();
		expect(finalTurns[3].m?.pw_src).toBe("post_stage");
		expect(finalTurns[3].m?.pw_ok).toBe("parked");
		expect(finalTurns[4].m?.th_dup).toBeUndefined();
		expect(finalRecords.filter((r) => r.k === "ALERT")).toHaveLength(alertCountBeforeRetry);

		await h.emit("session_shutdown");
	});
});
