import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent } from "@earendil-works/pi-agent-core";
import { type AssistantMessage, createAssistantMessageEventStream, getModel } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentSession } from "../src/core/agent-session.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
	RegisteredCommand,
	SessionRetryPolicyOverride,
	TerminalInputHandler,
} from "../src/core/extensions/types.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import {
	buildGoalSystemSection,
	computeGoalBackoffMs,
	computeSubprocessPollDelayMs,
	createGoalCheckpoint,
	extractCommandLogPath,
	GOAL_DEFAULT_MAX_CYCLES,
	GOAL_MIN_MAX_RETRIES,
	GOAL_MIN_MAX_RETRY_DELAY_MS,
	GOAL_RETRY_OVERRIDE,
	GoalStore,
	isPidAlive,
	parseDurationMs,
	parseGoalDirectives,
	parseGoalResumeArgs,
	parseGoalStartArgs,
	probeGoalSubprocesses,
	readLogTail,
	upsertGoalSubprocess,
} from "../src/extensions/porkipi/goal-store.ts";
import porkipiExtension from "../src/extensions/porkipi/index.ts";
import { createModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";
import { createTestResourceLoader } from "./utilities.ts";

type GenericHandler = (event: unknown, ctx: ExtensionContext) => unknown;

function makeAssistantMessage(overrides: Partial<AssistantMessage> = {}): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text: "ok" }],
		api: "openai-completions",
		provider: "pgx",
		model: "muse-glimmer-1.5",
		usage: {
			input: 100,
			output: 20,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 120,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
		...overrides,
	};
}

interface GoalHarnessOptions {
	sessionId?: string;
	contextPercent?: number;
	compactImpl?: (opts?: {
		onComplete?: (r: { estimatedTokensAfter?: number }) => void;
		onError?: (err: Error) => void;
	}) => void;
}

function createGoalExtensionHarness(cwd: string, options: GoalHarnessOptions = {}) {
	const handlers = new Map<string, GenericHandler[]>();
	const commands = new Map<string, Omit<RegisteredCommand, "name">>();
	const widgets = new Map<string, { component?: { render(width: number): string[] } }>();
	const notifications: Array<{ message: string; level: string }> = [];
	const sentUserMessages: Array<{ content: string; options?: unknown }> = [];
	const retryOverrides: Array<SessionRetryPolicyOverride | undefined> = [];
	const terminalInputHandlers = new Set<TerminalInputHandler>();
	const plainTheme = {
		fg: (_c: string, text: string) => text,
		bg: (_c: string, text: string) => text,
		bold: (text: string) => text,
	};

	const ui = {
		notify: vi.fn((message: string, level = "info") => {
			notifications.push({ message, level });
		}),
		setFooter: vi.fn(),
		setHiddenThinkingLabel: vi.fn(),
		setWorkingMessage: vi.fn(),
		onTerminalInput: vi.fn((handler: TerminalInputHandler) => {
			terminalInputHandlers.add(handler);
			return () => {
				terminalInputHandlers.delete(handler);
			};
		}),
		setWidget: vi.fn((id: string, factory: unknown) => {
			if (!factory) {
				widgets.delete(id);
				return;
			}
			const component =
				typeof factory === "function"
					? (factory as (t: unknown, thm: typeof plainTheme) => { render(width: number): string[] })(
							{ requestRender: vi.fn() },
							plainTheme,
						)
					: undefined;
			widgets.set(id, { component });
		}),
	};

	let idle = true;
	let pendingMessages = false;
	let contextPercent = options.contextPercent ?? 7.6;
	const sessionId = options.sessionId ?? "sess-goal-test";
	const compactFn =
		options.compactImpl ??
		((opts?: { onComplete?: (r: { estimatedTokensAfter?: number }) => void }) => {
			opts?.onComplete?.({ estimatedTokensAfter: 10_000 });
		});

	const ctx = {
		ui,
		hasUI: true,
		cwd,
		sessionManager: {
			getSessionId: () => sessionId,
			getSessionFile: () => undefined,
			getBranch: () => [],
			getEntries: () => [],
			getLeafId: () => null,
		},
		modelRegistry: {},
		model: {
			provider: "pgx",
			id: "muse-glimmer-1.5",
			contextWindow: 262_144,
			reasoning: true,
			cost: { input: 0, output: 0 },
		},
		isIdle: () => idle,
		abort: vi.fn(),
		hasPendingMessages: () => pendingMessages,
		shutdown: vi.fn(),
		getContextUsage: () => ({
			tokens: Math.round((262_144 * contextPercent) / 100),
			contextWindow: 262_144,
			percent: contextPercent,
		}),
		compact: vi.fn(compactFn),
		setRetryPolicyOverride: vi.fn((override: SessionRetryPolicyOverride | undefined) => {
			retryOverrides.push(override);
		}),
		getSystemPrompt: () => "Base system prompt",
		waitForIdle: vi.fn(async () => {}),
		newSession: vi.fn(async () => ({ cancelled: false })),
		fork: vi.fn(async () => ({ cancelled: false })),
		navigateTree: vi.fn(async () => ({ cancelled: false })),
		switchSession: vi.fn(async () => ({ cancelled: false })),
		reload: vi.fn(async () => {}),
	} as unknown as ExtensionCommandContext;

	const api: Partial<ExtensionAPI> = {
		on: ((event: string, handler: GenericHandler) => {
			const list = handlers.get(event) ?? [];
			list.push(handler);
			handlers.set(event, list);
			return () => {};
		}) as ExtensionAPI["on"],
		registerCommand: (name: string, cmd: Omit<RegisteredCommand, "name">) => {
			commands.set(name, cmd);
		},
		registerToolRenderer: vi.fn(),
		getThinkingLevel: () => "high",
		setThinkingLevel: vi.fn(),
		getActiveTools: () => ["read", "bash", "edit", "write"],
		getSessionName: () => undefined,
		sendUserMessage: vi.fn((content: string, sendOptions?: unknown) => {
			sentUserMessages.push({ content, options: sendOptions });
		}),
	};

	porkipiExtension(api as ExtensionAPI);

	const emit = async (eventName: string, event: unknown = {}): Promise<unknown> => {
		const list = handlers.get(eventName) ?? [];
		let lastResult: unknown;
		for (const fn of list) {
			lastResult = await fn(event, ctx as ExtensionContext);
		}
		return lastResult;
	};

	const emitTerminalInput = (data: string): { consume?: boolean; data?: string } | undefined => {
		for (const handler of terminalInputHandlers) {
			const res = handler(data);
			if (res) return res;
		}
		return undefined;
	};

	return {
		ctx,
		commands,
		widgets,
		notifications,
		sentUserMessages,
		retryOverrides,
		emit,
		emitTerminalInput,
		setIdle: (v: boolean) => {
			idle = v;
		},
		setPendingMessages: (v: boolean) => {
			pendingMessages = v;
		},
		setContextPercent: (v: number) => {
			contextPercent = v;
		},
	};
}

describe("GoalStore and pure Goal Mode helpers", () => {
	let tempRoot: string;

	beforeEach(() => {
		tempRoot = mkdtempSync(join(tmpdir(), "porkipi-goal-store-"));
	});

	afterEach(() => {
		rmSync(tempRoot, { recursive: true, force: true });
	});

	it("parses durations (including spaces), /goal start/resume flags, directives, and shell log paths", () => {
		expect(parseDurationMs("4h")).toBe(14_400_000);
		expect(parseDurationMs("1 h")).toBe(3_600_000);
		expect(parseDurationMs("30 min")).toBe(1_800_000);
		expect(parseDurationMs("1h 30m")).toBe(5_400_000);
		expect(parseDurationMs("45s")).toBe(45_000);
		expect(parseDurationMs("0")).toBe(0);
		expect(parseDurationMs("unlimited")).toBe(0);
		expect(parseDurationMs("bad")).toBeUndefined();
		expect(parseDurationMs("1 h bad")).toBeUndefined();

		expect(
			parseGoalStartArgs('--budget 2h30m --max-cycles 40 --verify "npm test" Redesign car asset to AAA'),
		).toEqual({
			objective: "Redesign car asset to AAA",
			budgetMs: 9_000_000,
			maxCycles: 40,
			verifyCommand: "npm test",
		});
		expect(parseGoalStartArgs("--budget nope Redesign").error).toContain("Invalid --budget");
		expect(parseGoalStartArgs("--max-cycles abc Redesign").error).toContain("Invalid --max-cycles");

		expect(parseGoalResumeArgs("--budget 2h --max-cycles 50 tighten lighting")).toEqual({
			budgetMs: 7_200_000,
			maxCycles: 50,
			extraGuidance: "tighten lighting",
		});
		expect(parseGoalResumeArgs("--budget nope").error).toContain("Invalid --budget");

		const directives = parseGoalDirectives(
			'Iterated mesh.\n<GOAL_ARTIFACT>assets/car_v4.glb</GOAL_ARTIFACT>\n<GOAL_NOTE>Refined wheel arches</GOAL_NOTE>\n<GOAL_WAIT pid="48120" log="/tmp/agy-car.log">Waiting for agy bake</GOAL_WAIT>',
		);
		expect(directives.artifact).toBe("assets/car_v4.glb");
		expect(directives.note).toBe("Refined wheel arches");
		expect(directives.wait).toEqual({
			pid: 48120,
			logPath: "/tmp/agy-car.log",
			reason: "Waiting for agy bake",
		});
		expect(parseGoalDirectives("Done!\n<GOAL_COMPLETE>AAA quality verified</GOAL_COMPLETE>").completeSummary).toBe(
			"AAA quality verified",
		);

		expect(extractCommandLogPath("nohup agy -p 'bake' > /tmp/agy.log 2>&1 &")).toBe("/tmp/agy.log");
		expect(extractCommandLogPath("python train.py 2>&1 | tee -a logs/train.out")).toBe("logs/train.out");
		expect(extractCommandLogPath("echo hi > /dev/null 2>&1")).toBeUndefined();
	});

	it("computes bounded exponential backoff + jitter and keeps system prompt KV-cache static", () => {
		expect(computeGoalBackoffMs(1, { random: () => 1 })).toBe(3_000);
		expect(computeGoalBackoffMs(2, { random: () => 1 })).toBe(6_000);
		expect(computeGoalBackoffMs(3, { random: () => 0 })).toBe(9_000); // 12s * 0.75 jitter floor
		expect(computeGoalBackoffMs(10, { random: () => 1 })).toBe(GOAL_MIN_MAX_RETRY_DELAY_MS);
		expect(computeSubprocessPollDelayMs(0)).toBe(5_000);
		expect(computeSubprocessPollDelayMs(1)).toBe(10_000);
		expect(computeSubprocessPollDelayMs(10)).toBe(30_000);

		const goal = createGoalCheckpoint({
			cwd: tempRoot,
			objective: "Achieve AAA sports car render",
			nowMs: 1_700_000_000_000,
		});
		const promptCycle1 = buildGoalSystemSection(goal);
		goal.cycle = 15;
		goal.lastVerifiedArtifact = "renders/v15.png";
		const promptCycle15 = buildGoalSystemSection(goal);
		expect(promptCycle15).toBe(promptCycle1);
	});

	it("resolves relative log paths against baseDir, deduplicates shared logPath, and marks PID-less waits unknown", () => {
		mkdirSync(join(tempRoot, "logs"), { recursive: true });
		writeFileSync(join(tempRoot, "logs", "train.out"), "epoch 1\nepoch 2 complete\n");

		const cp = createGoalCheckpoint({ cwd: tempRoot, objective: "Train LoRA" });
		upsertGoalSubprocess(cp, {
			command: "nohup python train.py > logs/train.out 2>&1 &",
			toolName: "bash",
			logPath: "logs/train.out",
			startedAtMs: 1000,
			updatedAtMs: 1000,
			status: "exited",
		});
		upsertGoalSubprocess(cp, {
			command: "Waiting for training",
			toolName: "detached",
			logPath: join(tempRoot, "logs", "train.out"),
			reason: "Waiting for training",
			startedAtMs: 2000,
			updatedAtMs: 2000,
			status: "running",
		});
		// Deduplicated into one entry despite relative vs absolute path and bash vs detached toolName
		expect(cp.pendingSubprocesses.length).toBe(1);

		const probe = probeGoalSubprocesses(cp.pendingSubprocesses, { baseDir: tempRoot });
		expect(probe.updated[0].status).toBe("unknown");
		expect(probe.summaryLines[0]).toContain("epoch 2 complete");
		expect(readLogTail("logs/train.out", 10, 500, tempRoot)).toContain("epoch 2 complete");
	});

	it("persists checkpoints atomically with mode 0600, rejects malformed numeric fields, and probes real subprocess PID + log tail", async () => {
		const store = new GoalStore(join(tempRoot, "goals"));
		const logPath = join(tempRoot, "agy-subproc.log");
		const child = spawn(
			process.execPath,
			[
				"-e",
				`const fs=require('fs'); fs.appendFileSync(${JSON.stringify(logPath)}, 'step 1\\nstep 2 done\\n'); setTimeout(() => process.exit(0), 250);`,
			],
			{ stdio: "ignore" },
		);
		expect(child.pid).toBeDefined();

		const cp = createGoalCheckpoint({ cwd: tempRoot, objective: "Babysit asset bake" });
		cp.pendingSubprocesses.push({
			pid: child.pid!,
			command: `agy bake > ${logPath}`,
			toolName: "bash",
			logPath,
			startedAtMs: Date.now(),
			updatedAtMs: Date.now(),
			status: "running",
		});
		const savedPath = store.save(cp);
		expect(existsSync(savedPath)).toBe(true);
		expect(statSync(savedPath).mode & 0o777).toBe(0o600);

		const reloaded = store.load(tempRoot);
		expect(reloaded?.id).toBe(cp.id);
		expect(isPidAlive(child.pid!)).toBe(true);

		// Wait for child process to exit, then probe must detect exit and capture log tail
		await new Promise<void>((resolve) => child.once("exit", () => resolve()));
		const probe = probeGoalSubprocesses(reloaded!.pendingSubprocesses, { baseDir: tempRoot });
		expect(probe.active.length).toBe(0);
		expect(probe.newlyExited.length).toBe(1);
		expect(probe.updated[0].status).toBe("exited");
		expect(readLogTail(logPath)).toContain("step 2 done");
		expect(probe.summaryLines[0]).toContain("step 2 done");

		// Corrupt status or missing numeric fields must be rejected cleanly by load()
		writeFileSync(savedPath, JSON.stringify({ ...cp, status: "bogus" }));
		expect(store.load(tempRoot)).toBeUndefined();
		writeFileSync(savedPath, JSON.stringify({ ...cp, transientErrorCount: "bad" }));
		expect(store.load(tempRoot)).toBeUndefined();
	});
});

describe("AgentSession goal-scoped retry policy override", () => {
	let tempDir: string;
	let session: AgentSession | undefined;

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "porkipi-goal-retry-"));
	});

	afterEach(() => {
		session?.dispose();
		session = undefined;
		rmSync(tempDir, { recursive: true, force: true });
	});

	it("survives 6 consecutive bare ECONNRESET errors under GOAL_RETRY_OVERRIDE, preserves unlimited maxRetryDelayMs=0, and restores defaults", async () => {
		let callCount = 0;
		const model = getModel("anthropic", "claude-sonnet-4-6")!;
		const agent = new Agent({
			getApiKey: () => "test-key",
			initialState: { model, systemPrompt: "Test", tools: [] },
			streamFn: () => {
				callCount++;
				const stream = createAssistantMessageEventStream();
				queueMicrotask(() => {
					if (callCount <= 6) {
						const msg = makeAssistantMessage({
							content: [],
							provider: "anthropic",
							api: "anthropic-messages",
							stopReason: "error",
							errorMessage: "terminated: read ECONNRESET",
						});
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "error", reason: "error", error: msg });
					} else {
						const msg = makeAssistantMessage({
							content: [{ type: "text", text: "Recovered after 6 resets" }],
							provider: "anthropic",
							api: "anthropic-messages",
						});
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "stop", message: msg });
					}
				});
				return stream;
			},
		});

		const sessionManager = SessionManager.inMemory();
		const settingsManager = SettingsManager.create(tempDir, tempDir);
		const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
		const modelRegistry = await createModelRegistry(authStorage, tempDir);
		await authStorage.modify("anthropic", async () => ({ type: "api_key", key: "test-key" }));
		settingsManager.applyOverrides({
			retry: {
				enabled: true,
				maxRetries: 2,
				baseDelayMs: 1,
				maxAgentDelayMs: 1000,
				provider: { maxRetryDelayMs: 0 },
			},
		});

		const retryPolicyOverrideRef: { current?: SessionRetryPolicyOverride } = {};
		session = new AgentSession({
			agent,
			sessionManager,
			settingsManager,
			cwd: tempDir,
			modelRuntime: getModelRuntime(modelRegistry),
			resourceLoader: createTestResourceLoader(),
			retryPolicyOverrideRef,
		});

		expect(session.getEffectiveRetrySettings().maxRetries).toBe(2);
		session.setRetryPolicyOverride(GOAL_RETRY_OVERRIDE);
		expect(session.getEffectiveRetrySettings().maxRetries).toBe(GOAL_MIN_MAX_RETRIES);
		expect(session.getEffectiveRetrySettings().maxAgentDelayMs).toBe(GOAL_MIN_MAX_RETRY_DELAY_MS);
		// maxRetryDelayMs: 0 means unlimited and must not be clobbered to 120_000
		expect(agent.maxRetryDelayMs).toBe(0);
		expect(retryPolicyOverrideRef.current).toEqual(GOAL_RETRY_OVERRIDE);

		await session.prompt("Keep running the car redesign loop");
		expect(callCount).toBe(7);

		session.setRetryPolicyOverride(undefined);
		expect(session.getEffectiveRetrySettings().maxRetries).toBe(2);
		expect(retryPolicyOverrideRef.current).toBeUndefined();
	});
});

describe("PorkiPi /goal extension end-to-end hardening", () => {
	let tempRoot: string;
	let agentDir: string;
	let workspaceDir: string;
	const activeHarnesses: Array<ReturnType<typeof createGoalExtensionHarness>> = [];

	const makeHarness = (opts?: GoalHarnessOptions) => {
		const h = createGoalExtensionHarness(workspaceDir, opts);
		activeHarnesses.push(h);
		return h;
	};

	beforeEach(() => {
		tempRoot = mkdtempSync(join(tmpdir(), "porkipi-goal-ext-"));
		agentDir = join(tempRoot, "agent");
		workspaceDir = join(tempRoot, "workspace");
		mkdirSync(agentDir, { recursive: true });
		mkdirSync(workspaceDir, { recursive: true });
		vi.stubEnv("PI_CODING_AGENT_DIR", agentDir);
	});

	afterEach(async () => {
		while (activeHarnesses.length > 0) {
			const h = activeHarnesses.pop()!;
			await h.emit("session_shutdown");
		}
		vi.useRealTimers();
		vi.unstubAllEnvs();
		rmSync(tempRoot, { recursive: true, force: true });
	});

	it("survives 5 consecutive ECONNRESET errors on agent_settled without aborting and completes on <GOAL_COMPLETE>", async () => {
		vi.useFakeTimers();
		const harness = makeHarness();
		await harness.emit("session_start", { reason: "startup" });

		const goalCmd = harness.commands.get("goal");
		expect(goalCmd).toBeDefined();
		await goalCmd!.handler("--budget 4h Redesign sports car asset to AAA quality", harness.ctx);

		expect(harness.retryOverrides.at(-1)).toEqual(GOAL_RETRY_OVERRIDE);
		expect(harness.sentUserMessages.length).toBe(1);
		expect(harness.sentUserMessages[0].content).toContain("GOAL START");

		// Simulate 5 consecutive transient ECONNRESET drops
		for (let i = 1; i <= 5; i++) {
			await harness.emit("before_agent_start", { systemPrompt: "Base" });
			await harness.emit("message_end", {
				message: makeAssistantMessage({
					content: [],
					stopReason: "error",
					errorMessage: "terminated: read ECONNRESET",
				}),
			});
			await harness.emit("agent_settled", { aborted: false });

			// Goal must remain active and schedule a recovery prompt
			const saved = new GoalStore(join(agentDir, "goals")).load(workspaceDir);
			expect(saved?.status).toBe("active");
			expect(saved?.transientErrorCount).toBe(i);

			const prevSent = harness.sentUserMessages.length;
			await vi.advanceTimersByTimeAsync(125_000);
			expect(harness.sentUserMessages.length).toBe(prevSent + 1);
			expect(harness.sentUserMessages.at(-1)?.content).toContain(`reset #${i}`);
		}

		// Final turn succeeds with <GOAL_ARTIFACT> and <GOAL_COMPLETE>
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("message_end", {
			message: makeAssistantMessage({
				content: [
					{
						type: "text",
						text: "<GOAL_ARTIFACT>assets/sports_car_aaa.glb</GOAL_ARTIFACT>\n<GOAL_COMPLETE>All PBR channels verified at AAA quality</GOAL_COMPLETE>",
					},
				],
			}),
		});
		await harness.emit("agent_settled", { aborted: false });

		const finalSaved = new GoalStore(join(agentDir, "goals")).load(workspaceDir);
		expect(finalSaved?.status).toBe("completed");
		expect(finalSaved?.transientErrorCount).toBe(5);
		expect(finalSaved?.lastVerifiedArtifact).toBe("assets/sports_car_aaa.glb");
		expect(harness.retryOverrides.at(-1)).toBeUndefined();
	});

	it("fails cleanly on non-retryable auth/4xx and context overflow errors, and pauses on missing assistant message", async () => {
		const harness = makeHarness();
		await harness.emit("session_start", { reason: "startup" });
		await harness.commands.get("goal")!.handler("Refine shaders", harness.ctx);

		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("message_end", {
			message: makeAssistantMessage({
				content: [],
				stopReason: "error",
				errorMessage: "401 Unauthorized: invalid API key",
			}),
		});
		await harness.emit("agent_settled", { aborted: false });

		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("failed");
		expect(harness.retryOverrides.at(-1)).toBeUndefined();

		// Context overflow with retryable-looking wording must NOT loop
		await harness.commands.get("goal")!.handler("Refine textures", harness.ctx);
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("message_end", {
			message: makeAssistantMessage({
				content: [],
				stopReason: "error",
				errorMessage: "prompt is too long: 270000 tokens > 262144 maximum (500 internal error)",
			}),
		});
		await harness.emit("agent_settled", { aborted: false });
		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("failed");

		// Missing assistant message on non-aborted settle pauses safely instead of spinning
		await harness.commands.get("goal")!.handler("Refine lighting", harness.ctx);
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("agent_settled", { aborted: false });
		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("paused");
	});

	it("checkpoints before agy bash wait, polls detached <GOAL_WAIT> with backoff, wakes on exit, and supports Esc pause", async () => {
		vi.useFakeTimers();
		const logPath = join(workspaceDir, "agy-wait.log");
		writeFileSync(logPath, "agy bake: 50% complete\n");

		const harness = makeHarness();
		await harness.emit("session_start", { reason: "startup" });
		await harness.commands.get("goal")!.handler("Run agy texture pass until clean", harness.ctx);

		// 1. Checkpointing happens BEFORE bash finishes
		await harness.emit("tool_execution_start", {
			toolCallId: "call-agy-1",
			toolName: "bash",
			args: { command: `nohup agy -p "bake textures" > ${logPath} 2>&1 &` },
		});
		const preWaitSaved = new GoalStore(join(agentDir, "goals")).load(workspaceDir);
		expect(preWaitSaved?.pendingSubprocesses.some((p) => p.logPath === logPath && p.status === "running")).toBe(true);

		await harness.emit("tool_execution_end", { toolCallId: "call-agy-1", toolName: "bash" });

		// 2. Agent yields with <GOAL_WAIT> referencing a fake PID that exits on poll #2
		let alive = true;
		const originalKill = process.kill.bind(process);
		const killSpy = vi.spyOn(process, "kill").mockImplementation(((pid: number, sig?: number | NodeJS.Signals) => {
			if (pid === 999991 && sig === 0) {
				if (alive) return true;
				throw Object.assign(new Error("ESRCH"), { code: "ESRCH" });
			}
			return originalKill(pid, sig);
		}) as typeof process.kill);

		try {
			const sentBeforeWait = harness.sentUserMessages.length;
			await harness.emit("before_agent_start", { systemPrompt: "Base" });
			await harness.emit("message_end", {
				message: makeAssistantMessage({
					content: [
						{
							type: "text",
							text: `<GOAL_WAIT pid="999991" log="${logPath}">Waiting for agy texture bake</GOAL_WAIT>`,
						},
					],
				}),
			});
			await harness.emit("agent_settled", { aborted: false });

			// Deduplicated with the bash entry sharing the same logPath
			expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.pendingSubprocesses.length).toBe(1);

			// Poll #1 (5s): still alive -> model connection remains closed (no prompt sent)
			await vi.advanceTimersByTimeAsync(5_000);
			expect(harness.sentUserMessages.length).toBe(sentBeforeWait);

			// Subprocess writes completion line and exits before poll #2 (10s)
			writeFileSync(logPath, "agy bake: 100% complete\noutput: assets/car_tex.glb\n");
			alive = false;
			await vi.advanceTimersByTimeAsync(10_000);

			expect(harness.sentUserMessages.length).toBe(sentBeforeWait + 1);
			const wakePrompt = harness.sentUserMessages.at(-1)!.content;
			expect(wakePrompt).toContain("GOAL SUBPROCESS COMPLETE");
			expect(wakePrompt).toContain("assets/car_tex.glb");

			// 3. Pressing Esc during a subsequent recovery backoff pauses the active goal cleanly
			await harness.emit("before_agent_start", { systemPrompt: "Base" });
			await harness.emit("message_end", {
				message: makeAssistantMessage({
					content: [],
					stopReason: "error",
					errorMessage: "terminated: read ECONNRESET",
				}),
			});
			await harness.emit("agent_settled", { aborted: false });
			expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("active");

			const escRes = harness.emitTerminalInput("\x1b");
			expect(escRes?.consume).toBe(true);
			expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("paused");
		} finally {
			killSpy.mockRestore();
		}
	});

	it("resumes existing goal checkpoint on Option+M force-push after abort instead of restarting", async () => {
		const harness = makeHarness();
		await harness.emit("session_start", { reason: "startup" });
		await harness.commands.get("goal")!.handler("Refine car body mesh", harness.ctx);
		const initialGoalId = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!.id;

		// Complete cycle 1 with an artifact
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("message_end", {
			message: makeAssistantMessage({
				content: [
					{
						type: "text",
						text: "<GOAL_ARTIFACT>assets/car_v1.glb</GOAL_ARTIFACT>\n<GOAL_NOTE>Base mesh sculpted</GOAL_NOTE>",
					},
				],
			}),
		});
		await harness.emit("agent_settled", { aborted: false });

		// Cycle 2 gets aborted (e.g. Esc or Force-Push pre-abort)
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("agent_settled", { aborted: true });
		const paused = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!;
		expect(paused.status).toBe("paused");
		expect(paused.id).toBe(initialGoalId);
		expect(paused.cycle).toBe(2);
		expect(paused.lastVerifiedArtifact).toBe("assets/car_v1.glb");

		// Force-push input detects existing checkpoint and resumes it instead of starting a new goal
		const inputResult = (await harness.emit("input", {
			text: "also sharpen the front splitter",
			source: "interactive",
			forcePush: true,
		})) as { action?: string; text?: string } | undefined;
		expect(inputResult?.action).toBe("transform");
		expect(inputResult?.text).toContain("GOAL RESUMED VIA FORCE-PUSH");
		expect(inputResult?.text).toContain(initialGoalId);
		expect(inputResult?.text).toContain("assets/car_v1.glb");
		expect(inputResult?.text).toContain("also sharpen the front splitter");

		const resumed = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!;
		expect(resumed.status).toBe("active");
		expect(resumed.id).toBe(initialGoalId);
		expect(resumed.cycle).toBe(2);
		expect(harness.retryOverrides.at(-1)).toEqual(GOAL_RETRY_OVERRIDE);

		// Explicit /goal stop cancels cleanly
		await harness.commands.get("goal")!.handler("stop", harness.ctx);
		const cancelled = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!;
		expect(cancelled.status).toBe("cancelled");
		expect(harness.retryOverrides.at(-1)).toBeUndefined();
	});

	it("avoids mid-task auto-compact deadlock, pauses on cancelled compaction, and resumes after manual /compact", async () => {
		vi.useFakeTimers();
		let compactCallbacks:
			| { onComplete?: (r: { estimatedTokensAfter?: number }) => void; onError?: (err: Error) => void }
			| undefined;

		const harness = makeHarness({
			contextPercent: 75,
			compactImpl: (opts) => {
				compactCallbacks = opts;
			},
		});
		await harness.emit("session_start", { reason: "startup" });
		await harness.commands.get("goal")!.handler("Polish interior trim", harness.ctx);

		// Case 1: turn_end sets pendingMidTaskAutoCompact, but context drops below threshold before agent_settled
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("turn_end", { toolResults: [{ toolCallId: "t1" }] });
		harness.setContextPercent(20);
		await harness.emit("agent_settled", { aborted: true });
		// Because auto-compact did NOT start, aborted turn must pause cleanly instead of deadlocking active
		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("paused");

		// Case 2: auto-compact starts and user presses Esc -> Compaction cancelled pauses the goal instead of restarting
		await harness.commands.get("goal")!.handler("resume", harness.ctx);
		harness.setContextPercent(75);
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("turn_end", { toolResults: [{ toolCallId: "t2" }] });
		await harness.emit("agent_settled", { aborted: true });
		expect(compactCallbacks).toBeDefined();
		compactCallbacks?.onError?.(new Error("Compaction cancelled"));
		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("paused");

		// Case 3: Manual /compact during an active goal continuation resumes the goal once session_compact completes
		harness.setContextPercent(30);
		await harness.commands.get("goal")!.handler("resume", harness.ctx);
		await harness.emit("before_agent_start", { systemPrompt: "Base" });
		await harness.emit("message_end", { message: makeAssistantMessage() });
		await harness.emit("agent_settled", { aborted: false });
		const sentBeforeManualCompact = harness.sentUserMessages.length;

		await harness.emit("session_before_compact", {
			reason: "manual",
			preparation: {
				tokensBefore: 60_000,
				messagesToSummarize: [],
				turnPrefixMessages: [],
				isSplitTurn: false,
				settings: { keepRecentTokens: 10_000 },
			},
		});
		await harness.emit("session_compact", {
			reason: "manual",
			compactionEntry: { id: "c1", firstKeptEntryId: "k1", tokensBefore: 60_000, summary: "compacted" },
		});
		await vi.advanceTimersByTimeAsync(500);
		expect(harness.sentUserMessages.length).toBe(sentBeforeManualCompact + 1);
	});

	it("auto-extends exhausted maxCycles on /goal resume and does not clobber another live tab's active goal", async () => {
		const tab1 = makeHarness({ sessionId: "tab-1" });
		await tab1.emit("session_start", { reason: "startup" });
		await tab1.commands.get("goal")!.handler("--max-cycles 1 Quick check", tab1.ctx);

		// Tab 2 opens in the SAME workspace while Tab 1's goal is active: must NOT overwrite Tab 1's active status
		const tab2 = makeHarness({ sessionId: "tab-2" });
		await tab2.emit("session_start", { reason: "startup" });
		expect(new GoalStore(join(agentDir, "goals")).load(workspaceDir)?.status).toBe("active");

		// Tab 1 hits maxCycles (1) and pauses
		await tab1.emit("before_agent_start", { systemPrompt: "Base" });
		await tab1.emit("message_end", { message: makeAssistantMessage() });
		await tab1.emit("agent_settled", { aborted: false });
		const paused = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!;
		expect(paused.status).toBe("paused");
		expect(paused.maxCycles).toBe(1);

		// Plain /goal resume auto-extends maxCycles so it does not immediately re-pause
		await tab1.commands.get("goal")!.handler("resume", tab1.ctx);
		const resumed = new GoalStore(join(agentDir, "goals")).load(workspaceDir)!;
		expect(resumed.status).toBe("active");
		expect(resumed.maxCycles).toBe(1 + GOAL_DEFAULT_MAX_CYCLES);
	});
});
