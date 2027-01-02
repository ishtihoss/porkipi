/**
 * Built-in PorkiPi HUD & Local PGX / Muse Power Extension.
 *
 * Adds PorkiCoder's Matrix cyberpunk telemetry footer, rolling 3-line live thinking
 * ticker, reasoning-loop & stall watchdog, per-turn `@low/@med/@high/@xhigh` thinking
 * effort shorthand, smart tool-result context hygiene with temp-file spill, and `/prune`
 * context weight inspector — while keeping `~/.pi/agent/settings.json` and `clean-harness.ts`
 * completely untouched.
 */

import { execFile } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { readdir, readFile, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import { getCurrentSystemMessage, getSystemMessageText, isRetryableNetworkError } from "@earendil-works/pi-ai";
import {
	type AssistantMessage,
	isContextOverflow,
	isRetryableAssistantError,
	type SystemMessage,
} from "@earendil-works/pi-ai/compat";
import {
	type AutocompleteItem,
	type Component,
	Editor,
	type EditorTheme,
	type Focusable,
	matchesKey,
	Text,
	truncateToWidth,
	visibleWidth,
} from "@earendil-works/pi-tui";
import { getAgentDir } from "../../config.ts";
import type {
	BackgroundStageAbortReason,
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
} from "../../core/extensions/types.ts";
import { createLocalBashOperations } from "../../core/tools/bash.ts";
import { formatCwdForFooter, formatTokens } from "../../modes/interactive/components/footer.ts";
import { editInExternalEditor, stopForExternalEditor } from "../../modes/interactive/external-editor.ts";
import { getPathComparisonKey } from "../../utils/paths.ts";
import { sanitizeBinaryOutput } from "../../utils/shell.ts";
import {
	activateGoalClock,
	appendGoalCycle,
	autoExtendExhaustedGoalLimits,
	buildGoalContinuePrompt,
	buildGoalForcePushPrompt,
	buildGoalRecoveryPrompt,
	buildGoalSubprocessWakePrompt,
	buildGoalSystemSection,
	buildGoalVerificationFailedPrompt,
	computeGoalBackoffMs,
	computeLogOnlyPollDelayMs,
	computeSubprocessPollDelayMs,
	createGoalCheckpoint,
	extractCommandLogPath,
	extractDetachedPidFromOutput,
	formatGoalDuration,
	GOAL_RETRY_OVERRIDE,
	GOAL_VERIFY_TIMEOUT_MS,
	type GoalCheckpoint,
	GoalStore,
	type GoalSubprocessRef,
	getGoalElapsedMs,
	isDetachedShellCommand,
	isGoalOwnedByAnotherLiveProcess,
	parseGoalDirectives,
	parseGoalResumeArgs,
	parseGoalStartArgs,
	pauseGoalClock,
	probeGoalSubprocesses,
	probeOsPidIdentity,
	resolveGoalLogPath,
	upsertGoalSubprocess,
} from "./goal-store.ts";
import {
	appendWorklogEntry,
	applySystemPromptOverride,
	type BackgroundCompactionUiState,
	buildExplainTabContent,
	buildLearningMicroInsight,
	type CompactionExplainInfo,
	type CompactionLivePhase,
	computeBackgroundStagePercent,
	computeBpeStats,
	computeCompactionProgress,
	computeFastToolStagePercent,
	computeKvMemoryStats,
	computeRetrievalSyncDelta,
	computeRooflineStats,
	computeSpanDflashMetrics,
	computeTokenEntropyFromTopLogprobs,
	computeToolDowntimeStagePercent,
	computeToolPrewarmStagePercent,
	DEFAULT_PORKIPI_CONFIG,
	type DescendantProcessInfo,
	type DetectedModelProfile,
	detectCrossTurnReasoningRedundancy,
	detectModelProfile,
	detectReasoningLoop,
	EXPLAIN_TABS,
	type ExplainTabId,
	estimateTextTokens,
	formatCompactCount,
	formatDurationCompact,
	formatLiveToolOutputLine,
	formatMemBytes,
	formatRollingThoughtLines,
	formatToolBgCompactionStatus,
	formatTurnSummaryLine,
	formatWorklogTime,
	inspectBashCommandMeta,
	isNewerSemver,
	isRetrievalSyncEligibleModel,
	normalizePorkiPiConfig,
	normalizeSystemPromptOverride,
	PORKIPI_GITHUB_RELEASES_API,
	PORKIPI_VERSION,
	type PorkiPiConfig,
	type ProviderTimingsRaw,
	parseProviderTimings,
	parsePsDescendants,
	parseSystemPromptFile,
	parseThinkingPrefix,
	type RetrievalFileStamp,
	renderContextBar,
	renderPulseBar,
	resolveExplainTabId,
	resolveModelArchSpec,
	resolveRetrievalStatusUrl,
	resolveRetrievalSyncUrl,
	type SystemPromptOverride,
	serializeSystemPromptFile,
	shouldIndexRetrievalFile,
	shouldTriggerAutoCompact,
	shouldTriggerBackgroundStage,
	shouldTrimTool,
	stripAnsiSequences,
	stripAppendedSystemInstructions,
	type TopLogprobEntry,
	type TurnMetrics,
	trimToolResultText,
	type WatchdogMode,
	type WorklogEntry,
	type WorklogKind,
	wrapWorklogText,
} from "./helpers.ts";
import {
	type DailyWorklogRollup,
	formatBytesCompact,
	formatWorklogDateTime,
	toCompactTurnTelemetry,
	WORKLOG_MAX_ARCHIVES,
	WorklogStore,
} from "./worklog-store.ts";

type LivePhase = "idle" | "prefill" | "thinking" | "streaming" | "tool";

interface TelemetryState {
	phase: LivePhase;
	requestStartedAt: number;
	firstTokenAt: number | undefined;
	thinkingStartedAt: number | undefined;
	visibleStartedAt: number | undefined;
	lastDeltaAt: number;
	streamedChars: number;
	thinkingChars: number;
	visibleChars: number;
	thinkingBuffer: string;
	// Zero-allocation live logprobs entropy accumulators (when provider streams top_logprobs)
	lpEntropySum: number;
	lpTop1Sum: number;
	lpCount: number;
	lpHighConf: number;
	lpUncertain: number;
	activeToolName: string | undefined;
	toolStartedAt: number | undefined;
	// In-flight provider-reported timings captured from raw SSE chunks
	pendingTimings: ProviderTimingsRaw | undefined;
	// Completed turn stats
	lastTtftMs: number | undefined;
	lastDecodeTokPerSec: number | undefined;
	lastKvHitRate: number | undefined;
	lastOutputTokens: number | undefined;
	lastKnownPrefillTokPerSec: number | undefined;
	lastTurn: TurnMetrics | undefined;
	completedTurnCount: number;
	// Alerts
	loopAlert: string | undefined;
	stallAlert: string | undefined;
	// Per-turn thinking override
	restoreThinkingLevel: ThinkingLevel | undefined;
	overrideThinkingLevel: ThinkingLevel | undefined;
}

function getPorkiPiConfigPath(): string {
	return join(getAgentDir(), "porkipi.json");
}

function loadPorkiPiConfig(): PorkiPiConfig {
	try {
		const path = getPorkiPiConfigPath();
		if (!existsSync(path)) return { ...DEFAULT_PORKIPI_CONFIG };
		const parsed = JSON.parse(readFileSync(path, "utf-8")) as unknown;
		return normalizePorkiPiConfig(parsed);
	} catch {
		return { ...DEFAULT_PORKIPI_CONFIG };
	}
}

function savePorkiPiConfig(config: PorkiPiConfig): void {
	try {
		writeFileSync(getPorkiPiConfigPath(), `${JSON.stringify(config, null, 2)}\n`, "utf-8");
	} catch {
		// Ignore non-fatal config write errors
	}
}

function getPorkiPiSystemPromptPath(): string {
	return join(getAgentDir(), "porkipi-system-prompt.md");
}

function getLegacySystemPromptJsonPath(): string {
	return join(getAgentDir(), "porkipi-system-prompt.json");
}

function loadSavedSystemPromptOverride(): SystemPromptOverride | undefined {
	try {
		const mdPath = getPorkiPiSystemPromptPath();
		if (existsSync(mdPath)) {
			const parsedMd = parseSystemPromptFile(readFileSync(mdPath, "utf-8"));
			if (parsedMd) return parsedMd;
		}
		const jsonPath = getLegacySystemPromptJsonPath();
		if (!existsSync(jsonPath)) return undefined;
		const parsed = JSON.parse(readFileSync(jsonPath, "utf-8")) as unknown;
		return normalizeSystemPromptOverride(parsed);
	} catch {
		return undefined;
	}
}

function saveSystemPromptOverride(override: SystemPromptOverride): boolean {
	try {
		const mdPath = getPorkiPiSystemPromptPath();
		mkdirSync(dirname(mdPath), { recursive: true, mode: 0o700 });
		writeFileSync(mdPath, serializeSystemPromptFile(override), { encoding: "utf-8", mode: 0o600 });
		// Clean up legacy JSON file so plain Markdown is the single source of truth on disk.
		rmSync(getLegacySystemPromptJsonPath(), { force: true });
		return true;
	} catch {
		return false;
	}
}

function clearSavedSystemPromptOverride(): void {
	try {
		rmSync(getPorkiPiSystemPromptPath(), { force: true });
		rmSync(getLegacySystemPromptJsonPath(), { force: true });
	} catch {
		// Ignore non-fatal cleanup errors
	}
}

interface BranchWeightItem {
	entryId: string;
	parentId: string | null;
	roleLabel: string;
	preview: string;
	tokens: number;
	order: number;
}

function extractEntryText(entry: unknown): { roleLabel: string; text: string } | undefined {
	if (!entry || typeof entry !== "object") return undefined;
	const rec = entry as Record<string, unknown>;
	if (rec.type !== "message" || !rec.message || typeof rec.message !== "object") return undefined;
	const msg = rec.message as Record<string, unknown>;
	const role = String(msg.role ?? "unknown");
	let text = "";
	if (typeof msg.content === "string") {
		text = msg.content;
	} else if (Array.isArray(msg.content)) {
		const parts: string[] = [];
		for (const block of msg.content) {
			if (!block || typeof block !== "object") continue;
			const b = block as Record<string, unknown>;
			if (typeof b.text === "string") parts.push(b.text);
			else if (typeof b.thinking === "string") parts.push(b.thinking);
			else if (b.type === "toolCall")
				parts.push(`${String(b.name ?? "tool")}(${JSON.stringify(b.arguments ?? {})})`);
			else if (b.type === "image") parts.push("[image]");
		}
		text = parts.join("\n");
	}
	const roleLabel =
		role === "toolResult" ? `tool:${String(msg.toolName ?? "result")}` : role === "assistant" ? "assistant" : role;
	return { roleLabel, text };
}

const COMPACT_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"] as const;

interface CompactionLiveState {
	active: boolean;
	reason: "manual" | "auto" | "threshold" | "overflow";
	phase: CompactionLivePhase;
	startedAt: number;
	phaseStartedAt: number;
	tokensBefore: number;
	keepRecentTokens: number;
	messagesCount: number;
	passIndex: number;
	totalPasses: number;
	thinkingChars: number;
	summaryChars: number;
	currentSection: string | undefined;
	maxSeenPercent: number;
}

interface ToolLiveState {
	toolCallId: string;
	toolName: string;
	commandSummary: string;
	targetDir: string | undefined;
	timeoutSec: number | undefined;
	bufferedByPipe: string | undefined;
	usesRemoteGpu?: boolean;
	startedAt: number;
	lastOutputAt: number | undefined;
	outputBytes: number;
	outputLines: number;
	tailLines: string[];
	procInfo?: DescendantProcessInfo;
	recentTouchedFile?: { name: string; mtimeMs: number };
}

export default function porkipiExtension(pi: ExtensionAPI) {
	const config = loadPorkiPiConfig();
	let activeCtx: ExtensionContext | undefined;
	let tickTimer: ReturnType<typeof setInterval> | undefined;
	let compactTickTimer: ReturnType<typeof setInterval> | undefined;
	let requestRenderRef: (() => void) | undefined;
	let compactWidgetRenderRef: (() => void) | undefined;
	let toolWidgetRenderRef: (() => void) | undefined;
	let lastLoopCheckChars = 0;
	let thinkingWidgetMounted = false;
	let alertWidgetMounted = false;
	let compactWidgetMounted = false;
	let toolWidgetMounted = false;
	let toastWidgetMounted = false;
	let toastTimer: ReturnType<typeof setTimeout> | undefined;
	let toastProfile: DetectedModelProfile | undefined;
	let updateCheckTimer: ReturnType<typeof setInterval> | undefined;
	let localUpdateAvailable = false;
	let remoteUpdateTag: string | undefined;
	let githubUpdateInFlight = false;
	let lastGithubUpdateCheckAt = 0;
	let githubUpdateEtag: string | undefined;
	let loggedRemoteUpdateTag: string | undefined;
	let loggedUpdateNotice = false;
	let baseSystemPromptSnapshot: string | undefined;
	let systemPromptOverride: SystemPromptOverride | undefined = loadSavedSystemPromptOverride();
	let systemPromptPersisted = systemPromptOverride !== undefined;
	let currentBinaryRealpath: string | undefined;
	try {
		if (process.argv[1] && existsSync(process.argv[1])) {
			currentBinaryRealpath = realpathSync(process.argv[1]);
		}
	} catch {
		currentBinaryRealpath = undefined;
	}
	let toolSpinnerFrame = 0;
	let toolProbeTimer: ReturnType<typeof setInterval> | undefined;
	let toolProbeInFlight = false;
	const activeTools = new Map<string, ToolLiveState>();
	let internalThinkingChange = false;
	let sawCompletedAssistantTurn = false;
	let autoCompactInFlight = false;
	let bgStageDebounceTimer: ReturnType<typeof setTimeout> | undefined;
	let bgStageIdlePollTimer: ReturnType<typeof setInterval> | undefined;
	let lastManagedWorkingMessage: string | undefined;
	let stageInFlightLogged = false;
	let activeToolStagePromise: Promise<boolean> | undefined;
	let activeToolStageStartedAt = 0;
	const TOOL_EXIT_STAGE_GRACE_MS = 8_000;
	const TOOL_EXIT_STAGE_MIN_ELAPSED_MS = 1_500;
	let lastLoggedPrewarmSeq = 0;
	let lastLoggedStageAbortSeq = 0;
	let midTaskAutoCompactResuming = false;

	// Goal Mode state (long-running autonomous loops with checkpointing, ECONNRESET survival & subprocess re-attach)
	let goalStoreRef: { dir: string; store: GoalStore } | undefined;
	let activeGoal: GoalCheckpoint | undefined;
	let lastAppliedGoalSystemKey = "";
	let goalWidgetMounted = false;
	let goalWidgetRenderRef: (() => void) | undefined;
	let goalContinueTimer: ReturnType<typeof setTimeout> | undefined;
	let goalRecoveryTimer: ReturnType<typeof setTimeout> | undefined;
	let goalRecoveryNextAtMs: number | undefined;
	let goalRecoveryCountdownTimer: ReturnType<typeof setInterval> | undefined;
	let goalSubprocessPollTimer: ReturnType<typeof setTimeout> | undefined;
	let goalDeferredPromptTimer: ReturnType<typeof setTimeout> | undefined;
	let goalSubprocessPollCount = 0;
	let goalSubprocessWaitStartedAtMs = 0;
	let goalLogOnlyWaitActive = false;
	let goalPausedForManualCompact = false;
	let goalDeferredPromptAfterCompact: string | undefined;
	let goalInterruptedWaitByUser = false;
	let goalVerifyInFlight: { goalId: string; command: string; startedAtMs: number; abort: AbortController } | undefined;
	let goalEscapeUnsub: (() => void) | undefined;
	let uiPromptDepth = 0;
	let watchdogAutoAbortedTurn = false;
	let consecutiveWatchdogAborts = 0;
	let lastCheckpointSaveErrorAlerted = false;
	const GOAL_MAX_SUBPROCESS_QUIET_POLL_MS = 120_000;
	const GOAL_BUSY_RETRY_DELAY_MS = 1_000;
	const GOAL_MAX_WATCHDOG_AUTO_RECOVERIES = 3;
	const goalActiveToolRefs = new Map<string, { goalId: string; ref: GoalSubprocessRef }>();
	let lastAssistantMessage: AssistantMessage | undefined;
	let lastAssistantText = "";
	let turnGoalArtifacts: string[] = [];
	let turnGoalNotes: string[] = [];
	let goalTurnStartedAtMs = 0;
	let pendingPrewarmCorrelation:
		| {
				source: "post_stage" | "post_compact" | "session_resume";
				outcome: "parked" | "aborted" | "error";
				tokens?: number;
		  }
		| undefined;
	let retryUnparkedPrewarmSource: "post_compact" | "session_resume" | undefined;
	let retriedAbortedPrewarmCount = 0;
	let liveSessionPrefixVerified = false;
	let fullTurnThinkingText = "";
	let previousTurnThinkingText = "";

	const flushStageAbortTelemetry = (ctx?: ExtensionContext, contextLabel?: string): void => {
		const st = (ctx ?? activeCtx)?.getStagedCompactionStatus?.();
		const seq = st?.lastStageAbortSeq ?? 0;
		if (!st || seq <= lastLoggedStageAbortSeq || !st.lastStageAbortReason) {
			return;
		}
		lastLoggedStageAbortSeq = seq;
		const abortDur = st.lastStageDurationMs !== undefined ? `, ${formatDurationCompact(st.lastStageDurationMs)}` : "";
		const prefix = contextLabel
			? `[STAGE] Background stage aborted during ${contextLabel}`
			: "[STAGE] Idle background stage aborted";
		recordWorklog(
			"COMPACT",
			`${prefix} (reason=${st.lastStageAbortReason}${abortDur}) - live context & KV untouched`,
		);
	};

	const flushPrewarmTelemetry = (ctx?: ExtensionContext): void => {
		const st = (ctx ?? activeCtx)?.getStagedCompactionStatus?.();
		const seq = st?.lastPrewarmSeq ?? 0;
		if (!st || seq <= lastLoggedPrewarmSeq || !st.lastPrewarmOutcome || !st.lastPrewarmSource) {
			return;
		}
		lastLoggedPrewarmSeq = seq;
		const src = st.lastPrewarmSource;
		if (src !== "post_stage") {
			pendingPrewarmCorrelation = {
				source: src,
				outcome: st.lastPrewarmOutcome,
				tokens: st.lastPrewarmTokens,
			};
			if (st.lastPrewarmOutcome === "parked" || st.lastPrewarmOutcome === "error") {
				retryUnparkedPrewarmSource = undefined;
			}
		}
		const tokStr = st.lastPrewarmTokens ? `~${formatCompactCount(st.lastPrewarmTokens)} tok` : "prefix";
		const durStr =
			st.lastPrewarmDurationMs !== undefined ? ` in ${formatDurationCompact(st.lastPrewarmDurationMs)}` : "";
		if (st.lastPrewarmOutcome === "parked") {
			if (src !== "post_stage") {
				liveSessionPrefixVerified = true;
			}
			recordWorklog("COMPACT", `[PREWARM] Parked ${tokStr} (${src})${durStr} - NVFP4 KV branch ready`);
		} else {
			recordWorklog(
				"COMPACT",
				`[PREWARM] Pre-warm ${st.lastPrewarmOutcome} (${src}, ${tokStr}${durStr}) - completed KV chunks retained`,
			);
		}
	};

	const stopIdleBgRenderPoll = (): void => {
		if (bgStageIdlePollTimer) {
			clearInterval(bgStageIdlePollTimer);
			bgStageIdlePollTimer = undefined;
		}
	};

	const getBgCompactionUiState = (ctx?: ExtensionContext): BackgroundCompactionUiState | undefined => {
		const st = (ctx ?? activeCtx)?.getStagedCompactionStatus?.();
		if (!st) return undefined;
		return {
			inFlight: Boolean(st.inFlight),
			prewarmInFlight: Boolean(st.prewarmInFlight),
			staged: Boolean(st.staged),
			prewarmed: Boolean(st.prewarmed),
			autoCompactPercent: config.autoCompactPercent,
		};
	};

	const syncBgStageWorkingMessage = (ctx?: ExtensionContext, forceClear = false): void => {
		const target = ctx ?? activeCtx;
		if (!target?.hasUI) return;
		let desired: string | undefined;
		if (!forceClear && telemetry.phase === "tool" && activeTools.size > 0) {
			const primaryTool = telemetry.activeToolName ?? pickPrimaryActiveTool()?.toolName;
			const bgUi = formatToolBgCompactionStatus(primaryTool, getBgCompactionUiState(target));
			if (bgUi?.activeOnGpu) {
				desired = bgUi.statusMessage;
			}
		}
		if (desired !== lastManagedWorkingMessage) {
			lastManagedWorkingMessage = desired;
			target.ui.setWorkingMessage(desired);
		}
	};

	const startIdleBgRenderPoll = (ctx: ExtensionContext): void => {
		if (process.env.VITEST) return;
		stopIdleBgRenderPoll();
		const startedAt = Date.now();
		let lastActiveAt = startedAt;
		bgStageIdlePollTimer = setInterval(() => {
			const now = Date.now();
			flushPrewarmTelemetry(ctx);
			const st = ctx.getStagedCompactionStatus?.();
			const active = Boolean(st?.inFlight || st?.prewarmInFlight);
			if (active) lastActiveAt = now;
			if (ctx.hasUI) {
				requestRenderRef?.();
			}
			// Stop once both staging and post-stage/post-compact pre-warm settle (allowing for handoff timers).
			if ((!active && (st?.prewarmed || now - lastActiveAt > 3000)) || now - startedAt > 120_000) {
				flushPrewarmTelemetry(ctx);
				stopIdleBgRenderPoll();
			}
		}, 500);
		if (typeof bgStageIdlePollTimer.unref === "function") bgStageIdlePollTimer.unref();
	};

	const cancelBgStageTimer = (ctx?: ExtensionContext, reason: BackgroundStageAbortReason = "user_input"): void => {
		if (bgStageDebounceTimer) {
			clearTimeout(bgStageDebounceTimer);
			bgStageDebounceTimer = undefined;
		}
		activeToolStagePromise = undefined;
		activeToolStageStartedAt = 0;
		stopIdleBgRenderPoll();
		ctx?.abortBackgroundCompaction?.(reason);
		flushPrewarmTelemetry(ctx);
		if (reason === "config_change" || reason === "tree_navigate" || reason === "shutdown") {
			pendingPrewarmCorrelation = undefined;
			retryUnparkedPrewarmSource = undefined;
			liveSessionPrefixVerified = false;
		}
		syncBgStageWorkingMessage(ctx, true);
	};
	let pendingMidTaskAutoCompact = false;
	let lastPostCompactPercent: number | undefined;
	let compactTriggerSource: "auto" | "manual" | undefined;
	let lastCompaction: CompactionExplainInfo["lastCompaction"] | undefined;
	let compactSpinnerFrame = 0;
	const compactionLive: CompactionLiveState = {
		active: false,
		reason: "manual",
		phase: "preparing",
		startedAt: 0,
		phaseStartedAt: 0,
		tokensBefore: 0,
		keepRecentTokens: 20_000,
		messagesCount: 0,
		passIndex: 1,
		totalPasses: 1,
		thinkingChars: 0,
		summaryChars: 0,
		currentSection: undefined,
		maxSeenPercent: 0,
	};
	const worklog: WorklogEntry[] = [];
	let worklogVersion = 0;
	let currentSessionId = "";
	let persistWorklogToDisk = false;
	let worklogStoreRef: { dir: string; store: WorklogStore } | undefined;
	let turnPhaseLoggedThink = false;
	let turnPhaseLoggedStream = false;
	let lastLoggedLiveSlotKey: string | undefined;

	const getWorklogStore = (): WorklogStore => {
		const dir = join(getAgentDir(), "porkipi-worklog");
		if (!worklogStoreRef || worklogStoreRef.dir !== dir) {
			worklogStoreRef = { dir, store: new WorklogStore({ dir }) };
		}
		return worklogStoreRef.store;
	};

	const recordWorklog = (
		kind: WorklogKind,
		text: string,
		opts?: { dedupeKey?: string; persist?: boolean; turnMetrics?: TurnMetrics },
	) => {
		const now = Date.now();
		const added = appendWorklogEntry(worklog, { timestampMs: now, kind, text, dedupeKey: opts?.dedupeKey });
		if (!added) return;
		worklogVersion += 1;
		if (persistWorklogToDisk && opts?.persist !== false) {
			getWorklogStore().append({
				ts: now,
				sid: currentSessionId || "default",
				k: kind,
				t: text.trim(),
				...(opts?.turnMetrics ? { m: toCompactTurnTelemetry(opts.turnMetrics) } : {}),
			});
		}
		requestRenderRef?.();
	};
	let cachedTotals:
		| {
				sessionId: string;
				leafId: string | null;
				entryCount: number;
				totalIn: number;
				totalOut: number;
				totalCacheRead: number;
				totalCost: number;
		  }
		| undefined;

	const telemetry: TelemetryState = {
		phase: "idle",
		requestStartedAt: 0,
		firstTokenAt: undefined,
		thinkingStartedAt: undefined,
		visibleStartedAt: undefined,
		lastDeltaAt: 0,
		streamedChars: 0,
		thinkingChars: 0,
		visibleChars: 0,
		thinkingBuffer: "",
		lpEntropySum: 0,
		lpTop1Sum: 0,
		lpCount: 0,
		lpHighConf: 0,
		lpUncertain: 0,
		activeToolName: undefined,
		toolStartedAt: undefined,
		pendingTimings: undefined,
		lastTtftMs: undefined,
		lastDecodeTokPerSec: undefined,
		lastKvHitRate: undefined,
		lastOutputTokens: undefined,
		lastKnownPrefillTokPerSec: undefined,
		lastTurn: undefined,
		completedTurnCount: 0,
		loopAlert: undefined,
		stallAlert: undefined,
		restoreThinkingLevel: undefined,
		overrideThinkingLevel: undefined,
	};

	const stopTickTimer = () => {
		if (tickTimer) {
			clearInterval(tickTimer);
			tickTimer = undefined;
		}
	};

	const stopCompactTickTimer = () => {
		if (compactTickTimer) {
			clearInterval(compactTickTimer);
			compactTickTimer = undefined;
		}
	};

	const stopUpdateCheckTimer = () => {
		if (updateCheckTimer) {
			clearInterval(updateCheckTimer);
			updateCheckTimer = undefined;
		}
	};

	const getUpdateIndicatorLabel = (): string | undefined => {
		if (remoteUpdateTag) return `new update available (${remoteUpdateTag})`;
		if (localUpdateAvailable) return "new update available · restart";
		return undefined;
	};

	const checkLocalReleaseUpdate = () => {
		if (!currentBinaryRealpath || !currentBinaryRealpath.replace(/\\/g, "/").includes("/dist/releases/r-")) return;
		const binLink =
			process.env.PORKIPI_BIN_LINK ||
			(existsSync("/opt/homebrew/bin/porkipi")
				? "/opt/homebrew/bin/porkipi"
				: join(homedir(), ".local", "bin", "porkipi"));
		void realpath(binLink)
			.then((installedPath) => {
				if (installedPath && installedPath !== currentBinaryRealpath && !localUpdateAvailable) {
					localUpdateAvailable = true;
					if (!loggedUpdateNotice) {
						loggedUpdateNotice = true;
						recordWorklog(
							"SESSION",
							"New local PorkiPi release installed — restart session to use latest version",
						);
					}
					requestRenderRef?.();
				}
			})
			.catch(() => {
				// Ignore missing or unreadable symlink
			});
	};

	const GITHUB_UPDATE_CHECK_INTERVAL_MS = 15 * 60_000;

	const isUpdateTimerEnabled = (ctx: ExtensionContext): boolean => {
		if (!ctx.hasUI) return false;
		if (process.env.VITEST && process.env.PORKIPI_ENABLE_UPDATE_CHECK_IN_TEST !== "1") return false;
		return true;
	};

	const isGithubUpdateCheckEnabled = (ctx: ExtensionContext): boolean =>
		isUpdateTimerEnabled(ctx) && process.env.PORKIPI_NO_UPDATE_CHECK !== "1";

	const checkGithubReleaseUpdate = (ctx: ExtensionContext, options?: { force?: boolean }) => {
		if (!isGithubUpdateCheckEnabled(ctx)) return;
		if (githubUpdateInFlight) return;
		const now = Date.now();
		if (
			!options?.force &&
			lastGithubUpdateCheckAt > 0 &&
			now - lastGithubUpdateCheckAt < GITHUB_UPDATE_CHECK_INTERVAL_MS
		) {
			return;
		}
		githubUpdateInFlight = true;
		lastGithubUpdateCheckAt = now;
		const controller = new AbortController();
		const timeout = setTimeout(() => controller.abort(), 3000);
		if (typeof timeout.unref === "function") timeout.unref();
		const headers: Record<string, string> = {
			Accept: "application/vnd.github+json",
			"User-Agent": `porkipi/${PORKIPI_VERSION}`,
		};
		if (githubUpdateEtag) {
			headers["If-None-Match"] = githubUpdateEtag;
		}
		void fetch(PORKIPI_GITHUB_RELEASES_API, {
			signal: controller.signal,
			headers,
		})
			.then(async (res) => {
				const etag = res.headers?.get?.("etag");
				if (etag) githubUpdateEtag = etag;
				if (res.status === 304 || !res.ok) return;
				const data = (await res.json()) as { tag_name?: unknown };
				const tag = typeof data?.tag_name === "string" ? data.tag_name.trim() : undefined;
				if (tag && isNewerSemver(tag, PORKIPI_VERSION)) {
					const changed = remoteUpdateTag !== tag;
					remoteUpdateTag = tag;
					if (changed && loggedRemoteUpdateTag !== tag) {
						loggedRemoteUpdateTag = tag;
						loggedUpdateNotice = true;
						recordWorklog(
							"SESSION",
							`New PorkiPi update available: ${tag} (running v${PORKIPI_VERSION}) - pull & run scripts/install-porkipi-release.mjs`,
						);
					}
					if (changed) {
						requestRenderRef?.();
					}
				}
			})
			.catch(() => {
				// Silent on offline / rate-limited environments
			})
			.finally(() => {
				clearTimeout(timeout);
				githubUpdateInFlight = false;
			});
	};

	const startUpdateWatch = (ctx: ExtensionContext) => {
		stopUpdateCheckTimer();
		checkLocalReleaseUpdate();
		checkGithubReleaseUpdate(ctx, { force: true });
		if (isUpdateTimerEnabled(ctx)) {
			updateCheckTimer = setInterval(() => {
				checkLocalReleaseUpdate();
				checkGithubReleaseUpdate(ctx);
			}, 60_000);
			if (typeof updateCheckTimer.unref === "function") updateCheckTimer.unref();
		}
	};

	let retrievalSyncTimer: ReturnType<typeof setTimeout> | undefined;
	let retrievalSyncInFlight = false;
	let retrievalSyncPendingFull = false;
	let retrievalSyncWorkspace = "";
	let retrievalSyncedStamps = new Map<string, RetrievalFileStamp>();
	let lastRetrievalStatusCheckAt = 0;

	const stopRetrievalSyncTimer = () => {
		if (retrievalSyncTimer) {
			clearTimeout(retrievalSyncTimer);
			retrievalSyncTimer = undefined;
		}
	};

	const listWorkspaceGitFiles = (cwd: string): Promise<string[] | undefined> =>
		new Promise((resolve) => {
			execFile(
				"git",
				["-C", cwd, "ls-files", "-co", "--exclude-standard"],
				{ timeout: 2500, maxBuffer: 4 * 1024 * 1024 },
				(err, stdout) => {
					if (err || typeof stdout !== "string") {
						resolve(undefined);
						return;
					}
					const files = stdout
						.split("\n")
						.map((line) => line.trim())
						.filter((line) => line.length > 0);
					resolve(files);
				},
			);
		});

	const runWorkspaceRetrievalSync = async (ctx: ExtensionContext, fullRequested: boolean): Promise<void> => {
		if (process.env.VITEST || process.env.PORKIPI_NO_RETRIEVAL_SYNC === "1") return;
		const model = ctx.model;
		const cwd = ctx.cwd;
		if (!cwd || !isRetrievalSyncEligibleModel(model)) return;
		const syncUrl = resolveRetrievalSyncUrl(model?.baseUrl);
		if (!syncUrl || !model) return;
		if (retrievalSyncInFlight) {
			if (fullRequested) retrievalSyncPendingFull = true;
			return;
		}
		retrievalSyncInFlight = true;
		try {
			const authHeaders: Record<string, string> = {};
			try {
				const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(model);
				if (resolved.ok) {
					if (resolved.headers) {
						for (const [k, v] of Object.entries(resolved.headers)) {
							if (typeof v === "string") authHeaders[k] = v;
						}
					}
					if (resolved.apiKey && !authHeaders.Authorization && !authHeaders.authorization) {
						authHeaders.Authorization = `Bearer ${resolved.apiKey}`;
					}
				}
			} catch {
				// Proceed without auth header if local endpoint does not require one
			}
			const headers: Record<string, string> = { ...authHeaders, "Content-Type": "application/json" };

			const workspaceChanged = retrievalSyncWorkspace !== cwd;
			let isFull = fullRequested || workspaceChanged;
			if (workspaceChanged) {
				retrievalSyncedStamps = new Map();
			}

			// Self-heal Tier-2 workspace index when PGX restarts or swaps models overnight:
			// probe GET /v1/retrieval/status at most once every 60s and upgrade to full sync if empty
			// or if only another workspace is currently indexed on a freshly restarted server.
			const statusUrl = resolveRetrievalStatusUrl(model?.baseUrl);
			if (!isFull && statusUrl && Date.now() - lastRetrievalStatusCheckAt >= 60_000) {
				const probeController = new AbortController();
				const probeTimeout = setTimeout(() => probeController.abort(), 1500);
				if (typeof probeTimeout.unref === "function") probeTimeout.unref();
				try {
					const statusRes = await fetch(statusUrl, {
						method: "GET",
						headers: authHeaders,
						signal: probeController.signal,
					});
					if (statusRes.ok) {
						lastRetrievalStatusCheckAt = Date.now();
						const statusJson = (await statusRes.json()) as {
							tier2_enabled?: boolean;
							tier2_files?: number;
							tier2_tokens?: number;
							tier2_workspaces?: number;
							active_workspace?: string;
						};
						const missingWorkspace =
							(statusJson.tier2_workspaces ?? 0) === 0 ||
							(statusJson.tier2_files ?? 0) === 0 ||
							(statusJson.tier2_tokens ?? 0) <= 2 ||
							((statusJson.tier2_workspaces ?? 0) === 1 &&
								Boolean(statusJson.active_workspace) &&
								statusJson.active_workspace !== cwd);
						if (statusJson.tier2_enabled !== false && missingWorkspace) {
							isFull = true;
							retrievalSyncedStamps = new Map();
						}
					}
				} catch {
					// Keep previous sync state on transient network/model-asleep errors
				} finally {
					clearTimeout(probeTimeout);
				}
			}

			const relFiles = await listWorkspaceGitFiles(cwd);
			if (!relFiles || relFiles.length === 0) return;

			const currentStamps = new Map<string, RetrievalFileStamp>();
			const MAX_FILES = 400;
			let eligibleCount = 0;
			for (const rel of relFiles) {
				if (eligibleCount >= MAX_FILES) break;
				if (!shouldIndexRetrievalFile(rel)) continue;
				try {
					const st = await stat(join(cwd, rel));
					if (!st.isFile() || !shouldIndexRetrievalFile(rel, st.size)) continue;
					currentStamps.set(rel, { mtimeMs: Math.floor(st.mtimeMs), size: st.size });
					eligibleCount += 1;
				} catch {
					// Ignore deleted or unreadable files
				}
			}

			const delta = computeRetrievalSyncDelta(isFull ? new Map() : retrievalSyncedStamps, currentStamps);
			if (!isFull && delta.changed.length === 0 && delta.removed.length === 0) {
				return;
			}

			const filesToSend: Array<{ path: string; text: string }> = [];
			const MAX_BATCH_BYTES = 3 * 1024 * 1024;
			const MAX_BATCH_FILES = 120;
			let batchBytes = 0;
			let firstBatch = true;
			let allOk = true;

			const flushBatch = async (removePaths: string[]): Promise<boolean> => {
				if (filesToSend.length === 0 && removePaths.length === 0 && !(firstBatch && isFull)) {
					return true;
				}
				const controller = new AbortController();
				const timeout = setTimeout(() => controller.abort(), 5000);
				if (typeof timeout.unref === "function") timeout.unref();
				try {
					const body = JSON.stringify({
						workspace: cwd,
						replace: firstBatch && isFull,
						files: filesToSend,
						remove: removePaths,
					});
					const res = await fetch(syncUrl, {
						method: "POST",
						headers,
						body,
						signal: controller.signal,
					});
					firstBatch = false;
					filesToSend.length = 0;
					batchBytes = 0;
					return res.ok;
				} catch {
					filesToSend.length = 0;
					batchBytes = 0;
					return false;
				} finally {
					clearTimeout(timeout);
				}
			};

			for (const rel of delta.changed) {
				try {
					const buf = await readFile(join(cwd, rel));
					if (buf.includes(0)) continue; // Skip binary files
					const text = buf.toString("utf-8");
					if (
						filesToSend.length >= MAX_BATCH_FILES ||
						(filesToSend.length > 0 && batchBytes + buf.length > MAX_BATCH_BYTES)
					) {
						const ok = await flushBatch([]);
						if (!ok) {
							allOk = false;
							break;
						}
					}
					filesToSend.push({ path: rel, text });
					batchBytes += buf.length;
				} catch {
					// Ignore transient read errors
				}
			}

			if (allOk) {
				allOk = await flushBatch(delta.removed);
			}
			if (allOk) {
				retrievalSyncWorkspace = cwd;
				retrievalSyncedStamps = currentStamps;
				if (isFull) lastRetrievalStatusCheckAt = Date.now();
			}
		} catch {
			// Best-effort background indexing: never interfere with live coding
		} finally {
			retrievalSyncInFlight = false;
			if (retrievalSyncPendingFull) {
				retrievalSyncPendingFull = false;
				scheduleWorkspaceRetrievalSync(ctx, { full: true, delayMs: 800 });
			}
		}
	};

	const scheduleWorkspaceRetrievalSync = (ctx: ExtensionContext, opts?: { full?: boolean; delayMs?: number }) => {
		if (process.env.VITEST || process.env.PORKIPI_NO_RETRIEVAL_SYNC === "1") return;
		if (!ctx.cwd || !isRetrievalSyncEligibleModel(ctx.model)) return;
		const full = opts?.full ?? false;
		if (full) retrievalSyncPendingFull = true;
		stopRetrievalSyncTimer();
		const delay = Math.max(50, opts?.delayMs ?? 300);
		retrievalSyncTimer = setTimeout(() => {
			retrievalSyncTimer = undefined;
			const runFull = full || retrievalSyncPendingFull;
			retrievalSyncPendingFull = false;
			void runWorkspaceRetrievalSync(ctx, runFull);
		}, delay);
		if (typeof retrievalSyncTimer.unref === "function") retrievalSyncTimer.unref();
	};

	const getCurrentCompactionPercent = (): number => {
		const elapsedMs = Math.max(0, Date.now() - compactionLive.startedAt);
		const pct = computeCompactionProgress({
			phase: compactionLive.phase,
			elapsedMs,
			tokensBefore: compactionLive.tokensBefore,
			keepRecentTokens: compactionLive.keepRecentTokens,
			thinkingChars: compactionLive.thinkingChars,
			summaryChars: compactionLive.summaryChars,
			estPrefillTokPerSec: telemetry.lastKnownPrefillTokPerSec,
			passIndex: compactionLive.passIndex,
			totalPasses: compactionLive.totalPasses,
			maxSeenPercent: compactionLive.maxSeenPercent,
		});
		compactionLive.maxSeenPercent = pct;
		return pct;
	};

	const clearCompactionWidget = (ctx?: ExtensionContext) => {
		stopCompactTickTimer();
		compactionLive.active = false;
		const target = ctx ?? activeCtx;
		if (compactWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-compact", undefined);
		}
		compactWidgetMounted = false;
		compactWidgetRenderRef = undefined;
		requestRenderRef?.();
	};

	const mountCompactionWidget = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		stopCompactTickTimer();
		compactTickTimer = setInterval(() => {
			if (!compactionLive.active) {
				stopCompactTickTimer();
				return;
			}
			compactSpinnerFrame = (compactSpinnerFrame + 1) % COMPACT_SPINNER_FRAMES.length;
			compactWidgetRenderRef?.();
			requestRenderRef?.();
		}, 250);
		if (typeof compactTickTimer.unref === "function") compactTickTimer.unref();

		if (compactWidgetMounted) {
			compactWidgetRenderRef?.();
			requestRenderRef?.();
			return;
		}
		compactWidgetMounted = true;
		ctx.ui.setWidget("porkipi-compact", (tui, thm) => {
			compactWidgetRenderRef = () => tui.requestRender();
			return {
				render(width: number): string[] {
					if (!compactionLive.active) return [];
					const now = Date.now();
					const elapsedMs = Math.max(0, now - compactionLive.startedAt);
					const phaseElapsedMs = Math.max(100, now - compactionLive.phaseStartedAt);
					const pct = getCurrentCompactionPercent();
					const bar = renderContextBar(pct / 100, 14);
					const spin = COMPACT_SPINNER_FRAMES[compactSpinnerFrame % COMPACT_SPINNER_FRAMES.length];
					const titleTag = compactionLive.reason === "manual" ? "COMPACT" : "AUTO-COMPACT";
					const passPart =
						compactionLive.totalPasses > 1 ? ` (${compactionLive.passIndex}/${compactionLive.totalPasses})` : "";

					let stageDetail: string;
					if (compactionLive.phase === "preparing") {
						stageDetail = "Selecting cut point...";
					} else if (compactionLive.phase === "prefill") {
						const condenseTok = Math.max(0, compactionLive.tokensBefore - compactionLive.keepRecentTokens);
						stageDetail = `Reading ~${formatCompactCount(condenseTok)} older tok on GPU`;
					} else if (compactionLive.phase === "thinking") {
						const estTok = Math.max(1, Math.round(compactionLive.thinkingChars / 4));
						const tps = estTok / (phaseElapsedMs / 1000);
						stageDetail = `Reasoning ~${formatCompactCount(estTok)} tok · ${tps.toFixed(1)} t/s`;
					} else if (compactionLive.phase === "writing") {
						const estTok = Math.max(1, Math.round(compactionLive.summaryChars / 4));
						const tps = estTok / (phaseElapsedMs / 1000);
						const sec = compactionLive.currentSection ? ` · ${compactionLive.currentSection}` : "";
						stageDetail = `Writing summary ~${formatCompactCount(estTok)} tok · ${tps.toFixed(1)} t/s${sec}`;
					} else {
						stageDetail = "Saving checkpoint & refreshing context...";
					}

					const line1 =
						thm.bold(thm.fg("warning", `${spin} ${titleTag}${passPart}`)) +
						" " +
						thm.fg("borderMuted", "[") +
						thm.fg(pct >= 90 ? "success" : "warning", bar) +
						thm.fg("borderMuted", "] ") +
						thm.bold(thm.fg("text", `${pct}%`)) +
						thm.fg("borderMuted", " · ") +
						thm.fg("mdLink", stageDetail) +
						thm.fg("borderMuted", " · ") +
						thm.fg("dim", `${formatDurationCompact(elapsedMs)} · Esc cancels`);

					const condenseTok = Math.max(0, compactionLive.tokensBefore - compactionLive.keepRecentTokens);
					const msgPart = compactionLive.messagesCount > 0 ? ` (${compactionLive.messagesCount} msgs)` : "";
					const line2 = thm.fg(
						"dim",
						`  Condensing ~${formatCompactCount(condenseTok)} older tok${msgPart} → keeping newest ~${formatCompactCount(compactionLive.keepRecentTokens)} verbatim · KV prefix resets once after save`,
					);

					return [truncateToWidth(line1, width, "…"), truncateToWidth(line2, width, "…")];
				},
				invalidate() {},
			};
		});
		compactWidgetRenderRef?.();
		requestRenderRef?.();
	};

	const clearThinkingWidget = (ctx?: ExtensionContext) => {
		const target = ctx ?? activeCtx;
		if (thinkingWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-think", undefined);
		}
		thinkingWidgetMounted = false;
	};

	const clearAlertWidget = (ctx?: ExtensionContext) => {
		const target = ctx ?? activeCtx;
		if (alertWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-alert", undefined);
		}
		alertWidgetMounted = false;
	};

	const clearToastWidget = (ctx?: ExtensionContext) => {
		if (toastTimer) {
			clearTimeout(toastTimer);
			toastTimer = undefined;
		}
		const target = ctx ?? activeCtx;
		if (toastWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-toast", undefined);
		}
		toastWidgetMounted = false;
		toastProfile = undefined;
		requestRenderRef?.();
	};

	const showStartupToast = (ctx: ExtensionContext, durationMs = 4500) => {
		if (!ctx.hasUI) return;
		clearToastWidget(ctx);
		const profile = detectModelProfile(ctx.model, {
			targetWeightBytes: telemetry.lastTurn?.targetWeightBytes,
			dflashWeightBytes: telemetry.lastTurn?.dflashWeightBytes,
			kvCacheFormat: telemetry.lastTurn?.kvCacheFormat,
		});
		toastProfile = profile;
		toastWidgetMounted = true;
		ctx.ui.setWidget("porkipi-toast", (_tui, thm) => ({
			render(width: number): string[] {
				if (!toastProfile) return [];
				const lead =
					toastProfile.tier === "optimized"
						? thm.fg("accent", "optimized for ") + thm.bold(thm.fg("text", toastProfile.displayName))
						: toastProfile.tier === "supported"
							? thm.fg("mdLink", "profile ") + thm.fg("text", toastProfile.displayName)
							: thm.fg("dim", "detected ") + thm.fg("muted", toastProfile.displayName);
				const line =
					"  " +
					lead +
					thm.fg("borderMuted", " · ") +
					thm.fg("dim", `${toastProfile.capabilityNote} · /explain · /system`);
				return [truncateToWidth(line, width, "…")];
			},
			invalidate() {},
		}));
		requestRenderRef?.();
		toastTimer = setTimeout(() => {
			clearToastWidget(ctx);
		}, durationMs);
		if (typeof toastTimer.unref === "function") toastTimer.unref();
	};

	const getGoalStore = (): GoalStore => {
		const targetDir = join(getAgentDir(), "goals");
		if (!goalStoreRef || goalStoreRef.dir !== targetDir) {
			goalStoreRef = { dir: targetDir, store: new GoalStore(targetDir) };
		}
		return goalStoreRef.store;
	};

	const stopGoalTimers = () => {
		if (goalContinueTimer) {
			clearTimeout(goalContinueTimer);
			goalContinueTimer = undefined;
		}
		if (goalRecoveryTimer) {
			clearTimeout(goalRecoveryTimer);
			goalRecoveryTimer = undefined;
		}
		if (goalRecoveryCountdownTimer) {
			clearInterval(goalRecoveryCountdownTimer);
			goalRecoveryCountdownTimer = undefined;
		}
		if (goalSubprocessPollTimer) {
			clearTimeout(goalSubprocessPollTimer);
			goalSubprocessPollTimer = undefined;
		}
		if (goalDeferredPromptTimer) {
			clearTimeout(goalDeferredPromptTimer);
			goalDeferredPromptTimer = undefined;
		}
		if (goalVerifyInFlight) {
			const runningVerify = goalVerifyInFlight;
			goalVerifyInFlight = undefined;
			runningVerify.abort.abort();
		}
		goalRecoveryNextAtMs = undefined;
		goalSubprocessPollCount = 0;
		goalSubprocessWaitStartedAtMs = 0;
		goalLogOnlyWaitActive = false;
	};

	const computeGoalSystemKey = (): string => {
		if (!activeGoal || activeGoal.status !== "active") return "";
		return `${activeGoal.id}:${activeGoal.objective}:${activeGoal.budgetMs}:${activeGoal.maxCycles}:${activeGoal.verifyCommand ?? ""}`;
	};

	const syncGoalSystemCacheState = (ctx?: ExtensionContext) => {
		const nextKey = computeGoalSystemKey();
		if (nextKey !== lastAppliedGoalSystemKey) {
			lastAppliedGoalSystemKey = nextKey;
			cancelBgStageTimer(ctx ?? activeCtx, "config_change");
		}
	};

	const saveGoalCheckpoint = (ctx?: ExtensionContext) => {
		if (!activeGoal) return;
		try {
			getGoalStore().save(activeGoal);
			lastCheckpointSaveErrorAlerted = false;
		} catch (error) {
			if (!lastCheckpointSaveErrorAlerted) {
				lastCheckpointSaveErrorAlerted = true;
				const errMsg = error instanceof Error ? error.message : String(error);
				recordWorklog("ALERT", `Failed to persist Goal checkpoint: ${errMsg}`, { dedupeKey: "goal-save-err" });
				const target = ctx ?? activeCtx;
				if (target?.hasUI) {
					target.ui.notify(`Warning: failed to write goal checkpoint to disk (${errMsg})`, "warning");
				}
			}
		}
		goalWidgetRenderRef?.();
		requestRenderRef?.();
	};

	const syncGoalRetryPolicy = (ctx?: ExtensionContext) => {
		const target = ctx ?? activeCtx;
		target?.setRetryPolicyOverride?.(activeGoal?.status === "active" ? GOAL_RETRY_OVERRIDE : undefined);
		syncGoalSystemCacheState(target);
	};

	const pauseActiveGoal = (ctx: ExtensionContext, reason: string) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		stopGoalTimers();
		goalPausedForManualCompact = false;
		goalDeferredPromptAfterCompact = undefined;
		goalInterruptedWaitByUser = false;
		const now = Date.now();
		pauseGoalClock(activeGoal, now);
		activeGoal.status = "paused";
		const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, { nowMs: now, baseDir: activeGoal.cwd });
		activeGoal.pendingSubprocesses = probe.updated;
		syncGoalRetryPolicy(ctx);
		saveGoalCheckpoint(ctx);
		mountGoalWidget(ctx);
		recordWorklog("GOAL", `Paused goal ${activeGoal.id} at cycle ${activeGoal.cycle}: ${reason}`);
		if (ctx.hasUI) {
			ctx.ui.notify(
				`Goal paused at cycle ${activeGoal.cycle} (${reason}). Run /goal resume or Option+M with guidance to continue, or /goal stop to cancel.`,
				"warning",
			);
		}
	};

	const clearGoalWidget = (ctx?: ExtensionContext) => {
		const target = ctx ?? activeCtx;
		if (goalWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-goal", undefined);
		}
		goalWidgetMounted = false;
		goalWidgetRenderRef = undefined;
		requestRenderRef?.();
	};

	const mountGoalWidget = (ctx?: ExtensionContext) => {
		const target = ctx ?? activeCtx;
		if (!target?.hasUI || !activeGoal) return;
		if (activeGoal.status === "completed" || activeGoal.status === "cancelled") {
			clearGoalWidget(target);
			return;
		}
		if (goalWidgetMounted) {
			goalWidgetRenderRef?.();
			requestRenderRef?.();
			return;
		}
		goalWidgetMounted = true;
		target.ui.setWidget("porkipi-goal", (tui, thm) => {
			goalWidgetRenderRef = () => tui.requestRender();
			return {
				render(width: number): string[] {
					const g = activeGoal;
					if (!g || g.status === "completed" || g.status === "cancelled") return [];
					const now = Date.now();
					const elapsed = formatGoalDuration(getGoalElapsedMs(g, now));
					const budgetPart = g.budgetMs > 0 ? `${elapsed}/${formatGoalDuration(g.budgetMs)}` : elapsed;
					const resetPart = g.transientErrorCount > 0 ? ` · ${g.transientErrorCount} resets` : "";
					const objPreview = g.objective.replace(/\s+/g, " ").trim().slice(0, 72);

					if (goalVerifyInFlight && goalVerifyInFlight.goalId === g.id && g.status === "active") {
						const verifyElapsed = formatGoalDuration(now - goalVerifyInFlight.startedAtMs);
						const line1 =
							thm.bold(thm.fg("accent", "GOAL VERIFYING")) +
							thm.fg("borderMuted", " [") +
							thm.fg("mdLink", `cycle ${g.cycle} · ${verifyElapsed}`) +
							thm.fg("borderMuted", "] ") +
							thm.fg("muted", `$ ${goalVerifyInFlight.command.slice(0, 64)}`) +
							thm.fg("borderMuted", " · ") +
							thm.fg("dim", "Esc pauses · /goal stop");
						return [truncateToWidth(line1, width, "…")];
					}

					if (goalRecoveryNextAtMs !== undefined && g.status === "active") {
						const remSec = Math.max(1, Math.ceil((goalRecoveryNextAtMs - now) / 1000));
						const line1 =
							thm.bold(thm.fg("warning", "GOAL RECOVERING")) +
							thm.fg("borderMuted", " [") +
							thm.fg("warning", `reset #${g.transientErrorCount} · retry in ${remSec}s`) +
							thm.fg("borderMuted", "] ") +
							thm.fg("muted", `cycle ${g.cycle} · ${budgetPart}`) +
							thm.fg("borderMuted", " · ") +
							thm.fg("dim", "/goal stop");
						return [truncateToWidth(line1, width, "…")];
					}

					if (goalSubprocessPollTimer !== undefined && g.status === "active") {
						const running = g.pendingSubprocesses.filter((p) => p.status === "running");
						const primaryProc = running[running.length - 1];
						const waitElapsed = formatGoalDuration(now - (goalSubprocessWaitStartedAtMs || now));
						const procTag = primaryProc
							? `pid ${primaryProc.pid ?? "?"} · ${waitElapsed}`
							: `waiting · ${waitElapsed}`;
						const line1 =
							thm.bold(thm.fg("accent", "GOAL WAIT")) +
							thm.fg("borderMuted", " [") +
							thm.fg("mdLink", `cycle ${g.cycle} · ${procTag}`) +
							thm.fg("borderMuted", "] ") +
							thm.fg("muted", primaryProc?.reason ?? objPreview) +
							thm.fg("borderMuted", " · ") +
							thm.fg("dim", "/goal status · /goal stop");
						const out = [truncateToWidth(line1, width, "…")];
						if (primaryProc?.lastOutputLine) {
							out.push(
								truncateToWidth(
									`${thm.fg("border", "  │ ")}${thm.fg("dim", primaryProc.lastOutputLine)}`,
									width,
									"…",
								),
							);
						}
						return out;
					}

					const badgeTone = g.status === "active" ? "success" : g.status === "failed" ? "error" : "warning";
					const badgeLabel = g.status === "active" ? "GOAL" : `GOAL ${g.status.toUpperCase()}`;
					const hint =
						g.status === "active"
							? "/goal status · /goal stop"
							: g.status === "paused"
								? "/goal resume · Option+M <msg> steers · /goal stop"
								: "/goal resume · /goal stop";
					const line1 =
						thm.bold(thm.fg(badgeTone, badgeLabel)) +
						thm.fg("borderMuted", " [") +
						thm.fg("mdLink", `cycle ${g.cycle} · ${budgetPart}${resetPart}`) +
						thm.fg("borderMuted", "] ") +
						thm.fg("muted", objPreview) +
						thm.fg("borderMuted", " · ") +
						thm.fg("dim", hint);
					return [truncateToWidth(line1, width, "…")];
				},
				invalidate() {},
			};
		});
	};

	const applyEffectiveSystemPrompt = (basePrompt: string): string => {
		const withOverride = systemPromptOverride
			? applySystemPromptOverride(basePrompt, systemPromptOverride)
			: basePrompt;
		if (!activeGoal || activeGoal.status !== "active") return withOverride;
		return `${withOverride}\n\n${buildGoalSystemSection(activeGoal)}`;
	};

	const isGoalDispatchBlocked = (ctx: ExtensionContext): boolean =>
		autoCompactInFlight || compactionLive.active || uiPromptDepth > 0 || !ctx.isIdle();

	const scheduleDeferredGoalPrompt = (ctx: ExtensionContext, prompt: string, delayMs = 60) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		if (goalDeferredPromptTimer) clearTimeout(goalDeferredPromptTimer);
		goalDeferredPromptTimer = setTimeout(() => {
			try {
				goalDeferredPromptTimer = undefined;
				if (!activeGoal || activeGoal.status !== "active") return;
				if (ctx.hasPendingMessages()) return;
				if (isGoalDispatchBlocked(ctx)) {
					scheduleDeferredGoalPrompt(ctx, prompt, GOAL_BUSY_RETRY_DELAY_MS);
					return;
				}
				cancelBgStageTimer(ctx, "turn_start");
				pi.sendUserMessage(prompt, { deliverAs: "followUp" });
			} catch {
				stopGoalTimers();
			}
		}, delayMs);
		if (typeof goalDeferredPromptTimer.unref === "function") goalDeferredPromptTimer.unref();
	};

	const scheduleGoalContinue = (ctx: ExtensionContext, subprocessSummary?: string, delayMs = 200) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		if (goalContinueTimer) clearTimeout(goalContinueTimer);
		goalContinueTimer = setTimeout(() => {
			try {
				goalContinueTimer = undefined;
				if (!activeGoal || activeGoal.status !== "active") return;
				if (ctx.hasPendingMessages()) return;
				if (isGoalDispatchBlocked(ctx)) {
					scheduleGoalContinue(ctx, subprocessSummary, GOAL_BUSY_RETRY_DELAY_MS);
					return;
				}
				cancelBgStageTimer(ctx, "turn_start");
				pi.sendUserMessage(buildGoalContinuePrompt(activeGoal, subprocessSummary), { deliverAs: "followUp" });
			} catch {
				stopGoalTimers();
			}
		}, delayMs);
		if (typeof goalContinueTimer.unref === "function") goalContinueTimer.unref();
	};

	const scheduleGoalSubprocessPoll = (ctx: ExtensionContext, options?: { logOnly?: boolean; delayMs?: number }) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		if (goalSubprocessPollTimer) clearTimeout(goalSubprocessPollTimer);
		if (options?.logOnly !== undefined) {
			goalLogOnlyWaitActive = options.logOnly;
		}
		if (goalSubprocessWaitStartedAtMs === 0) {
			goalSubprocessWaitStartedAtMs = Date.now();
		}
		const isLogOnly = goalLogOnlyWaitActive;
		const delayMs =
			options?.delayMs ??
			(isLogOnly
				? computeLogOnlyPollDelayMs(goalSubprocessPollCount)
				: computeSubprocessPollDelayMs(goalSubprocessPollCount));
		if (options?.delayMs === undefined) {
			goalSubprocessPollCount += 1;
		}
		mountGoalWidget(ctx);
		goalSubprocessPollTimer = setTimeout(() => {
			try {
				goalSubprocessPollTimer = undefined;
				if (!activeGoal || activeGoal.status !== "active") return;
				const now = Date.now();
				if (activeGoal.budgetMs > 0 && getGoalElapsedMs(activeGoal, now) >= activeGoal.budgetMs) {
					pauseGoalClock(activeGoal, now);
					activeGoal.status = "paused";
					stopGoalTimers();
					syncGoalRetryPolicy(ctx);
					saveGoalCheckpoint(ctx);
					mountGoalWidget(ctx);
					if (ctx.hasUI) {
						ctx.ui.notify(
							`Goal paused: time budget (${formatGoalDuration(activeGoal.budgetMs)}) reached during subprocess wait. Run /goal resume (or /goal resume --budget 2h) to continue.`,
							"warning",
						);
					}
					return;
				}
				if (ctx.hasPendingMessages()) return;
				if (isGoalDispatchBlocked(ctx)) {
					scheduleGoalSubprocessPoll(ctx, { logOnly: isLogOnly, delayMs: GOAL_BUSY_RETRY_DELAY_MS });
					return;
				}
				const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, {
					nowMs: now,
					baseDir: activeGoal.cwd,
				});
				activeGoal.pendingSubprocesses = probe.updated;
				saveGoalCheckpoint(ctx);
				const waitedMs = now - goalSubprocessWaitStartedAtMs;
				const shouldWake =
					isLogOnly ||
					probe.newlyExited.length > 0 ||
					probe.active.length === 0 ||
					waitedMs >= GOAL_MAX_SUBPROCESS_QUIET_POLL_MS;
				if (!shouldWake) {
					scheduleGoalSubprocessPoll(ctx);
					return;
				}
				if (!isLogOnly) {
					goalSubprocessPollCount = 0;
					goalSubprocessWaitStartedAtMs = 0;
				}
				activeGoal.cycle += 1;
				saveGoalCheckpoint(ctx);
				recordWorklog(
					"GOAL",
					`Waking goal cycle ${activeGoal.cycle} (${probe.newlyExited.length} exited, ${probe.active.length} still running)`,
				);
				cancelBgStageTimer(ctx, "turn_start");
				const summary = probe.activeOrRecentSummaryLines.join("\n") || "(no tracked subprocess output)";
				pi.sendUserMessage(buildGoalSubprocessWakePrompt(activeGoal, summary, probe.newlyExited.length), {
					deliverAs: "followUp",
				});
			} catch {
				stopGoalTimers();
			}
		}, delayMs);
		if (typeof goalSubprocessPollTimer.unref === "function") goalSubprocessPollTimer.unref();
	};

	const dispatchGoalRecovery = (ctx: ExtensionContext, errorMessage: string, delayMs: number) => {
		if (goalRecoveryTimer) clearTimeout(goalRecoveryTimer);
		goalRecoveryTimer = setTimeout(() => {
			try {
				goalRecoveryTimer = undefined;
				if (!activeGoal || activeGoal.status !== "active") {
					stopGoalTimers();
					return;
				}
				if (ctx.hasPendingMessages()) {
					stopGoalTimers();
					return;
				}
				if (isGoalDispatchBlocked(ctx)) {
					dispatchGoalRecovery(ctx, errorMessage, GOAL_BUSY_RETRY_DELAY_MS);
					return;
				}
				stopGoalTimers();
				const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, { baseDir: activeGoal.cwd });
				activeGoal.pendingSubprocesses = probe.updated;
				saveGoalCheckpoint(ctx);
				cancelBgStageTimer(ctx, "turn_start");
				const summary =
					probe.activeOrRecentSummaryLines.length > 0 ? probe.activeOrRecentSummaryLines.join("\n") : undefined;
				const recoveryPrompt = buildGoalRecoveryPrompt(activeGoal, errorMessage, summary);
				if (ctx.recoverFailedGoalTurn) {
					void ctx.recoverFailedGoalTurn(recoveryPrompt).then((recovered) => {
						if (!recovered && activeGoal?.status === "active") {
							try {
								pi.sendUserMessage(recoveryPrompt, { deliverAs: "followUp" });
							} catch {
								stopGoalTimers();
							}
						}
					});
				} else {
					pi.sendUserMessage(recoveryPrompt, { deliverAs: "followUp" });
				}
			} catch {
				stopGoalTimers();
			}
		}, delayMs);
		if (typeof goalRecoveryTimer.unref === "function") goalRecoveryTimer.unref();
	};

	const scheduleGoalRecovery = (ctx: ExtensionContext, errorMessage: string) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		stopGoalTimers();
		const now = Date.now();
		activeGoal.transientErrorCount += 1;
		activeGoal.consecutiveTransientErrors += 1;
		activeGoal.lastError = errorMessage;
		appendGoalCycle(activeGoal, {
			cycle: activeGoal.cycle,
			startedAtMs: goalTurnStartedAtMs || now,
			endedAtMs: now,
			outcome: "transient_error",
			summary: `Transient disconnect (#${activeGoal.transientErrorCount})`,
			errorMessage,
		});
		const elapsedMs = getGoalElapsedMs(activeGoal, now);
		if (activeGoal.budgetMs > 0 && elapsedMs >= activeGoal.budgetMs) {
			pauseGoalClock(activeGoal, now);
			activeGoal.status = "paused";
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Goal paused after transient error: time budget (${formatGoalDuration(activeGoal.budgetMs)}) reached. Run /goal resume to continue.`,
					"warning",
				);
			}
			return;
		}
		const remainingBudgetMs = activeGoal.budgetMs > 0 ? Math.max(1_000, activeGoal.budgetMs - elapsedMs) : undefined;
		const computedDelayMs = computeGoalBackoffMs(activeGoal.consecutiveTransientErrors);
		const delayMs = remainingBudgetMs !== undefined ? Math.min(computedDelayMs, remainingBudgetMs) : computedDelayMs;
		goalRecoveryNextAtMs = now + delayMs;
		saveGoalCheckpoint(ctx);
		mountGoalWidget(ctx);
		recordWorklog(
			"GOAL",
			`Transient error on cycle ${activeGoal.cycle} (${errorMessage.slice(0, 100)}) - backing off ${Math.ceil(delayMs / 1000)}s (reset #${activeGoal.transientErrorCount})`,
		);
		if (ctx.hasUI) {
			ctx.ui.notify(
				`Goal survived transient error (reset #${activeGoal.transientErrorCount}) - resuming from cycle ${activeGoal.cycle} in ${Math.ceil(delayMs / 1000)}s`,
				"warning",
			);
			goalRecoveryCountdownTimer = setInterval(() => {
				if (goalRecoveryNextAtMs === undefined) {
					if (goalRecoveryCountdownTimer) {
						clearInterval(goalRecoveryCountdownTimer);
						goalRecoveryCountdownTimer = undefined;
					}
					return;
				}
				goalWidgetRenderRef?.();
				requestRenderRef?.();
			}, 1000);
			if (typeof goalRecoveryCountdownTimer.unref === "function") goalRecoveryCountdownTimer.unref();
		}
		dispatchGoalRecovery(ctx, errorMessage, delayMs);
	};

	const resumeActiveGoalAfterCompaction = (ctx: ExtensionContext) => {
		if (!activeGoal || activeGoal.status !== "active") return;
		if (ctx.hasPendingMessages()) return;
		const lastCycle = activeGoal.cycles[activeGoal.cycles.length - 1];
		if (lastCycle?.outcome === "waiting") {
			const hasPidRunning = activeGoal.pendingSubprocesses.some(
				(p) => p.pid !== undefined && p.status === "running",
			);
			scheduleGoalSubprocessPoll(ctx, { logOnly: !hasPidRunning });
		} else {
			const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, { baseDir: activeGoal.cwd });
			activeGoal.pendingSubprocesses = probe.updated;
			saveGoalCheckpoint(ctx);
			const summary =
				probe.activeOrRecentSummaryLines.length > 0 ? probe.activeOrRecentSummaryLines.join("\n") : undefined;
			scheduleGoalContinue(ctx, summary);
		}
	};

	const finalizeGoalCompleted = (
		goal: GoalCheckpoint,
		ctx: ExtensionContext,
		turnStart: number,
		now: number,
		completeSummary: string,
	) => {
		stopGoalTimers();
		goalActiveToolRefs.clear();
		pauseGoalClock(goal, now);
		goal.status = "completed";
		appendGoalCycle(goal, {
			cycle: goal.cycle,
			startedAtMs: turnStart,
			endedAtMs: now,
			outcome: "completed",
			summary: completeSummary,
			...(goal.lastVerifiedArtifact ? { verifiedArtifact: goal.lastVerifiedArtifact } : {}),
		});
		syncGoalRetryPolicy(ctx);
		saveGoalCheckpoint(ctx);
		clearGoalWidget(ctx);
		const elapsed = formatGoalDuration(getGoalElapsedMs(goal, now));
		recordWorklog(
			"GOAL",
			`Goal completed in ${goal.cycle} cycle(s) (${elapsed}, ${goal.transientErrorCount} resets): ${completeSummary}`,
		);
		if (ctx.hasUI) {
			ctx.ui.notify(
				`Goal complete (${goal.cycle} cycles · ${elapsed} · ${goal.transientErrorCount} resets): ${completeSummary}`,
				"info",
			);
		}
	};

	const runGoalVerification = (
		goal: GoalCheckpoint,
		ctx: ExtensionContext,
		turnStart: number,
		completeSummary: string,
	) => {
		const verifyCommand = goal.verifyCommand;
		if (!verifyCommand) {
			finalizeGoalCompleted(goal, ctx, turnStart, Date.now(), completeSummary);
			return;
		}
		stopGoalTimers();
		const abortController = new AbortController();
		const verifyState = {
			goalId: goal.id,
			command: verifyCommand,
			startedAtMs: Date.now(),
			abort: abortController,
		};
		goalVerifyInFlight = verifyState;
		mountGoalWidget(ctx);
		recordWorklog("GOAL", `Running host --verify check for ${goal.id}: ${verifyCommand}`);

		const chunks: Buffer[] = [];
		let totalBytes = 0;
		const maxRawBytes = 16 * 1024;
		const bashOps = createLocalBashOperations();

		void (async () => {
			let exitCode: number | null = 1;
			let timedOut = false;
			try {
				const res = await bashOps.exec(verifyCommand, goal.cwd, {
					signal: abortController.signal,
					timeout: Math.floor(GOAL_VERIFY_TIMEOUT_MS / 1000),
					onData: (chunk) => {
						chunks.push(chunk);
						totalBytes += chunk.length;
						while (totalBytes > maxRawBytes && chunks.length > 1) {
							totalBytes -= chunks[0].length;
							chunks.shift();
						}
					},
				});
				exitCode = res.exitCode;
			} catch (error) {
				if (abortController.signal.aborted) {
					return;
				}
				const errMsg = error instanceof Error ? error.message : String(error);
				timedOut = /^timeout:/i.test(errMsg);
				if (!timedOut) {
					chunks.push(Buffer.from(`\n${errMsg}\n`, "utf-8"));
				}
				exitCode = null;
			} finally {
				if (goalVerifyInFlight === verifyState) {
					goalVerifyInFlight = undefined;
				}
			}

			if (
				abortController.signal.aborted ||
				!activeGoal ||
				activeGoal.id !== goal.id ||
				activeGoal.status !== "active"
			) {
				return;
			}
			const doneNow = Date.now();
			if (!timedOut && exitCode === 0) {
				finalizeGoalCompleted(activeGoal, ctx, turnStart, doneNow, completeSummary);
				return;
			}

			const rawOut = Buffer.concat(chunks).toString("utf-8");
			const cleanLines = sanitizeBinaryOutput(stripAnsiSequences(rawOut))
				.replace(/\r\n?/g, "\n")
				.split("\n")
				.map((l) => l.trimEnd())
				.filter((l) => l.length > 0);
			const tailText = cleanLines.slice(-60).join("\n").slice(-3600);
			const failSummary = timedOut
				? `Verification timed out: ${verifyCommand}`
				: `Verification failed (exit ${exitCode ?? "unknown"}): ${verifyCommand}`;

			appendGoalCycle(activeGoal, {
				cycle: activeGoal.cycle,
				startedAtMs: turnStart,
				endedAtMs: doneNow,
				outcome: "verification_failed",
				summary: failSummary,
			});

			if (activeGoal.budgetMs > 0 && getGoalElapsedMs(activeGoal, doneNow) >= activeGoal.budgetMs) {
				pauseGoalClock(activeGoal, doneNow);
				activeGoal.status = "paused";
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				mountGoalWidget(ctx);
				if (ctx.hasUI) {
					ctx.ui.notify(
						`Goal paused after failed verification: time budget (${formatGoalDuration(activeGoal.budgetMs)}) reached. Run /goal resume to continue.`,
						"warning",
					);
				}
				return;
			}
			if (activeGoal.maxCycles > 0 && activeGoal.cycle >= activeGoal.maxCycles) {
				pauseGoalClock(activeGoal, doneNow);
				activeGoal.status = "paused";
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				mountGoalWidget(ctx);
				if (ctx.hasUI) {
					ctx.ui.notify(
						`Goal paused after failed verification: max cycles (${activeGoal.maxCycles}) reached. Run /goal resume to continue.`,
						"warning",
					);
				}
				return;
			}

			activeGoal.cycle += 1;
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			recordWorklog("ALERT", `${failSummary} - continuing to cycle ${activeGoal.cycle}`);
			if (ctx.hasUI) {
				ctx.ui.notify(`${failSummary} - feeding failure back into cycle ${activeGoal.cycle}`, "warning");
			}
			const failPrompt = buildGoalVerificationFailedPrompt(activeGoal, verifyCommand, exitCode, tailText, timedOut);
			scheduleDeferredGoalPrompt(ctx, failPrompt);
		})();
	};

	const flushAccumulatedTurnDirectives = (goal: GoalCheckpoint) => {
		if (turnGoalArtifacts.length > 0) {
			goal.lastVerifiedArtifact = turnGoalArtifacts[turnGoalArtifacts.length - 1];
			turnGoalArtifacts = [];
		}
		if (turnGoalNotes.length > 0) {
			goal.lastProgressSummary = turnGoalNotes[turnGoalNotes.length - 1];
			turnGoalNotes = [];
		}
	};

	const handleGoalAgentSettled = (
		event: { aborted: boolean },
		ctx: ExtensionContext,
		startedMidTaskCompact: boolean,
	) => {
		const goal = activeGoal;
		if (!goal || goal.status !== "active") return;
		const now = Date.now();
		const turnStart = goalTurnStartedAtMs || now;
		const assistantMsg = lastAssistantMessage;
		const assistantText = lastAssistantText;
		const wasWatchdogAbort = watchdogAutoAbortedTurn;
		const wasUserInterruptedWait = goalInterruptedWaitByUser;
		lastAssistantMessage = undefined;
		lastAssistantText = "";
		watchdogAutoAbortedTurn = false;
		goalInterruptedWaitByUser = false;

		// Persist any <GOAL_ARTIFACT> / <GOAL_NOTE> captured across multi-turn tool calls in this run.
		flushAccumulatedTurnDirectives(goal);

		// Internal compaction abort (mid-task auto-compact or manual `/compact` while streaming): keep goal active.
		if (event.aborted && (startedMidTaskCompact || ctx.isAbortingForCompaction?.())) {
			saveGoalCheckpoint(ctx);
			return;
		}

		// Watchdog auto-abort (`watchdog: "auto"`): recover up to 3 consecutive times before pausing unattended runs.
		if (event.aborted && wasWatchdogAbort) {
			consecutiveWatchdogAborts += 1;
			if (consecutiveWatchdogAborts <= GOAL_MAX_WATCHDOG_AUTO_RECOVERIES) {
				scheduleGoalRecovery(
					ctx,
					`Reasoning loop auto-aborted by watchdog (${consecutiveWatchdogAborts}/${GOAL_MAX_WATCHDOG_AUTO_RECOVERIES})`,
				);
				return;
			}
		}

		// User Esc abort or Force-Push pre-abort: pause cleanly (never cancel/discard checkpoint).
		if (event.aborted) {
			stopGoalTimers();
			pauseGoalClock(goal, now);
			goal.status = "paused";
			const probe = probeGoalSubprocesses(goal.pendingSubprocesses, { nowMs: now, baseDir: goal.cwd });
			goal.pendingSubprocesses = probe.updated;
			appendGoalCycle(goal, {
				cycle: goal.cycle,
				startedAtMs: turnStart,
				endedAtMs: now,
				outcome: "paused_abort",
				summary: goal.lastProgressSummary ?? "Paused on abort",
			});
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			recordWorklog("GOAL", `Goal paused at cycle ${goal.cycle} (checkpoint saved)`);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Goal paused at cycle ${goal.cycle} (checkpoint saved). Run /goal resume or Option+M with guidance to continue, or /goal stop to cancel.`,
					"warning",
				);
			}
			return;
		}

		// Guard against missing assistant output (e.g., settled without a turn result): never spin blindly.
		if (!assistantMsg) {
			pauseActiveGoal(ctx, "no assistant message received");
			return;
		}

		// Turn ended in error: retry indefinitely on transient network/provider errors; fail only on non-retryable errors.
		if (assistantMsg.stopReason === "error") {
			const errMsg = assistantMsg.errorMessage || "Unknown provider error";
			const ctxWindow = ctx.getContextUsage()?.contextWindow ?? ctx.model?.contextWindow ?? 0;
			const overflow = isContextOverflow(assistantMsg, ctxWindow);
			if (overflow && autoCompactInFlight) {
				saveGoalCheckpoint(ctx);
				return;
			}
			if (!overflow && isRetryableAssistantError(assistantMsg)) {
				scheduleGoalRecovery(ctx, errMsg);
				return;
			}
			stopGoalTimers();
			pauseGoalClock(goal, now);
			goal.status = "failed";
			goal.lastError = errMsg;
			appendGoalCycle(goal, {
				cycle: goal.cycle,
				startedAtMs: turnStart,
				endedAtMs: now,
				outcome: "failed",
				summary: `Stopped on non-retryable error: ${errMsg.slice(0, 120)}`,
				errorMessage: errMsg,
			});
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			recordWorklog("ALERT", `Goal failed on non-retryable error: ${errMsg.slice(0, 140)}`);
			if (ctx.hasUI) {
				ctx.ui.notify(`Goal stopped on non-retryable error: ${errMsg}`, "error");
			}
			return;
		}

		// Completed assistant turn
		goal.consecutiveTransientErrors = 0;
		consecutiveWatchdogAborts = 0;
		const isCleanStop = assistantMsg.stopReason === "stop";
		const directives = parseGoalDirectives(assistantText);
		if (directives.artifact) {
			goal.lastVerifiedArtifact = directives.artifact;
		}
		const fallbackSummary = assistantText
			.split("\n")
			.map((l) => l.trim())
			.find((l) => l.length > 0 && !l.startsWith("<GOAL_"))
			?.slice(0, 140);
		if (directives.note || (isCleanStop && directives.completeSummary)) {
			goal.lastProgressSummary = directives.note ?? directives.completeSummary;
		} else if (!wasUserInterruptedWait && !goal.lastProgressSummary && fallbackSummary) {
			goal.lastProgressSummary = fallbackSummary;
		}

		const effectiveWait = isCleanStop ? directives.wait : undefined;
		if (effectiveWait) {
			upsertGoalSubprocess(goal, {
				pid: effectiveWait.pid,
				command: effectiveWait.reason,
				toolName: "detached",
				logPath: effectiveWait.logPath,
				reason: effectiveWait.reason,
				startedAtMs: now,
				updatedAtMs: now,
				status: effectiveWait.pid !== undefined ? "running" : "unknown",
			});
		}

		if (isCleanStop && directives.completeSummary) {
			runGoalVerification(goal, ctx, turnStart, directives.completeSummary);
			return;
		}

		// Check active time budget or max cycles before advancing
		if (goal.budgetMs > 0 && getGoalElapsedMs(goal, now) >= goal.budgetMs) {
			stopGoalTimers();
			pauseGoalClock(goal, now);
			goal.status = "paused";
			appendGoalCycle(goal, {
				cycle: goal.cycle,
				startedAtMs: turnStart,
				endedAtMs: now,
				outcome: "progress",
				summary: goal.lastProgressSummary ?? "Time budget reached",
				...(goal.lastVerifiedArtifact ? { verifiedArtifact: goal.lastVerifiedArtifact } : {}),
			});
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Goal paused: time budget (${formatGoalDuration(goal.budgetMs)}) reached at cycle ${goal.cycle}. Run /goal resume (or /goal resume --budget 2h) to extend.`,
					"warning",
				);
			}
			return;
		}
		if (goal.maxCycles > 0 && goal.cycle >= goal.maxCycles) {
			stopGoalTimers();
			pauseGoalClock(goal, now);
			goal.status = "paused";
			appendGoalCycle(goal, {
				cycle: goal.cycle,
				startedAtMs: turnStart,
				endedAtMs: now,
				outcome: "progress",
				summary: goal.lastProgressSummary ?? "Max cycles reached",
				...(goal.lastVerifiedArtifact ? { verifiedArtifact: goal.lastVerifiedArtifact } : {}),
			});
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Goal paused: max cycles (${goal.maxCycles}) reached. Run /goal resume (or /goal resume --max-cycles 50) to continue.`,
					"warning",
				);
			}
			return;
		}

		const probe = probeGoalSubprocesses(goal.pendingSubprocesses, { nowMs: now, baseDir: goal.cwd });
		goal.pendingSubprocesses = probe.updated;

		// If the user asked a side-question during GOAL WAIT and the waited subprocess is still running, return to polling without burning a cycle.
		if (wasUserInterruptedWait && !effectiveWait && probe.active.length > 0) {
			saveGoalCheckpoint(ctx);
			scheduleGoalSubprocessPoll(ctx, { logOnly: false });
			return;
		}

		// Check whether the specific subprocess targeted by `<GOAL_WAIT ...>` is still running (or PID-less without an exited match).
		if (effectiveWait) {
			const waitLogKey = effectiveWait.logPath
				? getPathComparisonKey(resolveGoalLogPath(effectiveWait.logPath, goal.cwd))
				: undefined;
			const matchingUpdated = probe.updated.find(
				(p) =>
					(effectiveWait.pid !== undefined && p.pid === effectiveWait.pid) ||
					(waitLogKey !== undefined &&
						p.logPath !== undefined &&
						getPathComparisonKey(resolveGoalLogPath(p.logPath, goal.cwd)) === waitLogKey),
			);
			const targetStillPending =
				matchingUpdated?.status === "running" ||
				(effectiveWait.pid === undefined && matchingUpdated?.status !== "exited");
			if (targetStillPending) {
				appendGoalCycle(goal, {
					cycle: goal.cycle,
					startedAtMs: turnStart,
					endedAtMs: now,
					outcome: "waiting",
					summary: effectiveWait.reason,
					...(goal.lastVerifiedArtifact ? { verifiedArtifact: goal.lastVerifiedArtifact } : {}),
				});
				saveGoalCheckpoint(ctx);
				scheduleGoalSubprocessPoll(ctx, { logOnly: matchingUpdated?.pid === undefined });
				return;
			}
		}

		appendGoalCycle(goal, {
			cycle: goal.cycle,
			startedAtMs: turnStart,
			endedAtMs: now,
			outcome: "progress",
			summary: goal.lastProgressSummary ?? `Completed cycle ${goal.cycle}`,
			...(goal.lastVerifiedArtifact ? { verifiedArtifact: goal.lastVerifiedArtifact } : {}),
		});
		goal.cycle += 1;
		saveGoalCheckpoint(ctx);
		mountGoalWidget(ctx);
		if (!ctx.hasPendingMessages()) {
			const summary =
				probe.activeOrRecentSummaryLines.length > 0 ? probe.activeOrRecentSummaryLines.join("\n") : undefined;
			scheduleGoalContinue(ctx, summary);
		}
	};

	const stopToolProbeTimer = () => {
		if (toolProbeTimer) {
			clearInterval(toolProbeTimer);
			toolProbeTimer = undefined;
		}
		toolProbeInFlight = false;
	};

	const probeActiveBashProcess = () => {
		if (toolProbeInFlight || process.platform === "win32") return;
		const primary = pickPrimaryActiveTool();
		if (!primary || primary.toolName !== "bash") return;
		toolProbeInFlight = true;
		const callId = primary.toolCallId;
		const targetDir = primary.targetDir ?? activeCtx?.cwd;
		const startedAt = primary.startedAt;

		execFile(
			"ps",
			["-axo", "pid=,ppid=,pcpu=,rss=,state=,comm="],
			{ timeout: 1500, maxBuffer: 512 * 1024 },
			(err, stdout) => {
				const live = activeTools.get(callId);
				if (!err && live && typeof stdout === "string") {
					live.procInfo = parsePsDescendants(stdout, process.pid);
					const tracked = goalActiveToolRefs.get(callId);
					if (tracked && live.procInfo?.leafPid && tracked.ref.pid !== live.procInfo.leafPid) {
						const pidCheck = probeOsPidIdentity(live.procInfo.leafPid, {
							startedAtMs: tracked.ref.startedAtMs,
						});
						if (pidCheck.alive) {
							tracked.ref.pid = live.procInfo.leafPid;
							if (pidCheck.procStartTag) tracked.ref.procStartTag = pidCheck.procStartTag;
							tracked.ref.updatedAtMs = Date.now();
							if (activeGoal?.status === "active" && activeGoal.id === tracked.goalId) {
								upsertGoalSubprocess(activeGoal, tracked.ref);
								saveGoalCheckpoint();
							}
						}
					}
				}
				// Lightweight async 1-level check for files modified in targetDir since tool start
				const finish = () => {
					toolProbeInFlight = false;
					if (activeTools.has(callId)) {
						toolWidgetRenderRef?.();
						requestRenderRef?.();
					}
				};
				if (!live || !targetDir) {
					finish();
					return;
				}
				void (async () => {
					try {
						const entries = await readdir(targetDir, { withFileTypes: true });
						let newest: { name: string; mtimeMs: number } | undefined;
						let checked = 0;
						for (const ent of entries) {
							if (ent.name.startsWith(".")) continue;
							if (!ent.isFile()) continue;
							checked += 1;
							if (checked > 80) break;
							try {
								const st = await stat(join(targetDir, ent.name));
								if (st.mtimeMs >= startedAt - 1000 && (!newest || st.mtimeMs > newest.mtimeMs)) {
									newest = { name: ent.name, mtimeMs: st.mtimeMs };
								}
							} catch {
								// Ignore transient files
							}
						}
						const stillLive = activeTools.get(callId);
						if (stillLive && newest) {
							const prevMtime = stillLive.recentTouchedFile?.mtimeMs ?? 0;
							stillLive.recentTouchedFile = newest;
							if (newest.mtimeMs > prevMtime && activeCtx) {
								scheduleWorkspaceRetrievalSync(activeCtx, { full: false, delayMs: 1200 });
							}
						}
					} catch {
						// Ignore inaccessible dirs
					} finally {
						finish();
					}
				})();
			},
		);
	};

	const startToolProbeTimer = () => {
		stopToolProbeTimer();
		probeActiveBashProcess();
		toolProbeTimer = setInterval(() => {
			if (activeTools.size === 0) {
				stopToolProbeTimer();
				return;
			}
			probeActiveBashProcess();
		}, 2000);
		if (typeof toolProbeTimer.unref === "function") toolProbeTimer.unref();
	};

	const clearToolWidget = (ctx?: ExtensionContext) => {
		stopToolProbeTimer();
		activeTools.clear();
		const target = ctx ?? activeCtx;
		if (toolWidgetMounted && target?.hasUI) {
			target.ui.setWidget("porkipi-tool", undefined);
		}
		toolWidgetMounted = false;
		toolWidgetRenderRef = undefined;
		requestRenderRef?.();
	};

	const pickPrimaryActiveTool = (): ToolLiveState | undefined => {
		let fallback: ToolLiveState | undefined;
		for (const item of activeTools.values()) {
			if (item.toolName === "bash" || item.toolName === "web_fetch" || item.toolName.startsWith("mcp__")) {
				return item;
			}
			fallback = item;
		}
		return fallback;
	};

	const mountToolWidget = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		if (toolWidgetMounted) {
			toolWidgetRenderRef?.();
			requestRenderRef?.();
			return;
		}
		toolWidgetMounted = true;
		ctx.ui.setWidget("porkipi-tool", (tui, thm) => {
			toolWidgetRenderRef = () => tui.requestRender();
			return {
				render(width: number): string[] {
					const toolLive = pickPrimaryActiveTool();
					if (!toolLive) return [];
					const now = Date.now();
					const elapsedMs = Math.max(0, now - toolLive.startedAt);
					const isLongTool =
						toolLive.toolName === "bash" ||
						toolLive.toolName === "web_fetch" ||
						toolLive.toolName.startsWith("mcp__");
					// Avoid flashing for sub-second local file reads/greps
					if (!isLongTool && elapsedMs < 1000) return [];

					const spin = COMPACT_SPINNER_FRAMES[toolSpinnerFrame % COMPACT_SPINNER_FRAMES.length];
					const label = toolLive.toolName.replace(/^mcp__/, "").toUpperCase();
					const extraCount = activeTools.size > 1 ? ` (+${activeTools.size - 1})` : "";

					let bar: string;
					let timePart: string;
					if (toolLive.timeoutSec && toolLive.timeoutSec > 0) {
						const ratio = Math.min(1, elapsedMs / (toolLive.timeoutSec * 1000));
						bar = renderContextBar(ratio, 10);
						timePart = `${formatDurationCompact(elapsedMs)} / ${formatDurationCompact(toolLive.timeoutSec * 1000)}`;
					} else {
						bar = renderPulseBar(toolSpinnerFrame, 10, 3);
						timePart = formatDurationCompact(elapsedMs);
					}

					let ioPart: string;
					if (toolLive.outputBytes > 0) {
						const sinceMs = toolLive.lastOutputAt ? now - toolLive.lastOutputAt : 0;
						const freshness = sinceMs < 2000 ? "streaming" : `quiet ${formatDurationCompact(sinceMs)}`;
						ioPart = `${toolLive.outputLines} lines (${formatMemBytes(toolLive.outputBytes)} · ${freshness})`;
					} else if (toolLive.procInfo) {
						const piInfo = toolLive.procInfo;
						const stateWord = piInfo.isRunning ? "active" : "waiting/API";
						const pipeHint = toolLive.bufferedByPipe ? ` · | ${toolLive.bufferedByPipe} buffers stdout` : "";
						ioPart = `${piInfo.leafName} ${stateWord} (CPU ${piInfo.totalCpuPct.toFixed(1)}% · ${formatMemBytes(piInfo.totalRssBytes)})${pipeHint}`;
					} else if (toolLive.bufferedByPipe && elapsedMs >= 2000) {
						ioPart = `buffered by | ${toolLive.bufferedByPipe} until exit`;
					} else if (elapsedMs >= 3000) {
						ioPart = "running quietly (no stdout yet)";
					} else {
						ioPart = "running…";
					}

					const touchedNote =
						toolLive.recentTouchedFile && now - toolLive.recentTouchedFile.mtimeMs < 600_000
							? ` · edited ${toolLive.recentTouchedFile.name} ${formatDurationCompact(Math.max(0, now - toolLive.recentTouchedFile.mtimeMs))} ago`
							: "";

					const bgUi = formatToolBgCompactionStatus(toolLive.toolName, getBgCompactionUiState(ctx));
					const bgNote = bgUi
						? thm.fg("borderMuted", " · ") +
							(bgUi.activeOnGpu
								? thm.bold(thm.fg(bgUi.tone, bgUi.statusMessage))
								: thm.fg(bgUi.tone, bgUi.statusMessage))
						: "";

					const line1 =
						thm.bold(thm.fg("warning", `${spin} ${label}${extraCount}`)) +
						" " +
						thm.fg("borderMuted", "[") +
						thm.fg("warning", bar) +
						thm.fg("borderMuted", "] ") +
						thm.bold(thm.fg("text", timePart)) +
						thm.fg("borderMuted", " · ") +
						thm.fg("mdLink", `${ioPart}${touchedNote}`) +
						bgNote +
						thm.fg("borderMuted", " · ") +
						thm.fg("dim", "Esc aborts");

					const out: string[] = [truncateToWidth(line1, width, "…")];
					if (toolLive.commandSummary) {
						const prefix = toolLive.toolName === "bash" ? "  $ " : "  ▸ ";
						out.push(truncateToWidth(thm.fg("dim", `${prefix}${toolLive.commandSummary}`), width, "…"));
					}
					for (const tailLine of toolLive.tailLines.slice(-2)) {
						out.push(truncateToWidth(`${thm.fg("border", "  │ ")}${thm.fg("muted", tailLine)}`, width, "…"));
					}
					return out;
				},
				invalidate() {},
			};
		});
		toolWidgetRenderRef?.();
		requestRenderRef?.();
	};

	const renderAlertWidget = (ctx: ExtensionContext, message: string, severe: boolean) => {
		if (!ctx.hasUI) return;
		alertWidgetMounted = true;
		ctx.ui.setWidget("porkipi-alert", (_tui, thm) => ({
			render(width: number): string[] {
				const tag = severe ? thm.bold(thm.fg("error", " ⚠ ALERT ")) : thm.bold(thm.fg("warning", " ⚠ WATCHDOG "));
				const body = `${tag} ${thm.fg("text", message)} ${thm.fg("dim", "(Option+M force-push · Esc abort)")}`;
				return [truncateToWidth(body, width, "…")];
			},
			invalidate() {},
		}));
	};

	const updateThinkingWidget = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		if (!config.ticker || telemetry.phase !== "thinking" || telemetry.thinkingBuffer.trim().length === 0) {
			clearThinkingWidget(ctx);
			return;
		}
		// Mount once per thinking phase; render() reads live telemetry directly on each TUI redraw.
		if (thinkingWidgetMounted) return;
		thinkingWidgetMounted = true;
		ctx.ui.setWidget("porkipi-think", (_tui, thm) => ({
			render(width: number): string[] {
				const now = Date.now();
				const elapsedMs = Math.max(100, now - (telemetry.thinkingStartedAt ?? telemetry.requestStartedAt));
				const estTokens = Math.max(1, Math.round(telemetry.thinkingChars / 4));
				const tokPerSec = estTokens / (elapsedMs / 1000);
				const modelLabel = (ctx.model?.id ?? "local").toUpperCase();
				const header =
					thm.fg("border", "┌─ ") +
					thm.bold(thm.fg("mdLink", `${modelLabel} THINKING`)) +
					thm.fg(
						"dim",
						` · ~${formatTokens(estTokens)} tok · ${formatDurationCompact(elapsedMs)} · ${tokPerSec.toFixed(1)} tok/s`,
					) +
					thm.fg("border", " ── ") +
					thm.fg("dim", "Option+M force-push · Esc abort");
				const thoughtLines = formatRollingThoughtLines(telemetry.thinkingBuffer, Math.max(24, width - 5), 3);
				const out = [truncateToWidth(header, width, "…")];
				for (const line of thoughtLines) {
					out.push(truncateToWidth(`${thm.fg("border", "│")}  ${thm.fg("thinkingText", line)}`, width, "…"));
				}
				return out;
			},
			invalidate() {},
		}));
	};

	const startTickTimer = (ctx: ExtensionContext) => {
		stopTickTimer();
		tickTimer = setInterval(() => {
			if (telemetry.phase === "idle") {
				stopTickTimer();
				return;
			}
			// Stall detection while waiting on provider (not while executing a bash/tool command)
			if (
				config.watchdog !== "off" &&
				(telemetry.phase === "thinking" || telemetry.phase === "streaming") &&
				telemetry.lastDeltaAt > 0
			) {
				const silentMs = Date.now() - telemetry.lastDeltaAt;
				if (silentMs >= 30_000 && !telemetry.stallAlert) {
					telemetry.stallAlert = `Stream silent for ${Math.round(silentMs / 1000)}s`;
					renderAlertWidget(ctx, telemetry.stallAlert, false);
					recordWorklog("ALERT", telemetry.stallAlert, { dedupeKey: "stall" });
				}
			}
			// Capture rotating live educational blurbs into in-memory /worklog once per 10s slot (not persisted to disk to avoid boilerplate bloat)
			if (config.learn && (telemetry.phase === "thinking" || telemetry.phase === "streaming")) {
				const now = Date.now();
				const elapsedMs =
					telemetry.phase === "thinking"
						? now - (telemetry.thinkingStartedAt ?? telemetry.requestStartedAt)
						: now - (telemetry.firstTokenAt ?? telemetry.requestStartedAt);
				const slot = Math.floor(Math.max(0, elapsedMs) / 10_000);
				const slotKey = `live:${telemetry.completedTurnCount}:${telemetry.phase}:${slot}`;
				if (slotKey !== lastLoggedLiveSlotKey) {
					lastLoggedLiveSlotKey = slotKey;
					const chars = telemetry.phase === "thinking" ? telemetry.thinkingChars : telemetry.streamedChars;
					const estTok = chars > 0 ? Math.max(1, Math.round(chars / 4)) : undefined;
					const liveTps = estTok && elapsedMs >= 100 ? estTok / (elapsedMs / 1000) : undefined;
					const blurb = buildLearningMicroInsight(telemetry.lastTurn, telemetry.completedTurnCount, {
						phase: telemetry.phase,
						elapsedMs,
						estTokens: estTok,
						liveTokPerSec: liveTps,
					});
					recordWorklog("LEARN", blurb, { dedupeKey: slotKey, persist: false });
				}
			}
			if (telemetry.phase === "thinking" && config.ticker) {
				updateThinkingWidget(ctx);
			}
			if (activeTools.size > 0) {
				toolSpinnerFrame = (toolSpinnerFrame + 1) % 1000;
				flushPrewarmTelemetry(ctx);
				syncBgStageWorkingMessage(ctx);
				toolWidgetRenderRef?.();
			}
			requestRenderRef?.();
		}, 250);
		if (typeof tickTimer.unref === "function") tickTimer.unref();
	};

	const installPorkiFooter = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		if (!config.hud) {
			ctx.ui.setFooter(undefined);
			requestRenderRef = undefined;
			return;
		}
		ctx.ui.setFooter((tui, thm, footerData) => {
			requestRenderRef = () => tui.requestRender();
			const unsubBranch = footerData.onBranchChange(() => tui.requestRender());

			const renderLeftRight = (left: string, right: string, width: number): string => {
				const lw = visibleWidth(left);
				const rw = visibleWidth(right);
				if (lw + 2 + rw <= width) {
					return `${left}${" ".repeat(width - lw - rw)}${right}`;
				}
				const maxLeft = Math.max(8, width - rw - 2);
				if (maxLeft >= 12 && rw < width - 10) {
					const truncLeft = truncateToWidth(left, maxLeft, "…");
					const pad = Math.max(1, width - visibleWidth(truncLeft) - rw);
					return `${truncLeft}${" ".repeat(pad)}${right}`;
				}
				return truncateToWidth(`${left}  ${right}`, width, "…");
			};

			const buildPhaseBadge = (): string => {
				const now = Date.now();
				if (compactionLive.active) {
					const pct = getCurrentCompactionPercent();
					const bar = renderContextBar(pct / 100, 8);
					const secs = formatDurationCompact(now - compactionLive.startedAt);
					return (
						thm.bold(thm.fg("warning", `COMPACT ${pct}%`)) +
						thm.fg("borderMuted", " [") +
						thm.fg(pct >= 90 ? "success" : "warning", bar) +
						thm.fg("borderMuted", "]") +
						thm.fg("dim", ` ${secs}`)
					);
				}
				if (telemetry.phase === "prefill") {
					const secs = formatDurationCompact(now - telemetry.requestStartedAt);
					return thm.bold(thm.fg("warning", `PREFILL ${secs}`));
				}
				if (telemetry.phase === "thinking") {
					const elapsed = Math.max(100, now - (telemetry.thinkingStartedAt ?? telemetry.requestStartedAt));
					const estTok = Math.max(1, Math.round(telemetry.thinkingChars / 4));
					const tps = estTok / (elapsed / 1000);
					return (
						thm.bold(thm.fg("mdLink", `THINK ~${formatTokens(estTok)}`)) +
						thm.fg("dim", ` · ${tps.toFixed(1)} t/s · ${formatDurationCompact(elapsed)}`)
					);
				}
				if (telemetry.phase === "streaming") {
					const elapsed = Math.max(100, now - (telemetry.firstTokenAt ?? telemetry.requestStartedAt));
					const estTok = Math.max(1, Math.round(telemetry.streamedChars / 4));
					const tps = estTok / (elapsed / 1000);
					return thm.bold(thm.fg("accent", `STREAM ${tps.toFixed(1)} t/s`));
				}
				if (telemetry.phase === "tool") {
					const secs = formatDurationCompact(now - (telemetry.toolStartedAt ?? now));
					const toolName = telemetry.activeToolName ?? "tool";
					const bgUi = formatToolBgCompactionStatus(toolName, getBgCompactionUiState(ctx));
					const bgBadge = bgUi
						? thm.fg("borderMuted", " · ") +
							(bgUi.activeOnGpu
								? thm.bold(thm.fg(bgUi.tone, bgUi.badgeLabel))
								: thm.fg(bgUi.tone, bgUi.badgeLabel))
						: "";
					return thm.bold(thm.fg("warning", `TOOL ${toolName}`)) + thm.fg("dim", ` ${secs}`) + bgBadge;
				}
				// Idle: show last turn PGX telemetry
				const parts: string[] = [thm.fg("success", "READY")];
				const idleBg = getBgCompactionUiState(ctx);
				if (idleBg?.inFlight) {
					parts.push(thm.bold(thm.fg("accent", "BG COMPACT")));
				} else if (idleBg?.prewarmInFlight) {
					parts.push(thm.bold(thm.fg("mdLink", "KV PREWARM")));
				}
				const lt = telemetry.lastTurn;
				if (telemetry.lastDecodeTokPerSec !== undefined && telemetry.lastDecodeTokPerSec > 0) {
					parts.push(thm.fg("mdLink", `${telemetry.lastDecodeTokPerSec.toFixed(1)} t/s`));
				}
				if (lt?.dflashTokPerRound !== undefined && lt.dflashTokPerRound >= 1.1) {
					const dfText = `DFLASH ${lt.dflashTokPerRound.toFixed(1)}x`;
					parts.push(
						lt.dflashTokPerRound >= 3.0
							? thm.fg("success", dfText)
							: lt.dflashTokPerRound >= 2.0
								? thm.fg("mdLink", dfText)
								: thm.fg("muted", dfText),
					);
				}
				if (lt) {
					const arch = resolveModelArchSpec(lt.modelId, {
						targetWeightBytes: lt.targetWeightBytes,
						dflashWeightBytes: lt.dflashWeightBytes,
						kvCacheFormat: lt.kvCacheFormat,
					});
					const roof = arch ? computeRooflineStats(lt, arch) : undefined;
					if (roof && roof.impliedMinSpecMultiplier === undefined) {
						const bwPct = Math.min(100, Math.round(roof.bandwidthUtilPct));
						const bwText = `BW ${bwPct}%`;
						parts.push(
							bwPct >= 80
								? thm.fg("success", bwText)
								: bwPct >= 50
									? thm.fg("mdLink", bwText)
									: thm.fg("dim", bwText),
						);
					}
				}
				if (lt?.prefillTokPerSec !== undefined && lt.prefillTokPerSec >= 100 && lt.promptNew >= 64) {
					parts.push(thm.fg("dim", `PP ${formatCompactCount(lt.prefillTokPerSec)}/s`));
				}
				if (telemetry.lastTtftMs !== undefined) {
					parts.push(thm.fg("dim", `TTFT ${formatDurationCompact(telemetry.lastTtftMs)}`));
				}
				if (telemetry.lastKvHitRate !== undefined) {
					const pct = telemetry.lastKvHitRate;
					const displayPct = pct > 99 && pct < 100 ? 99 : Math.round(pct);
					const kvText = `KV ${displayPct}%`;
					parts.push(
						pct >= 80
							? thm.fg("success", kvText)
							: pct >= 40
								? thm.fg("warning", kvText)
								: thm.fg("error", kvText),
					);
				}
				return parts.join(thm.fg("borderMuted", " · "));
			};

			return {
				render(width: number): string[] {
					const cwdText = formatCwdForFooter(ctx.cwd, process.env.HOME || process.env.USERPROFILE);
					const branch = footerData.getGitBranch();
					const sessionName = pi.getSessionName();
					let pathBlock =
						thm.bold(thm.fg("accent", "PORKIPI")) + thm.fg("borderMuted", " // ") + thm.fg("muted", cwdText);
					if (branch) pathBlock += thm.fg("mdLink", ` (${branch})`);
					if (sessionName) pathBlock += thm.fg("dim", ` · ${sessionName}`);
					const updateLabel = getUpdateIndicatorLabel();
					if (updateLabel) {
						pathBlock += thm.fg("borderMuted", " · ") + thm.bold(thm.fg("warning", updateLabel));
					}

					const line1 = renderLeftRight(pathBlock, buildPhaseBadge(), width);

					// Context pressure bar tuned for local 30B models (Muse 262k window)
					const usage = ctx.getContextUsage();
					const ctxWindow = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
					const ctxTokens = usage?.tokens ?? 0;
					const ctxPercent = usage?.percent ?? (ctxWindow > 0 ? (ctxTokens / ctxWindow) * 100 : 0);
					const bar = renderContextBar(ctxPercent / 100, 10);

					// Local 30B quality/prefill color thresholds: green < 32k, accent/link 32-64k, amber 64-128k, red > 128k (or > 75%)
					const barColor =
						ctxTokens > 128_000 || ctxPercent > 75
							? "error"
							: ctxTokens > 64_000 || ctxPercent > 50
								? "warning"
								: ctxTokens > 32_000
									? "mdLink"
									: "success";

					const ctxDisplay =
						usage?.tokens != null
							? `${formatTokens(ctxTokens)}/${formatTokens(ctxWindow)} ${ctxPercent.toFixed(0)}%`
							: `?/${formatTokens(ctxWindow)}`;

					// Session totals cached by (sessionId, leafId, entryCount) so streaming renders stay O(1)
					const sessionId = ctx.sessionManager.getSessionId();
					const leafId = ctx.sessionManager.getLeafId();
					const entries = ctx.sessionManager.getEntries();
					if (
						!cachedTotals ||
						cachedTotals.sessionId !== sessionId ||
						cachedTotals.leafId !== leafId ||
						cachedTotals.entryCount !== entries.length
					) {
						let totalIn = 0;
						let totalOut = 0;
						let totalCacheRead = 0;
						let totalCost = 0;
						for (const entry of entries) {
							if (entry.type === "usage" && entry.usage) {
								totalIn += entry.usage.input ?? 0;
								totalOut += entry.usage.output ?? 0;
								totalCacheRead += entry.usage.cacheRead ?? 0;
								totalCost += entry.usage.cost?.total ?? 0;
							} else if (entry.type === "message" && entry.message.role === "assistant" && entry.message.usage) {
								totalIn += entry.message.usage.input ?? 0;
								totalOut += entry.message.usage.output ?? 0;
								totalCacheRead += entry.message.usage.cacheRead ?? 0;
								totalCost += entry.message.usage.cost?.total ?? 0;
							} else if (
								entry.type === "message" &&
								entry.message.role === "toolResult" &&
								entry.message.usage
							) {
								totalIn += entry.message.usage.input ?? 0;
								totalOut += entry.message.usage.output ?? 0;
								totalCacheRead += entry.message.usage.cacheRead ?? 0;
								totalCost += entry.message.usage.cost?.total ?? 0;
							} else if ((entry.type === "branch_summary" || entry.type === "compaction") && entry.usage) {
								totalIn += entry.usage.input ?? 0;
								totalOut += entry.usage.output ?? 0;
								totalCacheRead += entry.usage.cacheRead ?? 0;
								totalCost += entry.usage.cost?.total ?? 0;
							}
						}
						cachedTotals = {
							sessionId,
							leafId,
							entryCount: entries.length,
							totalIn,
							totalOut,
							totalCacheRead,
							totalCost,
						};
					}
					const { totalCost } = cachedTotals;

					// Keep bottom bar strictly dynamic & high-signal (static config & cumulative totals live in /explain HUD)
					const leftStats: string[] = [
						thm.fg("borderMuted", "[") +
							thm.fg(barColor, bar) +
							thm.fg("borderMuted", "] ") +
							thm.fg(barColor, ctxDisplay),
					];
					if (ctxTokens > 0) {
						const activeArch = resolveModelArchSpec(
							ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : telemetry.lastTurn?.modelId,
							{
								targetWeightBytes: telemetry.lastTurn?.targetWeightBytes,
								dflashWeightBytes: telemetry.lastTurn?.dflashWeightBytes,
								kvCacheFormat: telemetry.lastTurn?.kvCacheFormat,
							},
						);
						if (activeArch) {
							const kvMem = computeKvMemoryStats(activeArch, ctxTokens);
							if (kvMem.kvTotalBytes > 0) {
								leftStats.push(thm.fg("muted", `${formatMemBytes(kvMem.kvTotalBytes)} KV`));
							}
						}
					}
					const confPct =
						telemetry.lastTurn?.meanTop1Prob !== undefined && (telemetry.lastTurn.entropyTokenCount ?? 0) >= 4
							? Math.round(telemetry.lastTurn.meanTop1Prob * 100)
							: telemetry.lastTurn?.meanEntropyBits !== undefined &&
									(telemetry.lastTurn.entropyTokenCount ?? 0) >= 4
								? Math.round(2 ** -telemetry.lastTurn.meanEntropyBits * 100)
								: undefined;
					if (confPct !== undefined) {
						const clampedConf = Math.max(0, Math.min(100, confPct));
						const confColor = clampedConf < 50 ? "warning" : clampedConf >= 75 ? "success" : "muted";
						leftStats.push(thm.fg(confColor, `conf ${clampedConf}%`));
					}
					if (
						telemetry.phase === "streaming" &&
						telemetry.thinkingChars > 0 &&
						telemetry.thinkingChars + telemetry.visibleChars > 0
					) {
						const liveThinkPct = Math.round(
							(telemetry.thinkingChars / (telemetry.thinkingChars + telemetry.visibleChars)) * 100,
						);
						if (liveThinkPct > 0) {
							leftStats.push(thm.fg(liveThinkPct >= 75 ? "warning" : "muted", `think ${liveThinkPct}%`));
						}
					} else if (
						telemetry.lastTurn &&
						telemetry.lastTurn.reasoningTokens > 0 &&
						telemetry.lastTurn.predictedTokens > 0
					) {
						const thinkPct = Math.round(
							(telemetry.lastTurn.reasoningTokens / telemetry.lastTurn.predictedTokens) * 100,
						);
						leftStats.push(thm.fg(thinkPct >= 75 ? "warning" : "muted", `think ${thinkPct}%`));
					}
					if (totalCost > 0) {
						leftStats.push(thm.fg("dim", `$${totalCost.toFixed(3)}`));
					}

					// Right side: active provider/model + thinking effort pill
					const modelId = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "no-model";
					const thinking = pi.getThinkingLevel();
					const thinkingColor = thm.getThinkingBorderColor(thinking);
					let modelRight = thm.fg("muted", modelId);
					if (ctx.model?.reasoning) {
						const tag = telemetry.overrideThinkingLevel !== undefined ? `${thinking} (1-turn)` : thinking;
						modelRight += thm.fg("borderMuted", " · ") + thinkingColor(tag);
					}

					// Fit whole metric pills so narrow terminals drop trailing pills cleanly instead of chopping a metric mid-token
					const maxLeftWidth = Math.max(12, width - visibleWidth(modelRight) - 2);
					const sepStyled = thm.fg("borderMuted", " · ");
					let fittedLeft = "";
					let fittedWidth = 0;
					for (let i = 0; i < leftStats.length; i++) {
						const pill = leftStats[i];
						const sep = i === 0 ? "" : sepStyled;
						const pw = visibleWidth(pill) + (i === 0 ? 0 : 3);
						if (i > 0 && fittedWidth + pw > maxLeftWidth) break;
						fittedLeft += sep + pill;
						fittedWidth += pw;
					}

					const line2 = renderLeftRight(fittedLeft, modelRight, width);
					const lines = [line1, line2];

					if (config.learn) {
						if (compactionLive.active) {
							const phaseElapsedMs = Math.max(100, Date.now() - compactionLive.phaseStartedAt);
							let compactNarration: string;
							if (compactionLive.phase === "preparing" || compactionLive.phase === "prefill") {
								const condenseTok = Math.max(0, compactionLive.tokensBefore - compactionLive.keepRecentTokens);
								compactNarration = `[COMPACT 1/3] GPU prefilling ~${formatCompactCount(condenseTok)} older tok to summarize (keeping ~${formatCompactCount(compactionLive.keepRecentTokens)} verbatim)`;
							} else if (compactionLive.phase === "thinking") {
								const estTok = Math.max(1, Math.round(compactionLive.thinkingChars / 4));
								const tps = estTok / (phaseElapsedMs / 1000);
								compactNarration = `[COMPACT 2/3] Reasoning over history (~${formatCompactCount(estTok)} tok · ${tps.toFixed(1)} t/s) — distilling files & decisions`;
							} else if (compactionLive.phase === "writing") {
								const estTok = Math.max(1, Math.round(compactionLive.summaryChars / 4));
								const tps = estTok / (phaseElapsedMs / 1000);
								const sec = compactionLive.currentSection ? ` (${compactionLive.currentSection})` : "";
								compactNarration = `[COMPACT 3/3] Streaming summary (~${formatCompactCount(estTok)} tok · ${tps.toFixed(1)} t/s)${sec} — KV resets once after save`;
							} else {
								compactNarration = "[COMPACT] Saving checkpoint & refreshing context window...";
							}
							const learnLine =
								thm.fg("warning", "live") +
								thm.fg("borderMuted", " // ") +
								thm.fg("dim", compactNarration) +
								thm.fg("borderMuted", " · ") +
								thm.fg("muted", "/explain compact");
							lines.push(truncateToWidth(learnLine, width, "…"));
						} else {
							const now = Date.now();
							const liveElapsedMs =
								telemetry.phase === "prefill"
									? now - telemetry.requestStartedAt
									: telemetry.phase === "thinking"
										? now - (telemetry.thinkingStartedAt ?? telemetry.requestStartedAt)
										: telemetry.phase === "streaming"
											? now - (telemetry.firstTokenAt ?? telemetry.requestStartedAt)
											: telemetry.phase === "tool"
												? now - (telemetry.toolStartedAt ?? now)
												: 0;
							const liveChars =
								telemetry.phase === "thinking" ? telemetry.thinkingChars : telemetry.streamedChars;
							const liveEstTok = liveChars > 0 ? Math.max(1, Math.round(liveChars / 4)) : undefined;
							const liveTps =
								liveEstTok && liveElapsedMs >= 100 ? liveEstTok / (liveElapsedMs / 1000) : undefined;
							const bgCompaction = getBgCompactionUiState(ctx);
							const insight = buildLearningMicroInsight(telemetry.lastTurn, telemetry.completedTurnCount, {
								phase: telemetry.phase,
								elapsedMs: liveElapsedMs,
								estTokens: liveEstTok,
								liveTokPerSec: liveTps,
								activeToolName: telemetry.activeToolName,
								contextTokens: ctxTokens,
								contextWindow: ctxWindow,
								bgCompaction,
							});
							const bgActiveIdle =
								telemetry.phase === "idle" && Boolean(bgCompaction?.inFlight || bgCompaction?.prewarmInFlight);
							const learnLabel = telemetry.phase === "idle" && !bgActiveIdle ? "learn" : "live";
							const learnLine =
								thm.fg(telemetry.phase === "idle" && !bgActiveIdle ? "mdLink" : "accent", learnLabel) +
								thm.fg("borderMuted", " // ") +
								thm.fg("dim", insight) +
								thm.fg("borderMuted", " · ") +
								thm.fg("muted", "/explain");
							lines.push(truncateToWidth(learnLine, width, "…"));
						}
					}

					const statuses = footerData.getExtensionStatuses();
					if (statuses.size > 0) {
						const statusLine = Array.from(statuses.entries())
							.sort(([a], [b]) => a.localeCompare(b))
							.map(([, val]) => val.replace(/[\r\n\t]+/g, " ").trim())
							.filter(Boolean)
							.join(" · ");
						if (statusLine) {
							lines.push(truncateToWidth(thm.fg("dim", statusLine), width, "…"));
						}
					}
					return lines;
				},
				invalidate() {},
				dispose() {
					unsubBranch();
					requestRenderRef = undefined;
				},
			};
		});
	};

	const resetTurnTelemetry = (ctx?: ExtensionContext) => {
		stopTickTimer();
		telemetry.phase = "idle";
		telemetry.activeToolName = undefined;
		telemetry.toolStartedAt = undefined;
		telemetry.thinkingBuffer = "";
		telemetry.loopAlert = undefined;
		telemetry.stallAlert = undefined;
		lastLoopCheckChars = 0;
		syncBgStageWorkingMessage(ctx, true);
		clearThinkingWidget(ctx);
		clearAlertWidget(ctx);
		clearToolWidget(ctx);
		requestRenderRef?.();
	};

	const resetCompletedStats = () => {
		telemetry.pendingTimings = undefined;
		telemetry.lastTtftMs = undefined;
		telemetry.lastDecodeTokPerSec = undefined;
		telemetry.lastKvHitRate = undefined;
		telemetry.lastOutputTokens = undefined;
		telemetry.lastKnownPrefillTokPerSec = undefined;
		telemetry.lastTurn = undefined;
		telemetry.completedTurnCount = 0;
		cachedTotals = undefined;
	};

	const setThinkingLevelInternal = (level: ThinkingLevel) => {
		internalThinkingChange = true;
		try {
			pi.setThinkingLevel(level);
		} finally {
			internalThinkingChange = false;
		}
	};

	const hydrateLastTurnFromBranch = (ctx: ExtensionContext) => {
		const branch = ctx.sessionManager.getBranch();
		for (let i = branch.length - 1; i >= 0; i--) {
			const entry = branch[i];
			if (entry.type !== "message" || entry.message.role !== "assistant" || !entry.message.usage) continue;
			const u = entry.message.usage;
			const promptNew = u.input ?? 0;
			const promptReused = u.cacheRead ?? 0;
			const promptTotal = promptNew + promptReused + (u.cacheWrite ?? 0);
			const outTokens = u.output ?? 0;
			if (promptTotal === 0 && outTokens === 0) continue;
			const kvHitRate = promptTotal > 0 ? (promptReused / promptTotal) * 100 : undefined;
			let thinkChars = 0;
			if (Array.isArray(entry.message.content)) {
				for (const b of entry.message.content) {
					if (b && typeof b === "object" && b.type === "thinking" && typeof b.thinking === "string") {
						thinkChars += b.thinking.length;
					}
				}
			}
			const usageReasoning =
				"reasoning" in u && typeof (u as { reasoning?: unknown }).reasoning === "number"
					? ((u as { reasoning: number }).reasoning ?? 0)
					: 0;
			const reasoningTokens =
				usageReasoning > 0 ? usageReasoning : thinkChars > 0 ? Math.min(outTokens, Math.round(thinkChars / 4)) : 0;
			const ctxUsage = ctx.getContextUsage();
			telemetry.lastKvHitRate = kvHitRate;
			telemetry.lastOutputTokens = outTokens;
			telemetry.lastTurn = {
				modelId: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "unknown",
				promptNew,
				promptReused,
				predictedTokens: outTokens,
				reasoningTokens,
				answerTokens: Math.max(0, outTokens - reasoningTokens),
				kvHitRate,
				contextTokens: ctxUsage?.tokens ?? undefined,
				contextWindow: ctxUsage?.contextWindow ?? ctx.model?.contextWindow,
			};
			break;
		}
	};

	// ── Lifecycle Hooks ───────────────────────────────────────────────────────

	pi.on("session_start", (event, ctx) => {
		activeCtx = ctx;
		const initStageStatus = ctx.getStagedCompactionStatus?.();
		lastLoggedPrewarmSeq = initStageStatus?.lastPrewarmSeq ?? 0;
		lastLoggedStageAbortSeq = initStageStatus?.lastStageAbortSeq ?? 0;
		cancelBgStageTimer(ctx, "shutdown");
		lastLoggedPrewarmSeq = ctx.getStagedCompactionStatus?.().lastPrewarmSeq ?? lastLoggedPrewarmSeq;
		lastLoggedStageAbortSeq = ctx.getStagedCompactionStatus?.().lastStageAbortSeq ?? lastLoggedStageAbortSeq;
		stageInFlightLogged = false;
		pendingPrewarmCorrelation = undefined;
		retryUnparkedPrewarmSource = undefined;
		retriedAbortedPrewarmCount = 0;
		liveSessionPrefixVerified = false;
		fullTurnThinkingText = "";
		previousTurnThinkingText = "";
		telemetry.restoreThinkingLevel = undefined;
		telemetry.overrideThinkingLevel = undefined;
		sawCompletedAssistantTurn = false;
		autoCompactInFlight = false;
		pendingMidTaskAutoCompact = false;
		midTaskAutoCompactResuming = false;
		lastPostCompactPercent = undefined;
		compactTriggerSource = undefined;
		lastCompaction = undefined;
		clearCompactionWidget(ctx);
		stopGoalTimers();
		goalActiveToolRefs.clear();
		goalPausedForManualCompact = false;
		goalDeferredPromptAfterCompact = undefined;
		goalInterruptedWaitByUser = false;
		uiPromptDepth = 0;
		watchdogAutoAbortedTurn = false;
		consecutiveWatchdogAborts = 0;
		goalEscapeUnsub?.();
		goalEscapeUnsub = undefined;
		lastAssistantMessage = undefined;
		lastAssistantText = "";
		turnGoalArtifacts = [];
		turnGoalNotes = [];
		currentSessionId = ctx.sessionManager.getSessionId();
		const startReason = event.reason;
		const loadedGoal = ctx.cwd ? getGoalStore().load(ctx.cwd) : undefined;
		if (loadedGoal && isGoalOwnedByAnotherLiveProcess(loadedGoal, currentSessionId)) {
			// Another live session/process owns this workspace's active goal: never mutate or overwrite its checkpoint.
			activeGoal = undefined;
			syncGoalRetryPolicy(ctx);
			clearGoalWidget(ctx);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Another live session (pid ${loadedGoal.ownerPid}) has an active goal (${loadedGoal.id} · cycle ${loadedGoal.cycle}) in this workspace - run /goal resume --force or wait for it to pause.`,
					"info",
				);
			}
		} else if (
			startReason === "reload" &&
			loadedGoal &&
			loadedGoal.status === "active" &&
			(!loadedGoal.sessionId || loadedGoal.sessionId === currentSessionId)
		) {
			activeGoal = loadedGoal;
			activateGoalClock(activeGoal, Date.now());
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			resumeActiveGoalAfterCompaction(ctx);
		} else if (startReason === "new") {
			// A brand-new `/new` session starts clean without inheriting a previous session's goal in memory.
			if (
				loadedGoal &&
				loadedGoal.status === "active" &&
				(!loadedGoal.sessionId || loadedGoal.ownerPid === process.pid)
			) {
				pauseGoalClock(loadedGoal, Date.now(), loadedGoal.updatedAtMs);
				loadedGoal.status = "paused";
				try {
					getGoalStore().save(loadedGoal);
				} catch {
					// ignore non-fatal save error
				}
			}
			activeGoal = undefined;
			syncGoalRetryPolicy(ctx);
			clearGoalWidget(ctx);
			if (ctx.hasUI && loadedGoal && (loadedGoal.status === "paused" || loadedGoal.status === "active")) {
				ctx.ui.notify(
					`Saved goal checkpoint (${loadedGoal.id} · cycle ${loadedGoal.cycle}) remains paused on disk - run /goal resume to attach it here.`,
					"info",
				);
			}
		} else if (loadedGoal && (loadedGoal.status === "active" || loadedGoal.status === "paused")) {
			activeGoal = loadedGoal;
			// A prior active goal discovered after crash/restart pauses cleanly (banking only runtime up to updatedAtMs).
			if (activeGoal.status === "active") {
				const now = Date.now();
				pauseGoalClock(activeGoal, now, activeGoal.updatedAtMs);
				activeGoal.status = "paused";
				const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, {
					nowMs: now,
					baseDir: activeGoal.cwd,
				});
				activeGoal.pendingSubprocesses = probe.updated;
				saveGoalCheckpoint(ctx);
			}
			syncGoalRetryPolicy(ctx);
			mountGoalWidget(ctx);
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Resumable goal checkpoint found (${activeGoal.id} · cycle ${activeGoal.cycle}): ${activeGoal.objective.slice(0, 72)} - run /goal resume`,
					"info",
				);
			}
		} else {
			activeGoal = undefined;
			syncGoalRetryPolicy(ctx);
			clearGoalWidget(ctx);
		}
		if (ctx.hasUI && typeof ctx.ui.onTerminalInput === "function") {
			goalEscapeUnsub = ctx.ui.onTerminalInput((data) => {
				if (
					uiPromptDepth === 0 &&
					matchesKey(data, "escape") &&
					activeGoal?.status === "active" &&
					ctx.isIdle() &&
					(goalRecoveryTimer !== undefined ||
						goalSubprocessPollTimer !== undefined ||
						goalContinueTimer !== undefined ||
						goalDeferredPromptTimer !== undefined ||
						goalVerifyInFlight !== undefined)
				) {
					pauseActiveGoal(ctx, "Esc pressed during wait/recovery");
					return { consume: true };
				}
				return undefined;
			});
		}
		persistWorklogToDisk = Boolean(ctx.sessionManager.getSessionFile());
		worklog.length = 0;
		lastLoggedLiveSlotKey = undefined;
		resetCompletedStats();
		resetTurnTelemetry(ctx);
		hydrateLastTurnFromBranch(ctx);
		const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "no-model";
		if (persistWorklogToDisk) {
			const store = getWorklogStore();
			store.maybeRotateAndPrune();
			const restored = store.loadSessionEntries(currentSessionId, 500);
			if (restored.length > 0) {
				worklog.push(...restored);
				recordWorklog(
					"SESSION",
					`Resumed session on ${modelLabel} (effort=${pi.getThinkingLevel()} · ${restored.length} prior events hydrated)`,
				);
			} else {
				recordWorklog("SESSION", `Started session on ${modelLabel} (effort=${pi.getThinkingLevel()})`);
			}
		} else {
			recordWorklog("SESSION", `Started ephemeral session on ${modelLabel} (effort=${pi.getThinkingLevel()})`);
		}
		installPorkiFooter(ctx);
		systemPromptOverride = loadSavedSystemPromptOverride();
		systemPromptPersisted = systemPromptOverride !== undefined;
		baseSystemPromptSnapshot = stripAppendedSystemInstructions(ctx.getSystemPrompt() ?? "");
		if (systemPromptOverride) {
			recordWorklog(
				"SESSION",
				`Loaded saved custom system prompt (${systemPromptOverride.mode}, ~${formatTokens(estimateTextTokens(applySystemPromptOverride(baseSystemPromptSnapshot, systemPromptOverride)))} tok)`,
			);
		}
		if (ctx.hasUI) {
			ctx.ui.setHiddenThinkingLabel("Reasoning hidden (Ctrl+T to expand)");
			showStartupToast(ctx);
		}
		startUpdateWatch(ctx);
		scheduleWorkspaceRetrievalSync(ctx, { full: true, delayMs: 250 });
		if (
			ctx.prewarmLivePrefix &&
			ctx.sessionManager.getBranch().length >= 2 &&
			(!ctx.model?.cost || (ctx.model.cost.input === 0 && ctx.model.cost.output === 0))
		) {
			retryUnparkedPrewarmSource = "session_resume";
			startIdleBgRenderPoll(ctx);
			void Promise.resolve(ctx.prewarmLivePrefix({ delayMs: 500, source: "session_resume" }))
				.catch(() => false)
				.finally(() => {
					flushPrewarmTelemetry(ctx);
					requestRenderRef?.();
				});
		}
	});

	pi.on("ui_prompt_start", () => {
		uiPromptDepth += 1;
	});

	pi.on("ui_prompt_end", () => {
		uiPromptDepth = Math.max(0, uiPromptDepth - 1);
	});

	pi.on("before_agent_start", (event, ctx) => {
		cancelBgStageTimer(ctx, "turn_start");
		stopGoalTimers();
		lastAssistantMessage = undefined;
		lastAssistantText = "";
		turnGoalArtifacts = [];
		turnGoalNotes = [];
		watchdogAutoAbortedTurn = false;
		goalTurnStartedAtMs = Date.now();
		// Capture clean built-in system prompt on each turn so /system view/edit/reset stays exact
		baseSystemPromptSnapshot = stripAppendedSystemInstructions(event.systemPrompt);
		if (!systemPromptOverride && (!activeGoal || activeGoal.status !== "active")) return undefined;
		return {
			systemPrompt: applyEffectiveSystemPrompt(baseSystemPromptSnapshot),
		};
	});

	pi.on("context_with_system", (event, ctx) => {
		if (!systemPromptOverride && (!activeGoal || activeGoal.status !== "active")) return undefined;
		const current = getCurrentSystemMessage(event.messages);
		if (!current) return undefined;
		const liveIdleBase = ctx.isIdle() ? stripAppendedSystemInstructions(ctx.getSystemPrompt() ?? "") : undefined;
		const baseText =
			liveIdleBase || baseSystemPromptSnapshot || stripAppendedSystemInstructions(getSystemMessageText(current));
		const forced = applyEffectiveSystemPrompt(baseText);
		let systemCount = 0;
		for (const m of event.messages) {
			if (m.role === "system") systemCount += 1;
		}
		if (
			systemCount === 1 &&
			event.messages[0]?.role === "system" &&
			current.sections === undefined &&
			getSystemMessageText(current) === forced
		) {
			return undefined;
		}
		const head: SystemMessage = {
			role: "system",
			content: forced,
			...(current.toolsAdded ? { toolsAdded: current.toolsAdded } : {}),
			timestamp: current.timestamp ?? Date.now(),
		};
		return {
			messages: [head, ...event.messages.filter((m) => m.role !== "system")],
		};
	});

	pi.on("model_select", (_event, ctx) => {
		activeCtx = ctx;
		baseSystemPromptSnapshot = "";
		cancelBgStageTimer(ctx, "config_change");
		pendingPrewarmCorrelation = undefined;
		retryUnparkedPrewarmSource = undefined;
		retriedAbortedPrewarmCount = 0;
		liveSessionPrefixVerified = false;
		previousTurnThinkingText = "";
		telemetry.pendingTimings = undefined;
		telemetry.lastTtftMs = undefined;
		telemetry.lastDecodeTokPerSec = undefined;
		telemetry.lastKvHitRate = undefined;
		telemetry.lastOutputTokens = undefined;
		telemetry.lastKnownPrefillTokPerSec = undefined;
		telemetry.lastTurn = undefined;
		if (ctx.model) {
			recordWorklog("MODEL", `Switched model to ${ctx.model.provider}/${ctx.model.id}`);
		}
		if (ctx.hasUI) {
			showStartupToast(ctx);
		}
		scheduleWorkspaceRetrievalSync(ctx, { full: true, delayMs: 250 });
		requestRenderRef?.();
	});

	pi.on("thinking_level_select", (event) => {
		if (!internalThinkingChange) {
			cancelBgStageTimer(activeCtx, "config_change");
		}
		if (!internalThinkingChange && telemetry.overrideThinkingLevel !== undefined) {
			// User manually changed effort (/effort, /thinking, Shift+Tab) — don't clobber on turn end.
			telemetry.restoreThinkingLevel = undefined;
			telemetry.overrideThinkingLevel = undefined;
		}
		if (!internalThinkingChange) {
			recordWorklog("EFFORT", `Reasoning effort changed to ${event.level}`);
		}
		requestRenderRef?.();
	});

	pi.on("session_tree", (_event, ctx) => {
		cancelBgStageTimer(ctx, "tree_navigate");
		baseSystemPromptSnapshot = "";
		if (activeGoal?.status === "active") {
			pauseActiveGoal(ctx, "session tree navigated");
		}
		pendingPrewarmCorrelation = undefined;
		retryUnparkedPrewarmSource = undefined;
		retriedAbortedPrewarmCount = 0;
		liveSessionPrefixVerified = false;
		previousTurnThinkingText = "";
		cachedTotals = undefined;
		requestRenderRef?.();
	});

	pi.on("session_shutdown", (event, ctx) => {
		cancelBgStageTimer(ctx, "shutdown");
		stopGoalTimers();
		if (activeGoal && activeGoal.status === "active") {
			const now = Date.now();
			const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, { nowMs: now, baseDir: activeGoal.cwd });
			activeGoal.pendingSubprocesses = probe.updated;
			if (event.reason !== "reload") {
				pauseGoalClock(activeGoal, now);
				activeGoal.status = "paused";
			}
			saveGoalCheckpoint(ctx);
		}
		goalEscapeUnsub?.();
		goalEscapeUnsub = undefined;
		ctx.setRetryPolicyOverride?.(undefined);
		stopRetrievalSyncTimer();
		stopTickTimer();
		stopCompactTickTimer();
		stopToolProbeTimer();
		stopUpdateCheckTimer();
		clearToastWidget();
	});

	pi.on("session_before_compact", (event, ctx) => {
		activeCtx = ctx;
		cancelBgStageTimer(ctx, "compact_start");
		if (compactTriggerSource !== "auto" && activeGoal?.status === "active") {
			goalPausedForManualCompact = true;
			stopGoalTimers();
		}
		const now = Date.now();
		const effectiveReason = compactTriggerSource === "auto" ? "auto" : event.reason;
		const msgsCount = event.preparation.messagesToSummarize.length + event.preparation.turnPrefixMessages.length;
		const totalPasses =
			event.preparation.isSplitTurn &&
			event.preparation.turnPrefixMessages.length > 0 &&
			event.preparation.messagesToSummarize.length > 0
				? 2
				: 1;
		compactionLive.active = true;
		compactionLive.reason = effectiveReason;
		compactionLive.phase = "preparing";
		compactionLive.startedAt = now;
		compactionLive.phaseStartedAt = now;
		compactionLive.tokensBefore = event.preparation.tokensBefore;
		compactionLive.keepRecentTokens = event.preparation.settings.keepRecentTokens;
		compactionLive.messagesCount = msgsCount;
		compactionLive.passIndex = 1;
		compactionLive.totalPasses = totalPasses;
		compactionLive.thinkingChars = 0;
		compactionLive.summaryChars = 0;
		compactionLive.currentSection = undefined;
		compactionLive.maxSeenPercent = 5;
		mountCompactionWidget(ctx);
		const label =
			effectiveReason === "auto"
				? "Auto-compact"
				: effectiveReason === "manual"
					? "/compact"
					: `Auto-${effectiveReason}`;
		recordWorklog(
			"COMPACT",
			`[COMPACT] ${label} started (~${formatCompactCount(event.preparation.tokensBefore)} tok, ${msgsCount} msgs) — keeping newest ~${formatCompactCount(event.preparation.settings.keepRecentTokens)} verbatim; KV prefix will reset`,
		);
	});

	pi.on("session_compact_progress", (event, ctx) => {
		activeCtx = ctx;
		if (!compactionLive.active) {
			const now = Date.now();
			compactionLive.active = true;
			compactionLive.reason = compactTriggerSource === "auto" ? "auto" : event.reason;
			compactionLive.startedAt = now - event.elapsedMs;
			compactionLive.phaseStartedAt = now;
			compactionLive.maxSeenPercent = 5;
			mountCompactionWidget(ctx);
		}
		if (compactionLive.phase !== event.phase || compactionLive.passIndex !== event.passIndex) {
			compactionLive.phaseStartedAt = Date.now();
		}
		compactionLive.phase = event.phase;
		compactionLive.tokensBefore = event.tokensBefore;
		compactionLive.keepRecentTokens = event.keepRecentTokens;
		compactionLive.messagesCount = event.messagesCount;
		compactionLive.passIndex = event.passIndex;
		compactionLive.totalPasses = event.totalPasses;
		compactionLive.thinkingChars = event.thinkingChars;
		compactionLive.summaryChars = event.summaryChars;
		if (event.currentSection) {
			compactionLive.currentSection = event.currentSection;
		}
		requestRenderRef?.();
	});

	pi.on("session_compact", (event, ctx) => {
		activeCtx = ctx;
		const now = Date.now();
		const durationMs = compactionLive.startedAt > 0 ? Math.max(0, now - compactionLive.startedAt) : undefined;
		const reason = compactTriggerSource === "auto" ? "auto" : event.reason;
		const tokensBefore = event.compactionEntry.tokensBefore;
		clearCompactionWidget(ctx);
		flushPrewarmTelemetry(ctx);
		autoCompactInFlight = false;
		compactTriggerSource = undefined;
		cachedTotals = undefined;
		previousTurnThinkingText = "";
		retriedAbortedPrewarmCount = 0;
		liveSessionPrefixVerified = Boolean(event.prewarmedAtSwap);
		pendingPrewarmCorrelation = event.prewarmedAtSwap ? { source: "post_stage", outcome: "parked" } : undefined;

		// Estimate post-compaction token size immediately (summary + kept entries from firstKeptEntryId onward)
		let tokensAfter = estimateTextTokens(event.compactionEntry.summary);
		const branch = ctx.sessionManager.getBranch();
		const keptIdx = branch.findIndex((e) => e.id === event.compactionEntry.firstKeptEntryId);
		if (keptIdx >= 0) {
			for (let i = keptIdx; i < branch.length; i++) {
				if (branch[i].id === event.compactionEntry.id) continue;
				const extracted = extractEntryText(branch[i]);
				if (extracted) tokensAfter += estimateTextTokens(extracted.text);
			}
		}
		const ctxWindow = ctx.getContextUsage()?.contextWindow ?? ctx.model?.contextWindow ?? 0;
		if (ctxWindow > 0) {
			lastPostCompactPercent = (tokensAfter / ctxWindow) * 100;
		}
		lastCompaction = {
			timestampMs: now,
			reason,
			tokensBefore,
			tokensAfter,
			durationMs,
		};
		const pctSaved =
			tokensBefore > 0 ? Math.max(0, Math.round(((tokensBefore - tokensAfter) / tokensBefore) * 100)) : 0;
		const durStr = durationMs !== undefined ? ` in ${formatDurationCompact(durationMs)}` : "";
		const stageNote = event.stageResolution ? `, stage=${event.stageResolution}` : "";
		const fallbackNote = event.forkFallback ? `, fork_fallback=${event.forkFallback}` : "";
		const mismatchNote = event.prewarmHeadMismatch ? ", pw_head_mismatch" : "";
		const willPrewarmIdle =
			!event.prewarmedAtSwap &&
			!event.willRetry &&
			!pendingMidTaskAutoCompact &&
			!midTaskAutoCompactResuming &&
			(event.prewarmScheduled ?? (!ctx.model?.cost || (ctx.model.cost.input === 0 && ctx.model.cost.output === 0)));
		const kvTailNote = event.prewarmedAtSwap
			? "pre-warmed NVFP4 KV branch active"
			: willPrewarmIdle
				? "idle KV pre-warm scheduled"
				: "next turn re-prefills compact prefix, then KV hits resume";
		recordWorklog(
			"COMPACT",
			`[COMPACT] Condensed ${formatCompactCount(tokensBefore)} -> ~${formatCompactCount(tokensAfter)} tok (-${pctSaved}%${durStr}${stageNote}${fallbackNote}${mismatchNote}) - ${kvTailNote}`,
		);
		retryUnparkedPrewarmSource = willPrewarmIdle ? "post_compact" : undefined;
		if (willPrewarmIdle) {
			startIdleBgRenderPoll(ctx);
		}
		const deferredPrompt = goalDeferredPromptAfterCompact;
		goalDeferredPromptAfterCompact = undefined;
		const resumeManualGoal = goalPausedForManualCompact;
		goalPausedForManualCompact = false;
		if (deferredPrompt && activeGoal?.status === "active") {
			scheduleDeferredGoalPrompt(ctx, deferredPrompt);
		} else if (resumeManualGoal && !midTaskAutoCompactResuming) {
			resumeActiveGoalAfterCompaction(ctx);
		}
		requestRenderRef?.();
	});

	pi.on("session_compact_failed", (event, ctx) => {
		activeCtx = ctx;
		clearCompactionWidget(ctx);
		autoCompactInFlight = false;
		compactTriggerSource = undefined;
		const deferredPrompt = goalDeferredPromptAfterCompact;
		goalDeferredPromptAfterCompact = undefined;
		const resumeManualGoal = goalPausedForManualCompact;
		goalPausedForManualCompact = false;
		recordWorklog(
			"COMPACT",
			event.aborted
				? "[COMPACT] Compaction cancelled - original context & KV prefix kept intact"
				: `[COMPACT] Compaction failed (${event.errorMessage ?? "unknown error"}) - original context kept intact`,
		);
		if (event.aborted && activeGoal?.status === "active") {
			pauseActiveGoal(ctx, "compaction cancelled");
		} else if (!event.aborted && deferredPrompt && activeGoal?.status === "active") {
			scheduleDeferredGoalPrompt(ctx, deferredPrompt);
		} else if (!event.aborted && resumeManualGoal && !midTaskAutoCompactResuming) {
			resumeActiveGoalAfterCompaction(ctx);
		}
		requestRenderRef?.();
	});

	// Per-turn thinking effort prefix (`@low/@med/@high/@xhigh/@off`) + Force-Push Goal resume
	pi.on("input", (event, ctx) => {
		activeCtx = ctx;
		cancelBgStageTimer(ctx, "user_input");
		if (toastWidgetMounted && event.source !== "extension") {
			clearToastWidget(ctx);
		}
		if (event.source === "extension") return { action: "continue" };

		// Manual input preempts any queued autonomous continuation/recovery/poll timer.
		const wasWaitingOnSubprocess = goalSubprocessPollTimer !== undefined;
		stopGoalTimers();
		if (wasWaitingOnSubprocess && !event.forcePush && activeGoal?.status === "active") {
			goalInterruptedWaitByUser = true;
		}

		let effectiveText = event.text;
		let transformed = false;

		const parsed = parseThinkingPrefix(effectiveText);
		if (parsed) {
			if (ctx.model?.reasoning) {
				const previous = telemetry.restoreThinkingLevel ?? pi.getThinkingLevel();
				telemetry.restoreThinkingLevel = previous;
				telemetry.overrideThinkingLevel = parsed.level;
				setThinkingLevelInternal(parsed.level);
				recordWorklog("EFFORT", `1-turn override: @${parsed.level} (will restore ${previous})`);
				if (ctx.hasUI) {
					ctx.ui.notify(`1-turn thinking: ${parsed.level} (will restore ${previous})`, "info");
				}
				requestRenderRef?.();
			}
			effectiveText = parsed.text;
			transformed = true;
		}

		// Force-push resume: only resume a goal owned by THIS session (never hijack another tab or a fresh `/new` session).
		if (event.forcePush && !effectiveText.trimStart().startsWith("/goal")) {
			const sid = currentSessionId || ctx.sessionManager.getSessionId();
			if (
				activeGoal &&
				(activeGoal.status === "paused" || activeGoal.status === "active") &&
				(!activeGoal.sessionId || activeGoal.sessionId === sid)
			) {
				const now = Date.now();
				const extensions = autoExtendExhaustedGoalLimits(activeGoal, now);
				activateGoalClock(activeGoal, now);
				activeGoal.sessionId = sid;
				activeGoal.consecutiveTransientErrors = 0;
				const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, {
					nowMs: now,
					baseDir: activeGoal.cwd,
				});
				activeGoal.pendingSubprocesses = probe.updated;
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				mountGoalWidget(ctx);
				const extSuffix = extensions.length > 0 ? ` · ${extensions.join(", ")}` : "";
				recordWorklog("GOAL", `Force-push resumed ${activeGoal.id} at cycle ${activeGoal.cycle}${extSuffix}`);
				if (ctx.hasUI) {
					ctx.ui.notify(
						`Resuming goal ${activeGoal.id} from cycle ${activeGoal.cycle} (force-push${extSuffix})`,
						"info",
					);
				}
				const summary =
					probe.activeOrRecentSummaryLines.length > 0 ? probe.activeOrRecentSummaryLines.join("\n") : undefined;
				return {
					action: "transform",
					text: buildGoalForcePushPrompt(activeGoal, effectiveText, summary),
				};
			}
		}

		return transformed ? { action: "transform", text: effectiveText } : { action: "continue" };
	});

	pi.on("before_provider_headers", (event, ctx) => {
		if (isRetrievalSyncEligibleModel(ctx.model) && ctx.cwd) {
			event.headers["X-PorkiPi-Workspace"] = ctx.cwd;
		}
	});

	pi.on("before_provider_request", (_event, ctx) => {
		activeCtx = ctx;
		cancelBgStageTimer(ctx, "turn_start");
		telemetry.phase = "prefill";
		telemetry.requestStartedAt = Date.now();
		telemetry.firstTokenAt = undefined;
		telemetry.thinkingStartedAt = undefined;
		telemetry.visibleStartedAt = undefined;
		telemetry.lastDeltaAt = 0;
		telemetry.streamedChars = 0;
		telemetry.thinkingChars = 0;
		telemetry.visibleChars = 0;
		telemetry.thinkingBuffer = "";
		fullTurnThinkingText = "";
		telemetry.lpEntropySum = 0;
		telemetry.lpTop1Sum = 0;
		telemetry.lpCount = 0;
		telemetry.lpHighConf = 0;
		telemetry.lpUncertain = 0;
		telemetry.pendingTimings = undefined;
		telemetry.loopAlert = undefined;
		telemetry.stallAlert = undefined;
		lastLoopCheckChars = 0;
		turnPhaseLoggedThink = false;
		turnPhaseLoggedStream = false;
		lastLoggedLiveSlotKey = undefined;
		recordWorklog(
			"PREFILL",
			"[PREFILL] GPU is encoding your prompt in parallel across Tensor Cores & checking the KV prefix cache",
		);
		clearToastWidget(ctx);
		clearAlertWidget(ctx);
		clearThinkingWidget(ctx);
		startTickTimer(ctx);
		requestRenderRef?.();
	});

	// O(1) capture of local-engine `timings` (mengine / llama.cpp / vLLM) and optional `logprobs` entropy from raw SSE chunks
	pi.on("provider_stream_event", (event) => {
		const raw = event.data;
		if (!raw || typeof raw !== "object") return;
		const rec = raw as Record<string, unknown>;
		if (rec.timings !== undefined) {
			const parsed = parseProviderTimings(rec.timings);
			if (parsed) {
				telemetry.pendingTimings = parsed;
			}
		}
		const choices = rec.choices;
		if (Array.isArray(choices) && choices.length > 0) {
			const first = choices[0] as Record<string, unknown> | undefined;
			const lpObj = first?.logprobs as Record<string, unknown> | undefined;
			const content = lpObj?.content;
			if (Array.isArray(content)) {
				for (const item of content) {
					if (!item || typeof item !== "object") continue;
					const it = item as Record<string, unknown>;
					const top = it.top_logprobs;
					if (Array.isArray(top) && top.length > 0) {
						const res = computeTokenEntropyFromTopLogprobs(top as TopLogprobEntry[]);
						if (res) {
							telemetry.lpEntropySum += res.entropyBits;
							telemetry.lpTop1Sum += res.top1Prob;
							telemetry.lpCount += 1;
							if (res.top1Prob >= 0.9) telemetry.lpHighConf += 1;
							else if (res.top1Prob < 0.5) telemetry.lpUncertain += 1;
						}
					}
				}
			}
		}
	});

	pi.on("message_update", (event, ctx) => {
		activeCtx = ctx;
		const ev = event.assistantMessageEvent;
		const now = Date.now();

		if (ev.type === "thinking_start" || ev.type === "thinking_delta") {
			if (telemetry.firstTokenAt === undefined) {
				telemetry.firstTokenAt = now;
				telemetry.lastTtftMs = now - telemetry.requestStartedAt;
			}
			if (telemetry.thinkingStartedAt === undefined) {
				telemetry.thinkingStartedAt = now;
			}
			telemetry.phase = "thinking";
			telemetry.lastDeltaAt = now;
			if (!turnPhaseLoggedThink) {
				turnPhaseLoggedThink = true;
				const ttftNote =
					telemetry.lastTtftMs !== undefined ? ` (TTFT ${formatDurationCompact(telemetry.lastTtftMs)})` : "";
				recordWorklog("THINK", `[THINK] First reasoning token arrived${ttftNote} — generating private scratchpad`);
			}
			if (telemetry.stallAlert) {
				telemetry.stallAlert = undefined;
				if (!telemetry.loopAlert) clearAlertWidget(ctx);
			}
			if (ev.type === "thinking_delta" && ev.delta) {
				telemetry.thinkingChars += ev.delta.length;
				telemetry.streamedChars += ev.delta.length;
				telemetry.thinkingBuffer = (telemetry.thinkingBuffer + ev.delta).slice(-4000);
				if (fullTurnThinkingText.length < 8000) {
					fullTurnThinkingText = (fullTurnThinkingText + ev.delta).slice(0, 8000);
				}
				if (config.ticker) {
					updateThinkingWidget(ctx);
				}
				// Check for reasoning loops every ~240 new chars to keep overhead negligible
				if (
					config.watchdog !== "off" &&
					!telemetry.loopAlert &&
					telemetry.thinkingChars - lastLoopCheckChars >= 240
				) {
					lastLoopCheckChars = telemetry.thinkingChars;
					const loop = detectReasoningLoop(telemetry.thinkingBuffer);
					if (loop.detected) {
						telemetry.loopAlert = `Reasoning loop detected (${loop.reason})`;
						renderAlertWidget(ctx, telemetry.loopAlert, true);
						recordWorklog("ALERT", telemetry.loopAlert, { dedupeKey: "loop" });
						if (config.watchdog === "auto") {
							watchdogAutoAbortedTurn = true;
							ctx.abort();
							if (ctx.hasUI) {
								ctx.ui.notify(`PorkiPi watchdog auto-aborted a reasoning loop (${loop.reason}).`, "warning");
							}
						} else if (ctx.hasUI) {
							ctx.ui.notify(
								`PorkiPi watchdog detected a reasoning loop (${loop.reason}). Press Esc to abort or Option+M to force-push.`,
								"warning",
							);
						}
					} else if (previousTurnThinkingText.length >= 240 && telemetry.thinkingChars >= 480) {
						const cross = detectCrossTurnReasoningRedundancy(telemetry.thinkingBuffer, previousTurnThinkingText);
						if (cross.redundantLoop) {
							telemetry.loopAlert = `Cross-turn reasoning redundancy (${cross.reason})`;
							renderAlertWidget(ctx, telemetry.loopAlert, false);
							recordWorklog("ALERT", telemetry.loopAlert, { dedupeKey: "cross-loop" });
							if (ctx.hasUI) {
								ctx.ui.notify(
									`PorkiPi watchdog noticed cross-turn reasoning redundancy (${cross.reason}). Turn kept running to preserve quality.`,
									"warning",
								);
							}
						}
					}
				}
			}
			requestRenderRef?.();
		} else if (
			ev.type === "text_start" ||
			ev.type === "text_delta" ||
			ev.type === "toolcall_start" ||
			ev.type === "toolcall_delta"
		) {
			if (telemetry.firstTokenAt === undefined) {
				telemetry.firstTokenAt = now;
				telemetry.lastTtftMs = now - telemetry.requestStartedAt;
			}
			if (telemetry.visibleStartedAt === undefined) {
				telemetry.visibleStartedAt = now;
			}
			if (telemetry.phase === "thinking") {
				clearThinkingWidget(ctx);
			}
			telemetry.phase = "streaming";
			telemetry.lastDeltaAt = now;
			if (!turnPhaseLoggedStream) {
				turnPhaseLoggedStream = true;
				const fromThink =
					telemetry.thinkingChars > 0
						? `after ~${formatCompactCount(Math.round(telemetry.thinkingChars / 4))} thinking tok`
						: telemetry.lastTtftMs !== undefined
							? `TTFT ${formatDurationCompact(telemetry.lastTtftMs)}`
							: "direct";
				recordWorklog(
					"STREAM",
					`[STREAM] Streaming visible reply / tool calls (${fromThink}) — appending to KV cache`,
				);
			}
			if (telemetry.stallAlert) {
				telemetry.stallAlert = undefined;
				if (!telemetry.loopAlert) clearAlertWidget(ctx);
			}
			if ("delta" in ev && typeof ev.delta === "string") {
				telemetry.streamedChars += ev.delta.length;
				telemetry.visibleChars += ev.delta.length;
			}
			requestRenderRef?.();
		}
	});

	pi.on("message_end", (event, ctx) => {
		activeCtx = ctx;
		if (event.message.role !== "assistant") return;
		lastAssistantMessage = event.message;
		let extractedText = "";
		for (const part of event.message.content) {
			if (part.type === "text" && typeof part.text === "string") {
				extractedText += (extractedText ? "\n" : "") + part.text;
			}
		}
		lastAssistantText = extractedText;
		flushPrewarmTelemetry(ctx);
		const turnSucceeded = event.message.stopReason !== "aborted" && event.message.stopReason !== "error";
		if (turnSucceeded) {
			if (activeGoal?.status === "active" && extractedText) {
				const turnDirectives = parseGoalDirectives(extractedText);
				if (turnDirectives.artifact) turnGoalArtifacts.push(turnDirectives.artifact);
				if (turnDirectives.note) turnGoalNotes.push(turnDirectives.note);
			}
			sawCompletedAssistantTurn = true;
			retriedAbortedPrewarmCount = 0;
			retryUnparkedPrewarmSource = undefined;
			liveSessionPrefixVerified = true;
		}
		const usage = event.message.usage;
		const timings = telemetry.pendingTimings;
		telemetry.pendingTimings = undefined;
		const now = Date.now();

		const promptReused = timings?.promptReused ?? usage?.cacheRead ?? 0;
		const promptNew = timings?.promptNew ?? usage?.input ?? 0;
		const cacheWrite = usage?.cacheWrite ?? 0;
		const promptTotal = promptNew + promptReused + cacheWrite;
		const kvHitRate = promptTotal > 0 ? (promptReused / promptTotal) * 100 : undefined;
		if (kvHitRate !== undefined) {
			telemetry.lastKvHitRate = kvHitRate;
		}

		const outTokens = timings?.predictedN ?? usage?.output ?? 0;
		telemetry.lastOutputTokens = outTokens;

		const decodeStart = telemetry.firstTokenAt ?? telemetry.requestStartedAt;
		const clientDecodeMs = Math.max(50, now - decodeStart);
		const decodeMs = timings?.predictedMs && timings.predictedMs > 0 ? timings.predictedMs : clientDecodeMs;
		let decodeTokPerSec: number | undefined;
		if (timings?.predictedPerSecond && timings.predictedPerSecond > 0) {
			decodeTokPerSec = timings.predictedPerSecond;
		} else if (outTokens > 0) {
			decodeTokPerSec = outTokens / (decodeMs / 1000);
		} else if (telemetry.streamedChars > 0) {
			decodeTokPerSec = telemetry.streamedChars / 4 / (decodeMs / 1000);
		}
		if (decodeTokPerSec !== undefined && decodeTokPerSec > 0) {
			telemetry.lastDecodeTokPerSec = decodeTokPerSec;
		}

		const ttftMs = timings?.ttftMs !== undefined && timings.ttftMs > 0 ? timings.ttftMs : telemetry.lastTtftMs;
		if (ttftMs !== undefined) {
			telemetry.lastTtftMs = ttftMs;
		}

		const prefillMs = timings?.promptMs;
		let prefillTokPerSec =
			timings?.promptPerSecond && timings.promptPerSecond > 0
				? timings.promptPerSecond
				: promptNew > 0 && prefillMs && prefillMs > 0
					? promptNew / (prefillMs / 1000)
					: undefined;
		if (prefillTokPerSec !== undefined && promptNew >= 64) {
			telemetry.lastKnownPrefillTokPerSec = prefillTokPerSec;
		} else if (prefillTokPerSec === undefined && promptNew >= 64 && prefillMs && prefillMs > 0) {
			prefillTokPerSec = promptNew / (prefillMs / 1000);
			telemetry.lastKnownPrefillTokPerSec = prefillTokPerSec;
		}

		const usageReasoning =
			usage && "reasoning" in usage && typeof (usage as { reasoning?: unknown }).reasoning === "number"
				? ((usage as { reasoning: number }).reasoning ?? 0)
				: 0;
		const estReasoning =
			timings?.reasoningN !== undefined
				? timings.reasoningN
				: usageReasoning > 0
					? usageReasoning
					: telemetry.thinkingChars > 0
						? Math.min(
								outTokens || Math.round(telemetry.thinkingChars / 4),
								Math.round(telemetry.thinkingChars / 4),
							)
						: 0;
		const predictedTokens = outTokens > 0 ? outTokens : Math.round(telemetry.streamedChars / 4);
		const answerTokens = Math.max(0, predictedTokens - estReasoning);

		const dflashRounds = timings?.dflashRounds;
		const dflashDrafted = timings?.dflashDrafted;
		const dflashAccepted = timings?.dflashAccepted;
		const overallSpan = computeSpanDflashMetrics(dflashRounds, dflashDrafted, dflashAccepted);
		const dflashTokPerRound = overallSpan.tokPerRound;
		const dflashAlpha = overallSpan.alpha;
		const thinkSpan = computeSpanDflashMetrics(
			timings?.dflashThinkRounds,
			timings?.dflashThinkDrafted,
			timings?.dflashThinkAccepted,
		);
		const visSpan = computeSpanDflashMetrics(
			timings?.dflashVisRounds,
			timings?.dflashVisDrafted,
			timings?.dflashVisAccepted,
		);

		let thinkDecodeTokPerSec: number | undefined;
		if (estReasoning > 0) {
			if (timings?.thinkDecodeMs && timings.thinkDecodeMs > 0) {
				thinkDecodeTokPerSec = estReasoning / (timings.thinkDecodeMs / 1000);
			} else if (!timings?.predictedMs && telemetry.thinkingStartedAt !== undefined) {
				const clientThinkMs = (telemetry.visibleStartedAt ?? now) - telemetry.thinkingStartedAt;
				if (clientThinkMs >= 250) {
					thinkDecodeTokPerSec = estReasoning / (clientThinkMs / 1000);
				}
			}
		}

		let visDecodeTokPerSec: number | undefined;
		if (answerTokens > 0) {
			if (timings?.visDecodeMs && timings.visDecodeMs > 0) {
				visDecodeTokPerSec = answerTokens / (timings.visDecodeMs / 1000);
			} else if (!timings?.predictedMs && telemetry.visibleStartedAt !== undefined) {
				const clientVisMs = now - telemetry.visibleStartedAt;
				if (clientVisMs >= 250) {
					visDecodeTokPerSec = answerTokens / (clientVisMs / 1000);
				}
			}
		}

		const crossTurn = turnSucceeded
			? detectCrossTurnReasoningRedundancy(fullTurnThinkingText, previousTurnThinkingText)
			: { overlapPct: 0, redundantLoop: false };
		const thinkRedundancyPct = crossTurn.overlapPct >= 15 ? crossTurn.overlapPct : undefined;
		if (turnSucceeded) {
			previousTurnThinkingText = fullTurnThinkingText.length >= 80 ? fullTurnThinkingText : "";
		}

		const prewarmCorr = pendingPrewarmCorrelation;
		pendingPrewarmCorrelation = undefined;
		if (kvHitRate !== undefined && kvHitRate >= 85) {
			liveSessionPrefixVerified = true;
		}
		if (
			!turnSucceeded &&
			!liveSessionPrefixVerified &&
			prewarmCorr?.outcome === "aborted" &&
			(prewarmCorr.source === "session_resume" || prewarmCorr.source === "post_compact")
		) {
			retryUnparkedPrewarmSource = prewarmCorr.source;
		}
		const prewarmVerified =
			prewarmCorr?.outcome === "parked" && kvHitRate !== undefined ? kvHitRate >= 90 : undefined;

		// Only compute BPE chars/tok against REAL provider token counts (avoid circular chars/4 tautology)
		const hasExactReasoningTokens = timings?.reasoningN !== undefined || usageReasoning > 0;
		const bpe =
			outTokens > 0
				? computeBpeStats(
						telemetry.thinkingChars,
						telemetry.visibleChars,
						outTokens,
						hasExactReasoningTokens ? estReasoning : 0,
						hasExactReasoningTokens ? answerTokens : 0,
					)
				: {};

		// Token entropy & confidence: prefer exact streamed OpenAI top_logprobs, else PGX mengine live GPU softmax stats
		let entropySource: TurnMetrics["entropySource"];
		let meanEntropyBits: number | undefined;
		let meanRenyi2Bits: number | undefined;
		let meanTop1Prob: number | undefined;
		let entropyTokenCount: number | undefined;
		let highConfPct: number | undefined;
		let uncertainPct: number | undefined;
		if (telemetry.lpCount > 0) {
			entropySource = "logprobs";
			entropyTokenCount = telemetry.lpCount;
			meanEntropyBits = telemetry.lpEntropySum / telemetry.lpCount;
			meanTop1Prob = telemetry.lpTop1Sum / telemetry.lpCount;
			highConfPct = (telemetry.lpHighConf / telemetry.lpCount) * 100;
			uncertainPct = (telemetry.lpUncertain / telemetry.lpCount) * 100;
		} else if (timings?.confN && timings.confN > 0 && timings.meanSurprisalBits !== undefined) {
			entropySource = "dflash_softmax";
			entropyTokenCount = timings.confN;
			meanEntropyBits = timings.meanSurprisalBits;
			meanRenyi2Bits = timings.meanRenyi2Bits;
			meanTop1Prob = timings.meanConf;
			if (timings.highConfN !== undefined) highConfPct = (timings.highConfN / timings.confN) * 100;
			if (timings.uncertainN !== undefined) uncertainPct = (timings.uncertainN / timings.confN) * 100;
		}

		const refPrefillTps =
			telemetry.lastKnownPrefillTokPerSec ??
			(prefillTokPerSec && prefillTokPerSec >= 100 ? prefillTokPerSec : undefined);
		const estPrefillSavedMs =
			promptReused > 0 && refPrefillTps && refPrefillTps > 0 ? (promptReused / refPrefillTps) * 1000 : undefined;

		const ctxUsage = ctx.getContextUsage();
		if (predictedTokens > 0 || promptTotal > 0) {
			telemetry.completedTurnCount += 1;
			telemetry.lastTurn = {
				modelId: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "unknown",
				promptNew,
				promptReused,
				prefillMs,
				prefillTokPerSec,
				predictedTokens,
				reasoningTokens: estReasoning,
				answerTokens,
				decodeMs,
				decodeTokPerSec,
				ttftMs,
				prepareMs: timings?.prepareMs,
				kvHitRate,
				specRounds: timings?.specRounds,
				specDrafted: timings?.specDrafted,
				specAccepted: timings?.specAccepted,
				dflashRounds,
				dflashDrafted,
				dflashAccepted,
				dflashThinkRounds: timings?.dflashThinkRounds,
				dflashThinkDrafted: timings?.dflashThinkDrafted,
				dflashThinkAccepted: timings?.dflashThinkAccepted,
				thinkDecodeMs: timings?.thinkDecodeMs,
				dflashVisRounds: timings?.dflashVisRounds,
				dflashVisDrafted: timings?.dflashVisDrafted,
				dflashVisAccepted: timings?.dflashVisAccepted,
				visDecodeMs: timings?.visDecodeMs,
				lookupRounds: timings?.lookupRounds,
				lookupAccepted: timings?.lookupAccepted,
				plainSteps: timings?.plainSteps,
				acceptedPerPosition: timings?.acceptedPerPosition,
				targetWeightBytes: timings?.targetWeightBytes,
				dflashWeightBytes: timings?.dflashWeightBytes,
				kvCacheFormat: timings?.kvCacheFormat,
				dflashTokPerRound,
				dflashAlpha,
				dflashThinkTokPerRound: thinkSpan.tokPerRound,
				dflashThinkAlpha: thinkSpan.alpha,
				thinkDecodeTokPerSec,
				dflashVisTokPerRound: visSpan.tokPerRound,
				dflashVisAlpha: visSpan.alpha,
				visDecodeTokPerSec,
				thinkRedundancyPct,
				prewarmSource: prewarmCorr?.source,
				prewarmOutcome: prewarmCorr?.outcome,
				prewarmVerified,
				estPrefillSavedMs,
				thinkingChars: telemetry.thinkingChars,
				visibleChars: telemetry.visibleChars,
				bpeCharsPerToken: bpe.charsPerToken,
				bpeThinkCharsPerToken: bpe.thinkCharsPerToken,
				bpeAnswerCharsPerToken: bpe.answerCharsPerToken,
				entropySource,
				meanEntropyBits,
				meanRenyi2Bits,
				meanTop1Prob,
				entropyTokenCount,
				highConfPct,
				uncertainPct,
				contextTokens: ctxUsage?.tokens ?? undefined,
				contextWindow: ctxUsage?.contextWindow ?? ctx.model?.contextWindow,
			};
			recordWorklog("TURN", formatTurnSummaryLine(telemetry.lastTurn), { turnMetrics: telemetry.lastTurn });
			const takeaway = buildLearningMicroInsight(telemetry.lastTurn, telemetry.completedTurnCount);
			recordWorklog("LEARN", takeaway);
		}

		clearThinkingWidget(ctx);
		requestRenderRef?.();
	});

	pi.on("tool_execution_start", (event, ctx) => {
		activeCtx = ctx;
		const now = Date.now();
		telemetry.phase = "tool";
		telemetry.activeToolName = event.toolName;
		telemetry.toolStartedAt = now;

		const rawArgs = (event.args ?? {}) as Record<string, unknown>;
		let commandSummary = "";
		let targetDir: string | undefined;
		let timeoutSec: number | undefined;
		let bufferedByPipe: string | undefined;
		let usesRemoteGpu = false;
		if (event.toolName === "bash" && typeof rawArgs.command === "string") {
			const meta = inspectBashCommandMeta(rawArgs.command);
			commandSummary = meta.summary;
			targetDir = meta.targetDir;
			timeoutSec =
				typeof rawArgs.timeout === "number" && Number.isFinite(rawArgs.timeout) && rawArgs.timeout > 0
					? Math.round(rawArgs.timeout)
					: meta.timeoutSec;
			bufferedByPipe = meta.bufferedByPipe;
			usesRemoteGpu = Boolean(meta.usesRemoteGpu);
		} else if (event.toolName === "web_fetch" && typeof rawArgs.url === "string") {
			commandSummary = rawArgs.url;
		} else if (typeof rawArgs.query === "string") {
			commandSummary = `"${rawArgs.query}"`;
		} else if (typeof rawArgs.path === "string") {
			commandSummary = rawArgs.path;
		}

		activeTools.set(event.toolCallId, {
			toolCallId: event.toolCallId,
			toolName: event.toolName,
			commandSummary,
			targetDir,
			timeoutSec,
			bufferedByPipe,
			...(usesRemoteGpu ? { usesRemoteGpu: true } : {}),
			startedAt: now,
			lastOutputAt: undefined,
			outputBytes: 0,
			outputLines: 0,
			tailLines: [],
		});

		recordWorklog(
			"TOOL",
			`[TOOL: ${event.toolName}] Live KV cached in VRAM while host executes ${event.toolName}${commandSummary ? ` (${commandSummary.slice(0, 64)})` : ""}; output returns to Prefill next`,
		);
		clearThinkingWidget(ctx);
		clearAlertWidget(ctx);
		mountToolWidget(ctx);
		if (event.toolName === "bash") {
			if (activeGoal?.status === "active" && typeof rawArgs.command === "string") {
				const rawCommand = rawArgs.command.trim();
				const logPath = extractCommandLogPath(rawCommand);
				const detachedCmd = isDetachedShellCommand(rawCommand);
				const ref: GoalSubprocessRef = {
					command: rawCommand.slice(0, 240),
					toolName: "bash",
					...(logPath ? { logPath } : {}),
					startedAtMs: now,
					updatedAtMs: now,
					status: "running",
					transientBash: !detachedCmd,
				};
				goalActiveToolRefs.set(event.toolCallId, { goalId: activeGoal.id, ref });
				upsertGoalSubprocess(activeGoal, ref);
				// Checkpoint immediately before entering potentially long external CLI waits (e.g. agy).
				saveGoalCheckpoint(ctx);
			}
			startToolProbeTimer();
			scheduleWorkspaceRetrievalSync(ctx, { full: false, delayMs: 4500 });
		}
		// Opportunistically pre-stage, roll forward, & pre-warm 70% compaction on idle PGX cycles
		// while local tools (e.g. multi-minute bash runs) execute on Mac during multi-turn loops.
		// Starts rolling text checkpoints at 20% (>= 36k tok, 6s debounce), enables post-stage NVFP4
		// RAM-branch pre-warming at >= 45%, uses a faster 1.2s debounce at >= 55%, and rolls forward
		// automatically whenever delta exceeds 65% of the instant-swap cap so 70% is a 0ms swap.
		const anyRemoteGpuToolActive = () => [...activeTools.values()].some((t) => t.usesRemoteGpu);
		if (usesRemoteGpu) {
			cancelBgStageTimer(ctx, "remote_gpu_tool");
			flushStageAbortTelemetry(ctx, event.toolName);
		}
		if (
			!anyRemoteGpuToolActive() &&
			config.autoCompactPercent > 0 &&
			ctx.stageBackgroundCompaction &&
			(!ctx.model?.cost || (ctx.model.cost.input === 0 && ctx.model.cost.output === 0)) &&
			!autoCompactInFlight &&
			!pendingMidTaskAutoCompact &&
			!ctx.hasPendingMessages()
		) {
			const usage = ctx.getContextUsage();
			const ctxWindow = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
			const stageStatus = ctx.getStagedCompactionStatus?.();
			if (
				!stageStatus?.inFlight &&
				!stageStatus?.prewarmInFlight &&
				shouldTriggerBackgroundStage({
					autoCompactPercent: config.autoCompactPercent,
					contextPercent: usage?.percent,
					contextTokens: usage?.tokens,
					contextWindow: ctxWindow,
					sawCompletedAssistantTurn: true,
					isIdle: true,
					hasPendingMessages: false,
					inFlight: autoCompactInFlight,
					stageInFlight: false,
					lastPostCompactPercent,
					mode: "tool",
				})
			) {
				if (bgStageDebounceTimer) {
					clearTimeout(bgStageDebounceTimer);
				}
				const fastToolStagePct = computeFastToolStagePercent(config.autoCompactPercent);
				const toolStagePct = computeToolDowntimeStagePercent(config.autoCompactPercent);
				const prewarmStagePct = computeToolPrewarmStagePercent(config.autoCompactPercent);
				const pctNow = usage?.percent ?? (ctxWindow > 0 ? ((usage?.tokens ?? 0) / ctxWindow) * 100 : 0);
				const debounceMs = pctNow >= fastToolStagePct ? 1200 : 6000;
				bgStageDebounceTimer = setTimeout(() => {
					bgStageDebounceTimer = undefined;
					if (
						activeTools.size === 0 ||
						anyRemoteGpuToolActive() ||
						telemetry.phase !== "tool" ||
						autoCompactInFlight ||
						pendingMidTaskAutoCompact ||
						ctx.hasPendingMessages()
					) {
						return;
					}
					const t0 = Date.now();
					const activeToolLabel = telemetry.activeToolName ?? pickPrimaryActiveTool()?.toolName ?? event.toolName;
					const wasAlreadyInFlight = Boolean(ctx.getStagedCompactionStatus?.().inFlight);
					const skipPrewarm = pctNow < prewarmStagePct;
					const stagePromise = ctx.stageBackgroundCompaction?.(
						skipPrewarm
							? { allowDuringToolExecution: true, skipPrewarm: true }
							: { allowDuringToolExecution: true },
					);
					activeToolStageStartedAt = t0;
					activeToolStagePromise = stagePromise;
					const nowInFlight = Boolean(ctx.getStagedCompactionStatus?.().inFlight);
					if (nowInFlight && !wasAlreadyInFlight && !stageInFlightLogged) {
						stageInFlightLogged = true;
						syncBgStageWorkingMessage(ctx);
						recordWorklog(
							"COMPACT",
							`[STAGE] gpu compacting while ${activeToolLabel} runs at ${pctNow.toFixed(0)}% (>=${toolStagePct}% tool-downtime target): KV-forking older turns on idle GPU`,
						);
						toolWidgetRenderRef?.();
						requestRenderRef?.();
					}
					void stagePromise
						?.then((stagedOk) => {
							const elapsed = Date.now() - t0;
							const status = ctx.getStagedCompactionStatus?.();
							if (!stagedOk) {
								flushStageAbortTelemetry(ctx, activeToolLabel);
								return;
							}
							recordWorklog(
								"COMPACT",
								`[STAGE] Silently pre-staged ${status?.summarizedEntries ?? 0} older entries during ${activeToolLabel} execution at ${pctNow.toFixed(0)}% (>=${toolStagePct}% tool-downtime target) in ${formatDurationCompact(elapsed)} - ${config.autoCompactPercent}% auto-compact ready for instant swap`,
							);
						})
						.catch(() => {})
						.finally(() => {
							if (activeToolStagePromise === stagePromise) {
								activeToolStagePromise = undefined;
								activeToolStageStartedAt = 0;
							}
							if (!ctx.getStagedCompactionStatus?.().inFlight) {
								stageInFlightLogged = false;
							}
							flushStageAbortTelemetry(ctx, activeToolLabel);
							flushPrewarmTelemetry(ctx);
							syncBgStageWorkingMessage(ctx);
							toolWidgetRenderRef?.();
							requestRenderRef?.();
						});
				}, debounceMs);
				if (typeof bgStageDebounceTimer.unref === "function") bgStageDebounceTimer.unref();
			}
		}
		startTickTimer(ctx);
		requestRenderRef?.();
	});

	pi.on("tool_execution_update", (event, ctx) => {
		activeCtx = ctx;
		const item = activeTools.get(event.toolCallId);
		if (!item) return;
		const partial = event.partialResult as { content?: Array<{ type?: string; text?: string }> } | undefined;
		if (!partial || !Array.isArray(partial.content)) return;
		let text = "";
		for (const block of partial.content) {
			if (block?.type === "text" && typeof block.text === "string") {
				text += block.text;
			}
		}
		if (!text) return;
		const cleaned = stripAnsiSequences(text).replace(/\r/g, "");
		item.outputBytes = Buffer.byteLength(cleaned, "utf-8");
		item.lastOutputAt = Date.now();
		const lines = cleaned
			.split("\n")
			.map((l) => formatLiveToolOutputLine(l))
			.filter((l) => l.length > 0);
		item.outputLines = lines.length;
		item.tailLines = lines.slice(-2);
		toolWidgetRenderRef?.();
		requestRenderRef?.();
	});

	pi.on("tool_execution_end", async (event, ctx) => {
		activeCtx = ctx;
		const finished = activeTools.get(event.toolCallId);
		const startedAt = finished?.startedAt ?? telemetry.toolStartedAt;
		const elapsed = startedAt ? formatDurationCompact(Date.now() - startedAt) : undefined;
		const toolLabel = event.toolName ?? finished?.toolName ?? telemetry.activeToolName ?? "tool";
		recordWorklog(
			"TOOL",
			`[TOOL: ${toolLabel}] Finished${elapsed ? ` in ${elapsed}` : ""} - feeding result back into Prefill`,
		);
		activeTools.delete(event.toolCallId);
		const trackedGoalEntry = goalActiveToolRefs.get(event.toolCallId);
		if (trackedGoalEntry) {
			goalActiveToolRefs.delete(event.toolCallId);
			const trackedGoalRef = trackedGoalEntry.ref;
			const endNow = Date.now();
			const detachedCmd = isDetachedShellCommand(trackedGoalRef.command);
			if (detachedCmd && trackedGoalRef.pid === undefined) {
				const resObj = event.result as { content?: Array<{ type?: string; text?: string }> } | undefined;
				let outText = "";
				if (resObj && Array.isArray(resObj.content)) {
					for (const b of resObj.content) {
						if (b?.type === "text" && typeof b.text === "string") {
							outText += `${b.text}\n`;
						}
					}
				}
				const candidatePid = extractDetachedPidFromOutput(outText);
				if (candidatePid !== undefined) {
					const pidCheck = probeOsPidIdentity(candidatePid, { startedAtMs: trackedGoalRef.startedAtMs });
					if (pidCheck.alive) {
						trackedGoalRef.pid = candidatePid;
						if (pidCheck.procStartTag) trackedGoalRef.procStartTag = pidCheck.procStartTag;
					}
				}
			}
			const pidInfo =
				trackedGoalRef.pid !== undefined
					? probeOsPidIdentity(trackedGoalRef.pid, {
							expectedStartTag: trackedGoalRef.procStartTag,
							startedAtMs: trackedGoalRef.startedAtMs,
						})
					: { alive: false };
			const stillRunning = pidInfo.alive;
			if (pidInfo.procStartTag) trackedGoalRef.procStartTag = pidInfo.procStartTag;
			trackedGoalRef.status = stillRunning ? "running" : detachedCmd ? "unknown" : "exited";
			trackedGoalRef.updatedAtMs = endNow;
			if (activeGoal?.status === "active" && activeGoal.id === trackedGoalEntry.goalId) {
				if (!stillRunning && !detachedCmd && trackedGoalRef.transientBash) {
					// Remove temporary crash-recovery entry for finished synchronous foreground bash commands.
					activeGoal.pendingSubprocesses = activeGoal.pendingSubprocesses.filter(
						(p) =>
							!(
								p.transientBash &&
								p.command === trackedGoalRef.command &&
								p.startedAtMs === trackedGoalRef.startedAtMs
							),
					);
					activeGoal.updatedAtMs = endNow;
				} else {
					upsertGoalSubprocess(activeGoal, trackedGoalRef);
				}
				saveGoalCheckpoint(ctx);
			}
		}
		const remaining = pickPrimaryActiveTool();
		if (remaining) {
			telemetry.activeToolName = remaining.toolName;
			telemetry.toolStartedAt = remaining.startedAt;
			toolWidgetRenderRef?.();
		} else {
			telemetry.activeToolName = undefined;
			telemetry.toolStartedAt = undefined;
			clearToolWidget(ctx);
			// If context is already near the auto-compaction threshold (within 8%, e.g. >= 62% at 70%)
			// and a KV-forked stage has already passed initial prefill (>= 1.5s elapsed) and is streaming
			// its short summary on the GPU, allow a bounded grace window so it banks the 0ms checkpoint
			// instead of killing it 2-4s early and forcing a foreground compaction one turn later.
			const inFlightPromise = activeToolStagePromise;
			const stageStatus = ctx.getStagedCompactionStatus?.();
			const usage = ctx.getContextUsage();
			const ctxWindow = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
			const pctNow = usage?.percent ?? (ctxWindow > 0 ? ((usage?.tokens ?? 0) / ctxWindow) * 100 : 0);
			const nearAutoCompact = config.autoCompactPercent > 0 && pctNow >= Math.max(15, config.autoCompactPercent - 8);
			const stageElapsedMs = activeToolStageStartedAt > 0 ? Date.now() - activeToolStageStartedAt : 0;
			if (
				inFlightPromise &&
				stageStatus?.inFlight &&
				nearAutoCompact &&
				stageElapsedMs >= TOOL_EXIT_STAGE_MIN_ELAPSED_MS &&
				!autoCompactInFlight &&
				!ctx.hasPendingMessages()
			) {
				let graceTimer: ReturnType<typeof setTimeout> | undefined;
				const graceTimeout = new Promise<false>((resolve) => {
					graceTimer = setTimeout(() => resolve(false), TOOL_EXIT_STAGE_GRACE_MS);
					if (typeof graceTimer.unref === "function") graceTimer.unref();
				});
				try {
					await Promise.race([inFlightPromise.catch(() => false), graceTimeout]);
				} finally {
					if (graceTimer) clearTimeout(graceTimer);
				}
			}
			// Release any still-running tool-downtime background stage/prewarm right as the last tool
			// finishes so PGX's worker is already free before the next turn's HTTP request arrives.
			cancelBgStageTimer(ctx, "tool_exit");
		}
		requestRenderRef?.();
	});

	// Smart tool-result context hygiene (protects PGX prefill & 30B Muse when compaction is off)
	pi.on("tool_result", (event, ctx) => {
		if ((event.toolName === "edit" || event.toolName === "write" || event.toolName === "bash") && !event.isError) {
			scheduleWorkspaceRetrievalSync(ctx, { full: false, delayMs: 1200 });
		}
		if (config.trimChars <= 0) return undefined;
		if (!Array.isArray(event.content) || event.content.length === 0) return undefined;

		let changed = false;
		const nextContent = event.content.map((block) => {
			if (block.type !== "text") return block;
			if (!shouldTrimTool(event.toolName, block.text.length, config.trimChars)) {
				// Still strip noisy ANSI escape sequences from bash output even when under budget
				if (event.toolName === "bash") {
					const trimmedResult = trimToolResultText(block.text, {
						toolName: event.toolName,
						toolCallId: event.toolCallId,
						trimChars: config.trimChars,
					});
					if (trimmedResult.trimmed) {
						changed = true;
						return { ...block, text: trimmedResult.text };
					}
				}
				return block;
			}
			const trimmedResult = trimToolResultText(block.text, {
				toolName: event.toolName,
				toolCallId: event.toolCallId,
				trimChars: config.trimChars,
			});
			if (trimmedResult.trimmed) {
				changed = true;
				return { ...block, text: trimmedResult.text };
			}
			return block;
		});

		if (!changed) return undefined;
		return { content: nextContent };
	});

	pi.on("turn_end", (event, ctx) => {
		activeCtx = ctx;
		if (Date.now() - lastRetrievalStatusCheckAt >= 60_000) {
			scheduleWorkspaceRetrievalSync(ctx, { full: false, delayMs: 800 });
		}
		// During long autonomous tool loops, pause cleanly after tool results finish if we crossed the HUD auto-compact %
		// so we compact immediately without sending a stray LLM request, then auto-resume work in agent_settled.
		if (
			config.autoCompactPercent <= 0 ||
			autoCompactInFlight ||
			pendingMidTaskAutoCompact ||
			event.toolResults.length === 0
		) {
			return;
		}
		const usage = ctx.getContextUsage();
		const ctxWindow = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
		if (
			shouldTriggerAutoCompact({
				autoCompactPercent: config.autoCompactPercent,
				contextPercent: usage?.percent,
				contextTokens: usage?.tokens,
				contextWindow: ctxWindow,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: ctx.hasPendingMessages(),
				inFlight: autoCompactInFlight,
				lastPostCompactPercent,
			})
		) {
			pendingMidTaskAutoCompact = true;
			ctx.abort();
		}
	});

	pi.on("agent_settled", (event, ctx) => {
		activeCtx = ctx;
		flushPrewarmTelemetry(ctx);
		resetTurnTelemetry(ctx);
		if (telemetry.restoreThinkingLevel !== undefined) {
			const toRestore = telemetry.restoreThinkingLevel;
			telemetry.restoreThinkingLevel = undefined;
			telemetry.overrideThinkingLevel = undefined;
			setThinkingLevelInternal(toRestore);
			requestRenderRef?.();
		}

		const resumeAfterCompact = pendingMidTaskAutoCompact;
		pendingMidTaskAutoCompact = false;
		let startedAutoCompact = false;
		midTaskAutoCompactResuming = resumeAfterCompact;
		const hadCompletedTurn = sawCompletedAssistantTurn || resumeAfterCompact;
		sawCompletedAssistantTurn = false;
		const usage = ctx.getContextUsage();
		const ctxWindow = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
		if (
			shouldTriggerAutoCompact({
				autoCompactPercent: config.autoCompactPercent,
				contextPercent: usage?.percent,
				contextTokens: usage?.tokens,
				contextWindow: ctxWindow,
				sawCompletedAssistantTurn: hadCompletedTurn,
				isIdle: ctx.isIdle(),
				hasPendingMessages: ctx.hasPendingMessages(),
				inFlight: autoCompactInFlight,
				lastPostCompactPercent,
			})
		) {
			startedAutoCompact = true;
			const ctxTokens = usage?.tokens ?? 0;
			const pct = usage?.percent ?? (ctxWindow > 0 ? (ctxTokens / ctxWindow) * 100 : 0);
			autoCompactInFlight = true;
			compactTriggerSource = "auto";
			if (ctx.hasUI) {
				ctx.ui.notify(
					`Auto-compacting context at ${pct.toFixed(0)}% (${formatTokens(ctxTokens)}/${formatTokens(ctxWindow)} · target ${config.autoCompactPercent}%)${resumeAfterCompact ? " - will resume automatically" : ""} (Esc cancels)`,
					"info",
				);
			}
			ctx.compact({
				onComplete: (result) => {
					autoCompactInFlight = false;
					compactTriggerSource = undefined;
					const shouldResumeNow = resumeAfterCompact;
					midTaskAutoCompactResuming = false;
					if (result.estimatedTokensAfter !== undefined) {
						if (lastCompaction) {
							lastCompaction.tokensAfter = result.estimatedTokensAfter;
						}
						if (ctxWindow > 0) {
							lastPostCompactPercent = (result.estimatedTokensAfter / ctxWindow) * 100;
						}
					}
					requestRenderRef?.();
					if (shouldResumeNow && ctx.isIdle() && !ctx.hasPendingMessages()) {
						cancelBgStageTimer(ctx, "turn_start");
						if (ctx.hasUI) {
							ctx.ui.notify("Auto-compaction complete - resuming in-progress task...", "info");
						}
						pi.sendUserMessage(
							`Context was automatically compacted at ${config.autoCompactPercent}%. Continue the in-progress task from where you left off.`,
						);
					} else {
						resumeActiveGoalAfterCompaction(ctx);
					}
				},
				onError: (error) => {
					autoCompactInFlight = false;
					compactTriggerSource = undefined;
					midTaskAutoCompactResuming = false;
					clearCompactionWidget(ctx);
					const errorMessage = error instanceof Error ? error.message : String(error ?? "");
					const isUserCancelled =
						!isRetryableNetworkError(error) && /^(?:auto-)?compaction cancelled$/i.test(errorMessage.trim());
					if (isUserCancelled) {
						if (activeGoal?.status === "active") {
							pauseActiveGoal(ctx, "auto-compaction cancelled");
						}
						return;
					}
					resumeActiveGoalAfterCompaction(ctx);
				},
			});
		} else {
			midTaskAutoCompactResuming = false;
		}
		handleGoalAgentSettled(event, ctx, resumeAfterCompact && startedAutoCompact);
		if (
			!autoCompactInFlight &&
			goalContinueTimer === undefined &&
			goalVerifyInFlight === undefined &&
			ctx.stageBackgroundCompaction &&
			(!ctx.model?.cost || (ctx.model.cost.input === 0 && ctx.model.cost.output === 0)) &&
			shouldTriggerBackgroundStage({
				autoCompactPercent: config.autoCompactPercent,
				contextPercent: usage?.percent,
				contextTokens: usage?.tokens,
				contextWindow: ctxWindow,
				sawCompletedAssistantTurn: hadCompletedTurn,
				isIdle: ctx.isIdle(),
				hasPendingMessages: ctx.hasPendingMessages(),
				inFlight: autoCompactInFlight,
				stageInFlight: ctx.getStagedCompactionStatus?.().inFlight ?? false,
				lastPostCompactPercent,
			})
		) {
			if (bgStageDebounceTimer) {
				clearTimeout(bgStageDebounceTimer);
			}
			const stagePctTarget = computeBackgroundStagePercent(config.autoCompactPercent);
			const pctNow = usage?.percent ?? (ctxWindow > 0 ? ((usage?.tokens ?? 0) / ctxWindow) * 100 : 0);
			bgStageDebounceTimer = setTimeout(() => {
				bgStageDebounceTimer = undefined;
				if (!ctx.isIdle() || ctx.hasPendingMessages() || autoCompactInFlight) return;
				const t0 = Date.now();
				const stagePromise = ctx.stageBackgroundCompaction?.();
				const stNow = ctx.getStagedCompactionStatus?.();
				if (stNow && (stNow.inFlight || stNow.prewarmInFlight || (stNow.staged && !stNow.prewarmed))) {
					startIdleBgRenderPoll(ctx);
					requestRenderRef?.();
				}
				void stagePromise
					?.then((stagedOk) => {
						const elapsed = Date.now() - t0;
						const status = ctx.getStagedCompactionStatus?.();
						if (!stagedOk) {
							flushStageAbortTelemetry(ctx);
							return;
						}
						recordWorklog(
							"COMPACT",
							`[STAGE] Silently pre-staged ${status?.summarizedEntries ?? 0} older entries at ${pctNow.toFixed(0)}% (>=${stagePctTarget}% stage target) in ${formatDurationCompact(elapsed)} - ${config.autoCompactPercent}% auto-compact ready for instant swap`,
						);
						startIdleBgRenderPoll(ctx);
					})
					.catch(() => {})
					.finally(() => {
						flushStageAbortTelemetry(ctx);
						flushPrewarmTelemetry(ctx);
						requestRenderRef?.();
					});
			}, 450);
			if (typeof bgStageDebounceTimer.unref === "function") bgStageDebounceTimer.unref();
		} else if (
			!hadCompletedTurn &&
			!autoCompactInFlight &&
			goalContinueTimer === undefined &&
			goalVerifyInFlight === undefined &&
			ctx.prewarmLivePrefix
		) {
			const retrySource =
				retryUnparkedPrewarmSource ??
				(pendingPrewarmCorrelation?.outcome === "aborted" &&
				(pendingPrewarmCorrelation.source === "session_resume" ||
					pendingPrewarmCorrelation.source === "post_compact")
					? pendingPrewarmCorrelation.source
					: undefined);
			if (
				retrySource &&
				!liveSessionPrefixVerified &&
				retriedAbortedPrewarmCount < 1 &&
				ctx.isIdle() &&
				!ctx.hasPendingMessages() &&
				(!ctx.model?.cost || (ctx.model.cost.input === 0 && ctx.model.cost.output === 0))
			) {
				retriedAbortedPrewarmCount += 1;
				retryUnparkedPrewarmSource = undefined;
				pendingPrewarmCorrelation = undefined;
				startIdleBgRenderPoll(ctx);
				void Promise.resolve(ctx.prewarmLivePrefix({ delayMs: 650, source: retrySource }))
					.catch(() => false)
					.finally(() => {
						flushPrewarmTelemetry(ctx);
						requestRenderRef?.();
					});
			}
		}
	});

	// ── PorkiCoder Matrix Tool Renderers (Web Fetch & Brave Search) ──────────

	pi.registerToolRenderer((toolName, next) => {
		const isWebFetch = toolName === "web_fetch";
		const isBraveWeb = toolName === "mcp__brave_search__brave_web_search" || toolName === "brave_web_search";
		const isBraveNews = toolName === "mcp__brave_search__brave_news_search" || toolName === "brave_news_search";
		if (!isWebFetch && !isBraveWeb && !isBraveNews) {
			return next();
		}

		const extractText = (content: Array<{ type: string; text?: string }>): string =>
			content
				.filter((b): b is { type: "text"; text: string } => b.type === "text" && typeof b.text === "string")
				.map((b) => b.text)
				.join("\n");

		if (isWebFetch) {
			return {
				renderCall(args, thm) {
					const a = (args ?? {}) as Record<string, unknown>;
					const rawUrl = typeof a.url === "string" ? a.url : "";
					const label = thm.bold(thm.fg("accent", "WEB FETCH")) + thm.fg("borderMuted", " // ");
					const target = rawUrl ? thm.fg("mdLink", rawUrl) : thm.fg("dim", "…");
					return new Text(`${label}${target}`, 0, 0);
				},
				renderResult(result, options, thm, context) {
					if (options.isPartial) {
						return new Text(thm.fg("dim", "fetching…"), 0, 0);
					}
					const text = extractText(result.content);
					const details = (result.details ?? {}) as Record<string, unknown>;
					const status = typeof details.status === "number" ? details.status : undefined;
					const totalChars = typeof details.totalChars === "number" ? details.totalChars : text.length;
					const statusBadge = context.isError
						? thm.bold(thm.fg("error", status !== undefined ? `HTTP ${status} ERROR` : "ERROR"))
						: status !== undefined
							? status >= 200 && status < 400
								? thm.fg("success", `HTTP ${status}`)
								: thm.fg("error", `HTTP ${status}`)
							: thm.fg("muted", "done");
					const dur =
						context.durationMs !== undefined
							? `${thm.fg("borderMuted", " · ")}${thm.fg("dim", formatDurationCompact(context.durationMs))}`
							: "";
					const summary = `${statusBadge}${thm.fg("borderMuted", " · ")}${thm.fg("dim", `${totalChars.toLocaleString()} chars`)}${dur}${options.expanded ? "" : thm.fg("dim", " (Ctrl+O expand)")}`;
					if (!options.expanded) {
						const previewLines = text
							.split("\n")
							.map((l) => l.trim())
							.filter(
								(l) => l && !l.startsWith("URL:") && !l.startsWith("Status:") && !l.startsWith("Content-Type:"),
							)
							.slice(0, 3)
							.map((l) => thm.fg(context.isError ? "error" : "toolOutput", l.slice(0, 140)));
						return new Text([summary, ...previewLines].join("\n"), 0, 0);
					}
					return new Text(`${summary}\n\n${thm.fg(context.isError ? "error" : "toolOutput", text)}`, 0, 0);
				},
			};
		}

		// Brave Web / News Search renderer
		const badgeTitle = isBraveNews ? "BRAVE NEWS" : "BRAVE SEARCH";
		return {
			renderCall(args, thm) {
				const a = (args ?? {}) as Record<string, unknown>;
				const query = typeof a.query === "string" ? a.query : "";
				const count = typeof a.count === "number" ? ` · ${a.count} results` : "";
				const line =
					thm.bold(thm.fg("accent", badgeTitle)) +
					thm.fg("borderMuted", " // ") +
					thm.fg("mdLink", query ? `"${query}"` : "…") +
					thm.fg("dim", count);
				return new Text(line, 0, 0);
			},
			renderResult(result, options, thm, context) {
				if (options.isPartial) {
					return new Text(thm.fg("dim", "searching…"), 0, 0);
				}
				const text = extractText(result.content);
				const nonEmpty = text
					.split("\n")
					.map((l) => l.trim())
					.filter(Boolean);
				const titleLines = nonEmpty
					.filter((l) => /^title:/i.test(l) || /^url:/i.test(l) || /^https?:\/\//i.test(l))
					.slice(0, 6);
				const leadBadge = context.isError
					? thm.bold(thm.fg("error", "ERROR"))
					: thm.fg("accent", `${nonEmpty.length} lines`);
				const dur =
					context.durationMs !== undefined
						? `${thm.fg("borderMuted", " · ")}${thm.fg("dim", formatDurationCompact(context.durationMs))}`
						: "";
				const header =
					leadBadge +
					thm.fg("borderMuted", " · ") +
					thm.fg("dim", `${text.length.toLocaleString()} chars`) +
					dur +
					(options.expanded ? "" : thm.fg("dim", " (Ctrl+O expand)"));
				if (!options.expanded) {
					const preview = (titleLines.length > 0 ? titleLines : nonEmpty.slice(0, 4)).map((l) =>
						thm.fg(context.isError ? "error" : "toolOutput", l.slice(0, 140)),
					);
					return new Text([header, ...preview].join("\n"), 0, 0);
				}
				return new Text(`${header}\n\n${thm.fg(context.isError ? "error" : "toolOutput", text)}`, 0, 0);
			},
		};
	});

	// ── Commands: /porkipi and /prune ─────────────────────────────────────────

	pi.registerCommand("porkipi", {
		description: "Configure PorkiPi HUD, thinking ticker, watchdog, and tool-output trim",
		getArgumentCompletions(prefix: string): AutocompleteItem[] | null {
			const candidates: AutocompleteItem[] = [
				{
					value: "stats",
					label: "stats",
					description: "Show last turn PGX speed, DFlash, TTFT, and KV cache stats",
				},
				{ value: "hud on", label: "hud on", description: "Enable PorkiPi telemetry footer" },
				{ value: "hud off", label: "hud off", description: "Restore built-in Pi footer" },
				{
					value: "learn on",
					label: "learn on",
					description: "Show live 1-line educational LLM micro-insight in footer",
				},
				{ value: "learn off", label: "learn off", description: "Hide educational micro-insight line in footer" },
				{ value: "ticker on", label: "ticker on", description: "Show 3-line rolling live thinking ticker" },
				{ value: "ticker off", label: "ticker off", description: "Hide rolling live thinking ticker" },
				{ value: "watchdog warn", label: "watchdog warn", description: "Warn on reasoning loops or 30s stalls" },
				{ value: "watchdog auto", label: "watchdog auto", description: "Auto-abort detected reasoning loops" },
				{ value: "watchdog off", label: "watchdog off", description: "Disable reasoning-loop & stall watchdog" },
				{
					value: "trim 16000",
					label: "trim 16000",
					description: "Trim noisy tool output over 16k chars (with disk spill)",
				},
				{ value: "trim off", label: "trim off", description: "Disable automatic tool-output trimming" },
				{
					value: "compact 70",
					label: "compact 70",
					description: "Auto-compact context at 70% of HUD bar (default)",
				},
				{ value: "compact 50", label: "compact 50", description: "Auto-compact context at 50% of HUD bar" },
				{ value: "compact off", label: "compact off", description: "Disable automatic percentage compaction" },
			];
			const q = prefix.trim().toLowerCase();
			const filtered = q ? candidates.filter((c) => c.value.toLowerCase().includes(q)) : candidates;
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			activeCtx = ctx;
			const parts = args.trim().split(/\s+/).filter(Boolean);
			const sub = parts[0]?.toLowerCase();
			const val = parts[1]?.toLowerCase();

			if (!sub || sub === "status") {
				const active = pi.getActiveTools();
				const hasWebFetch = active.includes("web_fetch");
				const hasBrave = active.some((t) => t.includes("brave"));
				const wlStats = getWorklogStore().getStorageStats();
				const updateNote = getUpdateIndicatorLabel() ? ` · ${getUpdateIndicatorLabel()}` : "";
				ctx.ui.notify(
					`PORKIPI v${PORKIPI_VERSION}${updateNote} // hud=${config.hud ? "on" : "off"} · learn=${config.learn ? "on" : "off"} · ticker=${config.ticker ? "on" : "off"} · watchdog=${config.watchdog} · trim=${config.trimChars > 0 ? `${config.trimChars}c` : "off"} · compact=${config.autoCompactPercent > 0 ? `${config.autoCompactPercent}%` : "off"} · worklog=${formatBytesCompact(wlStats.totalBytes)} (${wlStats.archiveCount}/${WORKLOG_MAX_ARCHIVES} gz) · web_fetch=${hasWebFetch ? "on" : "off"} · brave=${hasBrave ? "on" : "off"} · ForcePush=Option+M`,
					"info",
				);
				return;
			}

			if (sub === "stats") {
				const usage = ctx.getContextUsage();
				const lt = telemetry.lastTurn;
				const tps = telemetry.lastDecodeTokPerSec ? `${telemetry.lastDecodeTokPerSec.toFixed(1)} tok/s` : "n/a";
				const dflash = lt?.dflashTokPerRound
					? ` · DFlash=${lt.dflashTokPerRound.toFixed(2)}x${lt.dflashAlpha !== undefined ? `(α=${Math.round(lt.dflashAlpha * 100)}%)` : ""}`
					: "";
				const arch = lt
					? resolveModelArchSpec(lt.modelId, {
							targetWeightBytes: lt.targetWeightBytes,
							dflashWeightBytes: lt.dflashWeightBytes,
							kvCacheFormat: lt.kvCacheFormat,
						})
					: undefined;
				const roof = lt && arch ? computeRooflineStats(lt, arch) : undefined;
				const bw =
					roof && arch
						? roof.impliedMinSpecMultiplier !== undefined
							? ` · Spec≥${roof.impliedMinSpecMultiplier.toFixed(1)}x (${formatMemBytes(roof.kvStats.kvTotalBytes)} KV)`
							: ` · BW=${roof.achievedBandwidthGBs.toFixed(0)}/${arch.hwPeakBandwidthGBs}GB/s (${formatMemBytes(roof.kvStats.kvTotalBytes)} KV)`
						: "";
				const pp = lt?.prefillTokPerSec ? ` · prefill=${formatCompactCount(lt.prefillTokPerSec)} tok/s` : "";
				const ttft = telemetry.lastTtftMs !== undefined ? formatDurationCompact(telemetry.lastTtftMs) : "n/a";
				const kv = telemetry.lastKvHitRate !== undefined ? `${telemetry.lastKvHitRate.toFixed(1)}%` : "n/a";
				const bpe = lt?.bpeCharsPerToken ? ` · BPE=${lt.bpeCharsPerToken.toFixed(2)} ch/tok` : "";
				const ent = lt?.meanEntropyBits !== undefined ? ` · ent=${lt.meanEntropyBits.toFixed(2)}b` : "";
				const think =
					lt && lt.reasoningTokens > 0 && lt.predictedTokens > 0
						? ` · think=${Math.round((lt.reasoningTokens / lt.predictedTokens) * 100)}%`
						: "";
				const ctxStr =
					usage?.tokens != null
						? `${formatTokens(usage.tokens)}/${formatTokens(usage.contextWindow)} (${(usage.percent ?? 0).toFixed(1)}%)`
						: "n/a";
				ctx.ui.notify(
					`PGX Telemetry // model=${ctx.model?.id ?? "none"} · decode=${tps}${dflash}${bw}${pp} · TTFT=${ttft} · KV=${kv}${bpe}${ent}${think} · ctx=${ctxStr} (/explain math)`,
					"info",
				);
				return;
			}

			if (sub === "hud" && (val === "on" || val === "off")) {
				config.hud = val === "on";
				savePorkiPiConfig(config);
				installPorkiFooter(ctx);
				ctx.ui.notify(`PorkiPi HUD footer: ${val}`, "info");
				return;
			}

			if (sub === "learn" && (val === "on" || val === "off")) {
				config.learn = val === "on";
				savePorkiPiConfig(config);
				requestRenderRef?.();
				ctx.ui.notify(`PorkiPi live LLM learning trace: ${val}`, "info");
				return;
			}

			if (sub === "ticker" && (val === "on" || val === "off")) {
				config.ticker = val === "on";
				savePorkiPiConfig(config);
				if (!config.ticker) clearThinkingWidget(ctx);
				ctx.ui.notify(`PorkiPi rolling thinking ticker: ${val}`, "info");
				return;
			}

			if (sub === "watchdog" && (val === "warn" || val === "auto" || val === "off")) {
				config.watchdog = val as WatchdogMode;
				savePorkiPiConfig(config);
				if (val === "off") clearAlertWidget(ctx);
				ctx.ui.notify(`PorkiPi reasoning-loop watchdog: ${val}`, "info");
				requestRenderRef?.();
				return;
			}

			if (sub === "trim") {
				if (val === "off" || val === "0") {
					config.trimChars = 0;
					savePorkiPiConfig(config);
					ctx.ui.notify("PorkiPi tool-output trim disabled.", "info");
					return;
				}
				const n = Number(val);
				if (Number.isFinite(n) && n >= 2000) {
					config.trimChars = Math.floor(n);
					savePorkiPiConfig(config);
					ctx.ui.notify(
						`PorkiPi tool-output trim threshold set to ${config.trimChars.toLocaleString()} chars.`,
						"info",
					);
					return;
				}
				ctx.ui.notify("Usage: /porkipi trim <chars>=2000 | off", "warning");
				return;
			}

			if (sub === "compact") {
				if (val === "off" || val === "0") {
					config.autoCompactPercent = 0;
					savePorkiPiConfig(config);
					requestRenderRef?.();
					ctx.ui.notify("PorkiPi auto-compaction disabled (manual /compact still works anytime).", "info");
					return;
				}
				const n = Number(val?.replace(/%$/, ""));
				if (Number.isFinite(n) && n >= 20 && n <= 95) {
					config.autoCompactPercent = Math.round(n);
					savePorkiPiConfig(config);
					requestRenderRef?.();
					ctx.ui.notify(
						`PorkiPi auto-compaction set to ${config.autoCompactPercent}% of the HUD context bar.`,
						"info",
					);
					return;
				}
				ctx.ui.notify("Usage: /porkipi compact <20-95 | off>", "warning");
				return;
			}

			ctx.ui.notify(
				"Usage: /porkipi [stats | hud on|off | learn on|off | ticker on|off | watchdog warn|auto|off | trim <chars>|off | compact <20-95>|off]",
				"info",
			);
		},
	});

	type WorklogFilter = "all" | "learn" | "phases";
	type WorklogScope = "session" | "recent" | "daily";
	const openExplainOverlay = async (
		args: string,
		ctx: ExtensionCommandContext,
		opts?: { defaultTab?: ExplainTabId; initialFilter?: WorklogFilter; initialScope?: WorklogScope },
	) => {
		activeCtx = ctx;
		const parts = args.trim().split(/\s+/).filter(Boolean);
		const firstArg = (parts[0] ?? "").toLowerCase();
		const restArg = parts.slice(1).join(" ").trim();

		if (opts?.defaultTab === "worklog" && firstArg === "clear") {
			worklog.length = 0;
			ctx.ui.notify("Cleared current session in-memory worklog view (persisted history kept safe on disk).", "info");
			return;
		}
		if (opts?.defaultTab === "worklog" && firstArg === "export") {
			try {
				const store = getWorklogStore();
				const entriesToExport =
					worklog.length > 0
						? worklog
						: store.loadRecentRecords(400).map((r) => ({ timestampMs: r.ts, kind: r.k, text: r.t }));
				const savedPath = store.exportMarkdown("PorkiPi Worklog Snapshot", entriesToExport, restArg || undefined);
				ctx.ui.notify(`Exported ${entriesToExport.length} worklog events to ${savedPath}`, "info");
			} catch (error) {
				ctx.ui.notify(
					`Worklog export failed: ${error instanceof Error ? error.message : String(error)}`,
					"warning",
				);
			}
			return;
		}

		const isWorklogSubArg =
			!firstArg ||
			firstArg === "all" ||
			firstArg === "learn" ||
			firstArg === "phases" ||
			firstArg === "recent" ||
			firstArg === "daily" ||
			firstArg === "session";
		const initialTab: ExplainTabId = isWorklogSubArg
			? (opts?.defaultTab ?? "worklog")
			: resolveExplainTabId(firstArg || opts?.defaultTab);

		let filter: WorklogFilter =
			opts?.initialFilter ?? (firstArg === "learn" ? "learn" : firstArg === "phases" ? "phases" : "all");
		let scope: WorklogScope =
			opts?.initialScope ?? (firstArg === "recent" ? "recent" : firstArg === "daily" ? "daily" : "session");

		const buildCompactExplainInfo = (): CompactionExplainInfo => {
			const liveUsage = ctx.getContextUsage();
			return {
				autoCompactPercent: config.autoCompactPercent,
				keepRecentTokens: compactionLive.keepRecentTokens,
				watchdogMode: config.watchdog,
				sessionTotalIn: cachedTotals?.totalIn,
				sessionTotalOut: cachedTotals?.totalOut,
				sessionTotalCacheRead: cachedTotals?.totalCacheRead,
				contextTokens: liveUsage?.tokens ?? telemetry.lastTurn?.contextTokens,
				contextWindow: liveUsage?.contextWindow ?? telemetry.lastTurn?.contextWindow ?? ctx.model?.contextWindow,
				lastCompaction,
			};
		};

		if (!ctx.hasUI) {
			if (initialTab === "worklog") {
				const dump = worklog.map((e) => `${formatWorklogTime(e.timestampMs)} [${e.kind}] ${e.text}`).join("\n");
				ctx.ui.notify(dump || "Worklog is empty.", "info");
				return;
			}
			const view = buildExplainTabContent(initialTab, telemetry.lastTurn, buildCompactExplainInfo());
			ctx.ui.notify(`${view.title}\n${view.lines.join("\n")}`, "info");
			return;
		}

		const store = getWorklogStore();
		let cachedVersion = -1;
		let diskStats = store.getStorageStats();
		let cachedRecent: WorklogEntry[] | undefined;
		let cachedDaily: DailyWorklogRollup[] | undefined;
		let exportBanner: string | undefined;

		const syncCachesIfNeeded = () => {
			if (cachedVersion !== worklogVersion) {
				cachedVersion = worklogVersion;
				diskStats = store.getStorageStats();
				cachedRecent = undefined;
				cachedDaily = undefined;
			}
		};

		const getScopedEntries = (): WorklogEntry[] => {
			syncCachesIfNeeded();
			if (scope === "recent") {
				cachedRecent ??= store.loadRecentRecords(400).map((r) => ({ timestampMs: r.ts, kind: r.k, text: r.t }));
				return cachedRecent;
			}
			return worklog;
		};

		// Read live telemetry + context window on every render so /explain stays live even if kept open!
		const getLiveSnapshot = (): TurnMetrics | undefined => {
			if (!telemetry.lastTurn) return undefined;
			const liveUsage = ctx.getContextUsage();
			return {
				...telemetry.lastTurn,
				contextTokens: liveUsage?.tokens ?? telemetry.lastTurn.contextTokens,
				contextWindow: liveUsage?.contextWindow ?? telemetry.lastTurn.contextWindow ?? ctx.model?.contextWindow,
			};
		};

		let tabIdx = Math.max(
			0,
			EXPLAIN_TABS.findIndex((t) => t.id === initialTab),
		);
		// Explicit tail-follow flag: always starts pinned to the latest (bottom) rows and stays pinned
		// as new events arrive until the user manually scrolls up.
		let followLatest = true;
		let scrollTop = 0;
		let lastMaxScroll = 0;

		const filterEntries = (): WorklogEntry[] => {
			const base = getScopedEntries();
			if (filter === "learn") {
				return base.filter(
					(e) => e.kind === "LEARN" || e.kind === "TURN" || e.kind === "COMPACT" || e.kind === "ALERT",
				);
			}
			if (filter === "phases") {
				return base.filter((e) => e.kind !== "LEARN");
			}
			return base;
		};

		await ctx.ui.custom<void>((tui, thm, _kb, done) => {
			const getViewportRows = () => Math.max(8, Math.min(18, (tui.terminal.rows || 30) - 12));

			const buildDailyRows = (): string[] => {
				syncCachesIfNeeded();
				cachedDaily ??= store.loadCombinedDailyRollups();
				if (cachedDaily.length === 0) {
					return [
						thm.fg(
							"dim",
							"  No persisted TURN rollups yet — completed turns automatically build daily summaries here.",
						),
					];
				}
				const header = thm.bold(
					thm.fg("mdLink", "DATE        TURNS   DEC t/s  DFLASH   KV HIT  THINK%   PROMPT (NEW/CACHED)    OUT"),
				);
				const out: string[] = [header];
				for (const d of cachedDaily) {
					const avgTps = d.tpsCount > 0 ? (d.tpsSum / d.tpsCount).toFixed(1).padStart(7, " ") : "    n/a";
					const avgDf =
						d.dflashCount > 0 ? `${(d.dflashSum / d.dflashCount).toFixed(2)}x`.padStart(6, " ") : "   n/a";
					const avgKv = d.kvCount > 0 ? `${Math.round(d.kvSum / d.kvCount)}%`.padStart(6, " ") : "   n/a";
					const thinkPct =
						d.outputTokens > 0
							? `${Math.round((d.reasoningTokens / d.outputTokens) * 100)}%`.padStart(6, " ")
							: "   n/a";
					const promptCol = `${formatCompactCount(d.promptNew)} / ${formatCompactCount(d.promptReused)}`.padEnd(
						18,
						" ",
					);
					const outCol = formatCompactCount(d.outputTokens).padStart(6, " ");
					out.push(
						`${thm.fg("text", d.date)}  ${String(d.turns).padStart(5, " ")}   ${thm.fg("accent", avgTps)}  ${thm.fg("mdLink", avgDf)}   ${thm.fg("accent", avgKv)}  ${thm.fg("muted", thinkPct)}   ${thm.fg("dim", promptCol)}  ${thm.fg("text", outCol)}`,
					);
				}
				return out;
			};

			const buildWorklogRows = (width: number): string[] => {
				if (scope === "daily") return buildDailyRows();
				const list = filterEntries();
				if (list.length === 0) {
					return [
						thm.fg(
							"dim",
							"  No entries yet for this view — send a prompt or press s to switch between Session / Recent / Daily.",
						),
					];
				}
				const showDate = scope === "recent";
				const prefixCols = showDate ? 25 : 19; // "MM-DD HH:MM:SS KIND     " vs "HH:MM:SS KIND     "
				const textWidth = Math.max(20, width - 4 - prefixCols);
				const kindColor = (k: WorklogKind) => {
					switch (k) {
						case "TURN":
						case "STREAM":
						case "GOAL":
							return "accent";
						case "LEARN":
						case "THINK":
							return "mdLink";
						case "PREFILL":
						case "TOOL":
						case "COMPACT":
							return "warning";
						case "ALERT":
							return "error";
						default:
							return "muted";
					}
				};

				const out: string[] = [];
				for (const entry of list) {
					const ts = showDate ? formatWorklogDateTime(entry.timestampMs) : formatWorklogTime(entry.timestampMs);
					const kindPadded = entry.kind.padEnd(8, " ");
					const wrapped = wrapWorklogText(entry.text, textWidth);
					for (let i = 0; i < wrapped.length; i++) {
						if (i === 0) {
							const tone = kindColor(entry.kind);
							const bodyTone =
								entry.kind === "TURN" || entry.kind === "LEARN" || entry.kind === "COMPACT" ? "text" : "muted";
							out.push(
								`${thm.fg("dim", ts)} ${thm.bold(thm.fg(tone, kindPadded))} ${thm.fg(bodyTone, wrapped[i])}`,
							);
						} else {
							out.push(`${" ".repeat(prefixCols)}${thm.fg("muted", wrapped[i])}`);
						}
					}
				}
				return out;
			};

			const comp: Component & { handleInput(data: string): void } = {
				handleInput(data: string) {
					if (
						matchesKey(data, "escape") ||
						matchesKey(data, "ctrl+c") ||
						matchesKey(data, "enter") ||
						data === "q" ||
						data === "Q"
					) {
						done(undefined);
						return;
					}
					if (matchesKey(data, "right") || matchesKey(data, "tab") || data === "l") {
						tabIdx = (tabIdx + 1) % EXPLAIN_TABS.length;
						if (EXPLAIN_TABS[tabIdx]?.id === "worklog") followLatest = true;
						tui.requestRender();
						return;
					}
					if (matchesKey(data, "left") || matchesKey(data, "shift+tab") || data === "h") {
						tabIdx = (tabIdx - 1 + EXPLAIN_TABS.length) % EXPLAIN_TABS.length;
						if (EXPLAIN_TABS[tabIdx]?.id === "worklog") followLatest = true;
						tui.requestRender();
						return;
					}
					const digit = Number(data);
					if (data.length === 1 && digit >= 1 && digit <= EXPLAIN_TABS.length) {
						tabIdx = digit - 1;
						if (EXPLAIN_TABS[tabIdx]?.id === "worklog") followLatest = true;
						tui.requestRender();
						return;
					}

					// Worklog-tab scrolling, scope, filter & export controls
					if (EXPLAIN_TABS[tabIdx]?.id === "worklog") {
						const pageRows = getViewportRows();
						if (matchesKey(data, "up") || data === "k") {
							const cur = followLatest ? lastMaxScroll : scrollTop;
							scrollTop = Math.max(0, cur - 1);
							followLatest = false;
							tui.requestRender();
							return;
						}
						if (matchesKey(data, "down") || data === "j") {
							const cur = followLatest ? lastMaxScroll : scrollTop;
							scrollTop = Math.min(lastMaxScroll, cur + 1);
							if (scrollTop >= lastMaxScroll) followLatest = true;
							tui.requestRender();
							return;
						}
						if (matchesKey(data, "pageUp") || data === "u") {
							const cur = followLatest ? lastMaxScroll : scrollTop;
							scrollTop = Math.max(0, cur - pageRows);
							followLatest = false;
							tui.requestRender();
							return;
						}
						if (matchesKey(data, "pageDown") || data === "d") {
							const cur = followLatest ? lastMaxScroll : scrollTop;
							scrollTop = Math.min(lastMaxScroll, cur + pageRows);
							if (scrollTop >= lastMaxScroll) followLatest = true;
							tui.requestRender();
							return;
						}
						if (data === "g" || matchesKey(data, "home")) {
							scrollTop = 0;
							followLatest = false;
							tui.requestRender();
							return;
						}
						if (data === "G" || matchesKey(data, "end")) {
							followLatest = true;
							tui.requestRender();
							return;
						}
						if (data === "s" || data === "S") {
							scope = scope === "session" ? "recent" : scope === "recent" ? "daily" : "session";
							followLatest = true;
							exportBanner = undefined;
							tui.requestRender();
							return;
						}
						if (data === "f" || data === "F") {
							filter = filter === "all" ? "learn" : filter === "learn" ? "phases" : "all";
							followLatest = true;
							tui.requestRender();
							return;
						}
						if (data === "e" || data === "E") {
							try {
								if (scope === "daily") {
									syncCachesIfNeeded();
									cachedDaily ??= store.loadCombinedDailyRollups();
									const saved = store.exportDailyMarkdown(cachedDaily);
									exportBanner = `Saved ${cachedDaily.length} daily rollups → ${saved}`;
								} else {
									const list = filterEntries();
									const saved = store.exportMarkdown(`PorkiPi Worklog (${scope.toUpperCase()})`, list);
									exportBanner = `Saved ${list.length} events → ${saved}`;
								}
							} catch (err) {
								exportBanner = `Export failed: ${err instanceof Error ? err.message : String(err)}`;
							}
							tui.requestRender();
							return;
						}
						if (data === "c" || data === "C") {
							if (scope === "session") {
								worklog.length = 0;
								worklogVersion += 1;
								scrollTop = 0;
								followLatest = true;
								exportBanner = "Cleared in-memory session view (disk archives untouched)";
								tui.requestRender();
							}
							return;
						}
					}
				},
				render(width: number): string[] {
					const activeTab = EXPLAIN_TABS[tabIdx];
					const innerWidth = Math.max(20, width - 4);
					const tabStrip = EXPLAIN_TABS.map((t, i) => {
						const label = `${t.key}:${t.label}`;
						return i === tabIdx
							? thm.bg("selectedBg", thm.bold(thm.fg("accent", ` ${label} `)))
							: thm.fg("dim", ` ${label} `);
					}).join(thm.fg("borderMuted", "│"));

					if (activeTab.id === "worklog") {
						syncCachesIfNeeded();
						const viewportRows = getViewportRows();
						const allRows = buildWorklogRows(width);
						const maxScroll = Math.max(0, allRows.length - viewportRows);
						lastMaxScroll = maxScroll;
						if (followLatest) {
							scrollTop = maxScroll;
						} else {
							scrollTop = Math.max(0, Math.min(scrollTop, maxScroll));
						}
						const visible = allRows.slice(scrollTop, scrollTop + viewportRows);
						const fromRow = allRows.length === 0 ? 0 : scrollTop + 1;
						const toRow = Math.min(allRows.length, scrollTop + visible.length);
						const scopeLabel = scope === "session" ? "SESSION" : scope === "recent" ? "RECENT" : "DAILY";
						const filterPart =
							scope === "daily" ? "" : `/${filter === "all" ? "ALL" : filter === "learn" ? "LEARN" : "PHASES"}`;
						const tailTag = followLatest ? " · LIVE" : "";
						const diskLabel = `${formatBytesCompact(diskStats.totalBytes)}`;

						const headerPlain = `┌─ PORKIPI LLM X-RAY // WORKLOG [${scopeLabel}${filterPart}${tailTag}] (${fromRow}-${toRow}/${allRows.length} · ${diskLabel}) `;
						const dashFill = Math.max(1, width - visibleWidth(headerPlain) - 1);
						const topRule = thm.fg("borderAccent", `${headerPlain}${"─".repeat(dashFill)}┐`);
						const lines: string[] = [
							truncateToWidth(topRule, width, "┐"),
							`${thm.fg("border", "│")} ${truncateToWidth(tabStrip, Math.max(10, width - 2), "…")}`,
							thm.fg("borderMuted", `├${"─".repeat(Math.max(1, width - 2))}┤`),
						];

						const innerW = Math.max(16, width - 2);
						for (const row of visible) {
							lines.push(`${thm.fg("border", "│")} ${truncateToWidth(row, innerW, "…")}`);
						}
						if (exportBanner) {
							lines.push(
								`${thm.fg("border", "│")} ${truncateToWidth(thm.fg("accent", exportBanner), innerW, "…")}`,
							);
						}

						const footer =
							thm.fg("border", "└─ ") +
							thm.fg(
								"dim",
								"←/→ 1-9 tabs · ↑/↓ scroll · G latest · s scope (Session/Recent/Daily) · f filter · e export · Esc/q close",
							);
						lines.push(truncateToWidth(footer, width, "…"));
						return lines;
					}

					const view = buildExplainTabContent(activeTab.id, getLiveSnapshot(), buildCompactExplainInfo());
					const headerPlain = `┌─ PORKIPI LLM X-RAY // ${view.title} `;
					const dashFill = Math.max(1, width - visibleWidth(headerPlain) - 1);
					const topRule = thm.fg("borderAccent", `${headerPlain}${"─".repeat(dashFill)}┐`);

					const lines: string[] = [
						truncateToWidth(topRule, width, "┐"),
						`${thm.fg("border", "│")} ${truncateToWidth(tabStrip, Math.max(10, width - 2), "…")}`,
						thm.fg("borderMuted", `├${"─".repeat(Math.max(1, width - 2))}┤`),
					];

					for (const rawLine of view.lines) {
						if (!rawLine) {
							lines.push(thm.fg("border", "│"));
							continue;
						}
						const styled =
							rawLine.startsWith("  ") || rawLine.startsWith("   ")
								? thm.fg("muted", rawLine)
								: rawLine.endsWith("?") ||
										rawLine.endsWith(":") ||
										rawLine.startsWith("1.") ||
										rawLine.startsWith("2.")
									? thm.bold(thm.fg("mdLink", rawLine))
									: thm.fg("text", rawLine);
						lines.push(`${thm.fg("border", "│")} ${truncateToWidth(styled, innerWidth + 2, "…")}`);
					}

					const footer =
						thm.fg("border", "└─ ") +
						thm.fg("dim", "←/→ or Tab or 1-9 switch topic (1: Worklog · 8: Compact · 9: Math) · Esc/q close");
					lines.push(truncateToWidth(footer, width, "…"));
					return lines;
				},
				invalidate() {},
			};
			return comp;
		});
	};

	const explainCompletions = (prefix: string): AutocompleteItem[] | null => {
		const q = prefix.trim().toLowerCase();
		const items: AutocompleteItem[] = EXPLAIN_TABS.map((t) => ({
			value: t.id,
			label: t.id,
			description: t.shortDesc,
		}));
		const filtered = q
			? items.filter((i) => i.value.includes(q) || (i.description?.toLowerCase().includes(q) ?? false))
			: items;
		return filtered.length > 0 ? filtered : null;
	};

	pi.registerCommand("explain", {
		description: "Open interactive LLM X-Ray (1:Worklog, 2:Turn, 3:KV, 4:Speed, 5:DFlash, 8:Compact, 9:Math)",
		getArgumentCompletions: explainCompletions,
		handler: (args, ctx) => openExplainOverlay(args, ctx),
	});
	pi.registerCommand("xray", {
		description: "Alias for /explain (interactive LLM X-Ray & timestamped worklog)",
		getArgumentCompletions: explainCompletions,
		handler: (args, ctx) => openExplainOverlay(args, ctx),
	});
	pi.registerCommand("learn", {
		description: "Alias for /explain (learn how LLMs work from your live GPU metrics)",
		getArgumentCompletions: explainCompletions,
		handler: (args, ctx) => openExplainOverlay(args, ctx),
	});

	const worklogCompletions = (prefix: string): AutocompleteItem[] | null => {
		const candidates: AutocompleteItem[] = [
			{ value: "all", label: "all", description: "This session's timestamped phases, turns, tools & lessons" },
			{ value: "recent", label: "recent", description: "Cross-session persisted worklog history" },
			{ value: "daily", label: "daily", description: "Long-term daily rollup summary (turns, tok/s, DFlash, KV %)" },
			{ value: "learn", label: "learn", description: "Only educational insights & completed turn metrics" },
			{ value: "phases", label: "phases", description: "Only GPU phases, tools, model & effort events" },
			{ value: "export", label: "export", description: "Export current worklog to Markdown file" },
			{ value: "clear", label: "clear", description: "Clear in-memory view (persisted history kept safe)" },
		];
		const q = prefix.trim().toLowerCase();
		const filtered = q ? candidates.filter((c) => c.value.includes(q)) : candidates;
		return filtered.length > 0 ? filtered : null;
	};

	pi.registerCommand("worklog", {
		description: "Open /explain directly on the persistent timestamped Worklog tab (Session / Recent / Daily)",
		getArgumentCompletions: worklogCompletions,
		handler: (args, ctx) => openExplainOverlay(args, ctx, { defaultTab: "worklog" }),
	});
	pi.registerCommand("timeline", {
		description: "Alias for /worklog (opens /explain on the persistent timestamped Worklog tab)",
		getArgumentCompletions: worklogCompletions,
		handler: (args, ctx) => openExplainOverlay(args, ctx, { defaultTab: "worklog" }),
	});

	const getCleanBaseSystemPrompt = (ctx: ExtensionContext): string =>
		baseSystemPromptSnapshot ?? stripAppendedSystemInstructions(ctx.getSystemPrompt() ?? "");

	const getEffectiveSystemPrompt = (ctx: ExtensionContext): string =>
		applySystemPromptOverride(getCleanBaseSystemPrompt(ctx), systemPromptOverride);

	const getSystemPromptStatusLabel = (): string => {
		if (!systemPromptOverride) return "DEFAULT";
		const scopeTag = systemPromptPersisted ? "SAVED" : "SESSION";
		return systemPromptOverride.mode === "append" ? `CUSTOM · APPEND · ${scopeTag}` : `CUSTOM · ${scopeTag}`;
	};

	const commitSystemPromptOverride = (
		ctx: ExtensionCommandContext,
		next: SystemPromptOverride | undefined,
		opts?: { persist?: boolean; notify?: boolean },
	): string => {
		cancelBgStageTimer(ctx, "config_change");
		const base = getCleanBaseSystemPrompt(ctx);
		const normalized = next ? normalizeSystemPromptOverride(next) : undefined;
		if (!normalized || (normalized.mode === "replace" && normalized.text === base)) {
			systemPromptOverride = undefined;
			systemPromptPersisted = false;
			clearSavedSystemPromptOverride();
			const msg = "Restored built-in default system prompt — next turn re-prefills once, then KV cache hits resume.";
			recordWorklog("SESSION", `[SYSTEM] ${msg}`);
			if (opts?.notify !== false) ctx.ui.notify(msg, "info");
			return msg;
		}
		systemPromptOverride = normalized;
		const shouldPersist = opts?.persist ?? systemPromptPersisted;
		if (shouldPersist) {
			systemPromptPersisted = saveSystemPromptOverride(normalized);
		} else {
			systemPromptPersisted = false;
		}
		const effective = applySystemPromptOverride(base, normalized);
		const tok = formatTokens(estimateTextTokens(effective));
		const scope = systemPromptPersisted ? "saved default" : "this session";
		const msg = `System prompt updated (${normalized.mode} · ${scope} · ~${tok} tok) — next turn re-prefills once, then KV cache hits resume.`;
		recordWorklog("SESSION", `[SYSTEM] ${msg}`);
		if (opts?.notify !== false) ctx.ui.notify(msg, "info");
		return msg;
	};

	const syncSavedSystemPromptFromDisk = (): boolean => {
		const fromDisk = loadSavedSystemPromptOverride();
		if (!fromDisk) {
			if (systemPromptPersisted) {
				systemPromptOverride = undefined;
				systemPromptPersisted = false;
				return true;
			}
			return false;
		}
		const changed =
			!systemPromptOverride ||
			systemPromptOverride.mode !== fromDisk.mode ||
			systemPromptOverride.text !== fromDisk.text;
		systemPromptOverride = fromDisk;
		systemPromptPersisted = true;
		return changed;
	};

	const resolveExternalEditorCommand = (): string =>
		process.env.VISUAL || process.env.EDITOR || (process.platform === "win32" ? "notepad" : "nano");

	type SystemEditorResult =
		| { kind: "cancel"; error?: string }
		| { kind: "save"; text: string }
		| { kind: "session"; text: string };

	const openSystemPromptEditor = async (
		ctx: ExtensionCommandContext,
		mode: "replace" | "append",
		options?: { launchExternalImmediately?: boolean },
	): Promise<string | undefined> => {
		if (!ctx.hasUI) {
			ctx.ui.notify(
				"Use /system set <prompt>, /system append <text>, /system reset, or edit ~/.pi/agent/porkipi-system-prompt.md directly.",
				"warning",
			);
			return undefined;
		}

		// Pick up any direct edits made externally to ~/.pi/agent/porkipi-system-prompt.md when synced.
		if (systemPromptPersisted || !systemPromptOverride) {
			syncSavedSystemPromptFromDisk();
		}

		const initialText =
			mode === "append"
				? systemPromptOverride?.mode === "append"
					? systemPromptOverride.text
					: ""
				: getEffectiveSystemPrompt(ctx);
		const editorCmd = resolveExternalEditorCommand();

		const result = await ctx.ui.custom<SystemEditorResult>((tui, thm, kb, done) => {
			const editorTheme: EditorTheme = {
				borderColor: (s: string) => thm.fg("borderAccent", s),
				selectList: {
					selectedPrefix: (t: string) => thm.fg("accent", t),
					selectedText: (t: string) => thm.fg("accent", t),
					description: (t: string) => thm.fg("muted", t),
					scrollInfo: (t: string) => thm.fg("dim", t),
					noMatch: (t: string) => thm.fg("warning", t),
				},
			};

			const editor = new Editor(tui, editorTheme, {
				paddingX: 1,
				enterInsertsNewline: true,
				maxVisibleLines: (rows) => Math.max(10, Math.min(26, rows - 9)),
			});
			editor.disableSubmit = true;
			editor.setText(initialText);

			let focused = false;
			let showTools = false;
			let confirmDiscard = false;
			let externalEditorOpen = false;
			let statusBanner: string | undefined;

			editor.onChange = () => {
				if (confirmDiscard) {
					confirmDiscard = false;
					statusBanner = undefined;
				}
			};

			const launchExternalEditor = async (saveOnSuccess: boolean) => {
				if (externalEditorOpen) return;
				externalEditorOpen = true;
				let pendingDone: SystemEditorResult | undefined;
				try {
					stopForExternalEditor(tui);
					const extResult = await editInExternalEditor({
						command: editorCmd,
						content: editor.getExpandedText(),
					});
					if (extResult.status === "complete") {
						editor.setText(extResult.content);
						confirmDiscard = false;
						if (saveOnSuccess) {
							pendingDone = { kind: "save", text: extResult.content };
						} else {
							statusBanner = `Loaded edits from ${editorCmd} — Ctrl+S save default · Alt+Enter session only`;
						}
					} else if (saveOnSuccess) {
						pendingDone = { kind: "cancel", error: extResult.message };
					} else {
						statusBanner = extResult.message;
					}
				} finally {
					externalEditorOpen = false;
					tui.start();
					tui.requestRender(true);
				}
				if (pendingDone) {
					done(pendingDone);
				}
			};

			if (options?.launchExternalImmediately) {
				queueMicrotask(() => {
					void launchExternalEditor(true);
				});
			}

			const comp: Component & Focusable & { handleInput(data: string): void } = {
				get focused(): boolean {
					return focused;
				},
				set focused(value: boolean) {
					focused = value;
					editor.focused = value;
				},
				handleInput(data: string) {
					if (externalEditorOpen) return;

					if (kb.matches(data, "app.system.save")) {
						done({ kind: "save", text: editor.getExpandedText() });
						return;
					}
					if (kb.matches(data, "app.system.applySession")) {
						done({ kind: "session", text: editor.getExpandedText() });
						return;
					}
					if (kb.matches(data, "app.editor.external")) {
						void launchExternalEditor(false);
						return;
					}
					if (kb.matches(data, "app.system.reset")) {
						const defaultText = mode === "append" ? "" : getCleanBaseSystemPrompt(ctx);
						editor.setText(defaultText);
						confirmDiscard = false;
						statusBanner =
							mode === "append"
								? "Cleared appended instructions — Ctrl+S to apply & save, or Ctrl+- to undo"
								: "Loaded built-in default — Ctrl+S to restore & save, or Ctrl+- to undo";
						tui.requestRender();
						return;
					}
					if (kb.matches(data, "app.tools.expand")) {
						showTools = !showTools;
						tui.requestRender();
						return;
					}
					if (kb.matches(data, "tui.select.cancel")) {
						const dirty = editor.getExpandedText() !== initialText;
						if (!dirty || confirmDiscard) {
							done({ kind: "cancel" });
							return;
						}
						confirmDiscard = true;
						statusBanner = "Unsaved edits — Ctrl+S save default · Alt+Enter session only · Esc again to discard";
						tui.requestRender();
						return;
					}

					editor.handleInput(data);
				},
				render(width: number): string[] {
					const draft = editor.getExpandedText();
					const dirty = draft !== initialText;
					const effectiveDraft =
						mode === "append"
							? draft.trim()
								? applySystemPromptOverride(getCleanBaseSystemPrompt(ctx), { mode: "append", text: draft })
								: getCleanBaseSystemPrompt(ctx)
							: draft;
					const charCount = draft.length;
					const lineCount = draft ? draft.replace(/\r\n?/g, "\n").split("\n").length : 0;
					const estTokens = effectiveDraft ? estimateTextTokens(effectiveDraft) : 0;
					const ctxWindow = ctx.getContextUsage()?.contextWindow ?? ctx.model?.contextWindow ?? 0;
					const ctxSharePct = ctxWindow > 0 ? (estTokens / ctxWindow) * 100 : undefined;
					const activeTools = pi.getActiveTools();
					const profile = detectModelProfile(ctx.model, {
						targetWeightBytes: telemetry.lastTurn?.targetWeightBytes,
						dflashWeightBytes: telemetry.lastTurn?.dflashWeightBytes,
						kvCacheFormat: telemetry.lastTurn?.kvCacheFormat,
					});
					const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "no-model";

					const modeTag = mode === "append" ? "APPEND" : getSystemPromptStatusLabel();
					const dirtyTag = dirty ? " · *UNSAVED" : "";
					const pctNote = ctxSharePct !== undefined ? ` · ${ctxSharePct.toFixed(1)}% ctx` : "";
					const headerPlain = `┌─ PORKIPI SYSTEM PROMPT [${modeTag}${dirtyTag}] // ~${formatTokens(estTokens)} tok (${charCount.toLocaleString()}c · ${lineCount}L${pctNote}) `;
					const dashFill = Math.max(1, width - visibleWidth(headerPlain) - 1);
					const topRule = thm.fg("borderAccent", `${headerPlain}${"─".repeat(dashFill)}┐`);

					const tierTone =
						profile.tier === "optimized" ? "accent" : profile.tier === "supported" ? "mdLink" : "muted";
					const promptPath = getPorkiPiSystemPromptPath().replace(homedir(), "~");
					const metaLine =
						thm.fg("muted", "Model: ") +
						thm.fg("text", modelLabel) +
						thm.fg("borderMuted", " (") +
						thm.fg(tierTone, profile.tier) +
						thm.fg("borderMuted", ") · ") +
						thm.fg("dim", `${activeTools.length} tools · ${promptPath}`);

					const innerWidth = Math.max(24, width - 4);
					const lines: string[] = [
						truncateToWidth(topRule, width, "┐"),
						`${thm.fg("border", "│")} ${truncateToWidth(metaLine, innerWidth + 2, "…")}`,
					];

					if (showTools) {
						const toolsText = activeTools.length > 0 ? activeTools.join(", ") : "(none)";
						lines.push(
							`${thm.fg("border", "│")} ${truncateToWidth(thm.fg("mdLink", "Tools: ") + thm.fg("dim", toolsText), innerWidth + 2, "…")}`,
						);
					}

					lines.push(...editor.render(width));

					if (statusBanner) {
						const tone = confirmDiscard ? "warning" : "accent";
						lines.push(
							`${thm.fg("border", "│")} ${truncateToWidth(thm.fg(tone, statusBanner), innerWidth + 2, "…")}`,
						);
					}

					const footer =
						thm.fg("border", "└─ ") +
						thm.fg(
							"dim",
							`Enter newline · Ctrl+S save default · Alt+Enter session · Ctrl+G ${editorCmd} · Ctrl+R default · Ctrl+O tools · Esc close`,
						);
					lines.push(truncateToWidth(footer, width, "…"));
					return lines;
				},
				invalidate() {
					editor.invalidate();
				},
			};
			return comp;
		});

		if (result.kind === "cancel") {
			if (result.error) ctx.ui.notify(result.error, "warning");
			return undefined;
		}

		const persist = result.kind === "save";
		if (!result.text.trim()) {
			return commitSystemPromptOverride(ctx, undefined);
		}
		return commitSystemPromptOverride(ctx, { mode, text: result.text }, { persist });
	};

	const editFullSystemPrompt = (ctx: ExtensionCommandContext): Promise<string | undefined> =>
		openSystemPromptEditor(ctx, "replace");

	const editAppendSystemPrompt = async (
		ctx: ExtensionCommandContext,
		inlineText?: string,
	): Promise<string | undefined> => {
		const existingAppend = systemPromptOverride?.mode === "append" ? systemPromptOverride.text : "";
		if (inlineText !== undefined && inlineText.trim().length > 0) {
			const combined = existingAppend ? `${existingAppend.trimEnd()}\n${inlineText.trim()}` : inlineText.trim();
			return commitSystemPromptOverride(ctx, { mode: "append", text: combined });
		}
		return openSystemPromptEditor(ctx, "append");
	};

	const systemCompletions = (prefix: string): AutocompleteItem[] | null => {
		const candidates: AutocompleteItem[] = [
			{ value: "edit", label: "edit", description: "Open live multi-line editor for the active system prompt" },
			{
				value: "external",
				label: "external",
				description: "Edit the active system prompt in $VISUAL / $EDITOR and save on exit",
			},
			{
				value: "append",
				label: "append",
				description: "Append or edit custom instructions on top of built-in prompt",
			},
			{ value: "set", label: "set", description: "Replace the full system prompt inline (/system set <prompt>)" },
			{
				value: "save",
				label: "save",
				description: "Persist current custom system prompt to ~/.pi/agent/porkipi-system-prompt.md",
			},
			{
				value: "reload",
				label: "reload",
				description: "Reload saved system prompt from ~/.pi/agent/porkipi-system-prompt.md",
			},
			{ value: "path", label: "path", description: "Show the editable system prompt Markdown file path" },
			{ value: "reset", label: "reset", description: "Restore the built-in default system prompt" },
		];
		const q = prefix.trim().toLowerCase();
		const filtered = q ? candidates.filter((c) => c.value.includes(q)) : candidates;
		return filtered.length > 0 ? filtered : null;
	};

	const openSystemPromptOverlay = async (args: string, ctx: ExtensionCommandContext) => {
		activeCtx = ctx;
		const trimmedArgs = args.trim();
		const spaceIdx = trimmedArgs.search(/\s/);
		const sub = (spaceIdx === -1 ? trimmedArgs : trimmedArgs.slice(0, spaceIdx)).toLowerCase();
		const rest = spaceIdx === -1 ? "" : trimmedArgs.slice(spaceIdx).trim();

		if (sub === "edit") {
			await editFullSystemPrompt(ctx);
			return;
		}
		if (sub === "external" || sub === "ext") {
			await openSystemPromptEditor(ctx, "replace", { launchExternalImmediately: true });
			return;
		}
		if (sub === "append") {
			await editAppendSystemPrompt(ctx, rest || undefined);
			return;
		}
		if (sub === "set") {
			if (!rest) {
				ctx.ui.notify("Usage: /system set <full system prompt>", "warning");
				return;
			}
			commitSystemPromptOverride(ctx, { mode: "replace", text: rest });
			return;
		}
		if (sub === "reset") {
			commitSystemPromptOverride(ctx, undefined);
			return;
		}
		if (sub === "path" || sub === "file") {
			ctx.ui.notify(`System prompt file: ${getPorkiPiSystemPromptPath()}`, "info");
			return;
		}
		if (sub === "reload") {
			const before = systemPromptOverride;
			const changed = syncSavedSystemPromptFromDisk();
			if (changed) {
				cancelBgStageTimer(ctx, "config_change");
			}
			if (!systemPromptOverride) {
				ctx.ui.notify(
					before
						? "No saved system prompt file found — restored built-in default."
						: `No saved file at ${getPorkiPiSystemPromptPath()} (using built-in default).`,
					"info",
				);
				return;
			}
			const tok = formatTokens(estimateTextTokens(getEffectiveSystemPrompt(ctx)));
			ctx.ui.notify(
				changed
					? `Reloaded saved system prompt (${systemPromptOverride.mode} · ~${tok} tok) from ${getPorkiPiSystemPromptPath()}.`
					: `Saved system prompt already up to date (${systemPromptOverride.mode} · ~${tok} tok).`,
				"info",
			);
			return;
		}
		if (sub === "save") {
			if (!systemPromptOverride) {
				ctx.ui.notify("Using default system prompt — run /system or /system append first.", "info");
				return;
			}
			const saved = saveSystemPromptOverride(systemPromptOverride);
			systemPromptPersisted = saved;
			ctx.ui.notify(
				saved
					? `Saved custom system prompt to ${getPorkiPiSystemPromptPath()} (loads automatically in future sessions).`
					: "Failed to save custom system prompt to disk.",
				saved ? "info" : "warning",
			);
			return;
		}

		if (!ctx.hasUI) {
			const sysPrompt = getEffectiveSystemPrompt(ctx);
			const charCount = sysPrompt.length;
			const lineCount = sysPrompt ? sysPrompt.replace(/\r\n?/g, "\n").split("\n").length : 0;
			const estTokens = sysPrompt ? estimateTextTokens(sysPrompt) : 0;
			const activeTools = pi.getActiveTools();
			const profile = detectModelProfile(ctx.model, {
				targetWeightBytes: telemetry.lastTurn?.targetWeightBytes,
				dflashWeightBytes: telemetry.lastTurn?.dflashWeightBytes,
				kvCacheFormat: telemetry.lastTurn?.kvCacheFormat,
			});
			const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "no-model";
			const header = `SYSTEM PROMPT [${getSystemPromptStatusLabel()}] // ${modelLabel} (${profile.tier}) · ~${formatTokens(estTokens)} tok (${charCount.toLocaleString()} chars, ${lineCount} lines) · ${activeTools.length} active tools`;
			ctx.ui.notify(`${header}\n\n${sysPrompt || "(System prompt is empty)"}`, "info");
			return;
		}

		await openSystemPromptEditor(ctx, "replace");
	};

	pi.registerCommand("system", {
		description: "View, edit, append, save, or reset the active system prompt",
		getArgumentCompletions: systemCompletions,
		handler: (args, ctx) => openSystemPromptOverlay(args, ctx),
	});
	pi.registerCommand("sysprompt", {
		description: "Alias for /system (view or edit active system prompt)",
		getArgumentCompletions: systemCompletions,
		handler: (args, ctx) => openSystemPromptOverlay(args, ctx),
	});

	pi.registerCommand("prune", {
		description: "Inspect context token weight per turn and rewind cleanly before heavy bloat",
		handler: async (_args, ctx: ExtensionCommandContext) => {
			if (!ctx.hasUI) {
				ctx.ui.notify("/prune requires interactive UI mode.", "warning");
				return;
			}
			const branch = ctx.sessionManager.getBranch();
			const items: BranchWeightItem[] = [];
			let totalEstimated = 0;
			for (let i = 0; i < branch.length; i++) {
				const entry = branch[i];
				const extracted = extractEntryText(entry);
				if (!extracted) continue;
				const tokens = estimateTextTokens(extracted.text);
				totalEstimated += tokens;
				const preview = extracted.text.replace(/\s+/g, " ").trim().slice(0, 72) || "(empty)";
				items.push({
					entryId: entry.id,
					parentId: entry.parentId ?? null,
					roleLabel: extracted.roleLabel,
					preview,
					tokens,
					order: i + 1,
				});
			}

			if (items.length === 0) {
				ctx.ui.notify("Session branch has no messages yet.", "info");
				return;
			}

			const selected = await ctx.ui.custom<BranchWeightItem | undefined>((tui, thm, _kb, done) => {
				let sortByWeight = true;
				let cursor = 0;
				const maxTokens = Math.max(1, ...items.map((x) => x.tokens));

				const getVisibleItems = () => (sortByWeight ? [...items].sort((a, b) => b.tokens - a.tokens) : [...items]);

				const comp: Component & { handleInput(data: string): void } = {
					handleInput(data: string) {
						const list = getVisibleItems();
						if (matchesKey(data, "escape") || matchesKey(data, "ctrl+c") || data === "q") {
							done(undefined);
							return;
						}
						if (matchesKey(data, "up") || data === "k") {
							cursor = Math.max(0, cursor - 1);
							tui.requestRender();
							return;
						}
						if (matchesKey(data, "down") || data === "j") {
							cursor = Math.min(list.length - 1, cursor + 1);
							tui.requestRender();
							return;
						}
						if (data === "s" || data === "S") {
							sortByWeight = !sortByWeight;
							cursor = 0;
							tui.requestRender();
							return;
						}
						if (matchesKey(data, "enter")) {
							done(list[cursor]);
							return;
						}
					},
					render(width: number): string[] {
						const list = getVisibleItems();
						const maxRows = Math.min(12, list.length);
						const start = Math.max(0, Math.min(cursor - Math.floor(maxRows / 2), list.length - maxRows));
						const slice = list.slice(start, start + maxRows);

						const rowWidth = Math.max(10, width - 2);
						const titlePlain = `┌─ PORKIPI CONTEXT WEIGHT INSPECTOR (~${formatTokens(totalEstimated)} tok · ${sortByWeight ? "heaviest first" : "chronological"}) `;
						const dashFill = Math.max(1, width - visibleWidth(titlePlain) - 1);
						const topRule = thm.fg("borderAccent", `${titlePlain}${"─".repeat(dashFill)}┐`);
						const lines: string[] = [truncateToWidth(topRule, width, "┐")];

						for (let idx = 0; idx < slice.length; idx++) {
							const item = slice[idx];
							const isSel = start + idx === cursor;
							const ratio = item.tokens / maxTokens;
							const bar = renderContextBar(ratio, 8);
							const barTone = item.tokens > 8000 ? "error" : item.tokens > 3000 ? "warning" : "accent";
							const rolePadded = item.roleLabel.slice(0, 11).padEnd(11, " ");
							const tokPadded = `${formatTokens(item.tokens)}`.padStart(6, " ");
							const prefix = isSel ? thm.bold(thm.fg("accent", "▸ ")) : "  ";
							const rowText =
								prefix +
								thm.fg(barTone, bar) +
								" " +
								thm.bold(thm.fg(barTone, tokPadded)) +
								" " +
								thm.fg("mdLink", rolePadded) +
								" " +
								thm.fg(isSel ? "text" : "muted", `#${item.order} ${item.preview}`);
							const truncatedRow = truncateToWidth(rowText, rowWidth, "…");
							const padSpaces = isSel ? " ".repeat(Math.max(0, rowWidth - visibleWidth(truncatedRow))) : "";
							const line = isSel ? thm.bg("selectedBg", `${truncatedRow}${padSpaces}`) : truncatedRow;
							lines.push(`${thm.fg("border", "│")} ${line}`);
						}

						const footer =
							thm.fg("border", "└─ ") +
							thm.fg("dim", "↑/↓ select · s toggle sort · Enter rewind/branch BEFORE entry · Esc close");
						lines.push(truncateToWidth(footer, width, "…"));
						return lines;
					},
					invalidate() {},
				};
				return comp;
			});

			if (!selected) return;
			if (!selected.parentId) {
				ctx.ui.notify("Cannot rewind before the very first entry — use /new for a fresh session.", "warning");
				return;
			}
			const result = await ctx.navigateTree(selected.parentId);
			if (result.cancelled) {
				ctx.ui.notify("Rewind cancelled.", "info");
			} else {
				ctx.ui.notify(
					`Branched cleanly before #${selected.order} (${selected.roleLabel}, ~${formatTokens(selected.tokens)} tok reclaimed).`,
					"info",
				);
			}
		},
	});

	pi.registerCommand("goal", {
		description: "Start, inspect, resume, pause, or stop long-running autonomous Goal Mode loops",
		getArgumentCompletions(prefix: string): AutocompleteItem[] | null {
			const candidates: AutocompleteItem[] = [
				{
					value: "status",
					label: "status",
					description: "Show current goal checkpoint, cycle, budget & subprocesses",
				},
				{
					value: "resume",
					label: "resume",
					description: "Resume paused/saved goal checkpoint and re-attach subprocesses",
				},
				{ value: "pause", label: "pause", description: "Pause auto-continuation while keeping checkpoint on disk" },
				{
					value: "stop",
					label: "stop",
					description: "Explicitly cancel active goal and restore normal retry policy",
				},
				{ value: "complete", label: "complete", description: "Mark active goal complete" },
				{ value: "history", label: "history", description: "List recent saved goal checkpoints" },
				{
					value: "--budget 4h ",
					label: "--budget 4h <objective>",
					description: "Start a goal loop with a 4-hour budget",
				},
			];
			const q = prefix.trim().toLowerCase();
			const filtered = q ? candidates.filter((c) => c.value.toLowerCase().includes(q)) : candidates;
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx: ExtensionCommandContext) => {
			activeCtx = ctx;
			const trimmed = args.trim();
			const parts = trimmed.split(/\s+/).filter(Boolean);
			const sub = parts[0]?.toLowerCase() ?? "";

			const loadCurrentGoal = (): GoalCheckpoint | undefined =>
				activeGoal ?? (ctx.cwd ? getGoalStore().load(ctx.cwd) : undefined);

			if (!trimmed || sub === "status") {
				const g = loadCurrentGoal();
				if (!g) {
					ctx.ui.notify(
						"No active goal checkpoint for this workspace. Start one with: /goal [--budget 4h] <objective>",
						"info",
					);
					return;
				}
				const probe = probeGoalSubprocesses(g.pendingSubprocesses, { baseDir: g.cwd });
				g.pendingSubprocesses = probe.updated;
				if (activeGoal?.id === g.id) saveGoalCheckpoint(ctx);
				const elapsed = formatGoalDuration(getGoalElapsedMs(g));
				const budget = g.budgetMs > 0 ? formatGoalDuration(g.budgetMs) : "unlimited";
				const lines = [
					`GOAL ${g.id} [${g.status.toUpperCase()}]`,
					`Objective: ${g.objective}`,
					`Cycle: ${g.cycle}${g.maxCycles > 0 ? `/${g.maxCycles}` : ""} · Active elapsed: ${elapsed} / ${budget} · Transient resets survived: ${g.transientErrorCount}`,
					`Checkpoint: ${getGoalStore().getPath(g.cwd)}`,
				];
				if (g.verifyCommand) lines.push(`Verify command: ${g.verifyCommand}`);
				if (g.lastVerifiedArtifact) lines.push(`Last artifact: ${g.lastVerifiedArtifact}`);
				if (g.lastProgressSummary) lines.push(`Last note: ${g.lastProgressSummary}`);
				if (g.lastError) lines.push(`Last error: ${g.lastError}`);
				if (probe.summaryLines.length > 0) {
					lines.push("Tracked subprocesses:", ...probe.summaryLines);
				}
				ctx.ui.notify(lines.join("\n"), "info");
				return;
			}

			if (sub === "history") {
				const recent = getGoalStore().listRecent(8);
				if (recent.length === 0) {
					ctx.ui.notify("No saved goal checkpoints found.", "info");
					return;
				}
				const lines = recent.map(
					(g) =>
						`${g.id} [${g.status}] cycle=${g.cycle} resets=${g.transientErrorCount} (${g.cwd}) - ${g.objective.slice(0, 72)}`,
				);
				ctx.ui.notify(`Recent Goal Checkpoints:\n${lines.join("\n")}`, "info");
				return;
			}

			const sid = currentSessionId || ctx.sessionManager.getSessionId();

			if (sub === "pause") {
				const g = loadCurrentGoal();
				if (!g || g.status !== "active") {
					ctx.ui.notify("No active goal to pause.", "info");
					return;
				}
				if (isGoalOwnedByAnotherLiveProcess(g, sid)) {
					ctx.ui.notify(
						`Goal ${g.id} is actively owned by another live PorkiPi process (pid ${g.ownerPid}). Pause it in that terminal.`,
						"warning",
					);
					return;
				}
				stopGoalTimers();
				activeGoal = g;
				pauseGoalClock(activeGoal, Date.now());
				activeGoal.status = "paused";
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				mountGoalWidget(ctx);
				recordWorklog("GOAL", `Paused goal ${activeGoal.id} at cycle ${activeGoal.cycle}`);
				ctx.ui.notify(
					`Paused goal ${activeGoal.id} at cycle ${activeGoal.cycle}. Run /goal resume to continue.`,
					"info",
				);
				return;
			}

			if (sub === "stop" || sub === "cancel") {
				const g = loadCurrentGoal();
				if (!g) {
					ctx.ui.notify("No goal checkpoint to stop.", "info");
					return;
				}
				if (isGoalOwnedByAnotherLiveProcess(g, sid)) {
					ctx.ui.notify(
						`Goal ${g.id} is actively owned by another live PorkiPi process (pid ${g.ownerPid}). Stop it in that terminal.`,
						"warning",
					);
					return;
				}
				stopGoalTimers();
				goalActiveToolRefs.clear();
				goalPausedForManualCompact = false;
				goalDeferredPromptAfterCompact = undefined;
				goalInterruptedWaitByUser = false;
				const now = Date.now();
				const probe = probeGoalSubprocesses(g.pendingSubprocesses, { nowMs: now, baseDir: g.cwd });
				g.pendingSubprocesses = probe.updated;
				activeGoal = g;
				pauseGoalClock(activeGoal, now);
				activeGoal.status = "cancelled";
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				clearGoalWidget(ctx);
				const runningPids = probe.active.map((p) => p.pid).filter((p): p is number => p !== undefined);
				const pidWarning =
					runningPids.length > 0
						? ` Note: detached background PID(s) still running on host: ${runningPids.join(", ")}.`
						: "";
				recordWorklog("GOAL", `Cancelled goal ${activeGoal.id} at cycle ${activeGoal.cycle}${pidWarning}`);
				ctx.ui.notify(`Stopped goal ${activeGoal.id} at cycle ${activeGoal.cycle}.${pidWarning}`, "info");
				return;
			}

			if (sub === "complete" || sub === "done") {
				const g = loadCurrentGoal();
				if (!g) {
					ctx.ui.notify("No active goal to complete.", "info");
					return;
				}
				if (isGoalOwnedByAnotherLiveProcess(g, sid)) {
					ctx.ui.notify(
						`Goal ${g.id} is actively owned by another live PorkiPi process (pid ${g.ownerPid}). Complete it in that terminal.`,
						"warning",
					);
					return;
				}
				const summary = trimmed.slice(parts[0].length).trim() || "Marked complete by user";
				stopGoalTimers();
				goalActiveToolRefs.clear();
				goalPausedForManualCompact = false;
				goalDeferredPromptAfterCompact = undefined;
				goalInterruptedWaitByUser = false;
				const now = Date.now();
				activeGoal = g;
				pauseGoalClock(activeGoal, now);
				activeGoal.status = "completed";
				activeGoal.lastProgressSummary = summary;
				appendGoalCycle(activeGoal, {
					cycle: activeGoal.cycle,
					startedAtMs: goalTurnStartedAtMs || now,
					endedAtMs: now,
					outcome: "completed",
					summary,
				});
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				clearGoalWidget(ctx);
				recordWorklog("GOAL", `Completed goal ${activeGoal.id}: ${summary}`);
				ctx.ui.notify(`Marked goal ${activeGoal.id} complete: ${summary}`, "info");
				return;
			}

			if (sub === "resume") {
				const g = loadCurrentGoal();
				if (!g) {
					ctx.ui.notify("No saved goal checkpoint found for this workspace.", "warning");
					return;
				}
				let resumeRaw = trimmed.slice(parts[0].length).trim();
				let forceTakeover = false;
				if (/^--force(?:\s+|$)/i.test(resumeRaw)) {
					forceTakeover = true;
					resumeRaw = resumeRaw.replace(/^--force(?:\s+|$)/i, "").trim();
				}
				if (!forceTakeover && isGoalOwnedByAnotherLiveProcess(g, sid)) {
					ctx.ui.notify(
						`Goal ${g.id} is actively owned by another live PorkiPi process (pid ${g.ownerPid}). Pass /goal resume --force to take over.`,
						"warning",
					);
					return;
				}
				const resumeParsed = parseGoalResumeArgs(resumeRaw);
				if (resumeParsed.error) {
					ctx.ui.notify(resumeParsed.error, "warning");
					return;
				}
				stopGoalTimers();
				const now = Date.now();
				const extensions = autoExtendExhaustedGoalLimits(g, now, {
					budgetMs: resumeParsed.budgetMs,
					maxCycles: resumeParsed.maxCycles,
				});
				activeGoal = g;
				activateGoalClock(activeGoal, now);
				activeGoal.sessionId = sid;
				activeGoal.consecutiveTransientErrors = 0;
				const probe = probeGoalSubprocesses(activeGoal.pendingSubprocesses, {
					nowMs: now,
					baseDir: activeGoal.cwd,
				});
				activeGoal.pendingSubprocesses = probe.updated;
				syncGoalRetryPolicy(ctx);
				saveGoalCheckpoint(ctx);
				mountGoalWidget(ctx);
				const extSuffix = extensions.length > 0 ? ` · ${extensions.join(", ")}` : "";
				recordWorklog(
					"GOAL",
					`Resumed goal ${activeGoal.id} at cycle ${activeGoal.cycle} (${probe.active.length} running subprocesses${extSuffix})`,
				);
				const summary =
					probe.activeOrRecentSummaryLines.length > 0 ? probe.activeOrRecentSummaryLines.join("\n") : undefined;
				const prompt = resumeParsed.extraGuidance
					? buildGoalForcePushPrompt(activeGoal, resumeParsed.extraGuidance, summary)
					: buildGoalContinuePrompt(activeGoal, summary, now);
				if (autoCompactInFlight || compactionLive.active) {
					goalDeferredPromptAfterCompact = prompt;
					ctx.ui.notify(
						`Resumed goal ${activeGoal.id} at cycle ${activeGoal.cycle}${extSuffix} - will continue as soon as compaction finishes.`,
						"info",
					);
				} else {
					ctx.ui.notify(
						`Resumed goal ${activeGoal.id} at cycle ${activeGoal.cycle} (retry floor: ${GOAL_RETRY_OVERRIDE.maxRetries}x / 120s${extSuffix}).`,
						"info",
					);
					pi.sendUserMessage(prompt, ctx.isIdle() ? undefined : { deliverAs: "steer" });
				}
				return;
			}

			// Start a new goal loop
			const existing = ctx.cwd ? getGoalStore().load(ctx.cwd) : undefined;
			if (existing && isGoalOwnedByAnotherLiveProcess(existing, sid)) {
				ctx.ui.notify(
					`Another live PorkiPi process (pid ${existing.ownerPid}) is running goal ${existing.id} in this workspace. Stop or pause it before starting a new goal.`,
					"warning",
				);
				return;
			}
			const parsed = parseGoalStartArgs(trimmed);
			if (parsed.error) {
				ctx.ui.notify(parsed.error, "warning");
				return;
			}
			if (!parsed.objective) {
				ctx.ui.notify('Usage: /goal [--budget 4h] [--max-cycles 200] [--verify "cmd"] <objective>', "warning");
				return;
			}
			stopGoalTimers();
			goalActiveToolRefs.clear();
			goalPausedForManualCompact = false;
			goalDeferredPromptAfterCompact = undefined;
			goalInterruptedWaitByUser = false;
			activeGoal = createGoalCheckpoint({
				cwd: ctx.cwd,
				sessionId: sid,
				objective: parsed.objective,
				budgetMs: parsed.budgetMs,
				maxCycles: parsed.maxCycles,
				verifyCommand: parsed.verifyCommand,
			});
			syncGoalRetryPolicy(ctx);
			saveGoalCheckpoint(ctx);
			mountGoalWidget(ctx);
			const budgetLabel = parsed.budgetMs > 0 ? formatGoalDuration(parsed.budgetMs) : "unlimited";
			recordWorklog("GOAL", `Started ${activeGoal.id} (budget=${budgetLabel}): ${activeGoal.objective}`);
			const startPrompt = `[GOAL START · ${activeGoal.id} · cycle 1] Objective:\n${activeGoal.objective}\n\nBegin cycle 1 now. Work autonomously until verified complete, checkpointing artifacts with <GOAL_ARTIFACT> and signaling completion with <GOAL_COMPLETE>.`;
			if (autoCompactInFlight || compactionLive.active) {
				goalDeferredPromptAfterCompact = startPrompt;
				ctx.ui.notify(
					`Goal Mode active (${activeGoal.id} · budget ${budgetLabel}) - waiting for compaction to finish before starting cycle 1.`,
					"info",
				);
			} else {
				ctx.ui.notify(
					`Goal Mode active (${activeGoal.id} · budget ${budgetLabel} · retry floor ${GOAL_RETRY_OVERRIDE.maxRetries}x / 120s). Checkpoint: ${getGoalStore().getPath(activeGoal.cwd)}`,
					"info",
				);
				pi.sendUserMessage(startPrompt, ctx.isIdle() ? undefined : { deliverAs: "steer" });
			}
		},
	});
}
