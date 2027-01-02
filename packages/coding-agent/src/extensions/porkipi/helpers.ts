import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";

export type WatchdogMode = "warn" | "auto" | "off";

export const PORKIPI_VERSION = "0.1.9";
export const PORKIPI_GITHUB_RELEASES_API = "https://api.github.com/repos/ishtihoss/porkipi/releases/latest";

/**
 * Compare two semver tags (e.g., "v0.1.2" vs "0.1.1"). Returns true strictly when `candidate` > `current`.
 */
export function isNewerSemver(candidate: string | undefined, current: string): boolean {
	if (!candidate) return false;
	const parse = (raw: string): [number, number, number] | undefined => {
		const m = /^v?(\d+)\.(\d+)\.(\d+)/.exec(raw.trim());
		if (!m) return undefined;
		return [Number(m[1]), Number(m[2]), Number(m[3])];
	};
	const a = parse(candidate);
	const b = parse(current);
	if (!a || !b) return false;
	if (a[0] !== b[0]) return a[0] > b[0];
	if (a[1] !== b[1]) return a[1] > b[1];
	return a[2] > b[2];
}

export interface PorkiPiConfig {
	/** Enable PorkiCoder Matrix local telemetry footer. */
	hud: boolean;
	/** Enable 3-line rolling live thinking ticker above editor. */
	ticker: boolean;
	/** Show a 1-line live educational LLM micro-insight in the footer. */
	learn: boolean;
	/** Reasoning-loop and stall watchdog mode. */
	watchdog: WatchdogMode;
	/** Max chars kept inline for noisy tool results (0 = disabled). */
	trimChars: number;
	/** Auto-compact when HUD context bar reaches this % after a turn settles (0 = disabled, valid 20..95). */
	autoCompactPercent: number;
}

export const DEFAULT_PORKIPI_CONFIG: PorkiPiConfig = {
	hud: true,
	ticker: false,
	learn: true,
	watchdog: "warn",
	trimChars: 16_000,
	autoCompactPercent: 70,
};

export function normalizePorkiPiConfig(raw: unknown): PorkiPiConfig {
	if (!raw || typeof raw !== "object") return { ...DEFAULT_PORKIPI_CONFIG };
	const obj = raw as Record<string, unknown>;
	const watchdog: WatchdogMode =
		obj.watchdog === "warn" || obj.watchdog === "auto" || obj.watchdog === "off"
			? obj.watchdog
			: DEFAULT_PORKIPI_CONFIG.watchdog;
	const trimChars =
		typeof obj.trimChars === "number" && Number.isFinite(obj.trimChars) && obj.trimChars >= 0
			? Math.floor(obj.trimChars)
			: DEFAULT_PORKIPI_CONFIG.trimChars;
	const autoCompactPercent =
		obj.autoCompactPercent === 0
			? 0
			: typeof obj.autoCompactPercent === "number" &&
					Number.isFinite(obj.autoCompactPercent) &&
					obj.autoCompactPercent >= 20 &&
					obj.autoCompactPercent <= 95
				? Math.round(obj.autoCompactPercent)
				: DEFAULT_PORKIPI_CONFIG.autoCompactPercent;
	return {
		hud: typeof obj.hud === "boolean" ? obj.hud : DEFAULT_PORKIPI_CONFIG.hud,
		ticker: typeof obj.ticker === "boolean" ? obj.ticker : DEFAULT_PORKIPI_CONFIG.ticker,
		learn: typeof obj.learn === "boolean" ? obj.learn : DEFAULT_PORKIPI_CONFIG.learn,
		watchdog,
		trimChars,
		autoCompactPercent,
	};
}

export interface AutoCompactCheckInput {
	autoCompactPercent: number;
	contextPercent: number | null | undefined;
	contextTokens: number | null | undefined;
	contextWindow: number | null | undefined;
	sawCompletedAssistantTurn: boolean;
	isIdle: boolean;
	hasPendingMessages: boolean;
	inFlight: boolean;
	lastPostCompactPercent?: number;
}

/**
 * Decide whether PorkiPi should auto-compact after a turn settles.
 * Only triggers cleanly at idle boundaries after a completed non-aborted turn,
 * with +5% hysteresis if a prior compaction remained above the target percentage.
 */
export function shouldTriggerAutoCompact(input: AutoCompactCheckInput): boolean {
	if (input.autoCompactPercent <= 0) return false;
	if (!input.sawCompletedAssistantTurn || !input.isIdle || input.hasPendingMessages || input.inFlight) {
		return false;
	}
	if (input.contextWindow == null || !Number.isFinite(input.contextWindow) || input.contextWindow <= 0) {
		return false;
	}
	const pct =
		input.contextPercent != null && Number.isFinite(input.contextPercent)
			? input.contextPercent
			: input.contextTokens != null && Number.isFinite(input.contextTokens)
				? (input.contextTokens / input.contextWindow) * 100
				: null;
	if (pct === null) return false;
	const effectiveThreshold =
		input.lastPostCompactPercent !== undefined && Number.isFinite(input.lastPostCompactPercent)
			? Math.max(input.autoCompactPercent, input.lastPostCompactPercent + 5)
			: input.autoCompactPercent;
	return pct >= effectiveThreshold;
}

/**
 * Compute the idle background pre-staging percentage for a given `autoCompactPercent`.
 * At the default 70% auto-compaction threshold, idle-prompt staging begins silently at 45%
 * (aligned with the post-stage NVFP4 RAM-branch pre-warm band).
 */
export function computeBackgroundStagePercent(autoCompactPercent: number): number {
	if (!Number.isFinite(autoCompactPercent) || autoCompactPercent <= 0) return 0;
	return Math.max(15, Math.round(autoCompactPercent) - 25);
}

/**
 * Compute the upper tool-downtime band (`autoCompactPercent - 15`, i.e. 55% at 70%) where
 * local tool executions switch from the conservative 6s debounce to the fast 1.2s debounce.
 */
export function computeFastToolStagePercent(autoCompactPercent: number): number {
	if (!Number.isFinite(autoCompactPercent) || autoCompactPercent <= 0) return 0;
	return Math.max(15, Math.round(autoCompactPercent) - 15);
}

/** Minimum context tokens (~20k verbatim tail + ~16k older turns) before tool-downtime staging starts. */
export const MIN_TOOL_STAGE_CONTEXT_TOKENS = 36_000;

/**
 * Compute the earlier background pre-staging percentage used strictly during long local tool
 * executions (e.g. multi-minute `bash` runs where the remote GPU is idle).
 * At the default 70% auto-compaction threshold, rolling text checkpoints begin at 20% (>= 36k tok).
 */
export function computeToolDowntimeStagePercent(autoCompactPercent: number): number {
	if (!Number.isFinite(autoCompactPercent) || autoCompactPercent <= 0) return 0;
	return Math.max(15, Math.round(autoCompactPercent) - 50);
}

/**
 * Compute the upper tool-downtime pre-swap band where post-stage NVFP4 RAM-branch pre-warming
 * activates (`autoCompactPercent - 25`, i.e. 45% at 70%) so early 20-44% stages bank text summaries
 * without churning unified-RAM branch slots 125k tokens before swap.
 */
export function computeToolPrewarmStagePercent(autoCompactPercent: number): number {
	if (!Number.isFinite(autoCompactPercent) || autoCompactPercent <= 0) return 0;
	return Math.max(15, Math.round(autoCompactPercent) - 25);
}

export interface BackgroundStageCheckInput extends AutoCompactCheckInput {
	stageInFlight?: boolean;
	/** `"idle"` uses `autoCompactPercent - 25` (45% at 70%); `"tool"` uses `- 50` (20% at 70%, >= 36k tok) during idle GPU tool waits. */
	mode?: "idle" | "tool";
}

/**
 * Decide whether PorkiPi should silently pre-summarize older settled turns in the background
 * (e.g., between 45% and 70% while idle, or from 20% / >= 36k tok during long local tool waits)
 * so the 70% auto-compaction swaps in nearly instantly (`0ms`).
 */
export function shouldTriggerBackgroundStage(input: BackgroundStageCheckInput): boolean {
	if (input.autoCompactPercent <= 0 || input.stageInFlight) return false;
	if (!input.sawCompletedAssistantTurn || !input.isIdle || input.hasPendingMessages || input.inFlight) {
		return false;
	}
	if (input.contextWindow == null || !Number.isFinite(input.contextWindow) || input.contextWindow <= 0) {
		return false;
	}
	const pct =
		input.contextPercent != null && Number.isFinite(input.contextPercent)
			? input.contextPercent
			: input.contextTokens != null && Number.isFinite(input.contextTokens)
				? (input.contextTokens / input.contextWindow) * 100
				: null;
	if (pct === null) return false;
	const autoThreshold =
		input.lastPostCompactPercent !== undefined && Number.isFinite(input.lastPostCompactPercent)
			? Math.max(input.autoCompactPercent, input.lastPostCompactPercent + 5)
			: input.autoCompactPercent;
	if (input.mode === "tool") {
		const autoThresholdTokens = (autoThreshold / 100) * input.contextWindow;
		const effectiveTokens =
			input.contextTokens != null && Number.isFinite(input.contextTokens)
				? input.contextTokens
				: (pct / 100) * input.contextWindow;
		if (autoThresholdTokens > MIN_TOOL_STAGE_CONTEXT_TOKENS && effectiveTokens < MIN_TOOL_STAGE_CONTEXT_TOKENS) {
			return false;
		}
	}
	const baseStage =
		input.mode === "tool"
			? computeToolDowntimeStagePercent(input.autoCompactPercent)
			: computeBackgroundStagePercent(input.autoCompactPercent);
	const stageThreshold =
		input.lastPostCompactPercent !== undefined && Number.isFinite(input.lastPostCompactPercent)
			? Math.max(baseStage, input.lastPostCompactPercent + 3)
			: baseStage;
	return pct >= stageThreshold && pct < autoThreshold;
}

export type CompactionLivePhase = "preparing" | "prefill" | "thinking" | "writing" | "saving";

export interface CompactionProgressInput {
	phase: CompactionLivePhase;
	elapsedMs: number;
	tokensBefore: number;
	keepRecentTokens: number;
	thinkingChars: number;
	summaryChars: number;
	estPrefillTokPerSec?: number;
	passIndex?: number;
	totalPasses?: number;
	maxSeenPercent?: number;
}

/**
 * Compute a monotonic 0..99 progress percentage for live compaction visualization from
 * real stage transitions + prefill elapsed estimate + real streamed thinking/summary tokens.
 */
export function computeCompactionProgress(input: CompactionProgressInput): number {
	const totalPasses = Math.max(1, input.totalPasses ?? 1);
	const passIndex = Math.max(1, Math.min(totalPasses, input.passIndex ?? 1));

	let stagePct = 5;
	if (input.phase === "preparing") {
		stagePct = 6;
	} else if (input.phase === "prefill") {
		const tokensToSummarize = Math.max(1000, input.tokensBefore - input.keepRecentTokens);
		const prefillTps = Math.max(300, input.estPrefillTokPerSec ?? 1500);
		const estPrefillMs = Math.max(1500, Math.min(90_000, (tokensToSummarize / prefillTps) * 1000));
		stagePct = 8 + 30 * (1 - Math.exp(-Math.max(0, input.elapsedMs) / (estPrefillMs * 0.85)));
	} else if (input.phase === "thinking") {
		const estThinkTok = Math.max(0, input.thinkingChars / 4);
		stagePct = 40 + 25 * (1 - Math.exp(-estThinkTok / 650));
	} else if (input.phase === "writing") {
		const estSummaryTok = Math.max(0, input.summaryChars / 4);
		stagePct = 66 + 29 * (1 - Math.exp(-estSummaryTok / 850));
	} else if (input.phase === "saving") {
		stagePct = 97;
	}

	let scaled = stagePct;
	if (totalPasses > 1 && input.phase !== "saving") {
		// Split 6%..95% evenly across passes
		const passSpan = 89 / totalPasses;
		const normalizedInPass = Math.max(0, Math.min(1, (stagePct - 6) / 89));
		scaled = 6 + (passIndex - 1) * passSpan + normalizedInPass * passSpan;
	}

	const rounded = Math.max(0, Math.min(99, Math.round(scaled)));
	return Math.max(input.maxSeenPercent ?? 0, rounded);
}

const THINKING_ALIASES: Record<string, ThinkingLevel> = {
	off: "off",
	none: "off",
	min: "minimal",
	minimal: "minimal",
	low: "low",
	med: "medium",
	medium: "medium",
	high: "high",
	xhigh: "xhigh",
	max: "max",
};

/**
 * Parse a per-turn thinking effort prefix such as `@low run git status` or `@med check the tests`.
 * Returns `undefined` if the input does not begin with a recognized effort shorthand + whitespace + prompt.
 */
export function parseThinkingPrefix(input: string): { level: ThinkingLevel; text: string } | undefined {
	const match = /^\s*@([a-zA-Z]+)(?:\s+)([\s\S]+)$/.exec(input);
	if (!match) return undefined;
	const alias = match[1].toLowerCase();
	const level = THINKING_ALIASES[alias];
	if (!level) return undefined;
	const text = match[2].trim();
	if (!text || text.startsWith("/") || text.startsWith("!")) return undefined;
	return { level, text };
}

// Match ANSI CSI, OSC, and 2-byte escape sequences.
const ANSI_ESCAPE_RE = /\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])/g;

export function stripAnsiSequences(text: string): string {
	return text.replace(ANSI_ESCAPE_RE, "");
}

export interface TrimToolResultOutput {
	text: string;
	trimmed: boolean;
	originalChars: number;
	keptChars: number;
	spillPath?: string;
}

const DEFAULT_TRIM_TOOLS = new Set([
	"bash",
	"grep",
	"find",
	"ls",
	"mcp__brave_search__brave_web_search",
	"mcp__brave_search__brave_news_search",
	"brave_web_search",
	"brave_news_search",
]);

export function getEffectiveTrimLimit(toolName: string, trimChars: number): number {
	if (trimChars <= 0) return 0;
	if (toolName === "web_fetch") {
		// Respect web-fetch.ts's default 30,000-char maxChars cap while still guarding giant raw fetches.
		return Math.max(trimChars, 32_000);
	}
	if (DEFAULT_TRIM_TOOLS.has(toolName)) {
		return trimChars;
	}
	// Only trim `read` or other tools when truly enormous (2x budget) so explicit file reads stay intact.
	return trimChars * 2;
}

export function shouldTrimTool(toolName: string, textLength: number, trimChars: number): boolean {
	const limit = getEffectiveTrimLimit(toolName, trimChars);
	return limit > 0 && textLength > limit;
}

/**
 * Strip ANSI noise and, when over budget, keep a clean head+tail slice while spilling the full raw output
 * to a private 0600 file under `os.tmpdir()/porkipi-spill` so local models can inspect ranges via `read`.
 */
export function trimToolResultText(
	rawText: string,
	options: {
		toolName: string;
		toolCallId: string;
		trimChars: number;
		spillDir?: string;
	},
): TrimToolResultOutput {
	const cleaned = stripAnsiSequences(rawText);
	const originalChars = cleaned.length;
	const effectiveLimit = getEffectiveTrimLimit(options.toolName, options.trimChars);

	if (options.trimChars <= 0 || originalChars <= effectiveLimit) {
		return {
			text: cleaned,
			trimmed: cleaned !== rawText,
			originalChars,
			keptChars: originalChars,
		};
	}

	const spillDir = options.spillDir ?? join(tmpdir(), "porkipi-spill");
	let spillPath: string | undefined;
	try {
		mkdirSync(spillDir, { recursive: true, mode: 0o700 });
		const safeId = options.toolCallId.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 32) || "out";
		const nonce = randomBytes(4).toString("hex");
		spillPath = join(spillDir, `${Date.now()}-${safeId}-${nonce}.log`);
		writeFileSync(spillPath, cleaned, { encoding: "utf-8", mode: 0o600, flag: "wx" });
	} catch {
		spillPath = undefined;
	}

	const headBudget = Math.max(400, Math.floor(effectiveLimit * 0.6));
	const tailBudget = Math.max(300, effectiveLimit - headBudget);

	let head = cleaned.slice(0, headBudget);
	const lastHeadNl = head.lastIndexOf("\n");
	if (lastHeadNl > headBudget * 0.7) {
		head = head.slice(0, lastHeadNl);
	}

	let tail = cleaned.slice(originalChars - tailBudget);
	const firstTailNl = tail.indexOf("\n");
	if (firstTailNl !== -1 && firstTailNl < tailBudget * 0.3) {
		tail = tail.slice(firstTailNl + 1);
	}

	const omittedChars = Math.max(0, originalChars - head.length - tail.length);
	const spillNote = spillPath
		? `Full output saved to ${spillPath} (use read with offset/limit to inspect).`
		: "Full output could not be spilled to disk.";
	const marker = `\n\n...[porkipi trimmed ${omittedChars.toLocaleString()} chars of ${originalChars.toLocaleString()} chars from ${options.toolName} to protect PGX KV-cache/prefill. ${spillNote}]...\n\n`;
	const combined = `${head}${marker}${tail}`;

	return {
		text: combined,
		trimmed: true,
		originalChars,
		keptChars: combined.length,
		spillPath,
	};
}

export interface LoopDetectionResult {
	detected: boolean;
	reason?: string;
	sample?: string;
}

/**
 * Detect repetitive reasoning loops in local reasoning models (e.g. 30B Muse at xhigh + temp=1.0).
 * Examines the trailing window for repeated sentences/clauses or back-to-back repeated blocks.
 */
export function detectReasoningLoop(thinkingText: string): LoopDetectionResult {
	const window = thinkingText.slice(-3000);
	if (window.length < 320) return { detected: false };

	// 1. Check back-to-back identical trailing blocks (40..240 chars repeated 3+ times).
	const normalizedTail = window.replace(/\s+/g, " ").trim();
	if (normalizedTail.length >= 160) {
		const maxPeriod = Math.min(240, Math.floor(normalizedTail.length / 3));
		for (let period = 40; period <= maxPeriod; period += 4) {
			const unit = normalizedTail.slice(-period);
			const prev1 = normalizedTail.slice(-period * 2, -period);
			const prev2 = normalizedTail.slice(-period * 3, -period * 2);
			if (unit === prev1 && unit === prev2) {
				return {
					detected: true,
					reason: `repeated ${period}-char block 3× in a row`,
					sample: unit.slice(0, 80),
				};
			}
		}
	}

	// 2. Check normalized lines/sentences repeating 4+ times in the trailing window.
	const segments = window
		.split(/[\n.!?]+/)
		.map((s) => s.replace(/\s+/g, " ").trim().toLowerCase())
		.filter((s) => s.length >= 32 && s.length <= 220);

	const counts = new Map<string, number>();
	for (const seg of segments) {
		const next = (counts.get(seg) ?? 0) + 1;
		counts.set(seg, next);
		if (next >= 4) {
			return {
				detected: true,
				reason: `clause repeated ${next}× in trailing thought`,
				sample: seg.slice(0, 80),
			};
		}
	}

	return { detected: false };
}

export interface CrossTurnRedundancyResult {
	/** Percentage [0..100] of current thinking 5-word shingles already present in previous turn thinking. */
	overlapPct: number;
	/** True strictly on high-confidence verbatim/near-verbatim re-derivation (warn-only, never auto-abort). */
	redundantLoop: boolean;
	reason?: string;
	sample?: string;
}

/**
 * Measure cross-turn reasoning redundancy between the current turn's scratchpad and the prior turn's
 * scratchpad without touching thinking effort. Uses bounded O(1) word-5-gram containment plus verbatim
 * normalized clause matching so brief recaps stay silent while stuck multi-paragraph re-derivations surface.
 */
export function detectCrossTurnReasoningRedundancy(
	currentThinking: string,
	previousThinking: string,
): CrossTurnRedundancyResult {
	if (currentThinking.length < 240 || previousThinking.length < 240) {
		return { overlapPct: 0, redundantLoop: false };
	}
	const curWindow = currentThinking.slice(-4000);
	const prevWindow = previousThinking.slice(0, 8000);
	const curWords = curWindow.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
	const prevWords = prevWindow.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
	if (curWords.length < 40 || prevWords.length < 40) {
		return { overlapPct: 0, redundantLoop: false };
	}

	const prevShingles = new Set<string>();
	for (let i = 0; i <= prevWords.length - 5; i++) {
		prevShingles.add(
			`${prevWords[i]} ${prevWords[i + 1]} ${prevWords[i + 2]} ${prevWords[i + 3]} ${prevWords[i + 4]}`,
		);
	}
	let hits = 0;
	const totalCurShingles = curWords.length - 4;
	for (let i = 0; i < totalCurShingles; i++) {
		const shingle = `${curWords[i]} ${curWords[i + 1]} ${curWords[i + 2]} ${curWords[i + 3]} ${curWords[i + 4]}`;
		if (prevShingles.has(shingle)) {
			hits += 1;
		}
	}
	const overlapPct = Math.round((hits / totalCurShingles) * 100);
	if (curWindow.length < 480 || overlapPct < 70) {
		return { overlapPct, redundantLoop: false };
	}

	const extractClauses = (raw: string): string[] =>
		raw
			.split(/[\n.!?]+/)
			.map((s) => s.replace(/\s+/g, " ").trim().toLowerCase())
			.filter((s) => s.length >= 48 && s.length <= 280);

	const prevClauses = new Set(extractClauses(prevWindow));
	if (prevClauses.size === 0) {
		return { overlapPct, redundantLoop: false };
	}

	const repeatedClauses: string[] = [];
	const seenCur = new Set<string>();
	for (const clause of extractClauses(curWindow)) {
		if (prevClauses.has(clause) && !seenCur.has(clause)) {
			seenCur.add(clause);
			repeatedClauses.push(clause);
		}
	}

	const longMatch = repeatedClauses.find((c) => c.length >= 64);
	if (longMatch || repeatedClauses.length >= 2) {
		const sample = (longMatch ?? repeatedClauses[0]).slice(0, 80);
		return {
			overlapPct,
			redundantLoop: true,
			reason: `${overlapPct}% 5-gram overlap with prior turn scratchpad`,
			sample,
		};
	}

	return { overlapPct, redundantLoop: false };
}

/**
 * Render a compact 10-12 cell Matrix hardware progress bar (e.g. `████░░░░░░░░`).
 */
export function renderContextBar(ratio: number, cells = 10): string {
	const clamped = Math.max(0, Math.min(1, Number.isFinite(ratio) ? ratio : 0));
	const filled = Math.round(clamped * cells);
	return `${"█".repeat(filled)}${"░".repeat(Math.max(0, cells - filled))}`;
}

/**
 * Render an animated ping-pong activity bar (e.g. `░░███░░░░░`) for indeterminate running tools.
 */
export function renderPulseBar(frame: number, cells = 10, pulseWidth = 3): string {
	const w = Math.max(1, Math.min(cells, pulseWidth));
	const travel = Math.max(1, cells - w);
	const cycle = travel * 2;
	const posInCycle = Math.abs(Math.floor(frame)) % cycle;
	const start = posInCycle <= travel ? posInCycle : cycle - posInCycle;
	return `${"░".repeat(start)}${"█".repeat(w)}${"░".repeat(Math.max(0, cells - start - w))}`;
}

export interface BashCommandMeta {
	summary: string;
	timeoutSec?: number;
	bufferedByPipe?: string;
	targetDir?: string;
	/** True when the bash command invokes a workload on the remote PGX GPU (e.g. `pgx-imagegen`), so tool-downtime GPU compaction should defer. */
	usesRemoteGpu?: boolean;
}

const REMOTE_GPU_TOOL_COMMAND_RE =
	/(?:^|[;&|()\s"'/])(?:pgx-imagegen|cli\.mjs\b[^\n;|&]*--(?:out|prompt|ref|edit|aspect)|serve-comfy-img\.sh)\b|tools\/pgx-image\/cli\.mjs\b/;

/**
 * Extract compact display metadata from a bash command: 1-line summary, explicit `timeout N` ceiling,
 * target directory (`cd <dir>` / `--add-dir <dir>`), whether a trailing pipe buffers stdout, and
 * whether the command actively uses the remote PGX GPU.
 */
export function inspectBashCommandMeta(command: string): BashCommandMeta {
	const compact = command.replace(/\s+/g, " ").trim();
	const summary = compact.length > 96 ? `${compact.slice(0, 95)}…` : compact;
	let timeoutSec: number | undefined;
	const tm = /\b(?:g?timeout)\s+(?:-[a-zA-Z0-9=]+\s+)*(\d+(?:\.\d+)?)([smh]?)\b/.exec(compact);
	if (tm) {
		const rawVal = Number(tm[1]);
		if (Number.isFinite(rawVal) && rawVal > 0) {
			const mult = tm[2] === "h" ? 3600 : tm[2] === "m" ? 60 : 1;
			timeoutSec = Math.round(rawVal * mult);
		}
	}
	let bufferedByPipe: string | undefined;
	const pm = /\|\s*(tail|sort|wc|tac)\b[^|]*$/.exec(compact);
	if (pm) {
		bufferedByPipe = pm[1];
	}
	let targetDir: string | undefined;
	const dm =
		/--add-dir\s+(?:"([^"]+)"|'([^']+)'|(\S+))/.exec(compact) ??
		/\bcd\s+(?:"([^"]+)"|'([^']+)'|([^;&|\s]+))/.exec(compact);
	if (dm) {
		const candidate = (dm[1] ?? dm[2] ?? dm[3] ?? "").trim();
		if (candidate && !candidate.startsWith("-")) targetDir = candidate;
	}
	const usesRemoteGpu = REMOTE_GPU_TOOL_COMMAND_RE.test(compact) ? true : undefined;
	return { summary, timeoutSec, bufferedByPipe, targetDir, ...(usesRemoteGpu ? { usesRemoteGpu } : {}) };
}

export interface DescendantProcessInfo {
	leafName: string;
	leafPid?: number;
	totalCpuPct: number;
	totalRssBytes: number;
	processCount: number;
	isRunning: boolean;
}

const WRAPPER_PROCESS_NAMES = new Set([
	"sh",
	"bash",
	"zsh",
	"dash",
	"timeout",
	"gtimeout",
	"tail",
	"head",
	"tee",
	"env",
]);

/**
 * Walk `ps -axo pid=,ppid=,pcpu=,rss=,state=,comm=` output to summarize all live descendants of `rootPid`.
 * Isolates telemetry strictly to THIS porkipi process's own running bash child tree.
 */
export function parsePsDescendants(psOutput: string, rootPid: number): DescendantProcessInfo | undefined {
	if (!psOutput || !Number.isFinite(rootPid) || rootPid <= 0) return undefined;
	interface Row {
		pid: number;
		ppid: number;
		cpu: number;
		rssKb: number;
		state: string;
		name: string;
	}
	const childrenByParent = new Map<number, Row[]>();
	for (const line of psOutput.split("\n")) {
		const trimmed = line.trim();
		if (!trimmed) continue;
		const m = /^(\d+)\s+(\d+)\s+([0-9.]+)\s+(\d+)\s+(\S+)\s+(.+)$/.exec(trimmed);
		if (!m) continue;
		const pid = Number(m[1]);
		const ppid = Number(m[2]);
		const cpu = Number(m[3]);
		const rssKb = Number(m[4]);
		const state = m[5];
		const rawComm = m[6].trim();
		const baseName = rawComm.split("/").pop() ?? rawComm;
		const row: Row = {
			pid,
			ppid,
			cpu: Number.isFinite(cpu) ? cpu : 0,
			rssKb: Number.isFinite(rssKb) ? rssKb : 0,
			state,
			name: baseName,
		};
		const list = childrenByParent.get(ppid);
		if (list) list.push(row);
		else childrenByParent.set(ppid, [row]);
	}

	const queue: Array<{ row: Row; depth: number }> = [];
	const visited = new Set<number>([rootPid]);
	for (const child of childrenByParent.get(rootPid) ?? []) {
		if (!visited.has(child.pid)) {
			visited.add(child.pid);
			queue.push({ row: child, depth: 1 });
		}
	}
	if (queue.length === 0) return undefined;

	let totalCpu = 0;
	let totalRssKb = 0;
	let count = 0;
	let anyRunning = false;
	let bestLeaf: { name: string; pid: number; score: number } | undefined;

	for (let i = 0; i < queue.length; i++) {
		const { row, depth } = queue[i];
		for (const child of childrenByParent.get(row.pid) ?? []) {
			if (!visited.has(child.pid)) {
				visited.add(child.pid);
				queue.push({ row: child, depth: depth + 1 });
			}
		}
		if (row.state.startsWith("Z")) continue;
		count += 1;
		totalCpu += row.cpu;
		totalRssKb += row.rssKb;
		if (row.state.startsWith("R")) anyRunning = true;
		const isWrapper = WRAPPER_PROCESS_NAMES.has(row.name.toLowerCase());
		const score = (isWrapper ? 0 : 1000) + depth * 10 + (row.cpu > 0 ? 50 : 0) + Math.min(20, row.rssKb / 10_000);
		if (!bestLeaf || score > bestLeaf.score) {
			bestLeaf = { name: row.name, pid: row.pid, score };
		}
	}
	if (count === 0) return undefined;

	return {
		leafName: bestLeaf?.name ?? "process",
		...(bestLeaf ? { leafPid: bestLeaf.pid } : {}),
		totalCpuPct: totalCpu,
		totalRssBytes: totalRssKb * 1024,
		processCount: count,
		isRunning: anyRunning || totalCpu >= 0.5,
	};
}

/**
 * Format a live stdout/stderr line for the bottom tool-progress widget.
 * Cleanly extracts readable text from `agy --output-format stream-json` / NDJSON lines when present.
 */
export function formatLiveToolOutputLine(rawLine: string): string {
	const trimmed = rawLine.trim();
	if (!trimmed) return "";
	if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
		try {
			const obj = JSON.parse(trimmed) as Record<string, unknown>;
			if (typeof obj.text === "string" && obj.text.trim()) return obj.text.trim();
			if (typeof obj.delta === "string" && obj.delta.trim()) return obj.delta.trim();
			if (typeof obj.result === "string" && obj.result.trim()) return obj.result.trim();
			if (typeof obj.message === "string" && obj.message.trim()) return obj.message.trim();
			const evType = typeof obj.type === "string" ? obj.type : undefined;
			const toolName = typeof obj.tool === "string" ? obj.tool : typeof obj.name === "string" ? obj.name : undefined;
			if (evType && toolName) return `[${evType}] ${toolName}`;
			if (evType) return `[${evType}]`;
		} catch {
			// Fall through to raw text
		}
	}
	return trimmed;
}

/**
 * Extract the last `maxLines` non-empty wrapped lines of live thinking text for the rolling HUD ticker.
 */
export function formatRollingThoughtLines(text: string, maxWidth: number, maxLines = 3): string[] {
	const safeWidth = Math.max(20, maxWidth);
	const rawLines = text
		.replace(/\r/g, "")
		.split("\n")
		.map((l) => l.trim())
		.filter((l) => l.length > 0);

	const wrapped: string[] = [];
	const tailSource = rawLines.slice(-12);
	for (const line of tailSource) {
		let rest = line;
		while (rest.length > safeWidth) {
			let splitAt = rest.lastIndexOf(" ", safeWidth);
			if (splitAt < safeWidth * 0.5) splitAt = safeWidth;
			wrapped.push(rest.slice(0, splitAt).trimEnd());
			rest = rest.slice(splitAt).trimStart();
		}
		if (rest.length > 0) wrapped.push(rest);
	}
	return wrapped.slice(-maxLines);
}

/** Rough fast token estimate (chars / 4) for context weight inspection. */
export function estimateTextTokens(text: string): number {
	return Math.max(1, Math.ceil(text.length / 4));
}

export function formatDurationCompact(ms: number): string {
	if (!Number.isFinite(ms) || ms < 0) return "0.0s";
	if (ms < 1000) return `${Math.round(ms)}ms`;
	if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
	const mins = Math.floor(ms / 60_000);
	const secs = Math.floor((ms % 60_000) / 1000);
	return `${mins}m${secs.toString().padStart(2, "0")}s`;
}

export function formatCompactCount(n: number): string {
	if (!Number.isFinite(n) || n <= 0) return "0";
	if (n < 1000) return `${Math.round(n)}`;
	if (n < 10_000) return `${(n / 1000).toFixed(1)}k`;
	if (n < 1_000_000) return `${Math.round(n / 1000)}k`;
	return `${(n / 1_000_000).toFixed(1)}M`;
}

export interface ProviderTimingsRaw {
	promptNew?: number;
	promptReused?: number;
	promptMs?: number;
	promptPerSecond?: number;
	predictedN?: number;
	reasoningN?: number;
	predictedMs?: number;
	predictedPerSecond?: number;
	ttftMs?: number;
	prepareMs?: number;
	specRounds?: number;
	specDrafted?: number;
	specAccepted?: number;
	dflashRounds?: number;
	dflashDrafted?: number;
	dflashAccepted?: number;
	dflashThinkRounds?: number;
	dflashThinkDrafted?: number;
	dflashThinkAccepted?: number;
	thinkDecodeMs?: number;
	dflashVisRounds?: number;
	dflashVisDrafted?: number;
	dflashVisAccepted?: number;
	visDecodeMs?: number;
	lookupRounds?: number;
	lookupAccepted?: number;
	plainSteps?: number;
	acceptedPerPosition?: number[];
	targetWeightBytes?: number;
	dflashWeightBytes?: number;
	kvCacheFormat?: string;
	confN?: number;
	meanConf?: number;
	meanSurprisalBits?: number;
	meanRenyi2Bits?: number;
	highConfN?: number;
	uncertainN?: number;
}

function readFiniteNum(obj: Record<string, unknown>, key: string): number | undefined {
	const v = obj[key];
	return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : undefined;
}

function readNumArray(obj: Record<string, unknown>, key: string): number[] | undefined {
	const v = obj[key];
	if (!Array.isArray(v) || v.length === 0) return undefined;
	const out: number[] = [];
	for (const item of v.slice(0, 24)) {
		if (typeof item === "number" && Number.isFinite(item) && item >= 0) {
			out.push(item);
		} else {
			return undefined;
		}
	}
	return out.length > 0 ? out : undefined;
}

/**
 * Parse optional local-engine `timings` (mengine / llama.cpp / vLLM) from an OpenAI-compatible SSE chunk.
 */
export function parseProviderTimings(raw: unknown): ProviderTimingsRaw | undefined {
	if (!raw || typeof raw !== "object") return undefined;
	const obj = raw as Record<string, unknown>;
	const kvRaw =
		typeof obj.kv_cache === "string" && obj.kv_cache.trim() ? obj.kv_cache.trim().toLowerCase() : undefined;
	const parsed: ProviderTimingsRaw = {
		promptNew: readFiniteNum(obj, "prompt_n"),
		promptReused: readFiniteNum(obj, "prompt_reused_n") ?? readFiniteNum(obj, "cache_n"),
		promptMs: readFiniteNum(obj, "prompt_ms"),
		promptPerSecond: readFiniteNum(obj, "prompt_per_second"),
		predictedN: readFiniteNum(obj, "predicted_n"),
		reasoningN: readFiniteNum(obj, "reasoning_n"),
		predictedMs: readFiniteNum(obj, "predicted_ms"),
		predictedPerSecond: readFiniteNum(obj, "predicted_per_second"),
		ttftMs: readFiniteNum(obj, "ttft_ms"),
		prepareMs: readFiniteNum(obj, "prepare_ms"),
		specRounds: readFiniteNum(obj, "spec_rounds"),
		specDrafted: readFiniteNum(obj, "spec_drafted"),
		specAccepted: readFiniteNum(obj, "spec_accepted"),
		dflashRounds: readFiniteNum(obj, "dflash_rounds"),
		dflashDrafted: readFiniteNum(obj, "dflash_drafted"),
		dflashAccepted: readFiniteNum(obj, "dflash_accepted"),
		dflashThinkRounds: readFiniteNum(obj, "dflash_think_rounds"),
		dflashThinkDrafted: readFiniteNum(obj, "dflash_think_drafted"),
		dflashThinkAccepted: readFiniteNum(obj, "dflash_think_accepted"),
		thinkDecodeMs: readFiniteNum(obj, "think_decode_ms"),
		dflashVisRounds: readFiniteNum(obj, "dflash_vis_rounds"),
		dflashVisDrafted: readFiniteNum(obj, "dflash_vis_drafted"),
		dflashVisAccepted: readFiniteNum(obj, "dflash_vis_accepted"),
		visDecodeMs: readFiniteNum(obj, "vis_decode_ms"),
		lookupRounds: readFiniteNum(obj, "lookup_rounds"),
		lookupAccepted: readFiniteNum(obj, "lookup_accepted"),
		plainSteps: readFiniteNum(obj, "plain_steps"),
		acceptedPerPosition: readNumArray(obj, "accepted_per_position"),
		targetWeightBytes: readFiniteNum(obj, "target_weight_bytes"),
		dflashWeightBytes: readFiniteNum(obj, "dflash_weight_bytes"),
		kvCacheFormat: kvRaw,
		confN: readFiniteNum(obj, "conf_n"),
		meanConf: readFiniteNum(obj, "mean_conf"),
		meanSurprisalBits: readFiniteNum(obj, "mean_surprisal_bits"),
		meanRenyi2Bits: readFiniteNum(obj, "mean_renyi2_bits"),
		highConfN: readFiniteNum(obj, "high_conf_n"),
		uncertainN: readFiniteNum(obj, "uncertain_n"),
	};
	const hasAny = Object.values(parsed).some((v) => v !== undefined);
	return hasAny ? parsed : undefined;
}

export function computeSpanDflashMetrics(
	rounds?: number,
	drafted?: number,
	accepted?: number,
): { tokPerRound?: number; alpha?: number } {
	if (rounds === undefined || rounds <= 0) return {};
	const tokPerRound = ((accepted ?? 0) + rounds) / rounds;
	const meanDepth = drafted !== undefined && drafted > 0 ? drafted / rounds : undefined;
	const alpha = meanDepth !== undefined ? solveSpeculativeAlpha(tokPerRound, meanDepth) : undefined;
	return { tokPerRound, alpha };
}

export interface ModelArchSpec {
	label: string;
	paramsB: number;
	targetWeightBytes: number;
	dflashWeightBytes: number;
	fullAttnLayers: number;
	swaLayers: number;
	linearAttnLayers: number;
	slidingWindow: number;
	qHeads: number;
	kvHeads: number;
	headDim: number;
	kvBytesPerElem: number;
	kvFormatLabel: string;
	hwPeakBandwidthGBs: number;
	hwLabel: string;
}

function kvBytesForFormat(format?: string): { bytes: number; label: string } | undefined {
	if (!format) return undefined;
	const f = format.toLowerCase();
	if (f.includes("nvfp4") || f.includes("fp4") || f.includes("q4")) return { bytes: 0.5625, label: "NVFP4" };
	if (f.includes("fp8") || f.includes("q8")) return { bytes: 1.0, label: "FP8" };
	if (f.includes("bf16") || f.includes("fp16") || f.includes("f16")) return { bytes: 2.0, label: "BF16" };
	return undefined;
}

/**
 * Resolve verified model architecture & local GPU memory-bandwidth specs for Roofline & KV math.
 * Live engine-reported bytes/KV format always override static defaults.
 * Returns undefined for unknown remote/cloud models so we never fabricate hardware numbers.
 */
export function resolveModelArchSpec(
	modelId: string | undefined,
	live?: { targetWeightBytes?: number; dflashWeightBytes?: number; kvCacheFormat?: string },
): ModelArchSpec | undefined {
	const id = (modelId ?? "").toLowerCase();
	let base: ModelArchSpec | undefined;

	if (id.includes("muse") || id.includes("glimmer")) {
		base = {
			label: "Muse-Glimmer-1.5 30B FP8",
			paramsB: 30,
			// Verified from mengine startup: 29.16 GiB target decoder + 1.84 GiB DFlash-2 (vision encoder excluded from text decode)
			targetWeightBytes: Math.round(29.16 * 1024 ** 3),
			dflashWeightBytes: Math.round(1.84 * 1024 ** 3),
			fullAttnLayers: 13,
			swaLayers: 39,
			linearAttnLayers: 0,
			slidingWindow: 2048,
			qHeads: 32,
			kvHeads: 2,
			headDim: 128,
			kvBytesPerElem: 0.5625,
			kvFormatLabel: "NVFP4",
			hwPeakBandwidthGBs: 273,
			hwLabel: "NVIDIA GB10 (273 GB/s)",
		};
	} else if (id.includes("qwen3.8") || (id.includes("qwen") && id.includes("27b"))) {
		base = {
			label: "Qwen3.8-27B Hybrid",
			paramsB: 27,
			targetWeightBytes: Math.round(20.5 * 1024 ** 3),
			dflashWeightBytes: Math.round(3.6 * 1024 ** 3),
			fullAttnLayers: 16,
			swaLayers: 0,
			linearAttnLayers: 48,
			slidingWindow: 0,
			qHeads: 24,
			kvHeads: 4,
			headDim: 256,
			kvBytesPerElem: 0.5625,
			kvFormatLabel: "NVFP4",
			hwPeakBandwidthGBs: 273,
			hwLabel: "NVIDIA GB10 (273 GB/s)",
		};
	} else if (id.includes("inkling")) {
		base = {
			label: "Inkling-2-Mini",
			paramsB: 8,
			targetWeightBytes: Math.round(18.0 * 1024 ** 3),
			dflashWeightBytes: 0,
			fullAttnLayers: 24,
			swaLayers: 0,
			linearAttnLayers: 0,
			slidingWindow: 0,
			qHeads: 24,
			kvHeads: 8,
			headDim: 128,
			kvBytesPerElem: 0.5625,
			kvFormatLabel: "NVFP4",
			hwPeakBandwidthGBs: 273,
			hwLabel: "NVIDIA GB10 (273 GB/s)",
		};
	} else if (id.includes("gemma") && id.includes("31b")) {
		base = {
			label: "Gemma-4-31B",
			paramsB: 31,
			targetWeightBytes: Math.round(18.5 * 1024 ** 3),
			dflashWeightBytes: 0,
			fullAttnLayers: 10,
			swaLayers: 50,
			linearAttnLayers: 0,
			slidingWindow: 1024,
			qHeads: 32,
			kvHeads: 8,
			headDim: 256,
			kvBytesPerElem: 2.0,
			kvFormatLabel: "BF16",
			hwPeakBandwidthGBs: 273,
			hwLabel: "NVIDIA GB10 (273 GB/s)",
		};
	} else if (live?.targetWeightBytes && live.targetWeightBytes > 0) {
		base = {
			label: modelId ?? "Local GPU Model",
			paramsB: Math.max(1, live.targetWeightBytes / 1e9),
			targetWeightBytes: live.targetWeightBytes,
			dflashWeightBytes: live.dflashWeightBytes ?? 0,
			fullAttnLayers: 32,
			swaLayers: 0,
			linearAttnLayers: 0,
			slidingWindow: 0,
			qHeads: 32,
			kvHeads: 8,
			headDim: 128,
			kvBytesPerElem: 1.0,
			kvFormatLabel: "FP8",
			hwPeakBandwidthGBs: 273,
			hwLabel: "Local GPU (273 GB/s)",
		};
	}

	if (!base) return undefined;
	const kvOverride = kvBytesForFormat(live?.kvCacheFormat);
	return {
		...base,
		targetWeightBytes:
			live?.targetWeightBytes && live.targetWeightBytes > 0 ? live.targetWeightBytes : base.targetWeightBytes,
		dflashWeightBytes:
			live?.dflashWeightBytes !== undefined && live.dflashWeightBytes >= 0
				? live.dflashWeightBytes
				: base.dflashWeightBytes,
		kvBytesPerElem: kvOverride?.bytes ?? base.kvBytesPerElem,
		kvFormatLabel: kvOverride?.label ?? base.kvFormatLabel,
	};
}

export type ModelOptimizationTier = "optimized" | "supported" | "adaptive";

export interface ModelDescriptorInput {
	id?: string;
	name?: string;
	provider?: string;
	contextWindow?: number;
	reasoning?: boolean;
}

export interface DetectedModelProfile {
	tier: ModelOptimizationTier;
	displayName: string;
	capabilityNote: string;
	toastText: string;
	arch?: ModelArchSpec;
}

/**
 * Auto-detect the active model profile for startup toast messaging and telemetry tuning.
 * Muse-Glimmer-1.5 is currently tuned end-to-end (30B FP8 + DFlash-2 + NVFP4 KV on GB10);
 * other local and future models auto-detect cleanly via architecture specs, context metadata,
 * and live engine-reported timings.
 */
export function detectModelProfile(
	model?: ModelDescriptorInput,
	live?: { targetWeightBytes?: number; dflashWeightBytes?: number; kvCacheFormat?: string },
): DetectedModelProfile {
	const rawId = model?.id?.trim() ?? "";
	const rawName = model?.name?.trim() ?? "";
	const combined = `${model?.provider ?? ""}/${rawId} ${rawName}`.toLowerCase();

	if (!rawId && !rawName) {
		const capabilityNote = "run /model to select";
		return {
			tier: "adaptive",
			displayName: "no active model",
			capabilityNote,
			toastText: `no active model · ${capabilityNote} · /explain · /system`,
		};
	}

	const fullId = model?.provider && rawId ? `${model.provider}/${rawId}` : rawId || rawName;
	const arch = resolveModelArchSpec(fullId, live);

	if (combined.includes("muse") || combined.includes("glimmer")) {
		const kvLabel = arch?.kvFormatLabel ?? "NVFP4";
		const capabilityNote = `30B FP8 + DFlash-2 · ${kvLabel} KV`;
		return {
			tier: "optimized",
			displayName: "Muse-Glimmer-1.5",
			capabilityNote,
			toastText: `optimized for Muse-Glimmer-1.5 · ${capabilityNote} · /explain · /system`,
			arch,
		};
	}

	if (combined.includes("qwen3.8") || (combined.includes("qwen") && combined.includes("27b"))) {
		const kvLabel = arch?.kvFormatLabel ?? "NVFP4";
		const capabilityNote = `27B hybrid attention · ${kvLabel} KV`;
		return {
			tier: "supported",
			displayName: "Qwen3.8-27B",
			capabilityNote,
			toastText: `detected Qwen3.8-27B · ${capabilityNote} · /explain · /system`,
			arch,
		};
	}

	if (combined.includes("inkling")) {
		const capabilityNote = "local profile · live roofline & KV telemetry";
		return {
			tier: "supported",
			displayName: "Inkling-2-Mini",
			capabilityNote,
			toastText: `detected Inkling-2-Mini · ${capabilityNote} · /explain · /system`,
			arch,
		};
	}

	if (combined.includes("gemma") && combined.includes("31b")) {
		const capabilityNote = "31B hybrid SWA · live roofline & KV telemetry";
		return {
			tier: "supported",
			displayName: "Gemma-4-31B",
			capabilityNote,
			toastText: `detected Gemma-4-31B · ${capabilityNote} · /explain · /system`,
			arch,
		};
	}

	// Future / arbitrary local or cloud model: auto-detect dynamically from model metadata & engine timings
	const shortId = rawId.includes("/") ? rawId.slice(rawId.lastIndexOf("/") + 1) : rawId || rawName;
	const displayName = shortId.length > 42 ? `${shortId.slice(0, 41)}…` : shortId;
	const parts: string[] = [];
	if (live?.targetWeightBytes && live.targetWeightBytes > 0) {
		parts.push(`${formatMemBytes(live.targetWeightBytes)} local weights`);
	} else if (model?.contextWindow && model.contextWindow > 0) {
		parts.push(`${formatCompactCount(model.contextWindow)} ctx`);
	}
	if (model?.reasoning) {
		parts.push("reasoning");
	}
	parts.push("adaptive telemetry");
	const capabilityNote = parts.join(" · ");

	return {
		tier: "adaptive",
		displayName,
		capabilityNote,
		toastText: `detected ${displayName} · ${capabilityNote} · /explain · /system`,
		arch,
	};
}

export interface SystemPromptDisplayLine {
	text: string;
	kind: "heading" | "bullet" | "code" | "blank" | "text";
}

export type SystemPromptOverrideMode = "replace" | "append";

export interface SystemPromptOverride {
	mode: SystemPromptOverrideMode;
	text: string;
}

export const SYSTEM_PROMPT_APPEND_HEADER = "## Custom Instructions (PorkiPi /system)";
export const SYSTEM_PROMPT_APPEND_FILE_HEADER = "<!-- porkipi-mode: append -->";

export function normalizeSystemPromptOverride(raw: unknown): SystemPromptOverride | undefined {
	if (!raw || typeof raw !== "object") return undefined;
	const obj = raw as Record<string, unknown>;
	const mode = obj.mode === "replace" || obj.mode === "append" ? obj.mode : undefined;
	const text = typeof obj.text === "string" ? obj.text.replace(/\r\n?/g, "\n") : undefined;
	if (!mode || text === undefined || text.trim().length === 0) return undefined;
	return { mode, text };
}

/**
 * Serialize a `/system` override as a human-editable plain UTF-8 Markdown file.
 * Replace mode stores raw text directly; append mode prefixes a single HTML comment marker.
 */
export function serializeSystemPromptFile(override: SystemPromptOverride): string {
	const normalizedText = override.text.replace(/\r\n?/g, "\n").replace(/\n+$/, "");
	if (override.mode === "append") {
		return `${SYSTEM_PROMPT_APPEND_FILE_HEADER}\n\n${normalizedText}\n`;
	}
	return `${normalizedText}\n`;
}

/**
 * Parse a human-editable `~/.pi/agent/porkipi-system-prompt.md` file into a normalized override.
 */
export function parseSystemPromptFile(raw: string): SystemPromptOverride | undefined {
	const cleaned = raw.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
	if (cleaned.trim().length === 0) return undefined;
	const firstNewline = cleaned.indexOf("\n");
	const firstLine = (firstNewline === -1 ? cleaned : cleaned.slice(0, firstNewline)).trim();
	if (firstLine === SYSTEM_PROMPT_APPEND_FILE_HEADER) {
		const body =
			firstNewline === -1
				? ""
				: cleaned
						.slice(firstNewline + 1)
						.replace(/^\n+/, "")
						.replace(/\n$/, "");
		return normalizeSystemPromptOverride({ mode: "append", text: body });
	}
	return normalizeSystemPromptOverride({ mode: "replace", text: cleaned.replace(/\n$/, "") });
}

/** Remove any previously appended PorkiPi `/system` or `/goal` blocks so re-applying is idempotent. */
export function stripAppendedSystemInstructions(prompt: string): string {
	let cleaned = prompt;
	const goalIdx = cleaned.indexOf("\n\n## Active PorkiPi Goal Mode\n");
	if (goalIdx >= 0) {
		cleaned = cleaned.slice(0, goalIdx);
	}
	const marker = `\n\n${SYSTEM_PROMPT_APPEND_HEADER}\n\n`;
	const idx = cleaned.indexOf(marker);
	return idx >= 0 ? cleaned.slice(0, idx) : cleaned;
}

/**
 * Apply an optional `/system` override (`replace` or `append`) onto a clean base system prompt.
 * Returns `basePrompt` verbatim when no override is active so KV cache prefixes stay byte-identical.
 */
export function applySystemPromptOverride(basePrompt: string, override?: SystemPromptOverride): string {
	if (!override || !override.text.trim()) return basePrompt;
	if (override.mode === "replace") return override.text;
	const cleanBase = stripAppendedSystemInstructions(basePrompt).trimEnd();
	const trimmedAppend = override.text.trim();
	if (!cleanBase) return trimmedAppend;
	return `${cleanBase}\n\n${SYSTEM_PROMPT_APPEND_HEADER}\n\n${trimmedAppend}`;
}

/**
 * Wrap the active system prompt cleanly to terminal width for the interactive `/system` viewer,
 * preserving headings, bullets, code fences, and paragraph breaks.
 */
export function formatSystemPromptLines(prompt: string, maxWidth: number): SystemPromptDisplayLine[] {
	const safeWidth = Math.max(24, maxWidth);
	const normalized = prompt.replace(/\r\n?/g, "\n");
	if (!normalized.trim()) {
		return [{ text: "(System prompt is empty)", kind: "text" }];
	}

	const rawLines = normalized.split("\n");
	const out: SystemPromptDisplayLine[] = [];
	let inFence = false;

	for (const raw of rawLines) {
		const trimmed = raw.trim();
		if (trimmed.startsWith("```")) {
			inFence = !inFence;
			out.push({ text: raw.slice(0, safeWidth), kind: "code" });
			continue;
		}
		if (!trimmed) {
			out.push({ text: "", kind: "blank" });
			continue;
		}

		const kind: SystemPromptDisplayLine["kind"] = inFence
			? "code"
			: /^#{1,4}\s+/.test(trimmed)
				? "heading"
				: /^([-*+]|\d+\.)\s+/.test(trimmed)
					? "bullet"
					: "text";

		const indentMatch = /^(\s*)/.exec(raw);
		const baseIndent = indentMatch ? indentMatch[1].slice(0, 8) : "";
		const contIndent = kind === "bullet" ? `${baseIndent}  ` : baseIndent;

		if (raw.length <= safeWidth) {
			out.push({ text: raw, kind });
			continue;
		}

		let rest = raw;
		let first = true;
		while (rest.length > safeWidth) {
			const prefix = first ? "" : contIndent;
			const avail = Math.max(16, safeWidth - prefix.length);
			const slice = rest.slice(0, avail);
			let splitAt = slice.lastIndexOf(" ");
			if (splitAt < avail * 0.45) splitAt = avail;
			out.push({ text: `${prefix}${rest.slice(0, splitAt).trimEnd()}`, kind });
			rest = rest.slice(splitAt).trimStart();
			first = false;
		}
		if (rest.length > 0) {
			out.push({ text: `${first ? "" : contIndent}${rest}`, kind });
		}
	}

	return out;
}

export interface KvMemoryStats {
	contextTokens: number;
	kvFullBytes: number;
	kvSwaBytes: number;
	kvTotalBytes: number;
	kvBytesPerFullTok: number;
	compressionVsFullBf16: number;
	decodeAttnFlopsPerTok: number;
	prefillQuadraticRatio: number;
}

/** Exact KV cache footprint & attention scaling math using hybrid full + sliding-window geometry. */
export function computeKvMemoryStats(arch: ModelArchSpec, contextTokens: number): KvMemoryStats {
	const n = Math.max(0, Math.floor(Number.isFinite(contextTokens) ? contextTokens : 0));
	const kvBytesPerFullTok = 2 * arch.fullAttnLayers * arch.kvHeads * arch.headDim * arch.kvBytesPerElem;
	const kvFullBytes = kvBytesPerFullTok * n;
	const swaTokens = arch.swaLayers > 0 && arch.slidingWindow > 0 ? Math.min(n, arch.slidingWindow) : 0;
	const kvSwaBytes = 2 * arch.swaLayers * arch.kvHeads * arch.headDim * arch.kvBytesPerElem * swaTokens;
	const kvTotalBytes = kvFullBytes + kvSwaBytes;
	const totalLayers = arch.fullAttnLayers + arch.swaLayers + arch.linearAttnLayers;
	const naiveFullBf16Bytes = 2 * totalLayers * arch.kvHeads * arch.headDim * 2 * n;
	const compressionVsFullBf16 = kvTotalBytes > 0 && naiveFullBf16Bytes > 0 ? naiveFullBf16Bytes / kvTotalBytes : 1;
	// 2 FLOPs/MAC * 2 matmuls (Q*K^T and P*V) = 4 * H_q * d * active_kv_tokens
	const decodeAttnFlopsPerTok =
		4 * arch.qHeads * arch.headDim * (arch.fullAttnLayers * n + arch.swaLayers * swaTokens);
	const prefillQuadraticRatio = n > 0 ? (n / 1024) ** 2 : 0;
	return {
		contextTokens: n,
		kvFullBytes,
		kvSwaBytes,
		kvTotalBytes,
		kvBytesPerFullTok,
		compressionVsFullBf16,
		decodeAttnFlopsPerTok,
		prefillQuadraticRatio,
	};
}

export interface RooflineStats {
	bytesPerPass: number;
	passesPerSec: number;
	tokensPerPass: number;
	achievedBandwidthGBs: number;
	bandwidthUtilPct: number;
	kvShareOfPassPct: number;
	decodeArithmeticIntensity: number;
	prefillTflops?: number;
	prefillArithmeticIntensity?: number;
	/** Set when spec rounds weren't reported yet, proving speculative boost via Roofline inequality. */
	impliedMinSpecMultiplier?: number;
	kvStats: KvMemoryStats;
}

/** Compute live Roofline bandwidth utilization (GB/s vs peak) & arithmetic intensity (FLOPs/byte). */
export function computeRooflineStats(m: TurnMetrics, arch: ModelArchSpec): RooflineStats | undefined {
	if (!m.decodeTokPerSec || !Number.isFinite(m.decodeTokPerSec) || m.decodeTokPerSec <= 0) return undefined;
	const ctxTokens = Math.max(0, m.contextTokens ?? m.promptNew + m.promptReused);
	const kvStats = computeKvMemoryStats(arch, ctxTokens);

	const dfRounds = m.dflashRounds ?? 0;
	const lkRounds = m.lookupRounds ?? 0;
	const plainSteps = m.plainSteps ?? 0;
	const recordedPasses = dfRounds + lkRounds + plainSteps;

	let passesPerSec: number;
	let dflashRatio: number;
	let impliedMinSpecMultiplier: number | undefined;
	if (recordedPasses > 0 && m.decodeMs && m.decodeMs > 0) {
		passesPerSec = recordedPasses / (m.decodeMs / 1000);
		dflashRatio = dfRounds / recordedPasses;
	} else if (m.dflashTokPerRound && m.dflashTokPerRound >= 1) {
		passesPerSec = m.decodeTokPerSec / m.dflashTokPerRound;
		dflashRatio = arch.dflashWeightBytes > 0 ? 1 : 0;
	} else {
		// Engine didn't report speculative rounds yet: check whether raw 1-tok/pass would exceed hardware peak BW
		const singlePassBytes = arch.targetWeightBytes + kvStats.kvTotalBytes;
		const rawBwGBs = (singlePassBytes * m.decodeTokPerSec) / 1e9;
		if (rawBwGBs > arch.hwPeakBandwidthGBs * 1.1) {
			// Physically impossible without multi-token speculative verification: report lower-bound speedup honestly
			impliedMinSpecMultiplier = rawBwGBs / arch.hwPeakBandwidthGBs;
			passesPerSec = m.decodeTokPerSec / impliedMinSpecMultiplier;
			dflashRatio = arch.dflashWeightBytes > 0 ? 1 : 0;
		} else {
			passesPerSec = m.decodeTokPerSec;
			dflashRatio = 0;
		}
	}

	const bytesPerPass = arch.targetWeightBytes + arch.dflashWeightBytes * dflashRatio + kvStats.kvTotalBytes;
	const achievedBandwidthGBs = (bytesPerPass * passesPerSec) / 1e9;
	const bandwidthUtilPct = arch.hwPeakBandwidthGBs > 0 ? (achievedBandwidthGBs / arch.hwPeakBandwidthGBs) * 100 : 0;
	const kvShareOfPassPct = bytesPerPass > 0 ? (kvStats.kvTotalBytes / bytesPerPass) * 100 : 0;
	const tokensPerPass = passesPerSec > 0 ? m.decodeTokPerSec / passesPerSec : 1;
	// 2 * P FLOPs per verified token / bytes read per pass
	const decodeArithmeticIntensity = (2 * arch.paramsB * 1e9 * tokensPerPass) / Math.max(1, bytesPerPass);
	const prefillTflops =
		m.prefillTokPerSec && m.prefillTokPerSec > 0 ? (2 * arch.paramsB * m.prefillTokPerSec) / 1e3 : undefined;
	const prefillArithmeticIntensity =
		m.promptNew >= 32
			? (2 * arch.paramsB * 1e9 * m.promptNew) / Math.max(1, arch.targetWeightBytes + kvStats.kvTotalBytes)
			: undefined;

	return {
		bytesPerPass,
		passesPerSec,
		tokensPerPass,
		achievedBandwidthGBs,
		bandwidthUtilPct,
		kvShareOfPassPct,
		decodeArithmeticIntensity,
		prefillTflops,
		prefillArithmeticIntensity,
		impliedMinSpecMultiplier,
		kvStats,
	};
}

/**
 * Exact geometric-series inversion for speculative decoding acceptance probability α ∈ [0, 1]:
 *   E[tok/pass] = (1 - α^(k+1)) / (1 - α) = tokPerRound
 * Solves via 24-iteration bisection (~6e-8 accuracy, <1µs, avoids the bias of accepted/drafted).
 */
export function solveSpeculativeAlpha(tokPerRound: number, meanDraftDepth: number): number | undefined {
	if (!Number.isFinite(tokPerRound) || !Number.isFinite(meanDraftDepth) || meanDraftDepth <= 0) return undefined;
	if (tokPerRound <= 1.0001) return 0;
	if (tokPerRound >= meanDraftDepth + 1 - 1e-6) return 1;

	const evalTau = (a: number): number => {
		if (a >= 1 - 1e-9) return meanDraftDepth + 1;
		return (1 - a ** (meanDraftDepth + 1)) / (1 - a);
	};

	let lo = 0;
	let hi = 1;
	for (let i = 0; i < 24; i++) {
		const mid = (lo + hi) * 0.5;
		if (evalTau(mid) < tokPerRound) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	return (lo + hi) * 0.5;
}

export interface BpeStats {
	charsPerToken?: number;
	thinkCharsPerToken?: number;
	answerCharsPerToken?: number;
}

export function computeBpeStats(
	thinkingChars: number,
	visibleChars: number,
	predictedTokens: number,
	reasoningTokens: number,
	answerTokens: number,
): BpeStats {
	const totalChars = Math.max(0, thinkingChars) + Math.max(0, visibleChars);
	return {
		charsPerToken: predictedTokens > 0 && totalChars > 0 ? totalChars / predictedTokens : undefined,
		thinkCharsPerToken: reasoningTokens > 0 && thinkingChars > 0 ? thinkingChars / reasoningTokens : undefined,
		answerCharsPerToken: answerTokens > 0 && visibleChars > 0 ? visibleChars / answerTokens : undefined,
	};
}

export interface TopLogprobEntry {
	logprob: number;
}

/** Exact Shannon entropy H = -Σ p log₂ p (bits) + top-1 prob from OpenAI top_logprobs array (O(k)). */
export function computeTokenEntropyFromTopLogprobs(
	topLogprobs: ReadonlyArray<TopLogprobEntry>,
): { entropyBits: number; top1Prob: number } | undefined {
	if (!Array.isArray(topLogprobs) || topLogprobs.length === 0) return undefined;
	let entropy = 0;
	let top1 = 0;
	let validCount = 0;
	for (const entry of topLogprobs) {
		const lp = entry?.logprob;
		if (typeof lp !== "number" || !Number.isFinite(lp) || lp > 0.001) continue;
		const p = Math.min(1, Math.exp(lp));
		if (p > 0) {
			entropy -= p * Math.log2(p);
			if (p > top1) top1 = p;
			validCount += 1;
		}
	}
	if (validCount === 0) return undefined;
	return { entropyBits: Math.max(0, entropy), top1Prob: top1 };
}

export function formatMemBytes(bytes: number): string {
	if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
	if (bytes < 1024) return `${Math.round(bytes)} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
	if (bytes < 1024 ** 3) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
	return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

export interface TurnMetrics {
	modelId: string;
	promptNew: number;
	promptReused: number;
	prefillMs?: number;
	prefillTokPerSec?: number;
	predictedTokens: number;
	reasoningTokens: number;
	answerTokens: number;
	decodeMs?: number;
	decodeTokPerSec?: number;
	ttftMs?: number;
	prepareMs?: number;
	kvHitRate?: number;
	specRounds?: number;
	specDrafted?: number;
	specAccepted?: number;
	dflashRounds?: number;
	dflashDrafted?: number;
	dflashAccepted?: number;
	dflashThinkRounds?: number;
	dflashThinkDrafted?: number;
	dflashThinkAccepted?: number;
	thinkDecodeMs?: number;
	dflashVisRounds?: number;
	dflashVisDrafted?: number;
	dflashVisAccepted?: number;
	visDecodeMs?: number;
	lookupRounds?: number;
	lookupAccepted?: number;
	plainSteps?: number;
	acceptedPerPosition?: number[];
	targetWeightBytes?: number;
	dflashWeightBytes?: number;
	kvCacheFormat?: string;
	/** Average committed tokens per DFlash-2 speculative round ((accepted + rounds) / rounds). */
	dflashTokPerRound?: number;
	/** Solved geometric per-token acceptance probability α ∈ [0, 1]. */
	dflashAlpha?: number;
	/** Think-span vs visible-span speculative acceptance & phase decode throughput. */
	dflashThinkTokPerRound?: number;
	dflashThinkAlpha?: number;
	thinkDecodeTokPerSec?: number;
	dflashVisTokPerRound?: number;
	dflashVisAlpha?: number;
	visDecodeTokPerSec?: number;
	/** Cross-turn reasoning scratchpad 5-gram overlap percentage [0..100] when >= 15%. */
	thinkRedundancyPct?: number;
	/** Correlated KV pre-warm record immediately preceding this turn. */
	prewarmSource?: "post_stage" | "post_compact" | "session_resume";
	prewarmOutcome?: "parked" | "aborted" | "error";
	prewarmVerified?: boolean;
	/** Estimated prefill time saved by KV prefix reuse, in ms. */
	estPrefillSavedMs?: number;
	/** Exact character counts for BPE chars/tok efficiency. */
	thinkingChars?: number;
	visibleChars?: number;
	bpeCharsPerToken?: number;
	bpeThinkCharsPerToken?: number;
	bpeAnswerCharsPerToken?: number;
	/** Token entropy & confidence (from OpenAI top_logprobs OR PGX mengine live GPU softmax stats). */
	entropySource?: "logprobs" | "dflash_softmax";
	meanEntropyBits?: number;
	meanRenyi2Bits?: number;
	meanTop1Prob?: number;
	entropyTokenCount?: number;
	highConfPct?: number;
	uncertainPct?: number;
	contextTokens?: number;
	contextWindow?: number;
}

export interface BackgroundCompactionUiState {
	inFlight: boolean;
	prewarmInFlight: boolean;
	staged: boolean;
	prewarmed: boolean;
	autoCompactPercent?: number;
}

export interface ToolBgCompactionPresentation {
	/** Concise status message for the embedded working indicator & tool widget (e.g. "gpu compacting while bash runs"). */
	statusMessage: string;
	/** Compact right-aligned badge tag for HUD line 1 (e.g. "GPU COMPACTING"). */
	badgeLabel: string;
	/** Footer live-narration sentence. */
	liveInsight: string;
	/** Tone for styling. */
	tone: "accent" | "mdLink" | "muted";
	/** True while GPU is actively running background compaction or KV pre-warming. */
	activeOnGpu: boolean;
}

/**
 * Format live HUD status copy when opportunistic background compaction / NVFP4 KV pre-warming
 * runs on idle GPU cycles while a local host tool (e.g. `bash`) is executing.
 */
export function formatToolBgCompactionStatus(
	toolName: string | undefined,
	bg: BackgroundCompactionUiState | undefined,
): ToolBgCompactionPresentation | undefined {
	if (!bg) return undefined;
	const tool = (toolName ?? "tool").replace(/^mcp__/, "");
	const targetPct = bg.autoCompactPercent && bg.autoCompactPercent > 0 ? bg.autoCompactPercent : 70;
	if (bg.inFlight) {
		const statusMessage = `gpu compacting while ${tool} runs`;
		return {
			statusMessage,
			badgeLabel: "GPU COMPACTING",
			liveInsight: `[TOOL: ${tool}] ${statusMessage} (KV-forking older turns on idle GPU so ${targetPct}% swap is 0ms)`,
			tone: "accent",
			activeOnGpu: true,
		};
	}
	if (bg.prewarmInFlight) {
		const statusMessage = `gpu pre-warming KV while ${tool} runs`;
		return {
			statusMessage,
			badgeLabel: "GPU PREWARM",
			liveInsight: `[TOOL: ${tool}] ${statusMessage} (parking dual NVFP4 branch for sub-second cutover)`,
			tone: "mdLink",
			activeOnGpu: true,
		};
	}
	if (bg.staged && bg.prewarmed) {
		return {
			statusMessage: "compaction staged (0ms swap ready)",
			badgeLabel: "KV READY",
			liveInsight: `[TOOL: ${tool}] GPU idle · compacted KV staged & pre-warmed while ${tool} runs (0ms swap ready at ${targetPct}%)`,
			tone: "muted",
			activeOnGpu: false,
		};
	}
	if (bg.staged) {
		return {
			statusMessage: "checkpoint staged (/compact 0ms)",
			badgeLabel: "STAGE READY",
			liveInsight: `[TOOL: ${tool}] Rolling checkpoint staged on idle GPU while ${tool} runs (live KV cached in VRAM; ${targetPct}% swap pre-staged)`,
			tone: "muted",
			activeOnGpu: false,
		};
	}
	return undefined;
}

export interface LiveLearningContext {
	phase: "idle" | "prefill" | "thinking" | "streaming" | "tool";
	elapsedMs?: number;
	estTokens?: number;
	liveTokPerSec?: number;
	activeToolName?: string;
	contextTokens?: number;
	contextWindow?: number;
	bgCompaction?: BackgroundCompactionUiState;
}

/**
 * Build a concise, beginner-friendly 1-line educational insight that narrates what the GPU is doing
 * LIVE during prefill / thinking / streaming / tool execution, and highlights real post-turn metrics
 * (KV cache reuse, DFlash-2 speculative boost, Prefill vs Decode gap, Thinking split) once idle.
 */
export function buildLearningMicroInsight(
	metrics: TurnMetrics | undefined,
	turnIndex: number,
	live?: LiveLearningContext,
): string {
	// Live phase narration while a turn is actively running!
	if (live && live.phase !== "idle") {
		const elapsedSec = Math.max(0, Math.floor((live.elapsedMs ?? 0) / 1000));
		if (live.phase === "prefill") {
			if (elapsedSec < 3) {
				return "[PREFILL] GPU is encoding your prompt in parallel across Tensor Cores & checking the KV prefix cache";
			}
			return `[PREFILL ${formatDurationCompact(live.elapsedMs ?? 0)}] Large uncached prompt — Tensor Cores are computing K/V attention vectors for every new token`;
		}
		if (live.phase === "tool") {
			const tool = live.activeToolName ?? "tool";
			const bgUi = formatToolBgCompactionStatus(tool, live.bgCompaction);
			if (bgUi) return bgUi.liveInsight;
			const kvPrefixNote =
				live.contextTokens && live.contextTokens > 0
					? `${formatCompactCount(live.contextTokens)} KV cached in VRAM`
					: "Live KV cached in VRAM";
			return `[TOOL: ${tool}] ${kvPrefixNote} while host runs ${tool}; tool output returns to Prefill next`;
		}
		if (live.phase === "thinking") {
			const tokStr = live.estTokens ? `~${formatCompactCount(live.estTokens)} tok` : "tokens";
			const tpsStr = live.liveTokPerSec && live.liveTokPerSec > 0 ? ` @ ${live.liveTokPerSec.toFixed(1)} t/s` : "";
			const liveLessons = [
				`[THINK] Generating private reasoning scratchpad (${tokStr}${tpsStr}) before writing your final reply`,
				`[DECODE PHYSICS] Each GPU pass streams ~30 GiB of FP8 weights from RAM — that memory bandwidth caps decode speed`,
				`[SPECULATIVE] DFlash-2's tiny 5L drafter guesses ahead while 30B FP8 verifies in 1 pass (100% lossless speedup)`,
				`[EFFORT] Reasoning tokens cost full decode time (${tokStr} so far) — try @low/@med on quick turns or Option+M to steer`,
			];
			// Rotate smoothly every 10 seconds during long thinking passes
			const slot = Math.floor(elapsedSec / 10) % liveLessons.length;
			return liveLessons[slot];
		}
		if (live.phase === "streaming") {
			const tokStr = live.estTokens ? `~${formatCompactCount(live.estTokens)} tok` : "tokens";
			const tpsStr = live.liveTokPerSec && live.liveTokPerSec > 0 ? ` @ ${live.liveTokPerSec.toFixed(1)} t/s` : "";
			const streamLessons = [
				`[STREAM] Decoding visible reply 1 step at a time (${tokStr}${tpsStr}) — every token appends to the KV cache`,
				`[ATTENTION] Each new token attends across every earlier token's cached Key/Value vectors in the context window`,
			];
			const slot = Math.floor(elapsedSec / 10) % streamLessons.length;
			return streamLessons[slot];
		}
	}

	if (live?.bgCompaction?.inFlight) {
		const targetPct = live.bgCompaction.autoCompactPercent || 70;
		return `[BG COMPACT] GPU silently KV-forking older turns while idle (${targetPct}% auto-compact swaps in 0ms; typing yields instantly)`;
	}
	if (live?.bgCompaction?.prewarmInFlight) {
		return "[BG PREWARM] GPU pre-warming compacted NVFP4 branch in unified RAM (typing yields in <1ms with 100% live KV intact)";
	}

	if (!metrics) {
		return "How LLMs work: 1) Prefill reads your prompt in parallel  2) Decode streams tokens via GPU RAM";
	}

	const candidates: string[] = [];
	const promptTotal = metrics.promptNew + metrics.promptReused;

	// 1. KV Prefix Cache hit (or cold miss)
	if (metrics.kvHitRate !== undefined && promptTotal > 0) {
		if (metrics.kvHitRate >= 70 && metrics.promptReused >= 64) {
			const displayKv = metrics.kvHitRate > 99 && metrics.kvHitRate < 100 ? 99 : Math.round(metrics.kvHitRate);
			const savedNote =
				metrics.estPrefillSavedMs && metrics.estPrefillSavedMs >= 250
					? ` (~${formatDurationCompact(metrics.estPrefillSavedMs)} prefill saved)`
					: "";
			candidates.push(
				`KV Cache ${displayKv}% hit: reused ${formatCompactCount(metrics.promptReused)} tokens in RAM, computed only ${formatCompactCount(metrics.promptNew)} new${savedNote}`,
			);
		} else if (metrics.kvHitRate < 35 && metrics.promptNew >= 256) {
			candidates.push(
				`Cold Prefill (${metrics.kvHitRate.toFixed(0)}% KV reuse): GPU encoded ${formatCompactCount(metrics.promptNew)} tokens from scratch; next turn reuses them`,
			);
		}
	}

	// 2. Speculative Decoding (DFlash-2)
	if (metrics.dflashTokPerRound !== undefined && metrics.dflashTokPerRound >= 1.3 && (metrics.dflashRounds ?? 0) > 0) {
		const roundMs =
			metrics.decodeMs &&
			metrics.dflashRounds &&
			metrics.dflashRounds + (metrics.lookupRounds ?? 0) + (metrics.plainSteps ?? 0) > 0
				? metrics.decodeMs / (metrics.dflashRounds + (metrics.lookupRounds ?? 0) + (metrics.plainSteps ?? 0))
				: undefined;
		const passNote = roundMs ? ` (~${Math.round(roundMs)}ms GPU pass)` : "";
		candidates.push(
			`Speculative Decode (DFlash-2): tiny 5L drafter guessed ${metrics.dflashTokPerRound.toFixed(2)} tok/pass${passNote} — 100% lossless speedup`,
		);
	}

	// 3. Prompt Lookup hit (verbatim copy from context)
	if ((metrics.lookupAccepted ?? 0) >= 8) {
		candidates.push(
			`Prompt Lookup copied ${formatCompactCount(metrics.lookupAccepted!)} verbatim tokens straight from context for free (zero draft cost)`,
		);
	}

	// 4. Prefill vs Decode physics (Compute-bound vs Memory-bandwidth-bound)
	if (
		metrics.prefillTokPerSec !== undefined &&
		metrics.prefillTokPerSec >= 100 &&
		metrics.decodeTokPerSec !== undefined &&
		metrics.decodeTokPerSec > 0
	) {
		const ratio = Math.round(metrics.prefillTokPerSec / metrics.decodeTokPerSec);
		const ratioNote = ratio >= 5 ? ` (${ratio}x faster!)` : "";
		candidates.push(
			`Prefill ${formatCompactCount(metrics.prefillTokPerSec)} t/s (parallel math) vs Decode ${metrics.decodeTokPerSec.toFixed(1)} t/s (GPU RAM bandwidth)${ratioNote}`,
		);
	}

	// 5. Reasoning vs Answer token split
	if (metrics.reasoningTokens > 0 && metrics.predictedTokens > 0) {
		const thinkPct = Math.round((metrics.reasoningTokens / metrics.predictedTokens) * 100);
		if (thinkPct >= 65) {
			candidates.push(
				`Thinking split: ${thinkPct}% private reasoning (${formatCompactCount(metrics.reasoningTokens)} tok) vs ${100 - thinkPct}% reply — use @low/@med for fast turns`,
			);
		} else {
			candidates.push(
				`Reasoning tokens: ${formatCompactCount(metrics.reasoningTokens)} private scratchpad + ${formatCompactCount(metrics.answerTokens)} visible reply tokens`,
			);
		}
	}

	// 6. Roofline memory-bandwidth utilization (GB/s vs peak)
	const arch = resolveModelArchSpec(metrics.modelId, {
		targetWeightBytes: metrics.targetWeightBytes,
		dflashWeightBytes: metrics.dflashWeightBytes,
		kvCacheFormat: metrics.kvCacheFormat,
	});
	const roofline = arch ? computeRooflineStats(metrics, arch) : undefined;
	if (roofline && arch && roofline.impliedMinSpecMultiplier === undefined) {
		const utilPct = Math.min(100, Math.round(roofline.bandwidthUtilPct));
		candidates.push(
			`Roofline: ${roofline.achievedBandwidthGBs.toFixed(0)}/${arch.hwPeakBandwidthGBs} GB/s (${utilPct}% GPU RAM BW · ${roofline.decodeArithmeticIntensity.toFixed(1)} FLOP/B = memory-bound)`,
		);
	}

	// 7. Exact KV memory & hybrid attention scaling
	if (arch && metrics.contextTokens && metrics.contextTokens >= 4000) {
		const kv = computeKvMemoryStats(arch, metrics.contextTokens);
		candidates.push(
			`KV RAM: ${formatMemBytes(kv.kvTotalBytes)} (${(kv.kvBytesPerFullTok / 1024).toFixed(2)} KB/tok in ${arch.kvFormatLabel} · ${kv.compressionVsFullBf16.toFixed(1)}x smaller than full BF16)`,
		);
	}

	// 8. Speculative geometric acceptance rate α
	if (
		metrics.dflashAlpha !== undefined &&
		metrics.dflashTokPerRound !== undefined &&
		metrics.dflashTokPerRound >= 1.3
	) {
		candidates.push(
			`DFlash math: α=${(metrics.dflashAlpha * 100).toFixed(0)}% per-token accept → (1−α^(k+1))/(1−α) = ${metrics.dflashTokPerRound.toFixed(2)} tok/pass`,
		);
	}

	// 9. BPE tokenizer compression ratio
	if (metrics.bpeCharsPerToken !== undefined && metrics.predictedTokens >= 24) {
		candidates.push(
			`BPE efficiency: ${metrics.bpeCharsPerToken.toFixed(2)} chars/tok across ${formatCompactCount(metrics.predictedTokens)} output tokens (prose ~4.2, code/JSON ~2.8-3.4)`,
		);
	}

	// 10. Token Entropy H = -Σ p log₂ p / GPU Softmax confidence
	if (metrics.meanEntropyBits !== undefined && (metrics.entropyTokenCount ?? 0) >= 8) {
		const ppl = 2 ** Math.min(10, metrics.meanEntropyBits);
		const confPart = metrics.meanTop1Prob !== undefined ? ` · avg p=${(metrics.meanTop1Prob * 100).toFixed(0)}%` : "";
		const detPart = metrics.highConfPct !== undefined ? ` (${Math.round(metrics.highConfPct)}% deterministic)` : "";
		const hLabel = metrics.entropySource === "logprobs" ? "Entropy H" : "Surprisal H";
		candidates.push(
			`${hLabel}=${metrics.meanEntropyBits.toFixed(2)} bits/tok (PPL ${ppl.toFixed(2)}${confPart})${detPart}`,
		);
	}

	// 11. Context attention growth
	if (metrics.contextTokens && metrics.contextWindow && metrics.contextTokens >= 24_000) {
		const pct = ((metrics.contextTokens / metrics.contextWindow) * 100).toFixed(0);
		candidates.push(
			`Context ${formatCompactCount(metrics.contextTokens)}/${formatCompactCount(metrics.contextWindow)} (${pct}%): every new token attends across all cached KV vectors — /prune inspects bloat`,
		);
	}

	if (candidates.length === 0) {
		if (metrics.decodeTokPerSec && metrics.decodeTokPerSec > 0) {
			return `Decoded ${formatCompactCount(metrics.predictedTokens)} tokens at ${metrics.decodeTokPerSec.toFixed(1)} t/s (1 GPU forward pass reads ~30GB of model weights)`;
		}
		return "How LLMs work: Prefill reads prompts in parallel; Decode generates token-by-token from GPU RAM";
	}

	const idx = Math.abs(turnIndex) % candidates.length;
	return candidates[idx];
}

export type ExplainTabId = "worklog" | "turn" | "kv" | "speed" | "spec" | "think" | "context" | "compact" | "math";

export interface ExplainTabMeta {
	id: ExplainTabId;
	key: string;
	label: string;
	shortDesc: string;
}

export const EXPLAIN_TABS: ReadonlyArray<ExplainTabMeta> = [
	{
		id: "worklog",
		key: "1",
		label: "Worklog",
		shortDesc: "Timestamped chronological feed of live phases, compactions & lessons",
	},
	{ id: "turn", key: "2", label: "Turn", shortDesc: "Live X-Ray of your most recent turn" },
	{ id: "kv", key: "3", label: "KV", shortDesc: "KV prefix reuse, exact RAM bytes & hybrid attention" },
	{ id: "speed", key: "4", label: "Speed", shortDesc: "Prefill vs Decode & Roofline memory bandwidth" },
	{ id: "spec", key: "5", label: "DFlash", shortDesc: "Speculative decoding α math & slot survival curve" },
	{ id: "think", key: "6", label: "Think", shortDesc: "Reasoning scratchpad vs answer tokens" },
	{ id: "context", key: "7", label: "Context", shortDesc: "Context window, O(N)/O(N²) scaling & /prune" },
	{
		id: "compact",
		key: "8",
		label: "Compact",
		shortDesc: "Exactly what /compact & 70% auto-compact do under the hood",
	},
	{ id: "math", key: "9", label: "Math", shortDesc: "Roofline GB/s, KV bytes, DFlash α, BPE chars/tok & Entropy H" },
];

export function resolveExplainTabId(topic?: string): ExplainTabId {
	const t = (topic ?? "").trim().toLowerCase();
	if (!t || t === "worklog" || t === "log" || t === "timeline" || t === "history" || t === "1") return "worklog";
	if (t === "turn" || t === "last" || t === "xray" || t === "summary" || t === "2") return "turn";
	if (t === "kv" || t === "cache" || t === "prefix" || t === "3") return "kv";
	if (t === "speed" || t === "prefill" || t === "decode" || t === "bandwidth" || t === "ttft" || t === "4")
		return "speed";
	if (t === "spec" || t === "dflash" || t === "speculative" || t === "lookup" || t === "alpha" || t === "5")
		return "spec";
	if (t === "think" || t === "thinking" || t === "reasoning" || t === "effort" || t === "6") return "think";
	if (t === "context" || t === "ctx" || t === "attention" || t === "prune" || t === "7") return "context";
	if (t === "compact" || t === "compaction" || t === "summarize" || t === "8") return "compact";
	if (t === "math" || t === "physics" || t === "roofline" || t === "entropy" || t === "bpe" || t === "9")
		return "math";
	return "worklog";
}

export interface CompactionExplainInfo {
	autoCompactPercent: number;
	keepRecentTokens: number;
	watchdogMode?: WatchdogMode;
	sessionTotalIn?: number;
	sessionTotalOut?: number;
	sessionTotalCacheRead?: number;
	contextTokens?: number;
	contextWindow?: number;
	lastCompaction?: {
		timestampMs: number;
		reason: "manual" | "auto" | "threshold" | "overflow";
		tokensBefore: number;
		tokensAfter?: number;
		durationMs?: number;
	};
}

export interface ExplainTabView {
	title: string;
	lines: string[];
}

export function buildExplainTabContent(
	tabId: ExplainTabId,
	m: TurnMetrics | undefined,
	compactInfo?: CompactionExplainInfo,
): ExplainTabView {
	if (tabId === "turn") {
		if (!m) {
			return {
				title: "LIVE TURN X-RAY (waiting for your first message)",
				lines: [
					"Send any prompt and this X-Ray lights up with real measurements from your GPU:",
					"",
					"  1. KV Prefix Cache   How much of the conversation was reused vs re-read",
					"  2. Prefill vs Decode Parallel prompt speed (~1,600 t/s) vs streaming speed (~25 t/s)",
					"  3. Speculative Boost How many tokens DFlash-2 guessed per 30B FP8 forward pass",
					"  4. Thinking Split    Private reasoning tokens vs visible answer tokens",
					"  5. Context & Compact How full the attention window is & when /compact triggers",
					"",
					"Tip: Use arrow keys (←/→), Tab, or keys 1-9 to browse Worklog, Math & every LLM concept now.",
				],
			};
		}

		const promptTotal = m.promptNew + m.promptReused;
		const kvPct = m.kvHitRate ?? (promptTotal > 0 ? (m.promptReused / promptTotal) * 100 : 0);
		const kvBar = renderContextBar(kvPct / 100, 12);
		const thinkPct = m.predictedTokens > 0 ? (m.reasoningTokens / m.predictedTokens) * 100 : 0;
		const thinkBar = renderContextBar(thinkPct / 100, 12);
		const ctxPct = m.contextWindow && m.contextTokens ? (m.contextTokens / m.contextWindow) * 100 : 0;
		const ctxBar = renderContextBar(ctxPct / 100, 12);

		const lines: string[] = [
			`Model: ${m.modelId}   TTFT: ${m.ttftMs !== undefined ? formatDurationCompact(m.ttftMs) : "n/a"}   Generated: ${formatCompactCount(m.predictedTokens)} tok`,
			"",
			`KV Prefix Cache   [${kvBar}] ${kvPct.toFixed(1)}%   (${formatCompactCount(m.promptReused)} reused / ${formatCompactCount(m.promptNew)} newly computed)`,
		];
		if (m.estPrefillSavedMs !== undefined && m.estPrefillSavedMs >= 100) {
			lines.push(
				`                  Saved ~${formatDurationCompact(m.estPrefillSavedMs)} of GPU prefill time by reusing cached prompt memory.`,
			);
		}
		lines.push(
			`Prefill / Decode  Prefill: ${m.prefillTokPerSec ? `${formatCompactCount(m.prefillTokPerSec)} tok/s` : "n/a"} (${m.prefillMs !== undefined ? formatDurationCompact(m.prefillMs) : "n/a"})   Decode: ${m.decodeTokPerSec ? `${m.decodeTokPerSec.toFixed(1)} tok/s` : "n/a"} (${m.decodeMs !== undefined ? formatDurationCompact(m.decodeMs) : "n/a"})`,
		);
		if (m.dflashTokPerRound !== undefined && (m.dflashRounds ?? 0) > 0) {
			const lookupStr = (m.lookupAccepted ?? 0) > 0 ? ` + ${m.lookupAccepted} Prompt Lookup tokens` : "";
			lines.push(
				`Speculative Boost DFlash-2 averaged ${m.dflashTokPerRound.toFixed(2)} tok/pass across ${m.dflashRounds} GPU passes${lookupStr} (100% lossless)`,
			);
		}
		if (m.reasoningTokens > 0) {
			lines.push(
				`Thinking vs Reply [${thinkBar}] ${thinkPct.toFixed(0)}% thinking (${formatCompactCount(m.reasoningTokens)} think / ${formatCompactCount(m.answerTokens)} answer)`,
			);
		}
		if (m.contextWindow && m.contextTokens !== undefined) {
			lines.push(
				`Context Window    [${ctxBar}] ${formatCompactCount(m.contextTokens)}/${formatCompactCount(m.contextWindow)} (${ctxPct.toFixed(1)}%)`,
			);
		}
		if (compactInfo && ((compactInfo.sessionTotalIn ?? 0) > 0 || (compactInfo.sessionTotalOut ?? 0) > 0)) {
			const ioParts = [
				`↑${formatCompactCount(compactInfo.sessionTotalIn ?? 0)} in`,
				`↓${formatCompactCount(compactInfo.sessionTotalOut ?? 0)} out`,
			];
			if ((compactInfo.sessionTotalCacheRead ?? 0) > 0) {
				ioParts.push(`R${formatCompactCount(compactInfo.sessionTotalCacheRead ?? 0)} cached`);
			}
			const autoStr =
				compactInfo.autoCompactPercent > 0 ? `auto-compact ${compactInfo.autoCompactPercent}%` : "auto-compact off";
			const wdStr = compactInfo.watchdogMode ? `watchdog ${compactInfo.watchdogMode}` : "";
			lines.push(`Session Totals    ${ioParts.join(" · ")}   (${[autoStr, wdStr].filter(Boolean).join(" · ")})`);
		}
		const arch = resolveModelArchSpec(m.modelId, {
			targetWeightBytes: m.targetWeightBytes,
			dflashWeightBytes: m.dflashWeightBytes,
			kvCacheFormat: m.kvCacheFormat,
		});
		const roofline = arch ? computeRooflineStats(m, arch) : undefined;
		if (roofline && arch) {
			if (roofline.impliedMinSpecMultiplier !== undefined) {
				lines.push(
					`Roofline GPU BW   ≥${roofline.impliedMinSpecMultiplier.toFixed(1)}x speculative boost above ${arch.hwPeakBandwidthGBs} GB/s single-pass wall (${formatMemBytes(roofline.kvStats.kvTotalBytes)} KV)`,
				);
			} else {
				const bwBar = renderContextBar(Math.min(1, roofline.bandwidthUtilPct / 100), 12);
				lines.push(
					`Roofline GPU BW   [${bwBar}] ${roofline.achievedBandwidthGBs.toFixed(0)}/${arch.hwPeakBandwidthGBs} GB/s (${Math.min(100, roofline.bandwidthUtilPct).toFixed(0)}% BW · ${roofline.passesPerSec.toFixed(1)} pass/s · ${formatMemBytes(roofline.kvStats.kvTotalBytes)} KV)`,
				);
			}
		}
		if (m.bpeCharsPerToken !== undefined || m.meanEntropyBits !== undefined) {
			const extras: string[] = [];
			if (m.bpeCharsPerToken !== undefined) {
				extras.push(`BPE ${m.bpeCharsPerToken.toFixed(2)} chars/tok`);
			}
			if (m.dflashAlpha !== undefined) {
				extras.push(`DFlash α=${(m.dflashAlpha * 100).toFixed(0)}%`);
			}
			if (m.meanEntropyBits !== undefined) {
				const ppl = 2 ** Math.min(10, m.meanEntropyBits);
				extras.push(`H=${m.meanEntropyBits.toFixed(2)} bits (PPL ${ppl.toFixed(2)})`);
			}
			if (extras.length > 0) {
				lines.push(`Math Signals      ${extras.join("   ·   ")}`);
			}
		}
		lines.push("");
		lines.push("Press 1 for Worklog, 9 for full Math & Physics breakdown, or 3-8 / ←/→ to explore.");
		return { title: "LIVE TURN X-RAY", lines };
	}

	if (tabId === "worklog") {
		return {
			title: "CHRONOLOGICAL WORKLOG",
			lines: [
				"Every GPU phase, tool run, turn metric, and educational blurb is recorded here sequentially",
				"with HH:MM:SS timestamps so you can review anything that streamed by too fast.",
			],
		};
	}

	if (tabId === "kv") {
		const live = m
			? `Last turn: ${formatCompactCount(m.promptReused)} tokens reused + ${formatCompactCount(m.promptNew)} new (${(m.kvHitRate ?? 0).toFixed(1)}% hit${m.estPrefillSavedMs ? `, ~${formatDurationCompact(m.estPrefillSavedMs)} saved` : ""}).`
			: "After your first follow-up turn, watch KV % jump from 0% to 95-99%.";
		return {
			title: "KV PREFIX CACHE — WHY FOLLOW-UPS FEEL INSTANT",
			lines: [
				live,
				"",
				"What is it?",
				"  Transformers don't re-read your whole chat every turn. For every token processed,",
				"  each attention layer saves two small vectors in memory: a Key (K) and a Value (V).",
				"  When your next message keeps the exact same conversation prefix, PGX reuses those",
				"  saved KV tensors straight from RAM/disk and only encodes the brand-new tokens.",
				"",
				"What breaks a KV cache hit?",
				"  - Starting a fresh session (/new or /clear) or switching models (/model)",
				"  - Editing an earlier message or rewinding (/prune, /rewind) — prefix diverges there",
				"  - Changing system prompts or tool definitions mid-session (PorkiPi keeps them fixed!)",
				"",
				"Why it matters on PGX:",
				"  At ~1,650 tok/s prefill, a 30k-token chat takes ~18s cold vs ~0.05s at 99.9% KV hit.",
			],
		};
	}

	if (tabId === "speed") {
		const live = m
			? `Last turn: Prefill ${m.prefillTokPerSec ? `${formatCompactCount(m.prefillTokPerSec)} tok/s` : "n/a"} vs Decode ${m.decodeTokPerSec ? `${m.decodeTokPerSec.toFixed(1)} tok/s` : "n/a"} (TTFT ${m.ttftMs !== undefined ? formatDurationCompact(m.ttftMs) : "n/a"}).`
			: "Typical PGX FP8 numbers: Prefill ~1,650 tok/s vs Decode ~25 tok/s (~65x difference!).";
		return {
			title: "PREFILL VS DECODE — THE TWO SPEEDS OF AN LLM",
			lines: [
				live,
				"",
				"1. Prefill (reading your prompt) = COMPUTE-BOUND (fast: ~1,600+ tok/s)",
				"   All new prompt tokens are known up front, so the GPU packs them into one giant",
				"   matrix multiply across Tensor Cores. Every weight read serves hundreds of tokens.",
				"",
				"2. Decode (writing the reply) = MEMORY-BANDWIDTH-BOUND (slower: ~25 tok/s)",
				"   Each next token depends on the previous one, so the GPU must stream ALL ~30 GiB",
				"   of FP8 model weights from unified LPDDR5X RAM for every single forward pass!",
				"   Math: ~238 GB/s real GB10 bandwidth / ~31 GiB per pass = ~7.7 passes/sec.",
				"",
				"TTFT (Time To First Token):",
				"   TTFT = tokenization + Prefill + 1st decode pass. High KV cache = tiny TTFT!",
			],
		};
	}

	if (tabId === "spec") {
		const live =
			m && m.dflashTokPerRound !== undefined
				? `Last turn: DFlash-2 achieved ${m.dflashTokPerRound.toFixed(2)} tok/pass across ${m.dflashRounds ?? 0} passes (${m.dflashAccepted ?? 0} draft hits${(m.lookupAccepted ?? 0) > 0 ? `, +${m.lookupAccepted} Prompt Lookup hits` : ""}).`
				: "Typical PGX Muse FP8: ~7.7 passes/s x ~3.3 tok/pass = ~25 tok/s (3.3x faster than naive decode!).";
		return {
			title: "SPECULATIVE DECODING (DFLASH-2 & PROMPT LOOKUP)",
			lines: [
				live,
				"",
				"How do you beat the ~7.7 passes/sec memory-bandwidth wall with ZERO quality loss?",
				"  1. Draft: A tiny 5-layer assistant model (DFlash-2, 1.8 GiB) quickly guesses",
				"     several upcoming tokens in a row (or Prompt Lookup copies verbatim code from context).",
				"  2. Verify: The full 30B FP8 model checks ALL guessed tokens in ONE single parallel",
				"     forward pass (nearly the same ~128ms cost as checking 1 token!).",
				"  3. Exact Accept/Reject: Any token matching the 30B model's true probability",
				"     distribution is kept; on the first mismatch, the 30B model emits its exact token.",
				"",
				"Result: Mathematically 100% identical output quality, ~3-5x faster streaming!",
				"  Code syntax, JSON tool calls, and edits accept more drafts than creative prose.",
			],
		};
	}

	if (tabId === "think") {
		const live =
			m && m.predictedTokens > 0
				? `Last turn: ${formatCompactCount(m.reasoningTokens)} thinking tokens (${Math.round((m.reasoningTokens / m.predictedTokens) * 100)}%) + ${formatCompactCount(m.answerTokens)} answer tokens.`
				: "Reasoning models generate private chain-of-thought tokens before writing your reply.";
		return {
			title: "THINKING TOKENS & EFFORT (/effort, @low/@med)",
			lines: [
				live,
				"",
				"What are thinking tokens?",
				"  Before answering, Muse writes into a hidden reasoning scratchpad to plan edits,",
				"  check edge cases, and catch bugs. Every thinking token still costs full decode",
				"  bandwidth (~25 tok/s), so 3,000 thinking tokens takes ~2 minutes before answering.",
				"",
				"How to steer depth vs speed in PorkiPi:",
				"  - /effort low|med|high|xhigh   Switch reasoning effort for the session",
				"  - @low <prompt> / @med <prompt> Override effort for ONE turn (auto-restores after!)",
				"  - Ctrl+T                       Toggle hidden/visible thinking blocks in chat",
				"  - Option+M                     Force-push a steering/queued message immediately",
			],
		};
	}

	if (tabId === "math") {
		const arch = resolveModelArchSpec(m?.modelId ?? "pgx/muse-glimmer-1.5", {
			targetWeightBytes: m?.targetWeightBytes,
			dflashWeightBytes: m?.dflashWeightBytes,
			kvCacheFormat: m?.kvCacheFormat,
		});
		const ctxTok = compactInfo?.contextTokens ?? m?.contextTokens ?? (m ? m.promptNew + m.promptReused : 0);
		const roofline = m && arch ? computeRooflineStats(m, arch) : undefined;
		const kv = arch ? computeKvMemoryStats(arch, ctxTok) : undefined;
		const lines: string[] = [];

		// 1. Roofline & Memory Bandwidth
		if (roofline && arch) {
			if (roofline.impliedMinSpecMultiplier !== undefined) {
				const rawCap = arch.hwPeakBandwidthGBs / ((arch.targetWeightBytes + roofline.kvStats.kvTotalBytes) / 1e9);
				lines.push(
					`1. Roofline BW    Decode ${m?.decodeTokPerSec?.toFixed(1)} t/s exceeds ~${rawCap.toFixed(1)} t/s raw ${arch.hwLabel} ceiling → ≥${roofline.impliedMinSpecMultiplier.toFixed(1)}x speculative boost`,
				);
				lines.push("   Reload PGX glimmer once idle to stream exact pass/s, GB/s, DFlash α & GPU softmax entropy.");
			} else {
				const bwBar = renderContextBar(Math.min(1, roofline.bandwidthUtilPct / 100), 10);
				const prefillPart =
					roofline.prefillTflops !== undefined
						? ` · Prefill ~${roofline.prefillTflops.toFixed(0)} TFLOP/s (compute-bound)`
						: "";
				lines.push(
					`1. Roofline BW    [${bwBar}] ${roofline.achievedBandwidthGBs.toFixed(1)} / ${arch.hwPeakBandwidthGBs} GB/s (${Math.min(100, roofline.bandwidthUtilPct).toFixed(0)}% of ${arch.hwLabel})`,
				);
				lines.push(
					`   (${(roofline.bytesPerPass / 1e9).toFixed(2)} GB/pass × ${roofline.passesPerSec.toFixed(2)} pass/s) · Decode AI=${roofline.decodeArithmeticIntensity.toFixed(1)} FLOP/B (RAM-bound)${prefillPart}`,
				);
			}
		} else {
			lines.push("1. Roofline BW    (weights + KV bytes) × passes/s vs GB10 273 GB/s peak (send a turn to measure)");
			lines.push("   Decode reads ~31.3 GB weights per pass (AI ≈ 2–8 FLOP/B, RAM-bound); Prefill is FLOP-bound.");
		}

		// 2. KV Cache Memory & Attention Scaling
		if (kv && arch) {
			const gflopsPerTok = kv.decodeAttnFlopsPerTok / 1e9;
			const hybridDesc =
				arch.swaLayers > 0
					? `${arch.fullAttnLayers} full + ${arch.swaLayers} SWA(W=${arch.slidingWindow})`
					: arch.linearAttnLayers > 0
						? `${arch.fullAttnLayers} full + ${arch.linearAttnLayers} linear`
						: `${arch.fullAttnLayers} full`;
			lines.push(
				`2. KV & Attention ${formatMemBytes(kv.kvTotalBytes)} active KV at ${formatCompactCount(kv.contextTokens)} tok (${(kv.kvBytesPerFullTok / 1024).toFixed(2)} KiB/tok · ${arch.kvFormatLabel} · ${kv.compressionVsFullBf16.toFixed(1)}x vs full BF16)`,
			);
			lines.push(
				`   2·L·H_kv·d·N·b (${hybridDesc}, H_kv=${arch.kvHeads}, d=${arch.headDim}) · Decode O(N)=${gflopsPerTok.toFixed(2)} GFLOP/tok · Prefill O(N²)=${kv.prefillQuadraticRatio >= 10 ? `${Math.round(kv.prefillQuadraticRatio).toLocaleString()}x` : `${kv.prefillQuadraticRatio.toFixed(1)}x`} vs 1k`,
			);
		} else {
			lines.push("2. KV & Attention Exact KV = 2·L·H_kv·d·N·b · Decode scans O(N) KV/tok; Prefill scales O(N²).");
		}

		// 3. Speculative Decoding Geometric Math
		if (m && m.dflashTokPerRound !== undefined && (m.dflashRounds ?? 0) > 0) {
			const meanK = m.dflashDrafted && m.dflashRounds ? m.dflashDrafted / m.dflashRounds : 5;
			const alpha = m.dflashAlpha ?? solveSpeculativeAlpha(m.dflashTokPerRound, meanK);
			const alphaStr = alpha !== undefined ? `α=${(alpha * 100).toFixed(1)}%` : "α=n/a";
			let slotStr = "";
			const dfR = m.dflashRounds ?? 0;
			const slotDenom = Math.max(dfR, m.specRounds ?? dfR + (m.lookupRounds ?? 0));
			if (m.acceptedPerPosition && m.acceptedPerPosition.length > 0 && slotDenom > 0) {
				const topSlots = m.acceptedPerPosition
					.slice(0, 6)
					.map((c, idx) => `p${idx + 1}:${Math.min(100, Math.round((c / slotDenom) * 100))}%`)
					.join(" ");
				slotStr = ` · Slots [${topSlots}]`;
			}
			lines.push(
				`3. DFlash α Math  ${alphaStr} (avg k=${meanK.toFixed(1)}) → (1−α^(k+1))/(1−α) = ${m.dflashTokPerRound.toFixed(2)} tok/pass (${m.dflashTokPerRound.toFixed(2)}x vs 1-tok pass)`,
			);
			if (m.dflashThinkTokPerRound !== undefined || m.dflashVisTokPerRound !== undefined) {
				const thPart =
					m.dflashThinkTokPerRound !== undefined
						? `think ${m.dflashThinkTokPerRound.toFixed(2)}x${m.dflashThinkAlpha !== undefined ? ` (α=${(m.dflashThinkAlpha * 100).toFixed(0)}%)` : ""}`
						: undefined;
				const visPart =
					m.dflashVisTokPerRound !== undefined
						? `visible ${m.dflashVisTokPerRound.toFixed(2)}x${m.dflashVisAlpha !== undefined ? ` (α=${(m.dflashVisAlpha * 100).toFixed(0)}%)` : ""}`
						: undefined;
				lines.push(`   Span split: ${[thPart, visPart].filter(Boolean).join(" · ")}`);
			}
			if (slotStr) {
				lines.push(`   Empirical slot survival across ${slotDenom} speculative passes${slotStr}`);
			}
		} else {
			lines.push(
				"3. DFlash α Math  E[tok/pass] = (1 − α^(k+1)) / (1 − α) — geometric speedup over ~7.6 pass/s wall.",
			);
		}

		// 4. BPE Tokenization Efficiency
		if (m && m.bpeCharsPerToken !== undefined) {
			const splitParts: string[] = [];
			if (m.bpeThinkCharsPerToken !== undefined) splitParts.push(`think ${m.bpeThinkCharsPerToken.toFixed(2)}`);
			if (m.bpeAnswerCharsPerToken !== undefined) splitParts.push(`reply ${m.bpeAnswerCharsPerToken.toFixed(2)}`);
			const splitNote = splitParts.length > 0 ? ` (${splitParts.join(" · ")})` : "";
			lines.push(
				`4. BPE Tokenizer  ${m.bpeCharsPerToken.toFixed(2)} chars/tok${splitNote} across ${formatCompactCount(m.predictedTokens)} tokens (prose ~4.2, code/JSON ~2.8–3.4)`,
			);
		} else {
			lines.push(
				"4. BPE Tokenizer  Live chars/tok compression ratio (prose ~4.2 chars/tok vs dense code/JSON ~2.8–3.4).",
			);
		}

		// 5. Token Entropy & Confidence
		if (m && m.meanEntropyBits !== undefined && (m.entropyTokenCount ?? 0) > 0) {
			const ppl = 2 ** Math.min(10, m.meanEntropyBits);
			const label = m.entropySource === "logprobs" ? "Exact H = −Σ p log₂ p" : "GPU Softmax H = −log₂ p";
			const r2Part = m.meanRenyi2Bits !== undefined ? ` · Rényi H2=${m.meanRenyi2Bits.toFixed(2)}b` : "";
			const p1Part = m.meanTop1Prob !== undefined ? ` · avg p=${(m.meanTop1Prob * 100).toFixed(1)}%` : "";
			const splitPart =
				m.highConfPct !== undefined && m.uncertainPct !== undefined
					? ` · ${Math.round(m.highConfPct)}% deterministic (p≥.9) / ${Math.round(m.uncertainPct)}% branching (p<.5)`
					: "";
			lines.push(
				`5. Entropy & Conf ${label}: ${m.meanEntropyBits.toFixed(2)} bits/tok (PPL ${ppl.toFixed(2)}${p1Part}${r2Part})`,
			);
			if (splitPart) {
				lines.push(`   ${m.entropyTokenCount} sampled positions${splitPart}`);
			}
		} else {
			lines.push(
				"5. Entropy & Conf H = −Σ p log₂ p (bits/tok) & PPL = 2^H — activates on logprobs or next PGX glimmer reload.",
			);
		}

		return {
			title: "MATH & SYSTEMS ENGINEERING — ROOFLINE, KV, α, BPE & ENTROPY",
			lines,
		};
	}

	if (tabId === "compact") {
		const ctxWin = compactInfo?.contextWindow ?? m?.contextWindow;
		const ctxTok = compactInfo?.contextTokens ?? m?.contextTokens;
		const autoPct = compactInfo?.autoCompactPercent ?? DEFAULT_PORKIPI_CONFIG.autoCompactPercent;
		const keepTok = compactInfo?.keepRecentTokens ?? 20_000;
		const targetTok = ctxWin && autoPct > 0 ? Math.round((ctxWin * autoPct) / 100) : undefined;
		const curPct = ctxWin && ctxTok !== undefined ? (ctxTok / ctxWin) * 100 : undefined;
		const remainingTok =
			targetTok !== undefined && ctxTok !== undefined ? Math.max(0, targetTok - ctxTok) : undefined;

		const statusParts: string[] = [];
		if (autoPct > 0) {
			statusParts.push(
				`Auto-compact: ON at ${autoPct}% HUD${targetTok ? ` (~${formatCompactCount(targetTok)}/${formatCompactCount(ctxWin!)} tok)` : ""}`,
			);
		} else {
			statusParts.push("Auto-compact: OFF (run /porkipi compact 70 to enable)");
		}
		if (ctxTok !== undefined && curPct !== undefined) {
			statusParts.push(
				`Now: ${formatCompactCount(ctxTok)} (${curPct.toFixed(1)}%${remainingTok !== undefined && autoPct > 0 ? `, ~${formatCompactCount(remainingTok)} until auto` : ""})`,
			);
		}

		const lines: string[] = [statusParts.join("  ·  ")];
		if (compactInfo?.lastCompaction) {
			const lc = compactInfo.lastCompaction;
			const afterPart =
				lc.tokensAfter !== undefined
					? ` → ~${formatCompactCount(lc.tokensAfter)} tok (${Math.max(0, Math.round(((lc.tokensBefore - lc.tokensAfter) / Math.max(1, lc.tokensBefore)) * 100))}% smaller)`
					: "";
			const durPart = lc.durationMs !== undefined ? ` in ${formatDurationCompact(lc.durationMs)}` : "";
			lines.push(
				`Last compaction (${formatWorklogTime(lc.timestampMs)}, ${lc.reason}): ${formatCompactCount(lc.tokensBefore)} tok${afterPart}${durPart}.`,
			);
		}
		lines.push(
			"",
			"How Zero-Pause KV-Fork Compaction works (20% tool-downtime · 45% idle & pre-warm · 70% swap):",
			"  1. Tool-downtime & idle staging: Starting at 20% during bash/tool runs (and 45% while idle),",
			"     PorkiPi forks your live KV prefix with header-invariant suffix locking (99.8% KV reuse,",
			`     0 <think>/tool leaks) while keeping your newest ~${formatCompactCount(keepTok)} tokens verbatim.`,
			"  2. Dual-branch NVFP4 pre-warm: Parks the compacted branch beside your live session in",
			"     unified RAM; 128-tok chunked preemption yields in <1ms if you type or a tool exits.",
			"  3. Instant 0ms swap at auto-compact: Appends a non-destructive compaction node to the",
			"     session JSONL (raw history stays safe via /tree or /rewind) and cuts over immediately",
			"     with ~98.6% KV hit and sub-second Turn-1 TTFT (zero compaction stall).",
			"",
			"Controls: /compact [focus instructions] · /porkipi compact 70|off · Esc cancels mid-run · /prune rewinds.",
		);
		return {
			title: "COMPACTION (/compact & AUTO-COMPACT) — UNDER THE HOOD",
			lines,
		};
	}

	// tabId === "context"
	const live =
		m?.contextWindow && m.contextTokens !== undefined
			? `Current window: ${formatCompactCount(m.contextTokens)} / ${formatCompactCount(m.contextWindow)} tokens (${((m.contextTokens / m.contextWindow) * 100).toFixed(1)}% full).`
			: "Muse Glimmer 1.5 supports a 262,144-token context window stored in NVFP4 KV memory.";
	return {
		title: "CONTEXT WINDOW, ATTENTION & /prune",
		lines: [
			live,
			"",
			"What is the context window?",
			"  It's the model's entire working memory: tool schemas + your messages + tool outputs",
			"  + assistant replies. Nothing outside this window exists to the model.",
			"",
			"Why keeping context lean matters (especially on 30B local models):",
			"  - Attention reads the active KV cache on every single token generated.",
			"  - Giant unfiltered bash logs (50k chars) inflate memory and distract reasoning.",
			"  - PorkiPi automatically strips ANSI noise and trims huge tool outputs >16k chars",
			"    (spilling the full raw output to /tmp/porkipi-spill so the model can still read it).",
			"  - Run /prune to rewind heavy turns, or see tab 8 (Compact) for /compact & 70% auto-compact.",
		],
	};
}

export type WorklogKind =
	| "SESSION"
	| "PREFILL"
	| "THINK"
	| "STREAM"
	| "TOOL"
	| "TURN"
	| "LEARN"
	| "COMPACT"
	| "MODEL"
	| "EFFORT"
	| "GOAL"
	| "ALERT";

export interface WorklogEntry {
	timestampMs: number;
	kind: WorklogKind;
	text: string;
	dedupeKey?: string;
}

let cachedSystemOffset: { offsetMin: number; expiresAt: number } | undefined;

/**
 * Resolve the OS's true local UTC offset in minutes (e.g. -420 for UTC-7 / MST).
 * Uses `date +%z` on POSIX (cached 5 min) so modern OS tzdata changes (like BC's
 * 2026 America/Vancouver permanent UTC-7 switch) aren't overridden by an older ICU
 * tzdata table bundled inside Node.js.
 */
export function getSystemLocalOffsetMinutes(): number {
	const now = Date.now();
	if (cachedSystemOffset && now < cachedSystemOffset.expiresAt) {
		return cachedSystemOffset.offsetMin;
	}
	let offsetMin = -new Date(now).getTimezoneOffset();
	if (process.platform !== "win32") {
		try {
			const raw = execFileSync("date", ["+%z"], { encoding: "utf-8", timeout: 1000 }).trim();
			const m = /^([+-])(\d{2})(\d{2})$/.exec(raw);
			if (m) {
				const sign = m[1] === "-" ? -1 : 1;
				offsetMin = sign * (Number(m[2]) * 60 + Number(m[3]));
			}
		} catch {
			// Fall back to Node's Date offset
		}
	}
	cachedSystemOffset = { offsetMin, expiresAt: now + 5 * 60_000 };
	return offsetMin;
}

/** Shift a UTC epoch timestamp by the OS local offset so UTC getters yield true OS local wall-clock parts. */
export function toSystemLocalDateParts(timestampMs: number): {
	yyyy: number;
	mm: string;
	dd: string;
	hh: string;
	mi: string;
	ss: string;
} {
	const offsetMin = getSystemLocalOffsetMinutes();
	const shifted = new Date(timestampMs + offsetMin * 60_000);
	return {
		yyyy: shifted.getUTCFullYear(),
		mm: String(shifted.getUTCMonth() + 1).padStart(2, "0"),
		dd: String(shifted.getUTCDate()).padStart(2, "0"),
		hh: String(shifted.getUTCHours()).padStart(2, "0"),
		mi: String(shifted.getUTCMinutes()).padStart(2, "0"),
		ss: String(shifted.getUTCSeconds()).padStart(2, "0"),
	};
}

export function formatWorklogTime(timestampMs: number): string {
	const { hh, mi, ss } = toSystemLocalDateParts(timestampMs);
	return `${hh}:${mi}:${ss}`;
}

/**
 * Append a chronological entry to the worklog, suppressing immediate duplicates (e.g. from 250ms ticks)
 * and capping memory to `maxEntries`.
 */
export function appendWorklogEntry(entries: WorklogEntry[], entry: WorklogEntry, maxEntries = 500): boolean {
	const trimmed = entry.text.trim();
	if (!trimmed) return false;
	const prev = entries[entries.length - 1];
	if (prev) {
		if (entry.dedupeKey && prev.kind === entry.kind && prev.dedupeKey === entry.dedupeKey) {
			return false;
		}
		if (!entry.dedupeKey && prev.kind === entry.kind && prev.text === trimmed) {
			return false;
		}
	}
	entries.push({ ...entry, text: trimmed });
	if (entries.length > maxEntries) {
		entries.splice(0, entries.length - maxEntries);
	}
	return true;
}

/** Word-wrap a worklog line cleanly so educational insights never get clipped with ellipsis. */
export function wrapWorklogText(text: string, maxWidth: number): string[] {
	const safeWidth = Math.max(16, maxWidth);
	const normalized = text.replace(/\s+/g, " ").trim();
	if (normalized.length <= safeWidth) return [normalized];
	const out: string[] = [];
	let rest = normalized;
	while (rest.length > safeWidth) {
		let splitAt = rest.lastIndexOf(" ", safeWidth);
		if (splitAt < safeWidth * 0.45) splitAt = safeWidth;
		out.push(rest.slice(0, splitAt).trimEnd());
		rest = rest.slice(splitAt).trimStart();
	}
	if (rest.length > 0) out.push(rest);
	return out;
}

/** Format a rich single-line turn summary for the `/worklog` chronological feed. */
export function formatTurnSummaryLine(m: TurnMetrics): string {
	const parts: string[] = [];
	if (m.decodeTokPerSec && m.decodeTokPerSec > 0) {
		parts.push(`${m.decodeTokPerSec.toFixed(1)} t/s`);
	}
	if (m.dflashTokPerRound && m.dflashTokPerRound >= 1.1) {
		const alphaNote = m.dflashAlpha !== undefined ? ` α=${Math.round(m.dflashAlpha * 100)}%` : "";
		const spanNote =
			m.dflashThinkTokPerRound !== undefined && m.dflashVisTokPerRound !== undefined
				? ` (th ${m.dflashThinkTokPerRound.toFixed(1)}x / vis ${m.dflashVisTokPerRound.toFixed(1)}x)`
				: "";
		parts.push(`DFLASH ${m.dflashTokPerRound.toFixed(2)}x${alphaNote}${spanNote}`);
	}
	const arch = resolveModelArchSpec(m.modelId, {
		targetWeightBytes: m.targetWeightBytes,
		dflashWeightBytes: m.dflashWeightBytes,
		kvCacheFormat: m.kvCacheFormat,
	});
	const roofline = arch ? computeRooflineStats(m, arch) : undefined;
	if (roofline && arch && roofline.impliedMinSpecMultiplier === undefined) {
		parts.push(
			`${roofline.achievedBandwidthGBs.toFixed(0)}GB/s (${Math.min(100, Math.round(roofline.bandwidthUtilPct))}%)`,
		);
	}
	if (m.prefillTokPerSec && m.prefillTokPerSec >= 100 && m.promptNew >= 32) {
		parts.push(`PP ${formatCompactCount(m.prefillTokPerSec)}/s`);
	}
	if (m.ttftMs !== undefined) {
		parts.push(`TTFT ${formatDurationCompact(m.ttftMs)}`);
	}
	if (m.kvHitRate !== undefined) {
		const displayKv = m.kvHitRate > 99 && m.kvHitRate < 100 ? 99 : Math.round(m.kvHitRate);
		const pwNote = m.prewarmSource && m.prewarmOutcome ? `, pw=${m.prewarmSource}:${m.prewarmOutcome}` : "";
		parts.push(
			`KV ${displayKv}% (${formatCompactCount(m.promptReused)} reused / ${formatCompactCount(m.promptNew)} new${pwNote})`,
		);
	}
	if (m.bpeCharsPerToken !== undefined && m.predictedTokens >= 16) {
		parts.push(`${m.bpeCharsPerToken.toFixed(1)} ch/tok`);
	}
	if (m.meanEntropyBits !== undefined && (m.entropyTokenCount ?? 0) >= 4) {
		parts.push(`ent ${m.meanEntropyBits.toFixed(2)}b`);
	}
	if (m.predictedTokens > 0) {
		if (m.reasoningTokens > 0) {
			const thinkPct = Math.round((m.reasoningTokens / m.predictedTokens) * 100);
			parts.push(`${formatCompactCount(m.predictedTokens)} out (${thinkPct}% think)`);
		} else {
			parts.push(`${formatCompactCount(m.predictedTokens)} out`);
		}
	}
	return parts.join(" · ") || "Turn completed";
}

// ============================================================================
// Phase 1 Live Workspace Retrieval Sync Helpers (PGX mengine Tier-2 REST)
// ============================================================================

const RETRIEVAL_INDEX_EXTENSIONS = new Set([
	".ts",
	".tsx",
	".js",
	".jsx",
	".mjs",
	".cjs",
	".py",
	".c",
	".cc",
	".cpp",
	".cxx",
	".h",
	".hh",
	".hpp",
	".cu",
	".cuh",
	".rs",
	".go",
	".java",
	".kt",
	".swift",
	".sh",
	".bash",
	".zsh",
	".json",
	".yaml",
	".yml",
	".toml",
	".sql",
	".md",
	".cmake",
	".txt",
]);

const RETRIEVAL_INDEX_BASENAMES = new Set(["Makefile", "CMakeLists.txt", "Dockerfile"]);

const RETRIEVAL_SKIP_SEGMENTS = [
	"node_modules/",
	".git/",
	"dist/",
	"build/",
	"target/",
	".next/",
	"vendor/",
	"__pycache__/",
	"coverage/",
	".venv/",
	"venv/",
];

const RETRIEVAL_SKIP_SUFFIXES = [
	"package-lock.json",
	"yarn.lock",
	"pnpm-lock.yaml",
	"Cargo.lock",
	".min.js",
	".min.css",
	".map",
];

export const RETRIEVAL_MAX_FILE_BYTES = 256 * 1024;

export interface RetrievalFileStamp {
	mtimeMs: number;
	size: number;
}

/**
 * Whether `model` targets a local/PGX Muse/Glimmer `mengine` endpoint supporting
 * live Tier-2 workspace indexing via `POST /v1/retrieval/sync`.
 */
export function isRetrievalSyncEligibleModel(
	model: { provider?: string; api?: string; id?: string; baseUrl?: string } | undefined,
): boolean {
	if (!model || model.api !== "openai-completions" || !model.baseUrl) return false;
	const id = (model.id ?? "").toLowerCase();
	if (!id.includes("muse") && !id.includes("glimmer")) return false;
	if (model.provider === "pgx") return true;
	try {
		const host = new URL(model.baseUrl).hostname.toLowerCase();
		if (
			host === "localhost" ||
			host === "127.0.0.1" ||
			host === "::1" ||
			host === "[::1]" ||
			host.endsWith(".local") ||
			host.startsWith("10.") ||
			host.startsWith("192.168.")
		) {
			return true;
		}
		const match172 = /^172\.(\d+)\./.exec(host);
		if (match172) {
			const octet = Number.parseInt(match172[1], 10);
			if (octet >= 16 && octet <= 31) return true;
		}
		return false;
	} catch {
		return false;
	}
}

/** Resolve `<baseUrl>/retrieval/sync` (normalizing trailing slashes and `/v1`). */
export function resolveRetrievalSyncUrl(baseUrl: string | undefined): string | undefined {
	if (!baseUrl) return undefined;
	const trimmed = baseUrl.replace(/\/+$/, "");
	if (!trimmed) return undefined;
	return trimmed.endsWith("/v1") ? `${trimmed}/retrieval/sync` : `${trimmed}/v1/retrieval/sync`;
}

/** Resolve `<baseUrl>/retrieval/status` (normalizing trailing slashes and `/v1`). */
export function resolveRetrievalStatusUrl(baseUrl: string | undefined): string | undefined {
	if (!baseUrl) return undefined;
	const trimmed = baseUrl.replace(/\/+$/, "");
	if (!trimmed) return undefined;
	return trimmed.endsWith("/v1") ? `${trimmed}/retrieval/status` : `${trimmed}/v1/retrieval/status`;
}

/** Decide whether a repo-relative path should be synced into PGX Tier-2 retrieval index. */
export function shouldIndexRetrievalFile(relPath: string, sizeBytes?: number): boolean {
	const normalized = relPath.replace(/\\/g, "/").replace(/^\.\//, "");
	if (!normalized || normalized.startsWith("../")) return false;
	if (sizeBytes !== undefined && (sizeBytes <= 0 || sizeBytes > RETRIEVAL_MAX_FILE_BYTES)) return false;
	for (const seg of RETRIEVAL_SKIP_SEGMENTS) {
		if (normalized.startsWith(seg) || normalized.includes(`/${seg}`)) return false;
	}
	const lower = normalized.toLowerCase();
	for (const suf of RETRIEVAL_SKIP_SUFFIXES) {
		if (lower.endsWith(suf.toLowerCase())) return false;
	}
	const baseName = normalized.split("/").pop() ?? normalized;
	if (RETRIEVAL_INDEX_BASENAMES.has(baseName)) return true;
	const dot = baseName.lastIndexOf(".");
	if (dot < 0) return false;
	return RETRIEVAL_INDEX_EXTENSIONS.has(baseName.slice(dot).toLowerCase());
}

/** Compute minimal changed/removed file delta between two workspace snapshots. */
export function computeRetrievalSyncDelta(
	previous: ReadonlyMap<string, RetrievalFileStamp>,
	current: ReadonlyMap<string, RetrievalFileStamp>,
): { changed: string[]; removed: string[] } {
	const changed: string[] = [];
	const removed: string[] = [];
	for (const [path, stamp] of current) {
		const prev = previous.get(path);
		if (!prev || prev.mtimeMs !== stamp.mtimeMs || prev.size !== stamp.size) {
			changed.push(path);
		}
	}
	for (const path of previous.keys()) {
		if (!current.has(path)) {
			removed.push(path);
		}
	}
	changed.sort();
	removed.sort();
	return { changed, removed };
}
