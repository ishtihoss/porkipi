/**
 * Persistent checkpoint store and pure helpers for PorkiPi Goal Mode (`/goal`).
 *
 * Goal Mode drives multi-hour autonomous loops (e.g. iterative builds, renders,
 * asset design, or external CLI waits like `agy`) while surviving transient
 * network resets (`ECONNRESET`, `terminated`, `fetch failed`, truncated SSE frames),
 * enforcing host-side `--verify` checks, re-attaching to background subprocesses by
 * PID + creation-time fingerprint / log file, and resuming cleanly on Option+M
 * force-push instead of restarting.
 */

import { execFileSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import {
	closeSync,
	constants,
	existsSync,
	fstatSync,
	fsyncSync,
	mkdirSync,
	openSync,
	readdirSync,
	readFileSync,
	readSync,
	renameSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";
import type { SessionRetryPolicyOverride } from "../../core/extensions/types.ts";
import { canonicalizePath, getPathComparisonKey, resolvePath } from "../../utils/paths.ts";
import { sanitizeBinaryOutput } from "../../utils/shell.ts";
import { stripAnsiSequences } from "./helpers.ts";

export const GOAL_MIN_MAX_RETRIES = 8;
export const GOAL_MIN_MAX_RETRY_DELAY_MS = 120_000;
export const GOAL_MIN_HTTP_TIMEOUT_MS = 300_000;
export const GOAL_VERIFY_TIMEOUT_MS = 300_000;
export const GOAL_DEFAULT_BUDGET_MS = 4 * 60 * 60 * 1000; // 4 hours
export const GOAL_DEFAULT_MAX_CYCLES = 200;
export const GOAL_MAX_CYCLE_HISTORY = 50;
export const GOAL_MAX_TRACKED_SUBPROCESSES = 8;
const LOG_TAIL_READ_BYTES = 32 * 1024;

/**
 * Runtime retry policy floor applied while a Goal Mode loop is active.
 * Keeps `providerMaxRetries: 1` (fast stale keep-alive socket retry) while letting
 * `AgentSession` (`maxRetries: 8` with jitter up to 120s) + Goal Mode recovery handle
 * prolonged server restarts visibly without 81x retry amplification or 80s HUD blackouts.
 */
export const GOAL_RETRY_OVERRIDE: SessionRetryPolicyOverride = {
	maxRetries: GOAL_MIN_MAX_RETRIES,
	maxAgentDelayMs: GOAL_MIN_MAX_RETRY_DELAY_MS,
	providerMaxRetries: 1,
	providerMaxRetryDelayMs: GOAL_MIN_MAX_RETRY_DELAY_MS,
	minTimeoutMs: GOAL_MIN_HTTP_TIMEOUT_MS,
	jitter: true,
};

export type GoalStatus = "active" | "paused" | "completed" | "cancelled" | "failed";

export interface GoalSubprocessRef {
	pid?: number;
	procStartTag?: string;
	command: string;
	toolName: string;
	logPath?: string;
	reason?: string;
	startedAtMs: number;
	updatedAtMs: number;
	status: "running" | "exited" | "unknown";
	lastOutputLine?: string;
	transientBash?: boolean;
}

export interface GoalCycleRecord {
	cycle: number;
	startedAtMs: number;
	endedAtMs: number;
	outcome:
		| "progress"
		| "waiting"
		| "transient_error"
		| "paused_abort"
		| "verification_failed"
		| "completed"
		| "failed";
	summary: string;
	verifiedArtifact?: string;
	errorMessage?: string;
}

export interface GoalCheckpoint {
	id: string;
	version: 1;
	cwd: string;
	sessionId?: string;
	ownerPid?: number;
	objective: string;
	verifyCommand?: string;
	status: GoalStatus;
	createdAtMs: number;
	updatedAtMs: number;
	accumulatedElapsedMs?: number;
	activeSinceMs?: number;
	budgetMs: number;
	maxCycles: number;
	cycle: number;
	transientErrorCount: number;
	consecutiveTransientErrors: number;
	lastVerifiedArtifact?: string;
	lastProgressSummary?: string;
	lastError?: string;
	pendingSubprocesses: GoalSubprocessRef[];
	cycles: GoalCycleRecord[];
}

export interface ParsedGoalStartArgs {
	objective: string;
	budgetMs: number;
	maxCycles: number;
	verifyCommand?: string;
	error?: string;
}

export interface ParsedGoalResumeArgs {
	budgetMs?: number;
	maxCycles?: number;
	extraGuidance: string;
	error?: string;
}

export interface ParsedGoalDirectives {
	completeSummary?: string;
	artifact?: string;
	note?: string;
	wait?: {
		pid?: number;
		logPath?: string;
		reason: string;
	};
}

export interface OsPidProbeInfo {
	alive: boolean;
	procStartTag?: string;
}

/** Parse compact durations such as `4h`, `90m`, `1h30m`, `1 h`, `30 min`, `45s`, or `0` (unlimited). */
export function parseDurationMs(raw: string): number | undefined {
	const trimmed = raw.trim().toLowerCase();
	if (!trimmed) return undefined;
	if (trimmed === "0" || trimmed === "none" || trimmed === "unlimited" || trimmed === "inf") {
		return 0;
	}
	if (/^\d+$/.test(trimmed)) {
		const minutes = Number.parseInt(trimmed, 10);
		return Number.isFinite(minutes) && minutes >= 0 ? minutes * 60_000 : undefined;
	}
	const compact = trimmed.replace(/\s+/g, "");
	const tokenRegex = /(\d+(?:\.\d+)?)(hrs|hr|h|mins|min|m|secs|sec|s)/g;
	let totalMs = 0;
	let matchedLen = 0;
	for (const match of compact.matchAll(tokenRegex)) {
		const value = Number.parseFloat(match[1]);
		if (!Number.isFinite(value) || value < 0) return undefined;
		matchedLen += match[0].length;
		const unit = match[2];
		if (unit.startsWith("h")) totalMs += value * 3_600_000;
		else if (unit.startsWith("m")) totalMs += value * 60_000;
		else totalMs += value * 1_000;
	}
	if (matchedLen === 0 || compact.length !== matchedLen) return undefined;
	return Math.round(totalMs);
}

/** Format a duration in ms compactly (e.g. `4h00m`, `18m00s`, `45s`). */
export function formatGoalDuration(ms: number): string {
	const clamped = Math.max(0, Math.round(ms));
	const totalSec = Math.floor(clamped / 1000);
	const hours = Math.floor(totalSec / 3600);
	const mins = Math.floor((totalSec % 3600) / 60);
	const secs = totalSec % 60;
	if (hours > 0) return `${hours}h${String(mins).padStart(2, "0")}m`;
	if (mins > 0) return `${mins}m${String(secs).padStart(2, "0")}s`;
	return `${secs}s`;
}

/** Compute active (unpaused) runtime elapsed in ms for budget enforcement and HUD display. */
export function getGoalElapsedMs(goal: GoalCheckpoint, nowMs = Date.now()): number {
	if (goal.accumulatedElapsedMs !== undefined || goal.activeSinceMs !== undefined) {
		const banked = Math.max(0, goal.accumulatedElapsedMs ?? 0);
		const live =
			goal.status === "active" && goal.activeSinceMs !== undefined ? Math.max(0, nowMs - goal.activeSinceMs) : 0;
		return banked + live;
	}
	const endMs = goal.status === "active" ? nowMs : goal.updatedAtMs;
	return Math.max(0, endMs - goal.createdAtMs);
}

/** Start or resume the active runtime clock and stamp ownership metadata on `goal`. */
export function activateGoalClock(goal: GoalCheckpoint, nowMs = Date.now(), ownerPid = process.pid): void {
	if (goal.accumulatedElapsedMs === undefined) {
		goal.accumulatedElapsedMs =
			goal.status === "active" && goal.activeSinceMs !== undefined
				? Math.max(0, nowMs - goal.activeSinceMs)
				: Math.max(0, goal.updatedAtMs - goal.createdAtMs);
	} else if (goal.status === "active" && goal.activeSinceMs !== undefined) {
		goal.accumulatedElapsedMs += Math.max(0, nowMs - goal.activeSinceMs);
	}
	goal.status = "active";
	goal.activeSinceMs = nowMs;
	goal.ownerPid = ownerPid;
	goal.updatedAtMs = nowMs;
}

/** Bank active runtime into `accumulatedElapsedMs` and clear `activeSinceMs` / `ownerPid`. */
export function pauseGoalClock(goal: GoalCheckpoint, nowMs = Date.now(), endActiveAtMs = nowMs): void {
	const effectiveEnd = Math.min(nowMs, Math.max(0, endActiveAtMs));
	if (goal.accumulatedElapsedMs === undefined) {
		const startRef = goal.activeSinceMs ?? goal.createdAtMs;
		goal.accumulatedElapsedMs = Math.max(0, effectiveEnd - startRef);
	} else if (goal.activeSinceMs !== undefined) {
		goal.accumulatedElapsedMs += Math.max(0, effectiveEnd - goal.activeSinceMs);
	}
	goal.activeSinceMs = undefined;
	goal.ownerPid = undefined;
	goal.updatedAtMs = nowMs;
}

/**
 * Extend `budgetMs` and/or `maxCycles` automatically when resuming an already-exhausted checkpoint
 * (used by both `/goal resume` and `Option+M` force-push so neither re-pauses after 1 turn).
 */
export function autoExtendExhaustedGoalLimits(
	goal: GoalCheckpoint,
	nowMs = Date.now(),
	explicit?: { budgetMs?: number; maxCycles?: number },
): string[] {
	const extensions: string[] = [];
	const elapsedMs = getGoalElapsedMs(goal, nowMs);
	if (explicit?.budgetMs !== undefined) {
		goal.budgetMs = explicit.budgetMs === 0 ? 0 : elapsedMs + explicit.budgetMs;
		extensions.push(
			explicit.budgetMs === 0 ? "budget unlimited" : `budget +${formatGoalDuration(explicit.budgetMs)}`,
		);
	} else if (goal.budgetMs > 0 && elapsedMs >= goal.budgetMs) {
		goal.budgetMs = elapsedMs + GOAL_DEFAULT_BUDGET_MS;
		extensions.push(`auto-extended budget +${formatGoalDuration(GOAL_DEFAULT_BUDGET_MS)}`);
	}

	if (explicit?.maxCycles !== undefined) {
		goal.maxCycles =
			explicit.maxCycles === 0
				? 0
				: explicit.maxCycles <= goal.cycle
					? goal.cycle + explicit.maxCycles
					: explicit.maxCycles;
		extensions.push(goal.maxCycles === 0 ? "cycles unlimited" : `max cycles ${goal.maxCycles}`);
	} else if (goal.maxCycles > 0 && goal.cycle >= goal.maxCycles) {
		goal.maxCycles = goal.cycle + GOAL_DEFAULT_MAX_CYCLES;
		extensions.push(`auto-extended max cycles to ${goal.maxCycles}`);
	}
	return extensions;
}

/** True iff another live session (in this or another live OS process) owns an active goal for this workspace. */
export function isGoalOwnedByAnotherLiveProcess(
	goal: GoalCheckpoint,
	currentSessionId?: string,
	pidAlive: (pid: number) => boolean = isPidAlive,
): boolean {
	if (goal.status !== "active") return false;
	if (!goal.sessionId || !currentSessionId || goal.sessionId === currentSessionId) return false;
	if (goal.ownerPid === undefined) return false;
	return goal.ownerPid === process.pid || pidAlive(goal.ownerPid);
}

/**
 * Parse `/goal [--budget 4h] [--max-cycles 200] [--verify "cmd"] <objective>`.
 */
export function parseGoalStartArgs(rawArgs: string): ParsedGoalStartArgs {
	let rest = rawArgs.trim();
	let budgetMs = GOAL_DEFAULT_BUDGET_MS;
	let maxCycles = GOAL_DEFAULT_MAX_CYCLES;
	let verifyCommand: string | undefined;

	while (rest.startsWith("--")) {
		const budgetMatch = /^--budget(?:=|\s+)(\S+)(?:\s+([\s\S]*))?$/i.exec(rest);
		if (budgetMatch) {
			const parsed = parseDurationMs(budgetMatch[1]);
			if (parsed === undefined) {
				return {
					objective: "",
					budgetMs,
					maxCycles,
					error: `Invalid --budget duration "${budgetMatch[1]}". Examples: 4h, 90m, 1h30m, 0 (unlimited).`,
				};
			}
			budgetMs = parsed;
			rest = (budgetMatch[2] ?? "").trim();
			continue;
		}
		const cyclesMatch = /^--(?:max-cycles|cycles)(?:=|\s+)(\S+)(?:\s+([\s\S]*))?$/i.exec(rest);
		if (cyclesMatch) {
			if (!/^\d+$/.test(cyclesMatch[1])) {
				return {
					objective: "",
					budgetMs,
					maxCycles,
					error: `Invalid --max-cycles value "${cyclesMatch[1]}". Expected a non-negative integer.`,
				};
			}
			maxCycles = Number.parseInt(cyclesMatch[1], 10);
			rest = (cyclesMatch[2] ?? "").trim();
			continue;
		}
		const verifyFlag = /^--verify(?:=|\s+)([\s\S]*)$/i.exec(rest);
		if (verifyFlag) {
			const afterFlag = verifyFlag[1].trimStart();
			if (!afterFlag) {
				return {
					objective: "",
					budgetMs,
					maxCycles,
					error: 'Missing command after --verify. Example: --verify "npm test"',
				};
			}
			const quoteChar = afterFlag[0];
			if (quoteChar === '"' || quoteChar === "'") {
				let idx = 1;
				let value = "";
				let closed = false;
				while (idx < afterFlag.length) {
					const ch = afterFlag[idx];
					if (ch === "\\" && idx + 1 < afterFlag.length && afterFlag[idx + 1] === quoteChar) {
						value += quoteChar;
						idx += 2;
						continue;
					}
					if (ch === quoteChar) {
						closed = true;
						idx += 1;
						break;
					}
					value += ch;
					idx += 1;
				}
				if (!closed) {
					return {
						objective: "",
						budgetMs,
						maxCycles,
						error: `Unclosed quote in --verify argument. Example: --verify "npm test"`,
					};
				}
				verifyCommand = value.trim() || undefined;
				rest = afterFlag.slice(idx).trim();
				continue;
			}
			const unquoted = /^(\S+)(?:\s+([\s\S]*))?$/.exec(afterFlag);
			if (unquoted) {
				verifyCommand = unquoted[1].trim() || undefined;
				rest = (unquoted[2] ?? "").trim();
				continue;
			}
		}
		break;
	}

	return {
		objective: rest,
		budgetMs,
		maxCycles,
		...(verifyCommand ? { verifyCommand } : {}),
	};
}

/**
 * Parse `/goal resume [--budget 2h] [--max-cycles 50] [extra guidance]`.
 */
export function parseGoalResumeArgs(rawArgs: string): ParsedGoalResumeArgs {
	let rest = rawArgs.trim();
	let budgetMs: number | undefined;
	let maxCycles: number | undefined;

	while (rest.startsWith("--")) {
		const budgetMatch = /^--budget(?:=|\s+)(\S+)(?:\s+([\s\S]*))?$/i.exec(rest);
		if (budgetMatch) {
			const parsed = parseDurationMs(budgetMatch[1]);
			if (parsed === undefined) {
				return {
					extraGuidance: "",
					error: `Invalid --budget duration "${budgetMatch[1]}". Examples: 2h, 90m, 0 (unlimited).`,
				};
			}
			budgetMs = parsed;
			rest = (budgetMatch[2] ?? "").trim();
			continue;
		}
		const cyclesMatch = /^--(?:max-cycles|cycles)(?:=|\s+)(\S+)(?:\s+([\s\S]*))?$/i.exec(rest);
		if (cyclesMatch) {
			if (!/^\d+$/.test(cyclesMatch[1])) {
				return {
					extraGuidance: "",
					error: `Invalid --max-cycles value "${cyclesMatch[1]}". Expected a non-negative integer.`,
				};
			}
			maxCycles = Number.parseInt(cyclesMatch[1], 10);
			rest = (cyclesMatch[2] ?? "").trim();
			continue;
		}
		break;
	}

	return {
		...(budgetMs !== undefined ? { budgetMs } : {}),
		...(maxCycles !== undefined ? { maxCycles } : {}),
		extraGuidance: rest,
	};
}

/**
 * Strip `<think>` blocks, fenced markdown code blocks, and inline code spans before scanning
 * for `<GOAL_*>` directives so reasoning scratchpads or quoted examples never trigger false completion.
 */
function stripNonDirectiveRegions(text: string): string {
	return text
		.replace(/<think\b[^>]*>[\s\S]*?(?:<\/think>|$)/gi, "\n")
		.replace(/(?:```|~~~)[\s\S]*?(?:```|~~~|$)/g, "\n")
		.replace(/`[^`\n]+`/g, " ");
}

/**
 * Parse structured goal directives emitted by the assistant in its response text:
 * - `<GOAL_COMPLETE>summary</GOAL_COMPLETE>`
 * - `<GOAL_ARTIFACT>path or artifact</GOAL_ARTIFACT>`
 * - `<GOAL_NOTE>one-line checkpoint note</GOAL_NOTE>`
 * - `<GOAL_WAIT pid="12345" log="/tmp/agy.log">reason</GOAL_WAIT>`
 */
export function parseGoalDirectives(text: string): ParsedGoalDirectives {
	const result: ParsedGoalDirectives = {};
	if (!text) return result;
	const scanText = stripNonDirectiveRegions(text);

	const completeMatch = /<GOAL_COMPLETE>([\s\S]*?)<\/GOAL_COMPLETE>/i.exec(scanText);
	if (completeMatch) {
		result.completeSummary = completeMatch[1].trim() || "Objective achieved";
	}

	const artifactMatches = Array.from(scanText.matchAll(/<GOAL_ARTIFACT>([\s\S]*?)<\/GOAL_ARTIFACT>/gi));
	if (artifactMatches.length > 0) {
		const lastArtifact = artifactMatches[artifactMatches.length - 1][1].trim();
		if (lastArtifact) result.artifact = lastArtifact;
	}

	const noteMatches = Array.from(scanText.matchAll(/<GOAL_NOTE>([\s\S]*?)<\/GOAL_NOTE>/gi));
	if (noteMatches.length > 0) {
		const lastNote = noteMatches[noteMatches.length - 1][1].trim();
		if (lastNote) result.note = lastNote;
	}

	const waitMatch = /<GOAL_WAIT([^>]*)>([\s\S]*?)<\/GOAL_WAIT>/i.exec(scanText);
	if (waitMatch) {
		const attrs = waitMatch[1] ?? "";
		const reason = waitMatch[2].trim() || "Waiting for background subprocess";
		const pidMatch = /\bpid\s*=\s*(?:"(\d+)"|'([^']+)'|(\d+))/i.exec(attrs);
		const pidRaw = pidMatch ? (pidMatch[1] ?? pidMatch[2] ?? pidMatch[3]) : undefined;
		const pid = pidRaw && /^\d+$/.test(pidRaw) ? Number.parseInt(pidRaw, 10) : undefined;
		const logMatch = /\blog\s*=\s*(?:"([^"]+)"|'([^']+)'|(\S+))/i.exec(attrs);
		const logPath = logMatch ? (logMatch[1] ?? logMatch[2] ?? logMatch[3])?.trim() : undefined;
		result.wait = {
			...(pid !== undefined && pid > 0 ? { pid } : {}),
			...(logPath ? { logPath } : {}),
			reason,
		};
		// Never treat a turn as complete when the assistant simultaneously waits on a background job.
		result.completeSummary = undefined;
	}

	return result;
}

/** True when a shell command appears to launch a detached/background job (`&` or `nohup`). */
export function isDetachedShellCommand(command: string): boolean {
	if (!command) return false;
	if (/\bnohup\b/.test(command)) return true;
	// Match unescaped single `&` that is not `&&`, `2>&1`, `1>&2`, `&>`, or `>|`
	return /(?:^|[^&>])&(?![&>0-9])/.test(command);
}

/**
 * Extract a printed background PID from `bash` tool output (e.g. `echo $!` or `[1] 48120`).
 */
export function extractDetachedPidFromOutput(outputText: string): number | undefined {
	if (!outputText) return undefined;
	const cleaned = stripAnsiSequences(outputText).trim();
	if (!cleaned) return undefined;
	const lines = cleaned
		.split(/\r?\n/)
		.map((l) => l.trim())
		.filter(Boolean);
	for (let i = lines.length - 1; i >= 0; i--) {
		const line = lines[i];
		const jobMatch = /^\[\d+\]\s+(\d{2,9})$/.exec(line);
		if (jobMatch) return Number.parseInt(jobMatch[1], 10);
		if (/^\d{2,9}$/.test(line)) {
			const val = Number.parseInt(line, 10);
			if (val > 1) return val;
		}
	}
	return undefined;
}

/**
 * Extract the most likely output log file path from a shell command (redirections or `tee`),
 * skipping `/dev/null` and descriptor redirects like `2>&1`.
 */
export function extractCommandLogPath(command: string): string | undefined {
	if (!command) return undefined;
	const candidates: string[] = [];

	const redirectRegex = /(?:^|[\s;|&])(?:[12&])?>>?\s*(?:"([^"]+)"|'([^']+)'|([^\s;&|<>]+))/g;
	for (const match of command.matchAll(redirectRegex)) {
		const target = (match[1] ?? match[2] ?? match[3] ?? "").trim();
		if (!target || target.startsWith("&") || target === "/dev/null" || target === "/dev/stderr") continue;
		candidates.push(target);
	}

	const teeRegex = /\btee(?:\s+-a)?\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|<>]+))/g;
	for (const match of command.matchAll(teeRegex)) {
		const target = (match[1] ?? match[2] ?? match[3] ?? "").trim();
		if (!target || target.startsWith("-") || target === "/dev/null") continue;
		candidates.push(target);
	}

	return candidates.length > 0 ? candidates[candidates.length - 1] : undefined;
}

/**
 * Check whether a numeric OS PID is currently alive under the current user (signal 0).
 * Returns `false` on `EPERM` so recycled root-owned PIDs are never misclassified as our child jobs.
 */
export function isPidAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
}

/**
 * Probe OS PID liveness while rejecting Zombie (`Z`) processes and recycled PIDs via `ps lstart`.
 * Falls back gracefully when `process.kill` is mocked in tests or `ps` does not know a synthetic PID.
 */
export function probeOsPidIdentity(
	pid: number,
	options?: {
		expectedStartTag?: string;
		startedAtMs?: number;
		pidAlive?: (pid: number) => boolean;
	},
): OsPidProbeInfo {
	const checkSignal = options?.pidAlive ?? isPidAlive;
	if (!checkSignal(pid)) return { alive: false };
	if (options?.pidAlive || process.platform === "win32") {
		return { alive: true, ...(options?.expectedStartTag ? { procStartTag: options.expectedStartTag } : {}) };
	}
	try {
		const out = execFileSync("ps", ["-p", String(pid), "-o", "state=,lstart="], {
			timeout: 1000,
			encoding: "utf-8",
			stdio: ["ignore", "pipe", "ignore"],
			env: { ...process.env, LC_ALL: "C", TZ: "UTC" },
		}).trim();
		if (!out) return { alive: false };
		const match = /^(\S+)\s+([\s\S]+)$/.exec(out);
		if (!match) return { alive: true };
		const state = match[1].trim();
		const startTag = match[2].replace(/\s+/g, " ").trim();
		if (state.startsWith("Z")) return { alive: false };
		if (options?.expectedStartTag && startTag && options.expectedStartTag !== startTag) {
			return { alive: false };
		}
		if (!options?.expectedStartTag && options?.startedAtMs !== undefined && startTag) {
			const parsedStart = Date.parse(`${startTag} UTC`);
			// If OS process started > 60s after we recorded the subprocess, the PID was recycled.
			if (Number.isFinite(parsedStart) && parsedStart - options.startedAtMs > 60_000) {
				return { alive: false };
			}
		}
		return { alive: true, ...(startTag ? { procStartTag: startTag } : {}) };
	} catch {
		// Synthetic mocked PIDs or environments without `ps -o lstart=` fall back to signal-0 result.
		return { alive: true, ...(options?.expectedStartTag ? { procStartTag: options.expectedStartTag } : {}) };
	}
}

export function resolveGoalLogPath(logPath: string, baseDir?: string): string {
	const resolved = resolvePath(logPath, baseDir ?? process.cwd(), { trim: true, expandTilde: true });
	const canonicalExisting = canonicalizePath(resolved);
	if (canonicalExisting !== resolved) return canonicalExisting;
	const parent = dirname(resolved);
	const canonicalParent = canonicalizePath(parent);
	return canonicalParent !== parent ? join(canonicalParent, basename(resolved)) : resolved;
}

function sliceTailCodePointsSafe(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	let start = text.length - maxChars;
	const code = text.charCodeAt(start);
	// Avoid starting on a trailing UTF-16 low surrogate.
	if (code >= 0xdc00 && code <= 0xdfff && start + 1 < text.length) {
		start += 1;
	}
	return text.slice(start);
}

function sliceHeadCodePointsSafe(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	let end = maxChars;
	const code = text.charCodeAt(end - 1);
	// Avoid ending on a leading UTF-16 high surrogate.
	if (code >= 0xd800 && code <= 0xdbff) {
		end -= 1;
	}
	return text.slice(0, end);
}

/**
 * Read the trailing lines of a log file safely:
 * - Expands `~` and resolves relative paths against `baseDir`.
 * - Opens once with `O_RDONLY | O_NONBLOCK` + `fstatSync` (zero FIFO hang or TOCTOU race).
 * - Aligns multi-byte UTF-8 boundaries, skips binary logs (>10% NUL bytes), strips ANSI and
 *   control chars, collapses `\r` progress-bar redraws (`tqdm`, `ffmpeg`, `train_lora.py`) to
 *   each line's latest frame, and slices without splitting UTF-16 surrogate pairs.
 */
export function readLogTail(logPath: string, maxLines = 20, maxChars = 1600, baseDir?: string): string | undefined {
	if (!logPath) return undefined;
	const resolvedPath = resolveGoalLogPath(logPath, baseDir);
	let fd: number | undefined;
	try {
		const openFlags = constants.O_RDONLY | (constants.O_NONBLOCK ?? 0);
		fd = openSync(resolvedPath, openFlags);
		const st = fstatSync(fd);
		if (!st.isFile() || st.size === 0) return undefined;
		const readBytes = Math.min(st.size, LOG_TAIL_READ_BYTES);
		const startOffset = Math.max(0, st.size - readBytes);
		const buffer = Buffer.alloc(readBytes);
		const bytesRead = readSync(fd, buffer, 0, readBytes, startOffset);
		if (bytesRead <= 0) return undefined;

		let nulCount = 0;
		for (let i = 0; i < bytesRead; i++) {
			if (buffer[i] === 0) nulCount += 1;
		}
		if (nulCount * 10 > bytesRead) {
			return "[binary log output omitted]";
		}

		let byteStart = 0;
		if (startOffset > 0) {
			while (byteStart < bytesRead && (buffer[byteStart] & 0xc0) === 0x80) {
				byteStart += 1;
			}
		}
		const decoded = buffer.subarray(byteStart, bytesRead).toString("utf-8");
		const normalized = sanitizeBinaryOutput(stripAnsiSequences(decoded)).replace(/\r\n/g, "\n");
		const rawLines = normalized.split("\n");
		// Drop partial mid-line prefix when reading from a non-zero file offset.
		if (startOffset > 0 && rawLines.length > 1) {
			rawLines.shift();
		}
		const collapsedLines: string[] = [];
		for (const rawLine of rawLines) {
			if (rawLine.includes("\r")) {
				const frames = rawLine
					.split("\r")
					.map((f) => f.trimEnd())
					.filter((f) => f.length > 0);
				if (frames.length > 0) collapsedLines.push(frames[frames.length - 1]);
			} else {
				const trimmedRight = rawLine.trimEnd();
				if (trimmedRight.length > 0) collapsedLines.push(trimmedRight);
			}
		}
		if (collapsedLines.length === 0) return undefined;
		const tail = collapsedLines.slice(-maxLines).join("\n");
		return sliceTailCodePointsSafe(tail, maxChars);
	} catch {
		return undefined;
	} finally {
		if (fd !== undefined) {
			try {
				closeSync(fd);
			} catch {
				// ignore close errors
			}
		}
	}
}

export interface SubprocessProbeResult {
	updated: GoalSubprocessRef[];
	active: GoalSubprocessRef[];
	newlyExited: GoalSubprocessRef[];
	summaryLines: string[];
	activeOrRecentSummaryLines: string[];
}

/** Probe tracked subprocesses for PID liveness (with zombie/PID-reuse protection) and log tails. */
export function probeGoalSubprocesses(
	subprocesses: readonly GoalSubprocessRef[],
	options?: {
		nowMs?: number;
		baseDir?: string;
		pidAlive?: (pid: number) => boolean;
		readTail?: (path: string) => string | undefined;
	},
): SubprocessProbeResult {
	const nowMs = options?.nowMs ?? Date.now();
	const baseDir = options?.baseDir;
	const tailReader = options?.readTail ?? ((p: string) => readLogTail(p, 12, 900, baseDir));

	const updated: GoalSubprocessRef[] = [];
	const active: GoalSubprocessRef[] = [];
	const newlyExited: GoalSubprocessRef[] = [];
	const summaryLines: string[] = [];
	const activeOrRecentSummaryLines: string[] = [];

	for (const proc of subprocesses) {
		const next: GoalSubprocessRef = { ...proc, updatedAtMs: nowMs };
		const tail = proc.logPath ? tailReader(proc.logPath) : undefined;
		if (tail) {
			const tailLines = tail.split("\n").filter((l) => l.trim().length > 0);
			if (tailLines.length > 0) {
				next.lastOutputLine = sliceHeadCodePointsSafe(tailLines[tailLines.length - 1], 160);
			}
		}

		let isNewlyExited = false;
		if (proc.pid !== undefined) {
			const pidInfo = probeOsPidIdentity(proc.pid, {
				expectedStartTag: proc.procStartTag,
				startedAtMs: proc.startedAtMs,
				pidAlive: options?.pidAlive,
			});
			if (pidInfo.alive) {
				next.status = "running";
				if (pidInfo.procStartTag) next.procStartTag = pidInfo.procStartTag;
				active.push(next);
			} else {
				if (proc.status === "running") {
					isNewlyExited = true;
					newlyExited.push(next);
				}
				next.status = "exited";
			}
		} else if (next.status === "running") {
			// Without an OS PID we cannot confirm liveness, so never keep a stale [RUNNING] label indefinitely.
			next.status = "unknown";
		}

		updated.push(next);
		const pidPart = next.pid !== undefined ? `pid=${next.pid}` : "pid=unknown";
		const logPart = next.logPath ? ` log=${next.logPath}` : "";
		const tailPart = tail ? `\n    log tail:\n    ${tail.replace(/\n/g, "\n    ")}` : "";
		const formatted = `- [${next.status.toUpperCase()}] ${next.toolName} (${pidPart}${logPart}): ${sliceHeadCodePointsSafe(next.command, 140)}${tailPart}`;
		summaryLines.push(formatted);
		if (next.status === "running" || next.status === "unknown" || isNewlyExited) {
			activeOrRecentSummaryLines.push(formatted);
		}
	}

	return { updated, active, newlyExited, summaryLines, activeOrRecentSummaryLines };
}

/**
 * Exponential backoff with jitter for Goal Mode recovery after transient disconnects.
 * Caps at `maxMs` (default 120s) so multi-hour runs survive prolonged outages without spinning.
 */
export function computeGoalBackoffMs(
	consecutiveFailures: number,
	options?: { baseMs?: number; maxMs?: number; random?: () => number },
): number {
	const baseMs = options?.baseMs ?? 3_000;
	const maxMs = options?.maxMs ?? GOAL_MIN_MAX_RETRY_DELAY_MS;
	const rand = options?.random ?? Math.random;
	const exponent = Math.max(0, consecutiveFailures - 1);
	const raw = Math.min(baseMs * 2 ** exponent, maxMs);
	const jitterFactor = 0.75 + Math.max(0, Math.min(1, rand())) * 0.25;
	return Math.max(500, Math.round(raw * jitterFactor));
}

/** Backoff timer for detached background subprocess polling (5s -> 10s -> 15s -> 20s -> 30s max). */
export function computeSubprocessPollDelayMs(pollCount: number): number {
	const schedule = [5_000, 10_000, 15_000, 20_000, 30_000];
	const idx = Math.max(0, Math.min(schedule.length - 1, pollCount));
	return schedule[idx];
}

/** Exponential backoff for PID-less log-only `<GOAL_WAIT log="...">` checks (15s -> 30s -> 60s -> 120s). */
export function computeLogOnlyPollDelayMs(pollCount: number): number {
	const schedule = [15_000, 30_000, 60_000, 120_000];
	const idx = Math.max(0, Math.min(schedule.length - 1, pollCount));
	return schedule[idx];
}

function canonicalWorkspacePath(cwd: string): string {
	return canonicalizePath(resolvePath(cwd));
}

/** Create a brand new active GoalCheckpoint ready for persistence. */
export function createGoalCheckpoint(params: {
	cwd: string;
	sessionId?: string;
	ownerPid?: number;
	objective: string;
	budgetMs?: number;
	maxCycles?: number;
	verifyCommand?: string;
	nowMs?: number;
}): GoalCheckpoint {
	const now = params.nowMs ?? Date.now();
	return {
		id: `goal-${now.toString(36)}-${randomBytes(3).toString("hex")}`,
		version: 1,
		cwd: canonicalWorkspacePath(params.cwd),
		...(params.sessionId ? { sessionId: params.sessionId } : {}),
		ownerPid: params.ownerPid ?? process.pid,
		objective: params.objective.trim(),
		...(params.verifyCommand ? { verifyCommand: params.verifyCommand } : {}),
		status: "active",
		createdAtMs: now,
		updatedAtMs: now,
		accumulatedElapsedMs: 0,
		activeSinceMs: now,
		budgetMs: params.budgetMs ?? GOAL_DEFAULT_BUDGET_MS,
		maxCycles: params.maxCycles ?? GOAL_DEFAULT_MAX_CYCLES,
		cycle: 1,
		transientErrorCount: 0,
		consecutiveTransientErrors: 0,
		pendingSubprocesses: [],
		cycles: [],
	};
}

/** Append a cycle record while keeping the history ring buffer bounded. */
export function appendGoalCycle(goal: GoalCheckpoint, record: GoalCycleRecord): void {
	goal.cycles.push(record);
	if (goal.cycles.length > GOAL_MAX_CYCLE_HISTORY) {
		goal.cycles.splice(0, goal.cycles.length - GOAL_MAX_CYCLE_HISTORY);
	}
	goal.updatedAtMs = record.endedAtMs;
}

/** Insert or update a tracked subprocess on the checkpoint (bounded list). */
export function upsertGoalSubprocess(goal: GoalCheckpoint, ref: GoalSubprocessRef): void {
	const refResolvedLog = ref.logPath ? getPathComparisonKey(resolveGoalLogPath(ref.logPath, goal.cwd)) : undefined;
	const idx = goal.pendingSubprocesses.findIndex(
		(existing) =>
			(ref.pid !== undefined && existing.pid === ref.pid) ||
			(refResolvedLog !== undefined &&
				existing.logPath !== undefined &&
				getPathComparisonKey(resolveGoalLogPath(existing.logPath, goal.cwd)) === refResolvedLog) ||
			(existing.status === "running" &&
				existing.command === ref.command &&
				existing.startedAtMs === ref.startedAtMs),
	);
	if (idx >= 0) {
		const existing = goal.pendingSubprocesses[idx];
		goal.pendingSubprocesses[idx] = {
			...existing,
			...ref,
			...(ref.pid === undefined && existing.pid !== undefined ? { pid: existing.pid } : {}),
			...(ref.procStartTag === undefined && existing.procStartTag !== undefined
				? { procStartTag: existing.procStartTag }
				: {}),
			...(ref.logPath === undefined && existing.logPath !== undefined ? { logPath: existing.logPath } : {}),
			transientBash: Boolean(existing.transientBash && ref.transientBash),
		};
	} else {
		goal.pendingSubprocesses.push(ref);
		if (goal.pendingSubprocesses.length > GOAL_MAX_TRACKED_SUBPROCESSES) {
			const exitedIdx = goal.pendingSubprocesses.findIndex((p) => p.status === "exited");
			goal.pendingSubprocesses.splice(exitedIdx >= 0 ? exitedIdx : 0, 1);
		}
	}
	goal.updatedAtMs = ref.updatedAtMs;
}

/**
 * Build the static system prompt section injected while a Goal Mode loop is active.
 * Intentionally excludes dynamic cycle/elapsed counters so local KV cache prefixes stay
 * 100% stable across multi-hour runs; dynamic cycle & subprocess state goes into user prompts.
 */
export function buildGoalSystemSection(goal: GoalCheckpoint): string {
	const budgetText = goal.budgetMs > 0 ? `${formatGoalDuration(goal.budgetMs)} time budget` : "unlimited time budget";
	const lines = [
		"## Active PorkiPi Goal Mode",
		`Goal ID: ${goal.id}`,
		`Objective: ${goal.objective}`,
		`Budget: ${budgetText}${goal.maxCycles > 0 ? `, max ${goal.maxCycles} cycles` : ""}`,
	];
	if (goal.verifyCommand) {
		lines.push(`Verification command (enforced automatically by host on <GOAL_COMPLETE>): ${goal.verifyCommand}`);
	}
	lines.push(
		"Operating rules for Goal Mode:",
		"- Work autonomously in focused, verifiable cycles until the objective is truly complete.",
		"- Never stop early to ask routine permission; inspect outputs, verify artifacts, fix issues, and iterate.",
		'- For long external CLI jobs (e.g. `agy`, training, renders > 30s), start them detached (`nohup <cmd> > <log> 2>&1 & echo $!`) so the model connection stays closed while waiting, then emit `<GOAL_WAIT pid="<PID>" log="<LOG_PATH>">reason</GOAL_WAIT>` to let Goal Mode poll with backoff and wake you when it finishes.',
		"- Record notable artifacts with `<GOAL_ARTIFACT>path-or-description</GOAL_ARTIFACT>` and concise cycle notes with `<GOAL_NOTE>what changed</GOAL_NOTE>`.",
		"- Only when every requirement is verified complete, end your response with `<GOAL_COMPLETE>concise verified summary</GOAL_COMPLETE>`.",
	);
	return lines.join("\n");
}

/** Build the continuation prompt for the next autonomous goal cycle. */
export function buildGoalContinuePrompt(goal: GoalCheckpoint, subprocessSummary?: string, nowMs = Date.now()): string {
	const elapsed = formatGoalDuration(getGoalElapsedMs(goal, nowMs));
	const budgetPart =
		goal.budgetMs > 0 ? ` · ${elapsed}/${formatGoalDuration(goal.budgetMs)} elapsed` : ` · ${elapsed} elapsed`;
	const parts = [
		`[GOAL CYCLE ${goal.cycle}${goal.maxCycles > 0 ? `/${goal.maxCycles}` : ""}${budgetPart}] Continue working toward the objective: ${goal.objective}`,
	];
	if (goal.lastProgressSummary) {
		parts.push(`Last checkpoint note: ${goal.lastProgressSummary}`);
	}
	if (goal.lastVerifiedArtifact) {
		parts.push(`Last verified artifact: ${goal.lastVerifiedArtifact}`);
	}
	if (subprocessSummary) {
		parts.push(`Tracked subprocess status:\n${subprocessSummary}`);
	}
	parts.push(
		"Verify your last step, push the next concrete improvement, or emit <GOAL_COMPLETE>summary</GOAL_COMPLETE> once verified done.",
	);
	return parts.join("\n\n");
}

/** Build the prompt sent when host-enforced `--verify` fails on `<GOAL_COMPLETE>`. */
export function buildGoalVerificationFailedPrompt(
	goal: GoalCheckpoint,
	verifyCommand: string,
	exitCode: number | null,
	outputTail: string,
	timedOut: boolean,
): string {
	const statusDesc = timedOut ? "timed out" : `exited with code ${exitCode ?? "unknown"}`;
	const parts = [
		`[GOAL VERIFICATION FAILED · cycle ${goal.cycle}] Host verification command \`${verifyCommand}\` ${statusDesc} when verifying <GOAL_COMPLETE>.`,
		`Objective: ${goal.objective}`,
	];
	if (outputTail.trim()) {
		parts.push(`Verification output tail:\n${outputTail.trim()}`);
	}
	parts.push(
		"Inspect and fix the root cause above, re-run verification, and only emit <GOAL_COMPLETE> once the verification command exits 0.",
	);
	return parts.join("\n\n");
}

/** Build the recovery prompt after surviving one or more transient network disconnects. */
export function buildGoalRecoveryPrompt(
	goal: GoalCheckpoint,
	errorMessage: string,
	subprocessSummary?: string,
): string {
	const parts = [
		`[GOAL RECOVERY · cycle ${goal.cycle} · reset #${goal.transientErrorCount}] Recovered from transient transport error (${errorMessage}).`,
		`Continue from the saved checkpoint for objective: ${goal.objective}`,
	];
	if (goal.lastProgressSummary) {
		parts.push(`Last checkpoint note: ${goal.lastProgressSummary}`);
	}
	if (goal.lastVerifiedArtifact) {
		parts.push(`Last verified artifact: ${goal.lastVerifiedArtifact}`);
	}
	if (subprocessSummary) {
		parts.push(
			`Tracked subprocesses (re-attach to running PIDs/logs rather than restarting them):\n${subprocessSummary}`,
		);
	}
	parts.push("Resume cleanly without restarting completed work.");
	return parts.join("\n\n");
}

/** Build the wakeup prompt after a detached subprocess exits or reaches a progress check. */
export function buildGoalSubprocessWakePrompt(
	goal: GoalCheckpoint,
	subprocessSummary: string,
	exitedCount: number,
): string {
	const header =
		exitedCount > 0
			? `[GOAL SUBPROCESS COMPLETE · cycle ${goal.cycle}] ${exitedCount} tracked background subprocess(es) finished.`
			: `[GOAL SUBPROCESS CHECK · cycle ${goal.cycle}] Periodic progress check on tracked background subprocess(es).`;
	return [
		header,
		subprocessSummary,
		`Inspect the output/logs above and continue toward: ${goal.objective} (or emit <GOAL_WAIT ...> again if still running).`,
	].join("\n\n");
}

/** Build the transformed prompt when a user force-pushes a message after an abort to continue the existing goal. */
export function buildGoalForcePushPrompt(
	goal: GoalCheckpoint,
	userMessage: string,
	subprocessSummary?: string,
): string {
	const parts = [
		`[GOAL RESUMED VIA FORCE-PUSH · ${goal.id} · cycle ${goal.cycle}] Continuing existing goal checkpoint (do NOT restart from scratch).`,
		`Objective: ${goal.objective}`,
	];
	if (goal.lastVerifiedArtifact) {
		parts.push(`Last verified artifact: ${goal.lastVerifiedArtifact}`);
	}
	if (goal.lastProgressSummary) {
		parts.push(`Last checkpoint note: ${goal.lastProgressSummary}`);
	}
	if (subprocessSummary) {
		parts.push(`Tracked subprocesses:\n${subprocessSummary}`);
	}
	parts.push(`User guidance (force-pushed):\n${userMessage}`);
	return parts.join("\n\n");
}

function workspaceCheckpointFilename(cwd: string): string {
	const canonical = getPathComparisonKey(canonicalWorkspacePath(cwd));
	const base =
		basename(canonical)
			.replace(/[^a-zA-Z0-9._-]+/g, "-")
			.slice(0, 32) || "workspace";
	const hash = createHash("sha256").update(canonical).digest("hex").slice(0, 12);
	return `${base}-${hash}.json`;
}

const VALID_GOAL_STATUSES = new Set<string>(["active", "paused", "completed", "cancelled", "failed"]);
const VALID_SUBPROC_STATUSES = new Set<string>(["running", "exited", "unknown"]);

function isNonNegativeFinite(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isOptionalString(value: unknown): boolean {
	return value === undefined || typeof value === "string";
}

function isOptionalNonNegativeFinite(value: unknown): boolean {
	return value === undefined || isNonNegativeFinite(value);
}

function isValidSubprocessRef(raw: unknown): raw is GoalSubprocessRef {
	if (typeof raw !== "object" || raw === null) return false;
	const p = raw as Record<string, unknown>;
	return (
		typeof p.command === "string" &&
		typeof p.toolName === "string" &&
		typeof p.status === "string" &&
		VALID_SUBPROC_STATUSES.has(p.status) &&
		isNonNegativeFinite(p.startedAtMs) &&
		isNonNegativeFinite(p.updatedAtMs) &&
		(p.pid === undefined || (typeof p.pid === "number" && Number.isInteger(p.pid) && p.pid > 0)) &&
		isOptionalString(p.procStartTag) &&
		isOptionalString(p.logPath) &&
		isOptionalString(p.reason) &&
		isOptionalString(p.lastOutputLine)
	);
}

function isValidGoalCheckpoint(raw: unknown): raw is GoalCheckpoint {
	if (typeof raw !== "object" || raw === null) return false;
	const obj = raw as Record<string, unknown>;
	return (
		obj.version === 1 &&
		typeof obj.id === "string" &&
		typeof obj.cwd === "string" &&
		typeof obj.objective === "string" &&
		typeof obj.status === "string" &&
		VALID_GOAL_STATUSES.has(obj.status) &&
		isOptionalString(obj.sessionId) &&
		(obj.ownerPid === undefined || (typeof obj.ownerPid === "number" && Number.isInteger(obj.ownerPid))) &&
		isOptionalString(obj.verifyCommand) &&
		isOptionalString(obj.lastVerifiedArtifact) &&
		isOptionalString(obj.lastProgressSummary) &&
		isOptionalString(obj.lastError) &&
		isNonNegativeFinite(obj.createdAtMs) &&
		isNonNegativeFinite(obj.updatedAtMs) &&
		isOptionalNonNegativeFinite(obj.accumulatedElapsedMs) &&
		isOptionalNonNegativeFinite(obj.activeSinceMs) &&
		isNonNegativeFinite(obj.budgetMs) &&
		isNonNegativeFinite(obj.maxCycles) &&
		isNonNegativeFinite(obj.cycle) &&
		isNonNegativeFinite(obj.transientErrorCount) &&
		isNonNegativeFinite(obj.consecutiveTransientErrors) &&
		Array.isArray(obj.pendingSubprocesses) &&
		obj.pendingSubprocesses.every(isValidSubprocessRef) &&
		Array.isArray(obj.cycles)
	);
}

/** Atomic fsynced mode-0600 checkpoint persistence per canonical workspace directory. */
export class GoalStore {
	private readonly dir: string;

	constructor(dir: string) {
		this.dir = dir;
	}

	getPath(cwd: string): string {
		return join(this.dir, workspaceCheckpointFilename(cwd));
	}

	save(checkpoint: GoalCheckpoint): string {
		mkdirSync(this.dir, { recursive: true, mode: 0o700 });
		const filePath = this.getPath(checkpoint.cwd);
		const tmpPath = `${filePath}.tmp.${process.pid}.${randomBytes(3).toString("hex")}`;
		let fd: number | undefined;
		try {
			fd = openSync(tmpPath, constants.O_CREAT | constants.O_TRUNC | constants.O_WRONLY, 0o600);
			writeFileSync(fd, `${JSON.stringify(checkpoint, null, 2)}\n`, { encoding: "utf-8" });
			fsyncSync(fd);
			closeSync(fd);
			fd = undefined;
			renameSync(tmpPath, filePath);
			return filePath;
		} catch (error) {
			if (fd !== undefined) {
				try {
					closeSync(fd);
				} catch {
					// ignore close errors
				}
			}
			try {
				rmSync(tmpPath, { force: true });
			} catch {
				// Ignore non-fatal temp file cleanup errors
			}
			throw error;
		}
	}

	load(cwd: string): GoalCheckpoint | undefined {
		const filePath = this.getPath(cwd);
		if (!existsSync(filePath)) return undefined;
		try {
			const parsed = JSON.parse(readFileSync(filePath, "utf-8")) as unknown;
			return isValidGoalCheckpoint(parsed) ? parsed : undefined;
		} catch {
			return undefined;
		}
	}

	listRecent(limit = 10): GoalCheckpoint[] {
		if (!existsSync(this.dir)) return [];
		const items: GoalCheckpoint[] = [];
		try {
			for (const name of readdirSync(this.dir)) {
				if (!name.endsWith(".json")) continue;
				try {
					const parsed = JSON.parse(readFileSync(join(this.dir, name), "utf-8")) as unknown;
					if (isValidGoalCheckpoint(parsed)) items.push(parsed);
				} catch {
					// Ignore unreadable checkpoint files
				}
			}
		} catch {
			return [];
		}
		items.sort((a, b) => b.updatedAtMs - a.updatedAtMs);
		return items.slice(0, limit);
	}

	clear(cwd: string): void {
		const filePath = this.getPath(cwd);
		try {
			rmSync(filePath, { force: true });
		} catch {
			// Ignore non-fatal cleanup errors
		}
	}
}
