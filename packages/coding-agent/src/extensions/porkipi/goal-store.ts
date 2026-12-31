/**
 * Persistent checkpoint store and pure helpers for PorkiPi Goal Mode (`/goal`).
 *
 * Goal Mode drives multi-hour autonomous loops (e.g. iterative builds, renders,
 * asset design, or external CLI waits like `agy`) while surviving transient
 * network resets (`ECONNRESET`, `terminated`, `fetch failed`), re-attaching to
 * background subprocesses by PID/log file, and resuming cleanly on Option+M
 * force-push instead of restarting.
 */

import { createHash, randomBytes } from "node:crypto";
import {
	closeSync,
	existsSync,
	mkdirSync,
	openSync,
	readdirSync,
	readFileSync,
	readSync,
	renameSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { basename, isAbsolute, join, resolve } from "node:path";
import type { SessionRetryPolicyOverride } from "../../core/extensions/types.ts";

export const GOAL_MIN_MAX_RETRIES = 8;
export const GOAL_MIN_MAX_RETRY_DELAY_MS = 120_000;
export const GOAL_DEFAULT_BUDGET_MS = 4 * 60 * 60 * 1000; // 4 hours
export const GOAL_DEFAULT_MAX_CYCLES = 200;
export const GOAL_MAX_CYCLE_HISTORY = 50;
export const GOAL_MAX_TRACKED_SUBPROCESSES = 8;
const LOG_TAIL_READ_BYTES = 32 * 1024;

/** Runtime retry policy floor applied while a Goal Mode loop is active. */
export const GOAL_RETRY_OVERRIDE: SessionRetryPolicyOverride = {
	maxRetries: GOAL_MIN_MAX_RETRIES,
	maxAgentDelayMs: GOAL_MIN_MAX_RETRY_DELAY_MS,
	providerMaxRetries: GOAL_MIN_MAX_RETRIES,
	providerMaxRetryDelayMs: GOAL_MIN_MAX_RETRY_DELAY_MS,
};

export type GoalStatus = "active" | "paused" | "completed" | "cancelled" | "failed";

export interface GoalSubprocessRef {
	pid?: number;
	command: string;
	toolName: string;
	logPath?: string;
	reason?: string;
	startedAtMs: number;
	updatedAtMs: number;
	status: "running" | "exited" | "unknown";
	lastOutputLine?: string;
}

export interface GoalCycleRecord {
	cycle: number;
	startedAtMs: number;
	endedAtMs: number;
	outcome: "progress" | "waiting" | "transient_error" | "paused_abort" | "completed" | "failed";
	summary: string;
	verifiedArtifact?: string;
	errorMessage?: string;
}

export interface GoalCheckpoint {
	id: string;
	version: 1;
	cwd: string;
	sessionId?: string;
	objective: string;
	verifyCommand?: string;
	status: GoalStatus;
	createdAtMs: number;
	updatedAtMs: number;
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

/** Format a duration in ms compactly (e.g. `4h00m`, `18m`, `45s`). */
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
		const verifyQuoted = /^--verify(?:=|\s+)(?:"([^"]+)"|'([^']+)')(?:\s+([\s\S]*))?$/i.exec(rest);
		if (verifyQuoted) {
			verifyCommand = (verifyQuoted[1] ?? verifyQuoted[2] ?? "").trim() || undefined;
			rest = (verifyQuoted[3] ?? "").trim();
			continue;
		}
		const verifyUnquoted = /^--verify(?:=|\s+)(\S+)(?:\s+([\s\S]*))?$/i.exec(rest);
		if (verifyUnquoted) {
			verifyCommand = verifyUnquoted[1].trim() || undefined;
			rest = (verifyUnquoted[2] ?? "").trim();
			continue;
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
 * Parse structured goal directives emitted by the assistant in its response text:
 * - `<GOAL_COMPLETE>summary</GOAL_COMPLETE>`
 * - `<GOAL_ARTIFACT>path or artifact</GOAL_ARTIFACT>`
 * - `<GOAL_NOTE>one-line checkpoint note</GOAL_NOTE>`
 * - `<GOAL_WAIT pid="12345" log="/tmp/agy.log">reason</GOAL_WAIT>`
 */
export function parseGoalDirectives(text: string): ParsedGoalDirectives {
	const result: ParsedGoalDirectives = {};
	if (!text) return result;

	const completeMatch = /<GOAL_COMPLETE>([\s\S]*?)<\/GOAL_COMPLETE>/i.exec(text);
	if (completeMatch) {
		result.completeSummary = completeMatch[1].trim() || "Objective achieved";
	}

	const artifactMatches = Array.from(text.matchAll(/<GOAL_ARTIFACT>([\s\S]*?)<\/GOAL_ARTIFACT>/gi));
	if (artifactMatches.length > 0) {
		const lastArtifact = artifactMatches[artifactMatches.length - 1][1].trim();
		if (lastArtifact) result.artifact = lastArtifact;
	}

	const noteMatches = Array.from(text.matchAll(/<GOAL_NOTE>([\s\S]*?)<\/GOAL_NOTE>/gi));
	if (noteMatches.length > 0) {
		const lastNote = noteMatches[noteMatches.length - 1][1].trim();
		if (lastNote) result.note = lastNote;
	}

	const waitMatch = /<GOAL_WAIT([^>]*)>([\s\S]*?)<\/GOAL_WAIT>/i.exec(text);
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
	}

	return result;
}

/**
 * Extract the most likely output log file path from a shell command (redirections or `tee`),
 * skipping `/dev/null` and descriptor redirects like `2>&1`.
 */
export function extractCommandLogPath(command: string): string | undefined {
	if (!command) return undefined;
	const candidates: string[] = [];

	// Match `> /path/to/file`, `>> /path/to/file`, `1> file`, `&> file`
	const redirectRegex = /(?:^|[\s;|&])(?:[12&])?>>?\s*(?:"([^"]+)"|'([^']+)'|([^\s;&|<>]+))/g;
	for (const match of command.matchAll(redirectRegex)) {
		const target = (match[1] ?? match[2] ?? match[3] ?? "").trim();
		if (!target || target.startsWith("&") || target === "/dev/null" || target === "/dev/stderr") continue;
		candidates.push(target);
	}

	// Match `tee [-a] /path/to/file`
	const teeRegex = /\btee(?:\s+-a)?\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|<>]+))/g;
	for (const match of command.matchAll(teeRegex)) {
		const target = (match[1] ?? match[2] ?? match[3] ?? "").trim();
		if (!target || target.startsWith("-") || target === "/dev/null") continue;
		candidates.push(target);
	}

	return candidates.length > 0 ? candidates[candidates.length - 1] : undefined;
}

/** Check whether a numeric OS PID is currently alive (signal 0). */
export function isPidAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch (error) {
		// EPERM means the process exists but belongs to another user.
		const code =
			typeof error === "object" && error !== null && "code" in error
				? (error as { code?: unknown }).code
				: undefined;
		return code === "EPERM";
	}
}

function resolveLogPath(logPath: string, baseDir?: string): string {
	if (!baseDir || isAbsolute(logPath)) return logPath;
	return resolve(baseDir, logPath);
}

/** Read the trailing lines of a log file without loading huge files fully into memory. */
export function readLogTail(logPath: string, maxLines = 20, maxChars = 1600, baseDir?: string): string | undefined {
	if (!logPath) return undefined;
	const resolvedPath = resolveLogPath(logPath, baseDir);
	if (!existsSync(resolvedPath)) return undefined;
	let fd: number | undefined;
	try {
		const st = statSync(resolvedPath);
		if (!st.isFile() || st.size === 0) return undefined;
		const readBytes = Math.min(st.size, LOG_TAIL_READ_BYTES);
		const startOffset = Math.max(0, st.size - readBytes);
		const buffer = Buffer.alloc(readBytes);
		fd = openSync(resolvedPath, "r");
		const bytesRead = readSync(fd, buffer, 0, readBytes, startOffset);
		const raw = buffer.subarray(0, bytesRead).toString("utf-8").replace(/\r\n?/g, "\n");
		const lines = raw
			.split("\n")
			.map((l) => l.trimEnd())
			.filter((l) => l.length > 0);
		if (lines.length === 0) return undefined;
		let tail = lines.slice(-maxLines).join("\n");
		if (tail.length > maxChars) {
			tail = tail.slice(tail.length - maxChars);
		}
		return tail;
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
}

/** Probe tracked subprocesses for PID liveness and log tails so recovery can re-attach cleanly. */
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
	const checkAlive = options?.pidAlive ?? isPidAlive;
	const tailReader = options?.readTail ?? ((p: string) => readLogTail(p, 12, 900, baseDir));

	const updated: GoalSubprocessRef[] = [];
	const active: GoalSubprocessRef[] = [];
	const newlyExited: GoalSubprocessRef[] = [];
	const summaryLines: string[] = [];

	for (const proc of subprocesses) {
		const next: GoalSubprocessRef = { ...proc, updatedAtMs: nowMs };
		const tail = proc.logPath ? tailReader(proc.logPath) : undefined;
		if (tail) {
			const tailLines = tail.split("\n").filter((l) => l.trim().length > 0);
			if (tailLines.length > 0) {
				next.lastOutputLine = tailLines[tailLines.length - 1].slice(0, 160);
			}
		}

		if (proc.pid !== undefined) {
			const alive = checkAlive(proc.pid);
			if (alive) {
				next.status = "running";
				active.push(next);
			} else {
				if (proc.status === "running") {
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
		summaryLines.push(
			`- [${next.status.toUpperCase()}] ${next.toolName} (${pidPart}${logPart}): ${next.command.slice(0, 140)}${tailPart}`,
		);
	}

	return { updated, active, newlyExited, summaryLines };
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

/** Create a brand new active GoalCheckpoint ready for persistence. */
export function createGoalCheckpoint(params: {
	cwd: string;
	sessionId?: string;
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
		cwd: resolve(params.cwd),
		...(params.sessionId ? { sessionId: params.sessionId } : {}),
		objective: params.objective.trim(),
		...(params.verifyCommand ? { verifyCommand: params.verifyCommand } : {}),
		status: "active",
		createdAtMs: now,
		updatedAtMs: now,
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
	const refResolvedLog = ref.logPath ? resolveLogPath(ref.logPath, goal.cwd) : undefined;
	const idx = goal.pendingSubprocesses.findIndex(
		(existing) =>
			(ref.pid !== undefined && existing.pid === ref.pid) ||
			(refResolvedLog !== undefined &&
				existing.logPath !== undefined &&
				resolveLogPath(existing.logPath, goal.cwd) === refResolvedLog) ||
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
			...(ref.logPath === undefined && existing.logPath !== undefined ? { logPath: existing.logPath } : {}),
		};
	} else {
		goal.pendingSubprocesses.push(ref);
		if (goal.pendingSubprocesses.length > GOAL_MAX_TRACKED_SUBPROCESSES) {
			// Prefer dropping already-exited subprocesses before dropping running ones.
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
		lines.push(`Verification command: ${goal.verifyCommand}`);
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
	const elapsed = formatGoalDuration(nowMs - goal.createdAtMs);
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
	const resolved = resolve(cwd);
	const base =
		basename(resolved)
			.replace(/[^a-zA-Z0-9._-]+/g, "-")
			.slice(0, 32) || "workspace";
	const hash = createHash("sha256").update(resolved).digest("hex").slice(0, 12);
	return `${base}-${hash}.json`;
}

const VALID_GOAL_STATUSES = new Set<string>(["active", "paused", "completed", "cancelled", "failed"]);

function isNonNegativeFinite(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value) && value >= 0;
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
		isNonNegativeFinite(obj.createdAtMs) &&
		isNonNegativeFinite(obj.updatedAtMs) &&
		isNonNegativeFinite(obj.budgetMs) &&
		isNonNegativeFinite(obj.maxCycles) &&
		isNonNegativeFinite(obj.cycle) &&
		isNonNegativeFinite(obj.transientErrorCount) &&
		isNonNegativeFinite(obj.consecutiveTransientErrors) &&
		Array.isArray(obj.pendingSubprocesses) &&
		Array.isArray(obj.cycles)
	);
}

/** Atomic mode-0600 checkpoint persistence per workspace directory. */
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
		try {
			writeFileSync(tmpPath, `${JSON.stringify(checkpoint, null, 2)}\n`, { encoding: "utf-8", mode: 0o600 });
			renameSync(tmpPath, filePath);
			return filePath;
		} catch (error) {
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
