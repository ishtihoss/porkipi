import { randomBytes } from "node:crypto";
import {
	appendFileSync,
	existsSync,
	mkdirSync,
	readdirSync,
	readFileSync,
	renameSync,
	statSync,
	unlinkSync,
	writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { gunzipSync, gzipSync } from "node:zlib";
import { type TurnMetrics, toSystemLocalDateParts, type WorklogEntry, type WorklogKind } from "./helpers.ts";

/** Hard disk bounds: ~1 MB active file + up to 20 gzipped archives (~2 MB total compressed) + 10yr daily rollups. */
export const WORKLOG_MAX_CURRENT_BYTES = 1_000_000;
export const WORKLOG_MAX_ARCHIVES = 20;
export const WORKLOG_MAX_DAILY_ROWS = 3650;
const ROTATE_LOCK_STALE_MS = 30_000;

export interface CompactTurnTelemetry {
	in?: number;
	cr?: number;
	out?: number;
	th?: number;
	tps?: number;
	df?: number;
	df_th?: number;
	a_th?: number;
	tps_th?: number;
	df_vis?: number;
	a_vis?: number;
	tps_vis?: number;
	th_dup?: number;
	kv?: number;
	ttft?: number;
	pw_src?: "post_stage" | "post_compact" | "session_resume";
	pw_ok?: "parked" | "aborted" | "error";
}

export interface PersistedWorklogRecord {
	ts: number;
	sid: string;
	k: WorklogKind;
	t: string;
	m?: CompactTurnTelemetry;
}

export interface DailyWorklogRollup {
	date: string; // YYYY-MM-DD (local)
	turns: number;
	promptNew: number;
	promptReused: number;
	outputTokens: number;
	reasoningTokens: number;
	// Weighted/summed accumulators so multiple archives for the same day merge losslessly
	tpsSum: number;
	tpsCount: number;
	dflashSum: number;
	dflashCount: number;
	kvSum: number;
	kvCount: number;
}

export interface WorklogStorageStats {
	currentBytes: number;
	archiveCount: number;
	archiveBytes: number;
	dailyBytes: number;
	totalBytes: number;
}

export function formatLocalDateKey(timestampMs: number): string {
	const { yyyy, mm, dd } = toSystemLocalDateParts(timestampMs);
	return `${yyyy}-${mm}-${dd}`;
}

export function formatWorklogDateTime(timestampMs: number): string {
	const { mm, dd, hh, mi, ss } = toSystemLocalDateParts(timestampMs);
	return `${mm}-${dd} ${hh}:${mi}:${ss}`;
}

let archiveSeq = 0;

export function formatFileStamp(timestampMs: number): string {
	const { yyyy, mm, dd, hh, mi, ss } = toSystemLocalDateParts(timestampMs);
	const ms = String(timestampMs % 1000).padStart(3, "0");
	return `${yyyy}${mm}${dd}-${hh}${mi}${ss}-${ms}`;
}

export function toCompactTurnTelemetry(m: TurnMetrics): CompactTurnTelemetry {
	const out: CompactTurnTelemetry = {};
	if (m.promptNew > 0) out.in = Math.round(m.promptNew);
	if (m.promptReused > 0) out.cr = Math.round(m.promptReused);
	if (m.predictedTokens > 0) out.out = Math.round(m.predictedTokens);
	if (m.reasoningTokens > 0) out.th = Math.round(m.reasoningTokens);
	if (m.decodeTokPerSec && m.decodeTokPerSec > 0) out.tps = Number(m.decodeTokPerSec.toFixed(2));
	if (m.dflashTokPerRound && m.dflashTokPerRound > 0) out.df = Number(m.dflashTokPerRound.toFixed(2));
	if (m.dflashThinkTokPerRound && m.dflashThinkTokPerRound > 0) {
		out.df_th = Number(m.dflashThinkTokPerRound.toFixed(2));
	}
	if (m.dflashThinkAlpha !== undefined) out.a_th = Number(m.dflashThinkAlpha.toFixed(3));
	if (m.thinkDecodeTokPerSec && m.thinkDecodeTokPerSec > 0) {
		out.tps_th = Number(m.thinkDecodeTokPerSec.toFixed(2));
	}
	if (m.dflashVisTokPerRound && m.dflashVisTokPerRound > 0) {
		out.df_vis = Number(m.dflashVisTokPerRound.toFixed(2));
	}
	if (m.dflashVisAlpha !== undefined) out.a_vis = Number(m.dflashVisAlpha.toFixed(3));
	if (m.visDecodeTokPerSec && m.visDecodeTokPerSec > 0) {
		out.tps_vis = Number(m.visDecodeTokPerSec.toFixed(2));
	}
	if (m.thinkRedundancyPct !== undefined && m.thinkRedundancyPct > 0) {
		out.th_dup = Math.round(m.thinkRedundancyPct);
	}
	if (m.kvHitRate !== undefined) out.kv = Number(m.kvHitRate.toFixed(1));
	if (m.ttftMs !== undefined) out.ttft = Math.round(m.ttftMs);
	if (m.prewarmSource) out.pw_src = m.prewarmSource;
	if (m.prewarmOutcome) out.pw_ok = m.prewarmOutcome;
	return out;
}

function ensureDir(dir: string): void {
	mkdirSync(dir, { recursive: true, mode: 0o700 });
}

function parseJsonlRecords(raw: string): PersistedWorklogRecord[] {
	const out: PersistedWorklogRecord[] = [];
	for (const line of raw.split("\n")) {
		const trimmed = line.trim();
		if (!trimmed) continue;
		try {
			const obj = JSON.parse(trimmed) as Partial<PersistedWorklogRecord>;
			if (
				typeof obj.ts === "number" &&
				Number.isFinite(obj.ts) &&
				typeof obj.sid === "string" &&
				typeof obj.k === "string" &&
				typeof obj.t === "string"
			) {
				out.push(obj as PersistedWorklogRecord);
			}
		} catch {
			// Skip malformed or partial lines defensively
		}
	}
	return out;
}

function listArchiveNamesSorted(dir: string): string[] {
	if (!existsSync(dir)) return [];
	return readdirSync(dir)
		.filter((name) => name.startsWith("archive-") && name.endsWith(".jsonl.gz"))
		.sort(); // chronological because names start with archive-YYYYMMDD-HHMMSS-
}

function readArchiveRecords(filePath: string): PersistedWorklogRecord[] {
	try {
		const gz = readFileSync(filePath);
		const text = gunzipSync(gz).toString("utf-8");
		return parseJsonlRecords(text);
	} catch {
		return [];
	}
}

export function foldRecordsIntoRollups(
	records: ReadonlyArray<PersistedWorklogRecord>,
	target: Map<string, DailyWorklogRollup>,
): void {
	for (const rec of records) {
		if (rec.k !== "TURN" || !rec.m) continue;
		const date = formatLocalDateKey(rec.ts);
		let row = target.get(date);
		if (!row) {
			row = {
				date,
				turns: 0,
				promptNew: 0,
				promptReused: 0,
				outputTokens: 0,
				reasoningTokens: 0,
				tpsSum: 0,
				tpsCount: 0,
				dflashSum: 0,
				dflashCount: 0,
				kvSum: 0,
				kvCount: 0,
			};
			target.set(date, row);
		}
		row.turns += 1;
		row.promptNew += rec.m.in ?? 0;
		row.promptReused += rec.m.cr ?? 0;
		row.outputTokens += rec.m.out ?? 0;
		row.reasoningTokens += rec.m.th ?? 0;
		if (typeof rec.m.tps === "number" && rec.m.tps > 0) {
			row.tpsSum += rec.m.tps;
			row.tpsCount += 1;
		}
		if (typeof rec.m.df === "number" && rec.m.df > 0) {
			row.dflashSum += rec.m.df;
			row.dflashCount += 1;
		}
		if (typeof rec.m.kv === "number" && rec.m.kv >= 0) {
			row.kvSum += rec.m.kv;
			row.kvCount += 1;
		}
	}
}

function loadDailyRollupMap(dailyPath: string): Map<string, DailyWorklogRollup> {
	const map = new Map<string, DailyWorklogRollup>();
	if (!existsSync(dailyPath)) return map;
	try {
		const raw = readFileSync(dailyPath, "utf-8");
		for (const line of raw.split("\n")) {
			const trimmed = line.trim();
			if (!trimmed) continue;
			try {
				const r = JSON.parse(trimmed) as Partial<DailyWorklogRollup>;
				if (typeof r.date === "string" && typeof r.turns === "number") {
					map.set(r.date, {
						date: r.date,
						turns: r.turns,
						promptNew: r.promptNew ?? 0,
						promptReused: r.promptReused ?? 0,
						outputTokens: r.outputTokens ?? 0,
						reasoningTokens: r.reasoningTokens ?? 0,
						tpsSum: r.tpsSum ?? 0,
						tpsCount: r.tpsCount ?? 0,
						dflashSum: r.dflashSum ?? 0,
						dflashCount: r.dflashCount ?? 0,
						kvSum: r.kvSum ?? 0,
						kvCount: r.kvCount ?? 0,
					});
				}
			} catch {
				// Ignore malformed row
			}
		}
	} catch {
		// Ignore read error
	}
	return map;
}

function writeDailyRollupMapAtomic(dailyPath: string, map: Map<string, DailyWorklogRollup>, maxRows: number): void {
	const sorted = Array.from(map.values())
		.sort((a, b) => a.date.localeCompare(b.date))
		.slice(-maxRows);
	const payload = sorted.map((r) => JSON.stringify(r)).join("\n") + (sorted.length > 0 ? "\n" : "");
	const tmpPath = `${dailyPath}.${process.pid}.${randomBytes(3).toString("hex")}.tmp`;
	writeFileSync(tmpPath, payload, { encoding: "utf-8", mode: 0o600 });
	renameSync(tmpPath, dailyPath);
}

function tryAcquireRotateLock(lockPath: string): boolean {
	try {
		writeFileSync(lockPath, `${process.pid}\n`, { flag: "wx", mode: 0o600 });
		return true;
	} catch (err) {
		const code = (err as NodeJS.ErrnoException)?.code;
		if (code !== "EEXIST") return false;
		// Clean up stale lock left by a crashed process
		try {
			const st = statSync(lockPath);
			if (Date.now() - st.mtimeMs > ROTATE_LOCK_STALE_MS) {
				unlinkSync(lockPath);
				writeFileSync(lockPath, `${process.pid}\n`, { flag: "wx", mode: 0o600 });
				return true;
			}
		} catch {
			return false;
		}
		return false;
	}
}

export interface WorklogStoreOptions {
	dir: string;
	maxCurrentBytes?: number;
	maxArchives?: number;
	maxDailyRows?: number;
}

/**
 * Bounded, multi-tab-safe local worklog store.
 * - Appends compact NDJSON records atomically to `current.jsonl`.
 * - Rotates at `maxCurrentBytes` (default 1 MB) into gzipped archives (~8-10x smaller).
 * - Prunes oldest archives above `maxArchives` (default 20 ≈ 2 MB total ceiling),
 *   folding pruned TURN telemetry into `daily-stats.jsonl` before deletion.
 */
export class WorklogStore {
	readonly dir: string;
	readonly currentPath: string;
	readonly dailyPath: string;
	readonly exportsDir: string;
	private readonly lockPath: string;
	private readonly maxCurrentBytes: number;
	private readonly maxArchives: number;
	private readonly maxDailyRows: number;

	constructor(options: WorklogStoreOptions) {
		this.dir = options.dir;
		this.currentPath = join(this.dir, "current.jsonl");
		this.dailyPath = join(this.dir, "daily-stats.jsonl");
		this.exportsDir = join(this.dir, "exports");
		this.lockPath = join(this.dir, "rotate.lock");
		this.maxCurrentBytes = options.maxCurrentBytes ?? WORKLOG_MAX_CURRENT_BYTES;
		this.maxArchives = options.maxArchives ?? WORKLOG_MAX_ARCHIVES;
		this.maxDailyRows = options.maxDailyRows ?? WORKLOG_MAX_DAILY_ROWS;
	}

	/** Append one record safely (POSIX atomic for short NDJSON lines) and rotate if over threshold. */
	append(record: PersistedWorklogRecord): void {
		try {
			ensureDir(this.dir);
			// Clamp text to keep single NDJSON line strictly under POSIX PIPE_BUF (4096B) for multi-tab atomicity
			const safeRecord: PersistedWorklogRecord =
				record.t.length > 1000 ? { ...record, t: `${record.t.slice(0, 999)}…` } : record;
			const line = `${JSON.stringify(safeRecord)}\n`;
			appendFileSync(this.currentPath, line, { encoding: "utf-8", mode: 0o600 });
			if (statSync(this.currentPath).size >= this.maxCurrentBytes) {
				this.maybeRotateAndPrune();
			}
		} catch {
			// Non-fatal: never interrupt an interactive coding session due to disk IO
		}
	}

	/** Rotate `current.jsonl` -> `archive-*.jsonl.gz` when >= maxCurrentBytes, and fold+prune excess archives. */
	maybeRotateAndPrune(): void {
		try {
			const hasCurrent = existsSync(this.currentPath);
			const needsRotate = hasCurrent && statSync(this.currentPath).size >= this.maxCurrentBytes;
			const archivesBefore = listArchiveNamesSorted(this.dir);
			const needsPrune = archivesBefore.length > this.maxArchives;
			if (!needsRotate && !needsPrune) return;

			if (!tryAcquireRotateLock(this.lockPath)) return;
			try {
				if (existsSync(this.currentPath) && statSync(this.currentPath).size >= this.maxCurrentBytes) {
					const stamp = formatFileStamp(Date.now());
					const seq = String(++archiveSeq).padStart(4, "0");
					const nonce = randomBytes(3).toString("hex");
					const stagingPath = join(this.dir, `.rotating-${process.pid}-${nonce}.jsonl`);
					renameSync(this.currentPath, stagingPath);
					let archivedOk = false;
					try {
						const raw = readFileSync(stagingPath);
						const gz = gzipSync(raw, { level: 6 });
						const archiveTmp = join(this.dir, `.archive-${stamp}-${seq}-${nonce}.tmp`);
						const archiveFinal = join(this.dir, `archive-${stamp}-${seq}-${nonce}.jsonl.gz`);
						writeFileSync(archiveTmp, gz, { mode: 0o600 });
						renameSync(archiveTmp, archiveFinal);
						archivedOk = true;
					} finally {
						if (archivedOk) {
							try {
								unlinkSync(stagingPath);
							} catch {
								// Ignore cleanup error
							}
						} else if (!existsSync(this.currentPath)) {
							try {
								renameSync(stagingPath, this.currentPath);
							} catch {
								// Ignore restore error
							}
						}
					}
				}

				// Prune oldest archives above maxArchives, folding their TURN telemetry into daily-stats.jsonl first.
				const archives = listArchiveNamesSorted(this.dir);
				if (archives.length > this.maxArchives) {
					const excess = archives.slice(0, archives.length - this.maxArchives);
					const rollups = loadDailyRollupMap(this.dailyPath);
					for (const name of excess) {
						const fullPath = join(this.dir, name);
						foldRecordsIntoRollups(readArchiveRecords(fullPath), rollups);
						try {
							unlinkSync(fullPath);
						} catch {
							// Ignore unlink error
						}
					}
					writeDailyRollupMapAtomic(this.dailyPath, rollups, this.maxDailyRows);
				}
			} finally {
				try {
					unlinkSync(this.lockPath);
				} catch {
					// Ignore unlock error
				}
			}
		} catch {
			// Non-fatal
		}
	}

	/** Load the latest records for a specific session (for `--continue` / `--resume` hydration). */
	loadSessionEntries(sessionId: string, limit = 500): WorklogEntry[] {
		if (!sessionId) return [];
		const collected: WorklogEntry[] = [];
		try {
			const sources: PersistedWorklogRecord[][] = [];
			let matchedCount = 0;
			if (existsSync(this.currentPath)) {
				const curr = parseJsonlRecords(readFileSync(this.currentPath, "utf-8"));
				sources.push(curr);
				matchedCount += curr.filter((r) => r.sid === sessionId).length;
			}
			// Walk backwards through archives (at most maxArchives, ~20 tiny gzips) until we hit `limit`.
			const archives = listArchiveNamesSorted(this.dir).reverse();
			for (const name of archives) {
				if (matchedCount >= limit) break;
				const recs = readArchiveRecords(join(this.dir, name));
				const hits = recs.filter((r) => r.sid === sessionId).length;
				if (hits > 0) {
					sources.unshift(recs);
					matchedCount += hits;
				}
			}
			for (const chunk of sources) {
				for (const rec of chunk) {
					if (rec.sid !== sessionId) continue;
					collected.push({ timestampMs: rec.ts, kind: rec.k, text: rec.t });
				}
			}
		} catch {
			// Return whatever we safely collected
		}
		return collected.slice(-limit);
	}

	/** Load the most recent records across ALL sessions for cross-session history browsing. */
	loadRecentRecords(limit = 400): PersistedWorklogRecord[] {
		const collected: PersistedWorklogRecord[] = [];
		try {
			const archives = listArchiveNamesSorted(this.dir);
			const chunks: PersistedWorklogRecord[][] = [];
			let count = 0;
			if (existsSync(this.currentPath)) {
				const curr = parseJsonlRecords(readFileSync(this.currentPath, "utf-8"));
				chunks.unshift(curr);
				count += curr.length;
			}
			for (let i = archives.length - 1; i >= 0 && count < limit; i--) {
				const recs = readArchiveRecords(join(this.dir, archives[i]));
				chunks.unshift(recs);
				count += recs.length;
			}
			for (const chunk of chunks) {
				for (const rec of chunk) collected.push(rec);
			}
		} catch {
			// Non-fatal
		}
		return collected.slice(-limit);
	}

	/**
	 * Build a complete daily rollup view combining archived `daily-stats.jsonl` (pruned history)
	 * PLUS live archives + `current.jsonl` so today's & recent days' rollups are always up-to-date.
	 */
	loadCombinedDailyRollups(): DailyWorklogRollup[] {
		const map = loadDailyRollupMap(this.dailyPath);
		try {
			for (const name of listArchiveNamesSorted(this.dir)) {
				foldRecordsIntoRollups(readArchiveRecords(join(this.dir, name)), map);
			}
			if (existsSync(this.currentPath)) {
				foldRecordsIntoRollups(parseJsonlRecords(readFileSync(this.currentPath, "utf-8")), map);
			}
		} catch {
			// Non-fatal
		}
		return Array.from(map.values()).sort((a, b) => a.date.localeCompare(b.date));
	}

	/** Compute exact disk footprint of the bounded worklog directory. */
	getStorageStats(): WorklogStorageStats {
		let currentBytes = 0;
		let archiveBytes = 0;
		let archiveCount = 0;
		let dailyBytes = 0;
		try {
			if (existsSync(this.currentPath)) currentBytes = statSync(this.currentPath).size;
			if (existsSync(this.dailyPath)) dailyBytes = statSync(this.dailyPath).size;
			for (const name of listArchiveNamesSorted(this.dir)) {
				archiveCount += 1;
				archiveBytes += statSync(join(this.dir, name)).size;
			}
		} catch {
			// Non-fatal
		}
		return {
			currentBytes,
			archiveCount,
			archiveBytes,
			dailyBytes,
			totalBytes: currentBytes + archiveBytes + dailyBytes,
		};
	}

	/** Export entries cleanly to a timestamped Markdown snapshot inside `porkipi-worklog/exports/`. */
	exportMarkdown(title: string, entries: ReadonlyArray<WorklogEntry>, customPath?: string): string {
		ensureDir(this.exportsDir);
		const nowMs = Date.now();
		const stamp = formatFileStamp(nowMs);
		let outPath = customPath?.trim() ? customPath.trim() : join(this.exportsDir, `worklog-${stamp}.md`);
		if (outPath.startsWith("~/")) {
			outPath = join(homedir(), outPath.slice(2));
		}
		ensureDir(dirname(outPath));
		const lines = [
			`# ${title}`,
			"",
			`Exported: ${formatLocalDateKey(nowMs)} ${formatWorklogDateTime(nowMs).slice(6)} (${entries.length} events)`,
			"",
			"| Timestamp | Stage | Detail |",
			"|-----------|-------|--------|",
			...entries.map((e) => {
				const safeText = e.text.replace(/\|/g, "\\|").replace(/[\r\n]+/g, " ");
				return `| \`${formatWorklogDateTime(e.timestampMs)}\` | \`${e.kind}\` | ${safeText} |`;
			}),
			"",
		];
		writeFileSync(outPath, lines.join("\n"), { encoding: "utf-8", mode: 0o600 });
		return outPath;
	}

	/** Export daily rollup summary cleanly to Markdown. */
	exportDailyMarkdown(rollups: ReadonlyArray<DailyWorklogRollup>, customPath?: string): string {
		ensureDir(this.exportsDir);
		const nowMs = Date.now();
		const stamp = formatFileStamp(nowMs);
		let outPath = customPath?.trim() ? customPath.trim() : join(this.exportsDir, `daily-rollup-${stamp}.md`);
		if (outPath.startsWith("~/")) {
			outPath = join(homedir(), outPath.slice(2));
		}
		ensureDir(dirname(outPath));
		const lines = [
			"# PorkiPi Daily LLM Telemetry Rollup",
			"",
			`Exported: ${formatLocalDateKey(nowMs)} ${formatWorklogDateTime(nowMs).slice(6)} (${rollups.length} days)`,
			"",
			"| Date | Turns | Avg Decode | Avg DFlash | Avg KV Hit | Think % | Prompt New | Prompt Cached | Output Tokens |",
			"|------|------:|-----------:|-----------:|-----------:|--------:|-----------:|--------------:|--------------:|",
			...rollups.map((d) => {
				const tps = d.tpsCount > 0 ? `${(d.tpsSum / d.tpsCount).toFixed(1)} t/s` : "n/a";
				const df = d.dflashCount > 0 ? `${(d.dflashSum / d.dflashCount).toFixed(2)}x` : "n/a";
				const kv = d.kvCount > 0 ? `${Math.round(d.kvSum / d.kvCount)}%` : "n/a";
				const th = d.outputTokens > 0 ? `${Math.round((d.reasoningTokens / d.outputTokens) * 100)}%` : "n/a";
				return `| ${d.date} | ${d.turns} | ${tps} | ${df} | ${kv} | ${th} | ${d.promptNew.toLocaleString()} | ${d.promptReused.toLocaleString()} | ${d.outputTokens.toLocaleString()} |`;
			}),
			"",
		];
		writeFileSync(outPath, lines.join("\n"), { encoding: "utf-8", mode: 0o600 });
		return outPath;
	}
}

export function formatBytesCompact(bytes: number): string {
	if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
	if (bytes < 1024) return `${Math.round(bytes)} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
	return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
