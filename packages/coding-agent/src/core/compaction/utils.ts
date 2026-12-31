/**
 * Shared utilities for compaction and branch summarization.
 */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText, type Message } from "@earendil-works/pi-ai";
import { sliceHead, sliceTail } from "../tools/truncate.ts";

// ============================================================================
// File Operation Tracking
// ============================================================================

export interface FileOperations {
	read: Set<string>;
	written: Set<string>;
	edited: Set<string>;
}

export function createFileOps(): FileOperations {
	return {
		read: new Set(),
		written: new Set(),
		edited: new Set(),
	};
}

export function cloneFileOps(src: FileOperations): FileOperations {
	return {
		read: new Set(src.read),
		written: new Set(src.written),
		edited: new Set(src.edited),
	};
}

/**
 * Extract file operations from tool calls in an assistant message, or from the nested calls
 * recorded on a tool result.
 */
export function extractFileOpsFromMessage(message: AgentMessage, fileOps: FileOperations): void {
	if (message.role === "toolResult") {
		// Calls made from codemode scripts are recorded on the script's result.
		for (const call of message.nestedCalls?.calls ?? []) addFileOp(call.name, call.arguments, fileOps);
		return;
	}
	if (message.role !== "assistant") return;
	if ("stopReason" in message && (message.stopReason === "error" || message.stopReason === "aborted")) return;
	if (!("content" in message) || !Array.isArray(message.content)) return;

	for (const block of message.content) {
		if (typeof block !== "object" || block === null) continue;
		if (!("type" in block) || block.type !== "toolCall") continue;
		if (!("arguments" in block) || !("name" in block)) continue;
		addFileOp(block.name, block.arguments as Record<string, unknown> | undefined, fileOps);
	}
}

function addFileOp(toolName: string, args: Record<string, unknown> | undefined, fileOps: FileOperations): void {
	const path = typeof args?.path === "string" ? args.path : undefined;
	if (!path) return;
	switch (toolName) {
		case "read":
			fileOps.read.add(path);
			break;
		case "write":
			fileOps.written.add(path);
			break;
		case "edit":
			fileOps.edited.add(path);
			break;
	}
}

/**
 * Compute final file lists from file operations.
 * Returns readFiles (files only read, not modified) and modifiedFiles.
 */
export function computeFileLists(fileOps: FileOperations): { readFiles: string[]; modifiedFiles: string[] } {
	const modified = new Set([...fileOps.edited, ...fileOps.written]);
	const readOnly = [...fileOps.read].filter((f) => !modified.has(f)).sort();
	const modifiedFiles = [...modified].sort();
	return { readFiles: readOnly, modifiedFiles };
}

/**
 * Format file operations as XML tags for summary.
 */
export function formatFileOperations(readFiles: string[], modifiedFiles: string[]): string {
	const sections: string[] = [];
	if (readFiles.length > 0) {
		sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
	}
	if (modifiedFiles.length > 0) {
		sections.push(`<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`);
	}
	if (sections.length === 0) return "";
	return `\n\n${sections.join("\n\n")}`;
}

/**
 * Strip trailing `<read-files>` / `<modified-files>` XML blocks when feeding an existing summary
 * back into `UPDATE_SUMMARIZATION_PROMPT`, preventing duplicate file-operation appendices without
 * altering prose that happens to mention those tags earlier in the summary.
 */
export function stripFormattedFileOperations(summary: string): string {
	let result = summary.trimEnd();
	for (;;) {
		let matched = false;
		for (const tag of ["modified-files", "read-files"] as const) {
			const closeTag = `</${tag}>`;
			if (!result.endsWith(closeTag)) continue;
			const openTag = `<${tag}>`;
			const openIdx = result.lastIndexOf(openTag);
			if (openIdx < 0) continue;
			if (openIdx > 0 && result[openIdx - 1] !== "\n") continue;
			result = result.slice(0, openIdx).trimEnd();
			matched = true;
			break;
		}
		if (!matched) break;
	}
	return result.trim();
}

// ============================================================================
// Message Serialization & Smart Tool-Output Pruning
// ============================================================================

/** Maximum characters for recent or error tool results in serialized summaries. */
const TOOL_RESULT_MAX_CHARS = 2000;
/** Number of newest tool results that retain the full 2,000-character budget. */
const RECENT_TOOL_RESULT_WINDOW = 8;
/** Compact character budget for older non-error tool dumps already digested by later turns. */
const OLDER_TOOL_RESULT_MAX_CHARS = 320;
/** Maximum characters for a single tool-call argument (e.g. write/edit file bodies) in serialized summaries. */
const TOOL_CALL_ARG_MAX_CHARS = 600;
/** Maximum total serialized conversation characters sent into cold-prefill summarization (~24k tokens max). */
const SERIALIZED_CONVERSATION_MAX_CHARS = 96_000;

const SPILL_MARKER_RE = /\n*\.\.\.\[porkipi trimmed ([\d,]+) chars of ([\d,]+) chars from ([^\s]+)[^\]]*\]\.\.\.\n*/g;

/**
 * Truncate text to a maximum character length for summarization.
 * Keeps the beginning and appends a truncation marker.
 */
function truncateForSummary(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	const truncatedChars = text.length - maxChars;
	return `${sliceHead(text, maxChars)}\n\n[... ${truncatedChars} more characters truncated]`;
}

function serializeToolCallArgument(value: unknown): string {
	if (typeof value === "string") {
		return JSON.stringify(truncateForSummary(value, TOOL_CALL_ARG_MAX_CHARS));
	}
	const serialized = JSON.stringify(value);
	if (serialized !== undefined && serialized.length > TOOL_CALL_ARG_MAX_CHARS) {
		return JSON.stringify(truncateForSummary(serialized, TOOL_CALL_ARG_MAX_CHARS));
	}
	return String(serialized);
}

interface IndexedToolCallMeta {
	msgIndex: number;
	name: string;
	path?: string;
	rangeKey?: string;
}

/**
 * Serialize LLM messages to text for summarization.
 * This prevents the model from treating it as a conversation to continue.
 * Call convertToLlm() first to handle custom message types.
 *
 * Smart pruning optimizations for fast cold-prefill summarization:
 * 1. Superseded `read` dumps (same file & range re-read later, or full-file read followed
 *    by a later `write`/`edit` on that file) are replaced with a 1-line digest.
 * 2. Recent tool results (last 8) and ALL error tool results (`isError: true`) retain
 *    up to 2,000 chars so active context and exact error messages are preserved verbatim.
 * 3. Older non-error tool dumps (>8 tool results back) are pruned to 320 chars.
 * 4. Thinking blocks are omitted.
 */
export function serializeConversation(messages: Message[]): string {
	const parts: string[] = [];

	// Pass 1: Identify failed tool calls and count total tool results so failed edits/reads never supersede valid reads.
	const failedToolCallIds = new Set<string>();
	let totalToolResults = 0;
	for (const msg of messages) {
		if (msg.role === "toolResult") {
			totalToolResults += 1;
			if (msg.isError) failedToolCallIds.add(msg.toolCallId);
		}
	}

	// Pass 2: Index successful tool calls for superseded file-read pruning.
	const callMetaById = new Map<string, IndexedToolCallMeta>();
	const latestWriteOrEditIdxByPath = new Map<string, number>();
	const latestReadIdxByRangeKey = new Map<string, number>();

	for (let i = 0; i < messages.length; i++) {
		const msg = messages[i];
		if (msg.role !== "assistant" || msg.stopReason === "error" || msg.stopReason === "aborted") continue;
		for (const block of msg.content) {
			if (block.type !== "toolCall") continue;
			const args = (block.arguments ?? {}) as Record<string, unknown>;
			const rawPath =
				typeof args.path === "string" ? args.path : typeof args.file_path === "string" ? args.file_path : undefined;
			const succeeded = !failedToolCallIds.has(block.id);
			let rangeKey: string | undefined;
			if (rawPath && block.name === "read") {
				const offset = args.offset !== undefined ? String(args.offset) : "";
				const limit = args.limit !== undefined ? String(args.limit) : "";
				rangeKey = `${rawPath}::${offset}::${limit}`;
				if (succeeded) latestReadIdxByRangeKey.set(rangeKey, i);
			} else if (rawPath && (block.name === "write" || block.name === "edit")) {
				if (succeeded) latestWriteOrEditIdxByPath.set(rawPath, i);
			}
			callMetaById.set(block.id, {
				msgIndex: i,
				name: block.name,
				path: rawPath,
				rangeKey,
			});
		}
	}

	// Pass 3: Emit compact serialized transcript.
	let seenToolResults = 0;
	for (let i = 0; i < messages.length; i++) {
		const msg = messages[i];
		if (msg.role === "user") {
			const content = contentText(msg.content, "");
			if (content) parts.push(`[User]: ${content}`);
		} else if (msg.role === "assistant") {
			if (msg.stopReason === "error" || msg.stopReason === "aborted") continue;
			const toolCalls: string[] = [];

			for (const block of msg.content) {
				if (block.type === "toolCall") {
					const args = block.arguments as Record<string, unknown>;
					const argsStr = Object.entries(args)
						.map(([k, v]) => `${k}=${serializeToolCallArgument(v)}`)
						.join(", ");
					toolCalls.push(`${block.name}(${argsStr})`);
				}
			}

			if (msg.content.some((block) => block.type === "text")) {
				parts.push(`[Assistant]: ${contentText(msg.content)}`);
			}
			if (toolCalls.length > 0) {
				parts.push(`[Assistant tool calls]: ${toolCalls.join("; ")}`);
			}
		} else if (msg.role === "toolResult") {
			const ordinal = seenToolResults;
			seenToolResults += 1;
			const rawContent = contentText(msg.content, "");
			if (!rawContent) continue;
			const content = rawContent.replace(SPILL_MARKER_RE, "\n[... trimmed $1 of $2 chars from $3 ...]\n");

			const meta = callMetaById.get(msg.toolCallId);
			if (!msg.isError && meta?.name === "read" && meta.path) {
				const sameRangeLater =
					meta.rangeKey !== undefined && (latestReadIdxByRangeKey.get(meta.rangeKey) ?? -1) > meta.msgIndex;
				const isFullRead = meta.rangeKey === `${meta.path}::::`;
				const modifiedLater = isFullRead && (latestWriteOrEditIdxByPath.get(meta.path) ?? -1) > meta.msgIndex;
				if (sameRangeLater || modifiedLater) {
					parts.push(
						`[Tool result]: [stale read of ${meta.path} (${rawContent.length} chars) superseded by later ${modifiedLater ? "write/edit" : "read"}]`,
					);
					continue;
				}
			}

			const isRecent = ordinal >= totalToolResults - RECENT_TOOL_RESULT_WINDOW;
			const maxChars = msg.isError || isRecent ? TOOL_RESULT_MAX_CHARS : OLDER_TOOL_RESULT_MAX_CHARS;
			parts.push(`[Tool result]: ${truncateForSummary(content, maxChars)}`);
		}
	}

	const joined = parts.join("\n\n");
	if (joined.length <= SERIALIZED_CONVERSATION_MAX_CHARS) {
		return joined;
	}
	const headBudget = 20_000;
	const tailBudget = SERIALIZED_CONVERSATION_MAX_CHARS - headBudget;
	const elidedChars = joined.length - headBudget - tailBudget;
	return (
		`${sliceHead(joined, headBudget)}\n\n` +
		`[... ${elidedChars} characters of middle transcript elided for fast compaction; all touched files remain tracked in <read-files> and <modified-files> ...]\n\n` +
		sliceTail(joined, tailBudget)
	);
}

// ============================================================================
// Summarization System Prompt
// ============================================================================

export const SUMMARIZATION_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`;
