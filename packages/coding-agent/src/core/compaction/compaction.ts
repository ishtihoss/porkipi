/**
 * Context compaction for long sessions.
 *
 * Pure functions for compaction logic. The session manager handles I/O,
 * and after compaction the session is reloaded.
 */

import type { AgentMessage, StreamFn, ThinkingLevel } from "@earendil-works/pi-agent-core";
import {
	contentText,
	createAssistantMessageEventStream,
	getCurrentSystemMessage,
	normalizeContext,
	type RetryCallbacks,
	type RetryPolicy,
	retryAssistantCall,
	uuidv7,
} from "@earendil-works/pi-ai";
import type {
	AssistantMessage,
	Model,
	SimpleStreamOptions,
	SystemMessage,
	TranscriptContext,
	Usage,
} from "@earendil-works/pi-ai/compat";
import { completeSimple, streamSimple } from "@earendil-works/pi-ai/compat";
import { convertToLlm, createCompactionSummaryMessage } from "../messages.ts";
import {
	buildSessionProjection,
	type CompactionEntry,
	type ProjectedSessionEntry,
	type SessionEntry,
	type SessionProjection,
	sessionEntryToContextMessages,
} from "../session-manager.ts";
import { combineUsage } from "../usage-totals.ts";
import {
	cloneFileOps,
	computeFileLists,
	createFileOps,
	extractFileOpsFromMessage,
	type FileOperations,
	formatFileOperations,
	SUMMARIZATION_SYSTEM_PROMPT,
	serializeConversation,
	stripFormattedFileOperations,
} from "./utils.ts";

// ============================================================================
// File Operation Tracking
// ============================================================================

/** Details stored in CompactionEntry.details for file tracking */
export interface CompactionDetails {
	readFiles: string[];
	modifiedFiles: string[];
}

/**
 * Extract file operations from messages and previous compaction entries.
 */
function extractFileOperations(
	messages: AgentMessage[],
	entries: SessionEntry[],
	prevCompactionIndex: number,
): FileOperations {
	const fileOps = createFileOps();

	// Collect from previous compaction's details (if pi-generated)
	if (prevCompactionIndex >= 0) {
		const prevCompaction = entries[prevCompactionIndex] as CompactionEntry;
		if (!prevCompaction.fromHook && prevCompaction.details) {
			// fromHook field kept for session file compatibility
			const details = prevCompaction.details as CompactionDetails;
			if (Array.isArray(details.readFiles)) {
				for (const f of details.readFiles) fileOps.read.add(f);
			}
			if (Array.isArray(details.modifiedFiles)) {
				for (const f of details.modifiedFiles) fileOps.edited.add(f);
			}
		}
	}

	// Extract from tool calls in messages
	for (const msg of messages) {
		extractFileOpsFromMessage(msg, fileOps);
	}

	return fileOps;
}

// ============================================================================
// Message Extraction
// ============================================================================

/**
 * Extract AgentMessage from an entry if it produces one.
 * Returns undefined for entries that don't contribute to LLM context.
 */
function getMessagesFromProjectedEntryForCompaction(entry: ProjectedSessionEntry): AgentMessage[] {
	if (entry.sourceEntry.type === "compaction") return [];
	// System messages are prompt state, not conversation; the compaction entry carries their replay.
	return entry.messages.filter((message) => message.role !== "system");
}

/** Result from compact() - SessionManager adds uuid/parentUuid when saving */
export type CompactionStageResolutionKind =
	| "instant"
	| "delta_plan"
	| "diverged"
	| "custom_instructions"
	| "extension"
	| "no_stage";

/** Reason a PGX KV prefix-fork compaction fell back to pruned plain-text serialization. */
export type PrefixForkFallbackKind = "ttft_timeout";

/** Execution priority of a PGX KV prefix-fork compaction request. */
export type PrefixForkMode = "foreground" | "background";

export interface CompactionResult<T = unknown> {
	summary: string;
	firstKeptEntryId: string;
	tokensBefore: number;
	estimatedTokensAfter?: number;
	/** Usage from the LLM call(s) that generated this summary, if available */
	usage?: Usage;
	/** Extension-specific data (e.g., ArtifactIndex, version markers for structured compaction) */
	details?: T;
	/** How background staged compaction resolved when this compaction ran. */
	stageResolution?: CompactionStageResolutionKind;
	/** Set when a PGX KV prefix-fork compaction timed out or missed and fell back to plain-text serialization. */
	forkFallback?: PrefixForkFallbackKind;
	/** True when an exact post-stage KV pre-warm was already parked in unified RAM at swap time. */
	prewarmedAtSwap?: boolean;
	/** True when a post-stage KV pre-warm completed earlier, but subsequent entries advanced the branch head before swap. */
	prewarmHeadMismatch?: boolean;
}

// ============================================================================
// Types
// ============================================================================

export interface CompactionSettings {
	enabled: boolean;
	reserveTokens: number;
	keepRecentTokens: number;
}

export const DEFAULT_COMPACTION_SETTINGS: CompactionSettings = {
	enabled: true,
	reserveTokens: 16384,
	keepRecentTokens: 20000,
};

// ============================================================================
// Token calculation
// ============================================================================

/**
 * Calculate total context tokens from usage.
 * Uses the native totalTokens field when available, falls back to computing from components.
 */
export function calculateContextTokens(usage: Usage): number {
	return usage.totalTokens || usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
}

/**
 * Get usage from an assistant message if available.
 * Skips aborted, error, and all-zero usage messages as they don't have valid usage data.
 */
function getAssistantUsage(msg: AgentMessage): Usage | undefined {
	if (msg.role === "assistant" && "usage" in msg) {
		const assistantMsg = msg as AssistantMessage;
		if (
			assistantMsg.stopReason !== "aborted" &&
			assistantMsg.stopReason !== "error" &&
			assistantMsg.usage &&
			calculateContextTokens(assistantMsg.usage) > 0
		) {
			return assistantMsg.usage;
		}
	}
	return undefined;
}

/**
 * Find the last valid assistant message usage from session entries.
 */
export function getLastAssistantUsage(entries: SessionEntry[]): Usage | undefined {
	for (let i = entries.length - 1; i >= 0; i--) {
		const entry = entries[i];
		if (entry.type === "message") {
			const usage = getAssistantUsage(entry.message);
			if (usage) return usage;
		}
	}
	return undefined;
}

export interface ContextUsageEstimate {
	tokens: number;
	usageTokens: number;
	trailingTokens: number;
	lastUsageIndex: number | null;
}

function getLastAssistantUsageInfo(messages: AgentMessage[]): { usage: Usage; index: number } | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const usage = getAssistantUsage(messages[i]);
		if (usage) return { usage, index: i };
	}
	return undefined;
}

/**
 * Estimate context tokens from messages, using the last assistant usage when available.
 * If there are messages after the last usage, estimate their tokens with estimateTokens.
 */
export function estimateContextTokens(messages: AgentMessage[]): ContextUsageEstimate {
	const usageInfo = getLastAssistantUsageInfo(messages);

	if (!usageInfo) {
		let estimated = 0;
		for (const message of messages) {
			estimated += estimateTokens(message);
		}
		return {
			tokens: estimated,
			usageTokens: 0,
			trailingTokens: estimated,
			lastUsageIndex: null,
		};
	}

	const usageTokens = calculateContextTokens(usageInfo.usage);
	let trailingTokens = 0;
	for (let i = usageInfo.index + 1; i < messages.length; i++) {
		trailingTokens += estimateTokens(messages[i]);
	}

	return {
		tokens: usageTokens + trailingTokens,
		usageTokens,
		trailingTokens,
		lastUsageIndex: usageInfo.index,
	};
}

/** Estimate projected context without trusting usage captured before a later edit or compaction. */
export function estimateProjectedContextTokens(
	projection: SessionProjection,
	branchEntries: SessionEntry[],
): ContextUsageEstimate {
	const estimate = estimateContextTokens(projection.messages);
	if (estimate.lastUsageIndex !== null) {
		let projectedMessageIndex = 0;
		let usageEntryId: string | undefined;
		for (const entry of projection.entries) {
			const nextMessageIndex = projectedMessageIndex + entry.messages.length;
			if (estimate.lastUsageIndex < nextMessageIndex) {
				usageEntryId = entry.sourceEntry.id;
				break;
			}
			projectedMessageIndex = nextMessageIndex;
		}

		const usageEntryIndex = usageEntryId ? branchEntries.findIndex((entry) => entry.id === usageEntryId) : -1;
		let latestInvalidatingEntryIndex = -1;
		for (let i = branchEntries.length - 1; i >= 0; i--) {
			const entry = branchEntries[i];
			if (entry.type === "context_edit" || entry.type === "compaction") {
				latestInvalidatingEntryIndex = i;
				break;
			}
		}
		if (usageEntryIndex > latestInvalidatingEntryIndex) return estimate;
	}

	const currentSystem = getCurrentSystemMessage(projection.messages);
	let tokens = currentSystem ? estimateTokens(currentSystem) : 0;
	for (const message of projection.messages) {
		if (message.role !== "system") tokens += estimateTokens(message);
	}
	return { tokens, usageTokens: 0, trailingTokens: tokens, lastUsageIndex: null };
}

/**
 * Check if compaction should trigger based on context usage.
 */
export function shouldCompact(contextTokens: number, contextWindow: number, settings: CompactionSettings): boolean {
	if (!settings.enabled) return false;
	return contextTokens > contextWindow - settings.reserveTokens;
}

// ============================================================================
// Cut point detection
// ============================================================================

const ESTIMATED_IMAGE_CHARS = 4800;

function estimateTextAndImageContentChars(content: string | Array<{ type: string; text?: string }>): number {
	if (typeof content === "string") {
		return content.length;
	}

	let chars = 0;
	for (const block of content) {
		if (block.type === "text" && block.text) {
			chars += block.text.length;
		} else if (block.type === "image") {
			chars += ESTIMATED_IMAGE_CHARS;
		}
	}
	return chars;
}

/**
 * Estimate token count for a message using chars/4 heuristic.
 * This is conservative (overestimates tokens).
 */
export function estimateTokens(message: AgentMessage): number {
	let chars = 0;

	switch (message.role) {
		case "system": {
			const system = message as SystemMessage;
			chars = estimateTextAndImageContentChars(system.content);
			if (system.sections) {
				for (const section of Object.values(system.sections)) {
					if (section) chars += section.length;
				}
			}
			if (system.toolsAdded) chars += JSON.stringify(system.toolsAdded).length;
			return Math.ceil(chars / 4);
		}
		case "user": {
			chars = estimateTextAndImageContentChars(
				(message as { content: string | Array<{ type: string; text?: string }> }).content,
			);
			return Math.ceil(chars / 4);
		}
		case "assistant": {
			const assistant = message as AssistantMessage;
			for (const block of assistant.content) {
				if (block.type === "text") {
					chars += block.text.length;
				} else if (block.type === "thinking") {
					chars += block.thinking.length;
				} else if (block.type === "toolCall") {
					chars += block.name.length + JSON.stringify(block.arguments).length;
				}
			}
			return Math.ceil(chars / 4);
		}
		case "custom":
		case "toolResult": {
			chars = estimateTextAndImageContentChars(message.content);
			return Math.ceil(chars / 4);
		}
		case "bashExecution": {
			// !! output is excluded from the LLM context (see convertToLlm)
			if (message.excludeFromContext) return 0;
			chars = message.command.length + message.output.length;
			return Math.ceil(chars / 4);
		}
		case "branchSummary":
		case "compactionSummary": {
			chars = message.summary.length;
			return Math.ceil(chars / 4);
		}
	}

	return 0;
}

function isCompletedAssistantMessage(message: AgentMessage): boolean {
	if (message.role !== "assistant") return false;
	const assistant = message as AssistantMessage;
	return assistant.stopReason !== "aborted" && assistant.stopReason !== "error";
}

function isCutPointMessage(message: AgentMessage): boolean {
	switch (message.role) {
		case "assistant":
			return isCompletedAssistantMessage(message);
		case "user":
		case "bashExecution":
		case "custom":
		case "branchSummary":
		case "compactionSummary":
			return true;
		case "toolResult":
			return false;
	}
	return false;
}

function isTurnStartMessage(message: AgentMessage): boolean {
	switch (message.role) {
		case "user":
		case "bashExecution":
		case "custom":
		case "branchSummary":
		case "compactionSummary":
			return true;
		case "assistant":
		case "toolResult":
			return false;
	}
	return false;
}

function isTurnStartEntry(entry: SessionEntry): boolean {
	if (entry.type === "compaction") {
		return false;
	}
	return sessionEntryToContextMessages(entry).some(isTurnStartMessage);
}

/**
 * Find valid cut points: indices of context-visible user-like or assistant messages.
 * Never cut at tool results (they must follow their tool call).
 * When we cut at an assistant message with tool calls, its tool results follow it
 * and will be kept.
 */
function findValidCutPoints(entries: SessionEntry[], startIndex: number, endIndex: number): number[] {
	const cutPoints: number[] = [];
	for (let i = startIndex; i < endIndex; i++) {
		const entry = entries[i];
		if (entry.type === "compaction") {
			continue;
		}
		if (sessionEntryToContextMessages(entry).some(isCutPointMessage)) {
			cutPoints.push(i);
		}
	}
	return cutPoints;
}

/**
 * Find the context-visible user-role message that starts the turn containing the given entry index.
 * Returns -1 if no turn start found before the index.
 */
export function findTurnStartIndex(entries: SessionEntry[], entryIndex: number, startIndex: number): number {
	for (let i = entryIndex; i >= startIndex; i--) {
		if (isTurnStartEntry(entries[i])) {
			return i;
		}
	}
	return -1;
}

export interface CutPointResult {
	/** Index of first entry to keep */
	firstKeptEntryIndex: number;
	/** Index of user message that starts the turn being split, or -1 if not splitting */
	turnStartIndex: number;
	/** Whether this cut splits a turn (cut point is not a user message) */
	isSplitTurn: boolean;
}

/**
 * Find the cut point in session entries that keeps approximately `keepRecentTokens`.
 *
 * Algorithm: Walk backwards from newest, accumulating estimated message sizes.
 * Stop when we've accumulated >= keepRecentTokens. Cut at that point.
 *
 * Can cut at user OR assistant messages (never tool results). When cutting at an
 * assistant message with tool calls, its tool results come after and will be kept.
 *
 * Returns CutPointResult with:
 * - firstKeptEntryIndex: the entry index to start keeping from
 * - turnStartIndex: if cutting mid-turn, the user message that started that turn
 * - isSplitTurn: whether we're cutting in the middle of a turn
 *
 * Only considers entries between `startIndex` and `endIndex` (exclusive).
 */
export function findCutPoint(
	entries: SessionEntry[],
	startIndex: number,
	endIndex: number,
	keepRecentTokens: number,
): CutPointResult {
	const cutPoints = findValidCutPoints(entries, startIndex, endIndex);

	if (cutPoints.length === 0) {
		return { firstKeptEntryIndex: startIndex, turnStartIndex: -1, isSplitTurn: false };
	}

	// Walk backwards from newest, accumulating estimated message sizes
	let accumulatedTokens = 0;
	let cutIndex = cutPoints[0]; // Default: keep from first message (not header)

	for (let i = endIndex - 1; i >= startIndex; i--) {
		const entry = entries[i];
		const messageTokens = sessionEntryToContextMessages(entry).reduce(
			(sum, message) => sum + estimateTokens(message),
			0,
		);
		if (messageTokens === 0) continue;
		accumulatedTokens += messageTokens;

		// Check if we've exceeded the budget
		if (accumulatedTokens >= keepRecentTokens) {
			// Prefer the closest valid cut point at or after this entry. If trailing
			// tool results exceed the budget by themselves, keep their preceding
			// assistant tool call instead of falling back to the first message.
			cutIndex = cutPoints.find((candidate) => candidate >= i) ?? cutPoints[cutPoints.length - 1];
			break;
		}
	}

	// Scan backwards from cutIndex to include adjacent metadata entries that do not affect context.
	while (cutIndex > startIndex) {
		const prevEntry = entries[cutIndex - 1];
		// Stop at compaction boundaries or context-visible entries.
		if (prevEntry.type === "compaction" || sessionEntryToContextMessages(prevEntry).length > 0) {
			break;
		}
		cutIndex--;
	}

	// Determine if this is a split turn
	const cutEntry = entries[cutIndex];
	const startsTurn = isTurnStartEntry(cutEntry);
	const turnStartIndex = startsTurn ? -1 : findTurnStartIndex(entries, cutIndex, startIndex);

	return {
		firstKeptEntryIndex: cutIndex,
		turnStartIndex,
		isSplitTurn: !startsTurn && turnStartIndex !== -1,
	};
}

// ============================================================================
// Summarization
// ============================================================================

const SUMMARIZATION_PROMPT = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_INSTRUCTIONS = `Distill and consolidate the existing summary and the new messages into ONE compact, high-signal checkpoint (~250-450 words total across all sections — NEVER copy-paste verbose historical logs verbatim or let the summary snowball across compactions). RULES:
- STRICTLY PRESERVE active goals, constraints/preferences, exact file:line locations, numeric/port/host/account/credential facts, hex/error sentinels, confirmed root causes, and explicitly rejected designs
- CONSOLIDATE completed sub-steps under "### Done" into crisp 1-line outcome bullets (1-4 bullets total)
- PRUNE superseded hypotheses, obsolete debug output, and intermediate dead-ends
- UPDATE "In Progress", "Blocked", and "Next Steps" to reflect the latest ground truth

Use this EXACT format:

## Goal
[Active goal(s) in 1-3 crisp lines]

## Constraints & Preferences
- [Active constraints, preferences, and hard invariants]

## Progress
### Done
- [x] [Consolidated completed milestones with key file paths / outcomes]

### In Progress
- [ ] [Active work right now]

### Blocked
- [Active blockers only, or "(none)"]

## Key Decisions
- **[Decision]**: [1-line rationale, including explicitly rejected designs]

## Next Steps
1. [Immediate next action(s)]

## Critical Context
- [Exact file:line paths, ports/hosts/accounts, sentinels, and root-cause facts needed to continue]

Keep every section tight and high-signal. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_PROMPT = `The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

${UPDATE_SUMMARIZATION_INSTRUCTIONS}`;

/**
 * Returns an error message when a summarization response cannot safely be persisted.
 * A length stop contains partial text and must not become a session checkpoint.
 */
export function getSummarizationFailure(response: AssistantMessage, label: string): string | undefined {
	if (response.stopReason === "error") {
		return `${label} failed: ${response.errorMessage || "Unknown error"}`;
	}
	if (response.stopReason === "length") {
		return `${label} failed: generation hit the token cap and the summary is incomplete`;
	}
	return undefined;
}

const LOCAL_OPENAI_PROVIDERS = new Set(["pgx", "ollama", "llama.cpp", "vllm", "lmstudio"]);

/**
 * Whether `model` targets a local/LAN OpenAI-compatible inference engine (e.g. PGX mengine,
 * llama.cpp, vLLM, Ollama) where greedy `temperature: 0`, disabled `<think>`, and a 16384 output
 * cap are safe and significantly faster during summarization. Cloud reasoning models (e.g. OpenAI
 * `o1`/`o3`/`gpt-5` or Anthropic extended thinking) reject forced `temperature: 0`.
 */
export function isLocalOpenAiSummarizationModel(model: Model<any>): boolean {
	if (LOCAL_OPENAI_PROVIDERS.has(model.provider)) return true;
	if (model.api !== "openai-completions" || !model.baseUrl) return false;
	try {
		const host = new URL(model.baseUrl).hostname.toLowerCase();
		if (
			host === "localhost" ||
			host === "127.0.0.1" ||
			host === "::1" ||
			host === "[::1]" ||
			host.endsWith(".local")
		) {
			return true;
		}
		if (host.startsWith("10.") || host.startsWith("192.168.")) return true;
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

/**
 * Whether `model` targets a local/PGX `mengine` Muse/Glimmer endpoint that supports
 * Prefix-Aligned KV Forking (`X-PorkiPi-Compaction-Fork: 1`, `X-PorkiPi-Session-Effort`,
 * `tool_choice: "none"` -> `to=user<|message|>` without mutating system-block effort/tools).
 */
export function isPgxPrefixForkModel(model: Model<any>): boolean {
	if (model.api !== "openai-completions") return false;
	const id = (model.id ?? "").toLowerCase();
	if (!id.includes("muse") && !id.includes("glimmer")) return false;
	return isLocalOpenAiSummarizationModel(model);
}

/** Map a PorkiPi `ThinkingLevel` to the wire `reasoning_effort` header sent in live sessions. */
export function resolveSessionEffortHeader(model: Model<any>, sessionThinkingLevel?: ThinkingLevel): string {
	const level = sessionThinkingLevel ?? "xhigh";
	const mapped = model.thinkingLevelMap?.[level];
	if (typeof mapped === "string" && mapped.length > 0) return mapped;
	if (level === "off") return "none";
	if (level === "minimal") return "low";
	if (level === "max") return "xhigh";
	return level;
}

export interface PrefixForkOptions {
	/** Exact live projected session prefix, starting with SystemMessage (100% live GPU KV alignment). */
	messages: AgentMessage[];
	/** Live session thinking level so PGX preserves token-0..N system-header KV alignment. */
	sessionThinkingLevel?: ThinkingLevel;
	/** True when `messages` already contains the previous compaction summary message at the head. */
	includesPreviousSummary?: boolean;
	/** Snippet identifying the first kept recent-tail message so the checkpoint focuses prior to it. */
	recentBoundaryAnchor?: string;
	/** Foreground uses full 4096-tok GPU prefill chunks + scaled TTFT ceiling; background sends `X-PorkiPi-Background: 1` (128-tok cancellable chunks). */
	mode?: PrefixForkMode;
	/** Optional post-HTTP-200 TTFT ceiling override in milliseconds (defaults to `computePrefixForkTtftTimeoutMs`). */
	ttftTimeoutMs?: number;
}

function createSummarizationOptions(
	model: Model<any>,
	apiKey: string | undefined,
	headers: Record<string, string> | undefined,
	env: Record<string, string> | undefined,
	signal: AbortSignal | undefined,
	thinkingLevel: ThinkingLevel | undefined,
	sessionId: string | undefined,
): SimpleStreamOptions {
	const options: SimpleStreamOptions = { signal, apiKey, headers, env, sessionId };
	if (model.reasoning && thinkingLevel && thinkingLevel !== "off") {
		options.reasoning = thinkingLevel;
	}
	// On local/LAN OpenAI-compatible speculative engines (e.g. PGX mengine), override temperature=1.0
	// to greedy temperature=0 so the T=32 raw_greedy_ verify-tree CUDA graph runs at 2x decode speed,
	// and bound output cap to 16384 tokens (matching reserveTokens while staying under gate.py's 32768
	// SGLang clamp) so large multi-checkpoint summaries never hit stopReason === "length".
	if (isLocalOpenAiSummarizationModel(model)) {
		options.temperature = 0;
		options.samplingParams = { ...(model.samplingParams ?? {}), temperature: 0 };
		if (!model.maxTokens || model.maxTokens > 16384) {
			options.maxTokens = 16384;
		}
	}
	return options;
}

/**
 * Shared choke point for every compaction/branch-summary summarization call. Wraps the
 * single LLM call in {@link retryAssistantCall} so transient stream drops (e.g.
 * `terminated`, socket close) honor the configured retry policy instead of failing
 * the whole compaction on the first attempt. Deterministic errors and aborts return
 * immediately (see {@link retryAssistantCall}).
 */
export async function completeSummarization(
	model: Model<any>,
	context: TranscriptContext,
	options: SimpleStreamOptions,
	streamFn?: StreamFn,
	retry?: RetryPolicy,
	callbacks?: RetryCallbacks,
): Promise<AssistantMessage> {
	// Avoid cache writes for one-off summaries. Reuse caller-supplied routing when available;
	// callers without a session ID, including branch summaries, receive a fresh routing ID.
	const requestOptions: SimpleStreamOptions = {
		...options,
		cacheRetention: "none",
		sessionId: options.sessionId ?? uuidv7(),
	};
	const produce = async (): Promise<AssistantMessage> =>
		streamFn
			? (await streamFn(model, context, requestOptions)).result()
			: completeSimple(model, context, requestOptions);
	return retryAssistantCall(produce, retry, requestOptions.signal, callbacks);
}

/**
 * Generate a summary of the conversation using the LLM.
 * If previousSummary is provided, uses the update prompt to merge.
 */
export async function generateSummary(
	currentMessages: AgentMessage[],
	model: Model<any>,
	// Unused. Kept for existing callers; summaries use the model's output limit (#9512).
	_reserveTokens: number | undefined,
	apiKey: string | undefined,
	headers?: Record<string, string>,
	signal?: AbortSignal,
	customInstructions?: string,
	previousSummary?: string,
	thinkingLevel?: ThinkingLevel,
	streamFn?: StreamFn,
	env?: Record<string, string>,
	retry?: RetryPolicy,
	callbacks?: RetryCallbacks,
	sessionId?: string,
): Promise<string> {
	return (
		await generateSummaryWithUsage(
			currentMessages,
			model,
			_reserveTokens,
			apiKey,
			headers,
			signal,
			customInstructions,
			previousSummary,
			thinkingLevel,
			streamFn,
			env,
			retry,
			callbacks,
			sessionId,
		)
	).text;
}

/** Post-HTTP-200 TTFT ceiling for background PGX prefix-fork stages before falling back to pruned plain-text serialization. */
export const PGX_PREFIX_FORK_TTFT_TIMEOUT_MS = 12_000;

/** Base post-HTTP-200 TTFT ceiling for foreground PGX prefix-fork compactions (full 4096-token GPU prefill chunks). */
export const PGX_FOREGROUND_PREFIX_FORK_TTFT_TIMEOUT_MS = 20_000;

/** Maximum dynamic post-HTTP-200 TTFT ceiling when uncached tail messages follow the last completed assistant turn. */
export const PGX_MAX_PREFIX_FORK_TTFT_TIMEOUT_MS = 30_000;

/** Minimum estimated prefix tokens where a cold KV miss on raw multimodal history falls back to plain-text serialization. */
export const PGX_PREFIX_FORK_FALLBACK_MIN_TOKENS = 48_000;

/**
 * Compute the post-HTTP-200 TTFT ceiling for a PGX prefix-fork compaction.
 * Background stages keep a tight 12s ceiling so cold misses abort promptly, while foreground
 * compactions use a 20s base plus conservative prefill allowance (~750 tok/s) for any uncached
 * messages after the last completed assistant turn, capped at 30s.
 */
export function computePrefixForkTtftTimeoutMs(
	messages: ReadonlyArray<AgentMessage>,
	mode: PrefixForkMode = "foreground",
): number {
	let lastCompletedIdx = -1;
	for (let i = messages.length - 1; i >= 0; i--) {
		if (isCompletedAssistantMessage(messages[i])) {
			lastCompletedIdx = i;
			break;
		}
	}
	let uncachedTailTokens = 0;
	const tailStartIdx = lastCompletedIdx >= 0 ? lastCompletedIdx + 1 : 0;
	for (let i = tailStartIdx; i < messages.length; i++) {
		if (messages[i].role !== "system") {
			uncachedTailTokens += estimateTokens(messages[i]);
		}
	}
	const baseMs = mode === "background" ? PGX_PREFIX_FORK_TTFT_TIMEOUT_MS : PGX_FOREGROUND_PREFIX_FORK_TTFT_TIMEOUT_MS;
	const tailAllowanceMs = uncachedTailTokens > 0 ? Math.ceil((uncachedTailTokens / 750) * 1000) : 0;
	const maxMs = mode === "background" ? 18_000 : PGX_MAX_PREFIX_FORK_TTFT_TIMEOUT_MS;
	return Math.min(maxMs, baseMs + tailAllowanceMs);
}

function hasUnresolvedToolCalls(messages: ReadonlyArray<AgentMessage>): boolean {
	let pendingIds: Set<string> | undefined;
	for (const msg of messages) {
		if (msg.role === "assistant") {
			if (pendingIds && pendingIds.size > 0) return true;
			if (!isCompletedAssistantMessage(msg)) continue;
			const assistant = msg as AssistantMessage;
			const ids = assistant.content.filter((block) => block.type === "toolCall").map((block) => block.id);
			pendingIds = ids.length > 0 ? new Set(ids) : undefined;
		} else if (msg.role === "toolResult") {
			pendingIds?.delete(msg.toolCallId);
		} else if (msg.role === "user") {
			if (pendingIds && pendingIds.size > 0) return true;
			pendingIds = undefined;
		}
	}
	return Boolean(pendingIds && pendingIds.size > 0);
}

/** Output token cap when a PGX prefix-fork compaction falls back to pruned plain-text serialization. */
export const PGX_FALLBACK_SUMMARY_MAX_TOKENS = 2048;

const CONCISE_CHECKPOINT_BUDGET_DIRECTIVE =
	"Keep the entire checkpoint tight and high-signal (~180-320 words total across all sections; 1-3 crisp bullets per section, or '(none)' if empty - NEVER dump raw logs or exceed 550 words). Always preserve exact file:line locations, numeric/port/host/account/memory constraints, hex/error sentinels, confirmed root causes, and explicitly rejected designs.";

/** Build the provider context for a standalone summary request. */
function buildSummarizationContext(promptText: string): TranscriptContext {
	return normalizeContext({
		systemPrompt: SUMMARIZATION_SYSTEM_PROMPT,
		messages: [
			{
				role: "user",
				content: [{ type: "text", text: promptText }],
				timestamp: Date.now(),
			},
		],
	});
}

/** Build pruned plain-text serialized conversation context (strips inline base64 images and caps large tool blobs). */
function buildSerializedSummarizationContext(
	currentMessages: AgentMessage[],
	customInstructions: string | undefined,
	previousSummary: string | undefined,
	budgetDirective?: string,
): TranscriptContext {
	let basePrompt = previousSummary ? UPDATE_SUMMARIZATION_PROMPT : SUMMARIZATION_PROMPT;
	if (customInstructions) {
		basePrompt = `${basePrompt}\n\nAdditional focus: ${customInstructions}`;
	}
	if (budgetDirective) {
		basePrompt = `${basePrompt}\n\n${budgetDirective}`;
	}
	const llmMessages = convertToLlm(currentMessages);
	const conversationText = serializeConversation(llmMessages);
	let promptText = `<conversation>\n${conversationText}\n</conversation>\n\n`;
	if (previousSummary) {
		promptText += `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n`;
	}
	promptText += basePrompt;
	return buildSummarizationContext(promptText);
}

/** Generate or update a conversation summary and return its provider usage. */
export async function generateSummaryWithUsage(
	currentMessages: AgentMessage[],
	model: Model<any>,
	// Unused. Kept for existing callers; summaries use the model's output limit (#9512).
	_reserveTokens: number | undefined,
	apiKey: string | undefined,
	headers?: Record<string, string>,
	signal?: AbortSignal,
	customInstructions?: string,
	previousSummary?: string,
	thinkingLevel?: ThinkingLevel,
	streamFn?: StreamFn,
	env?: Record<string, string>,
	retry?: RetryPolicy,
	callbacks?: RetryCallbacks,
	sessionId?: string,
	prefixFork?: PrefixForkOptions,
): Promise<{ text: string; usage: Usage; forkFallback?: PrefixForkFallbackKind }> {
	const canUsePrefixFork =
		isPgxPrefixForkModel(model) &&
		prefixFork !== undefined &&
		prefixFork.messages.length > 0 &&
		getCurrentSystemMessage(prefixFork.messages) !== undefined;

	let requestContext: TranscriptContext;
	let requestHeaders = headers;
	let forceNoTools = false;

	if (canUsePrefixFork && prefixFork) {
		let forkInstructions = previousSummary
			? prefixFork.includesPreviousSummary
				? `The conversation above already begins with the previous checkpoint summary, followed by new messages to incorporate.\n\n${UPDATE_SUMMARIZATION_INSTRUCTIONS}`
				: `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n${UPDATE_SUMMARIZATION_INSTRUCTIONS}`
			: SUMMARIZATION_PROMPT;
		if (prefixFork.recentBoundaryAnchor) {
			forkInstructions += `\n\nRecent-tail cut boundary: messages starting from ${prefixFork.recentBoundaryAnchor} remain verbatim in context after compaction, so focus your checkpoint on the goals, constraints, findings, file:line paths, root causes, and completed work established up to that boundary without duplicating the verbatim recent tail.`;
		}
		if (hasUnresolvedToolCalls(prefixFork.messages)) {
			forkInstructions += `\n\nNote: any trailing "No result provided" tool outputs immediately preceding this checkpoint request are synthetic placeholders for kept-tail tool calls whose real results remain verbatim after compaction. Ignore them and do not report them as errors or unresolved failures.`;
		}
		if (customInstructions) {
			forkInstructions = `${forkInstructions}\n\nAdditional focus: ${customInstructions}`;
		}
		const forkPromptText = `[COMPACTION CHECKPOINT REQUEST - DO NOT CONTINUE THE CONVERSATION OR CALL TOOLS]\n\n${SUMMARIZATION_SYSTEM_PROMPT}\n\n${forkInstructions}\n\n${CONCISE_CHECKPOINT_BUDGET_DIRECTIVE}`;
		const prefixLlmMessages = convertToLlm(prefixFork.messages);
		requestContext = normalizeContext({
			messages: [
				...prefixLlmMessages,
				{
					role: "user",
					content: [{ type: "text", text: forkPromptText }],
					timestamp: Date.now(),
				},
			],
		});
		const forkMode: PrefixForkMode = prefixFork.mode ?? "foreground";
		requestHeaders = {
			...(headers ?? {}),
			"X-PorkiPi-Compaction-Fork": "1",
			"X-PorkiPi-Session-Effort": resolveSessionEffortHeader(model, prefixFork.sessionThinkingLevel),
			...(forkMode === "background" ? { "X-PorkiPi-Background": "1" } : {}),
		};
		forceNoTools = true;
	} else {
		requestContext = buildSerializedSummarizationContext(currentMessages, customInstructions, previousSummary);
	}

	const completionOptions = createSummarizationOptions(
		model,
		apiKey,
		requestHeaders,
		env,
		signal,
		thinkingLevel,
		sessionId,
	);
	if (forceNoTools) {
		completionOptions.toolChoice = "none";
		// Bound prefix-forked checkpoint output to 1536 tokens (~3x a 300-word checkpoint) so background
		// stages finish inside short tool/idle windows and never enter multi-minute snowball loops.
		completionOptions.maxTokens = 1536;
	}

	let response: AssistantMessage;
	let forkFallback: PrefixForkFallbackKind | undefined;
	let estimatedForkTokens = 0;
	if (canUsePrefixFork && prefixFork) {
		let charEstimatedTokens = 0;
		for (const msg of prefixFork.messages) {
			charEstimatedTokens += estimateTokens(msg);
		}
		estimatedForkTokens = Math.max(estimateContextTokens(prefixFork.messages).tokens, charEstimatedTokens);
	}
	if (canUsePrefixFork && prefixFork && estimatedForkTokens >= PGX_PREFIX_FORK_FALLBACK_MIN_TOKENS) {
		const forkAbort = new AbortController();
		const onParentAbort = () => forkAbort.abort();
		if (signal?.aborted) {
			forkAbort.abort();
		} else {
			signal?.addEventListener("abort", onParentAbort, { once: true });
		}
		let forkTtftTimedOut = false;
		const forkMode: PrefixForkMode = prefixFork.mode ?? "foreground";
		const ttftTimeoutMs = Math.max(
			1,
			prefixFork.ttftTimeoutMs ?? computePrefixForkTtftTimeoutMs(prefixFork.messages, forkMode),
		);
		let ttftTimer: ReturnType<typeof setTimeout> | undefined;
		const clearTtftTimer = () => {
			if (ttftTimer !== undefined) {
				clearTimeout(ttftTimer);
				ttftTimer = undefined;
			}
		};
		const armTtftTimer = () => {
			if (ttftTimer !== undefined || forkAbort.signal.aborted || signal?.aborted) return;
			ttftTimer = setTimeout(() => {
				ttftTimer = undefined;
				if (!signal?.aborted && !forkAbort.signal.aborted) {
					forkTtftTimedOut = true;
					forkAbort.abort();
				}
			}, ttftTimeoutMs);
		};
		const baseForkStreamFn: StreamFn = streamFn ?? streamSimple;
		const guardedForkStreamFn: StreamFn = async (streamModel, streamContext, streamOptions) => {
			clearTtftTimer();
			const prevOnResponse = streamOptions?.onResponse;
			const nextOptions: SimpleStreamOptions = {
				...streamOptions,
				onResponse: async (res, resModel) => {
					await prevOnResponse?.(res, resModel);
					if (res.status >= 200 && res.status < 300) {
						armTtftTimer();
					}
				},
			};
			const rawStream = await baseForkStreamFn(streamModel, streamContext, nextOptions);
			const guardedStream = createAssistantMessageEventStream();
			void (async () => {
				try {
					for await (const ev of rawStream) {
						if (ev.type === "start") {
							armTtftTimer();
						} else {
							clearTtftTimer();
						}
						guardedStream.push(ev);
					}
					clearTtftTimer();
					guardedStream.end(await rawStream.result());
				} catch (err) {
					clearTtftTimer();
					const wasAborted = Boolean(forkAbort.signal.aborted || signal?.aborted);
					guardedStream.push({
						type: "error",
						reason: wasAborted ? "aborted" : "error",
						error: {
							role: "assistant",
							content: [],
							api: streamModel.api,
							provider: streamModel.provider,
							model: streamModel.id,
							usage: {
								input: 0,
								output: 0,
								cacheRead: 0,
								cacheWrite: 0,
								totalTokens: 0,
								cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
							},
							stopReason: wasAborted ? "aborted" : "error",
							errorMessage: err instanceof Error ? err.message : String(err),
							timestamp: Date.now(),
						},
					});
				}
			})();
			return guardedStream;
		};
		let forkResponse: AssistantMessage | undefined;
		try {
			forkResponse = await completeSummarization(
				model,
				requestContext,
				{ ...completionOptions, signal: forkAbort.signal },
				guardedForkStreamFn,
				retry,
				callbacks,
			);
		} catch (err) {
			if (!forkTtftTimedOut || signal?.aborted) {
				throw err;
			}
		} finally {
			clearTtftTimer();
			signal?.removeEventListener("abort", onParentAbort);
		}
		if (forkTtftTimedOut && !signal?.aborted) {
			forkFallback = "ttft_timeout";
			const fallbackContext = buildSerializedSummarizationContext(
				currentMessages,
				customInstructions,
				previousSummary,
				CONCISE_CHECKPOINT_BUDGET_DIRECTIVE,
			);
			const fallbackHeaders =
				forkMode === "background" ? { ...(headers ?? {}), "X-PorkiPi-Background": "1" } : headers;
			const fallbackOptions = createSummarizationOptions(
				model,
				apiKey,
				fallbackHeaders,
				env,
				signal,
				thinkingLevel,
				sessionId,
			);
			fallbackOptions.maxTokens = PGX_FALLBACK_SUMMARY_MAX_TOKENS;
			response = await completeSummarization(model, fallbackContext, fallbackOptions, streamFn, retry, callbacks);
		} else if (forkResponse) {
			response = forkResponse;
		} else {
			throw new Error("Summarization failed: prefix-fork stream ended without a response");
		}
	} else {
		response = await completeSummarization(model, requestContext, completionOptions, streamFn, retry, callbacks);
	}

	const failure = getSummarizationFailure(response, "Summarization");
	if (failure) {
		throw new Error(failure);
	}
	if (response.content.some((block) => block.type === "toolCall")) {
		throw new Error("Summarization attempted to call a tool");
	}

	const textContent = contentText(response.content);

	return {
		text: textContent,
		usage: response.usage,
		...(forkFallback ? { forkFallback } : {}),
	};
}

// ============================================================================
// Compaction Preparation (for extensions)
// ============================================================================

export interface CompactionPreparation {
	/** UUID of first entry to keep */
	firstKeptEntryId: string;
	/** Messages that will be summarized and discarded */
	messagesToSummarize: AgentMessage[];
	/** Messages that will be turned into turn prefix summary (if splitting) */
	turnPrefixMessages: AgentMessage[];
	/** Whether this is a split turn (cut point in middle of turn) */
	isSplitTurn: boolean;
	tokensBefore: number;
	/** Summary from previous compaction, for iterative update */
	previousSummary?: string;
	/** File operations extracted from messagesToSummarize */
	fileOps: FileOperations;
	/** Compaction settions from settings.jsonl	*/
	settings: CompactionSettings;
	/** Exact live-aligned projected messages [System, ...liveEnd] for PGX 100%-KV-hit prefix-forked compaction. */
	prefixForkMessages?: AgentMessage[];
	/** True when `prefixForkMessages` already contains the previous compaction summary message. */
	prefixIncludesPreviousSummary?: boolean;
	/** Crisp snippet anchoring `firstKeptEntry` when `prefixForkMessages` spans the full live transcript. */
	prefixRecentBoundaryAnchor?: string;
	/** Foreground vs background execution priority for PGX prefix-fork compaction. */
	prefixForkMode?: PrefixForkMode;
	/** Optional post-HTTP-200 TTFT ceiling override in milliseconds for PGX prefix-fork compaction. */
	prefixForkTtftTimeoutMs?: number;
}

function buildRecentBoundaryAnchor(projection: SessionProjection, cutEntryIndex: number): string | undefined {
	if (cutEntryIndex <= 0 || cutEntryIndex >= projection.entries.length) return undefined;
	for (let idx = cutEntryIndex; idx < Math.min(projection.entries.length, cutEntryIndex + 4); idx++) {
		for (const msg of projection.entries[idx]?.messages ?? []) {
			if (msg.role === "system") continue;
			const raw =
				typeof (msg as { content?: unknown }).content === "string"
					? ((msg as { content: string }).content ?? "")
					: Array.isArray((msg as { content?: unknown }).content)
						? ((msg as { content: Array<{ type?: string; text?: string }> }).content
								.filter((b) => b?.type === "text" && typeof b.text === "string")
								.map((b) => b.text)
								.join(" ") ?? "")
						: "";
			const cleaned = raw.replace(/\s+/g, " ").trim();
			if (cleaned.length > 0) {
				const snippet = cleaned.length > 96 ? `${cleaned.slice(0, 96)}...` : cleaned;
				return `[${msg.role}: "${snippet}"]`;
			}
		}
	}
	return undefined;
}

/**
 * Build the live projected transcript (`[System, ...cachedLiveMessages]`) for PGX KV-prefix-forked
 * compaction. Forking through the last completed assistant message (`0..lastCompletedAssistant`)
 * instead of slicing `keepRecentTokens` (~20k tokens) back guarantees a ~100% zero-rewind in-VRAM KV
 * cache hit (`~0.2s` prefill) even after 40+ tool turns or a disk `.mekv` reload where no intermediate
 * `cutIndex` snapshot exists within the 2048-token SWA ring rewind window, while trimming trailing
 * unprefilled tool results (e.g. returned right before `turn_end` auto-compact) inside the kept tail.
 */
function buildPrefixForkMessages(
	projection: SessionProjection,
	cutEntryIndex = projection.entries.length,
): AgentMessage[] | undefined {
	const currentSystem = getCurrentSystemMessage(projection.messages);
	if (!currentSystem) return undefined;
	let lastCompletedAssistantIndex = -1;
	for (let i = projection.entries.length - 1; i >= 0; i--) {
		if (projection.entries[i].messages.some(isCompletedAssistantMessage)) {
			lastCompletedAssistantIndex = i;
			break;
		}
	}
	const forkEndIndex =
		lastCompletedAssistantIndex >= 0
			? Math.min(projection.entries.length, Math.max(cutEntryIndex, lastCompletedAssistantIndex + 1))
			: projection.entries.length;
	const liveSlice = projection.entries.slice(0, forkEndIndex).flatMap((entry) => entry.messages);
	if (liveSlice.length === 0) return undefined;
	if (!getCurrentSystemMessage(liveSlice)) {
		return [currentSystem, ...liveSlice];
	}
	return liveSlice;
}

function isProjectedTurnStart(entry: ProjectedSessionEntry): boolean {
	if (entry.sourceEntry.type === "compaction") return false;
	return entry.messages.some(isTurnStartMessage);
}

function findProjectedTurnStartIndex(entries: ProjectedSessionEntry[], entryIndex: number, startIndex: number): number {
	for (let i = entryIndex; i >= startIndex; i--) {
		if (isProjectedTurnStart(entries[i])) return i;
	}
	return -1;
}

function findProjectedCutPoint(
	entries: ProjectedSessionEntry[],
	startIndex: number,
	endIndex: number,
	keepRecentTokens: number,
): CutPointResult {
	const cutPoints: number[] = [];
	for (let i = startIndex; i < endIndex; i++) {
		const entry = entries[i];
		if (entry.sourceEntry.type !== "compaction" && entry.messages.some(isCutPointMessage)) cutPoints.push(i);
	}
	if (cutPoints.length === 0) {
		return { firstKeptEntryIndex: startIndex, turnStartIndex: -1, isSplitTurn: false };
	}

	let accumulatedTokens = 0;
	let exceededBudget = false;
	let cutIndex = cutPoints[0];
	for (let i = endIndex - 1; i >= startIndex; i--) {
		const messageTokens = entries[i].messages.reduce((sum, message) => sum + estimateTokens(message), 0);
		if (messageTokens === 0) continue;
		accumulatedTokens += messageTokens;
		if (accumulatedTokens >= keepRecentTokens) {
			exceededBudget = true;
			cutIndex = cutPoints.find((candidate) => candidate >= i) ?? cutPoints[cutPoints.length - 1];
			break;
		}
	}

	// A recovery attempt and its omission edits are context-invisible after the last
	// visible input. Advance only for a closed suffix containing an omitted assistant
	// attempt; arbitrary metadata must not move the cut past unsent input.
	const suffix = entries.slice(cutIndex + 1, endIndex);
	const isIntrinsicallyVisible = (entry: ProjectedSessionEntry): boolean =>
		entry.sourceEntry.type !== "context_edit" && sessionEntryToContextMessages(entry.sourceEntry).length > 0;
	const isOmitted = (entry: ProjectedSessionEntry): boolean =>
		isIntrinsicallyVisible(entry) && entry.messages.length === 0;
	const omittedSuffixIds = new Set(suffix.filter(isOmitted).map((entry) => entry.sourceEntry.id));
	const hasExternalReplacement = suffix.some(
		(entry) =>
			entry.sourceEntry.type === "context_edit" &&
			entry.sourceEntry.replacement !== null &&
			!omittedSuffixIds.has(entry.sourceEntry.targetId),
	);
	const isRecoveryOmissionSuffix =
		exceededBudget &&
		!hasExternalReplacement &&
		suffix.some(
			(entry) =>
				entry.sourceEntry.type === "message" && entry.sourceEntry.message.role === "assistant" && isOmitted(entry),
		) &&
		suffix.every(
			(entry) => entry.sourceEntry.type !== "compaction" && (!isIntrinsicallyVisible(entry) || isOmitted(entry)),
		);
	if (isRecoveryOmissionSuffix) cutIndex++;

	// On production recent-token budgets (>= 4000 tokens), snap mid-turn cut points to a nearby clean
	// turn-start boundary within [-25%, +35%] of keepRecentTokens so compaction completes in 1 single
	// LLM pass instead of 2 sequential passes (history + turn-prefix). Skip when recovery omission
	// intentionally moved cutIndex past the last user input.
	let snappedToTurnStart = false;
	if (
		!isRecoveryOmissionSuffix &&
		exceededBudget &&
		keepRecentTokens >= 4000 &&
		!isProjectedTurnStart(entries[cutIndex])
	) {
		const sumRangeTokens = (from: number, to: number): number => {
			let sum = 0;
			for (let idx = from; idx < to; idx++) {
				sum += entries[idx].messages.reduce((acc, m) => acc + estimateTokens(m), 0);
			}
			return sum;
		};
		const prevTurn = findProjectedTurnStartIndex(entries, cutIndex, startIndex);
		let nextTurn = -1;
		for (let idx = cutIndex + 1; idx < endIndex; idx++) {
			if (isProjectedTurnStart(entries[idx])) {
				nextTurn = idx;
				break;
			}
		}
		const maxKept = Math.ceil(keepRecentTokens * 1.35);
		const minKept = Math.floor(keepRecentTokens * 0.75);
		let bestTurn = -1;
		let bestDelta = Number.POSITIVE_INFINITY;
		if (prevTurn > startIndex) {
			const keptAtPrev = sumRangeTokens(prevTurn, endIndex);
			if (keptAtPrev <= maxKept) {
				bestTurn = prevTurn;
				bestDelta = Math.abs(keptAtPrev - keepRecentTokens);
			}
		}
		if (nextTurn > cutIndex) {
			const keptAtNext = sumRangeTokens(nextTurn, endIndex);
			if (keptAtNext >= minKept && Math.abs(keptAtNext - keepRecentTokens) < bestDelta) {
				bestTurn = nextTurn;
			}
		}
		if (bestTurn > startIndex) {
			cutIndex = bestTurn;
			snappedToTurnStart = true;
		}
	}

	while (cutIndex > startIndex) {
		const previous = entries[cutIndex - 1];
		if (previous.sourceEntry.type === "compaction" || previous.messages.length > 0) break;
		cutIndex--;
	}
	const startsTurn = snappedToTurnStart || isProjectedTurnStart(entries[cutIndex]);
	const turnStartIndex = startsTurn ? -1 : findProjectedTurnStartIndex(entries, cutIndex, startIndex);
	return {
		firstKeptEntryIndex: cutIndex,
		turnStartIndex,
		isSplitTurn: !startsTurn && turnStartIndex !== -1,
	};
}

export function prepareCompaction(
	pathEntries: SessionEntry[],
	settings: CompactionSettings,
): CompactionPreparation | undefined {
	if (pathEntries.length > 0 && pathEntries[pathEntries.length - 1].type === "compaction") {
		return undefined;
	}

	const projection = buildSessionProjection(pathEntries);
	const projectedEntries = projection.entries;
	const sourceEntries = projectedEntries.map((entry) => entry.sourceEntry);
	// The newest compaction is projected first. Older compaction entries can still
	// occur in its retained raw range, but their projected contribution is empty.
	const prevCompactionIndex = projectedEntries.findIndex(
		(entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
	);

	let previousSummary: string | undefined;
	let boundaryStart = 0;
	if (prevCompactionIndex >= 0) {
		previousSummary = (projectedEntries[prevCompactionIndex].sourceEntry as CompactionEntry).summary;
		// The canonical projection has already selected the previous compaction's retained tail.
		boundaryStart = prevCompactionIndex + 1;
	}
	const boundaryEnd = projectedEntries.length;
	const tokensBefore = estimateProjectedContextTokens(projection, pathEntries).tokens;
	const cutPoint = findProjectedCutPoint(projectedEntries, boundaryStart, boundaryEnd, settings.keepRecentTokens);

	const firstKeptEntry = projectedEntries[cutPoint.firstKeptEntryIndex]?.sourceEntry;
	if (!firstKeptEntry?.id) return undefined;
	const firstKeptEntryId = firstKeptEntry.id;
	const historyEnd = cutPoint.isSplitTurn ? cutPoint.turnStartIndex : cutPoint.firstKeptEntryIndex;

	const messagesToSummarize = projectedEntries
		.slice(boundaryStart, historyEnd)
		.flatMap(getMessagesFromProjectedEntryForCompaction);
	const turnPrefixMessages = cutPoint.isSplitTurn
		? projectedEntries
				.slice(cutPoint.turnStartIndex, cutPoint.firstKeptEntryIndex)
				.flatMap(getMessagesFromProjectedEntryForCompaction)
		: [];

	if (messagesToSummarize.length === 0 && turnPrefixMessages.length === 0) return undefined;

	// Extract file operations from edited model-visible messages and the previous compaction.
	const fileOps = extractFileOperations(messagesToSummarize, sourceEntries, prevCompactionIndex);

	// Also extract file ops from turn prefix if splitting
	if (cutPoint.isSplitTurn) {
		for (const msg of turnPrefixMessages) {
			extractFileOpsFromMessage(msg, fileOps);
		}
	}

	const prefixForkMessages = buildPrefixForkMessages(projection, cutPoint.firstKeptEntryIndex);
	const prefixRecentBoundaryAnchor = buildRecentBoundaryAnchor(projection, cutPoint.firstKeptEntryIndex);

	return {
		firstKeptEntryId,
		messagesToSummarize,
		turnPrefixMessages,
		isSplitTurn: cutPoint.isSplitTurn,
		tokensBefore,
		previousSummary,
		fileOps,
		settings,
		...(prefixForkMessages
			? {
					prefixForkMessages,
					prefixIncludesPreviousSummary: prevCompactionIndex >= 0,
					...(prefixRecentBoundaryAnchor ? { prefixRecentBoundaryAnchor } : {}),
				}
			: {}),
	};
}

// ============================================================================
// Idle Background Compaction Staging & Instant Swap Resolution
// ============================================================================

/**
 * Maximum new tokens allowed between a pre-staged cut point and a fresh cut point
 * for a 0-LLM-call instant swap (`~20k + 28k = <=48k` kept tokens = `<=18%` of 262k window).
 * Beyond this delta, compaction performs a fast incremental merge over only the delta messages.
 */
export const MAX_INSTANT_STAGED_DELTA_TOKENS = 28_000;

/**
 * Scale the instant-swap delta cap proportionally to the active model's context window so smaller
 * models (e.g. 64k context) never keep an overly large tail on an instant staged swap.
 */
export function computeMaxInstantStagedDeltaTokens(contextWindow?: number): number {
	if (!contextWindow || !Number.isFinite(contextWindow) || contextWindow <= 0) {
		return MAX_INSTANT_STAGED_DELTA_TOKENS;
	}
	return Math.min(MAX_INSTANT_STAGED_DELTA_TOKENS, Math.max(2000, Math.floor(contextWindow * 0.12)));
}

export interface StagedCompactionCheckpoint {
	/** Active previous compaction entry ID when this stage was computed (null if none). */
	baseCompactionId: string | null;
	/** Exact ordered sourceEntry IDs of projected entries summarized into `rawSummary`. */
	summarizedEntryIds: string[];
	/** Entry ID of the first kept entry immediately after `summarizedEntryIds`. */
	firstKeptEntryId: string;
	/** Raw markdown summary WITHOUT trailing `<read-files>` / `<modified-files>` XML. */
	rawSummary: string;
	/** Formatted summary WITH `<read-files>` / `<modified-files>` XML ready for instant swap. */
	formattedSummary: string;
	/** Accumulated file operations up through `summarizedEntryIds`. */
	fileOps: FileOperations;
	/** Computed file lists ready for `CompactionDetails`. */
	details: CompactionDetails;
	/** Estimated `tokensBefore` when the stage was created. */
	tokensAtStage: number;
	/** Provider usage of the background LLM call(s). */
	usage?: Usage;
	/** Set if background staging fell back from PGX KV prefix fork to plain-text serialization. */
	forkFallback?: PrefixForkFallbackKind;
	/** Timestamp when stage finished. */
	createdAt: number;
}

export interface StagedCompactionPreparationPlan {
	preparation: CompactionPreparation;
	baseCompactionId: string | null;
	summarizedEntryIds: string[];
}

export type StagedCompactionResolution =
	| {
			kind: "instant";
			result: CompactionResult;
	  }
	| {
			kind: "delta";
			plan: StagedCompactionPreparationPlan;
	  };

/**
 * Prepare a background staging plan (either from scratch or rolling an existing stage forward
 * across only the newly settled delta entries).
 */
export function prepareCompactionForStaging(
	pathEntries: SessionEntry[],
	settings: CompactionSettings,
	existingStage?: StagedCompactionCheckpoint,
	maxInstantDeltaTokens = MAX_INSTANT_STAGED_DELTA_TOKENS,
): StagedCompactionPreparationPlan | "already_fresh" | undefined {
	if (existingStage) {
		const resolved = resolveCompactionWithStage(pathEntries, settings, existingStage, maxInstantDeltaTokens);
		if (resolved?.kind === "instant") return "already_fresh";
		if (resolved?.kind === "delta") {
			if (!resolved.plan.preparation.isSplitTurn) return resolved.plan;
			// Background staging only stores clean whole-turn prefixes so `summarizedEntryIds`
			// always ends right before `firstKeptEntryId` and can roll forward cleanly.
			if (resolved.plan.preparation.messagesToSummarize.length === 0) return "already_fresh";
			const projection = buildSessionProjection(pathEntries);
			const projectedEntries = projection.entries;
			const prevCompactionIndex = projectedEntries.findIndex(
				(entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
			);
			const boundaryStart = prevCompactionIndex >= 0 ? prevCompactionIndex + 1 : 0;
			const historyEnd = boundaryStart + resolved.plan.summarizedEntryIds.length;
			const wholeTurnFirstKept = projectedEntries[historyEnd]?.sourceEntry;
			if (!wholeTurnFirstKept?.id) return "already_fresh";
			const wholeTurnFileOps = cloneFileOps(existingStage.fileOps);
			for (const msg of resolved.plan.preparation.messagesToSummarize) {
				extractFileOpsFromMessage(msg, wholeTurnFileOps);
			}
			const wholeTurnAnchor = buildRecentBoundaryAnchor(projection, historyEnd);
			const wholeTurnForkMessages = buildPrefixForkMessages(projection, historyEnd);
			return {
				baseCompactionId: resolved.plan.baseCompactionId,
				summarizedEntryIds: resolved.plan.summarizedEntryIds,
				preparation: {
					...resolved.plan.preparation,
					firstKeptEntryId: wholeTurnFirstKept.id,
					turnPrefixMessages: [],
					isSplitTurn: false,
					fileOps: wholeTurnFileOps,
					prefixForkMessages: wholeTurnForkMessages,
					prefixRecentBoundaryAnchor: wholeTurnAnchor,
				},
			};
		}
	}

	if (pathEntries.length > 0 && pathEntries[pathEntries.length - 1].type === "compaction") {
		return undefined;
	}

	const projection = buildSessionProjection(pathEntries);
	const projectedEntries = projection.entries;
	const sourceEntries = projectedEntries.map((entry) => entry.sourceEntry);
	const prevCompactionIndex = projectedEntries.findIndex(
		(entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
	);

	let previousSummary: string | undefined;
	let baseCompactionId: string | null = null;
	let boundaryStart = 0;
	if (prevCompactionIndex >= 0) {
		const prevComp = projectedEntries[prevCompactionIndex].sourceEntry as CompactionEntry;
		previousSummary = stripFormattedFileOperations(prevComp.summary);
		baseCompactionId = prevComp.id;
		boundaryStart = prevCompactionIndex + 1;
	}
	const boundaryEnd = projectedEntries.length;
	const tokensBefore = estimateProjectedContextTokens(projection, pathEntries).tokens;
	const cutPoint = findProjectedCutPoint(projectedEntries, boundaryStart, boundaryEnd, settings.keepRecentTokens);

	// Background staging only summarizes clean whole-turn prefixes so `rawSummary` can be rolled forward cleanly.
	const stageCutIndex = cutPoint.isSplitTurn ? cutPoint.turnStartIndex : cutPoint.firstKeptEntryIndex;
	if (stageCutIndex <= boundaryStart) return undefined;

	const firstKeptEntry = projectedEntries[stageCutIndex]?.sourceEntry;
	if (!firstKeptEntry?.id) return undefined;

	const messagesToSummarize = projectedEntries
		.slice(boundaryStart, stageCutIndex)
		.flatMap(getMessagesFromProjectedEntryForCompaction);
	if (messagesToSummarize.length === 0) return undefined;

	const summarizedEntryIds = projectedEntries.slice(boundaryStart, stageCutIndex).map((e) => e.sourceEntry.id);
	const fileOps = extractFileOperations(messagesToSummarize, sourceEntries, prevCompactionIndex);
	const prefixForkMessages = buildPrefixForkMessages(projection, stageCutIndex);
	const prefixRecentBoundaryAnchor = buildRecentBoundaryAnchor(projection, stageCutIndex);

	return {
		baseCompactionId,
		summarizedEntryIds,
		preparation: {
			firstKeptEntryId: firstKeptEntry.id,
			messagesToSummarize,
			turnPrefixMessages: [],
			isSplitTurn: false,
			tokensBefore,
			previousSummary,
			fileOps,
			settings,
			...(prefixForkMessages
				? {
						prefixForkMessages,
						prefixIncludesPreviousSummary: prevCompactionIndex >= 0,
						...(prefixRecentBoundaryAnchor ? { prefixRecentBoundaryAnchor } : {}),
					}
				: {}),
		},
	};
}

/**
 * Resolve a live compaction request against a pre-staged background checkpoint:
 * - Returns `{ kind: "instant", result }` (0 LLM calls, 0ms wait) when the summarized prefix matches
 *   bit-for-bit and the unsummarized delta up to the new cut point is `<= maxInstantDeltaTokens`.
 * - Returns `{ kind: "delta", plan }` when the prefix matches bit-for-bit and a larger delta arrived,
 *   so only the new delta messages need to be summarized and merged into `staged.rawSummary`.
 * - Returns `undefined` if the branch diverged (tree rewind, edit, or intervening compaction).
 */
export function resolveCompactionWithStage(
	pathEntries: SessionEntry[],
	settings: CompactionSettings,
	staged: StagedCompactionCheckpoint | undefined,
	maxInstantDeltaTokens = MAX_INSTANT_STAGED_DELTA_TOKENS,
): StagedCompactionResolution | undefined {
	if (!staged || staged.summarizedEntryIds.length === 0) return undefined;
	if (pathEntries.length > 0 && pathEntries[pathEntries.length - 1].type === "compaction") {
		return undefined;
	}

	const projection = buildSessionProjection(pathEntries);
	const projectedEntries = projection.entries;
	const prevCompactionIndex = projectedEntries.findIndex(
		(entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
	);
	const baseCompactionId =
		prevCompactionIndex >= 0 ? (projectedEntries[prevCompactionIndex].sourceEntry as CompactionEntry).id : null;
	if (baseCompactionId !== staged.baseCompactionId) return undefined;

	const boundaryStart = prevCompactionIndex >= 0 ? prevCompactionIndex + 1 : 0;
	const boundaryEnd = projectedEntries.length;
	const stagedCutIdx = boundaryStart + staged.summarizedEntryIds.length;
	if (stagedCutIdx >= boundaryEnd) return undefined;

	for (let k = 0; k < staged.summarizedEntryIds.length; k++) {
		if (projectedEntries[boundaryStart + k]?.sourceEntry.id !== staged.summarizedEntryIds[k]) {
			return undefined;
		}
	}
	if (projectedEntries[stagedCutIdx]?.sourceEntry.id !== staged.firstKeptEntryId) {
		return undefined;
	}

	const tokensBefore = estimateProjectedContextTokens(projection, pathEntries).tokens;
	const freshCut = findProjectedCutPoint(projectedEntries, boundaryStart, boundaryEnd, settings.keepRecentTokens);

	let deltaTokens = 0;
	if (freshCut.firstKeptEntryIndex > stagedCutIdx) {
		for (let idx = stagedCutIdx; idx < freshCut.firstKeptEntryIndex; idx++) {
			deltaTokens += projectedEntries[idx].messages.reduce((sum, m) => sum + estimateTokens(m), 0);
		}
	}

	if (deltaTokens <= maxInstantDeltaTokens) {
		return {
			kind: "instant",
			result: {
				summary: staged.formattedSummary,
				firstKeptEntryId: staged.firstKeptEntryId,
				tokensBefore,
				usage: staged.usage,
				details: staged.details,
				...(staged.forkFallback ? { forkFallback: staged.forkFallback } : {}),
			},
		};
	}

	// Build incremental delta plan from `stagedCutIdx` to `freshCut`
	const firstKeptEntry = projectedEntries[freshCut.firstKeptEntryIndex]?.sourceEntry;
	if (!firstKeptEntry?.id) return undefined;
	const historyEnd = freshCut.isSplitTurn ? freshCut.turnStartIndex : freshCut.firstKeptEntryIndex;
	const instantFallback = (): StagedCompactionResolution | undefined =>
		maxInstantDeltaTokens < 0
			? undefined
			: {
					kind: "instant",
					result: {
						summary: staged.formattedSummary,
						firstKeptEntryId: staged.firstKeptEntryId,
						tokensBefore,
						usage: staged.usage,
						details: staged.details,
						...(staged.forkFallback ? { forkFallback: staged.forkFallback } : {}),
					},
				};

	if (historyEnd < stagedCutIdx) {
		return instantFallback();
	}

	const deltaMessages =
		historyEnd > stagedCutIdx
			? projectedEntries.slice(stagedCutIdx, historyEnd).flatMap(getMessagesFromProjectedEntryForCompaction)
			: [];
	const turnPrefixStart = Math.max(stagedCutIdx, freshCut.turnStartIndex);
	const turnPrefixMessages =
		freshCut.isSplitTurn && freshCut.firstKeptEntryIndex > turnPrefixStart
			? projectedEntries
					.slice(turnPrefixStart, freshCut.firstKeptEntryIndex)
					.flatMap(getMessagesFromProjectedEntryForCompaction)
			: [];
	if (deltaMessages.length === 0 && turnPrefixMessages.length === 0) {
		return instantFallback();
	}

	const mergedFileOps = cloneFileOps(staged.fileOps);
	for (const msg of deltaMessages) extractFileOpsFromMessage(msg, mergedFileOps);
	for (const msg of turnPrefixMessages) extractFileOpsFromMessage(msg, mergedFileOps);
	const summarizedEntryIds = projectedEntries
		.slice(boundaryStart, Math.max(stagedCutIdx, historyEnd))
		.map((e) => e.sourceEntry.id);
	const deltaPrefixForkMessages = buildPrefixForkMessages(projection, freshCut.firstKeptEntryIndex);
	const deltaBoundaryAnchor = buildRecentBoundaryAnchor(projection, freshCut.firstKeptEntryIndex);

	return {
		kind: "delta",
		plan: {
			baseCompactionId,
			summarizedEntryIds,
			preparation: {
				firstKeptEntryId: firstKeptEntry.id,
				messagesToSummarize: deltaMessages,
				turnPrefixMessages,
				isSplitTurn: freshCut.isSplitTurn && turnPrefixMessages.length > 0,
				tokensBefore,
				previousSummary: staged.rawSummary,
				fileOps: mergedFileOps,
				settings,
				...(deltaPrefixForkMessages
					? {
							prefixForkMessages: deltaPrefixForkMessages,
							prefixIncludesPreviousSummary: false,
							...(deltaBoundaryAnchor ? { prefixRecentBoundaryAnchor: deltaBoundaryAnchor } : {}),
						}
					: {}),
			},
		},
	};
}

/**
 * Convert a completed `CompactionResult` + `StagedCompactionPreparationPlan` into an immutable
 * `StagedCompactionCheckpoint` ready for `0ms` instant swap or incremental delta roll-forward.
 */
export function buildStagedCompactionCheckpoint(
	plan: StagedCompactionPreparationPlan,
	result: CompactionResult,
): StagedCompactionCheckpoint {
	const fileOps = cloneFileOps(plan.preparation.fileOps);
	const details = computeFileLists(fileOps);
	const rawSummary = stripFormattedFileOperations(result.summary);
	const formattedSummary = `${rawSummary}${formatFileOperations(details.readFiles, details.modifiedFiles)}`;
	return {
		baseCompactionId: plan.baseCompactionId,
		summarizedEntryIds: [...plan.summarizedEntryIds],
		firstKeptEntryId: plan.preparation.firstKeptEntryId,
		rawSummary,
		formattedSummary,
		fileOps,
		details,
		tokensAtStage: plan.preparation.tokensBefore,
		usage: result.usage,
		...(result.forkFallback ? { forkFallback: result.forkFallback } : {}),
		createdAt: Date.now(),
	};
}

/**
 * Build the exact post-compaction message prefix (`[SystemMessage, CompactionSummaryMessage, ...keptMessages]`)
 * for an idle PGX KV pre-warm immediately after background staging completes. Matches the exact projection
 * that `SessionManager.appendCompaction()` will emit once the staged checkpoint swaps in at 70%.
 */
export function buildPostStagePrewarmMessages(
	pathEntries: SessionEntry[],
	staged: StagedCompactionCheckpoint,
): AgentMessage[] | undefined {
	const projection = buildSessionProjection(pathEntries);
	const currentSystem = getCurrentSystemMessage(projection.messages);
	if (!currentSystem) return undefined;
	const firstKeptIdx = projection.entries.findIndex((entry) => entry.sourceEntry.id === staged.firstKeptEntryId);
	if (firstKeptIdx < 0) return undefined;
	const keptMessages = projection.entries
		.slice(firstKeptIdx)
		.flatMap((entry) => entry.messages.filter((m) => m.role !== "system"));
	const summaryMsg = createCompactionSummaryMessage(
		staged.formattedSummary,
		staged.tokensAtStage,
		new Date(staged.createdAt).toISOString(),
	);
	return [currentSystem, summaryMsg, ...keptMessages];
}

// ============================================================================
// Main compaction function
// ============================================================================

const TURN_PREFIX_SUMMARIZATION_PROMPT = `The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.`;

/**
 * Generate summaries for compaction using prepared data.
 * Returns CompactionResult - SessionManager adds uuid/parentUuid when saving.
 *
 * @param preparation - Pre-calculated preparation from prepareCompaction()
 * @param customInstructions - Optional custom focus for the summary
 * @param sessionId - Optional routing session ID forwarded without enabling prompt caching
 */
export async function compact(
	preparation: CompactionPreparation,
	model: Model<any>,
	apiKey: string | undefined,
	headers?: Record<string, string>,
	customInstructions?: string,
	signal?: AbortSignal,
	thinkingLevel?: ThinkingLevel,
	streamFn?: StreamFn,
	env?: Record<string, string>,
	retry?: RetryPolicy,
	callbacks?: RetryCallbacks,
	sessionId?: string,
	sessionThinkingLevel?: ThinkingLevel,
): Promise<CompactionResult> {
	const {
		firstKeptEntryId,
		messagesToSummarize,
		turnPrefixMessages,
		isSplitTurn,
		tokensBefore,
		previousSummary,
		fileOps,
		prefixForkMessages,
		prefixIncludesPreviousSummary,
		prefixRecentBoundaryAnchor,
		prefixForkMode,
		prefixForkTtftTimeoutMs,
	} = preparation;

	const prefixFork: PrefixForkOptions | undefined =
		prefixForkMessages && prefixForkMessages.length > 0
			? {
					messages: prefixForkMessages,
					sessionThinkingLevel,
					includesPreviousSummary: prefixIncludesPreviousSummary,
					recentBoundaryAnchor: prefixRecentBoundaryAnchor,
					...(prefixForkMode ? { mode: prefixForkMode } : {}),
					...(prefixForkTtftTimeoutMs !== undefined ? { ttftTimeoutMs: prefixForkTtftTimeoutMs } : {}),
				}
			: undefined;

	const useSinglePassPrefixFork =
		prefixFork !== undefined &&
		isPgxPrefixForkModel(model) &&
		getCurrentSystemMessage(prefixFork.messages) !== undefined;

	// Generate summaries and merge into one
	let summary: string;
	let summaryUsage: Usage;
	let forkFallback: PrefixForkFallbackKind | undefined;

	if (!useSinglePassPrefixFork && isSplitTurn && turnPrefixMessages.length > 0) {
		let historyText = previousSummary ?? "No prior history.";
		let historyUsage: Usage | undefined;
		if (messagesToSummarize.length > 0) {
			const historyResult = await generateSummaryWithUsage(
				messagesToSummarize,
				model,
				undefined,
				apiKey,
				headers,
				signal,
				customInstructions,
				previousSummary,
				thinkingLevel,
				streamFn,
				env,
				retry,
				callbacks,
				sessionId,
				prefixFork,
			);
			historyText = historyResult.text;
			historyUsage = historyResult.usage;
			forkFallback = historyResult.forkFallback;
		}
		const turnPrefixResult = await generateTurnPrefixSummary(
			turnPrefixMessages,
			model,
			apiKey,
			headers,
			env,
			signal,
			thinkingLevel,
			streamFn,
			retry,
			callbacks,
			sessionId,
			customInstructions,
		);
		// Merge into single summary
		summary = `${historyText}\n\n---\n\n**Turn Context (split turn):**\n\n${turnPrefixResult.text}`;
		summaryUsage = historyUsage ? combineUsage(historyUsage, turnPrefixResult.usage) : turnPrefixResult.usage;
	} else {
		// On single-pass prefix fork over a split turn, pass the full discarded range
		// (`messagesToSummarize` + `turnPrefixMessages`) so a TTFT fallback to plain-text
		// serialization never drops the split turn's prefix messages.
		const singlePassMessages =
			useSinglePassPrefixFork && isSplitTurn && turnPrefixMessages.length > 0
				? [...messagesToSummarize, ...turnPrefixMessages]
				: messagesToSummarize;
		const result = await generateSummaryWithUsage(
			singlePassMessages,
			model,
			undefined,
			apiKey,
			headers,
			signal,
			customInstructions,
			previousSummary,
			thinkingLevel,
			streamFn,
			env,
			retry,
			callbacks,
			sessionId,
			prefixFork,
		);
		summary = result.text;
		summaryUsage = result.usage;
		forkFallback = result.forkFallback;
	}

	// Compute file lists and append to summary
	const { readFiles, modifiedFiles } = computeFileLists(fileOps);
	summary += formatFileOperations(readFiles, modifiedFiles);

	if (!firstKeptEntryId) {
		throw new Error("First kept entry has no UUID - session may need migration");
	}

	return {
		summary,
		firstKeptEntryId,
		tokensBefore,
		usage: summaryUsage,
		details: { readFiles, modifiedFiles } as CompactionDetails,
		...(forkFallback ? { forkFallback } : {}),
	};
}

/**
 * Generate a summary for a turn prefix (when splitting a turn).
 */
async function generateTurnPrefixSummary(
	messages: AgentMessage[],
	model: Model<any>,
	apiKey: string | undefined,
	headers?: Record<string, string>,
	env?: Record<string, string>,
	signal?: AbortSignal,
	thinkingLevel?: ThinkingLevel,
	streamFn?: StreamFn,
	retry?: RetryPolicy,
	callbacks?: RetryCallbacks,
	sessionId?: string,
	customInstructions?: string,
): Promise<{ text: string; usage: Usage }> {
	const llmMessages = convertToLlm(messages);
	const conversationText = serializeConversation(llmMessages);
	let promptText = `# Conversation\n${conversationText}\n\n# Instructions\n${TURN_PREFIX_SUMMARIZATION_PROMPT}`;
	if (customInstructions) {
		promptText = `${promptText}\n\nAdditional focus: ${customInstructions}`;
	}

	const response = await completeSummarization(
		model,
		buildSummarizationContext(promptText),
		createSummarizationOptions(model, apiKey, headers, env, signal, thinkingLevel, sessionId),
		streamFn,
		retry,
		callbacks,
	);

	const failure = getSummarizationFailure(response, "Turn prefix summarization");
	if (failure) {
		throw new Error(failure);
	}
	if (response.content.some((block) => block.type === "toolCall")) {
		throw new Error("Turn prefix summarization attempted to call a tool");
	}

	return {
		text: contentText(response.content),
		usage: response.usage,
	};
}
