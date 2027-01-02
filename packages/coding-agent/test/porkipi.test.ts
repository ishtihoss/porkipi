import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { colorToHex, type TUI } from "@earendil-works/pi-tui";
import { describe, expect, it, vi } from "vitest";
import { APP_NAME, APP_TITLE, CONFIG_DIR_NAME } from "../src/config.ts";
import { KEYBINDINGS, KeybindingsManager } from "../src/core/keybindings.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { BUILTIN_SLASH_COMMANDS } from "../src/core/slash-commands.ts";
import {
	appendWorklogEntry,
	applySystemPromptOverride,
	buildExplainTabContent,
	buildLearningMicroInsight,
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
	detectCrossTurnReasoningRedundancy,
	detectModelProfile,
	detectReasoningLoop,
	EXPLAIN_TABS,
	formatDurationCompact,
	formatLiveToolOutputLine,
	formatRollingThoughtLines,
	formatSystemPromptLines,
	formatToolBgCompactionStatus,
	formatTurnSummaryLine,
	formatWorklogTime,
	inspectBashCommandMeta,
	isNewerSemver,
	isRetrievalSyncEligibleModel,
	MIN_TOOL_STAGE_CONTEXT_TOKENS,
	normalizePorkiPiConfig,
	normalizeSystemPromptOverride,
	PORKIPI_VERSION,
	parseProviderTimings,
	parsePsDescendants,
	parseSystemPromptFile,
	parseThinkingPrefix,
	renderContextBar,
	renderPulseBar,
	resolveExplainTabId,
	resolveModelArchSpec,
	resolveRetrievalStatusUrl,
	resolveRetrievalSyncUrl,
	SYSTEM_PROMPT_APPEND_FILE_HEADER,
	SYSTEM_PROMPT_APPEND_HEADER,
	serializeSystemPromptFile,
	shouldIndexRetrievalFile,
	shouldTriggerAutoCompact,
	shouldTriggerBackgroundStage,
	shouldTrimTool,
	solveSpeculativeAlpha,
	stripAnsiSequences,
	stripAppendedSystemInstructions,
	trimToolResultText,
	type WorklogEntry,
	wrapWorklogText,
} from "../src/extensions/porkipi/helpers.ts";
import { formatBytesCompact, toCompactTurnTelemetry, WorklogStore } from "../src/extensions/porkipi/worklog-store.ts";
import { piLogoLines, piWordmark } from "../src/modes/interactive/components/pi-logo.ts";
import {
	DEFAULT_THEME_NAME,
	getAvailableThemes,
	getMarkdownTheme,
	getThemeByName,
	initTheme,
	MATRIX_THEME_NAME,
	normalizeThemeSetting,
	PORKICODER_THEME_NAME,
	PORKIPI_THEME_NAME,
	resolveThemeSetting,
	setTheme,
	theme,
} from "../src/modes/interactive/theme/theme.ts";
import { InteractiveThemeController } from "../src/modes/interactive/theme/theme-controller.ts";
import { validateThemeJson } from "../src/modes/interactive/theme/theme-schema.ts";
import { checkForNewPiVersion } from "../src/utils/version-check.ts";

describe("PorkiPi fork identity, theme, and force-push keybinding", () => {
	it("identifies as porkipi while sharing ~/.pi config dir with stock pi", () => {
		expect(APP_NAME).toBe("porkipi");
		expect(APP_TITLE).toBe("PORKIPI");
		expect(CONFIG_DIR_NAME).toBe(".pi");
	});

	it("skips upstream pi.dev version update nags", async () => {
		expect(await checkForNewPiVersion("1.12.0")).toBeUndefined();
	});

	it("ships the obsidian/periwinkle porkipi theme as default while keeping matrix selectable", () => {
		expect(DEFAULT_THEME_NAME).toBe(PORKIPI_THEME_NAME);
		const available = getAvailableThemes();
		expect(available[0]).toBe(PORKIPI_THEME_NAME);
		expect(available[1]).toBe(MATRIX_THEME_NAME);

		const defaultTheme = getThemeByName(PORKIPI_THEME_NAME);
		expect(defaultTheme).toBeDefined();
		expect(defaultTheme?.name).toBe(PORKIPI_THEME_NAME);
		expect(defaultTheme?.appearance).toBe("dark");
		expect(colorToHex(defaultTheme!.colors.accent)).toBe("#a8bceb");
		expect(colorToHex(defaultTheme!.colors.success)).toBe("#8ef0a8");
		expect(colorToHex(defaultTheme!.colors.warning)).toBe("#f4cb72");
		expect(colorToHex(defaultTheme!.colors.mdCode)).toBe("#a8bceb");
		expect(defaultTheme!.hasBgColor("mdCodeBg")).toBe(true);
		expect(colorToHex(defaultTheme!.colors.mdCodeBg)).toBe("#303034");

		const matrixTheme = getThemeByName(MATRIX_THEME_NAME);
		expect(matrixTheme).toBeDefined();
		expect(matrixTheme?.name).toBe(MATRIX_THEME_NAME);
		expect(matrixTheme?.appearance).toBe("dark");
		expect(colorToHex(matrixTheme!.colors.accent)).toBe("#00ff41");
		expect(matrixTheme!.hasBgColor("mdCodeBg")).toBe(false);

		// Both built-in theme JSON files conform strictly to theme.schema.json
		for (const file of ["porkipi.json", "matrix.json"] as const) {
			const json = JSON.parse(
				readFileSync(new URL(`../src/modes/interactive/theme/${file}`, import.meta.url), "utf-8"),
			);
			expect(() => validateThemeJson(file, json)).not.toThrow();
		}

		try {
			initTheme();
			expect(theme.name).toBe(PORKIPI_THEME_NAME);
			const defaultCodePill = getMarkdownTheme().code("shape_1024");
			expect(defaultCodePill).toContain("\x1b[48;");
			expect(defaultCodePill).toContain("\x1b[49m");
			const defaultLogo = piLogoLines().join("\n");
			const defaultWordmark = piWordmark();

			expect(setTheme(MATRIX_THEME_NAME)).toEqual({ success: true });
			expect(theme.name).toBe(MATRIX_THEME_NAME);
			expect(getMarkdownTheme().code("shape_1024")).not.toContain("\x1b[48;");
			expect(piLogoLines().join("\n")).not.toBe(defaultLogo);
			expect(piWordmark()).not.toBe(defaultWordmark);
		} finally {
			// Restore default theme for subsequent tests in the shared worker
			initTheme();
		}
	});

	it("migrates legacy v0.1.x porkicoder settings to the new default theme on upgrade", () => {
		const legacySingle = SettingsManager.inMemory({ theme: PORKICODER_THEME_NAME });
		expect(legacySingle.getThemeSetting()).toBeUndefined();
		expect(resolveThemeSetting(legacySingle.getThemeSetting(), "dark") ?? DEFAULT_THEME_NAME).toBe(
			PORKIPI_THEME_NAME,
		);

		const legacyAuto = SettingsManager.inMemory({ theme: `light/${PORKICODER_THEME_NAME}` });
		expect(legacyAuto.getThemeSetting()).toBe(`light/${PORKIPI_THEME_NAME}`);
		expect(resolveThemeSetting(legacyAuto.getThemeSetting(), "dark")).toBe(PORKIPI_THEME_NAME);
		expect(resolveThemeSetting(legacyAuto.getThemeSetting(), "light")).toBe("light");

		// Malformed slash values are not rewritten into valid-looking prefixes
		expect(normalizeThemeSetting(`${PORKICODER_THEME_NAME}/`)).toBe(`${PORKICODER_THEME_NAME}/`);
		expect(SettingsManager.inMemory({ theme: `${PORKICODER_THEME_NAME}/` }).getThemeSetting()).toBe(
			`${PORKICODER_THEME_NAME}/`,
		);

		// Project-level "porkicoder" preserves its override over a global theme
		const tempRoot = mkdtempSync(join(tmpdir(), "porkipi-theme-migrate-"));
		try {
			const agentDir = join(tempRoot, "agent");
			const projectDir = join(tempRoot, "project");
			mkdirSync(agentDir, { recursive: true });
			mkdirSync(join(projectDir, CONFIG_DIR_NAME), { recursive: true });
			writeFileSync(join(agentDir, "settings.json"), JSON.stringify({ theme: "dark" }));
			writeFileSync(
				join(projectDir, CONFIG_DIR_NAME, "settings.json"),
				JSON.stringify({ theme: PORKICODER_THEME_NAME }),
			);
			const layered = SettingsManager.create(projectDir, agentDir, { projectTrusted: true });
			expect(layered.getThemeSetting()).toBe(PORKIPI_THEME_NAME);
		} finally {
			rmSync(tempRoot, { recursive: true, force: true });
		}

		// InteractiveThemeController normalizes --use-theme / extension calls with legacy "porkicoder"
		const ui = {
			invalidate: vi.fn(),
			requestRender: vi.fn(),
			setTerminalColorSchemeNotifications: vi.fn(),
			onTerminalColorSchemeChange: vi.fn(() => () => {}),
			queryTerminalColors: vi.fn(async () => ({})),
		} as unknown as TUI;
		try {
			const singleController = new InteractiveThemeController(ui, {
				getSettingsManager: () => SettingsManager.inMemory(),
				showError: vi.fn(),
				onChanged: vi.fn(),
				initialThemeSetting: PORKICODER_THEME_NAME,
			});
			expect(singleController.getThemeSelection()).toBe(PORKIPI_THEME_NAME);
			expect(theme.name).toBe(PORKIPI_THEME_NAME);

			const pairController = new InteractiveThemeController(ui, {
				getSettingsManager: () => SettingsManager.inMemory(),
				showError: vi.fn(),
				onChanged: vi.fn(),
				initialThemeSetting: `light/${PORKICODER_THEME_NAME}`,
			});
			expect(pairController.getThemeSelection()).toBe(`light/${PORKIPI_THEME_NAME}`);
		} finally {
			initTheme();
		}

		// Direct references also resolve cleanly
		expect(resolveThemeSetting(PORKICODER_THEME_NAME, "dark")).toBe(PORKIPI_THEME_NAME);
		expect(getThemeByName(PORKICODER_THEME_NAME)?.name).toBe(PORKIPI_THEME_NAME);

		// Explicit matrix selection is preserved across reloads
		const matrixChoice = SettingsManager.inMemory({ theme: MATRIX_THEME_NAME });
		expect(matrixChoice.getThemeSetting()).toBe(MATRIX_THEME_NAME);
		expect(resolveThemeSetting(matrixChoice.getThemeSetting(), "dark")).toBe(MATRIX_THEME_NAME);
	});

	it("registers native Option+M / Alt+M force-push keybinding", () => {
		expect(KEYBINDINGS["app.message.forcePush"].defaultKeys).toBe("alt+m");
		const kb = new KeybindingsManager();
		expect(kb.getKeys("app.message.forcePush")).toEqual(["alt+m"]);
	});

	it("exposes ergonomic slash commands (/exit, /effort, /model, /models, /clear, /help, /status, /rewind, /stop)", () => {
		const names = new Set(BUILTIN_SLASH_COMMANDS.map((c) => c.name));
		for (const cmd of [
			"exit",
			"q",
			"quit",
			"effort",
			"thinking",
			"model",
			"models",
			"clear",
			"reset",
			"help",
			"status",
			"usage",
			"rewind",
			"stop",
			"abort",
		]) {
			expect(names.has(cmd)).toBe(true);
		}
	});
});

describe("PorkiPi PGX / Muse extension helpers", () => {
	it("parses per-turn thinking effort prefixes without colliding with @file mentions", () => {
		expect(parseThinkingPrefix("@low run git status")).toEqual({ level: "low", text: "run git status" });
		expect(parseThinkingPrefix("@med check failing tests")).toEqual({ level: "medium", text: "check failing tests" });
		expect(parseThinkingPrefix("@XHIGH audit race conditions")).toEqual({
			level: "xhigh",
			text: "audit race conditions",
		});
		expect(parseThinkingPrefix("@off say hi")).toEqual({ level: "off", text: "say hi" });
		expect(parseThinkingPrefix("@src/index.ts explain this")).toBeUndefined();
		expect(parseThinkingPrefix("@low")).toBeUndefined();
		expect(parseThinkingPrefix("@low /model")).toBeUndefined();
		expect(parseThinkingPrefix("@low !git status")).toBeUndefined();
		expect(parseThinkingPrefix("plain prompt")).toBeUndefined();
	});

	it("detects repeated reasoning loops while allowing normal thinking", () => {
		const normal =
			"First let's check packages/coding-agent/src/config.ts to see how getAgentDir reads environment variables. " +
			"Then we should inspect theme-controller.ts to verify how default themes resolve when no theme is set. " +
			"After that, let's check interactive-mode.ts around handleFollowUp and handleDequeue to wire handleForcePush cleanly.";
		expect(detectReasoningLoop(normal).detected).toBe(false);

		const block = "Wait, let me re-verify the exact line offset before editing the file because I want to be sure. ";
		const loopByBlock = `${normal}\n${block.repeat(4)}`;
		expect(detectReasoningLoop(loopByBlock).detected).toBe(true);

		const clauseLoop = [
			normal,
			"Let me double check if the buffer offset starts at zero or one in this parser.",
			"Actually maybe not.",
			"Let me double check if the buffer offset starts at zero or one in this parser.",
			"Hold on a second.",
			"Let me double check if the buffer offset starts at zero or one in this parser.",
			"Wait again.",
			"Let me double check if the buffer offset starts at zero or one in this parser.",
		].join("\n");
		expect(detectReasoningLoop(clauseLoop).detected).toBe(true);
	});

	it("strips ANSI and trims noisy tool outputs with mode-0600 disk spill", () => {
		const spillDir = mkdtempSync(join(tmpdir(), "porkipi-test-spill-"));
		try {
			const ansiLine = "\x1b[32mPASS\x1b[0m src/example.test.ts\n";
			expect(stripAnsiSequences(ansiLine)).toBe("PASS src/example.test.ts\n");

			const huge = Array.from({ length: 400 }, (_, i) => `\x1b[32mLINE ${i + 1}\x1b[0m: ${"x".repeat(60)}`).join(
				"\n",
			);
			expect(shouldTrimTool("bash", huge.length, 4000)).toBe(true);
			expect(shouldTrimTool("mcp__brave_search__brave_web_search", huge.length, 4000)).toBe(true);
			expect(shouldTrimTool("web_fetch", 25_000, 16_000)).toBe(false);
			expect(shouldTrimTool("web_fetch", 40_000, 16_000)).toBe(true);
			expect(shouldTrimTool("read", 5000, 4000)).toBe(false);
			expect(shouldTrimTool("read", 9000, 4000)).toBe(true);

			const res = trimToolResultText(huge, {
				toolName: "bash",
				toolCallId: "call_123",
				trimChars: 4000,
				spillDir,
			});
			expect(res.trimmed).toBe(true);
			expect(res.spillPath).toBeDefined();
			expect(existsSync(res.spillPath!)).toBe(true);
			expect(statSync(res.spillPath!).mode & 0o777).toBe(0o600);
			expect(readFileSync(res.spillPath!, "utf-8")).not.toContain("\x1b[");
			expect(res.text).toContain("LINE 1:");
			expect(res.text).toContain("LINE 400:");
			expect(res.text).toContain(res.spillPath!);
			expect(res.text.length).toBeLessThan(huge.length);
		} finally {
			rmSync(spillDir, { recursive: true, force: true });
		}
	});

	it("formats context bar, rolling thought lines, durations, and config normalization", () => {
		expect(renderContextBar(0.5, 10)).toBe("█████░░░░░");
		expect(renderContextBar(1.5, 8)).toBe("████████");
		expect(renderPulseBar(0, 10, 3)).toBe("███░░░░░░░");
		expect(renderPulseBar(3, 10, 3)).toBe("░░░███░░░░");
		expect(renderPulseBar(7, 10, 3)).toBe("░░░░░░░███");
		expect(renderPulseBar(8, 10, 3)).toBe("░░░░░░███░");

		const agyMeta = inspectBashCommandMeta(
			'cd /workspace/demo && timeout 540 agy --add-dir /workspace/demo -p "fix physics" 2>&1 | tail -60',
		);
		expect(agyMeta.timeoutSec).toBe(540);
		expect(agyMeta.bufferedByPipe).toBe("tail");
		expect(agyMeta.targetDir).toBe("/workspace/demo");
		expect(agyMeta.summary).toContain("timeout 540 agy");
		expect(inspectBashCommandMeta("npm test").bufferedByPipe).toBeUndefined();
		expect(inspectBashCommandMeta("npm test").usesRemoteGpu).toBeUndefined();
		expect(inspectBashCommandMeta("timeout 5m pytest").timeoutSec).toBe(300);
		expect(inspectBashCommandMeta('pgx-imagegen "hero banner" --out ./hero.png').usesRemoteGpu).toBe(true);
		expect(
			inspectBashCommandMeta('node /Users/porkr/projects/pgx_workstation/tools/pgx-image/cli.mjs "cat"')
				.usesRemoteGpu,
		).toBe(true);

		const psSample = [
			" 98387 84677  0.4  85000 S+ porkipi",
			"  7647 98387  0.0   2400 Ss /bin/bash",
			"  7648  7647  0.0   1200 S  timeout",
			"  7649  7647  0.0   1100 S  tail",
			"  7650  7648  6.4 312000 R  /opt/homebrew/Caskroom/antigravity-cli/antigravity",
			"  9999     1 12.0 200000 R  unrelated-app",
		].join("\n");
		const desc = parsePsDescendants(psSample, 98387);
		expect(desc?.leafName).toBe("antigravity");
		expect(desc?.totalCpuPct).toBeCloseTo(6.4, 1);
		expect(desc?.totalRssBytes).toBe((2400 + 1200 + 1100 + 312000) * 1024);
		expect(desc?.isRunning).toBe(true);
		expect(parsePsDescendants(psSample, 123456)).toBeUndefined();

		expect(formatLiveToolOutputLine('{"type":"tool_use","name":"edit_file"}')).toBe("[tool_use] edit_file");
		expect(formatLiveToolOutputLine('{"delta":"Updating physics loop"}')).toBe("Updating physics loop");
		expect(formatLiveToolOutputLine("plain stdout line")).toBe("plain stdout line");
		expect(formatDurationCompact(1250)).toBe("1.3s");
		expect(formatDurationCompact(65_000)).toBe("1m05s");

		const lines = formatRollingThoughtLines(
			"line one\n\nline two is a bit longer here\nline three\nline four",
			24,
			3,
		);
		expect(lines.length).toBe(3);
		expect(lines[lines.length - 1]).toBe("line four");

		expect(DEFAULT_PORKIPI_CONFIG.ticker).toBe(false);
		expect(DEFAULT_PORKIPI_CONFIG.learn).toBe(true);
		expect(DEFAULT_PORKIPI_CONFIG.autoCompactPercent).toBe(70);
		expect(normalizePorkiPiConfig(null)).toEqual(DEFAULT_PORKIPI_CONFIG);
		expect(
			normalizePorkiPiConfig({
				hud: false,
				learn: false,
				watchdog: "auto",
				trimChars: 24000,
				autoCompactPercent: 65,
			}),
		).toEqual({
			hud: false,
			ticker: false,
			learn: false,
			watchdog: "auto",
			trimChars: 24000,
			autoCompactPercent: 65,
		});
		expect(normalizePorkiPiConfig({ autoCompactPercent: 0 }).autoCompactPercent).toBe(0);
		expect(normalizePorkiPiConfig({ autoCompactPercent: 5 }).autoCompactPercent).toBe(70);
		expect(normalizePorkiPiConfig({ autoCompactPercent: 120 }).autoCompactPercent).toBe(70);
	});

	it("parses mengine/llama timings and generates live educational insights and X-Ray tabs", () => {
		const timings = parseProviderTimings({
			prompt_n: 16,
			prompt_reused_n: 27242,
			prompt_ms: 12.5,
			prompt_per_second: 1680,
			predicted_n: 342,
			reasoning_n: 260,
			predicted_ms: 13400,
			predicted_per_second: 25.5,
			ttft_ms: 185,
			dflash_rounds: 100,
			dflash_accepted: 230,
			lookup_accepted: 12,
		});
		expect(timings?.promptReused).toBe(27242);
		expect(timings?.dflashAccepted).toBe(230);
		expect(timings?.reasoningN).toBe(260);
		expect(parseProviderTimings({})).toBeUndefined();

		const metrics = {
			modelId: "pgx/muse-glimmer-1.5",
			promptNew: 16,
			promptReused: 27242,
			prefillMs: 12.5,
			prefillTokPerSec: 1680,
			predictedTokens: 342,
			reasoningTokens: 260,
			answerTokens: 82,
			decodeMs: 13400,
			decodeTokPerSec: 25.5,
			ttftMs: 185,
			kvHitRate: 99.94,
			dflashRounds: 100,
			dflashAccepted: 230,
			lookupAccepted: 12,
			dflashTokPerRound: 3.3,
			estPrefillSavedMs: 16215,
			contextTokens: 28000,
			contextWindow: 262144,
		};

		const insights = [0, 1, 2, 3, 4, 5].map((i) => buildLearningMicroInsight(metrics, i));
		expect(insights.some((s) => s.includes("KV Cache 100% hit") || s.includes("KV Cache 99% hit"))).toBe(true);
		expect(insights.some((s) => s.includes("DFlash-2") && s.includes("3.30 tok/pass"))).toBe(true);
		expect(insights.some((s) => s.includes("Prefill") && s.includes("Decode 25.5 t/s"))).toBe(true);
		expect(insights.some((s) => s.includes("Thinking split: 76%"))).toBe(true);
		expect(buildLearningMicroInsight(undefined, 0)).toContain("Prefill");
		expect(buildLearningMicroInsight(undefined, 0, { phase: "prefill", elapsedMs: 500 })).toContain("[PREFILL]");
		expect(
			buildLearningMicroInsight(undefined, 0, {
				phase: "thinking",
				elapsedMs: 2000,
				estTokens: 120,
				liveTokPerSec: 25.4,
			}),
		).toContain("[THINK]");
		expect(
			buildLearningMicroInsight(undefined, 0, {
				phase: "thinking",
				elapsedMs: 12000,
				estTokens: 320,
				liveTokPerSec: 25.4,
			}),
		).toContain("[DECODE PHYSICS]");
		expect(buildLearningMicroInsight(undefined, 0, { phase: "tool", activeToolName: "bash" })).toContain(
			"[TOOL: bash]",
		);

		expect(EXPLAIN_TABS[0].id).toBe("worklog");
		expect(EXPLAIN_TABS[0].key).toBe("1");
		expect(EXPLAIN_TABS[1].id).toBe("turn");
		expect(EXPLAIN_TABS[7].id).toBe("compact");
		expect(EXPLAIN_TABS[7].key).toBe("8");
		expect(EXPLAIN_TABS[8].id).toBe("math");
		expect(EXPLAIN_TABS[8].key).toBe("9");
		expect(resolveExplainTabId("")).toBe("worklog");
		expect(resolveExplainTabId("1")).toBe("worklog");
		expect(resolveExplainTabId("worklog")).toBe("worklog");
		expect(resolveExplainTabId("2")).toBe("turn");
		expect(resolveExplainTabId("kv")).toBe("kv");
		expect(resolveExplainTabId("dflash")).toBe("spec");
		expect(resolveExplainTabId("prefill")).toBe("speed");
		expect(resolveExplainTabId("compact")).toBe("compact");
		expect(resolveExplainTabId("8")).toBe("compact");
		expect(resolveExplainTabId("math")).toBe("math");
		expect(resolveExplainTabId("roofline")).toBe("math");
		expect(resolveExplainTabId("entropy")).toBe("math");
		expect(resolveExplainTabId("9")).toBe("math");
		for (const tab of EXPLAIN_TABS) {
			const view = buildExplainTabContent(tab.id, metrics, {
				autoCompactPercent: 50,
				keepRecentTokens: 20_000,
				contextTokens: 98_000,
				contextWindow: 262_144,
				lastCompaction: {
					timestampMs: 1_700_000_000_000,
					reason: "auto",
					tokensBefore: 134_000,
					tokensAfter: 22_000,
					durationMs: 38_500,
				},
			});
			expect(view.title.length).toBeGreaterThan(0);
			expect(view.lines.length).toBeGreaterThanOrEqual(2);
		}
		const compactView = buildExplainTabContent("compact", metrics, {
			autoCompactPercent: 50,
			keepRecentTokens: 20_000,
			contextTokens: 98_000,
			contextWindow: 262_144,
			lastCompaction: {
				timestampMs: 1_700_000_000_000,
				reason: "auto",
				tokensBefore: 134_000,
				tokensAfter: 22_000,
				durationMs: 38_500,
			},
		});
		expect(compactView.lines.join("\n")).toContain("Auto-compact: ON at 50% HUD");
		expect(compactView.lines.join("\n")).toContain("Zero-Pause KV-Fork Compaction");
		expect(compactView.lines.join("\n")).toContain("134k tok → ~22k tok");

		// Auto-compact trigger logic + hysteresis + monotonic live progress bar
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 50,
				contextPercent: 49.9,
				contextTokens: 130_800,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(false);
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 50,
				contextPercent: 50.2,
				contextTokens: 131_600,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(true);
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 50,
				contextPercent: 52,
				contextTokens: 136_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: false,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(false);
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 50,
				contextPercent: 54,
				contextTokens: 141_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				lastPostCompactPercent: 52,
			}),
		).toBe(false);
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 50,
				contextPercent: 58,
				contextTokens: 152_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				lastPostCompactPercent: 52,
			}),
		).toBe(true);
		expect(
			shouldTriggerAutoCompact({
				autoCompactPercent: 0,
				contextPercent: 90,
				contextTokens: 235_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(false);

		const p0 = computeCompactionProgress({
			phase: "preparing",
			elapsedMs: 100,
			tokensBefore: 131_000,
			keepRecentTokens: 20_000,
			thinkingChars: 0,
			summaryChars: 0,
		});
		const p1 = computeCompactionProgress({
			phase: "prefill",
			elapsedMs: 15_000,
			tokensBefore: 131_000,
			keepRecentTokens: 20_000,
			thinkingChars: 0,
			summaryChars: 0,
			maxSeenPercent: p0,
		});
		const p2 = computeCompactionProgress({
			phase: "thinking",
			elapsedMs: 25_000,
			tokensBefore: 131_000,
			keepRecentTokens: 20_000,
			thinkingChars: 1600,
			summaryChars: 0,
			maxSeenPercent: p1,
		});
		const p3 = computeCompactionProgress({
			phase: "writing",
			elapsedMs: 40_000,
			tokensBefore: 131_000,
			keepRecentTokens: 20_000,
			thinkingChars: 2400,
			summaryChars: 2400,
			maxSeenPercent: p2,
		});
		const p4 = computeCompactionProgress({
			phase: "saving",
			elapsedMs: 45_000,
			tokensBefore: 131_000,
			keepRecentTokens: 20_000,
			thinkingChars: 2400,
			summaryChars: 3600,
			maxSeenPercent: p3,
		});
		expect(p0).toBeLessThan(p1);
		expect(p1).toBeLessThan(p2);
		expect(p2).toBeLessThan(p3);
		expect(p3).toBeLessThan(p4);
		expect(p4).toBeLessThanOrEqual(99);

		// Worklog chronological dedupe, wrapping, and turn summary formatting
		const log: WorklogEntry[] = [];
		expect(
			appendWorklogEntry(log, { timestampMs: 1_700_000_000_000, kind: "PREFILL", text: "Encoding prompt" }),
		).toBe(true);
		expect(
			appendWorklogEntry(log, { timestampMs: 1_700_000_000_100, kind: "PREFILL", text: "Encoding prompt" }),
		).toBe(false);
		expect(
			appendWorklogEntry(log, { timestampMs: 1_700_000_001_000, kind: "LEARN", text: "Slot 1", dedupeKey: "s1" }),
		).toBe(true);
		expect(
			appendWorklogEntry(log, {
				timestampMs: 1_700_000_002_000,
				kind: "LEARN",
				text: "Slot 1 updated",
				dedupeKey: "s1",
			}),
		).toBe(false);
		expect(log.length).toBe(2);
		expect(formatWorklogTime(1_700_000_000_000)).toMatch(/^\d{2}:\d{2}:\d{2}$/);
		if (process.platform !== "win32") {
			const osHour = execFileSync("date", ["+%H"], { encoding: "utf-8" }).trim();
			expect(formatWorklogTime(Date.now()).slice(0, 2)).toBe(osHour);
		}
		expect(wrapWorklogText("one two three four five six seven eight", 16).length).toBeGreaterThanOrEqual(3);
		const summary = formatTurnSummaryLine(metrics);
		expect(summary).toContain("25.5 t/s");
		expect(summary).toContain("DFLASH 3.30x");
		expect(summary).toContain("KV 99%");
	});

	it("computes exact Roofline GB/s, hybrid KV memory, DFlash α, BPE ratio & Shannon entropy", () => {
		// 1. Extended mengine timings parsing (weight bytes, accepted_per_position, GPU softmax confidence)
		const extTimings = parseProviderTimings({
			dflash_rounds: 100,
			dflash_drafted: 500,
			dflash_accepted: 228,
			predicted_n: 328,
			predicted_ms: 13200,
			predicted_per_second: 24.85,
			accepted_per_position: [82, 62, 44, 26, 14],
			target_weight_bytes: 31310315520,
			dflash_weight_bytes: 1975684956,
			kv_cache: "nvfp4",
			conf_n: 500,
			mean_conf: 0.84,
			mean_surprisal_bits: 0.31,
			mean_renyi2_bits: 0.48,
			high_conf_n: 360,
			uncertain_n: 45,
		});
		expect(extTimings?.acceptedPerPosition).toEqual([82, 62, 44, 26, 14]);
		expect(extTimings?.kvCacheFormat).toBe("nvfp4");
		expect(extTimings?.meanSurprisalBits).toBeCloseTo(0.31, 4);

		// 2. Muse-Glimmer hybrid SWA (39L W=2048) + Full (13L) KV math matches real .mekv ~3.66 KiB/tok
		const museArch = resolveModelArchSpec("pgx/muse-glimmer-1.5");
		expect(museArch).toBeDefined();
		expect(resolveModelArchSpec("anthropic/claude-opus")).toBeUndefined(); // never fabricates GB10 for cloud models
		const kv100k = computeKvMemoryStats(museArch!, 100_000);
		expect(kv100k.kvBytesPerFullTok).toBeCloseTo(3744, 1); // 2 * 13 * 2 * 128 * 0.5625
		expect(kv100k.kvFullBytes).toBeCloseTo(374_400_000, -3);
		expect(kv100k.kvSwaBytes).toBeCloseTo(23_003_136, -3);
		expect(kv100k.compressionVsFullBf16).toBeGreaterThan(10); // hybrid SWA + NVFP4 vs 52 full BF16 layers!

		// 3. Roofline GB/s & Arithmetic Intensity on live PGX Muse speed (24.8 tok/s @ 3.28 tok/rnd)
		const roof = computeRooflineStats(
			{
				modelId: "pgx/muse-glimmer-1.5",
				promptNew: 500,
				promptReused: 99_500,
				prefillTokPerSec: 1600,
				predictedTokens: 328,
				reasoningTokens: 240,
				answerTokens: 88,
				decodeMs: 13_200,
				decodeTokPerSec: 24.85,
				dflashRounds: 100,
				dflashDrafted: 500,
				dflashAccepted: 228,
				dflashTokPerRound: 3.28,
				contextTokens: 100_000,
				contextWindow: 262_144,
			},
			museArch!,
		);
		expect(roof).toBeDefined();
		expect(roof!.impliedMinSpecMultiplier).toBeUndefined();
		expect(roof!.passesPerSec).toBeCloseTo(7.575, 2);
		expect(roof!.achievedBandwidthGBs).toBeGreaterThan(240);
		expect(roof!.achievedBandwidthGBs).toBeLessThan(273);
		expect(roof!.decodeArithmeticIntensity).toBeLessThan(10); // proves memory-bandwidth bound
		expect(roof!.prefillTflops).toBeCloseTo(96, 0); // 2 * 30B * 1600 tok/s = 96 TFLOP/s

		// Roofline honesty guard when speculative rounds aren't reported yet
		const roofUnreported = computeRooflineStats(
			{
				modelId: "pgx/muse-glimmer-1.5",
				promptNew: 500,
				promptReused: 50_000,
				predictedTokens: 300,
				reasoningTokens: 0,
				answerTokens: 300,
				decodeTokPerSec: 24.8,
				contextTokens: 50_500,
			},
			museArch!,
		);
		expect(roofUnreported?.impliedMinSpecMultiplier).toBeGreaterThan(2.5);

		// 4. Exact geometric inversion for speculative acceptance rate α
		const k = 5;
		const trueAlpha = 0.75;
		const exactTau = (1 - trueAlpha ** (k + 1)) / (1 - trueAlpha); // 3.2880859375
		expect(solveSpeculativeAlpha(exactTau, k)).toBeCloseTo(trueAlpha, 4);
		expect(solveSpeculativeAlpha(1.0, k)).toBe(0);
		expect(solveSpeculativeAlpha(k + 1, k)).toBe(1);

		// 5. BPE compression ratio
		const bpe = computeBpeStats(960, 264, 328, 240, 88);
		expect(bpe.charsPerToken).toBeCloseTo(1224 / 328, 3);
		expect(bpe.thinkCharsPerToken).toBeCloseTo(4.0, 3);
		expect(bpe.answerCharsPerToken).toBeCloseTo(3.0, 3);

		// 6. Exact Shannon entropy H = -Σ p log₂ p
		const uniform4 = computeTokenEntropyFromTopLogprobs([
			{ logprob: Math.log(0.25) },
			{ logprob: Math.log(0.25) },
			{ logprob: Math.log(0.25) },
			{ logprob: Math.log(0.25) },
		]);
		expect(uniform4?.entropyBits).toBeCloseTo(2.0, 5);
		expect(uniform4?.top1Prob).toBeCloseTo(0.25, 5);
		const det = computeTokenEntropyFromTopLogprobs([{ logprob: 0 }]);
		expect(det?.entropyBits).toBe(0);
		expect(det?.top1Prob).toBe(1);

		// 7. 9:Math tab renders all 5 engineering & math sections cleanly
		const mathView = buildExplainTabContent("math", {
			modelId: "pgx/muse-glimmer-1.5",
			promptNew: 500,
			promptReused: 99_500,
			prefillTokPerSec: 1600,
			predictedTokens: 328,
			reasoningTokens: 240,
			answerTokens: 88,
			decodeMs: 13_200,
			decodeTokPerSec: 24.85,
			specRounds: 100,
			dflashRounds: 100,
			dflashDrafted: 500,
			dflashAccepted: 228,
			acceptedPerPosition: [82, 62, 44, 26, 14],
			dflashTokPerRound: 3.28,
			dflashAlpha: 0.748,
			bpeCharsPerToken: 3.73,
			bpeThinkCharsPerToken: 4.0,
			bpeAnswerCharsPerToken: 3.0,
			entropySource: "dflash_softmax",
			meanEntropyBits: 0.31,
			meanRenyi2Bits: 0.48,
			meanTop1Prob: 0.84,
			entropyTokenCount: 500,
			highConfPct: 72,
			uncertainPct: 9,
			contextTokens: 100_000,
			contextWindow: 262_144,
		});
		const mathText = mathView.lines.join("\n");
		expect(mathText).toContain("1. Roofline BW");
		expect(mathText).toContain("2. KV & Attention");
		expect(mathText).toContain("3. DFlash α Math");
		expect(mathText).toContain("4. BPE Tokenizer");
		expect(mathText).toContain("5. Entropy & Conf");
		expect(mathText).toContain("GB/s");
		expect(mathText).toContain("α=74.8%");
		expect(mathText).toContain("3.73 chars/tok");
		expect(mathText).toContain("0.31 bits/tok");
	});

	it("persists worklog with hard size cap, gzip rotation, lossless daily rollups, hydration & export", () => {
		const dir = mkdtempSync(join(tmpdir(), "porkipi-wl-store-"));
		try {
			const store = new WorklogStore({
				dir,
				maxCurrentBytes: 600,
				maxArchives: 2,
				maxDailyRows: 30,
			});
			const day1 = new Date("2026-12-25T15:00:00Z").getTime();
			const day2 = new Date("2026-12-26T15:00:00Z").getTime();

			// Write enough records across two days & sessions to trigger multiple gzip rotations + archive pruning
			for (let i = 0; i < 18; i++) {
				const ts = i < 10 ? day1 + i * 1000 : day2 + i * 1000;
				const sid = i < 10 ? "sess-A" : "sess-B";
				store.append({
					ts,
					sid,
					k: "TURN",
					t: `Turn #${i}: 25.5 t/s · DFLASH 3.30x · KV 99% (padding ${"x".repeat(40)})`,
					m: toCompactTurnTelemetry({
						modelId: "pgx/muse-glimmer-1.5",
						promptNew: 20,
						promptReused: 2000,
						predictedTokens: 300,
						reasoningTokens: 210,
						answerTokens: 90,
						decodeTokPerSec: 25.5,
						dflashTokPerRound: 3.3,
						kvHitRate: 99.0,
					}),
				});
			}

			// Verify archive count is strictly bounded to maxArchives (2)
			const stats = store.getStorageStats();
			expect(stats.archiveCount).toBeLessThanOrEqual(2);
			expect(stats.totalBytes).toBeGreaterThan(0);
			expect(formatBytesCompact(stats.totalBytes)).toMatch(/B|KB|MB/);

			// Daily rollups MUST preserve ALL 18 turns even though oldest archives were pruned!
			const rollups = store.loadCombinedDailyRollups();
			const totalTurns = rollups.reduce((acc, r) => acc + r.turns, 0);
			expect(totalTurns).toBe(18);
			expect(rollups.length).toBeGreaterThanOrEqual(1);
			expect(rollups[0].tpsSum / rollups[0].tpsCount).toBeCloseTo(25.5, 1);
			expect(rollups[0].dflashSum / rollups[0].dflashCount).toBeCloseTo(3.3, 1);

			// Session hydration returns the newest chronological entries for sess-B (strictly ending with Turn #17)
			const hydratedB = store.loadSessionEntries("sess-B", 50);
			expect(hydratedB.length).toBeGreaterThanOrEqual(4);
			expect(hydratedB[hydratedB.length - 1].text).toContain("Turn #17");
			for (let i = 1; i < hydratedB.length; i++) {
				expect(hydratedB[i].timestampMs).toBeGreaterThanOrEqual(hydratedB[i - 1].timestampMs);
			}

			// Markdown export writes mode-0600 file cleanly
			const exportPath = store.exportMarkdown("Test Worklog", hydratedB);
			expect(existsSync(exportPath)).toBe(true);
			expect(statSync(exportPath).mode & 0o777).toBe(0o600);
			const md = readFileSync(exportPath, "utf-8");
			expect(md).toContain("# Test Worklog");
			expect(md).toContain("Turn #17");
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	it("auto-detects Muse optimized profile and future local/cloud models for subtle startup toast & /system viewer", () => {
		const muse = detectModelProfile({
			provider: "pgx",
			id: "muse-glimmer-1.5",
			contextWindow: 262_144,
			reasoning: true,
		});
		expect(muse.tier).toBe("optimized");
		expect(muse.displayName).toBe("Muse-Glimmer-1.5");
		expect(muse.toastText).toContain("optimized for Muse-Glimmer-1.5");
		expect(muse.toastText).toContain("/system");
		expect(muse.arch?.hwPeakBandwidthGBs).toBe(273);

		const qwen = detectModelProfile({ provider: "local", id: "Qwen3.8-27B-FP8", contextWindow: 131_072 });
		expect(qwen.tier).toBe("supported");
		expect(qwen.displayName).toBe("Qwen3.8-27B");

		const futureLocal = detectModelProfile(
			{ provider: "local", id: "org/llama-5-32b-instruct", contextWindow: 131_072, reasoning: true },
			{ targetWeightBytes: 18 * 1024 ** 3, kvCacheFormat: "fp8" },
		);
		expect(futureLocal.tier).toBe("adaptive");
		expect(futureLocal.displayName).toBe("llama-5-32b-instruct");
		expect(futureLocal.capabilityNote).toContain("local weights");
		expect(futureLocal.capabilityNote).toContain("reasoning");
		expect(futureLocal.arch?.kvFormatLabel).toBe("FP8");

		const cloud = detectModelProfile({ provider: "anthropic", id: "claude-sonnet-4-6", contextWindow: 200_000 });
		expect(cloud.tier).toBe("adaptive");
		expect(cloud.arch).toBeUndefined();
		expect(cloud.toastText).toContain("detected claude-sonnet-4-6");

		const none = detectModelProfile(undefined);
		expect(none.tier).toBe("adaptive");
		expect(none.toastText).toContain("/model");

		const wrapped = formatSystemPromptLines(
			"# Role\n\n- Keep answers concise and accurate when inspecting large codebases across multiple modules\n\n```ts\nconst x = 1;\n```",
			36,
		);
		expect(wrapped[0]).toEqual({ text: "# Role", kind: "heading" });
		expect(wrapped[1]).toEqual({ text: "", kind: "blank" });
		expect(wrapped.filter((l) => l.kind === "bullet").length).toBeGreaterThanOrEqual(2);
		expect(wrapped.some((l) => l.kind === "code" && l.text.includes("const x = 1;"))).toBe(true);
		expect(formatSystemPromptLines("", 40)[0].text).toContain("empty");

		// Semver update check helper + Session Totals in /explain 2:Turn HUD
		expect(PORKIPI_VERSION).toMatch(/^\d+\.\d+\.\d+/);
		expect(isNewerSemver("v0.1.2", "0.1.1")).toBe(true);
		expect(isNewerSemver("v0.2.0", "0.1.1")).toBe(true);
		expect(isNewerSemver("v1.0.0", "0.9.9")).toBe(true);
		expect(isNewerSemver("v0.1.1", "0.1.1")).toBe(false);
		expect(isNewerSemver("v0.1.0", "0.1.1")).toBe(false);
		expect(isNewerSemver(undefined, "0.1.1")).toBe(false);
		expect(isNewerSemver("invalid", "0.1.1")).toBe(false);

		const turnHud = buildExplainTabContent(
			"turn",
			{
				modelId: "gb10/muse-glimmer-1.5",
				promptNew: 40,
				promptReused: 59_000,
				predictedTokens: 300,
				reasoningTokens: 120,
				answerTokens: 180,
				decodeTokPerSec: 34.2,
				contextTokens: 60_000,
				contextWindow: 262_144,
			},
			{
				autoCompactPercent: 50,
				keepRecentTokens: 20_000,
				watchdogMode: "warn",
				sessionTotalIn: 4_700_000,
				sessionTotalOut: 59_000,
				sessionTotalCacheRead: 913_000,
			},
		);
		expect(turnHud.lines.join("\n")).toContain("Session Totals");
		expect(turnHud.lines.join("\n")).toContain("auto-compact 50%");
		expect(turnHud.lines.join("\n")).toContain("watchdog warn");

		// /system prompt override helpers (replace, idempotent append, normalize, strip)
		const basePrompt = "You are a helpful coding assistant.";
		expect(applySystemPromptOverride(basePrompt, undefined)).toBe(basePrompt);
		expect(applySystemPromptOverride(basePrompt, { mode: "replace", text: "Custom full prompt" })).toBe(
			"Custom full prompt",
		);
		const appended = applySystemPromptOverride(basePrompt, { mode: "append", text: "Always write concise diffs." });
		expect(appended).toContain(basePrompt);
		expect(appended).toContain(SYSTEM_PROMPT_APPEND_HEADER);
		expect(appended).toContain("Always write concise diffs.");
		// Re-applying append over an already-appended prompt must be strictly idempotent (never double-append!)
		const reAppended = applySystemPromptOverride(appended, { mode: "append", text: "Updated custom rule." });
		expect(reAppended.split(SYSTEM_PROMPT_APPEND_HEADER).length).toBe(2);
		expect(reAppended).toContain("Updated custom rule.");
		expect(reAppended).not.toContain("Always write concise diffs.");
		expect(stripAppendedSystemInstructions(appended)).toBe(basePrompt);
		expect(normalizeSystemPromptOverride({ mode: "append", text: "  " })).toBeUndefined();
		expect(normalizeSystemPromptOverride({ mode: "invalid", text: "hi" })).toBeUndefined();
		expect(normalizeSystemPromptOverride({ mode: "replace", text: "hello\r\nworld" })).toEqual({
			mode: "replace",
			text: "hello\nworld",
		});
		// Human-editable plain Markdown serialization & parsing for ~/.pi/agent/porkipi-system-prompt.md
		const serializedReplace = serializeSystemPromptFile({ mode: "replace", text: "Line 1\nLine 2" });
		expect(serializedReplace).toBe("Line 1\nLine 2\n");
		expect(parseSystemPromptFile(serializedReplace)).toEqual({ mode: "replace", text: "Line 1\nLine 2" });
		const serializedAppend = serializeSystemPromptFile({ mode: "append", text: "Always be concise.\nUse diffs." });
		expect(serializedAppend.startsWith(`${SYSTEM_PROMPT_APPEND_FILE_HEADER}\n\n`)).toBe(true);
		expect(parseSystemPromptFile(serializedAppend)).toEqual({
			mode: "append",
			text: "Always be concise.\nUse diffs.",
		});
		expect(parseSystemPromptFile("   \n  ")).toBeUndefined();
		expect(parseSystemPromptFile(`\uFEFF${SYSTEM_PROMPT_APPEND_FILE_HEADER}\n\nRule 1\n`)).toEqual({
			mode: "append",
			text: "Rule 1",
		});
		// Configurable /system editor keybindings
		expect(KEYBINDINGS["app.system.save"].defaultKeys).toBe("ctrl+s");
		expect(KEYBINDINGS["app.system.applySession"].defaultKeys).toEqual(["ctrl+enter", "alt+enter"]);
		expect(KEYBINDINGS["app.system.reset"].defaultKeys).toBe("ctrl+r");

		// 45% idle background compaction staging & post-stage KV pre-warm band, 55% fast-tool debounce band, & 20% (>=36k tok) tool-downtime threshold for 70% auto-compaction
		expect(computeBackgroundStagePercent(70)).toBe(45);
		expect(computeBackgroundStagePercent(0)).toBe(0);
		expect(computeBackgroundStagePercent(25)).toBe(15);
		expect(computeFastToolStagePercent(70)).toBe(55);
		expect(computeFastToolStagePercent(0)).toBe(0);
		expect(computeToolPrewarmStagePercent(70)).toBe(45);
		expect(computeToolPrewarmStagePercent(0)).toBe(0);
		expect(computeToolDowntimeStagePercent(70)).toBe(20);
		expect(computeToolDowntimeStagePercent(0)).toBe(0);
		expect(computeToolDowntimeStagePercent(30)).toBe(15);
		expect(MIN_TOOL_STAGE_CONTEXT_TOKENS).toBe(36_000);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 21.7,
				contextTokens: 57_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				mode: "tool",
			}),
		).toBe(true);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 18.3,
				contextTokens: 48_000,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				mode: "tool",
			}),
		).toBe(false);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 30.5,
				contextTokens: 20_000,
				contextWindow: 65_536,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				mode: "tool",
			}),
		).toBe(false);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 58.0,
				contextTokens: 38_000,
				contextWindow: 65_536,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
				mode: "tool",
			}),
		).toBe(true);
		expect(resolveRetrievalStatusUrl("http://thinkstationpgx-023f.local:8432/v1")).toBe(
			"http://thinkstationpgx-023f.local:8432/v1/retrieval/status",
		);
		expect(resolveRetrievalStatusUrl("http://thinkstationpgx-023f.local:8432/")).toBe(
			"http://thinkstationpgx-023f.local:8432/v1/retrieval/status",
		);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 44.8,
				contextTokens: 117_440,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(false);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 48.3,
				contextTokens: 126_661,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(true);
		expect(
			shouldTriggerBackgroundStage({
				autoCompactPercent: 70,
				contextPercent: 71.0,
				contextTokens: 186_122,
				contextWindow: 262_144,
				sawCompletedAssistantTurn: true,
				isIdle: true,
				hasPendingMessages: false,
				inFlight: false,
			}),
		).toBe(false); // >= 70% belongs to foreground auto-compact swap, not background stage

		// Phase 1 PGX live workspace retrieval sync helpers
		expect(
			isRetrievalSyncEligibleModel({
				provider: "pgx",
				api: "openai-completions",
				id: "muse-glimmer-1.5-30b-unbound-fp8",
				baseUrl: "http://thinkstationpgx-023f.local:8432/v1",
			}),
		).toBe(true);
		expect(
			isRetrievalSyncEligibleModel({
				provider: "openai",
				api: "openai-completions",
				id: "muse-glimmer-1.5-30b-unbound-fp8",
				baseUrl: "https://api.openai.com/v1",
			}),
		).toBe(false);
		expect(
			isRetrievalSyncEligibleModel({
				provider: "pgx",
				api: "openai-completions",
				id: "qwen3.8-27b",
				baseUrl: "http://thinkstationpgx-023f.local:8432/v1",
			}),
		).toBe(false);
		expect(resolveRetrievalSyncUrl("http://thinkstationpgx-023f.local:8432/v1/")).toBe(
			"http://thinkstationpgx-023f.local:8432/v1/retrieval/sync",
		);
		expect(resolveRetrievalSyncUrl("http://127.0.0.1:8439")).toBe("http://127.0.0.1:8439/v1/retrieval/sync");
		expect(shouldIndexRetrievalFile("src/core/compaction/compaction.ts", 4096)).toBe(true);
		expect(shouldIndexRetrievalFile("CMakeLists.txt", 1024)).toBe(true);
		expect(shouldIndexRetrievalFile("node_modules/foo/index.ts", 1024)).toBe(false);
		expect(shouldIndexRetrievalFile("dist/bundle.min.js", 1024)).toBe(false);
		expect(shouldIndexRetrievalFile("src/big.ts", 512 * 1024)).toBe(false);

		const delta = computeRetrievalSyncDelta(
			new Map([
				["a.ts", { mtimeMs: 100, size: 10 }],
				["b.ts", { mtimeMs: 100, size: 20 }],
				["deleted.ts", { mtimeMs: 100, size: 30 }],
			]),
			new Map([
				["a.ts", { mtimeMs: 100, size: 10 }],
				["b.ts", { mtimeMs: 200, size: 22 }],
				["added.ts", { mtimeMs: 300, size: 40 }],
			]),
		);
		expect(delta).toEqual({
			changed: ["added.ts", "b.ts"],
			removed: ["deleted.ts"],
		});

		// Live GPU-compacting-while-tool-runs HUD status copy
		const compactingUi = formatToolBgCompactionStatus("bash", {
			inFlight: true,
			prewarmInFlight: false,
			staged: false,
			prewarmed: false,
			autoCompactPercent: 70,
		});
		expect(compactingUi?.statusMessage).toBe("gpu compacting while bash runs");
		expect(compactingUi?.badgeLabel).toBe("GPU COMPACTING");
		expect(compactingUi?.activeOnGpu).toBe(true);
		expect(
			buildLearningMicroInsight(undefined, 0, {
				phase: "tool",
				activeToolName: "bash",
				bgCompaction: {
					inFlight: true,
					prewarmInFlight: false,
					staged: false,
					prewarmed: false,
					autoCompactPercent: 70,
				},
			}),
		).toContain("gpu compacting while bash runs");

		const prewarmUi = formatToolBgCompactionStatus("bash", {
			inFlight: false,
			prewarmInFlight: true,
			staged: true,
			prewarmed: false,
			autoCompactPercent: 70,
		});
		expect(prewarmUi?.statusMessage).toBe("gpu pre-warming KV while bash runs");
		expect(prewarmUi?.badgeLabel).toBe("GPU PREWARM");
		expect(prewarmUi?.activeOnGpu).toBe(true);

		const readyUi = formatToolBgCompactionStatus("bash", {
			inFlight: false,
			prewarmInFlight: false,
			staged: true,
			prewarmed: true,
			autoCompactPercent: 70,
		});
		expect(readyUi?.badgeLabel).toBe("KV READY");
		expect(readyUi?.activeOnGpu).toBe(false);

		const textStagedUi = formatToolBgCompactionStatus("bash", {
			inFlight: false,
			prewarmInFlight: false,
			staged: true,
			prewarmed: false,
			autoCompactPercent: 70,
		});
		expect(textStagedUi?.badgeLabel).toBe("STAGE READY");
		expect(textStagedUi?.statusMessage).toBe("checkpoint staged (/compact 0ms)");
		expect(textStagedUi?.activeOnGpu).toBe(false);

		expect(
			buildLearningMicroInsight(undefined, 0, {
				phase: "tool",
				activeToolName: "bash",
				contextTokens: 57_000,
				contextWindow: 262_144,
				bgCompaction: {
					inFlight: false,
					prewarmInFlight: false,
					staged: false,
					prewarmed: false,
					autoCompactPercent: 70,
				},
			}),
		).toBe("[TOOL: bash] 57k KV cached in VRAM while host runs bash; tool output returns to Prefill next");

		expect(
			buildLearningMicroInsight(undefined, 0, {
				phase: "idle",
				bgCompaction: {
					inFlight: true,
					prewarmInFlight: false,
					staged: false,
					prewarmed: false,
					autoCompactPercent: 70,
				},
			}),
		).toContain("[BG COMPACT]");
	});

	it("splits DFlash speculative acceptance by think vs visible span, detects cross-turn redundancy, and serializes PREWARM correlation", () => {
		const rawTimings = parseProviderTimings({
			prompt_n: 120,
			prompt_reused_n: 64_000,
			predicted_n: 500,
			reasoning_n: 300,
			predicted_ms: 12_500,
			predicted_per_second: 40.0,
			dflash_rounds: 120,
			dflash_drafted: 960,
			dflash_accepted: 380,
			dflash_think_rounds: 90,
			dflash_think_drafted: 720,
			dflash_think_accepted: 180,
			think_decode_ms: 9_000,
			dflash_vis_rounds: 30,
			dflash_vis_drafted: 240,
			dflash_vis_accepted: 200,
			vis_decode_ms: 3_500,
		});
		expect(rawTimings?.dflashThinkRounds).toBe(90);
		expect(rawTimings?.dflashVisRounds).toBe(30);
		expect(rawTimings?.thinkDecodeMs).toBe(9_000);
		expect(rawTimings?.visDecodeMs).toBe(3_500);

		const thinkSpan = computeSpanDflashMetrics(
			rawTimings?.dflashThinkRounds,
			rawTimings?.dflashThinkDrafted,
			rawTimings?.dflashThinkAccepted,
		);
		const visSpan = computeSpanDflashMetrics(
			rawTimings?.dflashVisRounds,
			rawTimings?.dflashVisDrafted,
			rawTimings?.dflashVisAccepted,
		);
		expect(thinkSpan.tokPerRound).toBeCloseTo(3.0, 2);
		expect(visSpan.tokPerRound).toBeCloseTo(7.667, 2);
		expect(thinkSpan.alpha).toBeDefined();
		expect(visSpan.alpha).toBeDefined();
		expect(visSpan.alpha!).toBeGreaterThan(thinkSpan.alpha! * 1.4);

		const turnMetrics = {
			modelId: "pgx/muse-glimmer-1.5",
			promptNew: 120,
			promptReused: 64_000,
			predictedTokens: 500,
			reasoningTokens: 300,
			answerTokens: 200,
			decodeTokPerSec: 40.0,
			kvHitRate: 99.8,
			ttftMs: 610,
			dflashRounds: 120,
			dflashDrafted: 960,
			dflashAccepted: 380,
			dflashTokPerRound: (380 + 120) / 120,
			dflashAlpha: solveSpeculativeAlpha((380 + 120) / 120, 8),
			dflashThinkTokPerRound: thinkSpan.tokPerRound,
			dflashThinkAlpha: thinkSpan.alpha,
			thinkDecodeTokPerSec: 300 / 9.0,
			dflashVisTokPerRound: visSpan.tokPerRound,
			dflashVisAlpha: visSpan.alpha,
			visDecodeTokPerSec: 200 / 3.5,
			thinkRedundancyPct: 42,
			prewarmSource: "post_compact" as const,
			prewarmOutcome: "parked" as const,
			prewarmVerified: true,
		};

		const compact = toCompactTurnTelemetry(turnMetrics);
		expect(compact.df_th).toBe(3.0);
		expect(compact.df_vis).toBe(7.67);
		expect(compact.a_th).toBeCloseTo(thinkSpan.alpha!, 3);
		expect(compact.a_vis).toBeCloseTo(visSpan.alpha!, 3);
		expect(compact.tps_th).toBeCloseTo(33.33, 2);
		expect(compact.tps_vis).toBeCloseTo(57.14, 2);
		expect(compact.th_dup).toBe(42);
		expect(compact.pw_src).toBe("post_compact");
		expect(compact.pw_ok).toBe("parked");

		const summaryLine = formatTurnSummaryLine(turnMetrics);
		expect(summaryLine).toContain("th 3.0x / vis 7.7x");
		expect(summaryLine).toContain("pw=post_compact:parked");

		const mathTab = buildExplainTabContent("math", turnMetrics);
		expect(mathTab.lines.join("\n")).toContain("Span split: think 3.00x");

		// Cross-turn redundancy: brief recap stays quiet; stuck verbatim re-derivation flags warn-only redundantLoop
		const priorScratchpad = [
			"First we inspected packages/coding-agent/src/core/agent-session.ts around line 3590 to trace how staged compaction checkpoints resolve.",
			"Next we verified that wasStagedPrewarmedHeadId must equal currentHeadId before marking prewarmedAtSwap true during an instant cutover.",
			"Finally we checked how post_compact prewarmLivePrefix schedules a 650ms idle maxTokens 1 request when no queued messages remain.",
			"Therefore the root cause of the unparked swap is head advancement between post-stage pre-warm completion and auto-compaction trigger.",
		].join(" ");
		const benignFollowUp = [
			"Now that we edited agent-session.ts, let us check packages/coding-agent/test/compaction-serialization.test.ts to add coverage.",
			"We want to verify both the timer priority guard when post_stage is armed and the prewarmHeadMismatch boolean when a delta message arrives.",
			"After running vitest on compaction-serialization, we will run Biome and TypeScript typechecking across the workspace.",
		].join(" ");
		const benignRes = detectCrossTurnReasoningRedundancy(benignFollowUp, priorScratchpad);
		expect(benignRes.redundantLoop).toBe(false);
		expect(benignRes.overlapPct).toBeLessThan(25);

		const stuckRederivation = `${priorScratchpad} Let us check one small extra note at the end.`;
		const stuckRes = detectCrossTurnReasoningRedundancy(stuckRederivation, priorScratchpad);
		expect(stuckRes.redundantLoop).toBe(true);
		expect(stuckRes.overlapPct).toBeGreaterThanOrEqual(70);
	});
});
