import { APP_NAME } from "../config.ts";
import type { SourceInfo } from "./source-info.ts";

export type SlashCommandSource = "extension" | "prompt" | "skill";

export interface SlashCommandInfo {
	name: string;
	description?: string;
	source: SlashCommandSource;
	sourceInfo: SourceInfo;
}

export interface BuiltinSlashCommand {
	name: string;
	description: string;
	argumentHint?: string;
}

export const BUILTIN_SLASH_COMMANDS: ReadonlyArray<BuiltinSlashCommand> = [
	{ name: "settings", description: "Open settings menu" },
	{ name: "model", description: "Select model (opens selector UI)", argumentHint: "<provider/model>" },
	{ name: "models", description: "Alias for /model (select model)", argumentHint: "<provider/model>" },
	{
		name: "effort",
		description: "Set reasoning effort / thinking level (opens selector UI)",
		argumentHint: "<level>",
	},
	{ name: "thinking", description: "Set thinking level", argumentHint: "<level>" },
	{ name: "tree", description: "Navigate session tree (switch branches)" },
	{ name: "rewind", description: "Alias for /tree (rewind or branch session)" },
	{ name: "scoped-models", description: "Enable/disable models for Ctrl+P cycling" },
	{ name: "export", description: "Export session (HTML default, or specify path: .html/.jsonl)" },
	{ name: "import", description: "Import a JSONL session, preserving its ID and working directory" },
	{ name: "share", description: "Share session via a Radius artifact or a GitHub gist" },
	{ name: "bug", description: "Report a bug to the Pi developers", argumentHint: "<description>" },
	{ name: "copy", description: "Copy last agent message to clipboard" },
	{ name: "name", description: "Set session display name" },
	{ name: "session", description: "Show session info and stats" },
	{ name: "status", description: "Alias for /session (show session info and stats)" },
	{ name: "usage", description: "Alias for /session (show token usage and stats)" },
	{ name: "changelog", description: "Show changelog entries" },
	{ name: "hotkeys", description: "Show all keyboard shortcuts" },
	{ name: "help", description: "Show all keyboard shortcuts and commands" },
	{ name: "fork", description: "Create a new fork from a previous user message" },
	{ name: "clone", description: "Duplicate the current session at the current position" },
	{ name: "trust", description: "Save project trust decision for future sessions" },
	{ name: "login", description: "Configure provider authentication", argumentHint: "<provider>" },
	{ name: "logout", description: "Remove provider authentication" },
	{ name: "resume", description: "Resume another session" },
	{ name: "new", description: "Start a new session" },
	{ name: "clear", description: "Start a new session (alias for /new)" },
	{ name: "reset", description: "Start a new session (alias for /new)" },
	{ name: "compact", description: "Manually compact the session context" },
	{ name: "reload", description: "Reload keybindings, extensions, skills, prompts, themes, and context files" },
	{ name: "stop", description: "Abort the active generation or compaction" },
	{ name: "abort", description: "Abort the active generation or compaction" },
	{ name: "exit", description: `Exit ${APP_NAME}` },
	{ name: "quit", description: `Quit ${APP_NAME}` },
	{ name: "q", description: `Quit ${APP_NAME}` },
];
