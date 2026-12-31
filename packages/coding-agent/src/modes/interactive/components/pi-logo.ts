import { backgroundAnsi, type Color, foregroundAnsi, isAppleTerminalSession } from "@earendil-works/pi-tui";
import { theme } from "../theme/theme.ts";

const RESET = "\x1b[0m";

/**
 * The PorkiPi emblem: 4 cells wide and 2 lines tall, colored from the active theme
 * (periwinkle/mint/slate in the default porkipi theme, #00ff41 / #8dffb3 / #00a32a in matrix).
 */
export function piLogoLines(): [string, string] {
	const mode = theme.getColorMode();
	const { accent, success, thinkingXhigh, border } = theme.colors;
	const secondary = theme.name === "matrix" ? thinkingXhigh : success;
	const fg = (color: Color) => foregroundAnsi(color, mode);
	const top = `${fg(accent)}${backgroundAnsi(border, mode)}▀${RESET}${fg(accent)}▀█${RESET} `;
	const bottom = `${fg(border)}█▀${RESET} ${fg(secondary)}█${RESET}`;
	return [top, bottom];
}

/**
 * Whether the terminal renders the half-block logo correctly. Apple Terminal draws gaps between rows and
 * misaligns the half blocks, so it gets the text wordmark instead.
 */
export function supportsPiLogo(): boolean {
	return !isAppleTerminalSession();
}

/** Text fallback for the logo: "PORKIPI" styled with the active theme accent colors. */
export function piWordmark(): string {
	const mode = theme.getColorMode();
	const { accent, success, thinkingXhigh } = theme.colors;
	const secondary = theme.name === "matrix" ? thinkingXhigh : success;
	return `${foregroundAnsi(accent, mode)}PORKI${RESET}${foregroundAnsi(secondary, mode)}PI${RESET}`;
}
