import { backgroundAnsi, foregroundAnsi, isAppleTerminalSession, rgbColor } from "@earendil-works/pi-tui";
import { theme } from "../theme/theme.ts";

// PorkiCoder 3 Matrix palette: #00ff41 signature green, #8dffb3 phosphor mint, #00a32a deep emerald
const MATRIX = rgbColor(0, 255, 65);
const MINT = rgbColor(141, 255, 179);
const DEEP = rgbColor(0, 163, 42);
const RESET = "\x1b[0m";

/**
 * The PorkiPi Matrix emblem: 4 cells wide and 2 lines tall in PorkiCoder's signature
 * #00ff41 / #8dffb3 / #00a32a hardware palette.
 */
export function piLogoLines(): [string, string] {
	const mode = theme.getColorMode();
	const fg = (color: typeof MATRIX) => foregroundAnsi(color, mode);
	const top = `${fg(MATRIX)}${backgroundAnsi(DEEP, mode)}▀${RESET}${fg(MATRIX)}▀█${RESET} `;
	const bottom = `${fg(DEEP)}█▀${RESET} ${fg(MINT)}█${RESET}`;
	return [top, bottom];
}

/**
 * Whether the terminal renders the half-block logo correctly. Apple Terminal draws gaps between rows and
 * misaligns the half blocks, so it gets the text wordmark instead.
 */
export function supportsPiLogo(): boolean {
	return !isAppleTerminalSession();
}

/** Text fallback for the logo: "PORKIPI" in PorkiCoder's Matrix emerald and phosphor mint. */
export function piWordmark(): string {
	const mode = theme.getColorMode();
	return `${foregroundAnsi(MATRIX, mode)}PORKI${RESET}${foregroundAnsi(MINT, mode)}PI${RESET}`;
}
