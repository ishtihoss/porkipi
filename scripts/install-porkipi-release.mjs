#!/usr/bin/env node
/**
 * Zero-downtime local release installer for PorkiPi.
 *
 * Builds the TypeScript sources and emits a self-contained ESM bundle into a new
 * immutable `packages/coding-agent/dist/releases/r-<timestamp>/` directory so any
 * already-running `porkipi` tabs keep their existing chunks untouched, then atomically
 * retargets `/opt/homebrew/bin/porkipi` to the new release.
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, rmSync, symlinkSync, unlinkSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "..");
const codingAgentDir = join(repoRoot, "packages", "coding-agent");
const releasesDir = join(codingAgentDir, "dist", "releases");
const defaultBinLink = existsSync("/opt/homebrew/bin")
	? "/opt/homebrew/bin/porkipi"
	: join(homedir(), ".local", "bin", "porkipi");
const binLink = process.env.PORKIPI_BIN_LINK || defaultBinLink;
const keepReleases = 5;

const stamp = new Date().toISOString().replace(/[-:T.Z]/g, "").slice(0, 14);
const releaseDir = join(releasesDir, `r-${stamp}`);
const releaseCli = join(releaseDir, "cli.js");

mkdirSync(releasesDir, { recursive: true });
mkdirSync(dirname(binLink), { recursive: true });

// 1. Rebuild pi-ai (offline, no network catalog fetch), pi-agent-core, and pi-tui so bundled releases always pick up transport/agent/TUI changes, then compile coding-agent + static assets
execFileSync("npm", ["--prefix", join(repoRoot, "packages", "ai"), "run", "build:offline"], {
	cwd: repoRoot,
	stdio: "inherit",
});
execFileSync("npm", ["--prefix", join(repoRoot, "packages", "agent"), "run", "build"], {
	cwd: repoRoot,
	stdio: "inherit",
});
execFileSync("npm", ["--prefix", join(repoRoot, "packages", "tui"), "run", "build"], {
	cwd: repoRoot,
	stdio: "inherit",
});
execFileSync("npm", ["run", "build:unbundled"], {
	cwd: codingAgentDir,
	stdio: "inherit",
});

// 2. Emit fresh self-contained bundle into the immutable release directory
execFileSync("node", [join(scriptDir, "build-coding-agent-bundle.mjs")], {
	cwd: codingAgentDir,
	stdio: "inherit",
	env: { ...process.env, PI_BUNDLE_OUT_DIR: releaseDir },
});

if (!existsSync(releaseCli)) {
	throw new Error(`Expected release CLI missing: ${releaseCli}`);
}

// 3. Atomically swap symlink so newly opened terminals get the latest build while existing tabs stay safe
const tmpLink = `${binLink}.tmp.${process.pid}`;
try {
	rmSync(tmpLink, { force: true });
	symlinkSync(releaseCli, tmpLink);
	execFileSync("mv", ["-f", tmpLink, binLink], { stdio: "inherit" });
} catch (error) {
	try {
		unlinkSync(tmpLink);
	} catch {
		// Ignore cleanup error
	}
	throw error;
}

// 4. Prune only very old immutable releases (keeping newest `keepReleases` so long-lived tabs stay safe)
const allReleases = readdirSync(releasesDir)
	.filter((name) => name.startsWith("r-"))
	.sort();
if (allReleases.length > keepReleases) {
	for (const stale of allReleases.slice(0, allReleases.length - keepReleases)) {
		rmSync(join(releasesDir, stale), { recursive: true, force: true });
	}
}

console.log(`Installed porkipi -> ${releaseCli}`);
