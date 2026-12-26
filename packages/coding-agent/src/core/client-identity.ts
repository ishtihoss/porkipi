import { type ClientIdentity, PI_ATTRIBUTION } from "@earendil-works/pi-ai";
import type { GoogleAiUltraClient } from "@earendil-works/pi-ai/providers/google-ai-ultra";
import { VERSION } from "../config.ts";

/**
 * Optional Google `Desktop app` OAuth client for Google AI Ultra. Upstream Pi's client is
 * registered exclusively for official Pi builds, so PorkiPi forks read credentials from
 * environment variables (`PORKIPI_GOOGLE_OAUTH_CLIENT_ID` / `PORKIPI_GOOGLE_OAUTH_CLIENT_SECRET`).
 */
export const PI_GOOGLE_AI_ULTRA_CLIENT: GoogleAiUltraClient = {
	clientId: process.env.PORKIPI_GOOGLE_OAUTH_CLIENT_ID ?? "",
	clientSecret: process.env.PORKIPI_GOOGLE_OAUTH_CLIENT_SECRET ?? "",
};

/**
 * How pi's requests identify it to providers: a detailed `User-Agent` with pi's version, and attribution to pi as a
 * CLI agent.
 */
export function getClientIdentity(): ClientIdentity {
	return {
		userAgent: "detailed",
		version: VERSION,
		client: "pi-coding-agent",
		attribution: PI_ATTRIBUTION,
	};
}
