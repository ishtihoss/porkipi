# Security Policy

## Trust Boundary

PorkiPi is a local coding agent that runs with the permissions of the user who launches it. Like upstream [`earendil-works/pi`](https://github.com/earendil-works/pi), it intentionally does not enforce an OS sandbox by default. If you work in untrusted repositories, run PorkiPi inside a container or VM (see [`packages/coding-agent/docs/containerization.md`](packages/coding-agent/docs/containerization.md)).

### Built-in Local Hygiene
- Tool-output disk spills (`porkipi-spill`) and Markdown worklog exports are created with restrictive `0600` file permissions and `0700` directories.
- PorkiPi disables upstream `pi.dev` update pings and never transmits prompts, telemetry, or credentials anywhere beyond the explicitly configured provider endpoint in `~/.pi/agent/models.json`. In interactive TUI sessions, it performs a single non-blocking read-only check against GitHub's public `ishtihoss/porkipi` latest release endpoint to show a `new update available` badge (set `PORKIPI_NO_UPDATE_CHECK=1` to disable completely).
- When running local inference servers (`mengine`, `vLLM`, `llama.cpp`) on a LAN GPU host such as an NVIDIA GB10, bind to `127.0.0.1` + SSH tunnel or enforce Bearer authentication on a private LAN/VPN interface — never expose unauthenticated inference ports to the public internet.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security-sensitive vulnerabilities.

Report vulnerabilities privately via **[GitHub Security Advisories](https://github.com/ishtihoss/porkipi/security/advisories/new)** on this repository.

Please include:
- A clear description of the vulnerability and security impact
- Minimal reproduction steps or proof of concept
- Affected version / commit SHA and OS / Node.js version
- Any suggested mitigation

If the vulnerability originates in upstream `earendil-works/pi`, we will coordinate disclosure with upstream maintainers as well.
