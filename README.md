<div align="center">

# PORKIPI

**A glass-box terminal coding agent that teaches you how LLMs actually work under the hood — live, while you build.**

[![CI](https://github.com/ishtihoss/porkipi/actions/workflows/ci.yml/badge.svg)](https://github.com/ishtihoss/porkipi/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ishtihoss/porkipi/actions/workflows/codeql.yml/badge.svg)](https://github.com/ishtihoss/porkipi/actions/workflows/codeql.yml)
[![Release](https://img.shields.io/github/v/release/ishtihoss/porkipi?style=flat-square&color=00ff88&label=release)](https://github.com/ishtihoss/porkipi/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-00ff88?style=flat-square)](LICENSE)
[![Node](https://img.shields.io/badge/node-%3E%3D22.19-339933?style=flat-square&logo=node.js&logoColor=white)](package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?style=flat-square&logo=typescript&logoColor=white)](tsconfig.base.json)

[![HF Kernel](https://img.shields.io/badge/%F0%9F%A4%97%20Blackwell%20Kernels-porkr%2Fgb10--fp8--blackwell--kernels-FFD21E?style=flat-square)](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels)
[![Optimized Model](https://img.shields.io/badge/%F0%9F%A4%97%20Optimized%20For-Muse--Glimmer--1.5%2030B-FFD21E?style=flat-square)](https://huggingface.co/collections/meta-models/muse-glimmer-15)
[![Upstream Fork](https://img.shields.io/badge/fork%20of-earendil--works%2Fpi%20v1.12.0-555555?style=flat-square)](https://github.com/earendil-works/pi)
[![GitHub Stars](https://img.shields.io/github/stars/ishtihoss/porkipi?style=flat-square&color=00ff88)](https://github.com/ishtihoss/porkipi/stargazers)
[![GitHub Issues](https://img.shields.io/github/issues/ishtihoss/porkipi?style=flat-square)](https://github.com/ishtihoss/porkipi/issues)

[Philosophy](#philosophy) · [GB10 Quickstart](docs/GB10-QUICKSTART.md) · [Live Telemetry & Math](#what-you-learn-under-the-hood) · [Commands](#commands--shortcuts) · [Kernels & Models](#supported-stack-kernels--models) · [Contributing](CONTRIBUTING.md)

</div>

---

## Philosophy

Most AI coding CLIs hide inference behind a spinning dot. **PorkiPi** is an open-source fork of [`earendil-works/pi`](https://github.com/earendil-works/pi) designed around a different idea: **turn your daily coding agent into a live systems-engineering instrument.**

Every time your local GPU runs a turn, PorkiPi measures and narrates the real physics happening on silicon:
- **Why prefill runs at ~1,700–2,000 tok/s while decode runs at ~25–37 tok/s** (Tensor Core compute-bound vs. LPDDR5X memory-bandwidth-bound Roofline physics).
- **How KV prefix caching turns a 15-second cold prompt into a 50ms follow-up** — and the exact hybrid KV memory footprint (`2 · L · H_kv · d · N · b`).
- **How lossless speculative decoding (DFlash-2)** breaks the single-pass RAM bandwidth wall, with live geometric acceptance inversion (`E[tok/pass] = (1 − α^(k+1)) / (1 − α)`).
- **How BPE tokenization (`chars/tok`) and softmax entropy (`H = −Σ p log₂ p`, `PPL = 2^H`)** shift between boilerplate code and uncertain design decisions.
- **What context compaction actually does** — live streaming progress bar, cut-point retention, non-destructive session tree saves, and one-time KV prefix resets.

> **Current Model Optimization:** PorkiPi is currently optimized end-to-end for **Meta's Muse-Glimmer-1.5 30B (Block-128 FP8 + DFlash-2 + NVFP4 KV)** running on **NVIDIA GB10 (DGX Spark / Lenovo ThinkStation PGX)** via [`satellitedown/mengine`](https://github.com/satellitedown/mengine) and our custom Apache-2.0 Blackwell CUDA kernels ([`porkr/gb10-fp8-blackwell-kernels`](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels)).
>
> **More Models Coming Soon:** PorkiPi auto-detects the active model on startup with a subtle, auto-dismissing terminal toast and adapts telemetry automatically for any OpenAI-compatible local or cloud model (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, `Claude`, etc.). Dedicated hardware/KV profiles for additional open-weight models are being added continuously — PRs are welcome via our [Model Profile issue template](.github/ISSUE_TEMPLATE/model_profile.md)!

---

## Screenshots & Live LLM X-Ray HUD

### 1. Math & Systems Engineering X-Ray (`/explain math`) + Subtle Startup Toast

Shows the subtle auto-dismissing model-detection toast (`optimized for Muse-Glimmer-1.5`), live Roofline GB/s bandwidth utilization, exact hybrid KV memory (`2·L·H_kv·d·N·b`), DFlash-2 geometric acceptance `α` + empirical slot survival, BPE compression (`chars/tok`), and live model confidence (`conf %`) / GPU softmax entropy (`H`, `H2`).

![PorkiPi Math & Systems Engineering X-Ray HUD](docs/assets/hud-math-xray.png)

### 2. Persistent Chronological Worklog (`/worklog`) + Live Bash Process Heartbeat

Default Tab 1 (`1:Worklog`) records every Prefill, Thinking, Streaming, Tool, Turn, and Compaction event chronologically with `HH:MM:SS` timestamps — backed by automatic 1 MB gzip rotation (~2 MB disk cap) and lossless daily rollups — alongside a live child-process heartbeat widget for long-running bash commands.

![PorkiPi Worklog & Live Bash Heartbeat](docs/assets/hud-worklog-live.png)

### 3. Live 70% Auto-Compaction Progress Bar + `/system` Prompt X-Ray

Silently pre-stages older turns while idle at 55% and auto-compacts cleanly at 70% of the context bar (with a live multi-stage progress bar and auto-resume), while `/system` lets you inspect the exact fixed system prompt, token footprint, and bound tools without breaking 95–99% KV prefix caching.

![PorkiPi Live Compaction & System Prompt X-Ray](docs/assets/hud-compact-and-system.png)

---

## What You Learn Under the Hood

| Signal | Where It Shows | Systems Concept Taught |
|---|---|---|
| **Roofline Memory Bandwidth (`BW %`, `GB/s`, `AI`)** | Footer + `/explain math` | Why single-batch LLM decode is memory-bandwidth bound (`(weights + KV) × pass/s`), while prefill is Tensor Core compute bound (`2 · P · tok/s`). |
| **Hybrid KV Cache RAM (`MiB KV`, `KV %`)** | Footer + `/explain kv` & `math` | Exact `2 · L · H_kv · d · N · b` memory across full-attention + sliding-window (SWA) layers, NVFP4 compression ratio vs. BF16, and why fixed system prompts keep 95–99% KV reuse. |
| **Speculative Decoding (`DFLASH`, `α`, slot curve)** | Footer + `/explain dflash` & `math` | Lossless draft-and-verify mathematics via 24-iteration bisection of `E[tok/pass] = (1 − α^(k+1)) / (1 − α)` and empirical per-slot survival. |
| **BPE Efficiency (`chars/tok`)** | `/explain math` & `/worklog` | Real `chars/tok` compression against provider token counts (prose ~4.2 vs. dense code/JSON ~2.8–3.4). |
| **Token Confidence & Entropy (`conf %`, `H`, `PPL`, `H2`)** | Footer (`conf %`) + `/explain math` | Live token confidence percentage in the footer plus full Shannon entropy `H = −Σ p log2 p` / GPU softmax surprisal `H = −log2 p` and Rényi-2 collision entropy `H2` in `/explain math`. |
| **Chronological Worklog (`/worklog`)** | `/explain` Tab 1 (default) | Timestamped live feed of every Prefill, Think, Stream, Tool, Compaction, and educational micro-lesson — persisted to disk with automatic 1 MB gzip rotation (~2 MB hard cap) + lossless daily rollups. |
| **Live Compaction Progress & Auto-Resume** | Bottom widget + `/explain compact` | Pre-stages older turns while idle at 55% and auto-compacts at 70% of the context bar (configurable), renders a live multi-stage progress bar (`Prefill → Reasoning → Writing → Saving`), and automatically resumes interrupted autonomous tool loops. |
| **Live Tool & Process Heartbeat** | Bottom `porkipi-tool` widget | Streams stdout/stderr tails, parses NDJSON/`stream-json`, detects buffered pipes (`\| tail`), tracks child process CPU/RSS via `ps`, and reports recently modified workspace files. |
| **System Prompt X-Ray (`/system`)** | Scrollable Matrix overlay | Inspects the exact active system prompt, character/token footprint, % of context window, and bound tools without breaking KV prefix caching. |

---

## Supported Stack, Kernels & Models

PorkiPi works with **any** provider supported by Pi (local OpenAI-compatible servers like `mengine`, `vLLM`, `llama.cpp`, `Ollama`, or cloud APIs). For **NVIDIA GB10 (DGX Spark / Lenovo ThinkStation PGX)** and **RTX 5090 (`sm_120a` / `sm_121a`)**, this is the exact open-source stack PorkiPi is tuned for today:

| Component | Repository / Link | License | Role |
|---|---|---|---|
| **Blackwell CUDA Kernels** | [`porkr/gb10-fp8-blackwell-kernels`](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels) | Apache-2.0 | Custom `sm_121a`/`sm_120a` W8A16 BF16-MMA decode (**238.7 GB/s = 99.8% empirical GB10 peak**), fused SwiGLU-in-MMA, zero-spill BF16 `lm_head`, and 105 TFLOP/s W8A8 FP8 prefill. |
| **Inference Engine** | [`satellitedown/mengine`](https://github.com/satellitedown/mengine) | Apache-2.0 | High-throughput C++20/CUDA serving engine with NVFP4 KV cache and lossless DFlash-2 block verification. |
| **Telemetry Patch (Optional)** | [`docs/patches/mengine-telemetry.patch`](docs/patches/mengine-telemetry.patch) | Apache-2.0 | Adds live `accepted_per_position`, exact weight bytes, KV format, and GPU softmax surprisal/Rényi-2 entropy to `mengine-serve` SSE `timings`. |
| **Base Model** | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Apache-2.0 | 30B hybrid-attention (13 full + 39 SWA) reasoning & coding model ([full HF collection](https://huggingface.co/collections/meta-models/muse-glimmer-15)). |
| **Block-128 FP8 Quant** | [`hostkimjang/Muse-Glimmer-1.5-30B-Oblique18-FP8`](https://huggingface.co/hostkimjang/Muse-Glimmer-1.5-30B-Oblique18-FP8) | Apache-2.0 | Near-lossless Block-128 FP8 decoder with untouched BF16 embeddings, `lm_head`, and vision tower. |
| **DFlash-2 Drafter** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) / [`NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | Apache-2.0 | 5-layer speculative drafter for lossless 3–5× decode acceleration over the GB10 bandwidth ceiling. |

👉 **Own an NVIDIA GB10 (DGX Spark / ThinkStation PGX) or Blackwell GPU?** Follow the turnkey **[GB10 Local Model Quickstart Guide](docs/GB10-QUICKSTART.md)**.

---

## Quick Install

Requires **Node.js ≥ 22.19**. PorkiPi installs as a separate `porkipi` command and never overwrites stock `pi` or `~/.pi/agent/settings.json`.

```bash
git clone https://github.com/ishtihoss/porkipi.git
cd porkipi
npm ci --ignore-scripts
npm run build
node scripts/install-porkipi-release.mjs
```

By default, `install-porkipi-release.mjs` builds an immutable release under `packages/coding-agent/dist/releases/` and atomically symlinks:
- `/opt/homebrew/bin/porkipi` on Apple Silicon macOS (if `/opt/homebrew/bin` exists), or
- `~/.local/bin/porkipi` on Linux / other platforms (override anytime with `PORKIPI_BIN_LINK=/path/to/porkipi`).

Because each release is immutable, upgrading PorkiPi never crashes already-open terminal tabs.

Then start PorkiPi inside any project:

```bash
cd /path/to/your/project
porkipi
```

---

## Commands & Shortcuts

| Command / Key | Description |
|---|---|
| `/explain` (`/xray`, `/learn`) | Open the 9-tab interactive LLM X-Ray (`1:Worklog`, `2:Turn`, `3:KV`, `4:Speed`, `5:DFlash`, `6:Think`, `7:Context`, `8:Compact`, `9:Math`). |
| `/worklog [all\|recent\|daily\|export]` | Jump straight to the timestamped worklog (`s` toggles Session / Recent / Daily rollups, `e` exports Markdown). |
| `/system [edit\|external\|append\|set\|save\|reload\|path\|reset]` (`/sysprompt`) | Opens a live multi-line editor directly (`Enter` newline, `Ctrl+S` save default to `~/.pi/agent/porkipi-system-prompt.md`, `Alt+Enter` session-only, `Ctrl+G` `$EDITOR`, `Ctrl+R` default, `Ctrl+O` tools). |
| `/compact [instructions]` | Manually compact context with a live multi-stage progress bar and automatic resume. |
| `/prune` | Visualize per-turn token weight bars and cleanly branch/rewind before bloated tool outputs. |
| `/model` / `/effort` | Interactive selectors for model and reasoning effort (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`). |
| `@low <prompt>` / `@med <prompt>` | One-turn reasoning effort override (`@off`, `@low`, `@med`, `@high`, `@xhigh`) that auto-restores after the turn. |
| `Option+M` (`Alt+M`) | Force-push a queued steering message immediately mid-turn. |
| `/porkipi [stats\|hud\|learn\|ticker\|watchdog\|trim\|compact]` | Configure HUD, learning trace, rolling thinking ticker, loop/stall watchdog, tool-output trimming (with disk spill), and auto-compact threshold (`20–95%` or `off`). |
| `/exit` (`/quit`, `/q`) | Cleanly exit PorkiPi. |

---

## Development & Testing

```bash
# Run PorkiPi unit tests & compaction suites
cd packages/coding-agent
npx vitest run test/porkipi.test.ts test/interactive-mode-compaction.test.ts test/compaction.test.ts

# Typecheck & lint PorkiPi extension
cd ../..
npx tsc -p packages/coding-agent/tsconfig.build.json --noEmit
npx biome check packages/coding-agent/src/extensions/porkipi packages/coding-agent/test/porkipi.test.ts
```

---

## Upstream Attribution & License

PorkiPi is a fork of **[`earendil-works/pi`](https://github.com/earendil-works/pi)** (v1.12.0), created by Mario Zechner / Earendil Inc. and released under the **MIT License**. See [LICENSE](LICENSE) for full license text.

- **Security:** See [SECURITY.md](SECURITY.md) for threat model and private vulnerability reporting.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). New local model profiles and telemetry improvements are especially welcome!
