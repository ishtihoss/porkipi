<div align="center">

<a href="https://ishtihoss.github.io/porkipi/">
  <img src="docs/assets/porkipi-logo@256.png" alt="PorkiPi Logo" width="112" />
</a>

# PORKIPI

**A local-first, glass-box terminal coding agent built to make local models genuinely usable on consumer devices like the Lenovo ThinkStation PGX / DGX Spark (NVIDIA GB10): zero compaction freezes, real GPU silicon physics live while you build.**

**[Website (ishtihoss.github.io/porkipi)](https://ishtihoss.github.io/porkipi/)** · **[GB10 Quickstart](docs/GB10-QUICKSTART.md)** · **[Working Papers](https://ishti.dev/papers/zero-pause-kv-fork-compaction/)** · **[Releases](https://github.com/ishtihoss/porkipi/releases)**

[![CI](https://github.com/ishtihoss/porkipi/actions/workflows/ci.yml/badge.svg)](https://github.com/ishtihoss/porkipi/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ishtihoss/porkipi/actions/workflows/codeql.yml/badge.svg)](https://github.com/ishtihoss/porkipi/actions/workflows/codeql.yml)
[![Release](https://img.shields.io/github/v/release/ishtihoss/porkipi?style=flat-square&color=00ff88&label=release)](https://github.com/ishtihoss/porkipi/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-00ff88?style=flat-square)](LICENSE)
[![Node](https://img.shields.io/badge/node-%3E%3D22.19-339933?style=flat-square&logo=node.js&logoColor=white)](package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?style=flat-square&logo=typescript&logoColor=white)](tsconfig.base.json)

[![Paper WP-2026-12B](https://img.shields.io/badge/Paper-Zero--Pause%20KV--Fork%20Compaction-00ff88?style=flat-square)](https://ishti.dev/papers/zero-pause-kv-fork-compaction/)
[![Paper WP-2026-12](https://img.shields.io/badge/Paper-DFlash--2%20NVFP4%20QAT-00ff88?style=flat-square)](https://ishti.dev/papers/dflash2-nvfp4-qat/)
[![HF Kernel](https://img.shields.io/badge/HF%20Blackwell%20Kernels-porkr%2Fgb10--fp8--blackwell--kernels-FFD21E?style=flat-square)](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels)
[![HF NVFP4 QAT Drafter](https://img.shields.io/badge/HF%20NVFP4%20QAT%20Drafter-DFlash--2%20(1.84%20GiB)-FFD21E?style=flat-square)](https://huggingface.co/porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant)
[![Optimized Model](https://img.shields.io/badge/HF%20Optimized%20For-Muse--Glimmer--1.5%2030B-FFD21E?style=flat-square)](https://huggingface.co/collections/meta-models/muse-glimmer-15)
[![Upstream Fork](https://img.shields.io/badge/fork%20of-earendil--works%2Fpi%20v1.12.0-555555?style=flat-square)](https://github.com/earendil-works/pi)
[![GitHub Stars](https://img.shields.io/github/stars/ishtihoss/porkipi?style=flat-square&color=00ff88)](https://github.com/ishtihoss/porkipi/stargazers)
[![GitHub Issues](https://img.shields.io/github/issues/ishtihoss/porkipi?style=flat-square)](https://github.com/ishtihoss/porkipi/issues)

[Philosophy & Vision](#philosophy--vision) · [Zero-Pause Benchmarks](#zero-pause-context-compaction-nvidia-gb10-benchmarks) · [Screenshots](#screenshots--live-llm-x-ray-hud) · [GB10 Quickstart](docs/GB10-QUICKSTART.md) · [Roadmap](#where-we-are-going) · [Commands](#commands--shortcuts) · [Contributing](CONTRIBUTING.md)

<p>
  <a href="https://www.nvidia.com/en-us/startups/">
    <img src="docs/assets/nvidia-inception-program-badge-rgb-for-screen.svg" alt="NVIDIA Inception Program" width="160" />
  </a>
  <br />
  <sub>Forge Analytics &amp; Systems Inc. is a member of the NVIDIA Inception program.</sub>
</p>

</div>

---

## Philosophy & Vision

### What PorkiPi Is Today

Our core philosophy is simple: **make local models genuinely usable every day on consumer devices like the Lenovo ThinkStation PGX / DGX Spark (NVIDIA GB10), desktop Blackwell GPUs, and Apple Silicon workstations.**

Most AI coding CLIs treat local GPUs like a slow cloud endpoint hidden behind a spinning dot, turning consumer hardware into a sluggish experiment with multi-minute compaction freezes and cold re-prefill stalls once a real engineering session crosses 100k-150k tokens.

**PorkiPi** (an MIT-licensed fork of [`earendil-works/pi`](https://github.com/earendil-works/pi)) is built on a different thesis: **a single consumer workstation sitting on your desk should run long-horizon, 150k-262k-token coding agents with zero compaction freezes, sub-second turn responsiveness, and full glass-box observability into the hardware physics underneath.**

We co-design the CLI directly with the inference engine and GPU memory hierarchy around two core pillars:

1. **Zero-Pause Local Agent Architecture (Built for Unified-Memory Blackwell):**
   - Standard coding CLIs compact long sessions by flattening conversation turns into plain text, swapping the system prompt, stripping tool schemas, and turning off reasoning effort. On a local GPU, mutating token ~15 discards 100% of the cached KV state, causing an **~88-second compaction freeze** followed by another **~9-second cold prefill stall** on your very next prompt.
   - On a **128 GB unified-memory NVIDIA Grace-Blackwell GB10 (`sm_121a`, DGX Spark / Lenovo ThinkStation PGX)** running a hybrid-attention 30B model (`Muse-Glimmer-1.5-30B-FP8`, 13 full + 39 SWA layers) with a **4-bit NVFP4 KV cache**, an entire 170k-token KV branch takes only **~665 MiB**.
   - PorkiPi exploits that headroom by keeping your live coding branch and a pre-warmed compacted branch side-by-side inside a 12 GiB unified-RAM branch pool. Starting at **45% context during local tool runs** (turning 2-12 minute `bash`, build, and `pytest` waits into free GPU work while displaying **`gpu compacting while bash runs`** live in the HUD) and **55% while idle**, PorkiPi performs header-invariant KV forking and dual-branch NVFP4 pre-warming with 128-token chunked preemption. Hitting **70% auto-compact** becomes a **0.01 ms cutover** with **0.40 s Turn-1 TTFT**: zero pause, zero lost context, and instant keystroke preemption.

2. **A Live Glass-Box Systems-Engineering Instrument:**
   - Every turn measures and narrates what is actually happening on silicon:
     - **Roofline Physics:** Why prefill hits ~1,700-2,000 tok/s (~105 TFLOP/s Tensor Core compute-bound) while decode is bounded by LPDDR5X RAM bandwidth (`(weights + KV) × pass/s`).
     - **Hybrid KV Memory Math:** Exact `2 · L · H_kv · d · N · b` footprint across full-attention and sliding-window layers, NVFP4 compression ratio vs. BF16, and why fixed system headers sustain 95-99.8% KV prefix reuse.
     - **Lossless Speculative Decoding (DFlash-2 + Dual-BPE Workspace Retrieval):** Live geometric acceptance inversion (`E[tok/pass] = (1 - α^(k+1)) / (1 - α)`), empirical per-slot survival, and exact-distribution-preserving workspace indexing (`86.92 tok/s` on JSON file writes).
     - **Tokenization & Uncertainty:** Real BPE `chars/tok` compression and GPU softmax surprisal (`H = -log₂ p`, `PPL = 2^H`) plus Rényi-2 collision entropy (`H2`).

### Where We Are Going

PorkiPi is growing from a GB10 reference CLI into an open ecosystem for **private, local-first AI software engineering workstations**:

- **Standardizing the Open Compaction Protocol:** Turning our header-invariant KV fork, zero-decode pre-warm, read-only cache-write control, and 128-token chunked preemption handshake into a **vendor-neutral Open Compaction Protocol** with a public specification and reproducible conformance/benchmark suite. We will maintain our reference GB10 (`mengine`) implementation while bringing zero-pause compaction upstream to **`mlx-lm` (`server_v2`)** on Apple Silicon and across **`SGLang`**, **`vLLM`**, and **`llama.cpp`**.
- **Private Long-Horizon Engineering on Desktop Blackwell Hardware:** Making single-tenant **NVIDIA DGX Spark / ThinkStation PGX (GB10, `sm_121a`)**, **RTX 5090 (`sm_120a`)**, and multi-node local Blackwell desks a drop-in, zero-egress alternative to cloud coding APIs for engineering teams working on proprietary codebases.
- **Open Blackwell Kernels, NVFP4 QAT & Multi-Model Telemetry:** Continuing open research on Apache-2.0 `sm_121a`/`sm_120a` FP8/NVFP4 kernels, NVFP4 quantization-aware distillation and zero-bias 32-node DFlash-2 tree verification (`WP-2026-12`), and adding dedicated hardware/KV profiles for emerging open-weight coding models (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, and beyond).

> **Current End-to-End Reference Stack:** Tuned out of the box for **Meta's Muse-Glimmer-1.5 30B (Block-128 FP8 + DFlash-2 + NVFP4 KV)** on **NVIDIA GB10 (DGX Spark / ThinkStation PGX)** via [`satellitedown/mengine`](https://github.com/satellitedown/mengine) and our Apache-2.0 Blackwell CUDA kernels ([`porkr/gb10-fp8-blackwell-kernels`](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels)). PorkiPi remains lightweight and standalone: it auto-detects any OpenAI-compatible local or cloud model (`vLLM`, `SGLang`, `llama.cpp`, `mlx-lm`, `Ollama`, or cloud APIs) and adapts telemetry automatically. PRs for new model profiles are welcome via our [Model Profile issue template](.github/ISSUE_TEMPLATE/model_profile.md).

---

## Zero-Pause Context Compaction (NVIDIA GB10 Benchmarks)

Measured across **10 real 147k-179k-token coding sessions**, **40 planted needle-recall probes**, and **20 live typing-interrupt trials** on **1× NVIDIA GB10 (`sm_121a`, 128 GiB unified LPDDR5X)** running `Muse-Glimmer-1.5-30B-Unbound-FP8` with 4-bit NVFP4 KV cache (~665 MiB per 170k branch):

| Stage / Metric | Standard Cold `/compact` | PorkiPi Zero-Pause KV-Fork (GB10) | Improvement |
|---|---|---|---|
| **Compaction Freeze (UX Wait)** | `87.65 s` (0.0% KV reuse) | **`0.01 ms` cutover** (`22.15 s` async background fork at `99.8%` KV reuse) | **Zero visible stall** |
| **Post-Compaction Turn-1 TTFT** | `9.31 s` (0.0% KV reuse) | **`0.40 s` server / `0.62 s` LAN** (`98.6%` KV hit) | **15-23× faster** |
| **Summary Quality & Hygiene** | Cold full-prompt flatten | **`40/40` needle recall · `0/100` `<think>` or tool-call leaks** | Header-invariant suffix lock |
| **Typing / Tool-Exit Preemption** | Blocks until finish | **`0.18 ms` median release** (`666.3 ms` max) · **`100.0%` live 167k KV kept** · `0/20` socket errors | 128-tok chunked preemption |
| **JSON Tool-Call Write Speed** | `63.8 tok/s` baseline | **`86.92 tok/s` (+36.3%)** · `48.01 tok/s` (+12.8%) interactive code (`KS p = 0.983`) | Dual-BPE JSON workspace sync |
| **Blackwell `sm_121a` Kernels** | Generic FP8 path | **`238.7 GB/s` W8A16 decode (99.8% peak)** · **`105 TFLOP/s` W8A8 prefill** | Apache-2.0 custom CUDA |

**Open-Access Working Papers:**
- **[`WP-2026-12B`: Zero-Pause Context Compaction in Agentic Coding CLIs](https://ishti.dev/papers/zero-pause-kv-fork-compaction/):** Header-invariant KV forking, dual-branch NVFP4 pre-warming, 2048-token SWA ring rewind, 128-token chunked preemption, and Dual-BPE workspace retrieval.
- **[`WP-2026-12`: DFlash-2 NVFP4 QAT & Zero-Bias 32-Node Tree Verification](https://ishti.dev/papers/dflash2-nvfp4-qat/):** Quantization-aware distillation and lossless tree-speculative decoding on NVIDIA GB10.

---

## Screenshots & Live LLM X-Ray HUD

### 1. Zero-Pause Tool-Downtime Compaction (`gpu compacting while bash runs`)

Starting at **45% context** during long local tool executions (`bash`, builds, test suites), and **55%** while idle, PorkiPi silently puts idle GPU cycles to work KV-forking older turns and pre-warming the compacted NVFP4 branch in unified RAM. The HUD shows **`gpu compacting while bash runs`** live across the `BASH` process heartbeat, working status strip, `/worklog`, phase badge (`GPU COMPACTING`), and `live //` narration, rolling checkpoints forward automatically so hitting 70% swaps in `0.01 ms` (and yielding in `0.18 ms` median if you type or the tool exits).

![PorkiPi Zero-Pause Tool-Downtime Compaction: GPU Compacting While Bash Runs](docs/assets/hud-gpu-compacting-bash.png)

### 2. Math & Systems Engineering X-Ray (`/explain math`) + Subtle Startup Toast

Shows the subtle auto-dismissing model-detection toast (`optimized for Muse-Glimmer-1.5`), live Roofline GB/s bandwidth utilization, exact hybrid KV memory (`2·L·H_kv·d·N·b`), DFlash-2 geometric acceptance `α` + empirical slot survival, BPE compression (`chars/tok`), and live model confidence (`conf %`) / GPU softmax entropy (`H`, `H2`).

![PorkiPi Math & Systems Engineering X-Ray HUD](docs/assets/hud-math-xray.png)

### 3. Persistent Chronological Worklog (`/worklog`) + Live Bash Process Heartbeat

Default Tab 1 (`1:Worklog`) records every Prefill, Thinking, Streaming, Tool, Turn, and Compaction event chronologically with `HH:MM:SS` timestamps (backed by automatic 1 MB gzip rotation with a ~2 MB disk cap and lossless daily rollups) alongside a live child-process heartbeat widget for long-running bash commands.

![PorkiPi Worklog & Live Bash Heartbeat](docs/assets/hud-worklog-live.png)

### 4. Live Compaction Progress Bar + `/system` Prompt X-Ray

Fallback foreground or manual `/compact` renders a live multi-stage progress bar (`Prefill → Reasoning → Writing → Saving`) with automatic resume, while `/system` opens a live multi-line editor to inspect or customize the fixed system prompt, token footprint, and bound tools without breaking 95-99.8% KV prefix caching.

![PorkiPi Live Compaction & System Prompt X-Ray](docs/assets/hud-compact-and-system.png)

---

## What You Learn Under the Hood

| Signal | Where It Shows | Systems Concept Taught |
|---|---|---|
| **Tool-Downtime & Idle KV-Fork Staging (`gpu compacting while bash runs`)** | `BASH` widget + status bar + Footer + `/explain compact` | Starts background KV-fork compaction at **45%** during local tool waits (and **55%** idle), rolls checkpoints forward at `0.65×` hysteresis, parks dual NVFP4 branches in unified RAM, yields in `0.18 ms` median on keystroke/tool exit, and swaps in **`0.01 ms`** at **70%**. |
| **Roofline Memory Bandwidth (`BW %`, `GB/s`, `AI`)** | Footer + `/explain math` | Why single-batch LLM decode is memory-bandwidth bound (`(weights + KV) × pass/s`), while prefill is Tensor Core compute bound (`2 · P · tok/s`). |
| **Hybrid KV Cache RAM (`MiB KV`, `KV %`)** | Footer + `/explain kv` & `math` | Exact `2 · L · H_kv · d · N · b` memory across full-attention and sliding-window (SWA) layers, NVFP4 compression ratio vs. BF16 (~665 MiB per 170k branch), and why fixed system headers preserve 95-99.8% KV reuse. |
| **Speculative Decoding (`DFLASH`, `α`, slot curve) + Tier-2 Sync** | Footer + `/explain dflash` & `math` | Lossless draft-and-verify math via 24-iteration bisection of `E[tok/pass] = (1 - α^(k+1)) / (1 - α)`, empirical slot survival, and self-healing Dual-BPE workspace indexing (`86.92 tok/s` on JSON writes). |
| **BPE Efficiency (`chars/tok`)** | `/explain math` & `/worklog` | Real `chars/tok` compression against provider token counts (prose ~4.2 vs. dense code/JSON ~2.8-3.4). |
| **Token Confidence & Entropy (`conf %`, `H`, `PPL`, `H2`)** | Footer (`conf %`) + `/explain math` | Live token confidence percentage in the footer plus Shannon entropy `H = -Σ p log₂ p` / GPU softmax surprisal `H = -log₂ p` and Rényi-2 collision entropy `H2` in `/explain math`. |
| **Chronological Worklog (`/worklog`)** | `/explain` Tab 1 (default) | Timestamped live feed of every Prefill, Think, Stream, Tool, Stage, Compaction, and micro-lesson, persisted to disk with automatic 1 MB gzip rotation (~2 MB hard cap) and lossless daily rollups. |
| **Live Tool & Process Heartbeat** | Bottom `porkipi-tool` widget | Streams stdout/stderr tails, parses NDJSON/`stream-json`, detects buffered pipes (`\| tail`), tracks child process CPU/RSS via `ps`, reports edited workspace files, and surfaces live GPU background compaction while bash runs. |
| **System Prompt X-Ray (`/system`)** | Interactive Matrix editor | Inspects and edits the exact active system prompt (`~/.pi/agent/porkipi-system-prompt.md`), character/token footprint, % of context window, and bound tools, projected identically onto compaction forks so KV prefixes stay bit-exact. |

---

## Supported Stack, Kernels & Models

PorkiPi works with **any** provider supported by Pi (local OpenAI-compatible servers like `mengine`, `mlx-lm`, `SGLang`, `vLLM`, `llama.cpp`, `Ollama`, or cloud APIs). For **NVIDIA GB10 (DGX Spark / Lenovo ThinkStation PGX)** and **RTX 5090 (`sm_120a` / `sm_121a`)**, this is the exact open-source stack PorkiPi is tuned for today:

| Component | Repository / Link | License | Role |
|---|---|---|---|
| **Blackwell CUDA Kernels** | [`porkr/gb10-fp8-blackwell-kernels`](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels) | Apache-2.0 | Custom `sm_121a`/`sm_120a` W8A16 BF16-MMA decode (**238.7 GB/s = 99.8% empirical GB10 peak**), fused SwiGLU-in-MMA, zero-spill BF16 `lm_head`, and **105 TFLOP/s** W8A8 FP8 prefill. |
| **Inference Engine (Reference)** | [`satellitedown/mengine`](https://github.com/satellitedown/mengine) | Apache-2.0 | High-throughput C++20/CUDA serving engine with NVFP4 KV cache, dual-branch unified-RAM parking, chunked preemption, Dual-BPE retrieval, and lossless DFlash-2 verification. |
| **Telemetry Patch (Optional)** | [`docs/patches/mengine-telemetry.patch`](docs/patches/mengine-telemetry.patch) | Apache-2.0 | Adds live `accepted_per_position`, exact weight bytes, KV format, and GPU softmax surprisal/Rényi-2 entropy to `mengine-serve` SSE `timings`. |
| **Base Model** | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Apache-2.0 | 30B hybrid-attention (13 full + 39 SWA) reasoning & coding model ([full HF collection](https://huggingface.co/collections/meta-models/muse-glimmer-15)). |
| **Block-128 FP8 Quant** | [`hostkimjang/Muse-Glimmer-1.5-30B-Oblique18-FP8`](https://huggingface.co/hostkimjang/Muse-Glimmer-1.5-30B-Oblique18-FP8) | Apache-2.0 | Near-lossless Block-128 FP8 decoder with untouched BF16 embeddings, `lm_head`, and vision tower. |
| **DFlash-2 Drafter (Official)** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) / [`NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | Apache-2.0 | Default 5-layer speculative drafter for stock Meta checkpoints (lossless 3-5× decode acceleration over the GB10 bandwidth ceiling). |
| **NVFP4 QAT DFlash-2 Drafter (`WP-2026-12`)** | [`porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant`](https://huggingface.co/porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant) · [QAT Code](https://github.com/ishtihoss/unbound-dflash2-qat) | Apache-2.0 | Our 4-bit `W4A16_NVFP4` quantization-aware distilled drafter (`1.84 GiB` vs. `5.54 GB` BF16) + BF16 bilinear selector for 100% lossless speculative alignment on adapted/fine-tuned targets (reference drafter for `WP-2026-12` & `WP-2026-12B`; includes reproducible QAT + NVFP4 STE exporter). |
| **Working Papers** | [`WP-2026-12B`](https://ishti.dev/papers/zero-pause-kv-fork-compaction/) · [`WP-2026-12`](https://ishti.dev/papers/dflash2-nvfp4-qat/) | Open Access | Full methodology, ablations, and reproducible GB10 benchmark results for Zero-Pause KV-Fork Compaction and DFlash-2 NVFP4 QAT. |

**Own an NVIDIA GB10 (DGX Spark / ThinkStation PGX) or Blackwell GPU?** Follow the turnkey **[GB10 Local Model Quickstart Guide](docs/GB10-QUICKSTART.md)**.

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
| `/compact [instructions]` | Manually compact context (instant swap when a fresh staged checkpoint is warm, or live multi-stage progress bar + auto-resume). |
| `/prune` | Visualize per-turn token weight bars and cleanly branch/rewind before bloated tool outputs. |
| `/model` / `/effort` | Interactive selectors for model and reasoning effort (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`). |
| `@low <prompt>` / `@med <prompt>` | One-turn reasoning effort override (`@off`, `@low`, `@med`, `@high`, `@xhigh`) that auto-restores after the turn. |
| `Option+M` (`Alt+M`) | Force-push a queued steering message immediately mid-turn. |
| `/porkipi [stats\|hud\|learn\|ticker\|watchdog\|trim\|compact]` | Configure HUD, learning trace, rolling thinking ticker, loop/stall watchdog, tool-output trimming (with disk spill), and auto-compact threshold (`20-95%`, default `70%`, or `off`). |
| `/goal [--budget 4h] <objective>` | Start, inspect (`status`), `resume`, `pause`, `complete`, or `stop` long-running autonomous Goal Mode loops with disk checkpoints, `ECONNRESET` survival, subprocess PID/log re-attach, and Option+M force-push resume. |
| `/exit` (`/quit`, `/q`) | Cleanly exit PorkiPi. |

---

## Development & Testing

```bash
# Run PorkiPi unit tests & compaction serialization suites
cd packages/coding-agent
npx vitest run test/porkipi.test.ts test/compaction-serialization.test.ts test/interactive-mode-compaction.test.ts test/compaction.test.ts

# Typecheck & lint full monorepo
cd ../..
node scripts/check.mjs
```

---

## Upstream Attribution & License

PorkiPi is a fork of **[`earendil-works/pi`](https://github.com/earendil-works/pi)** (v1.12.0), created by Mario Zechner / Earendil Inc. and released under the **MIT License**. See [LICENSE](LICENSE) for full license text.

- **Security:** See [SECURITY.md](SECURITY.md) for threat model and private vulnerability reporting.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Open Compaction Protocol engine adapters (`mlx-lm`, `SGLang`, `vLLM`, `llama.cpp`), new local model profiles, and telemetry improvements are especially welcome.
- **Organization:** Developed and maintained by **Forge Analytics & Systems Inc.** ([porkicoder.com](https://porkicoder.com) · [ishti.dev](https://ishti.dev) · `ishti@porkicoder.com`). Forge Analytics & Systems Inc. is a member of the [NVIDIA Inception program](https://www.nvidia.com/en-us/startups/).
- **Trademarks:** NVIDIA, the NVIDIA logo, and NVIDIA Inception are trademarks and/or registered trademarks of NVIDIA Corporation in the U.S. and other countries.
