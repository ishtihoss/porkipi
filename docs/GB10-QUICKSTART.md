# NVIDIA GB10 / Local Model Quickstart for PorkiPi

This guide walks you from a fresh **NVIDIA GB10** workstation (**DGX Spark**, **Lenovo ThinkStation PGX**, or any Blackwell `sm_120a`/`sm_121a` GPU such as RTX 5090) to running **Muse-Glimmer-1.5 30B (Block-128 FP8 + DFlash-2 + NVFP4 KV)** inside **PorkiPi** with live Roofline bandwidth, hybrid KV cache, DFlash-2 `α`, BPE compression, and GPU softmax entropy telemetry.

> **Currently optimized for Muse-Glimmer-1.5:** All hardware constants, hybrid SWA+Full KV geometry, and speculative decoding formulas are tuned out of the box for Muse-Glimmer-1.5. PorkiPi also auto-detects other OpenAI-compatible local models (`mengine`, `vLLM`, `llama.cpp`, `Ollama`) and adapts telemetry automatically as new models ship.

---

## Hardware & Software Requirements

- **GPU Host (Server):** NVIDIA GB10 (128 GB unified LPDDR5X, 273 GB/s nominal / ~239 GB/s empirical peak, CUDA 13.0+) or RTX 5090 (`sm_120a`).
- **Client Machine (Your Laptop or the GB10 itself):** macOS or Linux with **Node.js ≥ 22.19**.
- **Disk Space:** ~35 GiB for Block-128 FP8 target weights + ~2 GiB for the DFlash-2 assistant drafter.

---

## Step 1: Download Muse-Glimmer-1.5 & DFlash-2 Weights

Install the Hugging Face CLI (`pip install -U huggingface_hub`) on your GB10 host and pull the model + DFlash-2 drafter:

```bash
mkdir -p ~/models

# Option A (Recommended on GB10): Block-128 FP8 decoder + untouched BF16 embeddings/lm_head
hf download hostkimjang/Muse-Glimmer-1.5-30B-Oblique18-FP8 \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-Oblique18-FP8

# Official DFlash-2 5-layer speculative drafter (lossless 3-5x speedup)
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

> **Alternative checkpoints & NVFP4 QAT drafter** (from the [Meta Muse Glimmer 1.5 collection](https://huggingface.co/collections/meta-models/muse-glimmer-15) and [`WP-2026-12`](https://ishti.dev/papers/dflash2-nvfp4-qat/)):
> - Base BF16: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
> - Official NVFP4: [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
> - Official BF16 DFlash-2 Assistant: [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
> - `WP-2026-12` QAT-Distilled `W4A16_NVFP4` Drafter (`1.84 GiB`, Apache-2.0, for reproducing our `WP-2026-12` / `WP-2026-12B` benchmarks on adapted targets): [`porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant`](https://huggingface.co/porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant) (training & NVFP4 STE exporter code: [`ishtihoss/unbound-dflash2-qat`](https://github.com/ishtihoss/unbound-dflash2-qat))

---

## Step 2: Build `mengine` with Blackwell FP8 Kernels & Telemetry

1. Clone the [`satellitedown/mengine`](https://github.com/satellitedown/mengine) inference engine:

   ```bash
   git clone https://github.com/satellitedown/mengine.git ~/mengine
   cd ~/mengine
   ```

2. Apply our custom Apache-2.0 Blackwell FP8 kernels from **[`porkr/gb10-fp8-blackwell-kernels`](https://huggingface.co/porkr/gb10-fp8-blackwell-kernels)** (follow the repo's README to install the precompiled `aarch64` `cu130` wheel or apply the `mengine` kernel patch for 238.7 GB/s W8A16 decode, fused SwiGLU-in-MMA, zero-spill BF16 `lm_head`, and 105 TFLOP/s W8A8 FP8 prefill).

3. **(Optional, recommended for PorkiPi's `9:Math` tab)** Apply our lightweight telemetry patch so `mengine-serve` streams exact `accepted_per_position`, weight byte sizes, KV cache precision, and zero-overhead GPU softmax surprisal (`H`) / Rényi-2 (`H2`) bits in the final SSE `timings` chunk:

   ```bash
   git apply /path/to/porkipi/docs/patches/mengine-telemetry.patch
   ```

4. Build `mengine-serve`:

   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j"$(nproc)" --target mengine-serve
   ```

---

## Step 3: Serve Muse-Glimmer-1.5 on Your GB10

Launch `mengine-serve` bound to localhost or your private LAN interface (never expose an unauthenticated inference port to the public internet!):

```bash
./build/mengine-serve \
  --model ~/models/Muse-Glimmer-1.5-30B-Oblique18-FP8 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv-cache nvfp4 \
  --host 127.0.0.1 \
  --port 8432 \
  --model-id muse-glimmer-1.5
```

> **Accessing from your laptop over LAN?** Either tunnel over SSH (`ssh -N -L 127.0.0.1:8432:127.0.0.1:8432 your-gb10-host`) or place a minimal Bearer-token reverse proxy in front of `mengine-serve` on your LAN/WireGuard interface.

---

## Step 4: Configure `~/.pi/agent/models.json`

Copy [`docs/models.gb10.example.json`](models.gb10.example.json) to `~/.pi/agent/models.json` (or merge the `"gb10"` provider block into your existing file) and replace `<YOUR_GB10_HOST>` and `<YOUR_LOCAL_TOKEN>`:

```bash
mkdir -p ~/.pi/agent
cp docs/models.gb10.example.json ~/.pi/agent/models.json
chmod 600 ~/.pi/agent/models.json
```

If you are connecting via an SSH local port forward (`ssh -N -L 8432:127.0.0.1:8432 ...`), simply set `"baseUrl": "http://127.0.0.1:8432/v1"`.

---

## Step 5: Install & Launch PorkiPi

```bash
git clone https://github.com/ishtihoss/porkipi.git
cd porkipi
npm ci --ignore-scripts
npm run build
node scripts/install-porkipi-release.mjs
```

Launch PorkiPi and select your GB10 model (if not already default):

```bash
porkipi --model gb10/muse-glimmer-1.5
```

### What You Should See Immediately

1. **Subtle auto-dismissing startup toast** at the top of the prompt area:
   ```text
     optimized for Muse-Glimmer-1.5 · 30B FP8 + DFlash-2 · NVFP4 KV · /explain · /system
   ```
   It automatically fades away after ~4.5 seconds (or the instant you send a prompt).
2. Run **`/system`** to inspect the exact fixed system prompt, token count, % of context window, and active tools.
3. Ask a coding question and watch the bottom Matrix HUD light up live:
   - `PREFILL` → `THINK` → `STREAM` → `READY · 34.2 t/s · DFLASH 3.5x · BW 89% · TTFT 185ms · KV 99%`
4. Run **`/explain`** (or `/worklog`) to browse all 9 tabs:
   - **`1:Worklog`** — chronological timestamped feed (`s` toggles Session / Recent / Daily rollups, `e` exports Markdown)
   - **`8:Compact`** — how Zero-Pause KV-Fork Compaction (45% tool-downtime / 55% idle staging → 0.01 ms swap at 70%) works without destroying history
   - **`9:Math`** — Roofline GB/s & arithmetic intensity, exact hybrid KV memory (`2·L·H_kv·d·N·b`), geometric DFlash `α` & slot survival, BPE `chars/tok`, and GPU softmax entropy (`ent`) / Rényi-2 (`H2`).

---

## Tuning Tips for Local 30B Coding Sessions

- **Fast turns vs. deep debugging:** Prefix any single prompt with `@low` or `@med` (e.g., `@low run git status and summarize`) to temporarily lower reasoning effort for that turn only — PorkiPi restores your previous effort (`high` / `xhigh`) automatically afterward.
- **Steer mid-thought:** Press `Option+M` (`Alt+M`) to force-push a queued steering message without losing your place.
- **Protect KV cache hits:** PorkiPi keeps your system prompt and tool schemas strictly constant across turns so `mengine` hits **95–99% KV prefix reuse**.
- **Context hygiene & zero-pause compaction:** Auto-compaction triggers at **70% of the HUD bar** by default (`/porkipi compact 70|off`), silently pre-staging older turns on idle GPU cycles starting at **45% during long `bash` / tool runs** (`gpu compacting while bash runs`) and **55% while idle** so hitting 70% swaps in `0.01 ms`. Oversized bash outputs (`>16k chars`) are trimmed inline while spilling full raw logs to a mode-`0600` temp file so the model can still inspect exact line ranges via `read`.
