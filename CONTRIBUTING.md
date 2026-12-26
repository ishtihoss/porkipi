# Contributing to PorkiPi

Thank you for your interest in contributing to **PorkiPi**!

PorkiPi is an open-source fork of [`earendil-works/pi`](https://github.com/earendil-works/pi) focused on making local LLM engineering transparent, fast, and educational — teaching how Prefill, Decode, Roofline memory bandwidth, Hybrid KV caches, speculative decoding, tokenization, and entropy work in real time.

## Great Places to Contribute

1. **New Local Model Profiles (`resolveModelArchSpec` & `detectModelProfile`):**
   - Today PorkiPi is tuned end-to-end for **Muse-Glimmer-1.5 30B FP8 + DFlash-2** on NVIDIA GB10, with adaptive fallback for any OpenAI-compatible model.
   - Adding verified architecture specs (layer split: full vs. SWA vs. linear attention, `H_kv`, `d`, weight sizes, KV precision) for new open-weight models (`Qwen`, `Llama`, `Gemma`, `DeepSeek`, `Mistral`, etc.) is one of the highest-impact contributions!
   - See `packages/coding-agent/src/extensions/porkipi/helpers.ts` and open a PR or use our [Model Profile issue template](.github/ISSUE_TEMPLATE/model_profile.md).
2. **Engine Telemetry Adapters:**
   - Extending `parseProviderTimings` for `vLLM`, `llama.cpp`, `SGLang`, `MLX`, or `Ollama` timing extensions without adding hot-path overhead.
3. **Educational HUD & X-Ray Improvements:**
   - Clearer visualizations, mathematically grounded telemetry, and beginner-friendly explanations in `/explain` and `/system`.
4. **Bug Fixes & Cross-Platform Compatibility:**
   - Linux, macOS, and Windows terminal compatibility fixes.

## Guidelines

- **Understand your changes:** AI assistance is welcome, but you must verify, test, and understand every line you submit.
- **Preserve KV prefix cache stability:** Never dynamically mutate the system prompt per turn (keep system prompt & tool definitions fixed so local inference servers maintain 95–99% KV prefix cache hits).
- **Keep hot paths O(1):** Avoid synchronous disk I/O or heavy allocations inside `render()` or streaming SSE delta handlers.
- **No fabricated numbers:** If a hardware or model constant is unknown (e.g., closed cloud models), omit the metric rather than guessing.
- **Keep stock `pi` coexistence clean:** Never overwrite `~/.pi/agent/settings.json` or stock `pi` binaries.

## Local Development Workflow

```bash
# Install dependencies (no lifecycle scripts required)
npm ci --ignore-scripts

# Build all workspace packages (hydrates model catalog data on first build)
npm run build

# Run PorkiPi & compaction tests
cd packages/coding-agent
npx vitest run test/porkipi.test.ts test/interactive-mode-compaction.test.ts test/compaction.test.ts

# Typecheck and lint PorkiPi files
cd ../..
npx tsc -p packages/coding-agent/tsconfig.build.json --noEmit
npx biome check packages/coding-agent/src/extensions/porkipi packages/coding-agent/test/porkipi.test.ts
```

## Pull Request Checklist

- [ ] Tests added or updated in `packages/coding-agent/test/porkipi.test.ts` (all passing).
- [ ] `npx tsc -p packages/coding-agent/tsconfig.build.json --noEmit` passes cleanly.
- [ ] `npx biome check` passes cleanly on changed files.
- [ ] No personal paths, private IP addresses, or credentials included anywhere in code or test fixtures.
