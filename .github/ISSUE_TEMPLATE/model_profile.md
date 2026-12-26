---
name: Model profile request
about: Request or contribute a verified Roofline & KV cache architecture profile for a local model
title: "[model] "
labels: ["model-profile"]
---

### Model Details
- **Model name & HuggingFace link:**
- **Parameter count & quantization:** (e.g., 32B FP8 / NVFP4 / GGUF Q4_K_M)
- **Target hardware:** (e.g., NVIDIA GB10 273 GB/s, RTX 5090 1792 GB/s, Apple M4 Max 546 GB/s)
- **Inference engine:** (`mengine`, `vLLM`, `llama.cpp`, `MLX`, `SGLang`)

### Verified Architecture Geometry (from `config.json`)
- **Full attention layers (`L_full`):**
- **Sliding-window / linear layers (`L_swa` / `L_lin`, window `W`):**
- **Query heads (`H_q`) & KV heads (`H_kv`):**
- **Head dimension (`d`):**
- **Active weight bytes (decoder + optional speculative drafter):**
- **Default KV cache format:** (`NVFP4`, `FP8`, `BF16`)

### Sample `timings` JSON (if engine emits one)
```json
{}
```
