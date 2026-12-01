# llama.cpp (`usuzumi-inkling` branch)

Fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (base commit `115deee8e`) with runtime extensions for **Usuzumi-Inkling-2-Mini-A2.5B (v1 & v2)** and **Inkling-2-Mini**:

### New in Usuzumi v2
- **Coefficient-Preserving Expert Deferral (`CED-MoE`, arXiv:2611.34983) with True 0-FLOPs / 0-SSD-Byte Skip**:
  - `INKLING_CED_NATIVE_K=8`: computes native top-8 normalized routing weights first, then truncates to `INKLING_MOE_TOPK` (or dynamic threshold `INKLING_CED_THETA`) **without renormalization**.
  - `INKLING_CED_THETA=0.22`: dynamic prefix-relative deferral on decode (including batched multi-slot decode where `n_tokens <= ubatch.n_seqs`); protects prefill at fixed `INKLING_MOE_TOPK_PREFILL` (e.g. `K=3`) by default (`INKLING_CED_PREFILL=1` opt-in).
  - Sentinel `id = -1` skips deferred experts completely across **CUDA (`mmid`, `mmvq`, `mmvf`, `mmq`, `mmf`, `mmq-few`, `quantize`, fallback)**, **CPU / Vulkan / Metal**, and **`llama-moe-cache`** (zero SSD reads, zero VRAM uploads, zero cache evictions). Verified 0 errors under `compute-sanitizer --tool memcheck`.
- **Coda-Preserving `24/48L` & `36/48L` LLKV + QSA v3 Long-Context Prefill (`LLK1`)**:
  - `INKLING_LLKV_PATH=usuzumi_v2_llkv24_qsa.bin` (8.36 MiB) or `usuzumi_v2_llkv36_qsa.bin` (5.17 MiB), `INKLING_LLKV_MIN_TOKENS=256`: intermediate prefill chunks (`n_outputs == 0`) execute 1 or 2 depth passes and project remaining passes' rotated KV + raw QSA `k_raw` directly into cache (`1.35x` full-GPU, `1.96x` under 2 GiB MoE cache on 32K Japanese NIAH with 100% PASS), while the final prompt chunk and all decode steps execute exact 48 layers.
  - Inspired by `LLKVApprox` (`alimpfard/qwen3.8-27b-kv-approximation` & Naoki Kishida's `llkvapprox`).

### Carried Over from v1
- **Asymmetric MoE Top-K & Sandwich Prefill** (`INKLING_MOE_TOPK`, `INKLING_MOE_TOPK_PREFILL`, `INKLING_MOE_TOPK_CORE`) — switch gears (`CED022` / `K=3` / `K=4` / `3-3-3->K=2` / `K=8`) at runtime on a single GGUF.
- **CUDA & Vulkan Fused Inkling2 Kernels** — CUDA `short_conv` in-place overlap fix + evolved `depth_mix` + Q8_1 activation cache (`+31%` decode on TITAN RTX); Vulkan fused shaders (`LOOP_CTRL`, `L2_CLIP`, `DEPTH_MIX`, `-30.5%` dispatches on Radeon 880M) + `--cpu-moe` OOM fix.
- **Cross-Platform 8 GB RAM SSD Streaming (`INKLING_SSD_STREAM=1`)** — startup zero-prefetch (`MADV_RANDOM`), GPU-copied Dense page release, batched parallel OS prefetch (`PrefetchVirtualMemory` / `posix_madvise`), 1-layer-ahead background prefetch, evicted interior-page release (`MADV_DONTNEED` / `VirtualUnlock`), and `INKLING_MOE_CACHE_MAX_BATCH`.
- **32K–64K Long-Context QSA v3** (`INKLING_QSA_INDEXER_PATH`, `INKLING_QSA_BUDGET`, `INKLING_QSA_LOCAL`, `INKLING_QSA_SINK`) + Hadamard `q4_0` KV cache.
- **Thinking-Reopen Safety Net** (`LLAMA_REASONING_NO_REOPEN=1`).

## Build

```bash
# CUDA (Linux; add -DGGML_NATIVE=OFF -DGGML_AVX2=ON for portable AVX2 across CPUs)
cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-completion llama-bench -j

# Vulkan (Windows / Linux)
cmake -B build -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --config Release --target llama-server llama-completion llama-bench -j

# macOS (Apple Silicon Metal: -DGGML_METAL=ON, Intel CPU: -DGGML_METAL=OFF)
cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-completion llama-bench -j
```
