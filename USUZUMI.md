# llama.cpp (`usuzumi-inkling` branch)

Fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (base commit `115deee8e`) with runtime extensions for **Usuzumi-Inkling-2-Mini-A2.5B** and **Inkling-2-Mini**:

- **Asymmetric MoE Top-K & Sandwich Prefill** (`INKLING_MOE_TOPK`, `INKLING_MOE_TOPK_PREFILL`, `INKLING_MOE_TOPK_CORE`) — run `4-3-4 -> K=4` for fast decoding, or switch to `INKLING_MOE_TOPK=8` at runtime for max accuracy without changing the GGUF.
- **CUDA & Vulkan Fused Inkling2 Kernels** — CUDA `short_conv` in-place overlap fix + evolved `depth_mix` + Q8_1 activation cache (`+31%` decode on TITAN RTX); Vulkan fused shaders (`LOOP_CTRL`, `L2_CLIP`, `DEPTH_MIX`, `-30.5%` dispatches on Radeon 880M) + `--cpu-moe` OOM fix.
- **Cross-Platform 8 GB RAM SSD Streaming (`INKLING_SSD_STREAM=1`)** — opt-in startup zero-prefetch (`MADV_RANDOM`), GPU-copied Dense page release, batched parallel OS prefetch (`PrefetchVirtualMemory` / `posix_madvise`), 1-layer-ahead background prefetch, and evicted interior-page release (`MADV_DONTNEED` / `VirtualUnlock`), plus configurable `INKLING_MOE_CACHE_MAX_BATCH`.
- **32K–64K Long-Context QSA v3** (`INKLING_QSA_INDEXER_PATH`, `INKLING_QSA_BUDGET`, `INKLING_QSA_LOCAL`, `INKLING_QSA_SINK`) + Hadamard `q4_0` KV cache.
- **Thinking-Reopen Safety Net** (`LLAMA_REASONING_NO_REOPEN=1`).

## Build

```bash
# CUDA (Linux)
cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-completion llama-bench -j

# Vulkan (Windows / Linux)
cmake -B build -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --config Release --target llama-server llama-completion llama-bench -j

# macOS (Apple Silicon Metal: -DGGML_METAL=ON, Intel CPU: -DGGML_METAL=OFF)
cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-completion llama-bench -j
```
