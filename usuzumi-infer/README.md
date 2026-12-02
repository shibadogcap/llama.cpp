# `usuzumi-infer` — Dedicated Universal Edge0 Engine for Usuzumi / Inkling-2-Mini

Lightweight, standalone C++/CUDA inference engine built directly on **`libggml`** (zero `libllama` dependency, zero `mmap`) specifically engineered for **Usuzumi-Inkling-2-Mini-A2.5B (v1 & v2)** across **all hardware tiers**:

- **NVIDIA GPU (CUDA `sm_75+`)**: Sakana AI-style evolved fused CUDA MoE kernels (1-Warp 32t `ced_router` w/ `uint4 LDG.E.128` F16 GEMV, all 11 GGUF quant types `gate_up + SITU` w/ inline `Q8_1`, `down + weighted_sum + 4-tap short_conv + residual add`, **8-Lane Subwarp `LDG.E.128` F16 `loop_ctrl` + 48L FFN & Post-graph Depth-Mix+RMSNorm fusion + 1-kernel LM-Head `argmax`**, 1-Launch **Super CUDA Graph**) + **Optimal 2-Bucket Aging-LFU 3-Tier Async Streaming** (`VRAM Hot` w/ Prefill Tier-1 bypass & `freq>=2` promotion gate → `Pinned RAM Warm` → `2-Layer Lookahead 4-Worker NVMe pread`).
- **Any CPU (Windows / macOS / Linux / Mobile — x86 AVX2/AVX-512 & arm64 NEON/i8mm)**: Runtime-probed **`120× CPU_REPACK`** (`q4_K_8x8`, 3D `iq4_nl_8x8`, AND custom **`q2_0_8x8` AVX2 / `q2_0_4x4` ARM NEON** repacking 100% of `ffn_down_exps`!) + portable **`CpuFusedMoE`** + **Zero-Copy 2-Tier Streaming** (`Fixed RAM Hot` → `4-Worker NVMe pread/OVERLAPPED`).
- **Vulkan (Windows AMD/Intel iGPU) & Metal (Apple Silicon / Intel UHD)**: Builds cleanly with `-DUSUZUMI_CUDA=OFF` (0 MSVC patches), auto-enables **`--uma`**, **Portable Exact-Type Zero-Copy GPU Tier-1 Cache (`8` exact-type buckets, `0B` pad, `48L` prebuilt `dec_moe_mgs_` micrographs, host constant router cache, async 32B IDs — `+6.4×` streaming decode & `-70%` Host RAM!)**, 2-stage portable Attention fallback (`FLASH_ATTN_EXT` → dense mask → standard `mul_mat+soft_max`), F16 `loop_ctrl` Vulkan fusion (`1,728 → 288` dispatches, `local_size_x=64` 4× CU occupancy), `K=4` register-only `inkling2_short_conv`, and auto `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`.
- **Long Context (`96K / 256K / 1M`)**: Native **Compact-Gather `QSA v3`** (`ggml_get_rows` dense gather to `M <= budget`, beating Dense at 96K by **`+41%`**!) + Pre-Pooled block keys + O(1) incremental H2D masks + Coda-preserving `LLK1` (`24/48L` & `36/48L`) + quantized KV (`Q4_0`/`Q8_0`).
- **Zero-Training Acceleration Suite**: **Agent-Loop LCP Multi-Checkpoint Resume** (`3.66 MiB` `ShortConv` snapshots) and **O(1) Hash-Indexed Zero-Replay N-gram Speculative Decoding (`--spec-ngram`)** (`0 FLOPs` `ShortConv` rollback, verified 100% bit-identical greedy across CPU & CUDA!).
- **OpenAI-Compatible Server (`--serve`)**: Built-in `/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming, `reasoning_content` separation, native Inkling-2-Mini `<|content_invoke_tool_json|>` → `tool_calls` parsing, Base64 vision input, and multi-checkpoint LCP KV reuse.

---

## Verified Benchmarks (`Usuzumi v2`, `CED θ=0.22`, TITAN RTX `672 GB/s` / Xeon 16t AVX2)

### 1. Low-VRAM, Full-VRAM & CPU vs `Strata` / `llama.cpp-inkling`
| Mode | Prefill | Decode | Peak Host RAM | vs Baseline |
|---|---:|---:|---:|---|
| **Full VRAM CUDA + `LLK1 24/48L` (`DenseQ4_K` / `DenseQ5_K`)** | **`3,584 t/s`** (`pp2048`, **0.57s**)<br>**`3,077 t/s`** (`pp512`, **0.17s**) | **`108.38 t/s`** (`DenseQ4_K`, avg **`108.20`**, `9.2 ms/tok`)<br>**`104.49 t/s`** (`DenseQ5_K`)<br>**`157.60 t/s`** (code-edit `--spec-ngram`, `88.5%` accept) | **`703 MiB`** | **`1.51×` Prefill & `1.75×` Decode vs same-BW Strata RX 9070 XT** (`2,376` / `62.0 t/s`); **`2.44×` / `1.44×`** vs `llama-bench` (`1,470` / `75.2 t/s`) |
| **`2 GiB VRAM` Cache (`~3.7 GiB` total) + Prefill Bypass + 2L Prefetch** | **`1,123 t/s`** (`pp2048`, `--batch 2048`)<br>**`688 t/s`** (`pp64`) | **`95.65 t/s` avg / `100.78 t/s` steady** (`Tier1=98.3%`, `evict=77`) | **`1.56 GiB`** | **Breaks `100+ tok/s` in a `2 GiB` VRAM cache! Beats Strata 16 GB full-VRAM (`62.0 t/s`) by `+63%`!** |
| **`1 GiB VRAM` Cache (4 GB GPU sim, `~2.7 GiB` total)** | **`1,077 t/s`** (`pp2048`, `--batch 2048`)<br>**`482 t/s`** (`pp64`) | **`83.29 t/s` avg / `87.00 t/s` steady** | **`2.56 GiB`** | **Beats Strata 16 GB full-VRAM (`62.0 t/s`) in `1 GiB` cache!** (`--hybrid-miss`: `48.8 t/s`, `evict=0`) vs Strata 8 GB (`3.3–5.9 t/s`) |
| **Zero-CUDA CPU-Only 16t Resident (`DenseQ4_K` `120× REPACK`: `96 q4_K_8x8` + `13 iq4_nl_8x8` + `11 q2_0_8x8`)** | **`145.51 t/s`** avg / **`154.43 t/s`** peak (`pp512`, EPYC 16t, `+19.4%` vs `109×`) | **`12.89–13.31 t/s`** (plain EPYC 16t)<br>**`23.80 t/s`** (code-edit `--spec-ngram`, `87.0%` accept, bit-identical!) | **`9.36 GiB`** | **`2.6×` Prefill & `2.6×` Code-Edit** vs `llama-bench -ngl 0`; Intel Mac mini i7-8700B 8t: **`pp512 63.98` (`2.55×`) / `tg32 8.91`**, `2 GiB` streaming **`55.68 / 7.31`** (`Peak 3.7 GiB`) |
| **Zero-CUDA CPU-Only 16t `2 GiB` Fixed RAM (`DenseQ4_K`, `q4_K_8x8`)** | **`38.87 t/s`** (`pp256` w/ `LLK1 24/48L`) | **`6.79 t/s`** (load **`1.82s`**) | **`3.71 GiB`** | **Beats full-RAM `llama-bench -ngl 0` (`6.44 t/s`) in `3.71 GiB` RAM (`7.0×` less RAM, `8.7×` faster load)!** |
| **Long Context + Compact-Gather `QSA v3` + `LLK1 24/48L`** | **`3,093 t/s`** (`pp16k`) / **`2,262 t/s`** (`pp30k`) / **`1,435 t/s`** (`pp96k`) | **`91.19 t/s`** (16K) / **`76.75 t/s`** (30K JA NIAH) / **`79.91 t/s`** (**96K QSA `b=2048`**, **`+41.2%` vs 96K Dense `56.6 t/s`!**) / **`70.54 t/s`** (96K `b=4096`) | **`703–1008 MiB`** | **30K JA NIAH PASS** (`AZURITE-7391-KYOTO`); **96K Compact-Gather QSA beats even 48K Dense (`77.4 t/s`)!** `256K ctx` `Q4_0` KV fits in **`2.34 GiB` VRAM**! |
| **Real Pi CLI (`0.73.1`) E2E (`2 GiB` Streaming + `LLK1` + `QSA` + `--spec-ngram` + `mmproj`)** | **87.5% LCP reuse** (`8,604 / 9,828` tok on Turns 2–4) | 4 turns, 3 `bash` tool calls, **`138/315` spec accept** | **`1.78 GiB`** | **4/4 unittest PASS** (`src/stats.py` bug fixed & verified live in `2.0s` startup!) |
| **Native Multimodal Vision (`mmproj-Inkling-2-Mini-F16.gguf`, `610 MiB`)** | ViT encode **`20.8–21.6 ms`** (320×240 → 48 img tok) | **`100.87 t/s`** (Full VRAM) / `2 GiB` CLI & OpenAI Base64 API PASS | **`703 MiB` / `1.56 GiB`** | Exact JP/EN visual answers; zero `libllama` / zero `libmtmd` |

### 2. CPU-Only Zero-CUDA Portable Build (`-ngl 0`, 16 Threads, `2 GiB` Cache)
| Metric | `llama.cpp-inkling` (`-ngl 0 -t 16`) | **`usuzumi-infer` (`build_nocuda`, `--cpu`)** | Gain |
|---|---:|---:|---|
| **Peak Host RAM (`VmHWM`)** | `25.86 GiB` | **`3.60 GiB` (`3,687 MiB`)** | **`7.18×` less RAM** |
| **Model Load Time** | `15,852 ms` | **`1,474 ms`** | **`10.8×` faster startup** |
| **Decode (`gen`, 55 tok)** | `5.21 t/s` | **`5.81 t/s`** | **`1.12×` faster** (lockless spin SIMD) |

### 3. Evolutionary CUDA Kernel Optimization (`evo/evolve_usuzumi_kernels.py`, `sm_75`)
- **`ced_router`** (19 ggml ops → 2 kernels): `1,165.7 → 446.5 µs / 48L` (`2.61×`, `max_diff = 5.96e-8`)
- **`iq1s_gate_up_situ`** (shared `x_q8` + `SITU` fusion): `1,385.5 µs / 48L` (`max_diff = 3.24e-5`)
- **`q2_0_down_sum_conv`** (`down` + sum + 4-tap `short_conv` + residual add): `806.4 µs / 48L` (`max_diff = 9.54e-7`)
- Full 48-layer fused MoE decode across all 11 GGUF quant types: **`3.37 ms/tok`** (`CED022` faster than fixed `K=3`).

---

## Build (All Platforms)

```bash
# Linux + CUDA (auto-detects CUDA & libggml-cuda)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Portable Zero-CUDA build (Linux CPU / Windows Vulkan+CPU / macOS Metal+CPU)
cmake -B build_portable -DCMAKE_BUILD_TYPE=Release -DUSUZUMI_CUDA=OFF
cmake --build build_portable -j
```

## Quickstart

```bash
# 1) Low-VRAM / 8 GB RAM OpenAI Server (2 GiB VRAM + 1 GiB Pinned RAM, ~1.45 GiB Peak Host RAM)
./build/usuzumi-infer Usuzumi-Inkling-2-Mini-A2.5B-DenseQ5_K.gguf \
  --serve --port 8080 --alias usuzumi-v2-edge0 \
  --vram-cache-mib 2048 --ram-cache-mib 1024 --io-threads 4 --drop-pagecache \
  --k-decode 4 --k-prefill 3 --k-core 3 --ced-native-k 8 --ced-theta 0.22

# 2) CPU-Only 8 GB Laptop OpenAI Server (Zero-Copy 2-Tier RAM+NVMe, ~3.6 GiB Peak Host RAM)
./build_portable/usuzumi-infer Usuzumi-Inkling-2-Mini-A2.5B-DenseQ5_K.gguf \
  --cpu --threads 8 --serve --port 8080 \
  --vram-cache-mib 2048 --drop-pagecache \
  --k-decode 4 --k-prefill 3 --k-core 3 --ced-native-k 8 --ced-theta 0.22
```
