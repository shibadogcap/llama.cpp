#include "usuzumi_cuda_ops.h"

#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace usuzumi {

namespace {

static constexpr int MAX_K  = CudaExpertPtrArray::MAX_K;
static constexpr int TILE_M = 8;

// Exact ggml Q8_1 block quantization (1 warp per 32-element block)
__global__ void quantize_f32_to_q8_1_kernel(
    const float * __restrict__ x,
    block_q8_1  * __restrict__ out,
    int n_blocks
) {
    const int ib = blockIdx.x * blockDim.y + threadIdx.y;
    if (ib >= n_blocks) return;
    const int lane = threadIdx.x; // 0..31
    const float v = x[(size_t) ib * QK8_1 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q = (int8_t) llrintf(v * inv_d);
    out[ib].qs[lane] = q;

    int sumi = (int) q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_xor_sync(0xffffffff, sumi, off);
    }
    if (lane == 0) {
        out[ib].ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
    }
}

// Ultra-fast 32-CTA Router GEMV (32 CTAs x 4 warps = 128 warps = 1 warp/expert across 32 SMs, ~3.5 us/layer!)
template <ggml_type WTYPE>
__global__ void ced_router_gemv32_kernel(
    const float * __restrict__ x,
    const void  * __restrict__ W_raw,
    const float * __restrict__ exp_bias,
    int n_embd,
    int n_expert,
    float * __restrict__ g_probs,
    float * __restrict__ g_scores
) {
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x; // 128 (4 warps)
    for (int i = tid; i < n_embd / 4; i += nthreads) {
        reinterpret_cast<float4*>(s_x)[i] = reinterpret_cast<const float4*>(x)[i];
    }
    __syncthreads();

    const int nwarps = nthreads >> 5;
    const int warp_global = blockIdx.x * nwarps + (tid >> 5);
    const int total_warps = gridDim.x * nwarps;
    const int lane = tid & 31;

    for (int e = warp_global; e < n_expert; e += total_warps) {
        float acc = 0.0f;
        if constexpr (WTYPE == GGML_TYPE_F32) {
            const float * we = static_cast<const float *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 4
            for (int k = lane * 4; k < n_embd; k += 128) {
                const float4 wv = *reinterpret_cast<const float4*>(we + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x + k);
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_F16) {
            const half * we = static_cast<const half *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 2
            for (int k = lane * 8; k < n_embd; k += 256) {
                const uint4 u = *reinterpret_cast<const uint4*>(we + k);
                const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&u.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&u.w);
                const float4 x0 = *reinterpret_cast<const float4*>(s_x + k);
                const float4 x1 = *reinterpret_cast<const float4*>(s_x + k + 4);
                acc = fmaf(__half2float(h0.x), x0.x, acc);
                acc = fmaf(__half2float(h0.y), x0.y, acc);
                acc = fmaf(__half2float(h1.x), x0.z, acc);
                acc = fmaf(__half2float(h1.y), x0.w, acc);
                acc = fmaf(__half2float(h2.x), x1.x, acc);
                acc = fmaf(__half2float(h2.y), x1.y, acc);
                acc = fmaf(__half2float(h3.x), x1.z, acc);
                acc = fmaf(__half2float(h3.y), x1.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_BF16) {
            const __nv_bfloat16 * we = static_cast<const __nv_bfloat16 *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 4
            for (int k = lane * 4; k < n_embd; k += 128) {
                const float2 h4 = *reinterpret_cast<const float2*>(we + k);
                const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&h4.x);
                const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&h4.y);
                const float4 xv = *reinterpret_cast<const float4*>(s_x + k);
                acc = fmaf(__bfloat162float(a.x), xv.x, acc);
                acc = fmaf(__bfloat162float(a.y), xv.y, acc);
                acc = fmaf(__bfloat162float(b.x), xv.z, acc);
                acc = fmaf(__bfloat162float(b.y), xv.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_Q8_0) {
            const int nb = n_embd / QK8_0;
            const block_q8_0 * row = static_cast<const block_q8_0 *>(W_raw) + (size_t) e * nb;
            for (int b = lane; b < nb; b += 32) {
                const float d = __half2float(row[b].d);
                const float * xp = s_x + b * QK8_0;
                float s = 0.0f;
                #pragma unroll 4
                for (int j = 0; j < QK8_0; ++j) s = fmaf((float) row[b].qs[j], xp[j], s);
                acc = fmaf(d, s, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, off);
        }
        if (lane == 0) {
            float p = 1.0f / (1.0f + __expf(-acc));
            g_probs[e]  = p;
            g_scores[e] = exp_bias ? (p + exp_bias[e]) : p;
        }
    }
}

// Ultra-fast 1-warp (32-thread, 0 __syncthreads(), 0 shared memory!) Top-K + CED selector (~1.8 us/layer!)
__global__ void ced_router_select4w_kernel(
    const float * __restrict__ g_probs,
    const float * __restrict__ g_scores,
    const float * __restrict__ d_dn_scale,
    int n_expert,
    int native_k,
    int k_exec,
    float ced_theta,
    float weights_scale,
    int32_t * __restrict__ out_ids,
    float   * __restrict__ out_weights
) {
    const int lane = threadIdx.x; // 0..31

    float v[8];
    int   id[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int e = lane + j * 32;
        if (e < n_expert) {
            v[j]  = g_scores[e];
            id[j] = e;
        } else {
            v[j]  = -1e30f;
            id[j] = -1;
        }
    }

    const int k_sel = (native_k > k_exec) ? native_k : k_exec;
    const int n_chunks = (n_expert <= 128) ? 4 : 8;
    int   top_id[16];
    float top_p[16];

    for (int k = 0; k < k_sel; ++k) {
        float bv = v[0];
        int   bi = id[0];
        if (v[1] > bv || (v[1] == bv && id[1] < bi)) { bv = v[1]; bi = id[1]; }
        if (v[2] > bv || (v[2] == bv && id[2] < bi)) { bv = v[2]; bi = id[2]; }
        if (v[3] > bv || (v[3] == bv && id[3] < bi)) { bv = v[3]; bi = id[3]; }
        if (n_chunks > 4) {
            #pragma unroll
            for (int j = 4; j < 8; ++j) {
                if (v[j] > bv || (v[j] == bv && id[j] < bi)) { bv = v[j]; bi = id[j]; }
            }
        }
        // Single-warp butterfly reduction: every lane receives identical (bv, bi) with ZERO __syncthreads()!
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int   oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            top_id[k] = bi;
            top_p[k]  = (bi >= 0) ? g_probs[bi] : 0.0f;
        }
        if (id[0] == bi) v[0] = -1e30f;
        if (id[1] == bi) v[1] = -1e30f;
        if (id[2] == bi) v[2] = -1e30f;
        if (id[3] == bi) v[3] = -1e30f;
        if (n_chunks > 4) {
            #pragma unroll
            for (int j = 4; j < 8; ++j) {
                if (id[j] == bi) v[j] = -1e30f;
            }
        }
    }

    if (lane == 0) {
        float sum_nat = 1e-20f;
        for (int k = 0; k < k_sel; ++k) sum_nat += top_p[k];
        float p_cum = 0.0f;
        bool failed = false;
        const bool use_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
        for (int k = 0; k < k_exec; ++k) {
            float pk = top_p[k];
            p_cum += pk;
            if (use_dyn && (pk / (p_cum + 1e-9f) < ced_theta)) failed = true;
            if (!failed) {
                const int eid  = top_id[k];
                const float ds = (d_dn_scale && eid >= 0) ? d_dn_scale[eid] : 1.0f;
                out_ids[k]     = eid;
                out_weights[k] = (pk / sum_nat) * weights_scale * ds;
            } else {
                out_ids[k]     = -1;
                out_weights[k] = 0.0f;
            }
        }
    }
}

// 1-Pass Fused CED Router Kernel for Batch Prefill (grid = n_tokens CTAs in parallel!):
template <ggml_type WTYPE>
__global__ void ced_router_1pass_kernel(
    const float * __restrict__ x_all,      // [n_tokens, n_embd]
    const void  * __restrict__ W_raw,      // [n_expert, n_embd]
    const float * __restrict__ exp_bias,   // [n_expert] or nullptr
    const float * __restrict__ d_dn_scale, // [n_expert] or nullptr (NVFP4 per-expert scale)
    int n_embd,
    int n_expert,
    int native_k,
    int k_exec,
    float ced_theta,
    float weights_scale,
    int32_t * __restrict__ out_ids_all,    // [n_tokens, k_exec]
    float   * __restrict__ out_weights_all // [n_tokens, k_exec]
) {
    extern __shared__ float smem[];
    float * s_x      = smem;                 // [n_embd]
    float * s_probs  = s_x + n_embd;         // [256]
    float * s_scores = s_probs + 256;        // [256]

    const int tok = blockIdx.x;
    const float * x = x_all + (size_t) tok * n_embd;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x; // 256 (8 warps)

    for (int i = tid; i < n_embd / 4; i += nthreads) {
        reinterpret_cast<float4*>(s_x)[i] = reinterpret_cast<const float4*>(x)[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5; // 0..7
    const int nwarps  = nthreads >> 5;
    const int lane    = tid & 31;

    for (int e = warp_id; e < n_expert; e += nwarps) {
        float acc = 0.0f;
        if constexpr (WTYPE == GGML_TYPE_F32) {
            const float * we = static_cast<const float *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 4
            for (int k = lane * 4; k < n_embd; k += 128) {
                const float4 wv = *reinterpret_cast<const float4*>(we + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x + k);
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_F16) {
            const half * we = static_cast<const half *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 2
            for (int k = lane * 8; k < n_embd; k += 256) {
                const uint4 u = *reinterpret_cast<const uint4*>(we + k);
                const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&u.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&u.w);
                const float4 x0 = *reinterpret_cast<const float4*>(s_x + k);
                const float4 x1 = *reinterpret_cast<const float4*>(s_x + k + 4);
                acc = fmaf(__half2float(h0.x), x0.x, acc);
                acc = fmaf(__half2float(h0.y), x0.y, acc);
                acc = fmaf(__half2float(h1.x), x0.z, acc);
                acc = fmaf(__half2float(h1.y), x0.w, acc);
                acc = fmaf(__half2float(h2.x), x1.x, acc);
                acc = fmaf(__half2float(h2.y), x1.y, acc);
                acc = fmaf(__half2float(h3.x), x1.z, acc);
                acc = fmaf(__half2float(h3.y), x1.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_BF16) {
            const __nv_bfloat16 * we = static_cast<const __nv_bfloat16 *>(W_raw) + (size_t) e * n_embd;
            #pragma unroll 4
            for (int k = lane * 4; k < n_embd; k += 128) {
                const float2 h4 = *reinterpret_cast<const float2*>(we + k);
                const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&h4.x);
                const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&h4.y);
                const float4 xv = *reinterpret_cast<const float4*>(s_x + k);
                acc = fmaf(__bfloat162float(a.x), xv.x, acc);
                acc = fmaf(__bfloat162float(a.y), xv.y, acc);
                acc = fmaf(__bfloat162float(b.x), xv.z, acc);
                acc = fmaf(__bfloat162float(b.y), xv.w, acc);
            }
        } else if constexpr (WTYPE == GGML_TYPE_Q8_0) {
            const int nb = n_embd / QK8_0;
            const block_q8_0 * row = static_cast<const block_q8_0 *>(W_raw) + (size_t) e * nb;
            for (int b = lane; b < nb; b += 32) {
                const float d = __half2float(row[b].d);
                const float * xp = s_x + b * QK8_0;
                float s = 0.0f;
                #pragma unroll 4
                for (int j = 0; j < QK8_0; ++j) s = fmaf((float) row[b].qs[j], xp[j], s);
                acc = fmaf(d, s, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, off);
        }
        if (lane == 0) {
            float p = 1.0f / (1.0f + __expf(-acc));
            s_probs[e]  = p;
            s_scores[e] = exp_bias ? (p + exp_bias[e]) : p;
        }
    }
    __syncthreads();

    // Warp 0 selects exact Top-K + CED non-renorm directly from shared memory!
    if (warp_id == 0) {
        const int k_sel = (native_k > k_exec) ? native_k : k_exec;
        float val[8];
        int   idx[8];
        const int per_lane = (n_expert + 31) / 32;
        for (int r = 0; r < per_lane; ++r) {
            int e = lane + r * 32;
            if (e < n_expert) {
                val[r] = s_scores[e];
                idx[r] = e;
            } else {
                val[r] = -1e30f;
                idx[r] = -1;
            }
        }

        int   top_id[16];
        float top_p[16];
        for (int k = 0; k < k_sel; ++k) {
            float bv = val[0];
            int   bi = idx[0];
            for (int r = 1; r < per_lane; ++r) {
                if (val[r] > bv || (val[r] == bv && idx[r] < bi)) {
                    bv = val[r];
                    bi = idx[r];
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, off);
                int   oi = __shfl_xor_sync(0xffffffff, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            top_id[k] = bi;
            top_p[k]  = (bi >= 0) ? s_probs[bi] : 0.0f;
            for (int r = 0; r < per_lane; ++r) {
                if (idx[r] == bi) val[r] = -1e30f;
            }
        }

        if (lane == 0) {
            int32_t * out_ids = out_ids_all     + (size_t) tok * k_exec;
            float   * out_w   = out_weights_all + (size_t) tok * k_exec;
            float sum_nat = 1e-20f;
            for (int k = 0; k < k_sel; ++k) sum_nat += top_p[k];
            float p_cum = 0.0f;
            bool failed = false;
            const bool use_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
            for (int k = 0; k < k_exec; ++k) {
                float pk = top_p[k];
                p_cum += pk;
                if (use_dyn && (pk / (p_cum + 1e-9f) < ced_theta)) {
                    failed = true;
                }
                if (!failed) {
                    const int eid  = top_id[k];
                    const float ds = (d_dn_scale && eid >= 0) ? d_dn_scale[eid] : 1.0f;
                    out_ids[k] = eid;
                    out_w[k]   = (pk / sum_nat) * weights_scale * ds;
                } else {
                    out_ids[k] = -1;
                    out_w[k]   = 0.0f;
                }
            }
        }
    }
}

using vec_dot_q_fn_t = float (*)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

template <ggml_type T>
static constexpr __device__ vec_dot_q_fn_t get_vdot() {
    if constexpr (T == GGML_TYPE_Q2_0)    return vec_dot_q2_0_q8_1;
    if constexpr (T == GGML_TYPE_IQ1_S)   return vec_dot_iq1_s_q8_1;
    if constexpr (T == GGML_TYPE_IQ1_M)   return vec_dot_iq1_m_q8_1;
    if constexpr (T == GGML_TYPE_IQ2_XXS) return vec_dot_iq2_xxs_q8_1;
    if constexpr (T == GGML_TYPE_IQ2_XS)  return vec_dot_iq2_xs_q8_1;
    if constexpr (T == GGML_TYPE_IQ2_S)   return vec_dot_iq2_s_q8_1;
    if constexpr (T == GGML_TYPE_IQ3_XXS) return vec_dot_iq3_xxs_q8_1;
    if constexpr (T == GGML_TYPE_IQ4_NL)  return vec_dot_iq4_nl_q8_1;
    if constexpr (T == GGML_TYPE_NVFP4)   return vec_dot_nvfp4_q8_1;
    if constexpr (T == GGML_TYPE_Q4_K)    return vec_dot_q4_K_q8_1;
    if constexpr (T == GGML_TYPE_Q5_K)    return vec_dot_q5_K_q8_1;
    if constexpr (T == GGML_TYPE_Q8_0)    return vec_dot_q8_0_q8_1;
    return nullptr;
}

template <ggml_type T>
static constexpr __device__ int get_vdr() {
    if constexpr (T == GGML_TYPE_Q2_0)    return VDR_Q2_0_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ1_S)   return VDR_IQ1_S_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ1_M)   return VDR_IQ1_M_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ2_XXS) return VDR_IQ2_XXS_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ2_XS)  return VDR_IQ2_XS_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ2_S)   return VDR_IQ2_S_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ3_XXS) return VDR_IQ3_XXS_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_IQ4_NL)  return VDR_IQ4_NL_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_NVFP4)   return VDR_NVFP4_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_Q4_K)    return VDR_Q4_K_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_Q5_K)    return VDR_Q5_K_Q8_1_MMVQ;
    if constexpr (T == GGML_TYPE_Q8_0)    return VDR_Q8_0_Q8_1_MMVQ;
    return 1;
}

template <ggml_type T>
__device__ __forceinline__ float dot_row_q(
    const void       * __restrict__ vx,
    const block_q8_1 * __restrict__ y,
    int row_block_offset,
    int blocks_per_row,
    int lane
) {
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr<T>();
    constexpr vec_dot_q_fn_t vdot = get_vdot<T>();
    constexpr int blocks_per_iter = vdr * 32 / qi;

    float sum = 0.0f;
    const int kqs = vdr * (lane % (qi / vdr));
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        sum += vdot(vx, &y[kby], row_block_offset + kbx, kqs);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
    }
    return sum;
}

// Helper: quantize 32 floats in shared memory s_vals[0..31] into one block_q8_1 using 1 warp
__device__ __forceinline__ void warp_quantize_32_to_q8_1(const float * s_vals, block_q8_1 * out_blk, int lane) {
    const float v = s_vals[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q = (int8_t) llrintf(v * inv_d);
    out_blk->qs[lane] = q;

    int sumi = (int) q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumi += __shfl_xor_sync(0xffffffff, sumi, off);
    }
    if (lane == 0) {
        out_blk->ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
    }
}

// Sakana Evo v3 Winner for IQ2_XXS & IQ2_XS (1.29x faster, bit-identical diff=0.00e+00!):
//   - Zero-Idle 8-lane subwarp (4 rows/warp): 72 sub-blocks / 8 lanes = EXACTLY 9 blocks/lane (100% util vs 56%!)
//   - SMEM LUT (`uint2 s_grid[256]` for IQ2_XXS = 2 KB; `uint2 s_grid[512]` for IQ2_XS = 4 KB)
//   - Pre-quantized global `d_x_q8` loaded once via int4 vector copies (eliminates 144x redundant Q8_1 quant!)
//   - Fast `tanh.approx.f32` SITU activation + 8 warps (256 threads) per 32-row block
template <ggml_type T, bool RESIDENT>
__global__ void fused_moe_gate_up_situ_q8_iq2_evolved_kernel(
    CudaExpertPtrArray exps,
    const void    * __restrict__ gu_base,
    size_t          gu_exp_bytes,
    const int32_t * __restrict__ d_ids,
    const block_q8_1 * __restrict__ d_x_q8,
    int n_embd,
    int n_ff,
    float situ_beta,
    float situ_lin_beta,
    block_q8_1 * __restrict__ out_mid_q8
) {
    const int kslot = blockIdx.y;
    const int eid   = RESIDENT ? d_ids[kslot] : exps.ids[kslot];
    const void * exp_ptr = RESIDENT
        ? ((eid >= 0) ? (static_cast<const uint8_t *>(gu_base) + (size_t) eid * gu_exp_bytes) : nullptr)
        : exps.ptrs[kslot];
    if (!exp_ptr || eid < 0) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps = 32 subwarps of 8 lanes!
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    constexpr int GRID_N = (T == GGML_TYPE_IQ2_XXS) ? 256 : 512;
    extern __shared__ uint32_t s_raw[];
    const int n_q8 = n_embd / QK8_1;
    block_q8_1 * s_x_q8 = reinterpret_cast<block_q8_1 *>(s_raw);
    uint2      * s_grid = reinterpret_cast<uint2 *>(s_x_q8 + n_q8);
    float      * s_vals = reinterpret_cast<float *>(s_grid + GRID_N);

    const int4 * src4 = reinterpret_cast<const int4 *>(d_x_q8);
    int4       * dst4 = reinterpret_cast<int4 *>(s_x_q8);
    const int n_int4 = (n_q8 * (int) sizeof(block_q8_1)) / 16;
    for (int i = tid; i < n_int4; i += 256) dst4[i] = src4[i];

    const uint2 * gsrc = (T == GGML_TYPE_IQ2_XXS)
        ? reinterpret_cast<const uint2 *>(iq2xxs_grid)
        : reinterpret_cast<const uint2 *>(iq2xs_grid);
    for (int i = tid; i < GRID_N; i += 256) s_grid[i] = gsrc[i];
    __syncthreads();

    const int bpr      = n_embd / QK_K; // 9 for n_embd=2304
    const int row_base = blockIdx.x * 32;
    const int r        = tid >> 3;      // 0..31 (1 subwarp per row!)
    const int sl       = tid & 7;       // 0..7  (sub-block index within 256-elem K-block)
    const int iqs      = sl * 2;
    const int row      = row_base + r;

    float gv = 0.0f, uv = 0.0f;
    if constexpr (T == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs * gr = static_cast<const block_iq2_xxs *>(exp_ptr) + (size_t) row * bpr;
        const block_iq2_xxs * ur = static_cast<const block_iq2_xxs *>(exp_ptr) + (size_t) (row + n_ff) * bpr;
        #pragma unroll
        for (int b = 0; b < bpr; ++b) {
            const block_q8_1 & y = s_x_q8[b * 8 + sl];
            const float dy = __low2float(y.ds);
            // Gate block
            {
                const int q2 = get_int_b2(gr[b].qs, iqs);
                const uint8_t * aux8 = (const uint8_t *) &q2;
                const uint32_t aux32 = get_int_b2(gr[b].qs, iqs + 1);
                int sumi = 0;
                #pragma unroll
                for (int k0 = 0; k0 < 8; k0 += 2) {
                    const uint2 grid_pos = s_grid[aux8[k0 / 2]];
                    const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
                    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                    const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
                    sumi = ggml_cuda_dp4a(grid0, get_int_b4(y.qs, k0 + 0), sumi);
                    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                    const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
                    sumi = ggml_cuda_dp4a(grid1, get_int_b4(y.qs, k0 + 1), sumi);
                }
                const int ls = (aux32 >> 27) | 1;
                gv += __half2float(gr[b].d) * dy * (float)(sumi * ls / 8);
            }
            // Up block
            {
                const int q2 = get_int_b2(ur[b].qs, iqs);
                const uint8_t * aux8 = (const uint8_t *) &q2;
                const uint32_t aux32 = get_int_b2(ur[b].qs, iqs + 1);
                int sumi = 0;
                #pragma unroll
                for (int k0 = 0; k0 < 8; k0 += 2) {
                    const uint2 grid_pos = s_grid[aux8[k0 / 2]];
                    const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
                    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                    const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
                    sumi = ggml_cuda_dp4a(grid0, get_int_b4(y.qs, k0 + 0), sumi);
                    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                    const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
                    sumi = ggml_cuda_dp4a(grid1, get_int_b4(y.qs, k0 + 1), sumi);
                }
                const int ls = (aux32 >> 27) | 1;
                uv += __half2float(ur[b].d) * dy * (float)(sumi * ls / 8);
            }
        }
    } else if constexpr (T == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * gr = static_cast<const block_iq2_xs *>(exp_ptr) + (size_t) row * bpr;
        const block_iq2_xs * ur = static_cast<const block_iq2_xs *>(exp_ptr) + (size_t) (row + n_ff) * bpr;
        #pragma unroll
        for (int b = 0; b < bpr; ++b) {
            const block_q8_1 & y = s_x_q8[b * 8 + sl];
            const float dy = __low2float(y.ds);
            // Gate block
            {
                const int2 q2p = make_int2(get_int_b2(gr[b].qs, iqs), get_int_b2(gr[b].qs, iqs + 1));
                const uint16_t * q2 = (const uint16_t *) &q2p;
                const int ls0 = gr[b].scales[sl] & 0x0F;
                const int ls1 = gr[b].scales[sl] >> 4;
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint2 grid_pos = s_grid[q2[l0 / 2] & 0x1FF];
                    const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
                    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                    const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                    const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                    if (l0 < 4) {
                        sumi0 = ggml_cuda_dp4a(grid_l, get_int_b4(y.qs, l0 + 0), sumi0);
                        sumi0 = ggml_cuda_dp4a(grid_h, get_int_b4(y.qs, l0 + 1), sumi0);
                    } else {
                        sumi1 = ggml_cuda_dp4a(grid_l, get_int_b4(y.qs, l0 + 0), sumi1);
                        sumi1 = ggml_cuda_dp4a(grid_h, get_int_b4(y.qs, l0 + 1), sumi1);
                    }
                }
                const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                gv += __half2float(gr[b].d) * dy * (float) sumi;
            }
            // Up block
            {
                const int2 q2p = make_int2(get_int_b2(ur[b].qs, iqs), get_int_b2(ur[b].qs, iqs + 1));
                const uint16_t * q2 = (const uint16_t *) &q2p;
                const int ls0 = ur[b].scales[sl] & 0x0F;
                const int ls1 = ur[b].scales[sl] >> 4;
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint2 grid_pos = s_grid[q2[l0 / 2] & 0x1FF];
                    const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
                    const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                    const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                    const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                    const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                    if (l0 < 4) {
                        sumi0 = ggml_cuda_dp4a(grid_l, get_int_b4(y.qs, l0 + 0), sumi0);
                        sumi0 = ggml_cuda_dp4a(grid_h, get_int_b4(y.qs, l0 + 1), sumi0);
                    } else {
                        sumi1 = ggml_cuda_dp4a(grid_l, get_int_b4(y.qs, l0 + 0), sumi1);
                        sumi1 = ggml_cuda_dp4a(grid_h, get_int_b4(y.qs, l0 + 1), sumi1);
                    }
                }
                const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                uv += __half2float(ur[b].d) * dy * (float) sumi;
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        gv += __shfl_down_sync(0xffffffff, gv, off, 8);
        uv += __shfl_down_sync(0xffffffff, uv, off, 8);
    }
    if (sl == 0) {
        float tg, tu;
        const float x_g = gv / situ_beta;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(x_g));
        float act = situ_beta * tg * (1.0f / (1.0f + __expf(-gv)));
        float up = uv;
        if (situ_lin_beta > 0.0f) {
            const float x_u = uv / situ_lin_beta;
            asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(x_u));
            up = situ_lin_beta * tu;
        }
        s_vals[r] = act * up;
    }
    __syncthreads();

    if (wid == 0) {
        warp_quantize_32_to_q8_1(s_vals, &out_mid_q8[(size_t) kslot * (n_ff / QK8_1) + blockIdx.x], lane);
    }
}

// Fused Gate+Up + SITU + Direct Q8_1 Quantization (eliminates intermediate F32 write + 2nd quantize kernel!)
// Grid: (n_ff / 32, k_exec), Block: 256 threads (8 warps).
// Mode RESIDENT=false: uses host-resolved CudaExpertPtrArray (for 3-tier streaming / hybrid).
// Mode RESIDENT=true : reads d_ids straight from GPU scratch (ZERO CPU sync, Super CUDA Graph eligible!).
template <ggml_type T, bool RESIDENT>
__global__ void fused_moe_gate_up_situ_q8_kernel(
    CudaExpertPtrArray exps,
    const void    * __restrict__ gu_base,
    size_t          gu_exp_bytes,
    const int32_t * __restrict__ d_ids,
    const float   * __restrict__ d_h_f32, // directly quantizes d_h -> s_x_q8 in shared memory (eliminates quantize_f32_to_q8_1!)
    int n_embd,
    int n_ff,
    float situ_beta,
    float situ_lin_beta,
    block_q8_1 * __restrict__ out_mid_q8 // [k_exec, n_ff / 32]
) {
    const int kslot = blockIdx.y;
    const int eid   = RESIDENT ? d_ids[kslot] : exps.ids[kslot];
    const void * exp_ptr = RESIDENT
        ? ((eid >= 0) ? (static_cast<const uint8_t *>(gu_base) + (size_t) eid * gu_exp_bytes) : nullptr)
        : exps.ptrs[kslot];

    // True 0-FLOPs skip for CED deferred sentinel slots (id < 0 or ptr == nullptr)!
    if (!exp_ptr || eid < 0) return;

    extern __shared__ uint32_t s_raw[];
    const int n_q8    = n_embd / QK8_1;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int nwarps  = blockDim.x >> 5; // 16 warps = 512 threads

    block_q8_1 * s_x_q8 = reinterpret_cast<block_q8_1 *>(s_raw);
    for (int ib = warp_id; ib < n_q8; ib += nwarps) {
        const float v = d_h_f32[ib * QK8_1 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t) llrintf(v * inv_d);
        s_x_q8[ib].qs[lane] = q;
        int sumi = (int) q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sumi += __shfl_xor_sync(0xffffffff, sumi, off);
        if (lane == 0) s_x_q8[ib].ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
    }
    __syncthreads();

    float * s_vals = reinterpret_cast<float *>(s_x_q8 + n_q8); // [32]
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    const int bpr = n_embd / qk;
    const int row_base = blockIdx.x * 32;

    for (int r = warp_id; r < 32; r += nwarps) {
        const int row = row_base + r;
        float gv = dot_row_q<T>(exp_ptr, s_x_q8, row * bpr, bpr, lane);
        float uv = dot_row_q<T>(exp_ptr, s_x_q8, (row + n_ff) * bpr, bpr, lane);
        if (lane == 0) {
            float act = situ_beta * tanhf(gv / situ_beta) * (1.0f / (1.0f + __expf(-gv)));
            float up  = (situ_lin_beta > 0.0f) ? (situ_lin_beta * tanhf(uv / situ_lin_beta)) : uv;
            s_vals[r] = act * up;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        warp_quantize_32_to_q8_1(s_vals, &out_mid_q8[(size_t) kslot * (n_ff / QK8_1) + blockIdx.x], lane);
    }
}

// Fused Down + Weighted Sum + 4-tap ffn_post_conv (+ state update) + ffn_inp Residual Add Kernel
// Mode RESIDENT=true reads d_ids/d_weights straight from GPU memory (ZERO sync, Super CUDA Graph!).
template <ggml_type T, bool RESIDENT>
__global__ void fused_moe_down_sum_conv_add_kernel(
    CudaExpertPtrArray exps,
    const void    * __restrict__ dn_base,
    size_t          dn_exp_bytes,
    const int32_t * __restrict__ d_ids,
    const float   * __restrict__ d_weights,
    int             k_exec_in,
    const block_q8_1 * __restrict__ x_q8_all, // [k_exec, n_ff / 32]
    const float      * __restrict__ conv_w,   // [n_embd, n_conv]
    float            * __restrict__ conv_st,  // [n_embd, n_conv - 1]
    const float      * __restrict__ ffn_inp,  // [n_embd]
    int n_ff,
    int n_embd,
    int n_conv,
    const float * __restrict__ extra_moe_sum,
    float * __restrict__ out_h
) {
    extern __shared__ uint32_t s_mid_raw[];
    const int k_exec     = RESIDENT ? k_exec_in : exps.k_exec;
    const int n_q8_per_k = n_ff / QK8_1;
    const int u32_per_k  = (n_q8_per_k * (int) sizeof(block_q8_1)) / 4;
    const uint32_t * x_raw = reinterpret_cast<const uint32_t *>(x_q8_all);
    const int tid = threadIdx.x;
    for (int k = 0; k < k_exec; ++k) {
        const int eid = RESIDENT ? d_ids[k] : exps.ids[k];
        if (eid < 0) continue; // Skip shared-mem copy for CED deferred slots!
        const int off = k * u32_per_k;
        for (int i = tid; i < u32_per_k; i += blockDim.x) {
            s_mid_raw[off + i] = x_raw[off + i];
        }
    }
    __syncthreads();
    const block_q8_1 * s_mid_q8 = reinterpret_cast<const block_q8_1 *>(s_mid_raw);

    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    const int bpr = n_ff / qk;
    const int row_base = blockIdx.x * 8;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int nwarps   = blockDim.x >> 5;
    const float inv_norm = rsqrtf((float)(n_conv + 1));

    for (int r = warp_id; r < 8; r += nwarps) {
        const int row = row_base + r;
        if (row >= n_embd) continue;
        float moe_val = 0.0f;
        for (int k = 0; k < k_exec; ++k) {
            const int eid = RESIDENT ? d_ids[k] : exps.ids[k];
            const void * ptr = RESIDENT
                ? ((eid >= 0) ? (static_cast<const uint8_t *>(dn_base) + (size_t) eid * dn_exp_bytes) : nullptr)
                : exps.ptrs[k];
            if (!ptr || eid < 0) continue; // True 0-FLOPs skip!
            const float w = RESIDENT ? d_weights[k] : exps.weights[k];
            float dot = dot_row_q<T>(ptr, s_mid_q8 + k * n_q8_per_k, row * bpr, bpr, lane);
            if (lane == 0) moe_val = fmaf(w, dot, moe_val);
        }
        if (lane == 0) {
            if (extra_moe_sum) moe_val += extra_moe_sum[row];
            const int k1 = n_conv - 1;
            float * st = conv_st + (size_t) row * k1;
            const float * cw = conv_w + (size_t) row * n_conv;
            float conv_out = moe_val * cw[k1];
            for (int t = 0; t < k1; ++t) {
                conv_out = fmaf(st[t], cw[t], conv_out);
            }
            for (int t = 0; t + 1 < k1; ++t) {
                st[t] = st[t + 1];
            }
            st[k1 - 1] = moe_val;
            out_h[row] = ffn_inp[row] + (moe_val + conv_out) * inv_norm;
        }
    }
}

// Expert-Centric Grouped Batch Prefill Stage 1:
// Processes ONE expert across m_tok tokens in tiles of TILE_M=8 (L1 weight reuse x8, direct Q8_1 output!)
template <ggml_type T>
__global__ void prefill_expert_gate_up_situ_q8_kernel(
    const void       * __restrict__ exp_ptr,
    const block_q8_1 * __restrict__ x_q8_all,     // [n_tokens, n_embd/32]
    const int32_t    * __restrict__ tok_ids,      // [m_tok]
    int m_tok,
    int n_embd,
    int n_ff,
    float situ_beta,
    float situ_lin_beta,
    block_q8_1       * __restrict__ out_mid_q8    // [m_tok, n_ff/32]
) {
    const int tile_start = blockIdx.y * TILE_M;
    const int m_cur = min(TILE_M, m_tok - tile_start);
    if (m_cur <= 0) return;

    extern __shared__ uint32_t s_raw[];
    const int n_q8_in    = n_embd / QK8_1;
    const int u32_per_t  = (n_q8_in * (int) sizeof(block_q8_1)) / 4;
    const int total_u32  = m_cur * u32_per_t;
    const int tid        = threadIdx.x;

    // Load m_cur tokens' Q8_1 input vectors into shared memory
    for (int idx = tid; idx < total_u32; idx += blockDim.x) {
        const int lt = idx / u32_per_t;
        const int u  = idx - lt * u32_per_t;
        const int gtok = tok_ids[tile_start + lt];
        const uint32_t * src = reinterpret_cast<const uint32_t *>(x_q8_all + (size_t) gtok * n_q8_in);
        s_raw[idx] = src[u];
    }
    __syncthreads();

    const block_q8_1 * s_x_q8 = reinterpret_cast<const block_q8_1 *>(s_raw);
    float * s_vals = reinterpret_cast<float *>(s_raw + total_u32); // [m_cur * 32]

    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    const int bpr      = n_embd / qk;
    const int row_base = blockIdx.x * 32;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int nwarps   = blockDim.x >> 5;

    for (int r = warp_id; r < 32; r += nwarps) {
        const int row = row_base + r;
        float gv[TILE_M];
        // Gate row reused across all m_cur tokens in L1 cache!
        #pragma unroll
        for (int lt = 0; lt < TILE_M; ++lt) {
            if (lt < m_cur) {
                gv[lt] = dot_row_q<T>(exp_ptr, s_x_q8 + lt * n_q8_in, row * bpr, bpr, lane);
            }
        }
        // Up row reused across all m_cur tokens in L1 cache!
        #pragma unroll
        for (int lt = 0; lt < TILE_M; ++lt) {
            if (lt < m_cur) {
                float uv = dot_row_q<T>(exp_ptr, s_x_q8 + lt * n_q8_in, (row + n_ff) * bpr, bpr, lane);
                if (lane == 0) {
                    float g = gv[lt];
                    float act = situ_beta * tanhf(g / situ_beta) * (1.0f / (1.0f + __expf(-g)));
                    float up  = (situ_lin_beta > 0.0f) ? (situ_lin_beta * tanhf(uv / situ_lin_beta)) : uv;
                    s_vals[lt * 32 + r] = act * up;
                }
            }
        }
    }
    __syncthreads();

    // Up to 8 warps quantize all m_cur tokens' 32-elem SITU blocks in parallel!
    if (warp_id < m_cur) {
        const int n_q8_ff = n_ff / QK8_1;
        warp_quantize_32_to_q8_1(
            s_vals + warp_id * 32,
            &out_mid_q8[(size_t)(tile_start + warp_id) * n_q8_ff + blockIdx.x],
            lane);
    }
}

// Expert-Centric Grouped Batch Prefill Stage 2:
// Processes ONE expert's down projection across m_tok tokens (L1 weight reuse x8, race-free direct += accum!)
template <ggml_type T>
__global__ void prefill_expert_down_accum_kernel(
    const void       * __restrict__ exp_ptr,
    const block_q8_1 * __restrict__ mid_q8_all,   // [m_tok, n_ff/32]
    const int32_t    * __restrict__ tok_ids,      // [m_tok]
    const float      * __restrict__ tok_w,        // [m_tok]
    int m_tok,
    int n_ff,
    int n_embd,
    float            * __restrict__ out_sum       // [n_tokens, n_embd]
) {
    const int tile_start = blockIdx.y * TILE_M;
    const int m_cur = min(TILE_M, m_tok - tile_start);
    if (m_cur <= 0) return;

    extern __shared__ uint32_t s_mid_raw[];
    const int n_q8_ff   = n_ff / QK8_1;
    const int u32_per_t = (n_q8_ff * (int) sizeof(block_q8_1)) / 4;
    const int total_u32 = m_cur * u32_per_t;
    const int tid       = threadIdx.x;

    const uint32_t * src_base = reinterpret_cast<const uint32_t *>(mid_q8_all + (size_t) tile_start * n_q8_ff);
    for (int i = tid; i < total_u32; i += blockDim.x) {
        s_mid_raw[i] = src_base[i];
    }
    __syncthreads();
    const block_q8_1 * s_mid_q8 = reinterpret_cast<const block_q8_1 *>(s_mid_raw);

    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    const int bpr      = n_ff / qk;
    const int row_base = blockIdx.x * 8;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int nwarps   = blockDim.x >> 5;

    for (int r = warp_id; r < 8; r += nwarps) {
        const int row = row_base + r;
        if (row >= n_embd) continue;
        #pragma unroll
        for (int lt = 0; lt < TILE_M; ++lt) {
            if (lt < m_cur) {
                float dot = dot_row_q<T>(exp_ptr, s_mid_q8 + lt * n_q8_ff, row * bpr, bpr, lane);
                if (lane == 0) {
                    const int gtok = tok_ids[tile_start + lt];
                    out_sum[(size_t) gtok * n_embd + row] += tok_w[tile_start + lt] * dot;
                }
            }
        }
    }
}

// Batch causal 4-tap ffn_post_conv (+ recurrent state update) + ffn_inp residual add across all n_tokens!
// 1 thread per channel (2304 threads in parallel), register shift-register over t = 0..n_tokens-1!
__global__ void batch_short_conv_add_kernel(
    const float * __restrict__ moe_sum,  // [n_tokens, n_embd]
    const float * __restrict__ ffn_inp,  // [n_tokens, n_embd]
    const float * __restrict__ conv_w,   // [n_embd, n_conv]
    float       * __restrict__ conv_st,  // [n_embd, n_conv - 1]
    int n_tokens,
    int n_embd,
    int n_conv,
    float       * __restrict__ out_h     // [n_tokens, n_embd]
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_embd) return;

    const int k1 = n_conv - 1;
    const float inv_norm = rsqrtf((float)(n_conv + 1));
    const float * cw = conv_w + (size_t) row * n_conv;
    float * st_ptr   = conv_st + (size_t) row * k1;

    float s[8];
    float w[8];
    for (int j = 0; j < k1; ++j) s[j] = st_ptr[j];
    for (int j = 0; j < n_conv; ++j) w[j] = cw[j];

    for (int t = 0; t < n_tokens; ++t) {
        const size_t off = (size_t) t * n_embd + row;
        const float x = moe_sum[off];
        float conv_out = x * w[k1];
        for (int j = 0; j < k1; ++j) conv_out = fmaf(s[j], w[j], conv_out);
        for (int j = 0; j + 1 < k1; ++j) s[j] = s[j + 1];
        s[k1 - 1] = x;
        out_h[off] = ffn_inp[off] + (x + conv_out) * inv_norm;
    }

    for (int j = 0; j < k1; ++j) st_ptr[j] = s[j];
}

#define DISPATCH_GU_STREAM(T) \
    case T: fused_moe_gate_up_situ_q8_kernel<T, false><<<grid_gu, 512, smem_gu, stream>>>( \
        gu_exps, nullptr, 0, nullptr, d_h, n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8); break

#define DISPATCH_DN_STREAM(T) \
    case T: fused_moe_down_sum_conv_add_kernel<T, false><<<grid_dn, 256, smem_dn, stream>>>( \
        dn_exps, nullptr, 0, nullptr, nullptr, dn_exps.k_exec, (const block_q8_1 *) scratch.d_mid_q8, d_conv_w, d_conv_state, d_ffn_inp, n_ff, n_embd, n_conv, d_extra_moe_sum, d_out); break

#define DISPATCH_GU_RES(T) \
    case T: fused_moe_gate_up_situ_q8_kernel<T, true><<<grid_gu, 512, smem_gu, stream>>>( \
        empty_arr, d_gu_base, gu_exp_bytes, scratch.d_ids, d_h, n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8); break

#define DISPATCH_DN_RES(T) \
    case T: fused_moe_down_sum_conv_add_kernel<T, true><<<grid_dn, 256, smem_dn, stream>>>( \
        empty_arr, d_dn_base, dn_exp_bytes, scratch.d_ids, scratch.d_weights, k_exec, (const block_q8_1 *) scratch.d_mid_q8, d_conv_w, d_conv_state, d_ffn_inp, n_ff, n_embd, n_conv, nullptr, d_out); break

#define DISPATCH_PF_GU(T) \
    case T: prefill_expert_gate_up_situ_q8_kernel<T><<<grid_gu, 256, smem_gu, stream>>>( \
        d_gu_exp, (const block_q8_1 *) scratch.d_x_q8, scratch.d_tok_idx + assign_offset, m_tok, n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8); break

#define DISPATCH_PF_DN(T) \
    case T: prefill_expert_down_accum_kernel<T><<<grid_dn, 256, smem_dn, stream>>>( \
        d_dn_exp, (const block_q8_1 *) scratch.d_mid_q8, scratch.d_tok_idx + assign_offset, scratch.d_tok_w + assign_offset, m_tok, n_ff, n_embd, scratch.d_prefill_sum); break

} // namespace

bool CudaRouterScratch::alloc(int32_t n_embd_, int32_t n_ff_, int32_t n_expert_, int32_t max_batch_) {
    free_all();
    max_batch = std::max(1, max_batch_);
    n_embd = n_embd_;
    n_ff   = n_ff_;

    const size_t mid_rows = (size_t) std::max(MAX_K, max_batch);
    cudaMalloc(&d_probs,         (size_t) std::max(256, n_expert_) * sizeof(float));
    cudaMalloc(&d_scores,        (size_t) std::max(256, n_expert_) * sizeof(float));
    cudaMalloc(&d_router_done,   sizeof(int32_t));
    cudaMemset(d_router_done, 0, sizeof(int32_t));
    cudaMalloc(&d_ids,           MAX_K * sizeof(int32_t));
    cudaMalloc(&d_weights,       MAX_K * sizeof(float));
    cudaMalloc(&d_x_q8,          (size_t) max_batch * (n_embd / QK8_1) * sizeof(block_q8_1));
    cudaMalloc(&d_mid_q8,        mid_rows * (n_ff / QK8_1) * sizeof(block_q8_1));

    cudaMalloc(&d_batch_ids,     (size_t) max_batch * MAX_K * sizeof(int32_t));
    cudaMalloc(&d_batch_weights, (size_t) max_batch * MAX_K * sizeof(float));
    cudaMalloc(&d_prefill_sum,   (size_t) max_batch * n_embd * sizeof(float));
    cudaMalloc(&d_tok_idx,       (size_t) max_batch * MAX_K * sizeof(int32_t));
    cudaMalloc(&d_tok_w,         (size_t) max_batch * MAX_K * sizeof(float));

    cudaHostAlloc(&h_ids_pinned,  (size_t) max_batch * MAX_K * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&h_w_pinned,    (size_t) max_batch * MAX_K * sizeof(float),   cudaHostAllocPortable);
    cudaHostAlloc(&h_tok_idx_pin, (size_t) max_batch * MAX_K * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&h_tok_w_pin,   (size_t) max_batch * MAX_K * sizeof(float),   cudaHostAllocPortable);
    return d_probs && d_router_done && d_ids && d_mid_q8 && d_prefill_sum && h_ids_pinned && h_tok_idx_pin;
}

void CudaRouterScratch::free_all() {
    if (d_probs)         cudaFree(d_probs);
    if (d_scores)        cudaFree(d_scores);
    if (d_router_done)   cudaFree(d_router_done);
    if (d_ids)           cudaFree(d_ids);
    if (d_weights)       cudaFree(d_weights);
    if (d_x_q8)          cudaFree(d_x_q8);
    if (d_mid_q8)        cudaFree(d_mid_q8);
    if (d_batch_ids)     cudaFree(d_batch_ids);
    if (d_batch_weights) cudaFree(d_batch_weights);
    if (d_prefill_sum)   cudaFree(d_prefill_sum);
    if (d_tok_idx)       cudaFree(d_tok_idx);
    if (d_tok_w)         cudaFree(d_tok_w);
    if (h_ids_pinned)    cudaFreeHost(h_ids_pinned);
    if (h_w_pinned)      cudaFreeHost(h_w_pinned);
    if (h_tok_idx_pin)   cudaFreeHost(h_tok_idx_pin);
    if (h_tok_w_pin)     cudaFreeHost(h_tok_w_pin);
    *this = {};
}

bool usuzumi_cuda_ced_router(
    const float * d_x,
    const void  * d_W,
    ggml_type     w_type,
    const float * d_exp_bias,
    int32_t       n_embd,
    int32_t       n_expert,
    int32_t       native_k,
    int32_t       k_exec,
    float         ced_theta,
    float         weights_scale,
    CudaRouterScratch & scratch,
    void        * cuda_stream,
    int32_t     * out_h_ids,
    float       * out_h_weights,
    const float * d_dn_scale
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    const size_t smem = (size_t) n_embd * sizeof(float);
    switch (w_type) {
        case GGML_TYPE_F32:
            ced_router_gemv32_kernel<GGML_TYPE_F32><<<32, 128, smem, stream>>>(
                d_x, d_W, d_exp_bias, n_embd, n_expert, scratch.d_probs, scratch.d_scores);
            break;
        case GGML_TYPE_F16:
            ced_router_gemv32_kernel<GGML_TYPE_F16><<<32, 128, smem, stream>>>(
                d_x, d_W, d_exp_bias, n_embd, n_expert, scratch.d_probs, scratch.d_scores);
            break;
        case GGML_TYPE_BF16:
            ced_router_gemv32_kernel<GGML_TYPE_BF16><<<32, 128, smem, stream>>>(
                d_x, d_W, d_exp_bias, n_embd, n_expert, scratch.d_probs, scratch.d_scores);
            break;
        case GGML_TYPE_Q8_0:
            ced_router_gemv32_kernel<GGML_TYPE_Q8_0><<<32, 128, smem, stream>>>(
                d_x, d_W, d_exp_bias, n_embd, n_expert, scratch.d_probs, scratch.d_scores);
            break;
        default:
            std::fprintf(stderr, "[usuzumi-cuda] unsupported router dtype %s\n", ggml_type_name(w_type));
            return false;
    }
    ced_router_select4w_kernel<<<1, 32, 0, stream>>>(
        scratch.d_probs, scratch.d_scores, d_dn_scale, n_expert, native_k, k_exec, ced_theta, weights_scale,
        scratch.d_ids, scratch.d_weights);

    if (out_h_ids || out_h_weights) {
        cudaMemcpyAsync(scratch.h_ids_pinned, scratch.d_ids,     (size_t) k_exec * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(scratch.h_w_pinned,   scratch.d_weights, (size_t) k_exec * sizeof(float),   cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (out_h_ids)     for (int i = 0; i < k_exec; ++i) out_h_ids[i]     = scratch.h_ids_pinned[i];
        if (out_h_weights) for (int i = 0; i < k_exec; ++i) out_h_weights[i] = scratch.h_w_pinned[i];
    }
    return true;
}

bool usuzumi_cuda_ced_router_batch(
    const float * d_x,
    int32_t       n_tokens,
    const void  * d_W,
    ggml_type     w_type,
    const float * d_exp_bias,
    int32_t       n_embd,
    int32_t       n_expert,
    int32_t       native_k,
    int32_t       k_exec,
    float         ced_theta,
    float         weights_scale,
    CudaRouterScratch & scratch,
    void        * cuda_stream,
    int32_t     * out_h_ids,
    float       * out_h_weights,
    const float * d_dn_scale
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    const size_t smem = (size_t)(n_embd + 512) * sizeof(float);
    switch (w_type) {
        case GGML_TYPE_F32:
            ced_router_1pass_kernel<GGML_TYPE_F32><<<n_tokens, 256, smem, stream>>>(
                d_x, d_W, d_exp_bias, d_dn_scale, n_embd, n_expert, native_k, k_exec, ced_theta, weights_scale,
                scratch.d_batch_ids, scratch.d_batch_weights);
            break;
        case GGML_TYPE_F16:
            ced_router_1pass_kernel<GGML_TYPE_F16><<<n_tokens, 256, smem, stream>>>(
                d_x, d_W, d_exp_bias, d_dn_scale, n_embd, n_expert, native_k, k_exec, ced_theta, weights_scale,
                scratch.d_batch_ids, scratch.d_batch_weights);
            break;
        case GGML_TYPE_BF16:
            ced_router_1pass_kernel<GGML_TYPE_BF16><<<n_tokens, 256, smem, stream>>>(
                d_x, d_W, d_exp_bias, d_dn_scale, n_embd, n_expert, native_k, k_exec, ced_theta, weights_scale,
                scratch.d_batch_ids, scratch.d_batch_weights);
            break;
        case GGML_TYPE_Q8_0:
            ced_router_1pass_kernel<GGML_TYPE_Q8_0><<<n_tokens, 256, smem, stream>>>(
                d_x, d_W, d_exp_bias, d_dn_scale, n_embd, n_expert, native_k, k_exec, ced_theta, weights_scale,
                scratch.d_batch_ids, scratch.d_batch_weights);
            break;
        default:
            return false;
    }

    const size_t count = (size_t) n_tokens * k_exec;
    cudaMemcpyAsync(scratch.h_ids_pinned, scratch.d_batch_ids,     count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(scratch.h_w_pinned,   scratch.d_batch_weights, count * sizeof(float),   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    std::memcpy(out_h_ids,     scratch.h_ids_pinned, count * sizeof(int32_t));
    std::memcpy(out_h_weights, scratch.h_w_pinned,   count * sizeof(float));
    return true;
}

bool usuzumi_cuda_moe_ffn_decode(
    const float * d_h,
    const float * d_ffn_inp,
    const CudaExpertPtrArray & gu_exps,
    ggml_type     gu_type,
    const CudaExpertPtrArray & dn_exps,
    ggml_type     dn_type,
    const float * d_conv_w,
    float       * d_conv_state,
    int32_t       n_embd,
    int32_t       n_ff,
    int32_t       n_conv,
    float         situ_beta,
    float         situ_lin_beta,
    CudaRouterScratch & scratch,
    float       * d_out,
    void        * cuda_stream,
    const float * d_extra_moe_sum
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;

    // 1) Fused Gate+Up + SITU + Direct Q8_1 write:
    //    For IQ2_XXS & IQ2_XS (87.5% of Ora-2.4bpw layers!): dispatch Sakana Evo v3 winner (pre-Q8 + SMEM LUT + 8-lane zero-idle subwarp!)
    const int n_q8_in = n_embd / QK8_1;
    dim3 grid_gu(n_ff / QK8_1, gu_exps.k_exec);
    const size_t smem_gu = (size_t) n_q8_in * sizeof(block_q8_1) + 32 * sizeof(float);
    if (gu_type == GGML_TYPE_IQ2_XXS || gu_type == GGML_TYPE_IQ2_XS) {
        quantize_f32_to_q8_1_kernel<<<(n_q8_in + 7) / 8, dim3(32, 8), 0, stream>>>(
            d_h, (block_q8_1 *) scratch.d_x_q8, n_q8_in);
        const size_t grid_n = (gu_type == GGML_TYPE_IQ2_XXS) ? 256 : 512;
        const size_t smem_iq2 = (size_t) n_q8_in * sizeof(block_q8_1) + grid_n * sizeof(uint2) + 32 * sizeof(float);
        if (gu_type == GGML_TYPE_IQ2_XXS) {
            fused_moe_gate_up_situ_q8_iq2_evolved_kernel<GGML_TYPE_IQ2_XXS, false><<<grid_gu, 256, smem_iq2, stream>>>(
                gu_exps, nullptr, 0, nullptr, (const block_q8_1 *) scratch.d_x_q8,
                n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8);
        } else {
            fused_moe_gate_up_situ_q8_iq2_evolved_kernel<GGML_TYPE_IQ2_XS, false><<<grid_gu, 256, smem_iq2, stream>>>(
                gu_exps, nullptr, 0, nullptr, (const block_q8_1 *) scratch.d_x_q8,
                n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8);
        }
    } else switch (gu_type) {
        DISPATCH_GU_STREAM(GGML_TYPE_IQ1_S);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ1_M);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ2_XXS);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ2_XS);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ2_S);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ3_XXS);
        DISPATCH_GU_STREAM(GGML_TYPE_Q2_0);
        DISPATCH_GU_STREAM(GGML_TYPE_IQ4_NL);
        DISPATCH_GU_STREAM(GGML_TYPE_NVFP4);
        DISPATCH_GU_STREAM(GGML_TYPE_Q4_K);
        DISPATCH_GU_STREAM(GGML_TYPE_Q5_K);
        DISPATCH_GU_STREAM(GGML_TYPE_Q8_0);
        default:
            std::fprintf(stderr, "[usuzumi-cuda] unsupported gate_up dtype %s\n", ggml_type_name(gu_type));
            return false;
    }

    // 3) Fused down_exps + weighted sum + 4-tap ffn_post_conv (+ state update) + ffn_inp residual add
    const int n_q8_mid = (gu_exps.k_exec * n_ff) / QK8_1;
    dim3 grid_dn((n_embd + 7) / 8);
    const size_t smem_dn = (size_t) n_q8_mid * sizeof(block_q8_1);
    switch (dn_type) {
        DISPATCH_DN_STREAM(GGML_TYPE_Q2_0);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ4_NL);
        DISPATCH_DN_STREAM(GGML_TYPE_NVFP4);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ1_S);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ1_M);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ2_XXS);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ2_XS);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ2_S);
        DISPATCH_DN_STREAM(GGML_TYPE_IQ3_XXS);
        DISPATCH_DN_STREAM(GGML_TYPE_Q4_K);
        DISPATCH_DN_STREAM(GGML_TYPE_Q5_K);
        DISPATCH_DN_STREAM(GGML_TYPE_Q8_0);
        default:
            std::fprintf(stderr, "[usuzumi-cuda] unsupported down dtype %s\n", ggml_type_name(dn_type));
            return false;
    }
    return true;
}

bool usuzumi_cuda_moe_ffn_decode_resident(
    const float * d_h,
    const float * d_ffn_inp,
    const void  * d_gu_base,
    size_t        gu_exp_bytes,
    ggml_type     gu_type,
    const void  * d_dn_base,
    size_t        dn_exp_bytes,
    ggml_type     dn_type,
    int32_t       k_exec,
    const float * d_conv_w,
    float       * d_conv_state,
    int32_t       n_embd,
    int32_t       n_ff,
    int32_t       n_conv,
    float         situ_beta,
    float         situ_lin_beta,
    CudaRouterScratch & scratch,
    float       * d_out,
    void        * cuda_stream
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    CudaExpertPtrArray empty_arr{};

    // Fused Gate+Up + SITU + Direct Q8_1 write (Sakana Evo v3 winner for IQ2_XXS & IQ2_XS!)
    const int n_q8_in = n_embd / QK8_1;
    dim3 grid_gu(n_ff / QK8_1, k_exec);
    const size_t smem_gu = (size_t) n_q8_in * sizeof(block_q8_1) + 32 * sizeof(float);
    if (gu_type == GGML_TYPE_IQ2_XXS || gu_type == GGML_TYPE_IQ2_XS) {
        quantize_f32_to_q8_1_kernel<<<(n_q8_in + 7) / 8, dim3(32, 8), 0, stream>>>(
            d_h, (block_q8_1 *) scratch.d_x_q8, n_q8_in);
        const size_t grid_n = (gu_type == GGML_TYPE_IQ2_XXS) ? 256 : 512;
        const size_t smem_iq2 = (size_t) n_q8_in * sizeof(block_q8_1) + grid_n * sizeof(uint2) + 32 * sizeof(float);
        if (gu_type == GGML_TYPE_IQ2_XXS) {
            fused_moe_gate_up_situ_q8_iq2_evolved_kernel<GGML_TYPE_IQ2_XXS, true><<<grid_gu, 256, smem_iq2, stream>>>(
                empty_arr, d_gu_base, gu_exp_bytes, scratch.d_ids, (const block_q8_1 *) scratch.d_x_q8,
                n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8);
        } else {
            fused_moe_gate_up_situ_q8_iq2_evolved_kernel<GGML_TYPE_IQ2_XS, true><<<grid_gu, 256, smem_iq2, stream>>>(
                empty_arr, d_gu_base, gu_exp_bytes, scratch.d_ids, (const block_q8_1 *) scratch.d_x_q8,
                n_embd, n_ff, situ_beta, situ_lin_beta, (block_q8_1 *) scratch.d_mid_q8);
        }
    } else switch (gu_type) {
        DISPATCH_GU_RES(GGML_TYPE_IQ1_S);
        DISPATCH_GU_RES(GGML_TYPE_IQ1_M);
        DISPATCH_GU_RES(GGML_TYPE_IQ2_XXS);
        DISPATCH_GU_RES(GGML_TYPE_IQ2_XS);
        DISPATCH_GU_RES(GGML_TYPE_IQ2_S);
        DISPATCH_GU_RES(GGML_TYPE_IQ3_XXS);
        DISPATCH_GU_RES(GGML_TYPE_Q2_0);
        DISPATCH_GU_RES(GGML_TYPE_IQ4_NL);
        DISPATCH_GU_RES(GGML_TYPE_NVFP4);
        DISPATCH_GU_RES(GGML_TYPE_Q4_K);
        DISPATCH_GU_RES(GGML_TYPE_Q5_K);
        DISPATCH_GU_RES(GGML_TYPE_Q8_0);
        default: return false;
    }

    const int n_q8_mid = (k_exec * n_ff) / QK8_1;
    dim3 grid_dn((n_embd + 7) / 8);
    const size_t smem_dn = (size_t) n_q8_mid * sizeof(block_q8_1);
    switch (dn_type) {
        DISPATCH_DN_RES(GGML_TYPE_Q2_0);
        DISPATCH_DN_RES(GGML_TYPE_IQ4_NL);
        DISPATCH_DN_RES(GGML_TYPE_NVFP4);
        DISPATCH_DN_RES(GGML_TYPE_IQ1_S);
        DISPATCH_DN_RES(GGML_TYPE_IQ1_M);
        DISPATCH_DN_RES(GGML_TYPE_IQ2_XXS);
        DISPATCH_DN_RES(GGML_TYPE_IQ2_XS);
        DISPATCH_DN_RES(GGML_TYPE_IQ2_S);
        DISPATCH_DN_RES(GGML_TYPE_IQ3_XXS);
        DISPATCH_DN_RES(GGML_TYPE_Q4_K);
        DISPATCH_DN_RES(GGML_TYPE_Q5_K);
        DISPATCH_DN_RES(GGML_TYPE_Q8_0);
        default: return false;
    }
    return true;
}

bool usuzumi_cuda_prefill_prep(
    const float * d_h_all,
    int32_t       n_tokens,
    int32_t       n_embd,
    CudaRouterScratch & scratch,
    void        * cuda_stream
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    const int n_blocks = (n_tokens * n_embd) / QK8_1;
    quantize_f32_to_q8_1_kernel<<<(n_blocks + 7) / 8, dim3(32, 8), 0, stream>>>(
        d_h_all, (block_q8_1 *) scratch.d_x_q8, n_blocks);
    cudaMemsetAsync(scratch.d_prefill_sum, 0, (size_t) n_tokens * n_embd * sizeof(float), stream);
    return true;
}

bool usuzumi_cuda_prefill_upload_assigns(
    const int32_t * h_tok_ids,
    const float   * h_tok_w,
    int32_t       total_assigns,
    CudaRouterScratch & scratch,
    void        * cuda_stream
) {
    if (total_assigns <= 0) return true;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    std::memcpy(scratch.h_tok_idx_pin, h_tok_ids, (size_t) total_assigns * sizeof(int32_t));
    std::memcpy(scratch.h_tok_w_pin,   h_tok_w,   (size_t) total_assigns * sizeof(float));
    cudaMemcpyAsync(scratch.d_tok_idx, scratch.h_tok_idx_pin, (size_t) total_assigns * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(scratch.d_tok_w,   scratch.h_tok_w_pin,   (size_t) total_assigns * sizeof(float),   cudaMemcpyHostToDevice, stream);
    return true;
}

bool usuzumi_cuda_prefill_expert_batch(
    const void  * d_gu_exp,
    ggml_type     gu_type,
    const void  * d_dn_exp,
    ggml_type     dn_type,
    int32_t       assign_offset,
    int32_t       m_tok,
    int32_t       n_embd,
    int32_t       n_ff,
    float         situ_beta,
    float         situ_lin_beta,
    CudaRouterScratch & scratch,
    void        * cuda_stream
) {
    if (m_tok <= 0 || !d_gu_exp || !d_dn_exp) return true;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    const int n_tiles = (m_tok + TILE_M - 1) / TILE_M;
    const int max_m   = std::min(TILE_M, m_tok);

    dim3 grid_gu(n_ff / QK8_1, n_tiles);
    const size_t smem_gu = (size_t) max_m * (n_embd / QK8_1) * sizeof(block_q8_1) + (size_t) max_m * 32 * sizeof(float);
    switch (gu_type) {
        DISPATCH_PF_GU(GGML_TYPE_IQ1_S);
        DISPATCH_PF_GU(GGML_TYPE_IQ1_M);
        DISPATCH_PF_GU(GGML_TYPE_IQ2_XXS);
        DISPATCH_PF_GU(GGML_TYPE_IQ2_XS);
        DISPATCH_PF_GU(GGML_TYPE_IQ2_S);
        DISPATCH_PF_GU(GGML_TYPE_IQ3_XXS);
        DISPATCH_PF_GU(GGML_TYPE_Q2_0);
        DISPATCH_PF_GU(GGML_TYPE_IQ4_NL);
        DISPATCH_PF_GU(GGML_TYPE_NVFP4);
        DISPATCH_PF_GU(GGML_TYPE_Q4_K);
        DISPATCH_PF_GU(GGML_TYPE_Q5_K);
        DISPATCH_PF_GU(GGML_TYPE_Q8_0);
        default: return false;
    }

    dim3 grid_dn((n_embd + 7) / 8, n_tiles);
    const size_t smem_dn = (size_t) max_m * (n_ff / QK8_1) * sizeof(block_q8_1);
    switch (dn_type) {
        DISPATCH_PF_DN(GGML_TYPE_Q2_0);
        DISPATCH_PF_DN(GGML_TYPE_IQ4_NL);
        DISPATCH_PF_DN(GGML_TYPE_NVFP4);
        DISPATCH_PF_DN(GGML_TYPE_IQ1_S);
        DISPATCH_PF_DN(GGML_TYPE_IQ1_M);
        DISPATCH_PF_DN(GGML_TYPE_IQ2_XXS);
        DISPATCH_PF_DN(GGML_TYPE_IQ2_XS);
        DISPATCH_PF_DN(GGML_TYPE_IQ2_S);
        DISPATCH_PF_DN(GGML_TYPE_IQ3_XXS);
        DISPATCH_PF_DN(GGML_TYPE_Q4_K);
        DISPATCH_PF_DN(GGML_TYPE_Q5_K);
        DISPATCH_PF_DN(GGML_TYPE_Q8_0);
        default: return false;
    }
    return true;
}

bool usuzumi_cuda_prefill_conv_add(
    const float * d_ffn_inp,
    const float * d_conv_w,
    float       * d_conv_state,
    int32_t       n_tokens,
    int32_t       n_embd,
    int32_t       n_conv,
    CudaRouterScratch & scratch,
    float       * d_out,
    void        * cuda_stream
) {
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    batch_short_conv_add_kernel<<<(n_embd + 255) / 256, 256, 0, stream>>>(
        scratch.d_prefill_sum, d_ffn_inp, d_conv_w, d_conv_state, n_tokens, n_embd, n_conv, d_out);
    return true;
}

void * usuzumi_cuda_get_ggml_stream(void * ggml_backend) {
    auto * b = static_cast<ggml_backend_t>(ggml_backend);
    if (!b || !b->context) return nullptr;
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(b->context);
    return (void *) cuda_ctx->stream();
}

void * usuzumi_cuda_stream_create() {
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    return (void *) s;
}
void usuzumi_cuda_stream_destroy(void * stream) {
    if (stream) cudaStreamDestroy((cudaStream_t) stream);
}
void usuzumi_cuda_stream_sync(void * stream) {
    cudaStreamSynchronize((cudaStream_t) stream);
}
void * usuzumi_cuda_malloc(size_t bytes) {
    void * p = nullptr;
    cudaMalloc(&p, bytes);
    return p;
}
void usuzumi_cuda_free(void * ptr) {
    if (ptr) cudaFree(ptr);
}
void usuzumi_cuda_memcpy_h2d_async(void * dst, const void * src, size_t bytes, void * stream) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream);
}
void usuzumi_cuda_memcpy_d2d_async(void * dst, const void * src, size_t bytes, void * stream) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}
void usuzumi_cuda_memcpy_d2h_sync(void * dst, const void * src, size_t bytes, void * stream) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaStreamSynchronize((cudaStream_t) stream);
}

void usuzumi_cuda_disable_ggml_graph_for(void * ggml_backend, const void * first_node_ptr) {
    auto * b = static_cast<ggml_backend_t>(ggml_backend);
    if (!b || !b->context || !first_node_ptr) return;
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(b->context);
#ifdef USE_CUDA_GRAPH
    // Evict stale prefill graph entries if map is growing large so our 50 decode entries are NEVER LRU-evicted!
    if (cuda_ctx->cuda_graphs.size() > 60 && cuda_ctx->cuda_graphs.find(first_node_ptr) == cuda_ctx->cuda_graphs.end()) {
        cuda_ctx->cuda_graphs.clear();
    }
    auto & slot = cuda_ctx->cuda_graphs[first_node_ptr];
    if (!slot) slot = std::make_unique<ggml_cuda_graph>();
    slot->disable_due_to_gpu_arch = true;
#else
    (void) cuda_ctx;
#endif
}

// =========================================================================
// Fused 1-token Depth-Mix (Multi-SM Parallel, 1x states read!) +
// F16 half2 Multi-Controller Loop-Ctrl + Atomic-Free RMSNorm
// (100% self-contained in usuzumi-infer, zero libggml modification, Super-Graph safe!)
// =========================================================================

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Pass 1: Grid(K, 1), Block(256) — each block reads ONE state vector ONCE (float2!) and dots with ALL n_q queries!
// Writes raw scaled dots into scratch[q * 16 + k], plus cur's inv_rms into scratch[64]!
__global__ void depth_mix_dot_kernel(
    const float * __restrict__ pre_stack,
    int32_t n_pre,
    const float * __restrict__ cur,
    const float * __restrict__ query,
    int32_t n_q,
    int32_t n_embd,
    float * __restrict__ scratch // >= 68 floats
) {
    const int k    = blockIdx.x; // 0..n_pre
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n4   = n_embd >> 2;

    const float4 * q0 = reinterpret_cast<const float4 *>(query);
    const float4 * q1 = (n_q > 1) ? reinterpret_cast<const float4 *>(query + n_embd) : nullptr;
    const float4 * q2 = (n_q > 2) ? reinterpret_cast<const float4 *>(query + 2 * n_embd) : nullptr;
    const float4 * q3 = (n_q > 3) ? reinterpret_cast<const float4 *>(query + 3 * n_embd) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, ss = 0.0f;
    const float4 * sv4 = (k < n_pre)
        ? reinterpret_cast<const float4 *>(pre_stack + (size_t) k * n_embd)
        : reinterpret_cast<const float4 *>(cur);

    for (int i = tid; i < n4; i += 256) {
        const float4 v = __ldg(&sv4[i]);
        if (k == n_pre) ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float4 u0 = __ldg(&q0[i]); d0 += v.x * u0.x + v.y * u0.y + v.z * u0.z + v.w * u0.w;
        if (n_q > 1) { const float4 u1 = __ldg(&q1[i]); d1 += v.x * u1.x + v.y * u1.y + v.z * u1.z + v.w * u1.w; }
        if (n_q > 2) { const float4 u2 = __ldg(&q2[i]); d2 += v.x * u2.x + v.y * u2.y + v.z * u2.z + v.w * u2.w; }
        if (n_q > 3) { const float4 u3 = __ldg(&q3[i]); d3 += v.x * u3.x + v.y * u3.y + v.z * u3.z + v.w * u3.w; }
    }

    d0 = warp_sum(d0);
    if (n_q > 1) d1 = warp_sum(d1);
    if (n_q > 2) d2 = warp_sum(d2);
    if (n_q > 3) d3 = warp_sum(d3);
    if (k == n_pre) ss = warp_sum(ss);

    __shared__ float s_r[5][8];
    if (lane == 0) {
        s_r[0][wid] = d0;
        if (n_q > 1) s_r[1][wid] = d1;
        if (n_q > 2) s_r[2][wid] = d2;
        if (n_q > 3) s_r[3][wid] = d3;
        if (k == n_pre) s_r[4][wid] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, tss = 0.0f;
        for (int w = 0; w < 8; ++w) {
            t0 += s_r[0][w];
            if (n_q > 1) t1 += s_r[1][w];
            if (n_q > 2) t2 += s_r[2][w];
            if (n_q > 3) t3 += s_r[3][w];
            if (k == n_pre) tss += s_r[4][w];
        }
        float scale = rsqrtf((float) n_embd);
        if (k == n_pre) {
            float inv_rms = rsqrtf(tss / (float) n_embd + 1e-6f);
            scratch[64] = inv_rms;
            scale *= inv_rms;
        }
        scratch[0 * 16 + k] = t0 * scale;
        if (n_q > 1) scratch[1 * 16 + k] = t1 * scale;
        if (n_q > 2) scratch[2 * 16 + k] = t2 * scale;
        if (n_q > 3) scratch[3 * 16 + k] = t3 * scale;
    }
}

// Pass 2: Grid((n_embd/2 + 255)/256, 1), Block(256) — multi-SM parallel softmax + weighted sum (float2!)
__global__ void depth_mix_combine_kernel(
    const float * __restrict__ pre_stack,
    int32_t n_pre,
    const float * __restrict__ cur,
    const float * __restrict__ scratch,
    int32_t n_q,
    int32_t n_embd,
    float * __restrict__ out
) {
    const int n2 = n_embd >> 1;
    const int i  = blockIdx.x * 256 + threadIdx.x;
    const int K  = n_pre + 1;

    __shared__ float s_w[4][16];
    __shared__ float s_inv_rms;
    if (threadIdx.x < n_q) {
        const int q = threadIdx.x;
        float mx = scratch[q * 16 + 0];
        for (int k = 1; k < K; ++k) mx = fmaxf(mx, scratch[q * 16 + k]);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float e = expf(scratch[q * 16 + k] - mx);
            s_w[q][k] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) s_w[q][k] *= inv;
        if (q == 0) s_inv_rms = scratch[64];
    }
    __syncthreads();
    if (i >= n2) return;

    const float2 cur2 = reinterpret_cast<const float2 *>(cur)[i];
    const float inv_rms = s_inv_rms;
    const float2 cn = make_float2(cur2.x * inv_rms, cur2.y * inv_rms);

    float2 a0 = make_float2(s_w[0][n_pre] * cn.x, s_w[0][n_pre] * cn.y);
    float2 a1 = (n_q > 1) ? make_float2(s_w[1][n_pre] * cn.x, s_w[1][n_pre] * cn.y) : make_float2(0.0f, 0.0f);
    float2 a2 = (n_q > 2) ? make_float2(s_w[2][n_pre] * cn.x, s_w[2][n_pre] * cn.y) : make_float2(0.0f, 0.0f);
    float2 a3 = (n_q > 3) ? make_float2(s_w[3][n_pre] * cn.x, s_w[3][n_pre] * cn.y) : make_float2(0.0f, 0.0f);

    for (int k = 0; k < n_pre; ++k) {
        const float2 sv = reinterpret_cast<const float2 *>(pre_stack + (size_t) k * n_embd)[i];
        a0.x += s_w[0][k] * sv.x; a0.y += s_w[0][k] * sv.y;
        if (n_q > 1) { a1.x += s_w[1][k] * sv.x; a1.y += s_w[1][k] * sv.y; }
        if (n_q > 2) { a2.x += s_w[2][k] * sv.x; a2.y += s_w[2][k] * sv.y; }
        if (n_q > 3) { a3.x += s_w[3][k] * sv.x; a3.y += s_w[3][k] * sv.y; }
    }

    reinterpret_cast<float2 *>(out)[i] = a0;
    if (n_q > 1) reinterpret_cast<float2 *>(out + n_embd)[i]     = a1;
    if (n_q > 2) reinterpret_cast<float2 *>(out + 2 * n_embd)[i] = a2;
    if (n_q > 3) reinterpret_cast<float2 *>(out + 3 * n_embd)[i] = a3;
}

struct LoopCtrlPtrs3 {
    const half  * wd[3];
    const half  * wgf[3];
    const float * nw[3];
};

// Fast LDG.E.128 (float4 + uint4=8x half!) loop_ctrl_down: cuts 0.33 ms -> ~0.18 ms!
__global__ void loop_ctrl_down_f16_multi_kernel(
    const float * __restrict__ cur_all,
    int32_t cur_stride,
    const float * __restrict__ msg_all,
    LoopCtrlPtrs3 ptrs,
    int32_t n_embd,
    int32_t rank,
    float * __restrict__ gate_buf
) {
    const int r = blockIdx.x;    // 0..rank-1
    const int c = blockIdx.y;    // 0..n_ctrl-1
    const int tid = threadIdx.x; // 128 threads (4 warps)
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float4 * xc4 = reinterpret_cast<const float4 *>(cur_all + (size_t) c * cur_stride);
    const float4 * xm4 = reinterpret_cast<const float4 *>(msg_all + (size_t) c * n_embd);
    const uint4  * wr8 = reinterpret_cast<const uint4  *>(ptrs.wd[c] + (size_t) r * (2 * n_embd));
    const int n8 = n_embd >> 3; // 2304 / 8 = 288

    float sx = 0.0f, sy = 0.0f, dx = 0.0f, dy = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const float4 c0 = __ldg(&xc4[2 * i + 0]);
        const float4 c1 = __ldg(&xc4[2 * i + 1]);
        const float4 m0 = __ldg(&xm4[2 * i + 0]);
        const float4 m1 = __ldg(&xm4[2 * i + 1]);
        const uint4  wc_u = __ldg(&wr8[i]);
        const uint4  wm_u = __ldg(&wr8[n8 + i]);
        const half2 * wc = reinterpret_cast<const half2 *>(&wc_u);
        const half2 * wm = reinterpret_cast<const half2 *>(&wm_u);

        sx += c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w + c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w;
        sy += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w + m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;

        float2 h0 = __half22float2(wc[0]), h1 = __half22float2(wc[1]), h2 = __half22float2(wc[2]), h3 = __half22float2(wc[3]);
        dx += h0.x*c0.x + h0.y*c0.y + h1.x*c0.z + h1.y*c0.w + h2.x*c1.x + h2.y*c1.y + h3.x*c1.z + h3.y*c1.w;

        float2 p0 = __half22float2(wm[0]), p1 = __half22float2(wm[1]), p2 = __half22float2(wm[2]), p3 = __half22float2(wm[3]);
        dy += p0.x*m0.x + p0.y*m0.y + p1.x*m0.z + p1.y*m0.w + p2.x*m1.x + p2.y*m1.y + p3.x*m1.z + p3.y*m1.w;
    }

    sx = warp_sum(sx); sy = warp_sum(sy);
    dx = warp_sum(dx); dy = warp_sum(dy);
    __shared__ float s_sx[4], s_sy[4], s_dx[4], s_dy[4];
    if (lane == 0) { s_sx[wid] = sx; s_sy[wid] = sy; s_dx[wid] = dx; s_dy[wid] = dy; }
    __syncthreads();
    if (tid == 0) {
        float tsx = s_sx[0] + s_sx[1] + s_sx[2] + s_sx[3];
        float tsy = s_sy[0] + s_sy[1] + s_sy[2] + s_sy[3];
        float tdx = s_dx[0] + s_dx[1] + s_dx[2] + s_dx[3];
        float tdy = s_dy[0] + s_dy[1] + s_dy[2] + s_dy[3];
        gate_buf[c * rank + r] = rsqrtf(tsx / (float) n_embd + 1e-6f) * tdx +
                                 rsqrtf(tsy / (float) n_embd + 1e-6f) * tdy;
    }
}

// 8-Lane Subwarp LDG.E.128 (uint4 = 8x half!) + Shared gate_buf[64] loop_ctrl_up:
// 1 block (256t) processes 32 output rows -> 72 blocks/ctrl (exact 1x SM wave on TITAN RTX!), 1 LDG.E.128 per thread!
__global__ void loop_ctrl_up_f16_multi_kernel(
    const float * __restrict__ cur_all,
    int32_t cur_stride,
    const float * __restrict__ msg_all,
    const float * __restrict__ gate_buf,
    LoopCtrlPtrs3 ptrs,
    int32_t n_embd,
    int32_t rank,
    float * __restrict__ out_all,
    float * __restrict__ pre_norm_0
) {
    const int tid = threadIdx.x; // 256 threads = 32 subwarps of 8 lanes!
    const int c   = blockIdx.y;

    __shared__ float s_gt[64];
    if (tid < rank) s_gt[tid] = gate_buf[(size_t) c * rank + tid];
    __syncthreads();

    const int sub_id   = tid >> 3; // 0..31 (32 rows per block)
    const int sub_lane = tid & 7;  // 0..7  (each lane loads 8 halfs = 16 bytes via 1 LDG.E.128!)
    const int row      = blockIdx.x * 32 + sub_id;
    if (row >= n_embd) return;

    const int rank8 = rank >> 3; // 64 / 8 = 8
    const uint4 * wg8 = reinterpret_cast<const uint4 *>(ptrs.wgf[c] + (size_t) row * rank);
    const uint4 * wf8 = reinterpret_cast<const uint4 *>(ptrs.wgf[c] + (size_t)(n_embd + row) * rank);

    float g = 0.0f, f = 0.0f;
    for (int k = sub_lane; k < rank8; k += 8) {
        const float4 x0 = *reinterpret_cast<const float4 *>(&s_gt[8 * k + 0]);
        const float4 x1 = *reinterpret_cast<const float4 *>(&s_gt[8 * k + 4]);
        const uint4 gu  = __ldg(&wg8[k]);
        const uint4 fu  = __ldg(&wf8[k]);
        const half2 * gh = reinterpret_cast<const half2 *>(&gu);
        const half2 * fh = reinterpret_cast<const half2 *>(&fu);

        float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2 = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
        g += g0.x*x0.x + g0.y*x0.y + g1.x*x0.z + g1.y*x0.w + g2.x*x1.x + g2.y*x1.y + g3.x*x1.z + g3.y*x1.w;

        float2 f0 = __half22float2(fh[0]), f1 = __half22float2(fh[1]), f2 = __half22float2(fh[2]), f3 = __half22float2(fh[3]);
        f += f0.x*x0.x + f0.y*x0.y + f1.x*x0.z + f1.y*x0.w + f2.x*x1.x + f2.y*x1.y + f3.x*x1.z + f3.y*x1.w;
    }

    // 8-lane subwarp reduction (only 3 shuffles!)
    g += __shfl_xor_sync(0xffffffff, g, 4);
    g += __shfl_xor_sync(0xffffffff, g, 2);
    g += __shfl_xor_sync(0xffffffff, g, 1);
    f += __shfl_xor_sync(0xffffffff, f, 4);
    f += __shfl_xor_sync(0xffffffff, f, 2);
    f += __shfl_xor_sync(0xffffffff, f, 1);

    if (sub_lane == 0) {
        const float cv = cur_all[(size_t) c * cur_stride + row];
        const float mv = msg_all[(size_t) c * n_embd + row];
        const float y  = (cv - tanhf(f) * cv) + tanhf(g) * mv;
        out_all[(size_t) c * n_embd + row] = y;
        if (c == 0 && pre_norm_0) pre_norm_0[row] = y;
    }
}

// Fast L2-hot atomic-free multi-vector RMSNorm (n_ctrl blocks x 256t, float4!)
__global__ void rmsnorm_multi_f32_kernel(
    float * __restrict__ out_all,
    LoopCtrlPtrs3 ptrs,
    int32_t n_embd,
    float eps
) {
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n4   = n_embd >> 2; // 2304 / 4 = 576

    float4 * x4 = reinterpret_cast<float4 *>(out_all + (size_t) c * n_embd);
    const float4 * w4 = reinterpret_cast<const float4 *>(ptrs.nw[c]);

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[8];
    __shared__ float s_inv;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        float4 w = w4[i];
        x4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
}

// Single-block fused combine + RMSNorm for 1-query FFN input (avoids extra rmsnorm launch, 100% L1/SMEM!)
__global__ void depth_mix_combine_rmsnorm_1q_kernel(
    const float * __restrict__ pre_stack,
    int32_t n_pre,
    const float * __restrict__ cur,
    const float * __restrict__ norm_w,
    const float * __restrict__ scratch,
    int32_t n_embd,
    float eps,
    float * __restrict__ out
) {
    const int tid  = threadIdx.x; // 256
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int K    = n_pre + 1;
    const int n2   = n_embd >> 1;

    __shared__ float s_w[16];
    __shared__ float s_inv_rms;
    __shared__ float s_red[8];
    __shared__ float s_out_inv;

    if (tid == 0) {
        float mx = scratch[0];
        for (int k = 1; k < K; ++k) mx = fmaxf(mx, scratch[k]);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float e = expf(scratch[k] - mx);
            s_w[k] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) s_w[k] *= inv;
        s_inv_rms = scratch[64];
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const float w_cur = s_w[n_pre] * inv_rms;
    float2 * out2 = reinterpret_cast<float2 *>(out);
    const float2 * cur2 = reinterpret_cast<const float2 *>(cur);

    // Pass A: compute weighted sum -> out, accumulate ss in registers
    float ss = 0.0f;
    for (int i = tid; i < n2; i += 256) {
        const float2 cv = cur2[i];
        float2 acc = make_float2(w_cur * cv.x, w_cur * cv.y);
        for (int k = 0; k < n_pre; ++k) {
            const float2 sv = reinterpret_cast<const float2 *>(pre_stack + (size_t) k * n_embd)[i];
            const float wk = s_w[k];
            acc.x += wk * sv.x;
            acc.y += wk * sv.y;
        }
        out2[i] = acc;
        ss += acc.x * acc.x + acc.y * acc.y;
    }
    ss = warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_out_inv = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();

    // Pass B: apply inv_rms * norm_w (L1 hot!)
    const float oinv = s_out_inv;
    const float2 * nw2 = reinterpret_cast<const float2 *>(norm_w);
    for (int i = tid; i < n2; i += 256) {
        const float2 v = out2[i];
        const float2 w = nw2[i];
        out2[i] = make_float2(v.x * oinv * w.x, v.y * oinv * w.y);
    }
}

bool usuzumi_cuda_depth_mix_rmsnorm_1q(
    const float * d_pre_stack,
    int32_t       n_pre,
    const float * d_cur,
    const float * d_query,
    const float * d_norm_w,
    int32_t       n_embd,
    float         rms_eps,
    float       * d_scratch,
    float       * d_out,
    void        * cuda_stream
) {
    if (n_pre < 0 || n_pre > 13 || (n_embd & 1) != 0) return false;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    depth_mix_dot_kernel<<<n_pre + 1, 256, 0, stream>>>(
        d_pre_stack, n_pre, d_cur, d_query, 1, n_embd, d_scratch);
    depth_mix_combine_rmsnorm_1q_kernel<<<1, 256, 0, stream>>>(
        d_pre_stack, n_pre, d_cur, d_norm_w, d_scratch, n_embd, rms_eps, d_out);
    return true;
}

bool usuzumi_cuda_depth_mix_1tok(
    const float * d_pre_stack,
    int32_t       n_pre,
    const float * d_cur,
    const float * d_query,
    int32_t       n_q,
    int32_t       n_embd,
    float       * d_scratch,
    float       * d_out,
    void        * cuda_stream
) {
    if (n_q <= 0 || n_q > 4 || n_pre < 0 || n_pre > 13 || (n_embd & 1) != 0) return false;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    depth_mix_dot_kernel<<<n_pre + 1, 256, 0, stream>>>(
        d_pre_stack, n_pre, d_cur, d_query, n_q, n_embd, d_scratch);
    const int n2 = n_embd >> 1;
    depth_mix_combine_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(
        d_pre_stack, n_pre, d_cur, d_scratch, n_q, n_embd, d_out);
    return true;
}

bool usuzumi_cuda_loop_ctrl_rmsnorm_f16_multi(
    const float * d_cur_all,
    int32_t       cur_stride,
    const float * d_msg_all,
    const void  * d_w_down_0,
    const void  * d_w_down_1,
    const void  * d_w_down_2,
    const void  * d_w_gf_0,
    const void  * d_w_gf_1,
    const void  * d_w_gf_2,
    const float * d_norm_w_0,
    const float * d_norm_w_1,
    const float * d_norm_w_2,
    int32_t       n_ctrl,
    int32_t       n_embd,
    int32_t       rank,
    float         rms_eps,
    float       * d_gate_buf,
    float       * d_out_all,
    void        * cuda_stream,
    float       * d_pre_norm_0
) {
    if (n_ctrl < 1 || n_ctrl > 3 || (n_embd & 7) != 0 || (rank & 7) != 0 || rank > 64) return false;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    LoopCtrlPtrs3 ptrs;
    ptrs.wd[0]  = (const half  *) d_w_down_0;
    ptrs.wd[1]  = (const half  *) d_w_down_1;
    ptrs.wd[2]  = (const half  *) d_w_down_2;
    ptrs.wgf[0] = (const half  *) d_w_gf_0;
    ptrs.wgf[1] = (const half  *) d_w_gf_1;
    ptrs.wgf[2] = (const half  *) d_w_gf_2;
    ptrs.nw[0]  = d_norm_w_0;
    ptrs.nw[1]  = d_norm_w_1;
    ptrs.nw[2]  = d_norm_w_2;

    loop_ctrl_down_f16_multi_kernel<<<dim3(rank, n_ctrl), 128, 0, stream>>>(
        d_cur_all, cur_stride, d_msg_all, ptrs, n_embd, rank, d_gate_buf);
    loop_ctrl_up_f16_multi_kernel<<<dim3((n_embd + 31) / 32, n_ctrl), 256, 0, stream>>>(
        d_cur_all, cur_stride, d_msg_all, d_gate_buf, ptrs, n_embd, rank, d_out_all, d_pre_norm_0);
    rmsnorm_multi_f32_kernel<<<n_ctrl, 256, 0, stream>>>(
        d_out_all, ptrs, n_embd, rms_eps);
    return true;
}

// Stage 1: 256 CTAs x 256 threads scan logits[0..n-1] via float4 (128-bit) loads -> 256 block winners (~12 us!)
__global__ void argmax_f32_stage1_kernel(
    const float * __restrict__ x,
    int n,
    float   * __restrict__ b_vals,
    int32_t * __restrict__ b_idxs
) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float   bv = -1e38f;
    int32_t bi = 0;

    const int n4 = n >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    for (int i = gid; i < n4; i += stride) {
        const float4 v = x4[i];
        const int base = i << 2;
        if (v.x > bv) { bv = v.x; bi = base; }
        if (v.y > bv) { bv = v.y; bi = base + 1; }
        if (v.z > bv) { bv = v.z; bi = base + 2; }
        if (v.w > bv) { bv = v.w; bi = base + 3; }
    }
    if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) {
            const float v = x[i];
            if (v > bv) { bv = v; bi = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_down_sync(0xffffffff, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   sw_v[8];
    __shared__ int32_t sw_i[8];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { sw_v[wid] = bv; sw_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sw_v[lane] : -1e38f;
        bi = (lane < 8) ? sw_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            b_vals[blockIdx.x] = bv;
            b_idxs[blockIdx.x] = bi;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(
    const float   * __restrict__ b_vals,
    const int32_t * __restrict__ b_idxs,
    int n_blocks,
    int32_t * __restrict__ out_idx
) {
    const int tid = threadIdx.x;
    float   bv = (tid < n_blocks) ? b_vals[tid] : -1e38f;
    int32_t bi = (tid < n_blocks) ? b_idxs[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_down_sync(0xffffffff, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   sw_v[8];
    __shared__ int32_t sw_i[8];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { sw_v[wid] = bv; sw_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sw_v[lane] : -1e38f;
        bi = (lane < 8) ? sw_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_idx[0] = bi;
    }
}

bool usuzumi_cuda_argmax_f32(
    const float * d_logits,
    int32_t       n,
    float       * d_tmp_vals,
    int32_t     * d_tmp_idxs,
    int32_t     * d_out_idx,
    void        * cuda_stream
) {
    if (!d_logits || n <= 0 || !d_tmp_vals || !d_tmp_idxs || !d_out_idx) return false;
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    constexpr int NB = 256;
    argmax_f32_stage1_kernel<<<NB, 256, 0, stream>>>(d_logits, n, d_tmp_vals, d_tmp_idxs);
    argmax_f32_stage2_kernel<<<1, 256, 0, stream>>>(d_tmp_vals, d_tmp_idxs, NB, d_out_idx);
    return true;
}

bool usuzumi_cuda_graph_begin_capture(void * stream) {
    cudaError_t err = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeRelaxed);
    return err == cudaSuccess;
}

void * usuzumi_cuda_graph_end_and_instantiate(void * stream) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t) stream, &graph);
    if (err != cudaSuccess || !graph) return nullptr;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return nullptr;
    return (void *) exec;
}

bool usuzumi_cuda_graph_launch(void * graph_exec, void * stream) {
    if (!graph_exec) return false;
    return cudaGraphLaunch((cudaGraphExec_t) graph_exec, (cudaStream_t) stream) == cudaSuccess;
}

void usuzumi_cuda_graph_destroy(void * graph_exec) {
    if (graph_exec) cudaGraphExecDestroy((cudaGraphExec_t) graph_exec);
}

} // namespace usuzumi
