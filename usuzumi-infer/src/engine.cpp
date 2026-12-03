#include "engine.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(__AVX2__))
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace usuzumi {

namespace {

static inline int32_t pad_up(int32_t x, int32_t align) {
    return ((x + align - 1) / align) * align;
}
constexpr int32_t KQ_MASK_PAD = 64;

// Convert float to IEEE-754 half via ggml helper
static inline ggml_fp16_t f32_to_f16(float x) {
    return ggml_fp32_to_fp16(x);
}

// Helper: Inkling2 L2 norm clip (with optional per-channel scale)
ggml_tensor * op_clip(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx, cur, scale);
    }
    return ggml_scale(ctx, ggml_l2_norm(ctx, cur, threshold), threshold);
}

// Helper: Inkling2 RMS norm * weight
ggml_tensor * op_rms_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * weight, float eps) {
    cur = ggml_rms_norm(ctx, cur, eps);
    if (weight) {
        cur = ggml_mul(ctx, cur, weight);
    }
    return cur;
}

// Ultra-fast 1-pass L1-resident CPU DepthMix custom op (eliminates 144x RMS_NORM + CONCAT + REPEAT + 288x F32 MUL_MAT + 144x 48MB transpose CONT!)
// dst shape: [n_q, n_embd, n_tokens, 1] F32
// Runtime AVX2+FMA on x86_64 GCC/Clang, compile-time NEON on ARM64, portable scalar fallback everywhere else!
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static float cpu_dot_f32_avx2_impl(const float * a, const float * b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m128 lo = _mm256_castps256_ps128(s0), hi = _mm256_extractf128_ps(s0, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo); lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo); lo = _mm_add_ss(lo, sh);
    float sum = _mm_cvtss_f32(lo);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
static void cpu_depth_mix_f32_avx2_body(
    const float * pre_base, const float * cur_base, const float * q_base, float * dst_base,
    int64_t n_q, int64_t n_embd, int64_t n_pre, int64_t t0, int64_t t1
) {
    const int64_t K = n_pre + 1;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) n_embd);
    float scores[4][32];
    float wts[4][32];
    const float * k_ptrs[32];

    for (int64_t t = t0; t < t1; ++t) {
        const float * cur = cur_base + (size_t) t * n_embd;
        const float ss = cpu_dot_f32_avx2_impl(cur, cur, n_embd);
        const float inv_rms = 1.0f / std::sqrt(ss / (float) n_embd + 1e-6f);

        for (int64_t q = 0; q < n_q; ++q) {
            scores[q][n_pre] = cpu_dot_f32_avx2_impl(cur, q_base + (size_t) q * n_embd, n_embd) * inv_rms * inv_sqrt_d;
        }
        for (int64_t k = 0; k < n_pre; ++k) {
            const float * pk = pre_base + ((size_t) t * n_pre + k) * n_embd;
            k_ptrs[k] = pk;
            for (int64_t q = 0; q < n_q; ++q) {
                scores[q][k] = cpu_dot_f32_avx2_impl(pk, q_base + (size_t) q * n_embd, n_embd) * inv_sqrt_d;
            }
        }
        for (int64_t q = 0; q < n_q; ++q) {
            float mx = scores[q][0];
            for (int64_t k = 1; k < K; ++k) mx = std::max(mx, scores[q][k]);
            float sm = 0.0f;
            for (int64_t k = 0; k < K; ++k) { wts[q][k] = std::exp(scores[q][k] - mx); sm += wts[q][k]; }
            const float inv_sm = 1.0f / sm;
            for (int64_t k = 0; k < K; ++k) wts[q][k] *= inv_sm;
            wts[q][n_pre] *= inv_rms;
        }

        float * out_t = dst_base + (size_t) t * n_embd * n_q;
        if (n_q == 1) {
            int64_t d = 0;
            const __m256 wc = _mm256_set1_ps(wts[0][n_pre]);
            for (; d + 8 <= n_embd; d += 8) {
                __m256 a = _mm256_mul_ps(_mm256_loadu_ps(cur + d), wc);
                for (int64_t k = 0; k < n_pre; ++k) {
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(k_ptrs[k] + d), _mm256_set1_ps(wts[0][k]), a);
                }
                _mm256_storeu_ps(out_t + d, a);
            }
            for (; d < n_embd; ++d) {
                float a = wts[0][n_pre] * cur[d];
                for (int64_t k = 0; k < n_pre; ++k) a += wts[0][k] * k_ptrs[k][d];
                out_t[d] = a;
            }
        } else {
            int64_t d = 0;
            alignas(32) float tmp[4][8];
            for (; d + 8 <= n_embd; d += 8) {
                const __m256 vc = _mm256_loadu_ps(cur + d);
                __m256 a[4];
                for (int64_t q = 0; q < n_q; ++q) a[q] = _mm256_mul_ps(vc, _mm256_set1_ps(wts[q][n_pre]));
                for (int64_t k = 0; k < n_pre; ++k) {
                    const __m256 vk = _mm256_loadu_ps(k_ptrs[k] + d);
                    for (int64_t q = 0; q < n_q; ++q) a[q] = _mm256_fmadd_ps(vk, _mm256_set1_ps(wts[q][k]), a[q]);
                }
                for (int64_t q = 0; q < n_q; ++q) _mm256_store_ps(tmp[q], a[q]);
                for (int j = 0; j < 8; ++j) {
                    float * o = out_t + (d + j) * n_q;
                    for (int64_t q = 0; q < n_q; ++q) o[q] = tmp[q][j];
                }
            }
            for (; d < n_embd; ++d) {
                float * o = out_t + d * n_q;
                for (int64_t q = 0; q < n_q; ++q) {
                    float a = wts[q][n_pre] * cur[d];
                    for (int64_t k = 0; k < n_pre; ++k) a += wts[q][k] * k_ptrs[k][d];
                    o[q] = a;
                }
            }
        }
    }
}
#endif

static inline float cpu_dot_f32_portable(const float * a, const float * b, int64_t n) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    s0 = vaddq_f32(s0, s1);
    float sum = vaddvq_f32(s0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

static void cpu_depth_mix_f32_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const bool has_pre = (dst->src[2] != nullptr);
    const ggml_tensor * pre_t   = has_pre ? dst->src[0] : nullptr;
    const ggml_tensor * cur_t   = has_pre ? dst->src[1] : dst->src[0];
    const ggml_tensor * query_t = has_pre ? dst->src[2] : dst->src[1];

    const int64_t n_q      = dst->ne[0];
    const int64_t n_embd   = dst->ne[1];
    const int64_t n_tokens = dst->ne[2];
    const int64_t n_pre    = pre_t ? pre_t->ne[1] : 0;

    const int64_t t_chunk = (n_tokens + nth - 1) / nth;
    const int64_t t0      = (int64_t) ith * t_chunk;
    const int64_t t1      = std::min<int64_t>(n_tokens, t0 + t_chunk);
    if (t0 >= t1) return;

    const float * q_base   = static_cast<const float *>(query_t->data);
    const float * cur_base = static_cast<const float *>(cur_t->data);
    const float * pre_base = pre_t ? static_cast<const float *>(pre_t->data) : nullptr;
    float       * dst_base = static_cast<float *>(dst->data);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2_fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    if (has_avx2_fma) {
        cpu_depth_mix_f32_avx2_body(pre_base, cur_base, q_base, dst_base, n_q, n_embd, n_pre, t0, t1);
        return;
    }
#endif

    const int64_t K        = n_pre + 1;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) n_embd);
    float scores[4][32];
    float wts[4][32];
    const float * k_ptrs[32];

    for (int64_t t = t0; t < t1; ++t) {
        const float * cur = cur_base + (size_t) t * n_embd;
        const float ss = cpu_dot_f32_portable(cur, cur, n_embd);
        const float inv_rms = 1.0f / std::sqrt(ss / (float) n_embd + 1e-6f);

        for (int64_t q = 0; q < n_q; ++q) {
            scores[q][n_pre] = cpu_dot_f32_portable(cur, q_base + (size_t) q * n_embd, n_embd) * inv_rms * inv_sqrt_d;
        }
        for (int64_t k = 0; k < n_pre; ++k) {
            const float * pk = pre_base + ((size_t) t * n_pre + k) * n_embd;
            k_ptrs[k] = pk;
            for (int64_t q = 0; q < n_q; ++q) {
                scores[q][k] = cpu_dot_f32_portable(pk, q_base + (size_t) q * n_embd, n_embd) * inv_sqrt_d;
            }
        }
        for (int64_t q = 0; q < n_q; ++q) {
            float mx = scores[q][0];
            for (int64_t k = 1; k < K; ++k) mx = std::max(mx, scores[q][k]);
            float sm = 0.0f;
            for (int64_t k = 0; k < K; ++k) { wts[q][k] = std::exp(scores[q][k] - mx); sm += wts[q][k]; }
            const float inv_sm = 1.0f / sm;
            for (int64_t k = 0; k < K; ++k) wts[q][k] *= inv_sm;
            wts[q][n_pre] *= inv_rms;
        }

        float * out_t = dst_base + (size_t) t * n_embd * n_q;
        if (n_q == 1) {
            int64_t d = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t wc = vdupq_n_f32(wts[0][n_pre]);
            for (; d + 4 <= n_embd; d += 4) {
                float32x4_t a = vmulq_f32(vld1q_f32(cur + d), wc);
                for (int64_t k = 0; k < n_pre; ++k) a = vfmaq_f32(a, vld1q_f32(k_ptrs[k] + d), vdupq_n_f32(wts[0][k]));
                vst1q_f32(out_t + d, a);
            }
#endif
            for (; d < n_embd; ++d) {
                float a = wts[0][n_pre] * cur[d];
                for (int64_t k = 0; k < n_pre; ++k) a += wts[0][k] * k_ptrs[k][d];
                out_t[d] = a;
            }
        } else {
            int64_t d = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            alignas(16) float tmp[4][4];
            for (; d + 4 <= n_embd; d += 4) {
                const float32x4_t vc = vld1q_f32(cur + d);
                float32x4_t a[4];
                for (int64_t q = 0; q < n_q; ++q) a[q] = vmulq_f32(vc, vdupq_n_f32(wts[q][n_pre]));
                for (int64_t k = 0; k < n_pre; ++k) {
                    const float32x4_t vk = vld1q_f32(k_ptrs[k] + d);
                    for (int64_t q = 0; q < n_q; ++q) a[q] = vfmaq_f32(a[q], vk, vdupq_n_f32(wts[q][k]));
                }
                for (int64_t q = 0; q < n_q; ++q) vst1q_f32(tmp[q], a[q]);
                for (int j = 0; j < 4; ++j) {
                    float * o = out_t + (d + j) * n_q;
                    for (int64_t q = 0; q < n_q; ++q) o[q] = tmp[q][j];
                }
            }
#endif
            for (; d < n_embd; ++d) {
                float * o = out_t + d * n_q;
                for (int64_t q = 0; q < n_q; ++q) {
                    float a = wts[q][n_pre] * cur[d];
                    for (int64_t k = 0; k < n_pre; ++k) a += wts[q][k] * k_ptrs[k][d];
                    o[q] = a;
                }
            }
        }
    }
}

// Helper: depth-mix stack cache within one graph build (avoids redundant rms_norm & concat)
struct MixCache {
    ggml_context * ctx;
    int64_t n_embd;
    int64_t n_tokens;
    bool use_cpu_fused = false;
    std::map<std::vector<ggml_tensor *>, ggml_tensor *> stacks;

    ggml_tensor * stack(const std::vector<ggml_tensor *> & list) {
        auto it = stacks.find(list);
        if (it != stacks.end()) return it->second;
        ggml_tensor * res = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, list.back(), n_embd, 1, n_tokens), 1e-6f);
        if (list.size() > 1) {
            res = ggml_concat(ctx, res, stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
        }
        return stacks[list] = res;
    }

    ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
        if (use_cpu_fused && query->ne[1] <= 4 && blocks.size() < 31) {
            const int n_tasks = (n_tokens > 1) ? GGML_N_TASKS_MAX : 1;
            if (blocks.empty()) {
                ggml_tensor * args[2] = { cur, query };
                return ggml_custom_4d(ctx, GGML_TYPE_F32, query->ne[1], n_embd, n_tokens, 1,
                                      args, 2, cpu_depth_mix_f32_op, n_tasks, nullptr);
            } else {
                ggml_tensor * pre = stack(blocks);
                ggml_tensor * args[3] = { pre, cur, query };
                return ggml_custom_4d(ctx, GGML_TYPE_F32, query->ne[1], n_embd, n_tokens, 1,
                                      args, 3, cpu_depth_mix_f32_op, n_tasks, nullptr);
            }
        }
        ggml_tensor * states = stack({cur});
        if (!blocks.empty()) {
            states = ggml_concat(ctx, stack(blocks), states, 1);
        }
        ggml_tensor * queries = (n_tokens == 1) ? query
            : ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));
        ggml_tensor * scores = ggml_mul_mat(ctx, states, queries);
        scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt((float) n_embd), 0.0f);
        return ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states))); // [n_queries, n_embd, n_tokens]
    }
};

// Helper: Inkling2 loop controller: (1 - forget)*cur + gain*message
ggml_tensor * op_control(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * msg,
                         const LoopLayerWeights & loop, int ctrl, int64_t n_embd, int64_t n_tokens) {
    ggml_tensor * gate = ggml_concat(ctx,
        ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens),
        ggml_reshape_3d(ctx, msg, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2 * n_embd, n_tokens);
    gate = ggml_mul_mat(ctx, loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain = nullptr;
    ggml_tensor * forget = nullptr;
    if (loop.ctrl_gf[ctrl]) {
        // Packed F16 gain+forget: 1 GEMV + 1 tanh instead of 2+2 (-96 GEMV + -96 tanh + -113 MiB/tok!)
        ggml_tensor * gf = ggml_tanh(ctx, ggml_mul_mat(ctx, loop.ctrl_gf[ctrl], gate));
        gain   = ggml_view_2d(ctx, gf, n_embd, n_tokens, gf->nb[1], 0);
        forget = ggml_view_2d(ctx, gf, n_embd, n_tokens, gf->nb[1], n_embd * gf->nb[0]);
    } else {
        gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, loop.ctrl_gain[ctrl],   gate));
        forget = ggml_tanh(ctx, ggml_mul_mat(ctx, loop.ctrl_forget[ctrl], gate));
    }

    return ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg));
}

// Helper: compute attn_rel + attn_sink_proj via packed F16 w_rel_sink_pack when available (-48 GEMVs/tok!)
inline void op_rel_sink(ggml_context * ctx, const PhysLayerWeights & L, ggml_tensor * inp, int64_t n_tokens,
                        ggml_tensor *& out_rel, ggml_tensor *& out_sink) {
    if (L.w_rel_sink_pack) {
        ggml_tensor * rs = ggml_mul_mat(ctx, L.w_rel_sink_pack, inp);
        ggml_tensor * r_v = ggml_view_2d(ctx, rs, L.rel_sink_n_rel,  n_tokens, rs->nb[1], L.rel_sink_off_rel  * rs->nb[0]);
        ggml_tensor * s_v = ggml_view_2d(ctx, rs, L.rel_sink_n_sink, n_tokens, rs->nb[1], L.rel_sink_off_sink * rs->nb[0]);
        out_rel  = (n_tokens == 1) ? r_v : ggml_cont(ctx, r_v);
        out_sink = (n_tokens == 1) ? s_v : ggml_cont(ctx, s_v);
    } else {
        out_rel  = ggml_mul_mat(ctx, L.attn_rel, inp);
        out_sink = ggml_mul_mat(ctx, L.attn_sink_proj, inp);
    }
}

// Helper: Inkling2 causal short convolution with persistent recurrent state [n_conv-1, n_sconv_channels]
// Note: matches llama.cpp's convolve() node order so CUDA/Vulkan fused inkling2_short_conv triggers!
ggml_tensor * op_convolve(ggml_context * ctx, ggml_cgraph * gf,
                          ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
                          ggml_tensor * state_2d, int64_t ch_offset,
                          int64_t n_conv, int64_t n_tokens,
                          ggml_tensor * hist_2d = nullptr) {
    const int64_t n_ch = cur->ne[0];
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    // past: [n_conv - 1, n_ch, 1] 3D view of state_2d ([n_conv - 1, n_sconv_channels]) — matches fused inkling2_short_conv!
    ggml_tensor * past = ggml_view_3d(ctx, state_2d, n_conv - 1, n_ch, 1,
                                      state_2d->nb[1], state_2d->nb[2], ch_offset * state_2d->nb[1]);

    // x: [n_conv - 1 + n_tokens, n_ch, 1]
    ggml_tensor * x = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, n_ch, n_tokens, 1));
    x = ggml_concat(ctx, past, x, 0);

    // Optional zero-replay speculative snapshot: save full [n_conv-1+n_tokens, n_ch] window to hist_2d!
    if (hist_2d && n_tokens > 1 && (n_conv - 1 + n_tokens) <= hist_2d->ne[0]) {
        ggml_tensor * h_dst = ggml_view_3d(ctx, hist_2d, n_conv - 1 + n_tokens, n_ch, 1,
                                           hist_2d->nb[1], hist_2d->nb[2], ch_offset * hist_2d->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, x, h_dst));
    }

    // Store tail [n_conv - 1, n_ch, 1] into flat cell [ (n_conv-1)*n_ch, 1 ] so ggml-cuda fused inkling2_short_conv triggers!
    ggml_tensor * new_hist = ggml_view_3d(ctx, x, n_conv - 1, n_ch, 1,
                                          x->nb[1], x->nb[2], n_tokens * x->nb[0]);
    ggml_tensor * dst_cell = ggml_view_2d(ctx, state_2d, (n_conv - 1) * n_ch, 1,
                                          state_2d->nb[1] * state_2d->ne[1],
                                          ch_offset * (n_conv - 1) * ggml_element_size(state_2d));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, new_hist, dst_cell));

    ggml_tensor * out = ggml_ssm_conv(ctx, x, weight); // [n_ch, n_tokens, 1]
    out = ggml_reshape_2d(ctx, out, n_ch, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0] / n_conv;
        dynamic = ggml_reshape_3d(ctx, dynamic, n_conv, n_heads, n_tokens);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap = ggml_view_3d(ctx, dynamic, 1, n_heads, n_tokens,
                                             dynamic->nb[1], dynamic->nb[2], lag * dynamic->nb[0]);
            ggml_tensor * win = ggml_view_3d(ctx, x, n_tokens, n_ch, 1,
                                             x->nb[1], x->nb[2], (n_conv - 1 - lag) * x->nb[0]);
            win = ggml_cont(ctx, ggml_transpose(ctx, win)); // [n_ch, n_tokens]
            win = ggml_reshape_3d(ctx, win, n_ch / n_heads, n_heads, n_tokens);
            ggml_tensor * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), n_ch, n_tokens);
            out = ggml_add(ctx, out, term);
        }
    }

    out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / std::sqrt((float)((dynamic ? 2 : 1) * n_conv + 1)));
    ggml_build_forward_expand(gf, out);
    return out;
}

// Universal FlashAttention with 2-stage portable fallback:
//   1) Indexed-bias FLASH_ATTN_EXT (CUDA / Vulkan / CPU / Apple Silicon Metal)
//   2) Dense-mask FLASH_ATTN_EXT (backends supporting FA without indexed bias)
//   3) Standard KQ = mul_mat(K,Q) -> soft_max_ext(mask, sinks) -> mul_mat(V^T, P)
//      (for Intel UHD Metal / older GPUs without simdgroup_mm FLASH_ATTN_EXT!)
ggml_tensor * op_flash_or_std_attn(ggml_context * ctx, ggml_backend_t backend,
                                   ggml_tensor * Q_fa, ggml_tensor * K_fa, ggml_tensor * V_fa,
                                   ggml_tensor * kq_mask, ggml_tensor * table, ggml_tensor * rel_idx,
                                   ggml_tensor * zero_s, int64_t head_dim, int64_t n_head, int64_t n_tokens,
                                   int32_t n_kv_max = 0) {
    const float scale = 1.0f / std::sqrt((float) head_dim);
    ggml_tensor * attn = ggml_flash_attn_ext(ctx, Q_fa, K_fa, V_fa, kq_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(attn, zero_s);
    ggml_flash_attn_ext_set_n_kv_max(attn, n_kv_max);
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    ggml_flash_attn_ext_add_indexed_bias(attn, table, rel_idx);

    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    if (dev && !ggml_backend_dev_supports_op(dev, attn)) {
        // Stage 2: materialize dense relative-bias + mask tensor [n_kv, n_tokens, n_head, 1]
        ggml_tensor * t_perm = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));
        ggml_tensor * bias   = ggml_get_rows(ctx, t_perm, rel_idx);
        bias = ggml_reshape_4d(ctx, bias, n_head, rel_idx->ne[0], n_tokens, 1);
        bias = ggml_cont(ctx, ggml_permute(ctx, bias, 2, 0, 1, 3));
        ggml_tensor * dm = ggml_cast(ctx, ggml_add(ctx, bias, ggml_cast(ctx, kq_mask, GGML_TYPE_F32)), GGML_TYPE_F16);
        ggml_flash_attn_ext_add_indexed_bias(attn, nullptr, nullptr);
        attn->src[3] = dm;

        if (!ggml_backend_dev_supports_op(dev, attn)) {
            // Stage 3: standard Attention (works on Intel UHD 630 Metal & every GGML backend!)
            // Note: ggml-metal rejects CONT on quantized tensors (Q8_0->Q8_0), so dequantize V_fa via
            // CPY (Q8_0->F32, fully strided & supported on all backends) before transpose+cont!
            ggml_tensor * kq = ggml_mul_mat(ctx, K_fa, Q_fa); // [n_kv, n_tokens, n_head, 1]
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, dm, scale, 0.0f);
            ggml_soft_max_add_sinks(kq, zero_s);
            ggml_tensor * V_f32 = V_fa;
            if (V_fa->type != GGML_TYPE_F32) {
                ggml_tensor * v_dst = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, V_fa->ne[0], V_fa->ne[1], V_fa->ne[2], V_fa->ne[3]);
                V_f32 = ggml_cpy(ctx, V_fa, v_dst);
            }
            ggml_tensor * V_t = ggml_cont(ctx, ggml_transpose(ctx, V_f32)); // [n_kv, head_dim, n_head_kv, 1]
            ggml_tensor * kqv = ggml_mul_mat(ctx, V_t, kq); // [head_dim, n_tokens, n_head, 1]
            attn = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)); // [head_dim, n_head, n_tokens, 1]
        }
    }
    return attn;
}

} // namespace

InklingEngine::~InklingEngine() {
    decode_graph_.free_graph();
    prefill_graph_.free_graph();
    free_layered_decode_graphs();
    cpu_moe_.shutdown();
#ifdef USUZUMI_USE_CUDA
    if (super_cuda_graph_) {
        usuzumi_cuda_graph_destroy(super_cuda_graph_);
        super_cuda_graph_ = nullptr;
    }
    cuda_scratch_.free_all();
    if (d_hybrid_buf_) {
        usuzumi_cuda_free(d_hybrid_buf_);
        d_hybrid_buf_ = nullptr;
    }
    if (cuda_stream_ && cuda_stream_owned_) {
        usuzumi_cuda_stream_destroy(cuda_stream_);
    }
    cuda_stream_ = nullptr;
    cuda_stream_owned_ = false;
#endif
    if (alloc_layer_) {
        ggml_gallocr_free(alloc_layer_);
        alloc_layer_ = nullptr;
    }
    if (gpu_stage_gu_buf_) { ggml_backend_buffer_free(gpu_stage_gu_buf_); gpu_stage_gu_buf_ = nullptr; }
    if (gpu_stage_dn_buf_) { ggml_backend_buffer_free(gpu_stage_dn_buf_); gpu_stage_dn_buf_ = nullptr; }
    if (llkv_buf_)  { ggml_backend_buffer_free(llkv_buf_); llkv_buf_ = nullptr; }
    if (llkv_ctx_)  { ggml_free(llkv_ctx_); llkv_ctx_ = nullptr; }
    if (qsa_buf_)   { ggml_backend_buffer_free(qsa_buf_); qsa_buf_ = nullptr; }
    if (qsa_ctx_)   { ggml_free(qsa_ctx_); qsa_ctx_ = nullptr; }
    if (qsa_k_buf_) { ggml_backend_buffer_free(qsa_k_buf_); qsa_k_buf_ = nullptr; }
    if (qsa_k_ctx_) { ggml_free(qsa_k_ctx_); qsa_k_ctx_ = nullptr; }
    if (act_buf_) {
        ggml_backend_buffer_free(act_buf_);
        act_buf_ = nullptr;
    }
    if (act_ctx_) {
        ggml_free(act_ctx_);
        act_ctx_ = nullptr;
    }
    if (alloc_decode_) {
        ggml_gallocr_free(alloc_decode_);
        alloc_decode_ = nullptr;
    }
    if (alloc_prefill_) {
        ggml_gallocr_free(alloc_prefill_);
        alloc_prefill_ = nullptr;
    }
    if (state_buf_) {
        ggml_backend_buffer_free(state_buf_);
        state_buf_ = nullptr;
    }
    if (state_ctx_) {
        ggml_free(state_ctx_);
        state_ctx_ = nullptr;
    }
    if (backend_main_ && backend_main_ != backend_cpu_) {
        ggml_backend_free(backend_main_);
    }
    if (backend_cpu_) {
        ggml_backend_free(backend_cpu_);
    }
}

double InklingEngine::get_peak_rss_mib() {
    return portable_peak_rss_mib();
}

double InklingEngine::get_curr_rss_mib() {
    return portable_curr_rss_mib();
}

bool InklingEngine::init(const std::string & model_path, const EngineConfig & cfg) {
    cfg_ = cfg;
    ggml_backend_load_all();

    // On AMD RDNA3/3.5 Vulkan iGPUs (Radeon 780M/880M/Strix Halo), graphics queue boosts decode +6% (llama.cpp#28843)
#ifdef _WIN32
    if (!std::getenv("GGML_VK_ALLOW_GRAPHICS_QUEUE")) _putenv_s("GGML_VK_ALLOW_GRAPHICS_QUEUE", "1");
#else
    setenv("GGML_VK_ALLOW_GRAPHICS_QUEUE", "1", 0);
#endif
    backend_cpu_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu_) {
        std::fprintf(stderr, "usuzumi-infer: failed to initialize CPU backend\n");
        return false;
    }
    ggml_backend_cpu_set_n_threads(backend_cpu_, cfg_.n_threads);

    if (cfg_.use_gpu) {
        size_t n_dev = ggml_backend_dev_count();
        int gpu_seen = 0;
        ggml_backend_dev_t chosen = nullptr;
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            auto dtype = ggml_backend_dev_type(dev);
            if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (gpu_seen == cfg_.gpu_device) {
                    chosen = dev;
                    break;
                }
                ++gpu_seen;
            }
        }
        if (chosen) {
#ifndef USUZUMI_USE_CUDA
            // If a portable non-CUDA build runs against libggml-cuda with GPU Tier-1 streaming,
            // disable ggml-cuda's inner graph capture BEFORE backend_dev_init() so dynamic dev_moe_ids_ are never frozen.
            if (cfg_.vram_cache_mib > 0) {
#ifdef _WIN32
                if (!std::getenv("GGML_CUDA_DISABLE_GRAPHS")) _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
                setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
            }
#endif
            backend_main_ = ggml_backend_dev_init(chosen, nullptr);
            const std::string bname_init = ggml_backend_name(backend_main_);
            if (ggml_backend_dev_type(chosen) == GGML_BACKEND_DEVICE_TYPE_IGPU ||
                bname_init.rfind("Metal", 0) == 0 || bname_init.rfind("MTL", 0) == 0) {
                cfg_.uma_mode = true;
            }
            std::printf("[usuzumi-infer] Using GPU backend: %s (%s)%s\n",
                ggml_backend_name(backend_main_), ggml_backend_dev_description(chosen),
                cfg_.uma_mode ? " [UMA-ZeroCopy]" : "");
        } else {
            std::printf("[usuzumi-infer] No GPU device found, falling back to CPU (%d threads)\n", cfg_.n_threads);
            backend_main_ = backend_cpu_;
        }
    } else {
        backend_main_ = backend_cpu_;
        std::printf("[usuzumi-infer] Using CPU backend (%d threads)\n", cfg_.n_threads);
    }

    if (!model_.open_header(model_path)) {
        return false;
    }

    // Auto-select optimal execution engine:
    //   - vram_cache_mib > 0: Universal 2-Bucket Streaming + Native GPU/CPU Chunked MMQ Prefill + Fused MoE Decode
    //   - Full VRAM on CUDA + use_fused_moe (default ON): Hybrid MMQ Prefill (3,050-3,584 t/s) + Super CUDA Graph Decode (103.7 t/s)!
    //   - Full RAM on CPU: Phase-0 full-graph with 109x CPU_REPACK (96 Dense q4_K_8x8 + 13 3D IQ4_NL ffn_down_exps iq4_nl_8x8 -> 91.5 pp / 8.66 tg / 18+ spec!)
    //   - Full UMA on Vulkan/Metal: Phase-0 full-graph (100% native backend, zero bounce!)
    const std::string bname_chk = ggml_backend_name(backend_main_);
#ifdef USUZUMI_USE_CUDA
    const bool is_cuda_backend = (backend_main_ != backend_cpu_) && (bname_chk.rfind("CUDA", 0) == 0);
#else
    const bool is_cuda_backend = false;
    (void) bname_chk;
#endif
    const bool is_cpu_only = (backend_main_ == backend_cpu_);
    const bool want_resident_fused = is_cuda_backend && cfg_.use_fused_moe;
    streaming_mode_ = (cfg_.vram_cache_mib > 0) || want_resident_fused;
#ifdef USUZUMI_USE_CUDA
    if (is_cuda_backend && cfg_.vram_cache_mib == 0 && want_resident_fused) {
        // Full-VRAM mode captures ALL 48L into our single 1-launch Super CUDA Graph; disable ggml-cuda's
        // internal 50-piece graph cache so long-context prefills/QSA can NEVER trigger nested capture!
#ifdef _WIN32
        _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
        setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
    }
#endif
    const bool load_all_experts = (cfg_.vram_cache_mib <= 0);
    // On Resident CPU (Phase-0), repack 3D IQ4_NL ffn_down_exps (13/24 layers -> iq4_nl_8x8_q8_0, +17% to +37% Decode!)
    const bool allow_repack_experts = is_cpu_only && load_all_experts && !streaming_mode_;
    if (!model_.load_weights(backend_main_, load_all_experts, allow_repack_experts)) {
        return false;
    }

    if (!alloc_kv_and_conv_states()) {
        return false;
    }

    if (!cfg_.llkv_path.empty()) {
        if (!load_llkv(cfg_.llkv_path)) {
            return false;
        }
    }
    if (!cfg_.qsa_path.empty()) {
        if (!load_qsa(cfg_.qsa_path)) {
            return false;
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_main_);
    alloc_decode_  = ggml_gallocr_new(buft);
    alloc_prefill_ = ggml_gallocr_new(buft);
    if (!alloc_decode_ || !alloc_prefill_) {
        std::fprintf(stderr, "usuzumi-infer: failed to create ggml_gallocr\n");
        return false;
    }

    if (streaming_mode_) {
        const auto & hp = model_.hp();
        const std::string bname = ggml_backend_name(backend_main_);
#ifdef USUZUMI_USE_CUDA
        using_cuda_ops_ = (backend_main_ != backend_cpu_) && (bname.rfind("CUDA", 0) == 0);
#else
        using_cuda_ops_ = false;
#endif
        if (using_cuda_ops_) {
#ifdef USUZUMI_USE_CUDA
            // Share ggml-cuda's EXACT non-blocking CUDA stream -> eliminates 96-213 cudaStreamSynchronize/token!
            cuda_stream_ = usuzumi_cuda_get_ggml_stream(backend_main_);
            cuda_stream_owned_ = false;
            if (!cuda_stream_) {
                cuda_stream_ = usuzumi_cuda_stream_create();
                cuda_stream_owned_ = true;
            }
            if (!cuda_scratch_.alloc(hp.n_embd, hp.n_ff_exp, hp.n_expert, cfg_.max_batch)) {
                std::fprintf(stderr, "usuzumi-infer: failed to allocate CUDA MoE scratch\n");
                return false;
            }
            if (cfg_.hybrid_miss && cfg_.vram_cache_mib > 0) {
                cpu_moe_.init(cfg_.n_threads, hp.n_embd, hp.n_ff_exp);
                d_hybrid_buf_ = static_cast<float *>(usuzumi_cuda_malloc((size_t) hp.n_embd * sizeof(float)));
                h_hybrid_in_.resize((size_t) hp.n_embd);
                h_hybrid_out_.resize((size_t) hp.n_embd);
            }
#endif
        } else {
            // Portable CPU SIMD Fused MoE (works on ALL x86 AVX2/AVX512, Apple Silicon & Android arm64 NEON,
            // AND serves as zero-eviction host MoE executor for Vulkan/Metal iGPU hybrid streaming!)
            cpu_moe_.init(cfg_.n_threads, hp.n_embd, hp.n_ff_exp);
        }

        if (cfg_.vram_cache_mib > 0) {
            if (!using_cuda_ops_ && backend_main_ != backend_cpu_) {
                // Portable Zero-Copy GPU Tier-1 Cache (Vulkan / Metal / non-CUDA GPU!)
                if (!expert_cache_.init_gpu_tier1(&model_, backend_main_, cfg_.vram_cache_mib,
                                                  cfg_.io_threads, cfg_.drop_os_pagecache, cfg_.uma_mode)) {
                    return false;
                }
                // Cache constant MoE router weights on host ONCE (12 MiB total) -> eliminates 24 MiB/tok D2H copies!
                host_router_w_.resize((size_t) hp.n_phys);
                host_router_b_.resize((size_t) hp.n_phys);
                size_t max_gu_b = 0, max_dn_b = 0;
                for (int ip = 0; ip < hp.n_phys; ++ip) {
                    const auto & L = model_.layers[ip];
                    max_gu_b = std::max(max_gu_b, (size_t) L.gate_up_expert_bytes);
                    max_dn_b = std::max(max_dn_b, (size_t) L.down_expert_bytes);
                    size_t rwb = ggml_nbytes(L.ffn_gate_inp);
                    host_router_w_[ip].resize(rwb);
                    ggml_backend_tensor_get(L.ffn_gate_inp, host_router_w_[ip].data(), 0, rwb);
                    if (L.ffn_exp_probs_b) {
                        host_router_b_[ip].resize((size_t) hp.n_expert);
                        ggml_backend_tensor_get(L.ffn_exp_probs_b, host_router_b_[ip].data(), 0, (size_t) hp.n_expert * sizeof(float));
                    }
                }
                pf_host_gu_tmp_.resize(max_gu_b);
                pf_host_dn_tmp_.resize(max_dn_b);
            } else {
                const int32_t eff_ram_mib = cfg_.uma_mode ? 0 : cfg_.ram_cache_mib;
                if (!expert_cache_.init(&model_, using_cuda_ops_, cfg_.vram_cache_mib, eff_ram_mib,
                                        cfg_.io_threads, cfg_.drop_os_pagecache)) {
                    return false;
                }
            }
        }
        if (!alloc_layer_activations()) {
            return false;
        }
        alloc_layer_ = ggml_gallocr_new(buft);
        last_expert_ids_.assign((size_t) hp.n_layer, {});
        std::printf("[usuzumi-infer] Universal Layer-by-Layer Fused MoE ACTIVE (ops=%s, streaming=%s, t1=%d MiB, t2=%d MiB)\n",
            using_cuda_ops_ ? "CUDA-Evolved" : (expert_cache_.is_gpu_tier1() ? "GPU-Tier1-ZeroCopy" : "CPU-SIMD-Portable"),
            cfg_.vram_cache_mib > 0 ? "ON" : "OFF (resident)", cfg_.vram_cache_mib, cfg_.ram_cache_mib);
    }

    reset_state();
    return true;
}

bool InklingEngine::alloc_layer_activations() {
    const auto & hp = model_.hp();
    const int32_t mb = cfg_.max_batch;
    const size_t n_tensors = 48;
    ggml_init_params p = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    act_ctx_ = ggml_init(p);

    act_cur_      = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_prelude_  = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_ffn_inp_  = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_moe_in_   = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_moe_sum_  = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_bank_out_ = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    act_tau_      = ggml_new_tensor_3d(act_ctx_, GGML_TYPE_F32, 1, 1, mb);

    act_blocks_.resize(12);
    for (size_t i = 0; i < act_blocks_.size(); ++i) {
        act_blocks_[i] = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    }
    act_bank_.resize(6);
    for (size_t i = 0; i < act_bank_.size(); ++i) {
        act_bank_[i] = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, mb);
    }
    act_block_stack_ = ggml_new_tensor_3d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 12, 1);
    act_bank_stack_  = ggml_new_tensor_3d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 6, 1);
    act_qkv_in_      = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 3);
    act_qkv_tmp_     = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 3);
    act_msg_buf_     = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 4);
    act_ctrl_gate_   = ggml_new_tensor_1d(act_ctx_, GGML_TYPE_F32, 256);
    act_qsa_feat_    = ggml_new_tensor_2d(act_ctx_, GGML_TYPE_F32, hp.n_embd, 1);

    act_buf_ = ggml_backend_alloc_ctx_tensors(act_ctx_, backend_main_);
    if (!act_buf_) {
        std::fprintf(stderr, "usuzumi-infer: failed to allocate layer activation buffer\n");
        return false;
    }
    return true;
}

bool InklingEngine::alloc_kv_and_conv_states() {
    const auto & hp = model_.hp();
    n_kv_full_ = pad_up(cfg_.n_ctx, 256);
    // Keep extra SWA ring headroom (>=1024) so Agent-Loop LCP Resume & N-gram Speculation can rewind losslessly!
    n_kv_swa_  = pad_up(std::min(cfg_.n_ctx, hp.n_swa + std::max(cfg_.max_batch, 1024)), 256);

    const size_t n_tensors = (size_t) hp.n_layer * 4 + 8;
    ggml_init_params p = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    state_ctx_ = ggml_init(p);

    k_cache_.resize(hp.n_layer, nullptr);
    v_cache_.resize(hp.n_layer, nullptr);
    sconv_state_.resize(hp.n_layer, nullptr);
    spec_sconv_hist_.resize(hp.n_layer, nullptr);

    size_t total_kv_bytes = 0;
    size_t total_conv_bytes = 0;
    for (int il = 0; il < hp.n_layer; ++il) {
        const bool swa = hp.is_swa(il);
        const int32_t cap = swa ? n_kv_swa_ : n_kv_full_;
        const int64_t n_embd_kv = hp.embd_k_gqa(il);

        // Layout: [n_embd_kv, cap] — matches llama.cpp K/V row layout for ggml_cpy & flash_attn_ext views
        k_cache_[il] = ggml_new_tensor_2d(state_ctx_, cfg_.kv_type, n_embd_kv, cap);
        v_cache_[il] = ggml_new_tensor_2d(state_ctx_, cfg_.kv_type, n_embd_kv, cap);
        ggml_format_name(k_cache_[il], "k_cache_l%d", il);
        ggml_format_name(v_cache_[il], "v_cache_l%d", il);
        total_kv_bytes += ggml_nbytes(k_cache_[il]) + ggml_nbytes(v_cache_[il]);

        sconv_state_[il] = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hp.n_shortconv_l_cache - 1, hp.n_sconv_channels);
        ggml_format_name(sconv_state_[il], "sconv_l%d", il);
        total_conv_bytes += ggml_nbytes(sconv_state_[il]);

        if (cfg_.spec_ngram) {
            spec_sconv_hist_[il] = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hp.n_shortconv_l_cache - 1 + MAX_SPEC_BATCH, hp.n_sconv_channels);
            ggml_format_name(spec_sconv_hist_[il], "sconv_hist_l%d", il);
            total_conv_bytes += ggml_nbytes(spec_sconv_hist_[il]);
        }
    }

    int64_t max_head = hp.n_head;
    for (int il = 0; il < hp.n_layer; ++il) max_head = std::max<int64_t>(max_head, hp.head(il));
    zero_sinks_t_ = ggml_new_tensor_1d(state_ctx_, GGML_TYPE_F32, max_head);
    ggml_set_name(zero_sinks_t_, "zero_sinks");
    unit_scale_t_ = ggml_new_tensor_1d(state_ctx_, GGML_TYPE_F32, std::max<int64_t>(128, hp.n_expert));
    ggml_set_name(unit_scale_t_, "unit_scale");

    state_buf_ = ggml_backend_alloc_ctx_tensors(state_ctx_, backend_main_);
    if (!state_buf_) {
        std::fprintf(stderr, "usuzumi-infer: failed to allocate KV+Conv state buffer\n");
        return false;
    }

    std::printf("[usuzumi-infer] Allocated KV cache (%s, full=%d, swa=%d): %.2f MiB | ShortConv state: %.2f MiB\n",
        ggml_type_name(cfg_.kv_type), n_kv_full_, n_kv_swa_,
        (double) total_kv_bytes / (1024.0 * 1024.0),
        (double) total_conv_bytes / (1024.0 * 1024.0));
    return true;
}

void InklingEngine::reset_state() {
    n_past_ = 0;
    qsa_pooled_blocks_ = 0;
    dec_mask_synced_pos_ = -1;
    if (state_buf_) {
        ggml_backend_buffer_clear(state_buf_, 0);
    }
    if (unit_scale_t_) {
        std::vector<float> ones((size_t) ggml_nelements(unit_scale_t_), 1.0f);
        ggml_backend_tensor_set(unit_scale_t_, ones.data(), 0, ones.size() * sizeof(float));
    }
    if (qsa_k_buf_) {
        ggml_backend_buffer_clear(qsa_k_buf_, 0);
    }
}

bool InklingEngine::save_checkpoint(EngineCheckpoint & out, const std::vector<int32_t> & prefix_tokens) const {
    if (sconv_state_.empty()) return false;
    size_t total = 0;
    for (auto * t : sconv_state_) total += ggml_nbytes(t);
    out.n_past = n_past_;
    out.tokens = prefix_tokens;
    out.sconv_bytes.resize(total);
    size_t off = 0;
    for (auto * t : sconv_state_) {
        const size_t nb = ggml_nbytes(t);
        ggml_backend_tensor_get(t, out.sconv_bytes.data() + off, 0, nb);
        off += nb;
    }
    return true;
}

bool InklingEngine::can_restore_checkpoint(const EngineCheckpoint & ckpt) const {
    if (!ckpt.valid() || ckpt.n_past < 0 || ckpt.n_past > n_past_) return false;
    const auto & hp = model_.hp();
    // Exact SWA ring safety: either total tokens never wrapped SWA ring, OR all tokens inside [ckpt.n_past - n_swa, ckpt.n_past)
    // are still untouched in the ring buffer (i.e. n_past_ - ckpt.n_past <= n_kv_swa_ - hp.n_swa)!
    if (n_past_ <= n_kv_swa_) return true;
    const int32_t max_safe_rewind = n_kv_swa_ - hp.n_swa;
    return (n_past_ - ckpt.n_past) <= max_safe_rewind;
}

bool InklingEngine::restore_checkpoint(const EngineCheckpoint & ckpt) {
    if (!can_restore_checkpoint(ckpt)) return false;
    size_t off = 0;
    for (auto * t : sconv_state_) {
        const size_t nb = ggml_nbytes(t);
        ggml_backend_tensor_set(t, ckpt.sconv_bytes.data() + off, 0, nb);
        off += nb;
    }
    n_past_ = ckpt.n_past;
    qsa_pooled_blocks_ = std::min(qsa_pooled_blocks_, n_past_ / 4);
    dec_mask_synced_pos_ = -1;
    return true;
}

bool InklingEngine::commit_speculative(int32_t n_accepted, int32_t n_batch) {
    if (n_batch <= 1 || n_accepted >= n_batch - 1) return true; // full accept: 0.000 ms!
    if (n_accepted < 0) n_accepted = 0;
    const auto & hp = model_.hp();
    const int32_t rewind = n_batch - (n_accepted + 1);
    n_past_ -= rewind;
    qsa_pooled_blocks_ = std::min(qsa_pooled_blocks_, n_past_ / 4);
    dec_mask_synced_pos_ = -1;
    if (spec_sconv_hist_.empty() || !spec_sconv_hist_[0]) return false;

    // Zero-FLOPs ShortConv rollback: copy 3-slot window [n_accepted+1 .. n_accepted+3] from spec_sconv_hist_ -> sconv_state_!
    // CRITICAL: NEVER touch alloc_prefill_ here — reusing alloc_prefill_ invalidates prefill_graph_'s allocated tensor buffers!
    // Instead, allocate a tiny dedicated gallocr (0 bytes of intermediate buffers, pure persistent view->dst copies).
    const int64_t w = hp.n_shortconv_l_cache - 1;
    const int64_t ch = hp.n_sconv_channels;
    const int64_t col_off = (int64_t)(n_accepted + 1);
    const size_t sz = ggml_tensor_overhead() * ((size_t) hp.n_layer * 4 + 16) +
                      ggml_graph_overhead_custom((size_t) hp.n_layer * 2 + 16, false);
    ggml_init_params gp = { sz, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, (size_t) hp.n_layer * 2 + 16, false);
    for (int il = 0; il < hp.n_layer; ++il) {
        ggml_tensor * src = ggml_view_2d(ctx, spec_sconv_hist_[il], w, ch,
                                         spec_sconv_hist_[il]->nb[1],
                                         col_off * spec_sconv_hist_[il]->nb[0]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, src, sconv_state_[il]));
    }
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_main_));
    ggml_gallocr_alloc_graph(al, gf);
    ggml_backend_graph_compute(backend_main_, gf);
    ggml_gallocr_free(al);
    ggml_free(ctx);
    return true;
}

bool InklingEngine::load_llkv(const std::string & path) {
    const auto & hp = model_.hp();
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "usuzumi-infer: failed to open LLKV sidecar '%s'\n", path.c_str());
        return false;
    }
    int32_t hdr[8] = {};
    if (std::fread(hdr, sizeof(int32_t), 8, f) != 8) {
        std::fclose(f);
        std::fprintf(stderr, "usuzumi-infer: failed reading LLK1 header\n");
        return false;
    }
    const int32_t magic     = hdr[0];
    const int32_t ver       = hdr[1];
    const int32_t mode_l    = hdr[2];
    const int32_t in_dim    = hdr[3];
    const int32_t hidden    = hdr[4];
    const int32_t kv_dim    = hdr[5];
    const int32_t qsa_dim   = hdr[6];
    const int32_t n_targets = hdr[7];
    const int64_t expected_kv = (int64_t) hp.n_embd_head * hp.head_kv(0);
    if (magic != 0x314B4C4C || ver != 1 || (mode_l != 24 && mode_l != 36) ||
        in_dim != hp.n_embd || kv_dim != expected_kv || qsa_dim != 128 || n_targets <= 0 || n_targets > 8) {
        std::fclose(f);
        std::fprintf(stderr, "usuzumi-infer: invalid LLK1 header magic=0x%x v=%d mode=%d in=%d hid=%d kv=%d nt=%d\n",
            magic, ver, mode_l, in_dim, hidden, kv_dim, n_targets);
        return false;
    }
    std::vector<int32_t> tgt_vls((size_t) n_targets), src_vls((size_t) n_targets);
    if (std::fread(tgt_vls.data(), sizeof(int32_t), (size_t) n_targets, f) != (size_t) n_targets ||
        std::fread(src_vls.data(), sizeof(int32_t), (size_t) n_targets, f) != (size_t) n_targets) {
        std::fclose(f);
        return false;
    }

    auto vl_to_slot = [&](int32_t vl) -> int32_t {
        if (vl < hp.core_end) return vl;
        const int32_t core_len = hp.core_end - hp.core_start;
        const int32_t total_core_end = hp.core_start + hp.n_passes * core_len;
        if (vl < total_core_end) return hp.n_phys + (vl - hp.core_end);
        return hp.core_end + (vl - total_core_end);
    };

    llkv_mode_   = mode_l;
    llkv_hidden_ = hidden;
    const size_t n_tensors = 4 + (size_t) n_targets * 6 + 8;
    llkv_ctx_ = ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true });
    llkv_fc1_w_ = ggml_new_tensor_2d(llkv_ctx_, GGML_TYPE_F16, in_dim, hidden);
    llkv_fc1_b_ = ggml_new_tensor_1d(llkv_ctx_, GGML_TYPE_F32, hidden);
    llkv_fc2_w_ = ggml_new_tensor_2d(llkv_ctx_, GGML_TYPE_F16, hidden, hidden);
    llkv_fc2_b_ = ggml_new_tensor_1d(llkv_ctx_, GGML_TYPE_F32, hidden);

    llkv_targets_.clear();
    std::vector<int32_t> tgt_slots((size_t) n_targets);
    for (int i = 0; i < n_targets; ++i) {
        int32_t ts = vl_to_slot(tgt_vls[i]);
        int32_t ss = vl_to_slot(src_vls[i]);
        tgt_slots[i] = ts;
        auto & lt = llkv_targets_[ts];
        lt.src_slot = ss;
        lt.wk   = ggml_new_tensor_2d(llkv_ctx_, GGML_TYPE_F16, hidden, kv_dim);
        lt.bk   = ggml_new_tensor_1d(llkv_ctx_, GGML_TYPE_F32, kv_dim);
        lt.wv   = ggml_new_tensor_2d(llkv_ctx_, GGML_TYPE_F16, hidden, kv_dim);
        lt.bv   = ggml_new_tensor_1d(llkv_ctx_, GGML_TYPE_F32, kv_dim);
        lt.wqsa = ggml_new_tensor_2d(llkv_ctx_, GGML_TYPE_F16, hidden, qsa_dim);
        lt.bqsa = ggml_new_tensor_1d(llkv_ctx_, GGML_TYPE_F32, qsa_dim);
    }

    llkv_buf_ = ggml_backend_alloc_ctx_tensors(llkv_ctx_, backend_main_);
    if (!llkv_buf_) {
        std::fclose(f);
        return false;
    }

    auto read_f16 = [&](ggml_tensor * t) -> bool {
        const size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> tmp(nb);
        if (std::fread(tmp.data(), 1, nb, f) != nb) return false;
        ggml_backend_tensor_set(t, tmp.data(), 0, nb);
        return true;
    };
    auto read_f16_as_f32 = [&](ggml_tensor * t) -> bool {
        const size_t n = (size_t) ggml_nelements(t);
        std::vector<ggml_fp16_t> tmp16(n);
        if (std::fread(tmp16.data(), sizeof(ggml_fp16_t), n, f) != n) return false;
        std::vector<float> tmp32(n);
        ggml_fp16_to_fp32_row(tmp16.data(), tmp32.data(), (int64_t) n);
        ggml_backend_tensor_set(t, tmp32.data(), 0, n * sizeof(float));
        return true;
    };

    bool ok = read_f16(llkv_fc1_w_) && read_f16_as_f32(llkv_fc1_b_) &&
              read_f16(llkv_fc2_w_) && read_f16_as_f32(llkv_fc2_b_);
    for (int i = 0; ok && i < n_targets; ++i) {
        auto & lt = llkv_targets_[tgt_slots[i]];
        ok = read_f16(lt.wk) && read_f16_as_f32(lt.bk) &&
             read_f16(lt.wv) && read_f16_as_f32(lt.bv) &&
             read_f16(lt.wqsa) && read_f16_as_f32(lt.bqsa);
    }
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "usuzumi-infer: truncated LLK1 file '%s'\n", path.c_str());
        return false;
    }
    std::printf("[usuzumi-infer] Loaded Coda-preserving %d/48L LLKV+QSA projector (%d targets, %.2f MiB, min_tokens=%d)\n",
        llkv_mode_, n_targets, (double) ggml_backend_buffer_get_size(llkv_buf_) / (1024.0 * 1024.0), cfg_.llkv_min_tokens);
    return true;
}

bool InklingEngine::load_qsa(const std::string & path) {
    const auto & hp = model_.hp();
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "usuzumi-infer: failed to open QSA v3 indexer '%s'\n", path.c_str());
        return false;
    }
    int32_t hdr_i[7] = {};
    float rope_theta = 0.0f;
    if (std::fread(hdr_i, sizeof(int32_t), 7, f) != 7 || std::fread(&rope_theta, sizeof(float), 1, f) != 1) {
        std::fclose(f);
        std::fprintf(stderr, "usuzumi-infer: failed reading QSAW header\n");
        return false;
    }
    const int32_t magic  = hdr_i[0];
    const int32_t ver    = hdr_i[1];
    const int32_t n_full = hdr_i[2];
    const int32_t n_embd = hdr_i[3];
    const int32_t h_idx  = hdr_i[4];
    const int32_t d_idx  = hdr_i[5];
    const int32_t blk_sz = hdr_i[6];
    if (magic != 0x51534157 || ver != 1 || n_embd != (int32_t) hp.n_embd || h_idx != 4 || d_idx != 128 || blk_sz != 4) {
        std::fclose(f);
        std::fprintf(stderr, "usuzumi-infer: unsupported QSAW header magic=0x%x v=%d n_embd=%d h=%d d=%d blk=%d\n",
            magic, ver, n_embd, h_idx, d_idx, blk_sz);
        return false;
    }
    std::vector<int32_t> full_vls((size_t) n_full);
    if (std::fread(full_vls.data(), sizeof(int32_t), (size_t) n_full, f) != (size_t) n_full) {
        std::fclose(f);
        return false;
    }

    auto vl_to_slot = [&](int32_t vl) -> int32_t {
        if (vl < hp.core_end) return vl;
        const int32_t core_len = hp.core_end - hp.core_start;
        const int32_t total_core_end = hp.core_start + hp.n_passes * core_len;
        if (vl < total_core_end) return hp.n_phys + (vl - hp.core_end);
        return hp.core_end + (vl - total_core_end);
    };

    qsa_ctx_   = ggml_init({ ggml_tensor_overhead() * ((size_t) n_full * 5 + 8), nullptr, true });
    qsa_k_ctx_ = ggml_init({ ggml_tensor_overhead() * ((size_t) n_full * 2 + 8), nullptr, true });
    qsa_layers_.clear();
    qsa_k_cache_.clear();
    qsa_pk_cache_.clear();
    qsa_pooled_blocks_ = 0;
    std::vector<int32_t> slots((size_t) n_full);
    for (int i = 0; i < n_full; ++i) {
        int32_t sl = vl_to_slot(full_vls[i]);
        slots[i] = sl;
        auto & ql = qsa_layers_[sl];
        ql.wq            = ggml_new_tensor_2d(qsa_ctx_, GGML_TYPE_F16, n_embd, h_idx * d_idx);
        ql.wk            = ggml_new_tensor_2d(qsa_ctx_, GGML_TYPE_F16, n_embd, d_idx);
        ql.q_norm        = ggml_new_tensor_1d(qsa_ctx_, GGML_TYPE_F32, d_idx);
        ql.k_norm        = ggml_new_tensor_1d(qsa_ctx_, GGML_TYPE_F32, d_idx);
        ql.w_head_scaled = ggml_new_tensor_1d(qsa_ctx_, GGML_TYPE_F32, h_idx);
        qsa_k_cache_[sl]  = ggml_new_tensor_2d(qsa_k_ctx_, GGML_TYPE_F16, d_idx, n_kv_full_);
        // Pre-pooled & RMSNormed 4-token block keys: eliminates 80 kernels + 96 MiB/tok redundant pooling at decode!
        qsa_pk_cache_[sl] = ggml_new_tensor_2d(qsa_k_ctx_, GGML_TYPE_F16, d_idx, n_kv_full_ / 4);
    }

    qsa_buf_   = ggml_backend_alloc_ctx_tensors(qsa_ctx_,   backend_main_);
    qsa_k_buf_ = ggml_backend_alloc_ctx_tensors(qsa_k_ctx_, backend_main_);
    if (!qsa_buf_ || !qsa_k_buf_) {
        std::fclose(f);
        std::fprintf(stderr, "usuzumi-infer: failed to allocate QSA v3 buffers\n");
        return false;
    }

    std::vector<uint8_t> tmp_wq((size_t) h_idx * d_idx * n_embd * 2);
    std::vector<uint8_t> tmp_wk((size_t) d_idx * n_embd * 2);
    std::vector<float>   tmp_qn((size_t) d_idx);
    std::vector<float>   tmp_kn((size_t) d_idx);
    std::vector<float>   tmp_wh((size_t) h_idx);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d_idx);
    for (int i = 0; i < n_full; ++i) {
        auto & ql = qsa_layers_[slots[i]];
        if (std::fread(tmp_wq.data(), 1, tmp_wq.size(), f) != tmp_wq.size() ||
            std::fread(tmp_wk.data(), 1, tmp_wk.size(), f) != tmp_wk.size() ||
            std::fread(tmp_qn.data(), sizeof(float), tmp_qn.size(), f) != tmp_qn.size() ||
            std::fread(tmp_kn.data(), sizeof(float), tmp_kn.size(), f) != tmp_kn.size() ||
            std::fread(tmp_wh.data(), sizeof(float), tmp_wh.size(), f) != tmp_wh.size()) {
            std::fclose(f);
            std::fprintf(stderr, "usuzumi-infer: truncated QSAW file '%s'\n", path.c_str());
            return false;
        }
        for (float & w : tmp_wh) w *= inv_sqrt_d;
        ggml_backend_tensor_set(ql.wq,            tmp_wq.data(), 0, tmp_wq.size());
        ggml_backend_tensor_set(ql.wk,            tmp_wk.data(), 0, tmp_wk.size());
        ggml_backend_tensor_set(ql.q_norm,        tmp_qn.data(), 0, tmp_qn.size() * sizeof(float));
        ggml_backend_tensor_set(ql.k_norm,        tmp_kn.data(), 0, tmp_kn.size() * sizeof(float));
        ggml_backend_tensor_set(ql.w_head_scaled, tmp_wh.data(), 0, tmp_wh.size() * sizeof(float));
    }
    std::fclose(f);
    std::printf("[usuzumi-infer] Loaded QSA v3 block-sparse indexer (%d global layers, weights=%.2f MiB, idx_kv=%.2f MiB, budget=%d local=%d sink=%d)\n",
        n_full,
        (double) ggml_backend_buffer_get_size(qsa_buf_) / (1024.0 * 1024.0),
        (double) ggml_backend_buffer_get_size(qsa_k_buf_) / (1024.0 * 1024.0),
        cfg_.qsa_budget, cfg_.qsa_local, cfg_.qsa_sink);
    return true;
}

void InklingEngine::update_qsa_pooled_blocks(int32_t start_block, int32_t end_block) {
    if (qsa_layers_.empty() || end_block <= start_block) return;
    const int32_t m = end_block - start_block;
    const size_t n_layers = qsa_layers_.size();
    const size_t sz = ggml_tensor_overhead() * (n_layers * 20 + 16) +
                      ggml_graph_overhead_custom(n_layers * 20 + 16, false);
    ggml_context * ctx = ggml_init({ sz, nullptr, true });
    ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, n_layers * 20 + 16, false);

    for (const auto & kv : qsa_layers_) {
        const int32_t sl = kv.first;
        const auto & ql = kv.second;
        ggml_tensor * kc  = qsa_k_cache_.at(sl);
        ggml_tensor * pkc = qsa_pk_cache_.at(sl);

        // Slice newly completed 4*m raw keys [128, 4, m], average over dim 1, RMSNorm * k_norm -> pkc[start_block..end_block)
        ggml_tensor * k_slice = ggml_view_3d(ctx, kc, 128, 4, m,
                                             kc->nb[1], 4 * kc->nb[1], (size_t)(start_block * 4) * kc->nb[1]);
        ggml_tensor * k_f32 = ggml_cast(ctx, ggml_cont(ctx, k_slice), GGML_TYPE_F32);
        ggml_tensor * pooled = nullptr;
        for (int64_t j = 0; j < 4; ++j) {
            ggml_tensor * sl_j = ggml_view_2d(ctx, k_f32, 128, m, k_f32->nb[2], (size_t) j * k_f32->nb[1]);
            pooled = pooled ? ggml_add(ctx, pooled, sl_j) : ggml_cont(ctx, sl_j);
        }
        pooled = ggml_scale(ctx, pooled, 0.25f);
        pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, 1e-6f), ql.k_norm);

        ggml_tensor * dst = ggml_view_2d(ctx, pkc, 128, m, pkc->nb[1], (size_t) start_block * pkc->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, pooled, dst));
    }

    ggml_gallocr_t al = alloc_layer_ ? alloc_layer_ : alloc_prefill_;
    ggml_gallocr_alloc_graph(al, gf);
    ggml_backend_graph_compute(backend_main_, gf);
    ggml_free(ctx);
    qsa_pooled_blocks_ = end_block;
}

void InklingEngine::fill_qsa_host_inputs(int32_t n_tokens, int32_t n_kv_f_view,
                                         std::vector<int32_t> * pool_idxs,
                                         std::vector<ggml_fp16_t> & pool_mask,
                                         std::vector<int32_t> & tail_idxs) const {
    const int32_t kpool  = 4;
    const int32_t n_pool = n_kv_f_view / kpool;
    if (pool_idxs) {
        pool_idxs->resize((size_t) kpool * n_pool);
        for (int32_t b = 0; b < n_pool; ++b) {
            for (int32_t m = 0; m < kpool; ++m) {
                (*pool_idxs)[(size_t) b * kpool + m] = b * kpool + m;
            }
        }
    }
    const ggml_fp16_t f16_ninf  = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f16_zero  = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_boost = ggml_fp32_to_fp16(10000.0f);
    pool_mask.assign((size_t) n_pool * n_tokens, f16_ninf);
    tail_idxs.resize((size_t) kpool * n_tokens);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t qpos  = n_past_ + i;
        const int32_t group = qpos / kpool;
        ggml_fp16_t * row = pool_mask.data() + (size_t) i * n_pool;
        const int32_t g_end = std::min(group, n_pool);
        const int32_t sink_g = (cfg_.qsa_sink > 0) ? std::min(g_end, (cfg_.qsa_sink + kpool - 1) / kpool) : 0;
        const int32_t loc_start_pos = std::max(0, qpos - cfg_.qsa_local + 1);
        const int32_t loc_g = (cfg_.qsa_local > 0) ? std::min(g_end, (loc_start_pos + kpool - 1) / kpool) : g_end;
        for (int32_t g = 0; g < sink_g; ++g) row[g] = f16_boost;
        for (int32_t g = sink_g; g < std::max(sink_g, loc_g); ++g) row[g] = f16_zero;
        for (int32_t g = std::max(sink_g, loc_g); g < g_end; ++g) row[g] = f16_boost;
        const int32_t dummy_cell = (qpos < n_kv_f_view - 1) ? (n_kv_f_view - 1) : qpos;
        for (int32_t m = 0; m < kpool; ++m) {
            const int32_t rm = group * kpool + m;
            tail_idxs[(size_t) i * kpool + m] = (rm <= qpos) ? rm : dummy_cell;
        }
    }
}

ggml_tensor * InklingEngine::build_qsa_mask(ggml_context * ctx, ggml_cgraph * gf, int il, int32_t n_tokens, int32_t n_kv_f_view,
                                            ggml_tensor * qsa_feat, ggml_tensor * k_idx_f, ggml_tensor * base_mask_f,
                                            ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                                            bool use_prepooled) const {
    auto it = qsa_layers_.find(il);
    auto ik = qsa_k_cache_.find(il);
    if (it == qsa_layers_.end() || ik == qsa_k_cache_.end() || !qsa_feat) return nullptr;
    const auto & ql = it->second;
    ggml_tensor * k_cache_t = ik->second; // F16 [128, n_kv_full_]

    // Always project and store raw indexer keys (d=128) into global QSA cache
    ggml_tensor * k_raw = ggml_mul_mat(ctx, ql.wk, qsa_feat); // [128, n_tokens]
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_t, k_raw, k_idx_f));

    // Asymmetric QSA auto crossover:
    //   - Decode (n_tokens == 1): Compact-Gather QSA beats Dense starting at 32K (default 24576 -> active at 32K!)
    //   - Prefill (n_tokens > 1): Dense FA stays faster through 32K on iGPUs (default 65536 -> 0% prefill penalty at 16K-32K!)
    const int32_t qsa_thresh = (n_tokens == 1)
        ? ((cfg_.qsa_min_ctx > 0) ? cfg_.qsa_min_ctx : std::max<int32_t>(cfg_.qsa_budget * 4, 24576))
        : ((cfg_.qsa_prefill_min_ctx > 0) ? cfg_.qsa_prefill_min_ctx : 65536);
    if (n_kv_f_view <= qsa_thresh || !pool_idxs || !pool_mask || !tail_idxs) return nullptr;

    const int64_t n_pool = pool_idxs->ne[1];
    ggml_tensor * pooled = nullptr;
    if (use_prepooled) {
        // ZERO-FLOPs / ZERO-KERNEL pre-pooled & RMSNormed block keys (4x less DRAM read, cuts 80 kernels/tok!)
        ggml_tensor * pk_t = qsa_pk_cache_.at(il);
        pooled = ggml_view_3d(ctx, pk_t, 128, 1, n_pool, pk_t->nb[1], pk_t->nb[1], 0);
    } else {
        ggml_tensor * k_2d = ggml_view_2d(ctx, k_cache_t, 128, n_kv_f_view, k_cache_t->nb[1], 0);
        ggml_tensor * rows = ggml_get_rows(ctx, k_2d, ggml_reshape_1d(ctx, pool_idxs, 4 * n_pool));
        rows = ggml_reshape_3d(ctx, rows, 128, 4, n_pool);

        for (int64_t m = 0; m < 4; ++m) {
            ggml_tensor * sl = ggml_view_2d(ctx, rows, 128, n_pool, rows->nb[2], m * rows->nb[1]);
            pooled = pooled ? ggml_add(ctx, pooled, sl) : ggml_cont(ctx, sl);
        }
        pooled = ggml_scale(ctx, pooled, 0.25f);
        pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, 1e-6f), ql.k_norm);
        pooled = ggml_reshape_3d(ctx, pooled, 128, 1, n_pool);
    }

    ggml_tensor * iq = ggml_mul_mat(ctx, ql.wq, qsa_feat); // [512, n_tokens]
    iq = ggml_reshape_3d(ctx, iq, 128, 4, n_tokens);
    iq = ggml_mul(ctx, ggml_rms_norm(ctx, iq, 1e-6f), ql.q_norm);

    ggml_tensor * w_rep = ggml_repeat(ctx, ql.w_head_scaled, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n_tokens));
    ggml_tensor * score = ggml_lightning_indexer(ctx, iq, pooled, w_rep, pool_mask); // [n_pool, n_tokens]

    const int64_t n_top_pool = std::max<int64_t>(1, std::min<int64_t>(n_pool, cfg_.qsa_budget / 4 - 1));
    ggml_tensor * top_k = ggml_top_k(ctx, score, n_top_pool); // [n_top_pool, n_tokens]

    ggml_tensor * mask_2d = ggml_view_2d(ctx, base_mask_f, base_mask_f->ne[0], n_tokens, base_mask_f->nb[1], 0);
    ggml_tensor * sel = ggml_top_k_mask(ctx, mask_2d, top_k, score, pool_idxs, tail_idxs);
    return ggml_reshape_4d(ctx, sel, sel->ne[0], sel->ne[1], 1, 1);
}

bool InklingEngine::build_qsa_compact_attn(ggml_context * ctx, ggml_cgraph * gf, int il, int32_t n_kv_f_view,
                                           int64_t head_dim, int64_t n_head_kv,
                                           ggml_tensor * qsa_feat, ggml_tensor * k_idx_f,
                                           ggml_tensor * base_mask_f, ggml_tensor * base_rel_f,
                                           ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                                           QsaCompactAttn & out) const {
    auto it = qsa_layers_.find(il);
    auto ik = qsa_k_cache_.find(il);
    if (it == qsa_layers_.end() || ik == qsa_k_cache_.end() || !qsa_feat) return false;
    const auto & ql = it->second;
    ggml_tensor * k_cache_t = ik->second;

    // Always project and store raw indexer key (d=128) into global QSA cache
    ggml_tensor * k_raw = ggml_mul_mat(ctx, ql.wk, qsa_feat); // [128, 1]
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_t, k_raw, k_idx_f));

    const int32_t qsa_thresh = (cfg_.qsa_min_ctx > 0) ? cfg_.qsa_min_ctx : std::max<int32_t>(cfg_.qsa_budget * 4, 24576);
    if (n_kv_f_view <= qsa_thresh || !pool_idxs || !pool_mask || !tail_idxs) return false;

    const int64_t n_pool = pool_idxs->ne[1];
    ggml_tensor * pk_t = qsa_pk_cache_.at(il);
    ggml_tensor * pooled = ggml_view_3d(ctx, pk_t, 128, 1, n_pool, pk_t->nb[1], pk_t->nb[1], 0);

    ggml_tensor * iq = ggml_mul_mat(ctx, ql.wq, qsa_feat); // [512, 1]
    iq = ggml_reshape_3d(ctx, iq, 128, 4, 1);
    iq = ggml_mul(ctx, ggml_rms_norm(ctx, iq, 1e-6f), ql.q_norm);

    ggml_tensor * w_rep = ggml_reshape_2d(ctx, ql.w_head_scaled, 4, 1);
    ggml_tensor * score = ggml_lightning_indexer(ctx, iq, pooled, w_rep, pool_mask); // [n_pool, 1]

    const int64_t n_top_pool = std::max<int64_t>(1, std::min<int64_t>(n_pool, cfg_.qsa_budget / 4 - 1));
    ggml_tensor * top_k = ggml_top_k(ctx, score, n_top_pool); // [n_top_pool, 1]

    // Compact-Gather: gather ONLY M = 4*n_top_pool + 4 (<= budget) cells into dense F16 K/V/rel/mask!
    // Eliminates O(n_kv) sparse-mask scanning in flash_attn_ext across ALL backends (CUDA/Vulkan/Metal/CPU)!
    const int64_t M = 4 * n_top_pool + 4;
    ggml_tensor * p_cells = ggml_get_rows(ctx, pool_idxs, ggml_reshape_1d(ctx, ggml_cont(ctx, top_k), n_top_pool)); // [4, n_top_pool]
    ggml_tensor * sel_cells = ggml_concat(ctx,
        ggml_reshape_1d(ctx, p_cells, 4 * n_top_pool),
        ggml_reshape_1d(ctx, tail_idxs, 4), 0); // [M] I32

    ggml_tensor * K_c = ggml_cast(ctx, ggml_get_rows(ctx, k_cache_[il], sel_cells), GGML_TYPE_F16); // [n_embd_kv, M]
    ggml_tensor * V_c = ggml_cast(ctx, ggml_get_rows(ctx, v_cache_[il], sel_cells), GGML_TYPE_F16); // [n_embd_kv, M]
    out.K_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, K_c, head_dim, n_head_kv, M), 0, 2, 1, 3);
    out.V_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, V_c, head_dim, n_head_kv, M), 0, 2, 1, 3);

    ggml_tensor * rel_col  = ggml_reshape_2d(ctx, base_rel_f,  1, n_kv_f_view);
    ggml_tensor * mask_col = ggml_reshape_2d(ctx, base_mask_f, 1, n_kv_f_view);
    out.rel_c  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, rel_col,  sel_cells), M, 1); // [M, 1] I32
    out.mask_c = ggml_cast(ctx, ggml_reshape_2d(ctx, ggml_get_rows(ctx, mask_col, sel_cells), M, 1), GGML_TYPE_F16); // [M, 1] F16
    return true;
}

static inline void zero_stage_tail(ggml_context * c, ggml_backend_buffer_t buf, size_t used_bytes) {
    static const uint8_t kZero4K[4096] = {};
    ggml_tensor * tail = ggml_new_tensor_1d(c, GGML_TYPE_I8, sizeof(kZero4K));
    tail->buffer = buf;
    tail->data   = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf)) + used_bytes;
    ggml_backend_tensor_set(tail, kZero4K, 0, sizeof(kZero4K));
}

bool InklingEngine::ensure_gpu_stage_buffers(int32_t n_exps_needed) {
    uint64_t max_gu = 0, max_dn = 0;
    for (const auto & L : model_.layers) {
        max_gu = std::max(max_gu, L.gate_up_expert_bytes);
        max_dn = std::max(max_dn, L.down_expert_bytes);
    }
    // +64 KiB tail guard for ggml-cuda MMQ MATRIX_ROW_PADDING (512-element over-read past last row of src0)
    static constexpr size_t kTailGuard = 65536;
    const size_t need_gu = (size_t) n_exps_needed * max_gu + kTailGuard;
    const size_t need_dn = (size_t) n_exps_needed * max_dn + kTailGuard;
    if (gpu_stage_gu_buf_ && gpu_stage_gu_cap_ >= need_gu && gpu_stage_dn_buf_ && gpu_stage_dn_cap_ >= need_dn) {
        return true;
    }
    if (gpu_stage_gu_buf_) { ggml_backend_buffer_free(gpu_stage_gu_buf_); gpu_stage_gu_buf_ = nullptr; }
    if (gpu_stage_dn_buf_) { ggml_backend_buffer_free(gpu_stage_dn_buf_); gpu_stage_dn_buf_ = nullptr; }
    gpu_stage_gu_buf_ = ggml_backend_alloc_buffer(backend_main_, need_gu);
    gpu_stage_dn_buf_ = ggml_backend_alloc_buffer(backend_main_, need_dn);
    if (!gpu_stage_gu_buf_ || !gpu_stage_dn_buf_) {
        std::fprintf(stderr, "usuzumi-infer: failed to allocate GPU staging buffers (%.1f MiB)\n",
            (double)(need_gu + need_dn) / (1024.0 * 1024.0));
        return false;
    }
    ggml_backend_buffer_clear(gpu_stage_gu_buf_, 0);
    ggml_backend_buffer_clear(gpu_stage_dn_buf_, 0);
    gpu_stage_gu_cap_ = need_gu;
    gpu_stage_dn_cap_ = need_dn;
    return true;
}

bool InklingEngine::build_graph(CachedGraph & cg, int32_t n_tokens, int32_t n_kv_f_view, int32_t n_kv_s_view,
                                int32_t k_edge, int32_t k_core, bool use_ced_dyn, bool use_llkv,
                                bool is_embd_in, bool all_argmax) {
    cg.free_graph();
    cg.n_tokens       = n_tokens;
    cg.n_kv_full_view = n_kv_f_view;
    cg.n_kv_swa_view  = n_kv_s_view;
    cg.k_edge         = k_edge;
    cg.k_core         = k_core;
    cg.use_ced_dyn    = use_ced_dyn;
    cg.use_llkv       = use_llkv;
    cg.is_embd_in     = is_embd_in;
    cg.all_argmax     = all_argmax;

    const auto & hp = model_.hp();
    const int64_t n_embd = hp.n_embd;
    const int64_t n_conv = hp.n_shortconv_l_cache;
    const size_t max_nodes = 16384;
    const size_t ctx_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    ggml_init_params p = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    cg.ctx = ggml_init(p);
    cg.gf  = ggml_new_graph_custom(cg.ctx, max_nodes, false);
    ggml_context * ctx = cg.ctx;
    ggml_cgraph  * gf  = cg.gf;

    // Graph inputs
    cg.inp_tokens  = nullptr;
    cg.inp_embd    = nullptr;
    if (is_embd_in) {
        cg.inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(cg.inp_embd);
    } else {
        cg.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(cg.inp_tokens);
    }
    cg.inp_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    cg.inp_k_idx_f = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    cg.inp_k_idx_s = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    // FlashAttention with indexed relative bias expects exact mask->ne[1] == n_tokens (unpadded)
    cg.inp_mask_f  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_f_view, n_tokens);
    cg.inp_mask_s  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_s_view, n_tokens);
    cg.inp_rel_f   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_f_view, n_tokens);
    cg.inp_rel_s   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_s_view, n_tokens);
    ggml_set_input(cg.inp_pos);
    ggml_set_input(cg.inp_k_idx_f);
    ggml_set_input(cg.inp_k_idx_s);
    ggml_set_input(cg.inp_mask_f);
    ggml_set_input(cg.inp_mask_s);
    ggml_set_input(cg.inp_rel_f);
    ggml_set_input(cg.inp_rel_s);
    cg.inp_qsa_pool_idxs = nullptr;
    cg.inp_qsa_pool_mask = nullptr;
    cg.inp_qsa_tail_idxs = nullptr;
    const int32_t qsa_thresh = (n_tokens == 1)
        ? ((cfg_.qsa_min_ctx > 0) ? cfg_.qsa_min_ctx : std::max<int32_t>(cfg_.qsa_budget * 4, 24576))
        : ((cfg_.qsa_prefill_min_ctx > 0) ? cfg_.qsa_prefill_min_ctx : 65536);
    if (!qsa_layers_.empty() && n_kv_f_view > qsa_thresh) {
        const int32_t n_pool = n_kv_f_view / 4;
        cg.inp_qsa_pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_pool);
        cg.inp_qsa_pool_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, n_tokens);
        cg.inp_qsa_tail_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_tokens);
        ggml_set_input(cg.inp_qsa_pool_idxs);
        ggml_set_input(cg.inp_qsa_pool_mask);
        ggml_set_input(cg.inp_qsa_tail_idxs);
        std::fprintf(stderr, "[usuzumi-infer] QSA active (phase0, mode=%s, n_tok=%d, n_kv=%d, n_pool=%d, budget=%d)\n",
            (n_tokens == 1 && !qsa_pk_cache_.empty()) ? "compact-gather" : "mask-prepool",
            n_tokens, n_kv_f_view, n_pool, cfg_.qsa_budget);
    }

    // Token embedding + tok_norm (important: raw vision embeddings bypass tok_norm, matching inkling2.cpp:284!)
    ggml_tensor * cur = is_embd_in
        ? cg.inp_embd
        : op_rms_norm(ctx, ggml_get_rows(ctx, model_.tok_embd, cg.inp_tokens), model_.tok_norm, hp.f_norm_rms_eps);

    // Log-scaled positions tau: 1 + alpha * log(max(1, (pos + 1) / floor))
    ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, cg.inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / (float) hp.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, hp.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    MixCache mc{ctx, n_embd, n_tokens, (backend_main_ == backend_cpu_), {}};

    // Helper: build one virtual layer (il = cache/state slot, ip = physical weight index)
    auto build_one_layer = [&](int il, int ip, ggml_tensor * h, std::vector<ggml_tensor *> & blocks,
                               ggml_tensor * messages, const LoopLayerWeights * loop, int32_t k_used,
                               ggml_tensor ** k_out = nullptr, ggml_tensor ** v_out = nullptr) -> ggml_tensor * {
        const auto & L = model_.layers[ip];
        const bool is_swa = hp.is_swa(il);
        const int64_t n_head      = hp.head(il);
        const int64_t n_head_kv   = hp.head_kv(il);
        const int64_t head_dim    = hp.n_embd_head;
        const int64_t n_embd_kv   = head_dim * n_head_kv;
        const int32_t n_kv_view   = is_swa ? n_kv_s_view : n_kv_f_view;

        // Transpose messages [4, n_embd, n_tokens] -> [n_embd, 4, n_tokens] ONCE per layer so all 4
        // controller slices are contiguous zero-copy views (-108 CONT dispatches/tok on Vulkan/Metal/CPU!)
        ggml_tensor * msg_t = nullptr;
        if (messages) {
            msg_t = ggml_cont(ctx, ggml_permute(ctx, messages, 1, 0, 2, 3)); // [n_embd, 4, n_tokens]
        }
        auto get_msg = [&](int ctrl) {
            if (n_tokens == 1) {
                return ggml_view_2d(ctx, msg_t, n_embd, 1, msg_t->nb[1], (size_t) ctrl * msg_t->nb[1]);
            }
            return ggml_reshape_2d(ctx, ggml_cont(ctx,
                ggml_view_3d(ctx, msg_t, n_embd, 1, n_tokens,
                             msg_t->nb[1], msg_t->nb[2], (size_t) ctrl * msg_t->nb[1])),
                n_embd, n_tokens);
        };

        ggml_tensor * inpSA = h;
        ggml_tensor * inputs[3] = {h, h, h};

        if (L.attn_res_query) {
            ggml_tensor * mixed = mc.mix(blocks, h, L.attn_res_query); // [n_q, n_embd, n_tokens]
            if (is_swa) {
                // SWA layers share slice 0 across Q/K/V -> 1 CONT instead of 3 (-72 CONT/tok!)
                ggml_tensor * m0 = ggml_reshape_2d(ctx, ggml_cont(ctx,
                    ggml_view_3d(ctx, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], 0)),
                    n_embd, n_tokens);
                inputs[0] = inputs[1] = inputs[2] = m0;
            } else if (n_tokens == 1) {
                // Full-Attn decode: 1 transpose CONT [n_embd, 3, 1] -> 3 zero-copy contiguous views (-24 CONT/tok!)
                ggml_tensor * mt = ggml_cont(ctx, ggml_permute(ctx, mixed, 1, 0, 2, 3)); // [n_embd, 3, 1]
                for (int j = 0; j < 3; ++j) {
                    inputs[j] = ggml_view_2d(ctx, mt, n_embd, 1, mt->nb[1], (size_t) j * mt->nb[1]);
                }
            } else {
                for (int j = 0; j < 3; ++j) {
                    inputs[j] = ggml_reshape_2d(ctx, ggml_cont(ctx,
                        ggml_view_3d(ctx, mixed, 1, n_embd, n_tokens,
                                     mixed->nb[1], mixed->nb[2], j * mixed->nb[0])),
                        n_embd, n_tokens);
                }
            }
        }

        if (messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = op_control(ctx, inputs[j], get_msg(j), *loop, j, n_embd, n_tokens);
            }
        }
        ggml_tensor * qsa_feat = (!is_swa && !qsa_layers_.empty()) ? inputs[0] : nullptr;

        if (is_swa && messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = op_rms_norm(ctx, inputs[j], L.attn_norm, hp.f_norm_rms_eps);
            }
        } else if (is_swa) {
            inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_norm, hp.f_norm_rms_eps);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_q_inp_norm, hp.f_norm_rms_eps);
            inputs[1] = op_rms_norm(ctx, inputs[1], L.attn_k_inp_norm, hp.f_norm_rms_eps);
            inputs[2] = op_rms_norm(ctx, inputs[2], L.attn_v_inp_norm, hp.f_norm_rms_eps);
        }

        // Self-Attention (with vertically packed same-input Q+Gate+Rel+Sink and KV GEMVs!)
        {
            ggml_tensor * Qcur = nullptr;
            ggml_tensor * gate_pre = nullptr;
            ggml_tensor * Rcur = nullptr;
            ggml_tensor * sinks_q = nullptr;
            ggml_tensor * K_lin = nullptr;
            ggml_tensor * V_lin = nullptr;

            if (L.w_qkv_pack && inputs[0] == inputs[1] && inputs[1] == inputs[2]) {
                ggml_tensor * qkvp = ggml_mul_mat(ctx, L.w_qkv_pack, inputs[0]);
                auto slice_rows = [&](int64_t off, int64_t nrows) -> ggml_tensor * {
                    ggml_tensor * v = ggml_view_2d(ctx, qkvp, nrows, n_tokens, qkvp->nb[1], off * qkvp->nb[0]);
                    return (n_tokens == 1) ? v : ggml_cont(ctx, v);
                };
                Qcur     = slice_rows(L.q_pack_off_q, L.q_pack_n_q);
                gate_pre = (L.q_pack_off_gate >= 0) ? slice_rows(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                    Rcur    = slice_rows(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = slice_rows(L.q_pack_off_sink, L.q_pack_n_sink);
                } else if (L.q_pack_off_rel >= 0) {
                    Rcur    = slice_rows(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
                } else {
                    op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                }
                K_lin    = slice_rows(L.qkv_pack_off_k, L.qkv_pack_n_k);
                V_lin    = slice_rows(L.qkv_pack_off_v, L.qkv_pack_n_v);
            } else {
                if (L.w_q_pack) {
                    ggml_tensor * q_packed = ggml_mul_mat(ctx, L.w_q_pack, inputs[0]);
                    auto slice_rows = [&](int64_t off, int64_t nrows) -> ggml_tensor * {
                        ggml_tensor * v = ggml_view_2d(ctx, q_packed, nrows, n_tokens, q_packed->nb[1], off * q_packed->nb[0]);
                        return (n_tokens == 1) ? v : ggml_cont(ctx, v);
                    };
                    Qcur     = slice_rows(L.q_pack_off_q, L.q_pack_n_q);
                    gate_pre = (L.q_pack_off_gate >= 0) ? slice_rows(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                    if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                        Rcur    = slice_rows(L.q_pack_off_rel,  L.q_pack_n_rel);
                        sinks_q = slice_rows(L.q_pack_off_sink, L.q_pack_n_sink);
                    } else if (L.q_pack_off_rel >= 0) {
                        Rcur    = slice_rows(L.q_pack_off_rel,  L.q_pack_n_rel);
                        sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
                    } else {
                        op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                    }
                } else {
                    Qcur     = ggml_mul_mat(ctx, L.wq, inputs[0]);
                    gate_pre = ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                    op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                }

                if (L.w_kv_pack && inputs[1] == inputs[2]) {
                    ggml_tensor * kv_packed = ggml_mul_mat(ctx, L.w_kv_pack, inputs[1]);
                    ggml_tensor * k_sl = ggml_view_2d(ctx, kv_packed, L.kv_pack_n_k, n_tokens, kv_packed->nb[1], L.kv_pack_off_k * kv_packed->nb[0]);
                    ggml_tensor * v_sl = ggml_view_2d(ctx, kv_packed, L.kv_pack_n_v, n_tokens, kv_packed->nb[1], L.kv_pack_off_v * kv_packed->nb[0]);
                    K_lin = (n_tokens == 1) ? k_sl : ggml_cont(ctx, k_sl);
                    V_lin = (n_tokens == 1) ? v_sl : ggml_cont(ctx, v_sl);
                } else {
                    K_lin = ggml_mul_mat(ctx, L.wk, inputs[1]);
                    V_lin = ggml_mul_mat(ctx, L.wv, inputs[2]);
                }
            }

            ggml_tensor * hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
            ggml_tensor * Kcur = op_convolve(ctx, gf, K_lin, L.attn_k_conv,
                is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_k_conv_proj, inputs[1]),
                sconv_state_[il], 0, n_conv, n_tokens, hist_t);
            ggml_tensor * Vcur = op_convolve(ctx, gf, V_lin, L.attn_v_conv,
                is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_v_conv_proj, inputs[2]),
                sconv_state_[il], n_embd_kv, n_conv, n_tokens, hist_t);

            Qcur = op_clip(ctx, ggml_reshape_3d(ctx, Qcur, head_dim, n_head, n_tokens), L.attn_q_clip, hp.f_qk_clip);
            Kcur = op_clip(ctx, ggml_reshape_3d(ctx, Kcur, head_dim, n_head_kv, n_tokens), nullptr, hp.f_qk_clip);
            Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, head_dim, n_head_kv, n_tokens), hp.f_norm_rms_eps);
            Rcur = op_clip(ctx, ggml_reshape_3d(ctx, Rcur, hp.n_relative, n_head, n_tokens), L.attn_rel_clip, hp.f_relative_clip);

            if (!is_swa) {
                Qcur = ggml_mul(ctx, Qcur, tau);
                Rcur = ggml_mul(ctx, Rcur, tau);
            }

            // Store Kcur & Vcur into persistent KV cache via ggml_set_rows (row indices = inp_k_idx)
            ggml_tensor * k_idx = is_swa ? cg.inp_k_idx_s : cg.inp_k_idx_f;
            ggml_tensor * k_2d  = ggml_reshape_2d(ctx, Kcur, n_embd_kv, n_tokens);
            ggml_tensor * v_2d  = ggml_reshape_2d(ctx, Vcur, n_embd_kv, n_tokens);
            if (k_out) *k_out = k_2d;
            if (v_out) *v_out = v_2d;
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_[il], k_2d, k_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_[il], v_2d, k_idx));

            // View cached K/V as [head_dim, n_kv_view, n_head_kv, 1] for flash_attn_ext
            ggml_tensor * K_all = ggml_view_3d(ctx, k_cache_[il], head_dim, n_head_kv, n_kv_view,
                                               ggml_row_size(cfg_.kv_type, head_dim), k_cache_[il]->nb[1], 0);
            ggml_tensor * V_all = ggml_view_3d(ctx, v_cache_[il], head_dim, n_head_kv, n_kv_view,
                                               ggml_row_size(cfg_.kv_type, head_dim), v_cache_[il]->nb[1], 0);

            ggml_tensor * Q_fa = ggml_permute(ctx, Qcur,  0, 2, 1, 3); // [head_dim, n_tokens, n_head, 1]
            ggml_tensor * K_fa = ggml_permute(ctx, K_all, 0, 2, 1, 3); // [head_dim, n_kv_view, n_head_kv, 1]
            ggml_tensor * V_fa = ggml_permute(ctx, V_all, 0, 2, 1, 3); // [head_dim, n_kv_view, n_head_kv, 1]

            // Relative position bias table + per-query sink shift (flatten [n_rel, n_head, T] -> 2D SGEMM for llamafile/cuBLAS!)
            ggml_tensor * table = (n_tokens > 1 && ggml_is_contiguous(Rcur))
                ? ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.attn_rel_bias, ggml_reshape_2d(ctx, Rcur, Rcur->ne[0], n_head * n_tokens)),
                                  L.attn_rel_bias->ne[1], n_head, n_tokens)
                : ggml_mul_mat(ctx, L.attn_rel_bias, Rcur); // [extent+1, n_head, n_tokens]
            table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks_q, 1, n_head, n_tokens));

            ggml_tensor * zero_s = ggml_view_1d(ctx, zero_sinks_t_, n_head, 0);

            ggml_tensor * attn = nullptr;
            QsaCompactAttn qca;
            if (!is_swa && qsa_feat && n_tokens == 1 && !qsa_pk_cache_.empty() &&
                build_qsa_compact_attn(ctx, gf, il, n_kv_f_view, head_dim, n_head_kv,
                                       qsa_feat, cg.inp_k_idx_f, cg.inp_mask_f, cg.inp_rel_f,
                                       cg.inp_qsa_pool_idxs, cg.inp_qsa_pool_mask, cg.inp_qsa_tail_idxs, qca)) {
                attn = op_flash_or_std_attn(ctx, backend_main_, Q_fa, qca.K_fa, qca.V_fa, qca.mask_c,
                                            table, qca.rel_c, zero_s, head_dim, n_head, 1, 0);
            } else {
                const bool use_prepool = (n_tokens == 1 && !qsa_pk_cache_.empty());
                ggml_tensor * qsa_mask = (!is_swa && qsa_feat)
                    ? build_qsa_mask(ctx, gf, il, n_tokens, n_kv_f_view, qsa_feat, cg.inp_k_idx_f, cg.inp_mask_f,
                                     cg.inp_qsa_pool_idxs, cg.inp_qsa_pool_mask, cg.inp_qsa_tail_idxs, use_prepool)
                    : nullptr;
                ggml_tensor * kq_mask = qsa_mask ? qsa_mask : (is_swa ? cg.inp_mask_s : cg.inp_mask_f);
                ggml_tensor * rel_idx = is_swa ? cg.inp_rel_s  : cg.inp_rel_f;
                attn = op_flash_or_std_attn(ctx, backend_main_, Q_fa, K_fa, V_fa, kq_mask,
                                            table, rel_idx, zero_s, head_dim, n_head, n_tokens,
                                            qsa_mask ? cfg_.qsa_budget : 0);
            }

            attn = ggml_reshape_2d(ctx, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
            attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_pre));
            h = op_convolve(ctx, gf, ggml_mul_mat(ctx, L.wo, attn), L.attn_post_conv, nullptr,
                            sconv_state_[il], 2 * n_embd_kv, n_conv, n_tokens, hist_t);
        }

        // Depth residual block boundary
        if (ip % hp.attn_res_block_size == 0) {
            blocks.push_back(inpSA);
        } else {
            h = ggml_add(ctx, inpSA, h);
            ggml_build_forward_expand(gf, h);
        }
        ggml_tensor * ffn_inp = h;

        // MoE FFN input: depth-mix -> optional loop control -> ffn_norm
        h = ggml_reshape_2d(ctx, mc.mix(blocks, h, L.ffn_res_query), n_embd, n_tokens);
        if (messages) {
            h = op_control(ctx, h, get_msg(3), *loop, 3, n_embd, n_tokens);
        }
        h = op_rms_norm(ctx, h, L.ffn_norm, hp.f_norm_rms_eps);

        // Router (F32 precision, sigmoid + bias, CED-MoE native_k non-renorm + dynamic theta with sentinel -1)
        const int64_t n_exp = hp.n_expert;
        ggml_tensor * logits = ggml_mul_mat(ctx, L.ffn_gate_inp, h); // [n_exp, n_tokens]
        ggml_prec_set_acc(logits, GGML_PREC_F32);
        ggml_tensor * probs = ggml_sigmoid(ctx, logits);
        ggml_tensor * sel_probs = L.ffn_exp_probs_b ? ggml_add(ctx, probs, L.ffn_exp_probs_b) : probs;

        const bool use_ced = (cfg_.ced_native_k > 0) &&
                             ((cfg_.ced_native_k > k_used) || (use_ced_dyn && cfg_.ced_theta > 0.0f));
        int64_t k_sel = use_ced ? std::max<int64_t>(cfg_.ced_native_k, k_used) : (int64_t) k_used;
        ggml_tensor * sel_ids = ggml_argsort_top_k(ctx, sel_probs, k_sel); // [k_sel, n_tokens]

        ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, n_exp, n_tokens);
        ggml_tensor * weights  = ggml_get_rows(ctx, probs_3d, sel_ids); // [1, k_sel, n_tokens]

        ggml_tensor * ced_raw_p_2d = use_ced_dyn ? ggml_reshape_2d(ctx, weights, k_sel, n_tokens) : nullptr;

        // Normalize across k_sel (native_k=8 when CED active, else k_used)
        ggml_tensor * w_2d = ggml_reshape_2d(ctx, weights, k_sel, n_tokens);
        ggml_tensor * w_sum = ggml_scale_bias(ctx, ggml_sum_rows(ctx, w_2d), 1.0f, 1e-20f);
        w_2d = ggml_div(ctx, w_2d, w_sum);

        int64_t k_exec = k_used;
        if (use_ced) {
            ggml_tensor * ced_keep = nullptr;
            if (use_ced_dyn && ced_raw_p_2d != nullptr) {
                ggml_tensor * p_cum    = ggml_cumsum(ctx, ced_raw_p_2d);
                ggml_tensor * p_safe   = ggml_scale_bias(ctx, p_cum, 1.0f, 1e-9f);
                ggml_tensor * s_score  = ggml_div(ctx, ced_raw_p_2d, p_safe);
                ggml_tensor * fail     = ggml_step(ctx, ggml_scale_bias(ctx, s_score, -1.0f, cfg_.ced_theta));
                ggml_tensor * cum_fail = ggml_cumsum(ctx, fail);
                ced_keep               = ggml_step(ctx, ggml_scale_bias(ctx, cum_fail, -1.0f, 0.5f));
                w_2d = ggml_mul(ctx, w_2d, ced_keep);
                const int64_t cap_k = std::clamp<int64_t>((int64_t) std::ceil(1.0 / (double) cfg_.ced_theta - 1e-9) - 1, 1, k_sel);
                k_exec = std::min<int64_t>(k_exec, cap_k);
            }
            k_exec = std::clamp<int64_t>(k_exec, 1, k_sel);
            if (k_exec < k_sel) {
                sel_ids = ggml_cont(ctx, ggml_view_2d(ctx, sel_ids, k_exec, n_tokens, sel_ids->nb[1], 0));
                w_2d    = ggml_cont(ctx, ggml_view_2d(ctx, w_2d,    k_exec, n_tokens, w_2d->nb[1],    0));
                if (ced_keep) {
                    ced_keep = ggml_cont(ctx, ggml_view_2d(ctx, ced_keep, k_exec, n_tokens, ced_keep->nb[1], 0));
                }
            }
            if (ced_keep) {
                // Sentinel id = -1 for deferred slots -> true 0-FLOPs skip in ggml-cuda / cpu / vulkan!
                ggml_tensor * f_ids    = ggml_cast(ctx, sel_ids, GGML_TYPE_F32);
                ggml_tensor * f_masked = ggml_add(ctx, ggml_mul(ctx, f_ids, ced_keep),
                                                  ggml_scale_bias(ctx, ced_keep, 1.0f, -1.0f));
                sel_ids = ggml_cast(ctx, f_masked, GGML_TYPE_I32);
            }
        }
        weights = ggml_reshape_3d(ctx, w_2d, 1, k_exec, n_tokens);
        if (hp.expert_weights_scale != 1.0f && hp.expert_weights_scale != 0.0f) {
            weights = ggml_scale(ctx, weights, hp.expert_weights_scale);
        }
        ggml_build_forward_expand(gf, weights);
        ggml_build_forward_expand(gf, h);

        // Expert MLP: gate_up_exps -> SITU -> down_exps -> weighted sum
        ggml_tensor * h_3d    = ggml_reshape_3d(ctx, h, n_embd, 1, n_tokens);
        ggml_tensor * gate_up = ggml_mul_mat_id_ext(ctx, L.ffn_gate_up_exps, h_3d, sel_ids, L.ffn_gate_up_exps_s, nullptr); // [2*n_ff, k_exec, n_tokens]
        const int64_t n_ff    = gate_up->ne[0] / 2;
        ggml_tensor * gate_t  = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                             gate_up->nb[1], gate_up->nb[2], 0);
        ggml_tensor * up_t    = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                             gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);

        // SITU activation: beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
        ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
        act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate_t));
        if (hp.situ_linear_beta > 0.0f) {
            up_t = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
        }
        ggml_tensor * ffn_mid = ggml_mul(ctx, act, up_t);

        ggml_tensor * exp_out = ggml_mul_mat_id_ext(ctx, L.ffn_down_exps, ffn_mid, sel_ids, L.ffn_down_exps_s, nullptr); // [n_embd, k_exec, n_tokens]
        exp_out = ggml_mul(ctx, exp_out, weights);

        // Sum across k_exec experts
        ggml_tensor * moe_sum = ggml_view_2d(ctx, exp_out, n_embd, n_tokens, exp_out->nb[2], 0);
        for (int64_t k = 1; k < k_exec; ++k) {
            ggml_tensor * sl = ggml_view_2d(ctx, exp_out, n_embd, n_tokens, exp_out->nb[2], k * exp_out->nb[1]);
            moe_sum = ggml_add(ctx, moe_sum, sl);
        }

        ggml_tensor * ffn_hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
        h = op_convolve(ctx, gf, moe_sum, L.ffn_post_conv, nullptr,
                        sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, n_tokens, ffn_hist_t);
        h = ggml_add(ctx, ffn_inp, h);
        ggml_build_forward_expand(gf, h);
        return h;
    };

    // Execute 48 virtual layers (or 24/48L / 36/48L when Coda-preserving LLKV projector is active!)
    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < hp.core_start; ++il) {
        cur = build_one_layer(il, il, cur, blocks, nullptr, nullptr, k_edge);
    }

    const int exec_passes = !use_llkv ? hp.n_passes : (llkv_mode_ == 24 ? 1 : std::min(2, hp.n_passes));
    std::map<int, ggml_tensor *> slot_k_cur, slot_v_cur;

    ggml_tensor * prelude = cur;
    const auto prelude_blocks = blocks;
    for (int pass = 0; pass < exec_passes; ++pass) {
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + (ptrdiff_t) prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = hp.core_start; ip < hp.core_end; ++ip) {
            const int il = (pass == 0) ? ip : hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip - hp.core_start);
            ggml_tensor * k_out = nullptr, * v_out = nullptr;
            if (pass == 0) {
                cur = build_one_layer(il, ip, cur, blocks, nullptr, nullptr, k_core,
                                      use_llkv ? &k_out : nullptr, use_llkv ? &v_out : nullptr);
            } else {
                const auto & loop = model_.loop_layers[ip - hp.core_start];
                ggml_tensor * msg = mc.mix(bank, bank_out, loop.msg_query);
                cur = build_one_layer(il, ip, cur, blocks, msg, &loop, k_core,
                                      use_llkv ? &k_out : nullptr, use_llkv ? &v_out : nullptr);
            }
            if (use_llkv && k_out && v_out) {
                slot_k_cur[il] = k_out;
                slot_v_cur[il] = v_out;
            }
        }
    }

    if (use_llkv && exec_passes < hp.n_passes) {
        ggml_tensor * h_norm = ggml_rms_norm(ctx, cur, hp.f_norm_rms_eps);
        ggml_tensor * h_p = ggml_silu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, llkv_fc1_w_, h_norm), llkv_fc1_b_));
        h_p = ggml_silu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, llkv_fc2_w_, h_p), llkv_fc2_b_));
        for (int pass = exec_passes; pass < hp.n_passes; ++pass) {
            for (int ip = hp.core_start; ip < hp.core_end; ++ip) {
                const int il = hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip - hp.core_start);
                const bool is_swa = hp.is_swa(il);
                ggml_tensor * k_idx = is_swa ? cg.inp_k_idx_s : cg.inp_k_idx_f;
                auto it = llkv_targets_.find(il);
                if (it != llkv_targets_.end()) {
                    const auto & lt = it->second;
                    const int64_t n_head_kv = hp.head_kv(il);
                    const int64_t head_dim  = hp.n_embd_head;
                    const int64_t n_embd_kv = head_dim * n_head_kv;
                    ggml_tensor * k_hat = ggml_add(ctx, slot_k_cur[lt.src_slot], ggml_add(ctx, ggml_mul_mat(ctx, lt.wk, h_p), lt.bk));
                    ggml_tensor * v_hat = ggml_add(ctx, slot_v_cur[lt.src_slot], ggml_add(ctx, ggml_mul_mat(ctx, lt.wv, h_p), lt.bv));
                    ggml_tensor * k_3d  = op_clip(ctx, ggml_reshape_3d(ctx, k_hat, head_dim, n_head_kv, n_tokens), nullptr, hp.f_qk_clip);
                    ggml_tensor * v_3d  = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v_hat, head_dim, n_head_kv, n_tokens), hp.f_norm_rms_eps);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_[il], ggml_reshape_2d(ctx, k_3d, n_embd_kv, n_tokens), k_idx));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_[il], ggml_reshape_2d(ctx, v_3d, n_embd_kv, n_tokens), k_idx));
                    auto iq = qsa_k_cache_.find(il);
                    if (iq != qsa_k_cache_.end() && lt.wqsa && lt.bqsa) {
                        ggml_tensor * qsa_k = ggml_add(ctx, ggml_mul_mat(ctx, lt.wqsa, h_p), lt.bqsa);
                        ggml_build_forward_expand(gf, ggml_set_rows(ctx, iq->second, qsa_k, k_idx));
                    }
                } else {
                    const int src_il = (exec_passes == 1) ? ip : (hp.n_phys + (ip - hp.core_start));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_[il], slot_k_cur[src_il], k_idx));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_[il], slot_v_cur[src_il], k_idx));
                }
            }
        }
    }

    for (int il = hp.core_end; il < hp.n_phys; ++il) {
        cur = build_one_layer(il, il, cur, blocks, nullptr, nullptr, k_edge);
    }

    // Final output: depth-mix -> output_norm -> last token (or ALL tokens when all_argmax!) -> lm_head -> softcap -> unpad
    cur = ggml_reshape_2d(ctx, mc.mix(blocks, cur, model_.output_res_query), n_embd, n_tokens);
    cur = op_rms_norm(ctx, cur, model_.output_norm, hp.f_norm_rms_eps);
    const int32_t n_out_tok = all_argmax ? n_tokens : 1;
    if (!all_argmax && n_tokens > 1) {
        cur = ggml_view_2d(ctx, cur, n_embd, 1, cur->nb[1], (n_tokens - 1) * cur->nb[1]);
    }
    cur = ggml_mul_mat(ctx, model_.output, cur);
    ggml_prec_set_acc(cur, GGML_PREC_F32);

    if (hp.f_final_logit_softcapping != 0.0f) {
        const float cap = hp.f_final_logit_softcapping;
        cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / cap)), cap);
    }
    if (n_out_tok == 1) {
        cg.out_logits = ggml_cont(ctx, ggml_view_1d(ctx, cur, hp.n_vocab_unpadded, 0));
    } else {
        cg.out_logits = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_vocab_unpadded, n_out_tok, cur->nb[1], 0));
    }
    ggml_set_output(cg.out_logits);
    ggml_build_forward_expand(gf, cg.out_logits);

    // GPU-side argmax (4*n_out_tok bytes D2H instead of 800 KiB*n_out_tok logits copy!)
    cg.out_argmax = ggml_argmax(ctx, cg.out_logits);
    ggml_set_output(cg.out_argmax);
    ggml_build_forward_expand(gf, cg.out_argmax);

    return true;
}

bool InklingEngine::eval_chunk(const int32_t * tokens, const float * embd, int32_t n_tokens,
                               std::vector<float> * out_logits, int32_t * out_argmax,
                               bool allow_llkv, bool all_argmax) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    const auto & hp = model_.hp();
    if (n_past_ + n_tokens > n_kv_full_) {
        std::fprintf(stderr, "usuzumi-infer: context length exceeded (%d + %d > %d)\n", n_past_, n_tokens, n_kv_full_);
        return false;
    }

    const bool is_embd_in = (embd != nullptr);
    // Speculative verification (all_argmax==true) MUST match exact Decode routing (k_decode + CED) for 100% lossless parity!
    const bool is_prefill = !all_argmax && ((n_tokens > 1) || is_embd_in);
    const int32_t k_edge = is_prefill ? cfg_.topk_prefill : cfg_.topk_decode;
    const int32_t k_core = is_prefill ? cfg_.topk_core    : cfg_.topk_decode;
    const bool use_ced_dyn = (cfg_.ced_native_k > 0) && (cfg_.ced_theta > 0.0f) && (!is_prefill || cfg_.ced_on_prefill);
    const bool use_llkv = allow_llkv && !all_argmax && (llkv_mode_ == 24 || llkv_mode_ == 36) &&
                          (n_tokens >= cfg_.llkv_min_tokens) && !llkv_targets_.empty();

    const int32_t total_after = n_past_ + n_tokens;
    // Leave >=1 unused cell at n_kv_f_view-1 (mask=-inf) so Compact-Gather QSA tail padding never double-counts!
    // For multi-token prefill > 2048, round in 2048-token steps to cut repeated graph rebuilds/gallocr churn by 4-8x!
    const int32_t kv_f_align = (n_tokens > 1 && total_after > 2048) ? 2048 : 256;
    const int32_t n_kv_f_view = std::min(n_kv_full_, pad_up(total_after + 1, kv_f_align));
    const int32_t n_kv_s_view = std::min(n_kv_swa_, pad_up(total_after, 256));

    const bool is_dec = (n_tokens == 1 && !is_embd_in && !all_argmax);
    CachedGraph & cg = is_dec ? decode_graph_ : prefill_graph_;
    ggml_gallocr_t alloc = is_dec ? alloc_decode_ : alloc_prefill_;
    ggml_cgraph *& allocated_gf = is_dec ? decode_allocated_gf_ : prefill_allocated_gf_;

    const bool need_rebuild = (!cg.gf) ||
        (cg.n_tokens != n_tokens) ||
        (cg.n_kv_full_view != n_kv_f_view) ||
        (cg.n_kv_swa_view  != n_kv_s_view) ||
        (cg.k_edge != k_edge) ||
        (cg.k_core != k_core) ||
        (cg.use_ced_dyn != use_ced_dyn) ||
        (cg.use_llkv != use_llkv) ||
        (cg.is_embd_in != is_embd_in) ||
        (cg.all_argmax != all_argmax);

    if (need_rebuild) {
        allocated_gf = nullptr;
        if (!build_graph(cg, n_tokens, n_kv_f_view, n_kv_s_view, k_edge, k_core, use_ced_dyn, use_llkv, is_embd_in, all_argmax)) {
            return false;
        }
    }

    if (allocated_gf != cg.gf) {
        if (!ggml_gallocr_alloc_graph(alloc, cg.gf)) {
            std::fprintf(stderr, "usuzumi-infer: ggml_gallocr_alloc_graph failed\n");
            return false;
        }
        allocated_gf = cg.gf;
    }

    // Fill reusable host staging buffers (zero per-token heap allocation!)
    host_pos_.resize(n_tokens);
    host_k_idx_f_.resize(n_tokens);
    host_k_idx_s_.resize(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        host_pos_[i]     = n_past_ + i;
        host_k_idx_f_[i] = (int64_t)(n_past_ + i);
        host_k_idx_s_[i] = (int64_t)((n_past_ + i) % n_kv_swa_);
    }

    const ggml_fp16_t f16_zero   = f32_to_f16(0.0f);
    const ggml_fp16_t f16_neginf = f32_to_f16(-INFINITY);

    host_mask_f_.assign((size_t) n_kv_f_view * n_tokens, f16_neginf);
    host_rel_f_.assign ((size_t) n_kv_f_view * n_tokens, hp.n_relative_extent);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t qpos = n_past_ + i;
        ggml_fp16_t * mrow = host_mask_f_.data() + (size_t) i * n_kv_f_view;
        int32_t     * rrow = host_rel_f_.data()  + (size_t) i * n_kv_f_view;
        for (int j = 0; j <= qpos; ++j) {
            mrow[j] = f16_zero;
            int32_t dist = qpos - j;
            rrow[j] = (dist >= 0 && dist < hp.n_relative_extent) ? dist : hp.n_relative_extent;
        }
    }

    host_swa_cell_pos_.assign(n_kv_s_view, -1);
    const int32_t swa_start_pos = std::max(0, total_after - n_kv_swa_);
    for (int32_t p = swa_start_pos; p < total_after; ++p) {
        int32_t cell = p % n_kv_swa_;
        if (cell < n_kv_s_view) host_swa_cell_pos_[cell] = p;
    }

    host_mask_s_.assign((size_t) n_kv_s_view * n_tokens, f16_neginf);
    host_rel_s_.assign ((size_t) n_kv_s_view * n_tokens, hp.n_swa);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t qpos = n_past_ + i;
        ggml_fp16_t * mrow = host_mask_s_.data() + (size_t) i * n_kv_s_view;
        int32_t     * rrow = host_rel_s_.data()  + (size_t) i * n_kv_s_view;
        for (int j = 0; j < n_kv_s_view; ++j) {
            int32_t kpos = host_swa_cell_pos_[j];
            if (kpos >= 0 && kpos <= qpos) {
                int32_t dist = qpos - kpos;
                if (dist < hp.n_swa) {
                    mrow[j] = f16_zero;
                    rrow[j] = dist;
                }
            }
        }
    }
    auto t1 = Clock::now();

    if (is_embd_in) {
        ggml_backend_tensor_set_async(backend_main_, cg.inp_embd, embd, 0, (size_t) n_tokens * hp.n_embd * sizeof(float));
    } else {
        ggml_backend_tensor_set_async(backend_main_, cg.inp_tokens, tokens, 0, (size_t) n_tokens * sizeof(int32_t));
    }
    ggml_backend_tensor_set_async(backend_main_, cg.inp_pos,     host_pos_.data(),    0, host_pos_.size() * sizeof(int32_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_k_idx_f, host_k_idx_f_.data(),0, host_k_idx_f_.size() * sizeof(int64_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_k_idx_s, host_k_idx_s_.data(),0, host_k_idx_s_.size() * sizeof(int64_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_mask_f,  host_mask_f_.data(), 0, host_mask_f_.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_mask_s,  host_mask_s_.data(), 0, host_mask_s_.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_rel_f,   host_rel_f_.data(),  0, host_rel_f_.size() * sizeof(int32_t));
    ggml_backend_tensor_set_async(backend_main_, cg.inp_rel_s,   host_rel_s_.data(),  0, host_rel_s_.size() * sizeof(int32_t));
    if (cg.inp_qsa_pool_idxs && cg.inp_qsa_pool_mask && cg.inp_qsa_tail_idxs) {
        std::vector<int32_t> q_pidx, q_tidx;
        std::vector<ggml_fp16_t> q_pmask;
        fill_qsa_host_inputs(n_tokens, n_kv_f_view, &q_pidx, q_pmask, q_tidx);
        ggml_backend_tensor_set_async(backend_main_, cg.inp_qsa_pool_idxs, q_pidx.data(),  0, q_pidx.size() * sizeof(int32_t));
        ggml_backend_tensor_set_async(backend_main_, cg.inp_qsa_pool_mask, q_pmask.data(), 0, q_pmask.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set_async(backend_main_, cg.inp_qsa_tail_idxs, q_tidx.data(),  0, q_tidx.size() * sizeof(int32_t));
    }
    auto t2 = Clock::now();

    if (ggml_backend_graph_compute(backend_main_, cg.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "usuzumi-infer: graph compute failed\n");
        return false;
    }
    auto t3 = Clock::now();

    if (out_logits) {
        out_logits->resize((size_t) hp.n_vocab_unpadded);
        ggml_backend_tensor_get(cg.out_logits, out_logits->data(), 0, (size_t) hp.n_vocab_unpadded * sizeof(float));
    }
    if (out_argmax) {
        const size_t cnt = all_argmax ? (size_t) n_tokens : 1;
        ggml_backend_tensor_get(cg.out_argmax, out_argmax, 0, cnt * sizeof(int32_t));
    }
    auto t4 = Clock::now();

    if (cfg_.profile_ops && is_dec) {
        prof_prep_us_ += std::chrono::duration<double, std::micro>(t1 - t0).count();
        prof_h2d_us_  += std::chrono::duration<double, std::micro>(t2 - t1).count();
        prof_gpu_us_  += std::chrono::duration<double, std::micro>(t3 - t2).count();
        prof_d2h_us_  += std::chrono::duration<double, std::micro>(t4 - t3).count();
        prof_steps_   += 1;
        prof_nodes_    = ggml_graph_n_nodes(cg.gf);
    }

    n_past_ += n_tokens;
    if (!qsa_layers_.empty() && (n_past_ / 4) > qsa_pooled_blocks_) {
        update_qsa_pooled_blocks(qsa_pooled_blocks_, n_past_ / 4);
    }
    return true;
}

void InklingEngine::free_layered_decode_graphs() {
#ifdef USUZUMI_USE_CUDA
    if (super_cuda_graph_) {
        usuzumi_cuda_graph_destroy(super_cuda_graph_);
        super_cuda_graph_ = nullptr;
    }
    super_graph_warmup_ = 0;
#endif
    dec_pre_mg_.free_mg();
    dec_post_mg_.free_mg();
    for (auto & mg : dec_attn_mgs_) mg.free_mg();
    dec_attn_mgs_.clear();
    for (auto & mg : dec_moe_mgs_) mg.free_mg();
    dec_moe_mgs_.clear();
    dev_moe_ids_ = dev_moe_wts_ = nullptr;
    if (dec_inp_buf_) { ggml_backend_buffer_free(dec_inp_buf_); dec_inp_buf_ = nullptr; }
    if (dec_inp_ctx_) { ggml_free(dec_inp_ctx_); dec_inp_ctx_ = nullptr; }
    dec_layered_kv_f_ = dec_layered_kv_s_ = 0;
    dec_mask_synced_pos_ = -1;
}

bool InklingEngine::rebuild_layered_decode_graphs(int32_t n_kv_f_view, int32_t n_kv_s_view) {
    free_layered_decode_graphs();
    dec_layered_kv_f_ = n_kv_f_view;
    dec_layered_kv_s_ = n_kv_s_view;

    const auto & hp = model_.hp();
    const int64_t n_embd = hp.n_embd;
    const int64_t n_conv = hp.n_shortconv_l_cache;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_main_);

    // Shared device inputs for all 48 decode layers (only 1 H2D upload per token instead of 144!)
    {
        ggml_init_params p = { ggml_tensor_overhead() * 24, nullptr, true };
        dec_inp_ctx_ = ggml_init(p);
        dev_inp_tok_ = ggml_new_tensor_1d(dec_inp_ctx_, GGML_TYPE_I32, 1);
        dev_inp_pos_ = ggml_new_tensor_1d(dec_inp_ctx_, GGML_TYPE_I32, 1);
        dev_k_idx_f_ = ggml_new_tensor_1d(dec_inp_ctx_, GGML_TYPE_I64, 1);
        dev_k_idx_s_ = ggml_new_tensor_1d(dec_inp_ctx_, GGML_TYPE_I64, 1);
        dev_mask_f_  = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_F16, n_kv_f_view, 1);
        dev_mask_s_  = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_F16, n_kv_s_view, 1);
        dev_rel_f_   = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_I32, n_kv_f_view, 1);
        dev_rel_s_   = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_I32, n_kv_s_view, 1);
        dev_qsa_pool_idxs_ = dev_qsa_pool_mask_ = dev_qsa_tail_idxs_ = nullptr;
        dev_moe_ids_ = dev_moe_wts_ = nullptr;
        const int32_t qsa_thresh = (cfg_.qsa_min_ctx > 0) ? cfg_.qsa_min_ctx : std::max<int32_t>(cfg_.qsa_budget * 4, 24576);
        if (!qsa_layers_.empty() && n_kv_f_view > qsa_thresh) {
            const int32_t n_pool = n_kv_f_view / 4;
            dev_qsa_pool_idxs_ = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_I32, 4, n_pool);
            dev_qsa_pool_mask_ = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_F16, n_pool, 1);
            dev_qsa_tail_idxs_ = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_I32, 4, 1);
            std::fprintf(stderr, "[usuzumi-infer] QSA active (layered, mode=compact-gather, n_kv=%d, n_pool=%d, budget=%d)\n",
                n_kv_f_view, n_pool, cfg_.qsa_budget);
        }
        if (expert_cache_.is_gpu_tier1()) {
            const int32_t k_dec = std::clamp<int32_t>(cfg_.topk_decode, 1, hp.n_expert);
            dev_moe_ids_ = ggml_new_tensor_2d(dec_inp_ctx_, GGML_TYPE_I32, k_dec, 1);
            dev_moe_wts_ = ggml_new_tensor_3d(dec_inp_ctx_, GGML_TYPE_F32, 1, k_dec, 1);
        }
        dec_inp_buf_ = ggml_backend_alloc_ctx_tensors(dec_inp_ctx_, backend_main_);
        if (!dec_inp_buf_) return false;
        // Upload constant pool_idxs [0,1,2,3, 4,5,6,7, ...] ONCE on graph build (0 bytes H2D per decode token!)
        if (dev_qsa_pool_idxs_) {
            const int32_t n_pool = n_kv_f_view / 4;
            std::vector<int32_t> pidx((size_t) 4 * n_pool);
            for (int32_t i = 0; i < 4 * n_pool; ++i) pidx[(size_t) i] = i;
            ggml_backend_tensor_set(dev_qsa_pool_idxs_, pidx.data(), 0, pidx.size() * sizeof(int32_t));
        }
    }

    auto slice1 = [&](ggml_context * ctx, ggml_tensor * t) -> ggml_tensor * {
        return ggml_view_2d(ctx, t, n_embd, 1, t->nb[1], 0);
    };

    // 1) Pre-graph
    {
        const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
        dec_pre_mg_.ctx   = ggml_init({ sz, nullptr, true });
        dec_pre_mg_.gf    = ggml_new_graph_custom(dec_pre_mg_.ctx, 128, false);
        dec_pre_mg_.alloc = ggml_gallocr_new(buft);
        ggml_context * ctx = dec_pre_mg_.ctx;
        ggml_cgraph  * gf  = dec_pre_mg_.gf;

        ggml_tensor * cur = op_rms_norm(ctx, ggml_get_rows(ctx, model_.tok_embd, dev_inp_tok_), model_.tok_norm, hp.f_norm_rms_eps);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, cur, slice1(ctx, act_cur_)));

        ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, dev_inp_pos_, GGML_TYPE_F32), 1.0f, 1.0f);
        tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / (float) hp.n_log_scale_floor), 1.0f, INFINITY));
        tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, hp.f_log_scale_alpha, 1.0f), 1, 1, 1);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, tau, ggml_view_3d(ctx, act_tau_, 1, 1, 1, act_tau_->nb[1], act_tau_->nb[2], 0)));
        if (!ggml_gallocr_alloc_graph(dec_pre_mg_.alloc, gf)) return false;
    }

    // 2) 48 virtual layer Attention + DepthMix + LoopCtrl + ffn_norm micro-graphs (each cached & CUDA-Graph eligible!)
    struct VSpec { int il, ip, pass; };
    std::vector<VSpec> sched;
    sched.reserve(hp.n_layer);
    for (int il = 0; il < hp.core_start; ++il) sched.push_back({il, il, -1});
    for (int pass = 0; pass < hp.n_passes; ++pass) {
        for (int ip = hp.core_start; ip < hp.core_end; ++ip) {
            int il = (pass == 0) ? ip : hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip - hp.core_start);
            sched.push_back({il, ip, pass});
        }
    }
    for (int il = hp.core_end; il < hp.n_phys; ++il) sched.push_back({il, il, -1});

    dec_attn_mgs_.resize(sched.size());
    dec_layer_meta_.assign(sched.size(), DecLayerCtrlMeta{});
    int n_blocks = 0, n_pre_blocks = 0, n_bank = 0;

    for (size_t v = 0; v < sched.size(); ++v) {
        const int il   = sched[v].il;
        const int ip   = sched[v].ip;
        const int pass = sched[v].pass;
        const auto & L = model_.layers[ip];

        auto & mg = dec_attn_mgs_[v];
        const size_t sz = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false);
        mg.ctx   = ggml_init({ sz, nullptr, true });
        mg.gf    = ggml_new_graph_custom(mg.ctx, 512, false);
        mg.alloc = ggml_gallocr_new(buft);
        ggml_context * ctx = mg.ctx;
        ggml_cgraph  * gf  = mg.gf;

        // Helper: depth-mix using pre-RMSNormed persistent stack (eliminates 164 rms_norm + 91 concat kernels/token!
        // Matches ggml_cuda_try_fuse_depth_mix pattern 100% identically!)
        auto mix_pre_stack = [&](ggml_tensor * pre_stack, ggml_tensor * cur_vec, ggml_tensor * query) -> ggml_tensor * {
            ggml_tensor * cur_n = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, cur_vec, n_embd, 1, 1), 1e-6f);
            ggml_tensor * states = pre_stack ? ggml_concat(ctx, pre_stack, cur_n, 1) : cur_n;
            ggml_tensor * scores = ggml_mul_mat(ctx, states, query);
            scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt((float) n_embd), 0.0f);
            return ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
        };

        const LoopLayerWeights * loop = (pass > 0) ? &model_.loop_layers[ip - hp.core_start] : nullptr;
        const bool is_swa = hp.is_swa(il);
#ifdef USUZUMI_USE_CUDA
        const bool use_cuda_ctrl    = using_cuda_ops_ && (loop != nullptr) && (loop->ctrl_gf[0] != nullptr) && (L.attn_res_query != nullptr);
        const bool use_cuda_swa_pre = false; // ggml-cuda fused depth_mix_f32_reg288_f4 is single-kernel for n_q=1 (103.7 t/s!)
#else
        const bool use_cuda_ctrl    = false;
        const bool use_cuda_swa_pre = false;
#endif
        auto & meta = dec_layer_meta_[v];
        meta.use_cuda_ctrl    = use_cuda_ctrl;
        meta.use_cuda_swa_pre = use_cuda_swa_pre;
        meta.pass             = pass;

        // Fuse pass-boundary copies directly into this layer's micro-graph (or CUDA D2D before fused pre-ctrl!)
        if (pass == 0 && ip == hp.core_start) {
            n_pre_blocks = n_blocks;
            if (use_cuda_swa_pre) {
                meta.save_prelude = true;
            } else {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, slice1(ctx, act_cur_), slice1(ctx, act_prelude_)));
            }
        } else if (pass > 0 && ip == hp.core_start) {
            n_bank = n_blocks - (n_pre_blocks + 1);
            meta.is_pass_boundary = true;
            meta.n_pre_blocks     = n_pre_blocks;
            if (!use_cuda_ctrl) {
                if (n_bank > 0) {
                    ggml_tensor * src_bank = ggml_view_3d(ctx, act_block_stack_, n_embd, n_bank, 1,
                        act_block_stack_->nb[1], act_block_stack_->nb[2], (size_t)(n_pre_blocks + 1) * act_block_stack_->nb[1]);
                    ggml_tensor * dst_bank = ggml_view_3d(ctx, act_bank_stack_, n_embd, n_bank, 1,
                        act_bank_stack_->nb[1], act_bank_stack_->nb[2], 0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, src_bank, dst_bank));
                }
                ggml_build_forward_expand(gf, ggml_cpy(ctx, slice1(ctx, act_cur_), slice1(ctx, act_bank_out_)));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, slice1(ctx, act_prelude_), slice1(ctx, act_cur_)));
            }
            n_blocks = n_pre_blocks;
        }
        meta.n_blocks_in = n_blocks;
        meta.n_bank_in   = n_bank;

        const int64_t n_head    = hp.head(il);
        const int64_t n_head_kv = hp.head_kv(il);
        const int64_t head_dim  = hp.n_embd_head;
        const int64_t n_embd_kv = head_dim * n_head_kv;
        const int32_t n_kv_view = is_swa ? n_kv_s_view : n_kv_f_view;

        ggml_tensor * cur_t = slice1(ctx, act_cur_);
        ggml_tensor * tau_t = ggml_view_3d(ctx, act_tau_, 1, 1, 1, act_tau_->nb[1], act_tau_->nb[2], 0);
        ggml_tensor * block_stack_view = (n_blocks > 0)
            ? ggml_view_3d(ctx, act_block_stack_, n_embd, n_blocks, 1, act_block_stack_->nb[1], act_block_stack_->nb[2], 0)
            : nullptr;

        ggml_tensor * messages = nullptr;
        if (loop && !use_cuda_ctrl) {
            ggml_tensor * bank_stack_view = (n_bank > 0)
                ? ggml_view_3d(ctx, act_bank_stack_, n_embd, n_bank, 1, act_bank_stack_->nb[1], act_bank_stack_->nb[2], 0)
                : nullptr;
            messages = mix_pre_stack(bank_stack_view, slice1(ctx, act_bank_out_), loop->msg_query);
        }
        auto get_msg = [&](int ctrl) {
            return ggml_reshape_2d(ctx, ggml_cont(ctx,
                ggml_view_3d(ctx, messages, 1, n_embd, 1, messages->nb[1], messages->nb[2], ctrl * messages->nb[0])),
                n_embd, 1);
        };

        ggml_tensor * inpSA = cur_t;
        ggml_tensor * inputs[3] = {cur_t, cur_t, cur_t};
        ggml_tensor * qsa_feat = nullptr;
        if (use_cuda_ctrl) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_view_2d(ctx, act_qkv_in_, n_embd, 1, act_qkv_in_->nb[1], (size_t) j * act_qkv_in_->nb[1]);
            }
            if (!is_swa && !qsa_layers_.empty()) {
                qsa_feat = slice1(ctx, act_qsa_feat_); // pre-norm inputs[0] captured at 0 cost by fused F16 loop_ctrl!
            }
        } else if (use_cuda_swa_pre) {
            inputs[0] = ggml_view_2d(ctx, act_qkv_in_, n_embd, 1, act_qkv_in_->nb[1], 0);
            inputs[1] = inputs[2] = inputs[0]; // preserves w_qkv_pack single GEMV!
        } else {
            if (L.attn_res_query) {
                ggml_tensor * mixed = mix_pre_stack(block_stack_view, cur_t, L.attn_res_query);
                if (is_swa) {
                    inputs[0] = ggml_reshape_2d(ctx, ggml_cont(ctx,
                        ggml_view_3d(ctx, mixed, 1, n_embd, 1, mixed->nb[1], mixed->nb[2], 0)), n_embd, 1);
                    inputs[1] = inputs[2] = inputs[0];
                } else {
                    for (int j = 0; j < 3; ++j) {
                        inputs[j] = ggml_reshape_2d(ctx, ggml_cont(ctx,
                            ggml_view_3d(ctx, mixed, 1, n_embd, 1, mixed->nb[1], mixed->nb[2], j * mixed->nb[0])),
                            n_embd, 1);
                    }
                }
            }
            if (messages) {
                for (int j = 0; j < 3; ++j) inputs[j] = op_control(ctx, inputs[j], get_msg(j), *loop, j, n_embd, 1);
            }
            if (!is_swa && !qsa_layers_.empty()) qsa_feat = inputs[0];
            if (is_swa && messages) {
                for (int j = 0; j < 3; ++j) inputs[j] = op_rms_norm(ctx, inputs[j], L.attn_norm, hp.f_norm_rms_eps);
            } else if (is_swa) {
                inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_norm, hp.f_norm_rms_eps);
                inputs[1] = inputs[2] = inputs[0];
            } else {
                inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_q_inp_norm, hp.f_norm_rms_eps);
                inputs[1] = op_rms_norm(ctx, inputs[1], L.attn_k_inp_norm, hp.f_norm_rms_eps);
                inputs[2] = op_rms_norm(ctx, inputs[2], L.attn_v_inp_norm, hp.f_norm_rms_eps);
            }
        }

        ggml_tensor * Qcur = nullptr, * gate_pre = nullptr, * Rcur = nullptr, * sinks_q = nullptr;
        ggml_tensor * K_lin = nullptr, * V_lin = nullptr;
        if (L.w_qkv_pack && inputs[0] == inputs[1] && inputs[1] == inputs[2]) {
            ggml_tensor * qkvp = ggml_mul_mat(ctx, L.w_qkv_pack, inputs[0]);
            auto sl = [&](int64_t off, int64_t nr) {
                return ggml_view_2d(ctx, qkvp, nr, 1, qkvp->nb[1], off * qkvp->nb[0]);
            };
            Qcur     = sl(L.q_pack_off_q, L.q_pack_n_q);
            gate_pre = (L.q_pack_off_gate >= 0) ? sl(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
            if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                sinks_q = sl(L.q_pack_off_sink, L.q_pack_n_sink);
            } else if (L.q_pack_off_rel >= 0) {
                Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
            } else {
                op_rel_sink(ctx, L, inputs[0], 1, Rcur, sinks_q);
            }
            K_lin    = sl(L.qkv_pack_off_k, L.qkv_pack_n_k);
            V_lin    = sl(L.qkv_pack_off_v, L.qkv_pack_n_v);
        } else {
            if (L.w_q_pack) {
                ggml_tensor * qp = ggml_mul_mat(ctx, L.w_q_pack, inputs[0]);
                auto sl = [&](int64_t off, int64_t nr) {
                    return ggml_view_2d(ctx, qp, nr, 1, qp->nb[1], off * qp->nb[0]);
                };
                Qcur     = sl(L.q_pack_off_q, L.q_pack_n_q);
                gate_pre = (L.q_pack_off_gate >= 0) ? sl(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                    Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = sl(L.q_pack_off_sink, L.q_pack_n_sink);
                } else if (L.q_pack_off_rel >= 0) {
                    Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
                } else {
                    op_rel_sink(ctx, L, inputs[0], 1, Rcur, sinks_q);
                }
            } else {
                Qcur     = ggml_mul_mat(ctx, L.wq, inputs[0]);
                gate_pre = ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                op_rel_sink(ctx, L, inputs[0], 1, Rcur, sinks_q);
            }

            if (L.w_kv_pack && inputs[1] == inputs[2]) {
                ggml_tensor * kvp = ggml_mul_mat(ctx, L.w_kv_pack, inputs[1]);
                K_lin = ggml_view_2d(ctx, kvp, L.kv_pack_n_k, 1, kvp->nb[1], L.kv_pack_off_k * kvp->nb[0]);
                V_lin = ggml_view_2d(ctx, kvp, L.kv_pack_n_v, 1, kvp->nb[1], L.kv_pack_off_v * kvp->nb[0]);
            } else {
                K_lin = ggml_mul_mat(ctx, L.wk, inputs[1]);
                V_lin = ggml_mul_mat(ctx, L.wv, inputs[2]);
            }
        }

        ggml_tensor * Kcur = op_convolve(ctx, gf, K_lin, L.attn_k_conv,
            is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_k_conv_proj, inputs[1]),
            sconv_state_[il], 0, n_conv, 1);
        ggml_tensor * Vcur = op_convolve(ctx, gf, V_lin, L.attn_v_conv,
            is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_v_conv_proj, inputs[2]),
            sconv_state_[il], n_embd_kv, n_conv, 1);

        Qcur = op_clip(ctx, ggml_reshape_3d(ctx, Qcur, head_dim, n_head, 1), L.attn_q_clip, hp.f_qk_clip);
        Kcur = op_clip(ctx, ggml_reshape_3d(ctx, Kcur, head_dim, n_head_kv, 1), nullptr, hp.f_qk_clip);
        Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, head_dim, n_head_kv, 1), hp.f_norm_rms_eps);
        Rcur = op_clip(ctx, ggml_reshape_3d(ctx, Rcur, hp.n_relative, n_head, 1), L.attn_rel_clip, hp.f_relative_clip);
        if (!is_swa) {
            Qcur = ggml_mul(ctx, Qcur, tau_t);
            Rcur = ggml_mul(ctx, Rcur, tau_t);
        }

        ggml_tensor * k_idx_t = is_swa ? dev_k_idx_s_ : dev_k_idx_f_;
        ggml_tensor * mask_t  = is_swa ? dev_mask_s_  : dev_mask_f_;
        ggml_tensor * rel_t   = is_swa ? dev_rel_s_   : dev_rel_f_;

        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_[il], ggml_reshape_2d(ctx, Kcur, n_embd_kv, 1), k_idx_t));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_[il], ggml_reshape_2d(ctx, Vcur, n_embd_kv, 1), k_idx_t));

        ggml_tensor * K_all = ggml_view_3d(ctx, k_cache_[il], head_dim, n_head_kv, n_kv_view,
                                           ggml_row_size(cfg_.kv_type, head_dim), k_cache_[il]->nb[1], 0);
        ggml_tensor * V_all = ggml_view_3d(ctx, v_cache_[il], head_dim, n_head_kv, n_kv_view,
                                           ggml_row_size(cfg_.kv_type, head_dim), v_cache_[il]->nb[1], 0);
        ggml_tensor * Q_fa = ggml_permute(ctx, Qcur,  0, 2, 1, 3);
        ggml_tensor * K_fa = ggml_permute(ctx, K_all, 0, 2, 1, 3);
        ggml_tensor * V_fa = ggml_permute(ctx, V_all, 0, 2, 1, 3);

        ggml_tensor * table = ggml_mul_mat(ctx, L.attn_rel_bias, Rcur);
        table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks_q, 1, n_head, 1));
        ggml_tensor * zero_s = ggml_view_1d(ctx, zero_sinks_t_, n_head, 0);

        ggml_tensor * attn = nullptr;
        QsaCompactAttn qca;
        if (!is_swa && qsa_feat &&
            build_qsa_compact_attn(ctx, gf, il, n_kv_f_view, head_dim, n_head_kv,
                                   qsa_feat, dev_k_idx_f_, dev_mask_f_, dev_rel_f_,
                                   dev_qsa_pool_idxs_, dev_qsa_pool_mask_, dev_qsa_tail_idxs_, qca)) {
            // Compact-Gather QSA: dense FlashAttention over ONLY M <= qsa_budget tokens (O(1) at 96K/256K/1M!)
            attn = op_flash_or_std_attn(ctx, backend_main_, Q_fa, qca.K_fa, qca.V_fa, qca.mask_c,
                                        table, qca.rel_c, zero_s, head_dim, n_head, 1, 0);
        } else {
            attn = op_flash_or_std_attn(ctx, backend_main_, Q_fa, K_fa, V_fa, mask_t,
                                        table, rel_t, zero_s, head_dim, n_head, 1, 0);
        }

        attn = ggml_reshape_2d(ctx, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
        attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_pre));
        ggml_tensor * h = op_convolve(ctx, gf, ggml_mul_mat(ctx, L.wo, attn), L.attn_post_conv, nullptr,
                                      sconv_state_[il], 2 * n_embd_kv, n_conv, 1);

        ggml_tensor * stack_for_ffn = block_stack_view;
        if (ip % hp.attn_res_block_size == 0) {
            ggml_tensor * norm_inpSA = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, inpSA, n_embd, 1, 1), 1e-6f);
            ggml_tensor * dst_slot = ggml_view_3d(ctx, act_block_stack_, n_embd, 1, 1,
                act_block_stack_->nb[1], act_block_stack_->nb[2], (size_t) n_blocks * act_block_stack_->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, norm_inpSA, dst_slot));
            stack_for_ffn = block_stack_view ? ggml_concat(ctx, block_stack_view, norm_inpSA, 1) : norm_inpSA;
            n_blocks++;
        } else {
            h = ggml_add(ctx, inpSA, h);
            ggml_build_forward_expand(gf, h);
        }
        ggml_build_forward_expand(gf, ggml_cpy(ctx, h, slice1(ctx, act_ffn_inp_)));
        meta.n_blocks_ffn = n_blocks;
#ifdef USUZUMI_USE_CUDA
        const bool use_cuda_ffn_mix = using_cuda_ops_;
#else
        const bool use_cuda_ffn_mix = false;
#endif
        meta.use_cuda_ffn_mix = use_cuda_ffn_mix;
        if (!use_cuda_ffn_mix) {
            ggml_tensor * mh = ggml_reshape_2d(ctx, mix_pre_stack(stack_for_ffn, h, L.ffn_res_query), n_embd, 1);
            if (!use_cuda_ctrl) {
                if (messages) mh = op_control(ctx, mh, get_msg(3), *loop, 3, n_embd, 1);
                mh = op_rms_norm(ctx, mh, L.ffn_norm, hp.f_norm_rms_eps);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, mh, slice1(ctx, act_moe_in_)));
        }

        if (!ggml_gallocr_alloc_graph(mg.alloc, gf)) return false;
    }

    // 2b) Pre-built Zero-Copy GPU Tier-1 MoE Decode Micro-Graphs [48] (Vulkan / Metal / non-CUDA GPU!)
    // Eliminates ALL 48x/tok graph rebuilds, gallocr churn, and 336 MiB/tok expert staging copies!
    if (expert_cache_.is_gpu_tier1() && dev_moe_ids_ && dev_moe_wts_) {
        const int32_t k_dec = std::clamp<int32_t>(cfg_.topk_decode, 1, hp.n_expert);
        dec_moe_mgs_.resize(sched.size());
        for (size_t v = 0; v < sched.size(); ++v) {
            const int il = sched[v].il;
            const int ip = sched[v].ip;
            const auto & L = model_.layers[ip];
            const int64_t n_ff = hp.ff_exp(il);
            const int64_t n_embd_kv = hp.embd_k_gqa(il);

            auto & mg = dec_moe_mgs_[v];
            const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
            mg.ctx   = ggml_init({ sz, nullptr, true });
            mg.gf    = ggml_new_graph_custom(mg.ctx, 128, false);
            mg.alloc = ggml_gallocr_new(buft);
            ggml_context * ctx = mg.ctx;
            ggml_cgraph  * gf  = mg.gf;

            ggml_tensor * w_gu = expert_cache_.gpu_gu_tensor(ip);
            ggml_tensor * w_dn = expert_cache_.gpu_dn_tensor(ip);
            ggml_tensor * h_3d = ggml_reshape_3d(ctx, slice1(ctx, act_moe_in_), n_embd, 1, 1);
            ggml_tensor * gate_up = ggml_mul_mat_id(ctx, w_gu, h_3d, dev_moe_ids_);
            ggml_tensor * gate_t  = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], 1, gate_up->nb[1], gate_up->nb[2], 0);
            ggml_tensor * up_t    = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], 1, gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            ggml_tensor * act     = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
            act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate_t));
            if (hp.situ_linear_beta > 0.0f) {
                up_t = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
            }
            ggml_tensor * exp_out = ggml_mul(ctx, ggml_mul_mat_id_ext(ctx, w_dn, ggml_mul(ctx, act, up_t), dev_moe_ids_, expert_cache_.gpu_dn_scale_ones(ip), nullptr), dev_moe_wts_);
            ggml_tensor * moe_sum = ggml_view_2d(ctx, exp_out, n_embd, 1, exp_out->nb[2], 0);
            for (int k = 1; k < k_dec; ++k) {
                moe_sum = ggml_add(ctx, moe_sum, ggml_view_2d(ctx, exp_out, n_embd, 1, exp_out->nb[2], k * exp_out->nb[1]));
            }
            ggml_tensor * h_conv = op_convolve(ctx, gf, moe_sum, L.ffn_post_conv, nullptr,
                                               sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, 1);
            ggml_tensor * h_out  = ggml_add(ctx, slice1(ctx, act_ffn_inp_), h_conv);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, h_out, slice1(ctx, act_cur_)));
            if (!ggml_gallocr_alloc_graph(mg.alloc, gf)) return false;
        }
    }

    // 3) Post-graph
    {
        dec_post_n_blocks_ = n_blocks;
#ifdef USUZUMI_USE_CUDA
        dec_post_cuda_fused_ = using_cuda_ops_;
#else
        dec_post_cuda_fused_ = false;
#endif
        const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
        dec_post_mg_.ctx   = ggml_init({ sz, nullptr, true });
        dec_post_mg_.gf    = ggml_new_graph_custom(dec_post_mg_.ctx, 128, false);
        dec_post_mg_.alloc = ggml_gallocr_new(buft);
        ggml_context * ctx = dec_post_mg_.ctx;
        ggml_cgraph  * gf  = dec_post_mg_.gf;

        if (dec_post_cuda_fused_) {
            // Fused CUDA Post-graph: depth-mix+output_norm runs via usuzumi_cuda_depth_mix_rmsnorm_1q into act_moe_in_,
            // then this 1-node micrograph executes ONLY the LM-Head GEMV; greedy argmax runs via 1-kernel usuzumi_cuda_argmax_f32
            // (eliminates 9 depth-mix/norm nodes + 5 softcap/unpad/argmax nodes & 4 MiB DRAM roundtrip per token!).
            ggml_tensor * cur = ggml_mul_mat(ctx, model_.output, slice1(ctx, act_moe_in_));
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            dec_post_mg_.out_logits = cur; // [n_vocab_padded, 1] raw pre-softcap logits
            ggml_set_output(dec_post_mg_.out_logits);
            ggml_build_forward_expand(gf, dec_post_mg_.out_logits);
            dec_post_mg_.out_argmax = nullptr;
        } else {
            ggml_tensor * post_stack = (n_blocks > 0)
                ? ggml_view_3d(ctx, act_block_stack_, n_embd, n_blocks, 1, act_block_stack_->nb[1], act_block_stack_->nb[2], 0)
                : nullptr;
            ggml_tensor * cur_n = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, slice1(ctx, act_cur_), n_embd, 1, 1), 1e-6f);
            ggml_tensor * states = post_stack ? ggml_concat(ctx, post_stack, cur_n, 1) : cur_n;
            ggml_tensor * scores = ggml_mul_mat(ctx, states, model_.output_res_query);
            scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt((float) n_embd), 0.0f);
            ggml_tensor * cur = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states))), n_embd, 1);
            cur = op_rms_norm(ctx, cur, model_.output_norm, hp.f_norm_rms_eps);
            cur = ggml_mul_mat(ctx, model_.output, cur);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            if (hp.f_final_logit_softcapping != 0.0f) {
                const float cap = hp.f_final_logit_softcapping;
                cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / cap)), cap);
            }
            dec_post_mg_.out_logits = ggml_cont(ctx, ggml_view_1d(ctx, cur, hp.n_vocab_unpadded, 0));
            ggml_set_output(dec_post_mg_.out_logits);
            ggml_build_forward_expand(gf, dec_post_mg_.out_logits);
            dec_post_mg_.out_argmax = ggml_argmax(ctx, dec_post_mg_.out_logits);
            ggml_set_output(dec_post_mg_.out_argmax);
            ggml_build_forward_expand(gf, dec_post_mg_.out_argmax);
        }
        if (!ggml_gallocr_alloc_graph(dec_post_mg_.alloc, gf)) return false;
    }

#ifdef USUZUMI_USE_CUDA
    // For full-VRAM resident fused-MoE mode, disable ggml-cuda's 50-piece inner graphs so our single
    // 1-launch Super CUDA Graph captures ALL 48L (Attention + Evolved 1-Pass CED Router + Direct-Q8_1 MoE + LM-Head)!
    if (using_cuda_ops_ && cfg_.vram_cache_mib == 0) {
        if (ggml_graph_n_nodes(dec_pre_mg_.gf) > 0) {
            usuzumi_cuda_disable_ggml_graph_for(backend_main_, ggml_graph_node(dec_pre_mg_.gf, 0));
        }
        for (auto & mg : dec_attn_mgs_) {
            if (ggml_graph_n_nodes(mg.gf) > 0) {
                usuzumi_cuda_disable_ggml_graph_for(backend_main_, ggml_graph_node(mg.gf, 0));
            }
        }
        if (ggml_graph_n_nodes(dec_post_mg_.gf) > 0) {
            usuzumi_cuda_disable_ggml_graph_for(backend_main_, ggml_graph_node(dec_post_mg_.gf, 0));
        }
    }
#endif

    return true;
}

bool InklingEngine::eval_chunk_layered(const int32_t * tokens, const float * embd, int32_t n_tokens,
                                       std::vector<float> * out_logits, int32_t * out_argmax,
                                       bool allow_llkv, bool all_argmax) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    const auto & hp = model_.hp();
    if (n_past_ + n_tokens > n_kv_full_) {
        std::fprintf(stderr, "usuzumi-infer: context length exceeded (%d + %d > %d)\n", n_past_, n_tokens, n_kv_full_);
        return false;
    }

    const bool is_embd_in = (embd != nullptr);
    const bool is_prefill = !all_argmax && ((n_tokens > 1) || is_embd_in);
    const int32_t k_edge = is_prefill ? cfg_.topk_prefill : cfg_.topk_decode;
    const int32_t k_core = is_prefill ? cfg_.topk_core    : cfg_.topk_decode;
    const bool use_ced_dyn = (cfg_.ced_native_k > 0) && (cfg_.ced_theta > 0.0f) && (!is_prefill || cfg_.ced_on_prefill);
    const float active_theta = use_ced_dyn ? cfg_.ced_theta : 0.0f;

    const int32_t total_after = n_past_ + n_tokens;
    // Leave >=1 unused cell at n_kv_f_view-1 (mask=-inf) so Compact-Gather QSA tail padding never double-counts!
    // For multi-token prefill > 2048, round in 2048-token steps to cut repeated graph rebuilds/gallocr churn by 4-8x!
    const int32_t kv_f_align = (n_tokens > 1 && total_after > 2048) ? 2048 : 256;
    const int32_t n_kv_f_view = std::min(n_kv_full_, pad_up(total_after + 1, kv_f_align));
    const int32_t n_kv_s_view = std::min(n_kv_swa_, pad_up(total_after, 256));

    // Prepare host arrays once per chunk (1-token decode uses O(1) incremental H2D on Full-Attn mask/rel!)
    host_pos_.resize(n_tokens);
    host_k_idx_f_.resize(n_tokens);
    host_k_idx_s_.resize(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        host_pos_[i]     = n_past_ + i;
        host_k_idx_f_[i] = (int64_t)(n_past_ + i);
        host_k_idx_s_[i] = (int64_t)((n_past_ + i) % n_kv_swa_);
    }

    const ggml_fp16_t f16_zero   = f32_to_f16(0.0f);
    const ggml_fp16_t f16_neginf = f32_to_f16(-INFINITY);

    if (!(n_tokens == 1 && !is_embd_in && !all_argmax)) {
        host_mask_f_.assign((size_t) n_kv_f_view * n_tokens, f16_neginf);
        host_rel_f_.assign ((size_t) n_kv_f_view * n_tokens, hp.n_relative_extent);
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t qpos = n_past_ + i;
            ggml_fp16_t * mrow = host_mask_f_.data() + (size_t) i * n_kv_f_view;
            int32_t     * rrow = host_rel_f_.data()  + (size_t) i * n_kv_f_view;
            for (int j = 0; j <= qpos; ++j) mrow[j] = f16_zero;
            const int32_t r_lo = std::max(0, qpos - hp.n_relative_extent + 1);
            for (int j = r_lo; j <= qpos; ++j) rrow[j] = qpos - j;
        }
    }

    host_swa_cell_pos_.assign(n_kv_s_view, -1);
    const int32_t swa_start_pos = std::max(0, total_after - n_kv_swa_);
    for (int32_t p = swa_start_pos; p < total_after; ++p) {
        int32_t cell = p % n_kv_swa_;
        if (cell < n_kv_s_view) host_swa_cell_pos_[cell] = p;
    }

    host_mask_s_.assign((size_t) n_kv_s_view * n_tokens, f16_neginf);
    host_rel_s_.assign ((size_t) n_kv_s_view * n_tokens, hp.n_swa);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t qpos = n_past_ + i;
        ggml_fp16_t * mrow = host_mask_s_.data() + (size_t) i * n_kv_s_view;
        int32_t     * rrow = host_rel_s_.data()  + (size_t) i * n_kv_s_view;
        for (int j = 0; j < n_kv_s_view; ++j) {
            int32_t kpos = host_swa_cell_pos_[j];
            if (kpos >= 0 && kpos <= qpos) {
                int32_t dist = qpos - kpos;
                if (dist < hp.n_swa) {
                    mrow[j] = f16_zero;
                    rrow[j] = dist;
                }
            }
        }
    }

    auto t1 = Clock::now();
    const int64_t n_embd = hp.n_embd;
    const int64_t n_conv = hp.n_shortconv_l_cache;

    // Fast cached 50-micrograph path for Decode (n_tokens == 1):
    //   - Full-VRAM CUDA: ZERO per-layer sync + 1-launch Super CUDA Graph capturing ALL 48L Attn + Fused CED-MoE + LM-Head!
    //   - 3-Tier Streaming CUDA: Shared ggml-cuda stream + ggml_backend_graph_compute_async (syncs cut 214 -> 48/tok!)
    //   - Portable CPU / Vulkan / Metal: Cached 50 micrographs + lockless CPU SIMD fused MoE!
    if (n_tokens == 1 && !is_embd_in && !all_argmax) {
        if (dec_layered_kv_f_ != n_kv_f_view || dec_layered_kv_s_ != n_kv_s_view || dec_attn_mgs_.empty()) {
            if (!rebuild_layered_decode_graphs(n_kv_f_view, n_kv_s_view)) return false;
        }
        // Upload shared decode inputs ONCE per token with O(1) incremental updates on Full-Attn mask/rel/QSA!
        // At 96K-256K ctx, cuts per-token CPU mask loops + PCIe H2D from ~590 KiB -> ~4 KiB (150x less!)
        ggml_backend_tensor_set_async(backend_main_, dev_inp_tok_, tokens,               0, sizeof(int32_t));
        ggml_backend_tensor_set_async(backend_main_, dev_inp_pos_, host_pos_.data(),     0, sizeof(int32_t));
        ggml_backend_tensor_set_async(backend_main_, dev_k_idx_f_, host_k_idx_f_.data(), 0, sizeof(int64_t));
        ggml_backend_tensor_set_async(backend_main_, dev_k_idx_s_, host_k_idx_s_.data(), 0, sizeof(int64_t));
        ggml_backend_tensor_set_async(backend_main_, dev_mask_s_,  host_mask_s_.data(),  0, host_mask_s_.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set_async(backend_main_, dev_rel_s_,   host_rel_s_.data(),   0, host_rel_s_.size() * sizeof(int32_t));

        const int32_t qpos = n_past_;
        const bool inc_ok = (dec_mask_synced_pos_ >= 0) && (qpos == dec_mask_synced_pos_ + 1);
        if (!inc_ok) {
            host_mask_f_.assign((size_t) n_kv_f_view, f16_neginf);
            host_rel_f_.assign ((size_t) n_kv_f_view, hp.n_relative_extent);
            for (int32_t j = 0; j <= qpos; ++j) host_mask_f_[(size_t) j] = f16_zero;
            const int32_t r_lo = std::max(0, qpos - hp.n_relative_extent + 1);
            for (int32_t j = r_lo; j <= qpos; ++j) host_rel_f_[(size_t) j] = qpos - j;
            ggml_backend_tensor_set_async(backend_main_, dev_mask_f_, host_mask_f_.data(), 0, host_mask_f_.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set_async(backend_main_, dev_rel_f_,  host_rel_f_.data(),  0, host_rel_f_.size() * sizeof(int32_t));
        } else {
            // Only 1 mask entry (2 bytes!) and <=1025 relative-distance entries (4 KiB!) changed!
            ggml_backend_tensor_set_async(backend_main_, dev_mask_f_, &f16_zero, (size_t) qpos * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
            const int32_t r_lo = std::max(0, qpos - hp.n_relative_extent);
            const int32_t r_cnt = qpos - r_lo + 1;
            if ((int32_t) host_rel_f_.size() < r_cnt) host_rel_f_.resize((size_t) r_cnt);
            for (int32_t j = 0; j < r_cnt; ++j) {
                int32_t dist = qpos - (r_lo + j);
                host_rel_f_[(size_t) j] = (dist < hp.n_relative_extent) ? dist : hp.n_relative_extent;
            }
            ggml_backend_tensor_set_async(backend_main_, dev_rel_f_, host_rel_f_.data(),
                                          (size_t) r_lo * sizeof(int32_t), (size_t) r_cnt * sizeof(int32_t));
        }
        if (dev_qsa_pool_idxs_ && dev_qsa_pool_mask_ && dev_qsa_tail_idxs_) {
            std::vector<int32_t> q_tidx(4);
            const int32_t group = qpos / 4;
            const int32_t dummy_cell = (qpos < n_kv_f_view - 1) ? (n_kv_f_view - 1) : qpos;
            for (int32_t m = 0; m < 4; ++m) {
                const int32_t rm = group * 4 + m;
                q_tidx[(size_t) m] = (rm <= qpos) ? rm : dummy_cell;
            }
            ggml_backend_tensor_set_async(backend_main_, dev_qsa_tail_idxs_, q_tidx.data(), 0, 4 * sizeof(int32_t));
            if (!inc_ok) {
                std::vector<int32_t> dummy_tidx;
                std::vector<ggml_fp16_t> q_pmask;
                fill_qsa_host_inputs(1, n_kv_f_view, nullptr, q_pmask, dummy_tidx);
                ggml_backend_tensor_set_async(backend_main_, dev_qsa_pool_mask_, q_pmask.data(), 0, q_pmask.size() * sizeof(ggml_fp16_t));
            } else {
                // Only at most 2 pool entries change between qpos-1 and qpos (4 bytes H2D!)
                const ggml_fp16_t f16_boost = f32_to_f16(10000.0f);
                const int32_t n_pool = n_kv_f_view / 4;
                if (group > 0 && (qpos % 4) == 0 && (group - 1) < n_pool) {
                    const int32_t new_g = group - 1;
                    const int32_t ppos = new_g * 4;
                    const bool keep = (cfg_.qsa_sink > 0 && ppos < cfg_.qsa_sink) ||
                                      (cfg_.qsa_local > 0 && (qpos - ppos) < cfg_.qsa_local);
                    const ggml_fp16_t val = keep ? f16_boost : f16_zero;
                    ggml_backend_tensor_set_async(backend_main_, dev_qsa_pool_mask_, &val, (size_t) new_g * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
                }
                if (cfg_.qsa_local > 0) {
                    const int32_t old_pos = qpos - cfg_.qsa_local;
                    if (old_pos >= 0 && (old_pos % 4) == 0) {
                        const int32_t old_g = old_pos / 4;
                        if (old_g < group && old_g < n_pool && !(cfg_.qsa_sink > 0 && old_pos < cfg_.qsa_sink)) {
                            ggml_backend_tensor_set_async(backend_main_, dev_qsa_pool_mask_, &f16_zero, (size_t) old_g * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
                        }
                    }
                }
            }
        }
        dec_mask_synced_pos_ = qpos;

        // Precompute static virtual layer schedule
        struct VSpec { int il, ip; };
        static std::vector<VSpec> s_sched;
        if ((int) s_sched.size() != hp.n_layer) {
            s_sched.clear();
            for (int il = 0; il < hp.core_start; ++il) s_sched.push_back({il, il});
            for (int pass = 0; pass < hp.n_passes; ++pass) {
                for (int ip = hp.core_start; ip < hp.core_end; ++ip) {
                    int il = (pass == 0) ? ip : hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip - hp.core_start);
                    s_sched.push_back({il, ip});
                }
            }
            for (int il = hp.core_end; il < hp.n_phys; ++il) s_sched.push_back({il, il});
        }

        const int32_t k_exec   = std::clamp<int32_t>(cfg_.topk_decode, 1, CpuExpertPtrArray::MAX_K);
        const int32_t native_k = (cfg_.ced_native_k > 0) ? std::max(cfg_.ced_native_k, k_exec) : k_exec;
        double moe_us_accum = 0.0;

#ifdef USUZUMI_USE_CUDA
        auto run_cuda_pre_ctrl = [&](int v) -> bool {
            const auto & meta = dec_layer_meta_[v];
            if (!meta.use_cuda_ctrl && !meta.use_cuda_swa_pre) return true;
            const int il = s_sched[v].il;
            const int ip = s_sched[v].ip;
            const auto & L = model_.layers[ip];
            if (meta.use_cuda_swa_pre) {
                if (meta.save_prelude) {
                    usuzumi_cuda_memcpy_d2d_async(act_prelude_->data, act_cur_->data, (size_t) n_embd * sizeof(float), cuda_stream_);
                }
                return usuzumi_cuda_depth_mix_rmsnorm_1q(
                    static_cast<const float *>(act_block_stack_->data), meta.n_blocks_in,
                    static_cast<const float *>(act_cur_->data),
                    static_cast<const float *>(L.attn_res_query->data),
                    static_cast<const float *>(L.attn_norm->data),
                    (int32_t) n_embd, hp.f_norm_rms_eps,
                    static_cast<float *>(act_ctrl_gate_->data),
                    static_cast<float *>(act_qkv_in_->data), cuda_stream_);
            }
            const auto & loop = model_.loop_layers[ip - hp.core_start];
            const bool is_swa = hp.is_swa(il);
            if (meta.is_pass_boundary) {
                if (meta.n_bank_in > 0) {
                    usuzumi_cuda_memcpy_d2d_async(
                        act_bank_stack_->data,
                        static_cast<uint8_t *>(act_block_stack_->data) + (size_t)(meta.n_pre_blocks + 1) * act_block_stack_->nb[1],
                        (size_t) meta.n_bank_in * act_block_stack_->nb[1], cuda_stream_);
                }
                usuzumi_cuda_memcpy_d2d_async(act_bank_out_->data, act_cur_->data, (size_t) n_embd * sizeof(float), cuda_stream_);
                usuzumi_cuda_memcpy_d2d_async(act_cur_->data, act_prelude_->data, (size_t) n_embd * sizeof(float), cuda_stream_);
            }
            if (!usuzumi_cuda_depth_mix_1tok(
                    static_cast<const float *>(act_bank_stack_->data), meta.n_bank_in,
                    static_cast<const float *>(act_bank_out_->data),
                    static_cast<const float *>(loop.msg_query->data), 4, (int32_t) n_embd,
                    static_cast<float *>(act_ctrl_gate_->data),
                    static_cast<float *>(act_msg_buf_->data), cuda_stream_)) return false;
            if (!usuzumi_cuda_depth_mix_1tok(
                    static_cast<const float *>(act_block_stack_->data), meta.n_blocks_in,
                    static_cast<const float *>(act_cur_->data),
                    static_cast<const float *>(L.attn_res_query->data), is_swa ? 1 : 3, (int32_t) n_embd,
                    static_cast<float *>(act_ctrl_gate_->data),
                    static_cast<float *>(act_qkv_tmp_->data), cuda_stream_)) return false;
            const float * nw0 = static_cast<const float *>(is_swa ? L.attn_norm->data : L.attn_q_inp_norm->data);
            const float * nw1 = static_cast<const float *>(is_swa ? L.attn_norm->data : L.attn_k_inp_norm->data);
            const float * nw2 = static_cast<const float *>(is_swa ? L.attn_norm->data : L.attn_v_inp_norm->data);
            float * d_qsa_pre = (!is_swa && !qsa_layers_.empty()) ? static_cast<float *>(act_qsa_feat_->data) : nullptr;
            return usuzumi_cuda_loop_ctrl_rmsnorm_f16_multi(
                static_cast<const float *>(act_qkv_tmp_->data), is_swa ? 0 : (int32_t) n_embd,
                static_cast<const float *>(act_msg_buf_->data),
                loop.ctrl_down[0]->data, loop.ctrl_down[1]->data, loop.ctrl_down[2]->data,
                loop.ctrl_gf[0]->data,   loop.ctrl_gf[1]->data,   loop.ctrl_gf[2]->data,
                nw0, nw1, nw2, 3, (int32_t) n_embd, (int32_t) loop.ctrl_down[0]->ne[1],
                hp.f_norm_rms_eps, static_cast<float *>(act_ctrl_gate_->data),
                static_cast<float *>(act_qkv_in_->data), cuda_stream_, d_qsa_pre);
        };
        auto run_cuda_post_ctrl = [&](int v) -> bool {
            const auto & meta = dec_layer_meta_[v];
            if (!meta.use_cuda_ffn_mix && !meta.use_cuda_ctrl) return true;
            const int ip = s_sched[v].ip;
            const auto & L = model_.layers[ip];
            if (meta.use_cuda_ctrl) {
                const auto & loop = model_.loop_layers[ip - hp.core_start];
                if (meta.use_cuda_ffn_mix) {
                    if (!usuzumi_cuda_depth_mix_1tok(
                            static_cast<const float *>(act_block_stack_->data), meta.n_blocks_ffn,
                            static_cast<const float *>(act_ffn_inp_->data),
                            static_cast<const float *>(L.ffn_res_query->data), 1, (int32_t) n_embd,
                            static_cast<float *>(act_ctrl_gate_->data),
                            static_cast<float *>(act_moe_in_->data), cuda_stream_)) return false;
                }
                return usuzumi_cuda_loop_ctrl_rmsnorm_f16_multi(
                    static_cast<const float *>(act_moe_in_->data), 0,
                    static_cast<const float *>(act_msg_buf_->data) + 3 * n_embd,
                    loop.ctrl_down[3]->data, nullptr, nullptr,
                    loop.ctrl_gf[3]->data,   nullptr, nullptr,
                    static_cast<const float *>(L.ffn_norm->data), nullptr, nullptr,
                    1, (int32_t) n_embd, (int32_t) loop.ctrl_down[3]->ne[1],
                    hp.f_norm_rms_eps, static_cast<float *>(act_ctrl_gate_->data),
                    static_cast<float *>(act_moe_in_->data), cuda_stream_);
            }
            // pass <= 0 / Prelude / Coda: fused depth-mix + ffn_norm (replaces 9 ggml launches with 2!)
            return usuzumi_cuda_depth_mix_rmsnorm_1q(
                static_cast<const float *>(act_block_stack_->data), meta.n_blocks_ffn,
                static_cast<const float *>(act_ffn_inp_->data),
                static_cast<const float *>(L.ffn_res_query->data),
                static_cast<const float *>(L.ffn_norm->data),
                (int32_t) n_embd, hp.f_norm_rms_eps,
                static_cast<float *>(act_ctrl_gate_->data),
                static_cast<float *>(act_moe_in_->data), cuda_stream_);
        };

        if (using_cuda_ops_ && cfg_.vram_cache_mib == 0) {
            // FULL-VRAM ZERO-SYNC SUPER CUDA GRAPH PATH!
            auto enqueue_all_48_layers = [&]() -> bool {
                if (ggml_backend_graph_compute_async(backend_main_, dec_pre_mg_.gf) != GGML_STATUS_SUCCESS) return false;
                for (int v = 0; v < (int) s_sched.size(); ++v) {
                    const int il = s_sched[v].il;
                    const int ip = s_sched[v].ip;
                    const auto & L = model_.layers[ip];
                    if (!run_cuda_pre_ctrl(v)) return false;
                    if (ggml_backend_graph_compute_async(backend_main_, dec_attn_mgs_[v].gf) != GGML_STATUS_SUCCESS) return false;
                    if (!run_cuda_post_ctrl(v)) return false;

                    const int64_t n_embd_kv = hp.embd_k_gqa(il);
                    const size_t conv_st_off_bytes = (size_t)(2 * n_embd_kv + n_embd) * (size_t)(n_conv - 1) * sizeof(float);
                    const float * d_h       = static_cast<const float *>(act_moe_in_->data);
                    const float * d_ffn_inp = static_cast<const float *>(act_ffn_inp_->data);
                    float       * d_out     = static_cast<float *>(act_cur_->data);
                    float       * d_conv_st = reinterpret_cast<float *>(static_cast<uint8_t *>(sconv_state_[il]->data) + conv_st_off_bytes);

                    // Zero D2H, zero sync: router writes d_ids / d_weights straight to GPU scratch!
                    if (!usuzumi_cuda_ced_router(
                            d_h, L.ffn_gate_inp->data, L.ffn_gate_inp->type,
                            L.ffn_exp_probs_b ? static_cast<const float *>(L.ffn_exp_probs_b->data) : nullptr,
                            (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                            cuda_scratch_, cuda_stream_, nullptr, nullptr,
                            L.ffn_down_exps_s ? static_cast<const float *>(L.ffn_down_exps_s->data) : nullptr)) {
                        return false;
                    }
                    if (!usuzumi_cuda_moe_ffn_decode_resident(
                            d_h, d_ffn_inp,
                            L.ffn_gate_up_exps->data, (size_t) L.gate_up_expert_bytes, L.gate_up_loc.type,
                            L.ffn_down_exps->data,    (size_t) L.down_expert_bytes,    L.down_loc.type,
                            k_exec, static_cast<const float *>(L.ffn_post_conv->data), d_conv_st,
                            (int32_t) n_embd, hp.ff_exp(il), (int32_t) n_conv,
                            hp.situ_beta, hp.situ_linear_beta, cuda_scratch_, d_out, cuda_stream_)) {
                        return false;
                    }
                }
                if (dec_post_cuda_fused_) {
                    if (!usuzumi_cuda_depth_mix_rmsnorm_1q(
                            static_cast<const float *>(act_block_stack_->data), dec_post_n_blocks_,
                            static_cast<const float *>(act_cur_->data),
                            static_cast<const float *>(model_.output_res_query->data),
                            static_cast<const float *>(model_.output_norm->data),
                            (int32_t) n_embd, hp.f_norm_rms_eps,
                            static_cast<float *>(act_ctrl_gate_->data),
                            static_cast<float *>(act_moe_in_->data), cuda_stream_)) return false;
                }
                if (ggml_backend_graph_compute_async(backend_main_, dec_post_mg_.gf) != GGML_STATUS_SUCCESS) return false;
                if (dec_post_cuda_fused_) {
                    if (!usuzumi_cuda_argmax_f32(
                            static_cast<const float *>(dec_post_mg_.out_logits->data),
                            (int32_t) hp.n_vocab_unpadded,
                            cuda_scratch_.d_prefill_sum,
                            cuda_scratch_.d_batch_ids,
                            cuda_scratch_.d_ids,
                            cuda_stream_)) return false;
                }
                return true;
            };

            if (super_cuda_graph_) {
                if (!usuzumi_cuda_graph_launch(super_cuda_graph_, cuda_stream_)) return false;
            } else if (super_graph_warmup_ == 1) {
                // Capture all 48L (Attn + 1-pass CED Router + Direct-Q8_1 MoE + LM-Head) into ONE cudaGraphExec_t!
                if (usuzumi_cuda_graph_begin_capture(cuda_stream_)) {
                    bool ok_cap = enqueue_all_48_layers();
                    void * exec = usuzumi_cuda_graph_end_and_instantiate(cuda_stream_);
                    if (ok_cap && exec) {
                        super_cuda_graph_ = exec;
                        super_graph_warmup_ = 2;
                        if (!usuzumi_cuda_graph_launch(super_cuda_graph_, cuda_stream_)) return false;
                    } else {
                        if (exec) usuzumi_cuda_graph_destroy(exec);
                        super_graph_warmup_ = -1; // fallback to zero-sync direct launch
                        if (!enqueue_all_48_layers()) return false;
                    }
                } else {
                    super_graph_warmup_ = -1;
                    if (!enqueue_all_48_layers()) return false;
                }
            } else {
                if (!enqueue_all_48_layers()) return false;
                if (super_graph_warmup_ == 0) super_graph_warmup_ = 1;
            }
            // Single sync per token right before reading 4-byte argmax / logits!
            ggml_backend_synchronize(backend_main_);
        } else
#endif
        {
            const bool gpu_t1_fast = expert_cache_.is_gpu_tier1() && !dec_moe_mgs_.empty();
            const std::string bname_dec = ggml_backend_name(backend_main_);
            const bool metal_no_neg_id = (bname_dec.rfind("MTL", 0) == 0 || bname_dec.rfind("Metal", 0) == 0);
            if (using_cuda_ops_ || gpu_t1_fast) {
                ggml_backend_graph_compute_async(backend_main_, dec_pre_mg_.gf);
            } else {
                ggml_backend_graph_compute(backend_main_, dec_pre_mg_.gf);
            }

            const bool is_host_acts = ggml_backend_buffer_is_host(act_buf_);
            std::vector<float> tmp_h, tmp_ffn_inp, tmp_out, tmp_conv_w, tmp_conv_st;
            std::vector<uint8_t> tmp_router_w;
            std::vector<float> tmp_router_b;
            if (!using_cuda_ops_ && !is_host_acts) {
                tmp_h.resize((size_t) n_embd);
                if (!gpu_t1_fast) {
                    tmp_ffn_inp.resize((size_t) n_embd);
                    tmp_out.resize((size_t) n_embd);
                    tmp_conv_w.resize((size_t) n_embd * n_conv);
                    tmp_conv_st.resize((size_t) n_embd * (n_conv - 1));
                    tmp_router_b.resize((size_t) hp.n_expert);
                }
            }

            for (int v = 0; v < (int) s_sched.size(); ++v) {
                const int il = s_sched[v].il;
                const int ip = s_sched[v].ip;
                const auto & L = model_.layers[ip];

                // 2-layer-ahead async NVMe prefetch overlaps disk latency across 2 layers of GPU Attention+MoE!
                if (cfg_.vram_cache_mib > 0) {
                    for (int look = 1; look <= 2 && (v + look) < (int) s_sched.size(); ++look) {
                        const int next_ip = s_sched[v + look].ip;
                        for (int32_t peid : last_expert_ids_[v + look]) {
                            expert_cache_.prefetch_async(next_ip, peid);
                        }
                    }
                }

                if (using_cuda_ops_) {
#ifdef USUZUMI_USE_CUDA
                    if (!run_cuda_pre_ctrl(v)) return false;
#endif
                    // Shared ggml-cuda stream: ZERO sync between Attention and 1-pass CED Router!
                    ggml_backend_graph_compute_async(backend_main_, dec_attn_mgs_[v].gf);
#ifdef USUZUMI_USE_CUDA
                    if (!run_cuda_post_ctrl(v)) return false;
#endif
                } else if (gpu_t1_fast) {
                    ggml_backend_graph_compute_async(backend_main_, dec_attn_mgs_[v].gf);
                } else {
                    ggml_backend_graph_compute(backend_main_, dec_attn_mgs_[v].gf);
                }

                auto tm0 = Clock::now();
                const int64_t n_embd_kv = hp.embd_k_gqa(il);
                const size_t conv_st_off_bytes = (size_t)(2 * n_embd_kv + n_embd) * (size_t)(n_conv - 1) * sizeof(float);

                if (gpu_t1_fast) {
                    // ZERO-COPY GPU TIER-1 FAST PATH (Vulkan / Metal / non-CUDA GPU!):
                    //   - Only ONE 8 KiB D2H (act_moe_in_) instead of 6x D2H (24 MiB/tok)
                    //   - Host-cached constant router weights (0 bytes router D2H!)
                    //   - Tier-1 GPU hits: ZERO expert bytes copied (just pass slot index!)
                    //   - Pre-built dec_moe_mgs_[v]: ZERO graph rebuilds, ZERO gallocr churn!
                    ggml_backend_tensor_get(act_moe_in_, tmp_h.data(), 0, (size_t) n_embd * sizeof(float));
                    const float * rb_ptr = host_router_b_[ip].empty() ? nullptr : host_router_b_[ip].data();
                    int32_t ids[CpuExpertPtrArray::MAX_K];
                    float   wts[CpuExpertPtrArray::MAX_K];
                    if (!cpu_moe_.ced_router(tmp_h.data(), host_router_w_[ip].data(), L.ffn_gate_inp->type, rb_ptr,
                            (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                            ids, wts)) {
                        return false;
                    }
                    if (!L.ffn_down_scale_host.empty()) {
                        for (int k = 0; k < k_exec; ++k) {
                            if (ids[k] >= 0 && (size_t) ids[k] < L.ffn_down_scale_host.size()) wts[k] *= L.ffn_down_scale_host[(size_t) ids[k]];
                        }
                    }
                    last_expert_ids_[v].assign(ids, ids + k_exec);

                    int32_t gpu_slots[CpuExpertPtrArray::MAX_K];
                    expert_cache_.resolve_gpu_slots(ip, ids, k_exec, gpu_slots, true);
                    for (int k = 0; k < k_exec; ++k) {
                        if (gpu_slots[k] < 0) {
                            host_moe_ids_[k] = metal_no_neg_id ? 0 : -1;
                            host_moe_wts_[k] = 0.0f;
                        } else {
                            host_moe_ids_[k] = gpu_slots[k];
                            host_moe_wts_[k] = wts[k];
                        }
                    }
                    // Persistent member staging arrays + async upload (eliminates 96 sync fences/tok on Vulkan!)
                    ggml_backend_tensor_set_async(backend_main_, dev_moe_ids_, host_moe_ids_, 0, (size_t) k_exec * sizeof(int32_t));
                    ggml_backend_tensor_set_async(backend_main_, dev_moe_wts_, host_moe_wts_, 0, (size_t) k_exec * sizeof(float));
                    ggml_backend_graph_compute_async(backend_main_, dec_moe_mgs_[v].gf);
                    moe_us_accum += std::chrono::duration<double, std::micro>(Clock::now() - tm0).count();
                    continue;
                }

#ifdef USUZUMI_USE_CUDA
                if (using_cuda_ops_) {
                    const float * d_h       = static_cast<const float *>(act_moe_in_->data);
                    const float * d_ffn_inp = static_cast<const float *>(act_ffn_inp_->data);
                    float       * d_out     = static_cast<float *>(act_cur_->data);
                    int32_t ids[CudaExpertPtrArray::MAX_K];
                    float   wts[CudaExpertPtrArray::MAX_K];
                    if (!usuzumi_cuda_ced_router(
                            d_h, L.ffn_gate_inp->data, L.ffn_gate_inp->type,
                            L.ffn_exp_probs_b ? static_cast<const float *>(L.ffn_exp_probs_b->data) : nullptr,
                            (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                            cuda_scratch_, cuda_stream_, ids, wts,
                            L.ffn_down_exps_s ? static_cast<const float *>(L.ffn_down_exps_s->data) : nullptr)) {
                        return false;
                    }
                    last_expert_ids_[v].assign(ids, ids + k_exec);

                    CudaExpertPtrArray gu_arr, dn_arr;
                    gu_arr.k_exec = dn_arr.k_exec = k_exec;
                    const float * extra_moe_dev = nullptr;

                    if (cfg_.vram_cache_mib > 0 && cfg_.hybrid_miss) {
                        ExpertSliceDevicePtrs gpu_ptrs[CudaExpertPtrArray::MAX_K];
                        ExpertSliceDevicePtrs cpu_ptrs[CudaExpertPtrArray::MAX_K];
                        expert_cache_.resolve_experts_hybrid(ip, ids, k_exec, gpu_ptrs, cpu_ptrs);

                        CpuExpertPtrArray c_gu, c_dn;
                        c_gu.k_exec = c_dn.k_exec = k_exec;
                        bool has_cpu_miss = false;
                        for (int k = 0; k < k_exec; ++k) {
                            gu_arr.ptrs[k] = gpu_ptrs[k].gate_up;
                            dn_arr.ptrs[k] = gpu_ptrs[k].down;
                            gu_arr.ids[k]  = dn_arr.ids[k] = gpu_ptrs[k].gate_up ? ids[k] : -1;
                            gu_arr.weights[k] = dn_arr.weights[k] = wts[k];

                            c_gu.ptrs[k] = cpu_ptrs[k].gate_up;
                            c_dn.ptrs[k] = cpu_ptrs[k].down;
                            c_gu.ids[k]  = c_dn.ids[k] = cpu_ptrs[k].gate_up ? ids[k] : -1;
                            c_gu.weights[k] = c_dn.weights[k] = wts[k];
                            if (cpu_ptrs[k].gate_up) has_cpu_miss = true;
                        }
                        if (has_cpu_miss) {
                            usuzumi_cuda_memcpy_d2h_sync(h_hybrid_in_.data(), d_h, (size_t) n_embd * sizeof(float), cuda_stream_);
                            cpu_moe_.moe_ffn_partial_sum(
                                h_hybrid_in_.data(), c_gu, L.gate_up_loc.type, c_dn, L.down_loc.type,
                                (int32_t) n_embd, hp.ff_exp(il), hp.situ_beta, hp.situ_linear_beta, h_hybrid_out_.data());
                            usuzumi_cuda_memcpy_h2d_async(d_hybrid_buf_, h_hybrid_out_.data(), (size_t) n_embd * sizeof(float), cuda_stream_);
                            extra_moe_dev = d_hybrid_buf_;
                        }
                    } else {
                        ExpertSliceDevicePtrs ptrs[CudaExpertPtrArray::MAX_K];
                        expert_cache_.resolve_experts(ip, ids, k_exec, cuda_stream_, ptrs);
                        for (int k = 0; k < k_exec; ++k) {
                            gu_arr.ptrs[k] = ptrs[k].gate_up;
                            dn_arr.ptrs[k] = ptrs[k].down;
                            gu_arr.ids[k]  = dn_arr.ids[k] = ids[k];
                            gu_arr.weights[k] = dn_arr.weights[k] = wts[k];
                        }
                    }
                    float * d_conv_st = reinterpret_cast<float *>(static_cast<uint8_t *>(sconv_state_[il]->data) + conv_st_off_bytes);
                    if (!usuzumi_cuda_moe_ffn_decode(
                            d_h, d_ffn_inp, gu_arr, L.gate_up_loc.type, dn_arr, L.down_loc.type,
                            static_cast<const float *>(L.ffn_post_conv->data), d_conv_st,
                            (int32_t) n_embd, hp.ff_exp(il), (int32_t) n_conv,
                            hp.situ_beta, hp.situ_linear_beta, cuda_scratch_, d_out, cuda_stream_, extra_moe_dev)) {
                        return false;
                    }
                    // Shared stream FIFO guarantee: ZERO sync needed before next layer's Attention!
                } else
#endif
                {
                    const float * h_ptr = nullptr, * inp_ptr = nullptr, * cw_ptr = nullptr, * rb_ptr = nullptr;
                    const void  * rw_ptr = nullptr;
                    float * st_ptr = nullptr, * out_ptr = nullptr;
                    if (is_host_acts) {
                        h_ptr   = static_cast<const float *>(act_moe_in_->data);
                        inp_ptr = static_cast<const float *>(act_ffn_inp_->data);
                        out_ptr = static_cast<float *>(act_cur_->data);
                        cw_ptr  = static_cast<const float *>(L.ffn_post_conv->data);
                        st_ptr  = reinterpret_cast<float *>(static_cast<uint8_t *>(sconv_state_[il]->data) + conv_st_off_bytes);
                        rw_ptr  = L.ffn_gate_inp->data;
                        rb_ptr  = L.ffn_exp_probs_b ? static_cast<const float *>(L.ffn_exp_probs_b->data) : nullptr;
                    } else {
                        ggml_backend_tensor_get(act_moe_in_,  tmp_h.data(),       0, tmp_h.size() * sizeof(float));
                        ggml_backend_tensor_get(act_ffn_inp_, tmp_ffn_inp.data(), 0, tmp_ffn_inp.size() * sizeof(float));
                        ggml_backend_tensor_get(L.ffn_post_conv, tmp_conv_w.data(), 0, tmp_conv_w.size() * sizeof(float));
                        ggml_backend_tensor_get(sconv_state_[il], tmp_conv_st.data(), conv_st_off_bytes, tmp_conv_st.size() * sizeof(float));
                        size_t rw_bytes = ggml_nbytes(L.ffn_gate_inp);
                        if (tmp_router_w.size() < rw_bytes) tmp_router_w.resize(rw_bytes);
                        ggml_backend_tensor_get(L.ffn_gate_inp, tmp_router_w.data(), 0, rw_bytes);
                        if (L.ffn_exp_probs_b) {
                            ggml_backend_tensor_get(L.ffn_exp_probs_b, tmp_router_b.data(), 0, (size_t) hp.n_expert * sizeof(float));
                            rb_ptr = tmp_router_b.data();
                        }
                        h_ptr = tmp_h.data(); inp_ptr = tmp_ffn_inp.data(); out_ptr = tmp_out.data();
                        cw_ptr = tmp_conv_w.data(); st_ptr = tmp_conv_st.data(); rw_ptr = tmp_router_w.data();
                    }

                    int32_t ids[CpuExpertPtrArray::MAX_K];
                    float   wts[CpuExpertPtrArray::MAX_K];
                    if (!cpu_moe_.ced_router(h_ptr, rw_ptr, L.ffn_gate_inp->type, rb_ptr,
                            (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                            ids, wts)) {
                        return false;
                    }
                    if (!L.ffn_down_scale_host.empty()) {
                        for (int k = 0; k < k_exec; ++k) {
                            if (ids[k] >= 0 && (size_t) ids[k] < L.ffn_down_scale_host.size()) wts[k] *= L.ffn_down_scale_host[(size_t) ids[k]];
                        }
                    }
                    last_expert_ids_[v].assign(ids, ids + k_exec);

                    CpuExpertPtrArray gu_arr, dn_arr;
                    gu_arr.k_exec = dn_arr.k_exec = k_exec;
                    if (cfg_.vram_cache_mib > 0) {
                        ExpertSliceDevicePtrs ptrs[CpuExpertPtrArray::MAX_K];
                        expert_cache_.resolve_experts(ip, ids, k_exec, nullptr, ptrs);
                        for (int k = 0; k < k_exec; ++k) {
                            gu_arr.ptrs[k] = ptrs[k].gate_up;
                            dn_arr.ptrs[k] = ptrs[k].down;
                            gu_arr.ids[k]  = dn_arr.ids[k] = ids[k];
                            gu_arr.weights[k] = dn_arr.weights[k] = wts[k];
                        }
                    } else {
                        const uint8_t * gu_base = static_cast<const uint8_t *>(L.ffn_gate_up_exps->data);
                        const uint8_t * dn_base = static_cast<const uint8_t *>(L.ffn_down_exps->data);
                        for (int k = 0; k < k_exec; ++k) {
                            gu_arr.ids[k] = dn_arr.ids[k] = ids[k];
                            gu_arr.weights[k] = dn_arr.weights[k] = wts[k];
                            gu_arr.ptrs[k] = (ids[k] >= 0) ? (gu_base + (size_t) ids[k] * L.gate_up_expert_bytes) : nullptr;
                            dn_arr.ptrs[k] = (ids[k] >= 0) ? (dn_base + (size_t) ids[k] * L.down_expert_bytes) : nullptr;
                        }
                    }

                    if (!is_host_acts && cfg_.vram_cache_mib > 0 && ensure_gpu_stage_buffers(k_exec)) {
                        // Native Vulkan / Metal iGPU Decode MoE path (ZERO CPU FFN bounce!):
                        // Upload only the active (CED-filtered, ~2.8) experts into small GPU staging buffer & run native ggml_mul_mat_id!
                        int32_t local_ids[CpuExpertPtrArray::MAX_K];
                        float   local_wts[CpuExpertPtrArray::MAX_K];
                        int32_t n_act_dec = 0;
                        const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
                        ggml_context * mctx = ggml_init({ sz, nullptr, true });
                        ggml_cgraph  * mgf  = ggml_new_graph_custom(mctx, 128, false);
                        auto slice1 = [&](ggml_context * c, ggml_tensor * t) {
                            return ggml_view_2d(c, t, n_embd, 1, t->nb[1], 0);
                        };

                        for (int k = 0; k < k_exec; ++k) {
                            if (gu_arr.ptrs[k] && gu_arr.ids[k] >= 0) {
                                local_ids[n_act_dec] = n_act_dec;
                                local_wts[n_act_dec] = wts[k];
                                ++n_act_dec;
                            }
                        }
                        const int64_t n_ff = hp.ff_exp(il);
                        ggml_tensor * moe_sum = nullptr;
                        if (n_act_dec > 0) {
                            ggml_tensor * w_gu = ggml_new_tensor_3d(mctx, L.gate_up_loc.type, n_embd, 2 * n_ff, n_act_dec);
                            w_gu->buffer = gpu_stage_gu_buf_;
                            w_gu->data   = ggml_backend_buffer_get_base(gpu_stage_gu_buf_);
                            ggml_tensor * w_dn = ggml_new_tensor_3d(mctx, L.down_loc.type, n_ff, n_embd, n_act_dec);
                            w_dn->buffer = gpu_stage_dn_buf_;
                            w_dn->data   = ggml_backend_buffer_get_base(gpu_stage_dn_buf_);

                            int32_t slot_i = 0;
                            for (int k = 0; k < k_exec; ++k) {
                                if (gu_arr.ptrs[k] && gu_arr.ids[k] >= 0) {
                                    ggml_backend_tensor_set(w_gu, gu_arr.ptrs[k], (size_t) slot_i * L.gate_up_expert_bytes, (size_t) L.gate_up_expert_bytes);
                                    ggml_backend_tensor_set(w_dn, dn_arr.ptrs[k], (size_t) slot_i * L.down_expert_bytes,    (size_t) L.down_expert_bytes);
                                    ++slot_i;
                                }
                            }
                            zero_stage_tail(mctx, gpu_stage_gu_buf_, (size_t) n_act_dec * L.gate_up_expert_bytes);
                            zero_stage_tail(mctx, gpu_stage_dn_buf_, (size_t) n_act_dec * L.down_expert_bytes);

                            // Compact [n_act_dec] ids (0..n_act_dec-1, ZERO -1 sentinels -> 0-FLOPs skip & Metal-safe!)
                            ggml_tensor * inp_ids = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, n_act_dec, 1);
                            ggml_tensor * inp_wts = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, 1, n_act_dec, 1);
                            ggml_set_input(inp_ids);
                            ggml_set_input(inp_wts);

                            ggml_tensor * h_3d    = ggml_reshape_3d(mctx, slice1(mctx, act_moe_in_), n_embd, 1, 1);
                            ggml_tensor * gate_up = ggml_mul_mat_id(mctx, w_gu, h_3d, inp_ids);
                            ggml_tensor * gate_t  = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], 1, gate_up->nb[1], gate_up->nb[2], 0);
                            ggml_tensor * up_t    = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], 1, gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                            ggml_tensor * act     = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
                            act = ggml_mul(mctx, act, ggml_sigmoid(mctx, gate_t));
                            if (hp.situ_linear_beta > 0.0f) {
                                up_t = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
                            }
                            ggml_tensor * dn_s_dec = ggml_needs_scale(w_dn->type) ? ggml_view_1d(mctx, unit_scale_t_, w_dn->ne[2], 0) : nullptr;
                            ggml_tensor * exp_out = ggml_mul(mctx, ggml_mul_mat_id_ext(mctx, w_dn, ggml_mul(mctx, act, up_t), inp_ids, dn_s_dec, nullptr), inp_wts);
                            moe_sum = ggml_view_2d(mctx, exp_out, n_embd, 1, exp_out->nb[2], 0);
                            for (int k = 1; k < n_act_dec; ++k) {
                                moe_sum = ggml_add(mctx, moe_sum, ggml_view_2d(mctx, exp_out, n_embd, 1, exp_out->nb[2], k * exp_out->nb[1]));
                            }
                            ggml_tensor * h_conv = op_convolve(mctx, mgf, moe_sum, L.ffn_post_conv, nullptr,
                                                               sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, 1);
                            ggml_tensor * h_out  = ggml_add(mctx, slice1(mctx, act_ffn_inp_), h_conv);
                            ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice1(mctx, act_cur_)));

                            ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                            ggml_backend_tensor_set(inp_ids, local_ids, 0, (size_t) n_act_dec * sizeof(int32_t));
                            ggml_backend_tensor_set(inp_wts, local_wts, 0, (size_t) n_act_dec * sizeof(float));
                            ggml_backend_graph_compute(backend_main_, mgf);
                        } else {
                            ggml_tensor * z = ggml_fill(mctx, ggml_new_tensor_2d(mctx, GGML_TYPE_F32, n_embd, 1), 0.0f);
                            ggml_tensor * h_conv = op_convolve(mctx, mgf, z, L.ffn_post_conv, nullptr,
                                                               sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, 1);
                            ggml_tensor * h_out  = ggml_add(mctx, slice1(mctx, act_ffn_inp_), h_conv);
                            ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice1(mctx, act_cur_)));
                            ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                            ggml_backend_graph_compute(backend_main_, mgf);
                        }
                        ggml_free(mctx);
                    } else {
                        if (!cpu_moe_.moe_ffn_decode(
                                h_ptr, inp_ptr, gu_arr, L.gate_up_loc.type, dn_arr, L.down_loc.type,
                                cw_ptr, st_ptr, (int32_t) n_embd, hp.ff_exp(il), (int32_t) n_conv,
                                hp.situ_beta, hp.situ_linear_beta, out_ptr)) {
                            return false;
                        }
                        if (!is_host_acts) {
                            ggml_backend_tensor_set(act_cur_, tmp_out.data(), 0, tmp_out.size() * sizeof(float));
                            ggml_backend_tensor_set(sconv_state_[il], tmp_conv_st.data(), conv_st_off_bytes, tmp_conv_st.size() * sizeof(float));
                        }
                    }
                }
                moe_us_accum += std::chrono::duration<double, std::micro>(Clock::now() - tm0).count();
            }

            if (using_cuda_ops_) {
#ifdef USUZUMI_USE_CUDA
                if (dec_post_cuda_fused_) {
                    if (!usuzumi_cuda_depth_mix_rmsnorm_1q(
                            static_cast<const float *>(act_block_stack_->data), dec_post_n_blocks_,
                            static_cast<const float *>(act_cur_->data),
                            static_cast<const float *>(model_.output_res_query->data),
                            static_cast<const float *>(model_.output_norm->data),
                            (int32_t) n_embd, hp.f_norm_rms_eps,
                            static_cast<float *>(act_ctrl_gate_->data),
                            static_cast<float *>(act_moe_in_->data), cuda_stream_)) return false;
                }
#endif
                ggml_backend_graph_compute_async(backend_main_, dec_post_mg_.gf);
#ifdef USUZUMI_USE_CUDA
                if (dec_post_cuda_fused_) {
                    if (!usuzumi_cuda_argmax_f32(
                            static_cast<const float *>(dec_post_mg_.out_logits->data),
                            (int32_t) hp.n_vocab_unpadded,
                            cuda_scratch_.d_prefill_sum,
                            cuda_scratch_.d_batch_ids,
                            cuda_scratch_.d_ids,
                            cuda_stream_)) return false;
                }
#endif
                ggml_backend_synchronize(backend_main_);
            } else if (gpu_t1_fast) {
                ggml_backend_graph_compute_async(backend_main_, dec_post_mg_.gf);
                ggml_backend_synchronize(backend_main_);
            } else {
                ggml_backend_graph_compute(backend_main_, dec_post_mg_.gf);
            }
        }

        if (out_logits) {
            out_logits->resize((size_t) hp.n_vocab_unpadded);
            ggml_backend_tensor_get(dec_post_mg_.out_logits, out_logits->data(), 0, (size_t) hp.n_vocab_unpadded * sizeof(float));
            if (dec_post_cuda_fused_ && hp.f_final_logit_softcapping != 0.0f) {
                const float cap = hp.f_final_logit_softcapping;
                const float inv_cap = 1.0f / cap;
                for (float & v : *out_logits) v = cap * std::tanh(v * inv_cap);
            }
        }
        if (out_argmax) {
#ifdef USUZUMI_USE_CUDA
            if (dec_post_cuda_fused_) {
                usuzumi_cuda_memcpy_d2h_sync(out_argmax, cuda_scratch_.d_ids, sizeof(int32_t), cuda_stream_);
            } else
#endif
            {
                ggml_backend_tensor_get(dec_post_mg_.out_argmax, out_argmax, 0, sizeof(int32_t));
            }
        }
        auto t_end = Clock::now();
        if (cfg_.profile_ops) {
            double total_us = std::chrono::duration<double, std::micro>(t_end - t0).count();
            double prep_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
            prof_prep_us_ += prep_us;
            prof_moe_us_  += moe_us_accum;
            prof_gpu_us_  += (total_us - prep_us - moe_us_accum);
            prof_steps_   += 1;
            prof_nodes_    = 48;
        }
        n_past_ += 1;
        if (!qsa_layers_.empty() && (n_past_ / 4) > qsa_pooled_blocks_) {
            update_qsa_pooled_blocks(qsa_pooled_blocks_, n_past_ / 4);
        }
        return true;
    }

    auto slice_act = [&](ggml_context * ctx, ggml_tensor * t) -> ggml_tensor * {
        return ggml_view_2d(ctx, t, n_embd, n_tokens, t->nb[1], 0);
    };

    // 1) Pre-graph: tok_embd + tok_norm (or direct raw vision embeddings bypassing tok_norm!) -> act_cur_, tau -> act_tau_
    {
        const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
        ggml_init_params gp = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 128, false);

        ggml_tensor * inp_tok = nullptr;
        if (is_embd_in) {
            ggml_backend_tensor_set(act_cur_, embd, 0, (size_t) n_tokens * n_embd * sizeof(float));
        } else {
            inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(inp_tok);
            ggml_tensor * cur = op_rms_norm(ctx, ggml_get_rows(ctx, model_.tok_embd, inp_tok), model_.tok_norm, hp.f_norm_rms_eps);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, cur, slice_act(ctx, act_cur_)));
        }

        ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_pos);

        ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
        tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / (float) hp.n_log_scale_floor), 1.0f, INFINITY));
        tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, hp.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
        ggml_tensor * dst_tau = ggml_view_3d(ctx, act_tau_, 1, 1, n_tokens, act_tau_->nb[1], act_tau_->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, tau, dst_tau));

        ggml_gallocr_alloc_graph(alloc_layer_, gf);
        if (inp_tok) ggml_backend_tensor_set_async(backend_main_, inp_tok, tokens, 0, (size_t) n_tokens * sizeof(int32_t));
        ggml_backend_tensor_set_async(backend_main_, inp_pos, host_pos_.data(), 0, host_pos_.size() * sizeof(int32_t));
        ggml_backend_graph_compute(backend_main_, gf);
        ggml_free(ctx);
    }

    // Build virtual execution schedule (48L, or 24/48L / 36/48L when Coda-preserving LLKV projector is active!)
    const bool use_llkv = allow_llkv && (llkv_mode_ == 24 || llkv_mode_ == 36) &&
                          (n_tokens >= cfg_.llkv_min_tokens) && !llkv_targets_.empty();
    const int exec_passes = !use_llkv ? hp.n_passes : (llkv_mode_ == 24 ? 1 : std::min(2, hp.n_passes));

    struct VLayer {
        int il;
        int ip;
        int pass; // -1 = prelude/coda, 0/1/2 = core pass
        int k_used;
        bool llkv_project_after = false; // run LLKV projector right after last executed core layer!
    };
    std::vector<VLayer> schedule;
    schedule.reserve(hp.n_layer);
    for (int il = 0; il < hp.core_start; ++il) schedule.push_back({il, il, -1, k_edge, false});
    for (int pass = 0; pass < exec_passes; ++pass) {
        for (int ip = hp.core_start; ip < hp.core_end; ++ip) {
            int il = (pass == 0) ? ip : hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip - hp.core_start);
            bool last_core = use_llkv && (exec_passes < hp.n_passes) && (pass == exec_passes - 1) && (ip == hp.core_end - 1);
            schedule.push_back({il, ip, pass, k_core, last_core});
        }
    }
    for (int il = hp.core_end; il < hp.n_phys; ++il) schedule.push_back({il, il, -1, k_edge, false});

    int n_blocks = 0;
    int n_pre_blocks = 0;
    int n_bank = 0;
    double moe_us_accum = 0.0;

    // 2) Execute 48 virtual layers one-by-one with 1-layer lookahead NVMe prefetch + evolved fused CUDA MoE!
    for (int v = 0; v < (int) schedule.size(); ++v) {
        const auto & vl = schedule[v];
        const int il = vl.il;
        const int ip = vl.ip;
        const auto & L = model_.layers[ip];

        // Kick off non-blocking async Tier-3 NVMe prefetch for NEXT virtual layer v+1 using last-token locality!
        if (cfg_.vram_cache_mib > 0 && v + 1 < (int) schedule.size()) {
            const int next_ip = schedule[v + 1].ip;
            for (int32_t peid : last_expert_ids_[v + 1]) {
                expert_cache_.prefetch_async(next_ip, peid);
            }
        }

        // Loop pass boundary transitions (exact match to inkling2-loop.cpp:475-486)
        if (vl.pass == 0 && ip == hp.core_start) {
            n_pre_blocks = n_blocks;
            ggml_backend_synchronize(backend_main_);
            ggml_backend_tensor_copy(act_cur_, act_prelude_);
        } else if (vl.pass > 0 && ip == hp.core_start) {
            // bank = blocks[n_pre_blocks + 1 .. n_blocks - 1], bank_out = cur, cur = prelude, blocks = prelude_blocks
            ggml_backend_synchronize(backend_main_);
            n_bank = 0;
            for (int bi = n_pre_blocks + 1; bi < n_blocks; ++bi) {
                ggml_backend_tensor_copy(act_blocks_[bi], act_bank_[n_bank++]);
            }
            ggml_backend_tensor_copy(act_cur_, act_bank_out_);
            ggml_backend_tensor_copy(act_prelude_, act_cur_);
            n_blocks = n_pre_blocks;
        }

        // Step A: Attention + DepthMix + LoopCtrl + ffn_norm (1-layer ggml micro-graph)
        {
            const size_t sz = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false);
            ggml_init_params gp = { sz, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 512, false);

            const bool is_swa = hp.is_swa(il);
            const int64_t n_head    = hp.head(il);
            const int64_t n_head_kv = hp.head_kv(il);
            const int64_t head_dim  = hp.n_embd_head;
            const int64_t n_embd_kv = head_dim * n_head_kv;
            const int32_t n_kv_view = is_swa ? n_kv_s_view : n_kv_f_view;

            ggml_tensor * inp_k_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_tensor * inp_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_view, n_tokens);
            ggml_tensor * inp_rel   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_view, n_tokens);
            ggml_set_input(inp_k_idx);
            ggml_set_input(inp_mask);
            ggml_set_input(inp_rel);
            ggml_tensor * inp_qsa_pidx  = nullptr;
            ggml_tensor * inp_qsa_pmask = nullptr;
            ggml_tensor * inp_qsa_tidx  = nullptr;
            const int32_t qsa_thresh = (cfg_.qsa_prefill_min_ctx > 0) ? cfg_.qsa_prefill_min_ctx : 65536;
            if (!is_swa && !qsa_layers_.empty() && n_kv_f_view > qsa_thresh) {
                const int32_t n_pool = n_kv_f_view / 4;
                inp_qsa_pidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_pool);
                inp_qsa_pmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, n_tokens);
                inp_qsa_tidx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_tokens);
                ggml_set_input(inp_qsa_pidx);
                ggml_set_input(inp_qsa_pmask);
                ggml_set_input(inp_qsa_tidx);
            }

            MixCache mc{ctx, n_embd, n_tokens, (backend_main_ == backend_cpu_), {}};
            ggml_tensor * cur_t = slice_act(ctx, act_cur_);
            ggml_tensor * tau_t = ggml_view_3d(ctx, act_tau_, 1, 1, n_tokens, act_tau_->nb[1], act_tau_->nb[2], 0);

            std::vector<ggml_tensor *> blocks_v;
            blocks_v.reserve((size_t) n_blocks);
            for (int bi = 0; bi < n_blocks; ++bi) blocks_v.push_back(slice_act(ctx, act_blocks_[bi]));

            const LoopLayerWeights * loop = (vl.pass > 0) ? &model_.loop_layers[ip - hp.core_start] : nullptr;
            ggml_tensor * messages = nullptr;
            if (loop) {
                std::vector<ggml_tensor *> bank_v;
                for (int bi = 0; bi < n_bank; ++bi) bank_v.push_back(slice_act(ctx, act_bank_[bi]));
                messages = mc.mix(bank_v, slice_act(ctx, act_bank_out_), loop->msg_query);
            }
            auto get_msg = [&](int ctrl) {
                return ggml_reshape_2d(ctx, ggml_cont(ctx,
                    ggml_view_3d(ctx, messages, 1, n_embd, n_tokens,
                                 messages->nb[1], messages->nb[2], ctrl * messages->nb[0])),
                    n_embd, n_tokens);
            };

            ggml_tensor * inpSA = cur_t;
            ggml_tensor * inputs[3] = {cur_t, cur_t, cur_t};
            if (L.attn_res_query) {
                ggml_tensor * mixed = mc.mix(blocks_v, cur_t, L.attn_res_query);
                for (int j = 0; j < 3; ++j) {
                    inputs[j] = ggml_reshape_2d(ctx, ggml_cont(ctx,
                        ggml_view_3d(ctx, mixed, 1, n_embd, n_tokens,
                                     mixed->nb[1], mixed->nb[2], (is_swa ? 0 : j) * mixed->nb[0])),
                        n_embd, n_tokens);
                }
            }
            if (messages) {
                for (int j = 0; j < 3; ++j) inputs[j] = op_control(ctx, inputs[j], get_msg(j), *loop, j, n_embd, n_tokens);
            }
            ggml_tensor * qsa_feat = (!is_swa && !qsa_layers_.empty()) ? inputs[0] : nullptr;
            if (is_swa && messages) {
                for (int j = 0; j < 3; ++j) inputs[j] = op_rms_norm(ctx, inputs[j], L.attn_norm, hp.f_norm_rms_eps);
            } else if (is_swa) {
                inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_norm, hp.f_norm_rms_eps);
                inputs[1] = inputs[2] = inputs[0];
            } else {
                inputs[0] = op_rms_norm(ctx, inputs[0], L.attn_q_inp_norm, hp.f_norm_rms_eps);
                inputs[1] = op_rms_norm(ctx, inputs[1], L.attn_k_inp_norm, hp.f_norm_rms_eps);
                inputs[2] = op_rms_norm(ctx, inputs[2], L.attn_v_inp_norm, hp.f_norm_rms_eps);
            }

            // Self-Attention (vertically packed Q+Gate+K+V on SWA layers, or Q+Gate and K+V!)
            ggml_tensor * Qcur = nullptr, * gate_pre = nullptr, * Rcur = nullptr, * sinks_q = nullptr;
            ggml_tensor * K_lin = nullptr, * V_lin = nullptr;
            if (L.w_qkv_pack && inputs[0] == inputs[1] && inputs[1] == inputs[2]) {
                ggml_tensor * qkvp = ggml_mul_mat(ctx, L.w_qkv_pack, inputs[0]);
                auto sl = [&](int64_t off, int64_t nr) {
                    ggml_tensor * vw = ggml_view_2d(ctx, qkvp, nr, n_tokens, qkvp->nb[1], off * qkvp->nb[0]);
                    return (n_tokens == 1) ? vw : ggml_cont(ctx, vw);
                };
                Qcur     = sl(L.q_pack_off_q, L.q_pack_n_q);
                gate_pre = (L.q_pack_off_gate >= 0) ? sl(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                    Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = sl(L.q_pack_off_sink, L.q_pack_n_sink);
                } else if (L.q_pack_off_rel >= 0) {
                    Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                    sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
                } else {
                    op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                }
                K_lin    = sl(L.qkv_pack_off_k, L.qkv_pack_n_k);
                V_lin    = sl(L.qkv_pack_off_v, L.qkv_pack_n_v);
            } else {
                if (L.w_q_pack) {
                    ggml_tensor * qp = ggml_mul_mat(ctx, L.w_q_pack, inputs[0]);
                    auto sl = [&](int64_t off, int64_t nr) {
                        ggml_tensor * vw = ggml_view_2d(ctx, qp, nr, n_tokens, qp->nb[1], off * qp->nb[0]);
                        return (n_tokens == 1) ? vw : ggml_cont(ctx, vw);
                    };
                    Qcur     = sl(L.q_pack_off_q, L.q_pack_n_q);
                    gate_pre = (L.q_pack_off_gate >= 0) ? sl(L.q_pack_off_gate, L.q_pack_n_gate) : ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                    if (L.q_pack_off_rel >= 0 && L.q_pack_off_sink >= 0) {
                        Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                        sinks_q = sl(L.q_pack_off_sink, L.q_pack_n_sink);
                    } else if (L.q_pack_off_rel >= 0) {
                        Rcur    = sl(L.q_pack_off_rel,  L.q_pack_n_rel);
                        sinks_q = ggml_mul_mat(ctx, L.attn_sink_proj, inputs[0]);
                    } else {
                        op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                    }
                } else {
                    Qcur     = ggml_mul_mat(ctx, L.wq, inputs[0]);
                    gate_pre = ggml_mul_mat(ctx, L.wqkv_gate, inputs[0]);
                    op_rel_sink(ctx, L, inputs[0], n_tokens, Rcur, sinks_q);
                }

                if (L.w_kv_pack && inputs[1] == inputs[2]) {
                    ggml_tensor * kvp = ggml_mul_mat(ctx, L.w_kv_pack, inputs[1]);
                    ggml_tensor * ks = ggml_view_2d(ctx, kvp, L.kv_pack_n_k, n_tokens, kvp->nb[1], L.kv_pack_off_k * kvp->nb[0]);
                    ggml_tensor * vs = ggml_view_2d(ctx, kvp, L.kv_pack_n_v, n_tokens, kvp->nb[1], L.kv_pack_off_v * kvp->nb[0]);
                    K_lin = (n_tokens == 1) ? ks : ggml_cont(ctx, ks);
                    V_lin = (n_tokens == 1) ? vs : ggml_cont(ctx, vs);
                } else {
                    K_lin = ggml_mul_mat(ctx, L.wk, inputs[1]);
                    V_lin = ggml_mul_mat(ctx, L.wv, inputs[2]);
                }
            }

            ggml_tensor * hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
            ggml_tensor * Kcur = op_convolve(ctx, gf, K_lin, L.attn_k_conv,
                is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_k_conv_proj, inputs[1]),
                sconv_state_[il], 0, n_conv, n_tokens, hist_t);
            ggml_tensor * Vcur = op_convolve(ctx, gf, V_lin, L.attn_v_conv,
                is_swa ? nullptr : ggml_mul_mat(ctx, L.attn_v_conv_proj, inputs[2]),
                sconv_state_[il], n_embd_kv, n_conv, n_tokens, hist_t);

            Qcur = op_clip(ctx, ggml_reshape_3d(ctx, Qcur, head_dim, n_head, n_tokens), L.attn_q_clip, hp.f_qk_clip);
            Kcur = op_clip(ctx, ggml_reshape_3d(ctx, Kcur, head_dim, n_head_kv, n_tokens), nullptr, hp.f_qk_clip);
            Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, head_dim, n_head_kv, n_tokens), hp.f_norm_rms_eps);
            Rcur = op_clip(ctx, ggml_reshape_3d(ctx, Rcur, hp.n_relative, n_head, n_tokens), L.attn_rel_clip, hp.f_relative_clip);
            if (!is_swa) {
                Qcur = ggml_mul(ctx, Qcur, tau_t);
                Rcur = ggml_mul(ctx, Rcur, tau_t);
            }

            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_[il], ggml_reshape_2d(ctx, Kcur, n_embd_kv, n_tokens), inp_k_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_[il], ggml_reshape_2d(ctx, Vcur, n_embd_kv, n_tokens), inp_k_idx));

            ggml_tensor * K_all = ggml_view_3d(ctx, k_cache_[il], head_dim, n_head_kv, n_kv_view,
                                               ggml_row_size(cfg_.kv_type, head_dim), k_cache_[il]->nb[1], 0);
            ggml_tensor * V_all = ggml_view_3d(ctx, v_cache_[il], head_dim, n_head_kv, n_kv_view,
                                               ggml_row_size(cfg_.kv_type, head_dim), v_cache_[il]->nb[1], 0);
            ggml_tensor * Q_fa = ggml_permute(ctx, Qcur,  0, 2, 1, 3);
            ggml_tensor * K_fa = ggml_permute(ctx, K_all, 0, 2, 1, 3);
            ggml_tensor * V_fa = ggml_permute(ctx, V_all, 0, 2, 1, 3);

            ggml_tensor * table = (n_tokens > 1 && ggml_is_contiguous(Rcur))
                ? ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.attn_rel_bias, ggml_reshape_2d(ctx, Rcur, Rcur->ne[0], n_head * n_tokens)),
                                  L.attn_rel_bias->ne[1], n_head, n_tokens)
                : ggml_mul_mat(ctx, L.attn_rel_bias, Rcur);
            table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks_q, 1, n_head, n_tokens));
            ggml_tensor * zero_s = ggml_view_1d(ctx, zero_sinks_t_, n_head, 0);

            ggml_tensor * qsa_mask = (!is_swa && qsa_feat)
                ? build_qsa_mask(ctx, gf, il, n_tokens, n_kv_f_view, qsa_feat, inp_k_idx, inp_mask,
                                 inp_qsa_pidx, inp_qsa_pmask, inp_qsa_tidx)
                : nullptr;
            ggml_tensor * attn = op_flash_or_std_attn(ctx, backend_main_, Q_fa, K_fa, V_fa,
                                                      qsa_mask ? qsa_mask : inp_mask,
                                                      table, inp_rel, zero_s, head_dim, n_head, n_tokens,
                                                      qsa_mask ? cfg_.qsa_budget : 0);

            attn = ggml_reshape_2d(ctx, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
            attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_pre));
            ggml_tensor * h = op_convolve(ctx, gf, ggml_mul_mat(ctx, L.wo, attn), L.attn_post_conv, nullptr,
                                          sconv_state_[il], 2 * n_embd_kv, n_conv, n_tokens, hist_t);

            // Residual block boundary
            if (ip % hp.attn_res_block_size == 0) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, inpSA, slice_act(ctx, act_blocks_[n_blocks])));
                blocks_v.push_back(inpSA);
                n_blocks++;
            } else {
                h = ggml_add(ctx, inpSA, h);
                ggml_build_forward_expand(gf, h);
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx, h, slice_act(ctx, act_ffn_inp_)));

            // MoE pre-norm: depth-mix -> optional loop control -> ffn_norm -> act_moe_in_
            ggml_tensor * mh = ggml_reshape_2d(ctx, mc.mix(blocks_v, h, L.ffn_res_query), n_embd, n_tokens);
            if (messages) mh = op_control(ctx, mh, get_msg(3), *loop, 3, n_embd, n_tokens);
            mh = op_rms_norm(ctx, mh, L.ffn_norm, hp.f_norm_rms_eps);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, mh, slice_act(ctx, act_moe_in_)));

            ggml_gallocr_alloc_graph(alloc_layer_, gf);
            if (is_swa) {
                ggml_backend_tensor_set_async(backend_main_, inp_k_idx, host_k_idx_s_.data(), 0, host_k_idx_s_.size() * sizeof(int64_t));
                ggml_backend_tensor_set_async(backend_main_, inp_mask,  host_mask_s_.data(),  0, host_mask_s_.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set_async(backend_main_, inp_rel,   host_rel_s_.data(),   0, host_rel_s_.size() * sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend_main_, inp_k_idx, host_k_idx_f_.data(), 0, host_k_idx_f_.size() * sizeof(int64_t));
                ggml_backend_tensor_set_async(backend_main_, inp_mask,  host_mask_f_.data(),  0, host_mask_f_.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set_async(backend_main_, inp_rel,   host_rel_f_.data(),   0, host_rel_f_.size() * sizeof(int32_t));
                if (inp_qsa_pidx && inp_qsa_pmask && inp_qsa_tidx) {
                    std::vector<int32_t> q_pidx, q_tidx;
                    std::vector<ggml_fp16_t> q_pmask;
                    fill_qsa_host_inputs(n_tokens, n_kv_f_view, &q_pidx, q_pmask, q_tidx);
                    ggml_backend_tensor_set_async(backend_main_, inp_qsa_pidx,  q_pidx.data(),  0, q_pidx.size() * sizeof(int32_t));
                    ggml_backend_tensor_set_async(backend_main_, inp_qsa_pmask, q_pmask.data(), 0, q_pmask.size() * sizeof(ggml_fp16_t));
                    ggml_backend_tensor_set_async(backend_main_, inp_qsa_tidx,  q_tidx.data(),  0, q_tidx.size() * sizeof(int32_t));
                }
            }
            ggml_backend_graph_compute(backend_main_, gf);
            ggml_free(ctx);
        }

        // Step B: Expert-Centric Grouped Batch Prefill (EACH unique active expert loaded AT MOST ONCE per layer,
        // hit-first ordering to eliminate cache thrashing, L1/L3 weight reuse across all m_e tokens!)
        auto tm0 = Clock::now();
        const int32_t k_exec = std::clamp<int32_t>(vl.k_used, 1, CpuExpertPtrArray::MAX_K);
        const int32_t native_k = (cfg_.ced_native_k > 0) ? std::max(cfg_.ced_native_k, k_exec) : k_exec;
        const int64_t n_embd_kv = hp.embd_k_gqa(il);
        const size_t conv_st_off_bytes = (size_t)(2 * n_embd_kv + n_embd) * (size_t)(n_conv - 1) * sizeof(float);
        const bool is_host_acts = ggml_backend_buffer_is_host(act_buf_);

#ifdef USUZUMI_USE_CUDA
        if (using_cuda_ops_) {
            const float * d_h_all   = static_cast<const float *>(act_moe_in_->data);
            const float * d_inp_all = static_cast<const float *>(act_ffn_inp_->data);
            float       * d_out_all = static_cast<float *>(act_cur_->data);
            float       * d_conv_st_ffn = reinterpret_cast<float *>(static_cast<uint8_t *>(sconv_state_[il]->data) + conv_st_off_bytes);
            const float * d_conv_w_ffn  = static_cast<const float *>(L.ffn_post_conv->data);

            // 1) ONE Batch 1-Pass CED Router kernel + ONE pinned D2H across ALL n_tokens!
            std::vector<int32_t> batch_ids((size_t) n_tokens * k_exec);
            std::vector<float>   batch_wts((size_t) n_tokens * k_exec);
            if (!usuzumi_cuda_ced_router_batch(
                    d_h_all, n_tokens, L.ffn_gate_inp->data, L.ffn_gate_inp->type,
                    L.ffn_exp_probs_b ? static_cast<const float *>(L.ffn_exp_probs_b->data) : nullptr,
                    (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                    cuda_scratch_, cuda_stream_, batch_ids.data(), batch_wts.data(),
                    L.ffn_down_exps_s ? static_cast<const float *>(L.ffn_down_exps_s->data) : nullptr)) {
                return false;
            }
            last_expert_ids_[v].assign(
                batch_ids.data() + (size_t)(n_tokens - 1) * k_exec,
                batch_ids.data() + (size_t) n_tokens * k_exec);

            // 2) Bucket assignments by unique expert ID: O(n_tokens * k_exec)
            std::vector<std::vector<int32_t>> exp_toks((size_t) hp.n_expert);
            std::vector<std::vector<float>>   exp_wts ((size_t) hp.n_expert);
            for (int32_t t = 0; t < n_tokens; ++t) {
                for (int32_t k = 0; k < k_exec; ++k) {
                    int32_t e = batch_ids[(size_t) t * k_exec + k];
                    if (e >= 0 && e < hp.n_expert) {
                        exp_toks[e].push_back(t);
                        exp_wts[e].push_back(batch_wts[(size_t) t * k_exec + k]);
                    }
                }
            }

            // Collect active experts: put Tier-1 VRAM hits FIRST (zero eviction before finishing all hits!),
            // then cold misses sorted by frequency (heaviest m_e first)!
            std::vector<int32_t> active_exps;
            active_exps.reserve((size_t) hp.n_expert);
            for (int32_t e = 0; e < hp.n_expert; ++e) {
                if (!exp_toks[e].empty()) active_exps.push_back(e);
            }
            if (cfg_.vram_cache_mib > 0) {
                std::vector<uint8_t> in_t1((size_t) hp.n_expert, 0);
                for (int32_t e : active_exps) {
                    in_t1[e] = expert_cache_.is_in_tier1(ip, e) ? 1 : 0;
                }
                std::sort(active_exps.begin(), active_exps.end(), [&](int32_t a, int32_t b) {
                    if (in_t1[a] != in_t1[b]) return in_t1[a] > in_t1[b];
                    return exp_toks[a].size() > exp_toks[b].size();
                });
            }

            const int32_t n_act = (int32_t) active_exps.size();
            const int32_t pf_chunk_e = (cfg_.vram_cache_mib >= 2048) ? 128 : 64;
            if (cfg_.vram_cache_mib > 0 && (n_tokens >= 16 || all_argmax) && n_act > 0 && ensure_gpu_stage_buffers(std::min<int32_t>(pf_chunk_e, n_act))) {
                // FAST NATIVE GPU MMQ/DP4A (or optional FP16 Tensor Core) TILED GEMM PREFILL!
                // Packs up to 128 active experts in ONE single chunk (eliminates 4x redundant SITU/alloc overhead!)
                const int64_t n_ff = hp.ff_exp(il);
                uint8_t * stage_gu_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(gpu_stage_gu_buf_));
                uint8_t * stage_dn_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(gpu_stage_dn_buf_));
                std::vector<int32_t> exp_to_local((size_t) hp.n_expert, -1);
                std::vector<int32_t> local_ids((size_t) n_tokens * k_exec);
                std::vector<float>   local_wts((size_t) n_tokens * k_exec);

                int32_t n_chunks = (n_act + pf_chunk_e - 1) / pf_chunk_e;
                for (int32_t ch = 0; ch < n_chunks; ++ch) {
                    const int32_t c_start = ch * pf_chunk_e;
                    const int32_t c_cnt   = std::min<int32_t>(pf_chunk_e, n_act - c_start);
                    std::fill(exp_to_local.begin(), exp_to_local.end(), -1);

                    // Resolve chunk's experts in groups of 8 (overlapping NVMe lookahead) and pack D2D into stage buffers
                    for (int32_t sub = 0; sub < c_cnt; sub += 8) {
                        int32_t sub_cnt = std::min<int32_t>(8, c_cnt - sub);
                        for (int32_t p = c_start + sub + sub_cnt; p < std::min<int32_t>(n_act, c_start + sub + sub_cnt + 8); ++p) {
                            expert_cache_.prefetch_async(ip, active_exps[p]);
                        }
                        ExpertSliceDevicePtrs ptrs[8];
                        expert_cache_.resolve_experts(ip, active_exps.data() + c_start + sub, sub_cnt, cuda_stream_, ptrs, false);
                        for (int32_t j = 0; j < sub_cnt; ++j) {
                            const int32_t local_i = sub + j;
                            exp_to_local[active_exps[c_start + local_i]] = local_i;
                            usuzumi_cuda_memcpy_d2d_async(
                                stage_gu_base + (size_t) local_i * L.gate_up_expert_bytes,
                                ptrs[j].gate_up, (size_t) L.gate_up_expert_bytes, cuda_stream_);
                            usuzumi_cuda_memcpy_d2d_async(
                                stage_dn_base + (size_t) local_i * L.down_expert_bytes,
                                ptrs[j].down, (size_t) L.down_expert_bytes, cuda_stream_);
                        }
                    }

                    // Build local routing ids/weights for this chunk (out-of-chunk slots get sentinel -1 -> 0-FLOPs skip!)
                    // On Metal (mul_mv_id without simdgroup_mm), id=-1 causes negative-offset OOB read -> NaN*0=NaN.
                    // Map skipped/out-of-chunk slots to safe id=0 with weight=0.0f on Metal; keep -1 zero-skip on CPU/CUDA/Vulkan!
                    const std::string bname_pf = ggml_backend_name(backend_main_);
                    const bool metal_no_neg_id = (bname_pf.rfind("MTL", 0) == 0 || bname_pf.rfind("Metal", 0) == 0);
                    for (int32_t t = 0; t < n_tokens; ++t) {
                        for (int32_t k = 0; k < k_exec; ++k) {
                            const size_t pos = (size_t) t * k_exec + k;
                            const int32_t e  = batch_ids[pos];
                            const int32_t le = (e >= 0 && e < hp.n_expert) ? exp_to_local[e] : -1;
                            local_ids[pos] = (le >= 0) ? le : (metal_no_neg_id ? 0 : -1);
                            local_wts[pos] = (le >= 0) ? batch_wts[pos] : 0.0f;
                        }
                    }

                    // Build compact ggml_mul_mat_id MMQ graph for this chunk (and fuse short_conv + residual on last chunk!)
                    const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
                    ggml_context * mctx = ggml_init({ sz, nullptr, true });
                    ggml_cgraph  * mgf  = ggml_new_graph_custom(mctx, 128, false);

                    ggml_tensor * w_gu = ggml_new_tensor_3d(mctx, L.gate_up_loc.type, n_embd, 2 * n_ff, c_cnt);
                    w_gu->buffer = gpu_stage_gu_buf_;
                    w_gu->data   = stage_gu_base;
                    ggml_tensor * w_dn = ggml_new_tensor_3d(mctx, L.down_loc.type, n_ff, n_embd, c_cnt);
                    w_dn->buffer = gpu_stage_dn_buf_;
                    w_dn->data   = stage_dn_base;
                    zero_stage_tail(mctx, gpu_stage_gu_buf_, (size_t) c_cnt * L.gate_up_expert_bytes);
                    zero_stage_tail(mctx, gpu_stage_dn_buf_, (size_t) c_cnt * L.down_expert_bytes);

                    ggml_tensor * inp_ids = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, k_exec, n_tokens);
                    ggml_tensor * inp_wts = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, 1, k_exec, n_tokens);
                    ggml_set_input(inp_ids);
                    ggml_set_input(inp_wts);

                    ggml_tensor * w_gu_use = w_gu;
                    ggml_tensor * w_dn_use = w_dn;
                    ggml_tensor * h_3d    = ggml_reshape_3d(mctx, slice_act(mctx, act_moe_in_), n_embd, 1, n_tokens);
                    ggml_tensor * gate_up = ggml_mul_mat_id(mctx, w_gu_use, h_3d, inp_ids);
                    ggml_tensor * gate_t  = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], 0);
                    ggml_tensor * up_t    = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                    ggml_tensor * act = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
                    act = ggml_mul(mctx, act, ggml_sigmoid(mctx, gate_t));
                    if (hp.situ_linear_beta > 0.0f) {
                        up_t = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
                    }
                    ggml_tensor * dn_s_pf = ggml_needs_scale(w_dn_use->type) ? ggml_view_1d(mctx, unit_scale_t_, w_dn_use->ne[2], 0) : nullptr;
                    ggml_tensor * exp_out = ggml_mul(mctx, ggml_mul_mat_id_ext(mctx, w_dn_use, ggml_mul(mctx, act, up_t), inp_ids, dn_s_pf, nullptr), inp_wts);
                    ggml_tensor * ch_sum = ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], 0);
                    for (int32_t k = 1; k < k_exec; ++k) {
                        ch_sum = ggml_add(mctx, ch_sum, ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], k * exp_out->nb[1]));
                    }

                    ggml_tensor * acc = (ch == 0) ? ch_sum : ggml_add(mctx, slice_act(mctx, act_moe_sum_), ch_sum);
                    if (ch + 1 < n_chunks) {
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, acc, slice_act(mctx, act_moe_sum_)));
                    } else {
                        ggml_tensor * ffn_hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
                        ggml_tensor * h_conv = op_convolve(mctx, mgf, acc, L.ffn_post_conv, nullptr,
                                                           sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, n_tokens, ffn_hist_t);
                        ggml_tensor * h_out  = ggml_add(mctx, slice_act(mctx, act_ffn_inp_), h_conv);
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice_act(mctx, act_cur_)));
                    }

                    ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                    ggml_backend_tensor_set(inp_ids, local_ids.data(), 0, local_ids.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(inp_wts, local_wts.data(), 0, local_wts.size() * sizeof(float));
                    ggml_backend_graph_compute(backend_main_, mgf);
                    ggml_free(mctx);
                }
            } else {
                // Small-batch (n_tokens < 16) or resident fallback: evolved L1-tiled expert batch kernels
                std::vector<int32_t> flat_toks;
                std::vector<float>   flat_wts;
                std::vector<int32_t> exp_offsets(active_exps.size());
                flat_toks.reserve((size_t) n_tokens * k_exec);
                flat_wts.reserve ((size_t) n_tokens * k_exec);
                for (size_t i = 0; i < active_exps.size(); ++i) {
                    int32_t e = active_exps[i];
                    exp_offsets[i] = (int32_t) flat_toks.size();
                    flat_toks.insert(flat_toks.end(), exp_toks[e].begin(), exp_toks[e].end());
                    flat_wts.insert (flat_wts.end(),  exp_wts[e].begin(),  exp_wts[e].end());
                }

                if (!usuzumi_cuda_prefill_prep(d_h_all, n_tokens, (int32_t) n_embd, cuda_scratch_, cuda_stream_)) return false;
                if (!usuzumi_cuda_prefill_upload_assigns(flat_toks.data(), flat_wts.data(), (int32_t) flat_toks.size(), cuda_scratch_, cuda_stream_)) return false;

                if (cfg_.vram_cache_mib > 0) {
                    for (int32_t idx = 0; idx < n_act; idx += 8) {
                        int32_t cnt = std::min<int32_t>(8, n_act - idx);
                        for (int32_t p = idx + cnt; p < std::min<int32_t>(n_act, idx + cnt + 8); ++p) {
                            expert_cache_.prefetch_async(ip, active_exps[p]);
                        }
                        ExpertSliceDevicePtrs ptrs[8];
                        expert_cache_.resolve_experts(ip, active_exps.data() + idx, cnt, cuda_stream_, ptrs, false);
                        for (int32_t j = 0; j < cnt; ++j) {
                            int32_t e = active_exps[idx + j];
                            if (!usuzumi_cuda_prefill_expert_batch(
                                    ptrs[j].gate_up, L.gate_up_loc.type, ptrs[j].down, L.down_loc.type,
                                    exp_offsets[idx + j], (int32_t) exp_toks[e].size(),
                                    (int32_t) n_embd, hp.ff_exp(il), hp.situ_beta, hp.situ_linear_beta,
                                    cuda_scratch_, cuda_stream_)) {
                                return false;
                            }
                        }
                    }
                } else {
                    const uint8_t * gu_base = static_cast<const uint8_t *>(L.ffn_gate_up_exps->data);
                    const uint8_t * dn_base = static_cast<const uint8_t *>(L.ffn_down_exps->data);
                    for (int32_t i = 0; i < n_act; ++i) {
                        int32_t e = active_exps[i];
                        if (!usuzumi_cuda_prefill_expert_batch(
                                gu_base + (size_t) e * L.gate_up_expert_bytes, L.gate_up_loc.type,
                                dn_base + (size_t) e * L.down_expert_bytes,    L.down_loc.type,
                                exp_offsets[i], (int32_t) exp_toks[e].size(),
                                (int32_t) n_embd, hp.ff_exp(il), hp.situ_beta, hp.situ_linear_beta,
                                cuda_scratch_, cuda_stream_)) {
                            return false;
                        }
                    }
                }
                if (!usuzumi_cuda_prefill_conv_add(
                        d_inp_all, d_conv_w_ffn, d_conv_st_ffn, n_tokens, (int32_t) n_embd, (int32_t) n_conv,
                        cuda_scratch_, d_out_all, cuda_stream_)) {
                    return false;
                }
            }
        } else
#endif
        {
            std::vector<float> buf_h, buf_inp, buf_out, buf_cw, buf_st, buf_rb;
            std::vector<uint8_t> buf_rw;
            const float * base_h = nullptr, * base_inp = nullptr, * cw_ptr = nullptr, * rb_ptr = nullptr;
            const void * rw_ptr = nullptr;
            float * base_out = nullptr, * st_ptr = nullptr;

            if (is_host_acts) {
                base_h   = static_cast<const float *>(act_moe_in_->data);
                base_inp = static_cast<const float *>(act_ffn_inp_->data);
                base_out = static_cast<float *>(act_cur_->data);
                cw_ptr   = static_cast<const float *>(L.ffn_post_conv->data);
                st_ptr   = reinterpret_cast<float *>(static_cast<uint8_t *>(sconv_state_[il]->data) + conv_st_off_bytes);
                rw_ptr   = L.ffn_gate_inp->data;
                rb_ptr   = L.ffn_exp_probs_b ? static_cast<const float *>(L.ffn_exp_probs_b->data) : nullptr;
            } else if (expert_cache_.is_gpu_tier1()) {
                // Only read act_moe_in_ for CPU batch router (0 router-weight / conv / ffn_inp D2H copies!)
                buf_h.resize((size_t) n_embd * n_tokens);
                ggml_backend_tensor_get(act_moe_in_, buf_h.data(), 0, buf_h.size() * sizeof(float));
                base_h = buf_h.data();
                rw_ptr = host_router_w_[ip].data();
                rb_ptr = host_router_b_[ip].empty() ? nullptr : host_router_b_[ip].data();
            } else {
                buf_h.resize((size_t) n_embd * n_tokens);
                buf_inp.resize((size_t) n_embd * n_tokens);
                buf_out.resize((size_t) n_embd * n_tokens);
                buf_cw.resize((size_t) n_embd * n_conv);
                buf_st.resize((size_t) n_embd * (n_conv - 1));
                buf_rw.resize(ggml_nbytes(L.ffn_gate_inp));
                ggml_backend_tensor_get(act_moe_in_, buf_h.data(), 0, buf_h.size() * sizeof(float));
                ggml_backend_tensor_get(act_ffn_inp_, buf_inp.data(), 0, buf_inp.size() * sizeof(float));
                ggml_backend_tensor_get(L.ffn_post_conv, buf_cw.data(), 0, buf_cw.size() * sizeof(float));
                ggml_backend_tensor_get(sconv_state_[il], buf_st.data(), conv_st_off_bytes, buf_st.size() * sizeof(float));
                ggml_backend_tensor_get(L.ffn_gate_inp, buf_rw.data(), 0, buf_rw.size());
                if (L.ffn_exp_probs_b) {
                    buf_rb.resize((size_t) hp.n_expert);
                    ggml_backend_tensor_get(L.ffn_exp_probs_b, buf_rb.data(), 0, buf_rb.size() * sizeof(float));
                    rb_ptr = buf_rb.data();
                }
                base_h = buf_h.data(); base_inp = buf_inp.data(); base_out = buf_out.data();
                cw_ptr = buf_cw.data(); st_ptr = buf_st.data(); rw_ptr = buf_rw.data();
            }

            // ONE Batch CED Router across all n_tokens (eliminates 256x thread barriers!)
            std::vector<int32_t> batch_ids((size_t) n_tokens * k_exec, -1);
            std::vector<float>   batch_wts((size_t) n_tokens * k_exec, 0.0f);
            if (!cpu_moe_.ced_router_batch(base_h, n_tokens, rw_ptr, L.ffn_gate_inp->type, rb_ptr,
                    (int32_t) n_embd, hp.n_expert, native_k, k_exec, active_theta, hp.expert_weights_scale,
                    batch_ids.data(), batch_wts.data())) {
                return false;
            }
            if (!L.ffn_down_scale_host.empty()) {
                for (size_t i = 0; i < batch_ids.size(); ++i) {
                    const int32_t eid = batch_ids[i];
                    if (eid >= 0 && (size_t) eid < L.ffn_down_scale_host.size()) batch_wts[i] *= L.ffn_down_scale_host[(size_t) eid];
                }
            }
            last_expert_ids_[v].assign(
                batch_ids.data() + (size_t)(n_tokens - 1) * k_exec,
                batch_ids.data() + (size_t) n_tokens * k_exec);

            std::vector<std::vector<int32_t>> exp_toks((size_t) hp.n_expert);
            std::vector<std::vector<float>>   exp_wts ((size_t) hp.n_expert);
            for (int t = 0; t < n_tokens; ++t) {
                for (int k = 0; k < k_exec; ++k) {
                    int32_t e = batch_ids[(size_t) t * k_exec + k];
                    if (e >= 0 && e < hp.n_expert) {
                        exp_toks[e].push_back(t);
                        exp_wts[e].push_back(batch_wts[(size_t) t * k_exec + k]);
                    }
                }
            }

            std::vector<int32_t> active_exps;
            active_exps.reserve((size_t) hp.n_expert);
            for (int32_t e = 0; e < hp.n_expert; ++e) {
                if (!exp_toks[e].empty()) active_exps.push_back(e);
            }
            if (cfg_.vram_cache_mib > 0) {
                std::vector<uint8_t> in_t1((size_t) hp.n_expert, 0);
                for (int32_t e : active_exps) in_t1[e] = expert_cache_.is_in_tier1(ip, e) ? 1 : 0;
                std::sort(active_exps.begin(), active_exps.end(), [&](int32_t a, int32_t b) {
                    if (in_t1[a] != in_t1[b]) return in_t1[a] > in_t1[b];
                    return exp_toks[a].size() > exp_toks[b].size();
                });
            }

            const int32_t n_act = (int32_t) active_exps.size();
            const int32_t pf_chunk_e = (cfg_.vram_cache_mib >= 2048 || backend_main_ == backend_cpu_) ? 128 : 64;
            if (expert_cache_.is_gpu_tier1()) {
                // PORTABLE GPU TIER-1 ZERO-COPY PREFILL:
                //   Pass 0 (if any hits): execute ALL Tier-1 GPU hits directly on gpu_gu_tensor/gpu_dn_tensor (0 bytes copied!)
                //   Pass 1..N (misses only): fetch from Warm RAM/NVMe -> stage buffer (seeding free Tier-1 slots on cold start!)
                const int64_t n_ff = hp.ff_exp(il);
                const std::string bname_pf = ggml_backend_name(backend_main_);
                const bool metal_no_neg_id = (bname_pf.rfind("MTL", 0) == 0 || bname_pf.rfind("Metal", 0) == 0);
                std::vector<int32_t> hit_slot_of((size_t) hp.n_expert, -1);
                std::vector<int32_t> miss_exps;
                miss_exps.reserve((size_t) n_act);
                int32_t n_hits = 0;
                for (int32_t e : active_exps) {
                    int32_t sl = expert_cache_.lookup_gpu_slot(ip, e);
                    if (sl >= 0) {
                        hit_slot_of[e] = sl;
                        ++n_hits;
                    } else {
                        miss_exps.push_back(e);
                    }
                }
                const int32_t n_miss = (int32_t) miss_exps.size();
                const int32_t miss_chunk_cap = cfg_.uma_mode ? 32 : 64;
                const int32_t n_miss_chunks = (n_miss > 0) ? ((n_miss + miss_chunk_cap - 1) / miss_chunk_cap) : 0;
                const int32_t total_passes = (n_hits > 0 ? 1 : 0) + n_miss_chunks;

                std::vector<int32_t> local_ids((size_t) n_tokens * k_exec);
                std::vector<float>   local_wts((size_t) n_tokens * k_exec);

                auto run_prefill_moe_pass = [&](ggml_tensor * w_gu_p, ggml_tensor * w_dn_p, ggml_tensor * dn_s_p,
                                                int32_t pass_idx, bool is_last_pass) {
                    const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
                    ggml_context * mctx = ggml_init({ sz, nullptr, true });
                    ggml_cgraph  * mgf  = ggml_new_graph_custom(mctx, 128, false);
                    ggml_tensor * inp_ids = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, k_exec, n_tokens);
                    ggml_tensor * inp_wts = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, 1, k_exec, n_tokens);
                    ggml_set_input(inp_ids);
                    ggml_set_input(inp_wts);

                    ggml_tensor * h_3d    = ggml_reshape_3d(mctx, slice_act(mctx, act_moe_in_), n_embd, 1, n_tokens);
                    ggml_tensor * gate_up = ggml_mul_mat_id(mctx, w_gu_p, h_3d, inp_ids);
                    ggml_tensor * gate_t  = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], 0);
                    ggml_tensor * up_t    = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                    ggml_tensor * act = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
                    act = ggml_mul(mctx, act, ggml_sigmoid(mctx, gate_t));
                    if (hp.situ_linear_beta > 0.0f) {
                        up_t = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
                    }
                    ggml_tensor * dn_s_use = dn_s_p ? dn_s_p : (ggml_needs_scale(w_dn_p->type) ? ggml_view_1d(mctx, unit_scale_t_, w_dn_p->ne[2], 0) : nullptr);
                    ggml_tensor * exp_out = ggml_mul(mctx, ggml_mul_mat_id_ext(mctx, w_dn_p, ggml_mul(mctx, act, up_t), inp_ids, dn_s_use, nullptr), inp_wts);
                    ggml_tensor * ch_sum = ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], 0);
                    for (int32_t k = 1; k < k_exec; ++k) {
                        ch_sum = ggml_add(mctx, ch_sum, ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], k * exp_out->nb[1]));
                    }
                    ggml_tensor * acc = (pass_idx == 0) ? ch_sum : ggml_add(mctx, slice_act(mctx, act_moe_sum_), ch_sum);
                    if (!is_last_pass) {
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, acc, slice_act(mctx, act_moe_sum_)));
                    } else {
                        ggml_tensor * ffn_hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
                        ggml_tensor * h_conv = op_convolve(mctx, mgf, acc, L.ffn_post_conv, nullptr,
                                                           sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, n_tokens, ffn_hist_t);
                        ggml_tensor * h_out  = ggml_add(mctx, slice_act(mctx, act_ffn_inp_), h_conv);
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice_act(mctx, act_cur_)));
                    }
                    ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                    ggml_backend_tensor_set(inp_ids, local_ids.data(), 0, local_ids.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(inp_wts, local_wts.data(), 0, local_wts.size() * sizeof(float));
                    ggml_backend_graph_compute(backend_main_, mgf);
                    ggml_free(mctx);
                };

                if (total_passes == 0) {
                    const size_t sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false);
                    ggml_context * mctx = ggml_init({ sz, nullptr, true });
                    ggml_cgraph  * mgf  = ggml_new_graph_custom(mctx, 64, false);
                    ggml_tensor * z = ggml_fill(mctx, ggml_new_tensor_2d(mctx, GGML_TYPE_F32, n_embd, n_tokens), 0.0f);
                    ggml_tensor * ffn_hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
                    ggml_tensor * h_conv = op_convolve(mctx, mgf, z, L.ffn_post_conv, nullptr,
                                                       sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, n_tokens, ffn_hist_t);
                    ggml_tensor * h_out  = ggml_add(mctx, slice_act(mctx, act_ffn_inp_), h_conv);
                    ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice_act(mctx, act_cur_)));
                    ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                    ggml_backend_graph_compute(backend_main_, mgf);
                    ggml_free(mctx);
                } else {
                    int32_t pass_idx = 0;
                    if (n_hits > 0) {
                        for (int32_t t = 0; t < n_tokens; ++t) {
                            for (int32_t k = 0; k < k_exec; ++k) {
                                const size_t pos = (size_t) t * k_exec + k;
                                const int32_t e  = batch_ids[pos];
                                const int32_t sl = (e >= 0 && e < hp.n_expert) ? hit_slot_of[e] : -1;
                                local_ids[pos] = (sl >= 0) ? sl : (metal_no_neg_id ? 0 : -1);
                                local_wts[pos] = (sl >= 0) ? batch_wts[pos] : 0.0f;
                            }
                        }
                        run_prefill_moe_pass(expert_cache_.gpu_gu_tensor(ip), expert_cache_.gpu_dn_tensor(ip),
                                             expert_cache_.gpu_dn_scale_ones(ip),
                                             pass_idx, (pass_idx + 1 == total_passes));
                        ++pass_idx;
                    }
                    if (n_miss > 0) {
                        if (!ensure_gpu_stage_buffers(std::min<int32_t>(miss_chunk_cap, n_miss))) return false;
                        std::vector<int32_t> miss_to_local((size_t) hp.n_expert, -1);
                        for (int32_t ch = 0; ch < n_miss_chunks; ++ch) {
                            const int32_t c_start = ch * miss_chunk_cap;
                            const int32_t c_cnt   = std::min<int32_t>(miss_chunk_cap, n_miss - c_start);
                            std::fill(miss_to_local.begin(), miss_to_local.end(), -1);

                            const size_t tsz = ggml_tensor_overhead() * 16;
                            ggml_context * wctx = ggml_init({ tsz, nullptr, true });
                            ggml_tensor * w_gu = ggml_new_tensor_3d(wctx, L.gate_up_loc.type, n_embd, 2 * n_ff, c_cnt);
                            w_gu->buffer = gpu_stage_gu_buf_;
                            w_gu->data   = ggml_backend_buffer_get_base(gpu_stage_gu_buf_);
                            ggml_tensor * w_dn = ggml_new_tensor_3d(wctx, L.down_loc.type, n_ff, n_embd, c_cnt);
                            w_dn->buffer = gpu_stage_dn_buf_;
                            w_dn->data   = ggml_backend_buffer_get_base(gpu_stage_dn_buf_);

                            for (int32_t j = 0; j < c_cnt; ++j) {
                                if (c_start + j + 4 < n_miss) {
                                    expert_cache_.prefetch_async(ip, miss_exps[c_start + j + 4]);
                                }
                                const int32_t eid = miss_exps[c_start + j];
                                miss_to_local[eid] = j;
                                expert_cache_.fetch_expert_to_host(ip, eid, pf_host_gu_tmp_.data(), pf_host_dn_tmp_.data(), true);
                                ggml_backend_tensor_set(w_gu, pf_host_gu_tmp_.data(), (size_t) j * L.gate_up_expert_bytes, (size_t) L.gate_up_expert_bytes);
                                ggml_backend_tensor_set(w_dn, pf_host_dn_tmp_.data(), (size_t) j * L.down_expert_bytes,    (size_t) L.down_expert_bytes);
                            }
                            zero_stage_tail(wctx, gpu_stage_gu_buf_, (size_t) c_cnt * L.gate_up_expert_bytes);
                            zero_stage_tail(wctx, gpu_stage_dn_buf_, (size_t) c_cnt * L.down_expert_bytes);
                            for (int32_t t = 0; t < n_tokens; ++t) {
                                for (int32_t k = 0; k < k_exec; ++k) {
                                    const size_t pos = (size_t) t * k_exec + k;
                                    const int32_t e  = batch_ids[pos];
                                    const int32_t le = (e >= 0 && e < hp.n_expert) ? miss_to_local[e] : -1;
                                    local_ids[pos] = (le >= 0) ? le : (metal_no_neg_id ? 0 : -1);
                                    local_wts[pos] = (le >= 0) ? batch_wts[pos] : 0.0f;
                                }
                            }
                            run_prefill_moe_pass(w_gu, w_dn, nullptr, pass_idx, (pass_idx + 1 == total_passes));
                            ggml_free(wctx);
                            ++pass_idx;
                        }
                    }
                }
            } else if (cfg_.vram_cache_mib > 0 && (n_tokens >= 16 || all_argmax) && n_act > 0 && ensure_gpu_stage_buffers(std::min<int32_t>(pf_chunk_e, n_act))) {
                // UNIFIED NATIVE BACKEND 1-CHUNK TILED GEMM PREFILL (CPU AVX2/AVX512/NEON/AMX & Vulkan/Metal iGPU!):
                // Packs all active experts (up to 128) in ONE single chunk -> ZERO redundant SITU/quantize passes!
                const int64_t n_ff = hp.ff_exp(il);
                std::vector<int32_t> exp_to_local((size_t) hp.n_expert, -1);
                std::vector<int32_t> local_ids((size_t) n_tokens * k_exec);
                std::vector<float>   local_wts((size_t) n_tokens * k_exec);
                const bool stage_is_host = ggml_backend_buffer_is_host(gpu_stage_gu_buf_);
                uint8_t * stage_gu_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(gpu_stage_gu_buf_));
                uint8_t * stage_dn_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(gpu_stage_dn_buf_));

                int32_t n_chunks = (n_act + pf_chunk_e - 1) / pf_chunk_e;
                for (int32_t ch = 0; ch < n_chunks; ++ch) {
                    const int32_t c_start = ch * pf_chunk_e;
                    const int32_t c_cnt   = std::min<int32_t>(pf_chunk_e, n_act - c_start);
                    std::fill(exp_to_local.begin(), exp_to_local.end(), -1);

                    const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
                    ggml_context * mctx = ggml_init({ sz, nullptr, true });
                    ggml_cgraph  * mgf  = ggml_new_graph_custom(mctx, 128, false);

                    ggml_tensor * w_gu = ggml_new_tensor_3d(mctx, L.gate_up_loc.type, n_embd, 2 * n_ff, c_cnt);
                    w_gu->buffer = gpu_stage_gu_buf_;
                    w_gu->data   = stage_gu_base;
                    ggml_tensor * w_dn = ggml_new_tensor_3d(mctx, L.down_loc.type, n_ff, n_embd, c_cnt);
                    w_dn->buffer = gpu_stage_dn_buf_;
                    w_dn->data   = stage_dn_base;
                    zero_stage_tail(mctx, gpu_stage_gu_buf_, (size_t) c_cnt * L.gate_up_expert_bytes);
                    zero_stage_tail(mctx, gpu_stage_dn_buf_, (size_t) c_cnt * L.down_expert_bytes);

                    for (int32_t sub = 0; sub < c_cnt; sub += 8) {
                        int32_t sub_cnt = std::min<int32_t>(8, c_cnt - sub);
                        for (int32_t p = c_start + sub + sub_cnt; p < std::min<int32_t>(n_act, c_start + sub + sub_cnt + 8); ++p) {
                            expert_cache_.prefetch_async(ip, active_exps[p]);
                        }
                        ExpertSliceDevicePtrs ptrs[8];
                        expert_cache_.resolve_experts(ip, active_exps.data() + c_start + sub, sub_cnt, nullptr, ptrs, false);
                        for (int32_t j = 0; j < sub_cnt; ++j) {
                            const int32_t local_i = sub + j;
                            exp_to_local[active_exps[c_start + local_i]] = local_i;
                            if (stage_is_host) {
                                std::memcpy(stage_gu_base + (size_t) local_i * L.gate_up_expert_bytes, ptrs[j].gate_up, (size_t) L.gate_up_expert_bytes);
                                std::memcpy(stage_dn_base + (size_t) local_i * L.down_expert_bytes,    ptrs[j].down,    (size_t) L.down_expert_bytes);
                            } else {
                                ggml_backend_tensor_set(w_gu, ptrs[j].gate_up, (size_t) local_i * L.gate_up_expert_bytes, (size_t) L.gate_up_expert_bytes);
                                ggml_backend_tensor_set(w_dn, ptrs[j].down,    (size_t) local_i * L.down_expert_bytes,    (size_t) L.down_expert_bytes);
                            }
                        }
                    }

                    // On Metal (mul_mv_id without simdgroup_mm), id=-1 causes negative-offset OOB read -> NaN*0=NaN.
                    // Map skipped/out-of-chunk slots to safe id=0 with weight=0.0f on Metal; keep -1 zero-skip on CPU/CUDA/Vulkan!
                    const std::string bname_pf = ggml_backend_name(backend_main_);
                    const bool metal_no_neg_id = (bname_pf.rfind("MTL", 0) == 0 || bname_pf.rfind("Metal", 0) == 0);
                    for (int32_t t = 0; t < n_tokens; ++t) {
                        for (int32_t k = 0; k < k_exec; ++k) {
                            const size_t pos = (size_t) t * k_exec + k;
                            const int32_t e  = batch_ids[pos];
                            const int32_t le = (e >= 0 && e < hp.n_expert) ? exp_to_local[e] : -1;
                            local_ids[pos] = (le >= 0) ? le : (metal_no_neg_id ? 0 : -1);
                            local_wts[pos] = (le >= 0) ? batch_wts[pos] : 0.0f;
                        }
                    }

                    ggml_tensor * inp_ids = ggml_new_tensor_2d(mctx, GGML_TYPE_I32, k_exec, n_tokens);
                    ggml_tensor * inp_wts = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, 1, k_exec, n_tokens);
                    ggml_set_input(inp_ids);
                    ggml_set_input(inp_wts);

                    ggml_tensor * w_gu_use = w_gu;
                    ggml_tensor * w_dn_use = w_dn;
                    ggml_tensor * h_3d    = ggml_reshape_3d(mctx, slice_act(mctx, act_moe_in_), n_embd, 1, n_tokens);
                    ggml_tensor * gate_up = ggml_mul_mat_id(mctx, w_gu_use, h_3d, inp_ids);
                    ggml_tensor * gate_t  = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], 0);
                    ggml_tensor * up_t    = ggml_view_3d(mctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                                         gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                    ggml_tensor * act = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, gate_t, 1.0f / hp.situ_beta)), hp.situ_beta);
                    act = ggml_mul(mctx, act, ggml_sigmoid(mctx, gate_t));
                    if (hp.situ_linear_beta > 0.0f) {
                        up_t = ggml_scale(mctx, ggml_tanh(mctx, ggml_scale(mctx, up_t, 1.0f / hp.situ_linear_beta)), hp.situ_linear_beta);
                    }
                    ggml_tensor * dn_s_pf = ggml_needs_scale(w_dn_use->type) ? ggml_view_1d(mctx, unit_scale_t_, w_dn_use->ne[2], 0) : nullptr;
                    ggml_tensor * exp_out = ggml_mul(mctx, ggml_mul_mat_id_ext(mctx, w_dn_use, ggml_mul(mctx, act, up_t), inp_ids, dn_s_pf, nullptr), inp_wts);
                    ggml_tensor * ch_sum = ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], 0);
                    for (int32_t k = 1; k < k_exec; ++k) {
                        ch_sum = ggml_add(mctx, ch_sum, ggml_view_2d(mctx, exp_out, n_embd, n_tokens, exp_out->nb[2], k * exp_out->nb[1]));
                    }

                    ggml_tensor * acc = (ch == 0) ? ch_sum : ggml_add(mctx, slice_act(mctx, act_moe_sum_), ch_sum);
                    if (ch + 1 < n_chunks) {
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, acc, slice_act(mctx, act_moe_sum_)));
                    } else {
                        ggml_tensor * ffn_hist_t = (all_argmax && !spec_sconv_hist_.empty()) ? spec_sconv_hist_[il] : nullptr;
                        ggml_tensor * h_conv = op_convolve(mctx, mgf, acc, L.ffn_post_conv, nullptr,
                                                           sconv_state_[il], 2 * n_embd_kv + n_embd, n_conv, n_tokens, ffn_hist_t);
                        ggml_tensor * h_out  = ggml_add(mctx, slice_act(mctx, act_ffn_inp_), h_conv);
                        ggml_build_forward_expand(mgf, ggml_cpy(mctx, h_out, slice_act(mctx, act_cur_)));
                    }

                    ggml_gallocr_alloc_graph(alloc_layer_, mgf);
                    ggml_backend_tensor_set(inp_ids, local_ids.data(), 0, local_ids.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(inp_wts, local_wts.data(), 0, local_wts.size() * sizeof(float));
                    ggml_backend_graph_compute(backend_main_, mgf);
                    ggml_free(mctx);
                }
            } else {
                std::vector<float> moe_sum((size_t) n_tokens * n_embd, 0.0f);
                if (!cpu_moe_.moe_prefill_quantize_inputs(base_h, n_tokens, (int32_t) n_embd, L.gate_up_loc.type)) {
                    return false;
                }
                if (cfg_.vram_cache_mib > 0) {
                    for (int32_t idx = 0; idx < n_act; idx += 8) {
                        int32_t cnt = std::min<int32_t>(8, n_act - idx);
                        for (int32_t p = idx + cnt; p < std::min<int32_t>(n_act, idx + cnt + 8); ++p) {
                            expert_cache_.prefetch_async(ip, active_exps[p]);
                        }
                        ExpertSliceDevicePtrs ptrs[8];
                        expert_cache_.resolve_experts(ip, active_exps.data() + idx, cnt, nullptr, ptrs, false);
                        for (int32_t j = 0; j < cnt; ++j) {
                            int32_t e = active_exps[idx + j];
                            if (!cpu_moe_.moe_prefill_expert_batch(
                                    ptrs[j].gate_up, L.gate_up_loc.type, ptrs[j].down, L.down_loc.type,
                                    exp_toks[e].data(), exp_wts[e].data(), (int32_t) exp_toks[e].size(),
                                    (int32_t) n_embd, hp.ff_exp(il), hp.situ_beta, hp.situ_linear_beta, moe_sum.data())) {
                                return false;
                            }
                        }
                    }
                } else {
                    const uint8_t * gu_base = static_cast<const uint8_t *>(L.ffn_gate_up_exps->data);
                    const uint8_t * dn_base = static_cast<const uint8_t *>(L.ffn_down_exps->data);
                    for (int32_t e : active_exps) {
                        if (!cpu_moe_.moe_prefill_expert_batch(
                                gu_base + (size_t) e * L.gate_up_expert_bytes, L.gate_up_loc.type,
                                dn_base + (size_t) e * L.down_expert_bytes,    L.down_loc.type,
                                exp_toks[e].data(), exp_wts[e].data(), (int32_t) exp_toks[e].size(),
                                (int32_t) n_embd, hp.ff_exp(il), hp.situ_beta, hp.situ_linear_beta, moe_sum.data())) {
                            return false;
                        }
                    }
                }
                if (!cpu_moe_.moe_prefill_conv_add(
                        moe_sum.data(), base_inp, cw_ptr, st_ptr, n_tokens, (int32_t) n_embd, (int32_t) n_conv, base_out)) {
                    return false;
                }
                if (!is_host_acts) {
                    ggml_backend_tensor_set(act_cur_, buf_out.data(), 0, buf_out.size() * sizeof(float));
                    ggml_backend_tensor_set(sconv_state_[il], buf_st.data(), conv_st_off_bytes, buf_st.size() * sizeof(float));
                }
            }
        }
        moe_us_accum += std::chrono::duration<double, std::micro>(Clock::now() - tm0).count();

        // Optional Coda-preserving LLKV projection right after the last executed Core pass (skips 12 or 24 layers!)
        if (vl.llkv_project_after) {
            const size_t sz = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false);
            ggml_context * lctx = ggml_init({ sz, nullptr, true });
            ggml_cgraph  * lgf  = ggml_new_graph_custom(lctx, 512, false);

            ggml_tensor * idx_f_i32 = ggml_new_tensor_1d(lctx, GGML_TYPE_I32, n_tokens);
            ggml_tensor * idx_s_i32 = ggml_new_tensor_1d(lctx, GGML_TYPE_I32, n_tokens);
            ggml_tensor * idx_f_i64 = ggml_new_tensor_1d(lctx, GGML_TYPE_I64, n_tokens);
            ggml_tensor * idx_s_i64 = ggml_new_tensor_1d(lctx, GGML_TYPE_I64, n_tokens);
            ggml_set_input(idx_f_i32); ggml_set_input(idx_s_i32);
            ggml_set_input(idx_f_i64); ggml_set_input(idx_s_i64);

            ggml_tensor * h_norm = ggml_rms_norm(lctx, slice_act(lctx, act_cur_), hp.f_norm_rms_eps);
            ggml_tensor * h_p = ggml_silu(lctx, ggml_add(lctx, ggml_mul_mat(lctx, llkv_fc1_w_, h_norm), llkv_fc1_b_));
            h_p = ggml_silu(lctx, ggml_add(lctx, ggml_mul_mat(lctx, llkv_fc2_w_, h_p), llkv_fc2_b_));

            for (int pass = exec_passes; pass < hp.n_passes; ++pass) {
                for (int ip_l = hp.core_start; ip_l < hp.core_end; ++ip_l) {
                    const int il_l = hp.n_phys + (pass - 1) * (hp.core_end - hp.core_start) + (ip_l - hp.core_start);
                    const bool is_swa_l = hp.is_swa(il_l);
                    ggml_tensor * idx32 = is_swa_l ? idx_s_i32 : idx_f_i32;
                    ggml_tensor * idx64 = is_swa_l ? idx_s_i64 : idx_f_i64;
                    auto it = llkv_targets_.find(il_l);
                    if (it != llkv_targets_.end()) {
                        const auto & lt = it->second;
                        const int64_t n_head_kv = hp.head_kv(il_l);
                        const int64_t head_dim  = hp.n_embd_head;
                        const int64_t n_embd_kv_l = head_dim * n_head_kv;
                        ggml_tensor * src_k = ggml_get_rows(lctx, k_cache_[lt.src_slot], idx32);
                        ggml_tensor * src_v = ggml_get_rows(lctx, v_cache_[lt.src_slot], idx32);
                        ggml_tensor * k_hat = ggml_add(lctx, src_k, ggml_add(lctx, ggml_mul_mat(lctx, lt.wk, h_p), lt.bk));
                        ggml_tensor * v_hat = ggml_add(lctx, src_v, ggml_add(lctx, ggml_mul_mat(lctx, lt.wv, h_p), lt.bv));
                        ggml_tensor * k_3d  = op_clip(lctx, ggml_reshape_3d(lctx, k_hat, head_dim, n_head_kv, n_tokens), nullptr, hp.f_qk_clip);
                        ggml_tensor * v_3d  = ggml_rms_norm(lctx, ggml_reshape_3d(lctx, v_hat, head_dim, n_head_kv, n_tokens), hp.f_norm_rms_eps);
                        ggml_build_forward_expand(lgf, ggml_set_rows(lctx, k_cache_[il_l], ggml_reshape_2d(lctx, k_3d, n_embd_kv_l, n_tokens), idx64));
                        ggml_build_forward_expand(lgf, ggml_set_rows(lctx, v_cache_[il_l], ggml_reshape_2d(lctx, v_3d, n_embd_kv_l, n_tokens), idx64));
                        auto iq = qsa_k_cache_.find(il_l);
                        if (iq != qsa_k_cache_.end() && lt.wqsa && lt.bqsa) {
                            ggml_tensor * qsa_k = ggml_add(lctx, ggml_mul_mat(lctx, lt.wqsa, h_p), lt.bqsa);
                            ggml_build_forward_expand(lgf, ggml_set_rows(lctx, iq->second, qsa_k, idx64));
                        }
                    } else {
                        const int src_il = (exec_passes == 1) ? ip_l : (hp.n_phys + (ip_l - hp.core_start));
                        ggml_tensor * src_k = ggml_get_rows(lctx, k_cache_[src_il], idx32);
                        ggml_tensor * src_v = ggml_get_rows(lctx, v_cache_[src_il], idx32);
                        ggml_build_forward_expand(lgf, ggml_set_rows(lctx, k_cache_[il_l], src_k, idx64));
                        ggml_build_forward_expand(lgf, ggml_set_rows(lctx, v_cache_[il_l], src_v, idx64));
                    }
                }
            }

            std::vector<int32_t> k_f_i32((size_t) n_tokens), k_s_i32((size_t) n_tokens);
            for (int i = 0; i < n_tokens; ++i) {
                k_f_i32[i] = (int32_t) host_k_idx_f_[i];
                k_s_i32[i] = (int32_t) host_k_idx_s_[i];
            }
            ggml_gallocr_alloc_graph(alloc_layer_, lgf);
            ggml_backend_tensor_set(idx_f_i32, k_f_i32.data(),       0, k_f_i32.size() * sizeof(int32_t));
            ggml_backend_tensor_set(idx_s_i32, k_s_i32.data(),       0, k_s_i32.size() * sizeof(int32_t));
            ggml_backend_tensor_set(idx_f_i64, host_k_idx_f_.data(), 0, host_k_idx_f_.size() * sizeof(int64_t));
            ggml_backend_tensor_set(idx_s_i64, host_k_idx_s_.data(), 0, host_k_idx_s_.size() * sizeof(int64_t));
            ggml_backend_graph_compute(backend_main_, lgf);
            ggml_free(lctx);
        }
    }

    // 3) Post-graph: final depth-mix -> output_norm -> last token -> lm_head -> softcap -> argmax
    {
        const size_t sz = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
        ggml_init_params gp = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 128, false);

        MixCache mc{ctx, n_embd, n_tokens, (backend_main_ == backend_cpu_), {}};
        std::vector<ggml_tensor *> blocks_v;
        for (int bi = 0; bi < n_blocks; ++bi) blocks_v.push_back(slice_act(ctx, act_blocks_[bi]));

        ggml_tensor * cur = ggml_reshape_2d(ctx, mc.mix(blocks_v, slice_act(ctx, act_cur_), model_.output_res_query), n_embd, n_tokens);
        cur = op_rms_norm(ctx, cur, model_.output_norm, hp.f_norm_rms_eps);
        const int32_t n_out_tok = all_argmax ? n_tokens : 1;
        if (!all_argmax && n_tokens > 1) {
            cur = ggml_view_2d(ctx, cur, n_embd, 1, cur->nb[1], (n_tokens - 1) * cur->nb[1]);
        }
        cur = ggml_mul_mat(ctx, model_.output, cur);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (hp.f_final_logit_softcapping != 0.0f) {
            const float cap = hp.f_final_logit_softcapping;
            cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / cap)), cap);
        }
        ggml_tensor * logits_t = (n_out_tok == 1)
            ? ggml_cont(ctx, ggml_view_1d(ctx, cur, hp.n_vocab_unpadded, 0))
            : ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_vocab_unpadded, n_out_tok, cur->nb[1], 0));
        ggml_set_output(logits_t);
        ggml_build_forward_expand(gf, logits_t);

        ggml_tensor * argmax_t = ggml_argmax(ctx, logits_t);
        ggml_set_output(argmax_t);
        ggml_build_forward_expand(gf, argmax_t);

        ggml_gallocr_alloc_graph(alloc_layer_, gf);
        ggml_backend_graph_compute(backend_main_, gf);

        if (out_logits) {
            out_logits->resize((size_t) hp.n_vocab_unpadded * n_out_tok);
            ggml_backend_tensor_get(logits_t, out_logits->data(), 0, out_logits->size() * sizeof(float));
        }
        if (out_argmax) {
            ggml_backend_tensor_get(argmax_t, out_argmax, 0, (size_t) n_out_tok * sizeof(int32_t));
        }
        ggml_free(ctx);
    }
    auto t_end = Clock::now();

    if (cfg_.profile_ops && n_tokens == 1) {
        double total_us = std::chrono::duration<double, std::micro>(t_end - t0).count();
        double prep_us  = std::chrono::duration<double, std::micro>(t1 - t0).count();
        prof_prep_us_ += prep_us;
        prof_moe_us_  += moe_us_accum;
        prof_gpu_us_  += (total_us - prep_us - moe_us_accum);
        prof_steps_   += 1;
        prof_nodes_    = 48;
    }

    n_past_ += n_tokens;
    if (!qsa_layers_.empty() && (n_past_ / 4) > qsa_pooled_blocks_) {
        update_qsa_pooled_blocks(qsa_pooled_blocks_, n_past_ / 4);
    }
    return true;
}

bool InklingEngine::eval_tokens(const std::vector<int32_t> & tokens, std::vector<float> & out_logits) {
    if (tokens.empty()) return false;
    const int32_t total = (int32_t) tokens.size();
    const bool llkv_ready = (llkv_mode_ == 24 || llkv_mode_ == 36) && !llkv_targets_.empty();
    // Keep the final 64 tokens exact 48/48L (refreshes 4-tap ShortConv + latest SWA window + exact output logits!),
    // while accelerating the prefix [0, fast_end) at 24/48L or 36/48L via Coda-preserving LLKV!
    const int32_t exact_tail = 64;
    const int32_t fast_end = (llkv_ready && total >= cfg_.llkv_min_tokens + exact_tail) ? (total - exact_tail) : 0;

    int32_t off = 0;
    while (off < total) {
        int32_t limit = (off < fast_end) ? fast_end : total;
        int32_t chunk = std::min(cfg_.max_batch, limit - off);
        bool allow_llkv = (off < fast_end);
        bool is_last = (off + chunk == total);
        // Resident full-VRAM mode uses full-graph MMQ/DP4A tiled GEMM for Prefill (2,000-3,500+ t/s)
        // and Super CUDA Graph + Evolved Fused MoE for Decode (90+ t/s)!
        const bool use_layered = streaming_mode_ && (cfg_.vram_cache_mib > 0 || chunk == 1);
        bool ok = use_layered
            ? eval_chunk_layered(tokens.data() + off, nullptr, chunk, is_last ? &out_logits : nullptr, nullptr, allow_llkv)
            : eval_chunk(tokens.data() + off, nullptr, chunk, is_last ? &out_logits : nullptr, nullptr, allow_llkv);
        if (!ok) return false;
        off += chunk;
    }
    return true;
}

bool InklingEngine::eval_tokens_batch_argmax(const int32_t * tokens, int32_t n_tokens, std::vector<int32_t> & out_argmaxes) {
    if (!tokens || n_tokens <= 0) return false;
    out_argmaxes.resize((size_t) n_tokens);
    const bool use_layered = streaming_mode_ && (cfg_.vram_cache_mib > 0);
    return use_layered
        ? eval_chunk_layered(tokens, nullptr, n_tokens, nullptr, out_argmaxes.data(), false, true)
        : eval_chunk(tokens, nullptr, n_tokens, nullptr, out_argmaxes.data(), false, true);
}

bool InklingEngine::eval_embeddings(const float * embd, int32_t n_tokens, std::vector<float> * out_logits) {
    if (!embd || n_tokens <= 0) return false;
    const int64_t n_embd = model_.hp().n_embd;
    const bool llkv_ready = (llkv_mode_ == 24 || llkv_mode_ == 36) && !llkv_targets_.empty();
    int32_t off = 0;
    while (off < n_tokens) {
        int32_t chunk = std::min(cfg_.max_batch, n_tokens - off);
        bool is_last = (off + chunk == n_tokens);
        // Vision embeddings are intermediate prompt chunks before the user question -> safe for LLKV when enabled!
        bool allow_llkv = llkv_ready && (out_logits == nullptr) && (chunk >= cfg_.llkv_min_tokens);
        const bool use_layered = streaming_mode_ && (cfg_.vram_cache_mib > 0);
        bool ok = use_layered
            ? eval_chunk_layered(nullptr, embd + (size_t) off * n_embd, chunk, is_last ? out_logits : nullptr, nullptr, allow_llkv)
            : eval_chunk(nullptr, embd + (size_t) off * n_embd, chunk, is_last ? out_logits : nullptr, nullptr, allow_llkv);
        if (!ok) return false;
        off += chunk;
    }
    return true;
}

bool InklingEngine::eval_token_greedy(int32_t token, int32_t & out_next_token) {
    return streaming_mode_
        ? eval_chunk_layered(&token, nullptr, 1, nullptr, &out_next_token)
        : eval_chunk(&token, nullptr, 1, nullptr, &out_next_token);
}

void InklingEngine::print_cache_stats() const {
    if (cfg_.vram_cache_mib > 0) {
        expert_cache_.print_stats();
    }
}

void InklingEngine::print_profile_and_reset() {
    if (prof_steps_ > 0) {
        double n = (double) prof_steps_;
        if (streaming_mode_) {
            double tot = prof_prep_us_ + prof_gpu_us_ + prof_moe_us_;
            std::printf("[profile-layered] steps=%d | prep=%.1f us | attn+post=%.1f us | fused-moe+cache=%.1f us | total=%.1f us (%.2f t/s)\n",
                prof_steps_, prof_prep_us_ / n, prof_gpu_us_ / n, prof_moe_us_ / n, tot / n, 1e6 * n / tot);
        } else {
            double tot = prof_prep_us_ + prof_h2d_us_ + prof_gpu_us_ + prof_d2h_us_;
            std::printf("[profile] decode steps=%d, cgraph_nodes=%d | prep=%.1f us | h2d=%.1f us | gpu=%.1f us | d2h=%.1f us | total=%.1f us (%.2f t/s)\n",
                prof_steps_, prof_nodes_,
                prof_prep_us_ / n, prof_h2d_us_ / n, prof_gpu_us_ / n, prof_d2h_us_ / n, tot / n, 1e6 * n / tot);
        }
    }
    prof_prep_us_ = prof_h2d_us_ = prof_gpu_us_ = prof_moe_us_ = prof_d2h_us_ = 0.0;
    prof_steps_ = 0;
}

} // namespace usuzumi
