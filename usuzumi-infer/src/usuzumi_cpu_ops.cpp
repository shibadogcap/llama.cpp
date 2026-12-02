#include "usuzumi_cpu_ops.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace usuzumi {

CpuFusedMoE::~CpuFusedMoE() {
    shutdown();
}

void CpuFusedMoE::init(int32_t n_threads, int32_t n_embd, int32_t n_ff) {
    shutdown();
    ggml_cpu_init();
    n_threads_ = std::max(1, n_threads);

    // Reserve worst-case scratch sizes (F32 / Q8_K / Q8_0 <= 4 bytes/elem)
    q_in_buf_.resize((size_t) n_embd * 4 + 256);
    mid_f32_.resize((size_t) CpuExpertPtrArray::MAX_K * n_ff);
    q_mid_buf_.resize((size_t) CpuExpertPtrArray::MAX_K * ((size_t) n_ff * 4 + 256));
    router_probs_.resize(256);
    router_scores_.resize(256);

    if (n_threads_ > 1) {
        stop_.store(false, std::memory_order_release);
        job_gen_.store(0, std::memory_order_release);
        done_cnt_.store(0, std::memory_order_release);
        sleeping_cnt_.store(0, std::memory_order_release);
        workers_.reserve((size_t)(n_threads_ - 1));
        for (int32_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back(&CpuFusedMoE::worker_loop, this, t);
        }
    }
}

void CpuFusedMoE::shutdown() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            stop_.store(true, std::memory_order_release);
            job_gen_.fetch_add(1, std::memory_order_acq_rel);
        }
        wake_cv_.notify_all();
        for (auto & w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }
}

static inline void cpu_spin_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    asm volatile("yield" ::: "memory");
#endif
#endif
}

void CpuFusedMoE::worker_loop(int32_t tid) {
    uint64_t seen = 0;
    while (true) {
        uint64_t spin = 0;
        while (job_gen_.load(std::memory_order_acquire) == seen) {
            if (++spin < 2048) {
                cpu_spin_pause();
            } else {
                // Sleep with 0% CPU during Attention/ggml compute (eliminates core contention!)
                std::unique_lock<std::mutex> lk(wake_mu_);
                sleeping_cnt_.fetch_add(1, std::memory_order_seq_cst);
                wake_cv_.wait(lk, [&]() {
                    return job_gen_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_acquire);
                });
                sleeping_cnt_.fetch_sub(1, std::memory_order_seq_cst);
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = job_gen_.load(std::memory_order_relaxed);
        cur_fn_(tid, n_threads_);
        done_cnt_.fetch_add(1, std::memory_order_release);
    }
}

void CpuFusedMoE::parallel_for(const std::function<void(int32_t, int32_t)> & fn) {
    if (n_threads_ <= 1) {
        fn(0, 1);
        return;
    }
    cur_fn_ = fn;
    done_cnt_.store(0, std::memory_order_release);
    // Dekker seq_cst fence guarantees zero lost wakeups while keeping 0-mutex fast path during back-to-back MoE calls!
    job_gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_cnt_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(wake_mu_);
        wake_cv_.notify_all();
    }
    fn(0, n_threads_);
    const int32_t target = n_threads_ - 1;
    while (done_cnt_.load(std::memory_order_acquire) < target) {
        cpu_spin_pause();
    }
}

bool CpuFusedMoE::ced_router(
    const float * x,
    const void  * W_raw,
    ggml_type     w_type,
    const float * exp_bias,
    int32_t       n_embd,
    int32_t       n_expert,
    int32_t       native_k,
    int32_t       k_exec,
    float         ced_theta,
    float         weights_scale,
    int32_t     * out_ids,
    float       * out_weights
) {
    const auto * tr = ggml_get_type_traits_cpu(w_type);
    if (!tr || !tr->vec_dot) {
        std::fprintf(stderr, "[usuzumi-cpu] unsupported router dtype %s\n", ggml_type_name(w_type));
        return false;
    }

    const ggml_type vtype = tr->vec_dot_type;
    const void * y_ptr = x;
    if (vtype != GGML_TYPE_F32) {
        const auto * ytr = ggml_get_type_traits_cpu(vtype);
        if (!ytr || !ytr->from_float) return false;
        ytr->from_float(x, q_in_buf_.data(), n_embd);
        y_ptr = q_in_buf_.data();
    }

    const size_t row_bytes = ggml_row_size(w_type, n_embd);
    const uint8_t * Wb = static_cast<const uint8_t *>(W_raw);

    if ((int32_t) router_probs_.size() < n_expert) {
        router_probs_.resize((size_t) n_expert);
        router_scores_.resize((size_t) n_expert);
    }

    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_expert + nt - 1) / nt;
        int32_t e0 = tid * chunk;
        int32_t e1 = std::min(n_expert, e0 + chunk);
        for (int32_t e = e0; e < e1; ++e) {
            float logit = 0.0f;
            tr->vec_dot(n_embd, &logit, 0, Wb + (size_t) e * row_bytes, 0, y_ptr, 0, 1);
            float p = 1.0f / (1.0f + std::exp(-logit));
            router_probs_[e]  = p;
            router_scores_[e] = exp_bias ? (p + exp_bias[e]) : p;
        }
    });

    // Exact Top-k_sel selection + CED non-renormalized weights + dynamic theta + sentinel -1
    const int32_t k_sel = std::max(native_k, k_exec);
    int32_t top_id[16];
    float   top_p[16];
    std::vector<uint8_t> used((size_t) n_expert, 0);
    for (int32_t k = 0; k < k_sel; ++k) {
        int32_t bi = -1;
        float   bv = -1e30f;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (!used[e] && router_scores_[e] > bv) {
                bv = router_scores_[e];
                bi = e;
            }
        }
        top_id[k] = bi;
        top_p[k]  = (bi >= 0) ? router_probs_[bi] : 0.0f;
        if (bi >= 0) used[bi] = 1;
    }

    float sum_nat = 1e-20f;
    for (int32_t k = 0; k < k_sel; ++k) sum_nat += top_p[k];
    const bool use_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
    float p_cum = 0.0f;
    bool failed = false;
    for (int32_t k = 0; k < k_exec; ++k) {
        float pk = top_p[k];
        p_cum += pk;
        if (use_dyn && (pk / (p_cum + 1e-9f) < ced_theta)) failed = true;
        if (!failed && top_id[k] >= 0) {
            out_ids[k]     = top_id[k];
            out_weights[k] = (pk / sum_nat) * weights_scale;
        } else {
            out_ids[k]     = -1;
            out_weights[k] = 0.0f;
        }
    }
    return true;
}

bool CpuFusedMoE::ced_router_batch(
    const float * x_all,
    int32_t       n_tokens,
    const void  * W_raw,
    ggml_type     w_type,
    const float * exp_bias,
    int32_t       n_embd,
    int32_t       n_expert,
    int32_t       native_k,
    int32_t       k_exec,
    float         ced_theta,
    float         weights_scale,
    int32_t     * out_ids_all,
    float       * out_weights_all
) {
    const auto * tr = ggml_get_type_traits_cpu(w_type);
    if (!tr || !tr->vec_dot) return false;
    const ggml_type vtype = tr->vec_dot_type;
    const auto * ytr = (vtype != GGML_TYPE_F32) ? ggml_get_type_traits_cpu(vtype) : nullptr;
    if (vtype != GGML_TYPE_F32 && (!ytr || !ytr->from_float)) return false;

    const size_t row_bytes = ggml_row_size(w_type, n_embd);
    const size_t y_stride  = ggml_row_size(vtype, n_embd);
    const uint8_t * Wb = static_cast<const uint8_t *>(W_raw);
    const int32_t k_sel = std::max(native_k, k_exec);
    const bool use_dyn  = (ced_theta > 0.0f && ced_theta < 0.99f);

    parallel_for([&](int32_t tid, int32_t nt) {
        std::vector<uint8_t> qbuf(vtype != GGML_TYPE_F32 ? y_stride : 0);
        std::vector<float> probs((size_t) n_expert), scores((size_t) n_expert);
        std::vector<uint8_t> used((size_t) n_expert);
        int32_t chunk = (n_tokens + nt - 1) / nt;
        int32_t t0 = tid * chunk;
        int32_t t1 = std::min(n_tokens, t0 + chunk);
        for (int32_t t = t0; t < t1; ++t) {
            const float * x = x_all + (size_t) t * n_embd;
            const void * y_ptr = x;
            if (vtype != GGML_TYPE_F32) {
                ytr->from_float(x, qbuf.data(), n_embd);
                y_ptr = qbuf.data();
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                float logit = 0.0f;
                tr->vec_dot(n_embd, &logit, 0, Wb + (size_t) e * row_bytes, 0, y_ptr, 0, 1);
                float p = 1.0f / (1.0f + std::exp(-logit));
                probs[e]  = p;
                scores[e] = exp_bias ? (p + exp_bias[e]) : p;
            }
            std::fill(used.begin(), used.end(), 0);
            int32_t top_id[16];
            float   top_p[16];
            for (int32_t k = 0; k < k_sel; ++k) {
                int32_t bi = -1; float bv = -1e30f;
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (!used[e] && scores[e] > bv) { bv = scores[e]; bi = e; }
                }
                top_id[k] = bi;
                top_p[k]  = (bi >= 0) ? probs[bi] : 0.0f;
                if (bi >= 0) used[bi] = 1;
            }
            float sum_nat = 1e-20f;
            for (int32_t k = 0; k < k_sel; ++k) sum_nat += top_p[k];
            float p_cum = 0.0f;
            bool failed = false;
            int32_t * out_ids = out_ids_all     + (size_t) t * k_exec;
            float   * out_w   = out_weights_all + (size_t) t * k_exec;
            for (int32_t k = 0; k < k_exec; ++k) {
                float pk = top_p[k];
                p_cum += pk;
                if (use_dyn && (pk / (p_cum + 1e-9f) < ced_theta)) failed = true;
                if (!failed && top_id[k] >= 0) {
                    out_ids[k] = top_id[k];
                    out_w[k]   = (pk / sum_nat) * weights_scale;
                } else {
                    out_ids[k] = -1;
                    out_w[k]   = 0.0f;
                }
            }
        }
    });
    return true;
}

bool CpuFusedMoE::moe_ffn_decode(
    const float * h,
    const float * ffn_inp,
    const CpuExpertPtrArray & gu_exps,
    ggml_type     gu_type,
    const CpuExpertPtrArray & dn_exps,
    ggml_type     dn_type,
    const float * conv_w,
    float       * conv_state,
    int32_t       n_embd,
    int32_t       n_ff,
    int32_t       n_conv,
    float         situ_beta,
    float         situ_lin_beta,
    float       * out_h
) {
    const auto * gu_tr = ggml_get_type_traits_cpu(gu_type);
    const auto * dn_tr = ggml_get_type_traits_cpu(dn_type);
    if (!gu_tr || !gu_tr->vec_dot || !dn_tr || !dn_tr->vec_dot) {
        std::fprintf(stderr, "[usuzumi-cpu] unsupported MoE dtype gu=%s dn=%s\n",
            ggml_type_name(gu_type), ggml_type_name(dn_type));
        return false;
    }

    // 1) Quantize h [n_embd] ONCE to gu_tr->vec_dot_type (Q8_K / Q8_0 / F32)
    const ggml_type gu_vtype = gu_tr->vec_dot_type;
    const void * y_in = h;
    if (gu_vtype != GGML_TYPE_F32) {
        const auto * ytr = ggml_get_type_traits_cpu(gu_vtype);
        ytr->from_float(h, q_in_buf_.data(), n_embd);
        y_in = q_in_buf_.data();
    }

    const size_t gu_row_bytes = ggml_row_size(gu_type, n_embd);
    const size_t gu_up_offset = (size_t) n_ff * gu_row_bytes;
    const float inv_beta      = 1.0f / situ_beta;
    const float inv_lin_beta  = (situ_lin_beta > 0.0f) ? (1.0f / situ_lin_beta) : 0.0f;

    // 2) Parallel fused gate_up + SITU across all active (non-sentinel) experts
    const int32_t k_exec = gu_exps.k_exec;
    const ggml_type dn_vtype = dn_tr->vec_dot_type;
    const size_t q_mid_stride = ggml_row_size(dn_vtype, n_ff);
    const auto * dn_ytr = ggml_get_type_traits_cpu(dn_vtype);

    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_ff + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_ff, r0 + chunk);
        for (int32_t k = 0; k < k_exec; ++k) {
            if (!gu_exps.ptrs[k] || gu_exps.ids[k] < 0) continue; // True 0-FLOPs skip!
            const uint8_t * exp_base = static_cast<const uint8_t *>(gu_exps.ptrs[k]);
            float * dst_k = mid_f32_.data() + (size_t) k * n_ff;
            for (int32_t r = r0; r < r1; ++r) {
                float gv = 0.0f, uv = 0.0f;
                gu_tr->vec_dot(n_embd, &gv, 0, exp_base + (size_t) r * gu_row_bytes, 0, y_in, 0, 1);
                gu_tr->vec_dot(n_embd, &uv, 0, exp_base + gu_up_offset + (size_t) r * gu_row_bytes, 0, y_in, 0, 1);
                float act = situ_beta * std::tanh(gv * inv_beta) / (1.0f + std::exp(-gv));
                float up  = (inv_lin_beta > 0.0f) ? (situ_lin_beta * std::tanh(uv * inv_lin_beta)) : uv;
                dst_k[r] = act * up;
            }
        }
    });

    // Quantize active mid_f32_ rows into dn_vtype (Q8_K / Q8_0 / F32)
    for (int32_t k = 0; k < k_exec; ++k) {
        if (!dn_exps.ptrs[k] || dn_exps.ids[k] < 0) continue;
        if (dn_vtype != GGML_TYPE_F32) {
            dn_ytr->from_float(mid_f32_.data() + (size_t) k * n_ff,
                               q_mid_buf_.data() + (size_t) k * q_mid_stride, n_ff);
        }
    }

    // 3) Parallel fused down + weighted sum + 4-tap ffn_post_conv (+ state update) + ffn_inp residual add!
    const size_t dn_row_bytes = ggml_row_size(dn_type, n_ff);
    const int32_t k1 = n_conv - 1;
    const float inv_norm = 1.0f / std::sqrt((float)(n_conv + 1));

    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_embd + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_embd, r0 + chunk);
        for (int32_t r = r0; r < r1; ++r) {
            float moe_val = 0.0f;
            for (int32_t k = 0; k < k_exec; ++k) {
                if (!dn_exps.ptrs[k] || dn_exps.ids[k] < 0) continue; // True 0-FLOPs skip!
                const uint8_t * exp_base = static_cast<const uint8_t *>(dn_exps.ptrs[k]);
                const void * y_mid = (dn_vtype == GGML_TYPE_F32)
                    ? static_cast<const void *>(mid_f32_.data() + (size_t) k * n_ff)
                    : static_cast<const void *>(q_mid_buf_.data() + (size_t) k * q_mid_stride);
                float dot = 0.0f;
                dn_tr->vec_dot(n_ff, &dot, 0, exp_base + (size_t) r * dn_row_bytes, 0, y_mid, 0, 1);
                moe_val += dn_exps.weights[k] * dot;
            }
            float * st = conv_state + (size_t) r * k1;
            const float * cw = conv_w + (size_t) r * n_conv;
            float conv_out = moe_val * cw[k1];
            for (int32_t t = 0; t < k1; ++t) conv_out += st[t] * cw[t];
            for (int32_t t = 0; t + 1 < k1; ++t) st[t] = st[t + 1];
            st[k1 - 1] = moe_val;
            out_h[r] = ffn_inp[r] + (moe_val + conv_out) * inv_norm;
        }
    });

    return true;
}

bool CpuFusedMoE::moe_ffn_partial_sum(
    const float * h,
    const CpuExpertPtrArray & gu_exps,
    ggml_type     gu_type,
    const CpuExpertPtrArray & dn_exps,
    ggml_type     dn_type,
    int32_t       n_embd,
    int32_t       n_ff,
    float         situ_beta,
    float         situ_lin_beta,
    float       * out_partial_moe
) {
    const auto * gu_tr = ggml_get_type_traits_cpu(gu_type);
    const auto * dn_tr = ggml_get_type_traits_cpu(dn_type);
    if (!gu_tr || !gu_tr->vec_dot || !dn_tr || !dn_tr->vec_dot) return false;

    const ggml_type gu_vtype = gu_tr->vec_dot_type;
    const void * y_in = h;
    if (gu_vtype != GGML_TYPE_F32) {
        ggml_get_type_traits_cpu(gu_vtype)->from_float(h, q_in_buf_.data(), n_embd);
        y_in = q_in_buf_.data();
    }

    const size_t gu_row_bytes = ggml_row_size(gu_type, n_embd);
    const size_t gu_up_offset = (size_t) n_ff * gu_row_bytes;
    const float inv_beta      = 1.0f / situ_beta;
    const float inv_lin_beta  = (situ_lin_beta > 0.0f) ? (1.0f / situ_lin_beta) : 0.0f;
    const int32_t k_exec      = gu_exps.k_exec;
    const ggml_type dn_vtype  = dn_tr->vec_dot_type;
    const size_t q_mid_stride = ggml_row_size(dn_vtype, n_ff);
    const auto * dn_ytr       = ggml_get_type_traits_cpu(dn_vtype);

    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_ff + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_ff, r0 + chunk);
        for (int32_t k = 0; k < k_exec; ++k) {
            if (!gu_exps.ptrs[k] || gu_exps.ids[k] < 0) continue;
            const uint8_t * exp_base = static_cast<const uint8_t *>(gu_exps.ptrs[k]);
            float * dst_k = mid_f32_.data() + (size_t) k * n_ff;
            for (int32_t r = r0; r < r1; ++r) {
                float gv = 0.0f, uv = 0.0f;
                gu_tr->vec_dot(n_embd, &gv, 0, exp_base + (size_t) r * gu_row_bytes, 0, y_in, 0, 1);
                gu_tr->vec_dot(n_embd, &uv, 0, exp_base + gu_up_offset + (size_t) r * gu_row_bytes, 0, y_in, 0, 1);
                float act = situ_beta * std::tanh(gv * inv_beta) / (1.0f + std::exp(-gv));
                float up  = (inv_lin_beta > 0.0f) ? (situ_lin_beta * std::tanh(uv * inv_lin_beta)) : uv;
                dst_k[r] = act * up;
            }
        }
    });

    for (int32_t k = 0; k < k_exec; ++k) {
        if (!dn_exps.ptrs[k] || dn_exps.ids[k] < 0) continue;
        if (dn_vtype != GGML_TYPE_F32) {
            dn_ytr->from_float(mid_f32_.data() + (size_t) k * n_ff,
                               q_mid_buf_.data() + (size_t) k * q_mid_stride, n_ff);
        }
    }

    const size_t dn_row_bytes = ggml_row_size(dn_type, n_ff);
    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_embd + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_embd, r0 + chunk);
        for (int32_t r = r0; r < r1; ++r) {
            float moe_val = 0.0f;
            for (int32_t k = 0; k < k_exec; ++k) {
                if (!dn_exps.ptrs[k] || dn_exps.ids[k] < 0) continue;
                const uint8_t * exp_base = static_cast<const uint8_t *>(dn_exps.ptrs[k]);
                const void * y_mid = (dn_vtype == GGML_TYPE_F32)
                    ? static_cast<const void *>(mid_f32_.data() + (size_t) k * n_ff)
                    : static_cast<const void *>(q_mid_buf_.data() + (size_t) k * q_mid_stride);
                float dot = 0.0f;
                dn_tr->vec_dot(n_ff, &dot, 0, exp_base + (size_t) r * dn_row_bytes, 0, y_mid, 0, 1);
                moe_val += dn_exps.weights[k] * dot;
            }
            out_partial_moe[r] = moe_val;
        }
    });
    return true;
}

bool CpuFusedMoE::moe_prefill_quantize_inputs(
    const float * h_all,
    int32_t       n_tokens,
    int32_t       n_embd,
    ggml_type     gu_type
) {
    const auto * gu_tr = ggml_get_type_traits_cpu(gu_type);
    if (!gu_tr || !gu_tr->vec_dot) return false;
    const ggml_type vtype = gu_tr->vec_dot_type;
    pf_q_in_type_   = vtype;
    pf_q_in_stride_ = ggml_row_size(vtype, n_embd);
    const size_t need = (size_t) n_tokens * pf_q_in_stride_;
    if (pf_q_in_buf_.size() < need) pf_q_in_buf_.resize(need);

    if (vtype == GGML_TYPE_F32) {
        std::memcpy(pf_q_in_buf_.data(), h_all, need);
    } else {
        const auto * ytr = ggml_get_type_traits_cpu(vtype);
        parallel_for([&](int32_t tid, int32_t nt) {
            int32_t chunk = (n_tokens + nt - 1) / nt;
            int32_t t0 = tid * chunk;
            int32_t t1 = std::min(n_tokens, t0 + chunk);
            for (int32_t t = t0; t < t1; ++t) {
                ytr->from_float(h_all + (size_t) t * n_embd,
                                pf_q_in_buf_.data() + (size_t) t * pf_q_in_stride_, n_embd);
            }
        });
    }
    return true;
}

bool CpuFusedMoE::moe_prefill_expert_batch(
    const void  * gu_exp,
    ggml_type     gu_type,
    const void  * dn_exp,
    ggml_type     dn_type,
    const int32_t * tok_ids,
    const float   * tok_w,
    int32_t       m_tok,
    int32_t       n_embd,
    int32_t       n_ff,
    float         situ_beta,
    float         situ_lin_beta,
    float       * io_moe_sum
) {
    if (m_tok <= 0 || !gu_exp || !dn_exp) return true;
    const auto * gu_tr = ggml_get_type_traits_cpu(gu_type);
    const auto * dn_tr = ggml_get_type_traits_cpu(dn_type);
    if (!gu_tr || !gu_tr->vec_dot || !dn_tr || !dn_tr->vec_dot) return false;

    const ggml_type dn_vtype   = dn_tr->vec_dot_type;
    const size_t q_mid_stride  = ggml_row_size(dn_vtype, n_ff);
    const auto * dn_ytr        = ggml_get_type_traits_cpu(dn_vtype);

    if (pf_mid_f32_.size() < (size_t) m_tok * n_ff) pf_mid_f32_.resize((size_t) m_tok * n_ff);
    if (dn_vtype != GGML_TYPE_F32 && pf_q_mid_buf_.size() < (size_t) m_tok * q_mid_stride) {
        pf_q_mid_buf_.resize((size_t) m_tok * q_mid_stride);
    }

    const size_t gu_row_bytes = ggml_row_size(gu_type, n_embd);
    const size_t gu_up_offset = (size_t) n_ff * gu_row_bytes;
    const float inv_beta      = 1.0f / situ_beta;
    const float inv_lin_beta  = (situ_lin_beta > 0.0f) ? (1.0f / situ_lin_beta) : 0.0f;
    const uint8_t * gu_base   = static_cast<const uint8_t *>(gu_exp);

    // Stage 1: L1-friendly row-outer loop (each weight row loaded ONCE and reused across all m_tok tokens!)
    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_ff + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_ff, r0 + chunk);
        for (int32_t r = r0; r < r1; ++r) {
            const uint8_t * g_row = gu_base + (size_t) r * gu_row_bytes;
            const uint8_t * u_row = gu_base + gu_up_offset + (size_t) r * gu_row_bytes;
            for (int32_t j = 0; j < m_tok; ++j) {
                const void * y_in = pf_q_in_buf_.data() + (size_t) tok_ids[j] * pf_q_in_stride_;
                float gv = 0.0f, uv = 0.0f;
                gu_tr->vec_dot(n_embd, &gv, 0, g_row, 0, y_in, 0, 1);
                gu_tr->vec_dot(n_embd, &uv, 0, u_row, 0, y_in, 0, 1);
                float act = situ_beta * std::tanh(gv * inv_beta) / (1.0f + std::exp(-gv));
                float up  = (inv_lin_beta > 0.0f) ? (situ_lin_beta * std::tanh(uv * inv_lin_beta)) : uv;
                pf_mid_f32_[(size_t) j * n_ff + r] = act * up;
            }
        }
    });

    if (dn_vtype != GGML_TYPE_F32) {
        parallel_for([&](int32_t tid, int32_t nt) {
            int32_t chunk = (m_tok + nt - 1) / nt;
            int32_t j0 = tid * chunk;
            int32_t j1 = std::min(m_tok, j0 + chunk);
            for (int32_t j = j0; j < j1; ++j) {
                dn_ytr->from_float(pf_mid_f32_.data() + (size_t) j * n_ff,
                                   pf_q_mid_buf_.data() + (size_t) j * q_mid_stride, n_ff);
            }
        });
    }

    // Stage 2: Down projection row-outer loop (each weight row reused across all m_tok tokens, race-free +=!)
    const size_t dn_row_bytes = ggml_row_size(dn_type, n_ff);
    const uint8_t * dn_base   = static_cast<const uint8_t *>(dn_exp);
    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_embd + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_embd, r0 + chunk);
        for (int32_t r = r0; r < r1; ++r) {
            const uint8_t * d_row = dn_base + (size_t) r * dn_row_bytes;
            for (int32_t j = 0; j < m_tok; ++j) {
                const void * y_mid = (dn_vtype == GGML_TYPE_F32)
                    ? static_cast<const void *>(pf_mid_f32_.data() + (size_t) j * n_ff)
                    : static_cast<const void *>(pf_q_mid_buf_.data() + (size_t) j * q_mid_stride);
                float dot = 0.0f;
                dn_tr->vec_dot(n_ff, &dot, 0, d_row, 0, y_mid, 0, 1);
                io_moe_sum[(size_t) tok_ids[j] * n_embd + r] += tok_w[j] * dot;
            }
        }
    });
    return true;
}

bool CpuFusedMoE::moe_prefill_conv_add(
    const float * moe_sum,
    const float * ffn_inp,
    const float * conv_w,
    float       * conv_state,
    int32_t       n_tokens,
    int32_t       n_embd,
    int32_t       n_conv,
    float       * out_h
) {
    const int32_t k1 = n_conv - 1;
    const float inv_norm = 1.0f / std::sqrt((float)(n_conv + 1));
    parallel_for([&](int32_t tid, int32_t nt) {
        int32_t chunk = (n_embd + nt - 1) / nt;
        int32_t r0 = tid * chunk;
        int32_t r1 = std::min(n_embd, r0 + chunk);
        for (int32_t r = r0; r < r1; ++r) {
            float * st = conv_state + (size_t) r * k1;
            const float * cw = conv_w + (size_t) r * n_conv;
            for (int32_t t = 0; t < n_tokens; ++t) {
                const size_t off = (size_t) t * n_embd + r;
                const float x = moe_sum[off];
                float conv_out = x * cw[k1];
                for (int32_t j = 0; j < k1; ++j) conv_out += st[j] * cw[j];
                for (int32_t j = 0; j + 1 < k1; ++j) st[j] = st[j + 1];
                st[k1 - 1] = x;
                out_h[off] = ffn_inp[off] + (x + conv_out) * inv_norm;
            }
        }
    });
    return true;
}

} // namespace usuzumi
