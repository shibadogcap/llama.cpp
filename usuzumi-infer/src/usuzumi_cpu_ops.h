#pragma once

#include "ggml.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace usuzumi {

struct CpuExpertPtrArray {
    static constexpr int MAX_K = 8;
    const void * ptrs[MAX_K] = {};
    int32_t      ids[MAX_K]  = {};
    float        weights[MAX_K] = {};
    int32_t      k_exec = 0;
};

// Persistent low-latency thread pool + SIMD-accelerated fused MoE engine for ALL CPUs
// (x86 AVX2/AVX-512/VNNI, Apple Silicon & Android arm64 NEON/i8mm, RISC-V RVV via libggml-cpu traits!).
class CpuFusedMoE {
public:
    CpuFusedMoE() = default;
    ~CpuFusedMoE();

    CpuFusedMoE(const CpuFusedMoE &) = delete;
    CpuFusedMoE & operator=(const CpuFusedMoE &) = delete;

    void init(int32_t n_threads, int32_t n_embd, int32_t n_ff);
    void shutdown();

    // Fused CED Router (19 ggml ops -> 1 pass, works on F32/F16/BF16/Q8_0 router weights)
    bool ced_router(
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
        float       * out_weights);

    // Batch CED Router for Prefill (parallelizes across all n_tokens in ONE parallel_for -> 256x fewer barriers!)
    bool ced_router_batch(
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
        float       * out_weights_all);

    // Fused MoE FFN (1-token decode, L1-cache friendly, true 0-FLOPs skip for sentinel id < 0):
    //   1) quantize h -> vec_dot_type (Q8_K / Q8_0 / F32) ONCE
    //   2) parallel SIMD gate_up + SITU + quantize_mid across all threads
    //   3) parallel SIMD down + weighted sum + 4-tap ffn_post_conv (+ state update) + ffn_inp residual add
    bool moe_ffn_decode(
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
        float       * out_h);

    // Partial MoE sum ONLY (for Hybrid GPU+CPU miss execution: computes weighted sum of CPU-assigned cold experts
    // in parallel with GPU-assigned hot experts; only 9 KiB [n_embd] is uploaded back to GPU!)
    bool moe_ffn_partial_sum(
        const float * h,
        const CpuExpertPtrArray & gu_exps,
        ggml_type     gu_type,
        const CpuExpertPtrArray & dn_exps,
        ggml_type     dn_type,
        int32_t       n_embd,
        int32_t       n_ff,
        float         situ_beta,
        float         situ_lin_beta,
        float       * out_partial_moe);

    // Expert-Centric Grouped Batch Prefill for ALL CPUs (L3 weight reuse across all m_tok tokens using expert e!):
    bool moe_prefill_quantize_inputs(
        const float * h_all,          // [n_tokens, n_embd]
        int32_t       n_tokens,
        int32_t       n_embd,
        ggml_type     gu_type);

    bool moe_prefill_expert_batch(
        const void  * gu_exp,         // single expert gate_up
        ggml_type     gu_type,
        const void  * dn_exp,         // single expert down
        ggml_type     dn_type,
        const int32_t * tok_ids,      // [m_tok]
        const float   * tok_w,        // [m_tok]
        int32_t       m_tok,
        int32_t       n_embd,
        int32_t       n_ff,
        float         situ_beta,
        float         situ_lin_beta,
        float       * io_moe_sum);    // [n_tokens, n_embd] accumulated in-place

    bool moe_prefill_conv_add(
        const float * moe_sum,        // [n_tokens, n_embd]
        const float * ffn_inp,        // [n_tokens, n_embd]
        const float * conv_w,         // [n_embd, n_conv]
        float       * conv_state,     // [n_embd, n_conv - 1]
        int32_t       n_tokens,
        int32_t       n_embd,
        int32_t       n_conv,
        float       * out_h);         // [n_tokens, n_embd]

private:
    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    // Low-latency hybrid spin+sleep barrier: 0-us spin during MoE, 0% CPU sleep during Attention!
    std::atomic<uint64_t> job_gen_{0};
    std::atomic<int32_t>  done_cnt_{0};
    std::atomic<int32_t>  sleeping_cnt_{0};
    std::atomic<bool>     stop_{false};
    std::mutex            wake_mu_;
    std::condition_variable wake_cv_;
    std::function<void(int32_t, int32_t)> cur_fn_;

    // Reusable L1/L2-friendly aligned scratch buffers (zero per-token heap alloc!)
    std::vector<uint8_t> q_in_buf_;
    std::vector<float>   mid_f32_;     // [MAX_K * n_ff]
    std::vector<uint8_t> q_mid_buf_;   // [MAX_K * row_size(vec_dot_type, n_ff)]
    std::vector<float>   router_probs_;
    std::vector<float>   router_scores_;
    // Batch Prefill scratch (grows on demand up to max_batch)
    std::vector<uint8_t> pf_q_in_buf_;
    size_t               pf_q_in_stride_ = 0;
    ggml_type            pf_q_in_type_   = GGML_TYPE_F32;
    std::vector<float>   pf_mid_f32_;
    std::vector<uint8_t> pf_q_mid_buf_;

    void parallel_for(const std::function<void(int32_t, int32_t)> & fn);
    void worker_loop(int32_t tid);
};

} // namespace usuzumi
