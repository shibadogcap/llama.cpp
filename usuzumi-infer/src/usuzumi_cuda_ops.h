#pragma once

#include "ggml.h"

#include <cstdint>

namespace usuzumi {

struct CudaExpertPtrArray {
    static constexpr int MAX_K = 8;
    const void * ptrs[MAX_K] = {};
    int32_t      ids[MAX_K]  = {};
    float        weights[MAX_K] = {};
    int32_t      k_exec = 0;
};

struct CudaRouterScratch {
    int32_t max_batch = 1;
    int32_t n_embd    = 0;
    int32_t n_ff      = 0;

    // Decode (single-token) device buffers
    float   * d_probs       = nullptr; // [n_expert] for 16-CTA cooperative 1-kernel router
    float   * d_scores      = nullptr; // [n_expert]
    int32_t * d_router_done = nullptr; // [1] atomic barrier (auto-reset to 0 by last CTA!)
    int32_t * d_ids         = nullptr; // [MAX_K]
    float   * d_weights     = nullptr; // [MAX_K]
    void    * d_x_q8    = nullptr; // [max_batch * (n_embd/32) * sizeof(block_q8_1)]
    void    * d_mid_q8  = nullptr; // [max(MAX_K, max_batch) * (n_ff/32) * sizeof(block_q8_1)]

    // Batch / Prefill reusable device & pinned host buffers
    int32_t * d_batch_ids     = nullptr; // [max_batch * MAX_K]
    float   * d_batch_weights = nullptr; // [max_batch * MAX_K]
    float   * d_prefill_sum   = nullptr; // [max_batch * n_embd]
    int32_t * d_tok_idx       = nullptr; // [max_batch * MAX_K]
    float   * d_tok_w         = nullptr; // [max_batch * MAX_K]

    int32_t * h_ids_pinned    = nullptr; // pinned host [max_batch * MAX_K]
    float   * h_w_pinned      = nullptr; // pinned host [max_batch * MAX_K]
    int32_t * h_tok_idx_pin   = nullptr; // pinned host [max_batch * MAX_K]
    float   * h_tok_w_pin     = nullptr; // pinned host [max_batch * MAX_K]

    bool alloc(int32_t n_embd_, int32_t n_ff_, int32_t n_expert_, int32_t max_batch_ = 512);
    void free_all();
};

// 1-Pass Fused CED Router (1 CTA x 8 warps = 256 threads: GEMV + sigmoid + bias + Top-K + CED + sentinel -1 in ONE kernel!)
// When out_h_ids == nullptr && out_h_weights == nullptr, ZERO D2H and ZERO sync (stays 100% on GPU for Super CUDA Graph!).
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
    const float * d_dn_scale = nullptr); // optional [n_expert] F32 per-expert down scale (e.g. NVFP4)

// Batch 1-Pass Fused CED Router for Prefill (n_tokens in ONE kernel launch + ONE pinned D2H sync!)
bool usuzumi_cuda_ced_router_batch(
    const float * d_x,            // [n_tokens, n_embd]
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
    int32_t     * out_h_ids,      // [n_tokens * k_exec]
    float       * out_h_weights,  // [n_tokens * k_exec]
    const float * d_dn_scale = nullptr); // optional [n_expert] F32 per-expert down scale (e.g. NVFP4)

// Fused MoE Decode (with host-resolved pointers: 3-tier streamed or hybrid GPU+CPU!)
// Directly outputs Q8_1 from gate_up_situ (eliminates intermediate F32 buffer & 2nd quantize kernel!).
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
    const float * d_extra_moe_sum = nullptr);

// Zero-Sync All-Device Resident MoE Decode (reads d_ids / d_weights straight from GPU scratch -> Super CUDA Graph eligible!)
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
    void        * cuda_stream);

// Expert-Centric Grouped Batch Prefill helpers:
//   1) usuzumi_cuda_prefill_prep: quantize all n_tokens inputs -> d_x_q8 and zero d_prefill_sum
//   2) usuzumi_cuda_prefill_expert_batch: process ONE expert across all m_tok tokens using it (L1 weight reuse x TILE_M=8!)
//   3) usuzumi_cuda_prefill_conv_add: causal 4-tap ffn_post_conv (+ state update) + ffn_inp residual add across all n_tokens!
bool usuzumi_cuda_prefill_prep(
    const float * d_h_all,        // [n_tokens, n_embd]
    int32_t       n_tokens,
    int32_t       n_embd,
    CudaRouterScratch & scratch,
    void        * cuda_stream);

bool usuzumi_cuda_prefill_upload_assigns(
    const int32_t * h_tok_ids,    // [total_assigns]
    const float   * h_tok_w,      // [total_assigns]
    int32_t       total_assigns,
    CudaRouterScratch & scratch,
    void        * cuda_stream);

bool usuzumi_cuda_prefill_expert_batch(
    const void  * d_gu_exp,       // single expert gate_up [n_embd, 2*n_ff]
    ggml_type     gu_type,
    const void  * d_dn_exp,       // single expert down [n_ff, n_embd]
    ggml_type     dn_type,
    int32_t       assign_offset,  // offset in scratch.d_tok_idx / d_tok_w
    int32_t       m_tok,
    int32_t       n_embd,
    int32_t       n_ff,
    float         situ_beta,
    float         situ_lin_beta,
    CudaRouterScratch & scratch,
    void        * cuda_stream);

bool usuzumi_cuda_prefill_conv_add(
    const float * d_ffn_inp,      // [n_tokens, n_embd]
    const float * d_conv_w,       // [n_conv, n_embd]
    float       * d_conv_state,   // [n_conv - 1, n_embd]
    int32_t       n_tokens,
    int32_t       n_embd,
    int32_t       n_conv,
    CudaRouterScratch & scratch,
    float       * d_out,          // [n_tokens, n_embd]
    void        * cuda_stream);

// Direct CUDA stream & Super-Graph capture helpers
void * usuzumi_cuda_get_ggml_stream(void * ggml_backend); // extracts exact ggml-cuda non-blocking cudaStream_t!
void * usuzumi_cuda_stream_create();
void   usuzumi_cuda_stream_destroy(void * stream);
void   usuzumi_cuda_stream_sync(void * stream);
void * usuzumi_cuda_malloc(size_t bytes);
void   usuzumi_cuda_free(void * ptr);
void   usuzumi_cuda_memcpy_h2d_async(void * dst, const void * src, size_t bytes, void * stream);
void   usuzumi_cuda_memcpy_d2d_async(void * dst, const void * src, size_t bytes, void * stream);
void   usuzumi_cuda_memcpy_d2h_sync(void * dst, const void * src, size_t bytes, void * stream);

// Fused 1-query Depth-Mix + RMSNorm (for pass<=0 / Prelude / Coda FFN input: replaces 9 ggml kernels with 2!)
bool usuzumi_cuda_depth_mix_rmsnorm_1q(
    const float * d_pre_stack,    // [n_pre, n_embd] (nullable when n_pre == 0)
    int32_t       n_pre,
    const float * d_cur,          // [n_embd]
    const float * d_query,        // [n_embd]
    const float * d_norm_w,       // [n_embd]
    int32_t       n_embd,
    float         rms_eps,
    float       * d_scratch,      // >= 68 floats
    float       * d_out,          // [n_embd]
    void        * cuda_stream);
// Fused 1-token Depth-Mix (multi-SM parallel float2, 1x states read!)
bool usuzumi_cuda_depth_mix_1tok(
    const float * d_pre_stack,    // [n_pre, n_embd] (nullable when n_pre == 0)
    int32_t       n_pre,
    const float * d_cur,          // [n_embd]
    const float * d_query,        // [n_q, n_embd]
    int32_t       n_q,            // 1, 3, or 4
    int32_t       n_embd,
    float       * d_scratch,      // >= 68 floats
    float       * d_out,          // [n_q, n_embd]
    void        * cuda_stream);

// Fused F16 half2 Multi-Controller Loop-Ctrl + RMSNorm (runs 1 or 3 controllers in 3 launches, -113 MiB/tok!)
// Uses packed F16 ctrl_gf [rank, 2*n_embd] (gain in first n_embd rows, forget in second n_embd rows).
bool usuzumi_cuda_loop_ctrl_rmsnorm_f16_multi(
    const float * d_cur_all,      // [n_embd] if cur_stride==0 else [n_ctrl, n_embd]
    int32_t       cur_stride,     // 0 (broadcast SWA) or n_embd (separate Q/K/V)
    const float * d_msg_all,      // [n_ctrl, n_embd]
    const void  * d_w_down_0,     // F16 [2*n_embd, rank]
    const void  * d_w_down_1,     // nullable when n_ctrl == 1
    const void  * d_w_down_2,     // nullable when n_ctrl == 1
    const void  * d_w_gf_0,       // F16 [rank, 2*n_embd]
    const void  * d_w_gf_1,
    const void  * d_w_gf_2,
    const float * d_norm_w_0,     // F32 [n_embd]
    const float * d_norm_w_1,
    const float * d_norm_w_2,
    int32_t       n_ctrl,         // 1 or 3
    int32_t       n_embd,
    int32_t       rank,           // 64
    float         rms_eps,
    float       * d_gate_buf,     // scratch [n_ctrl * rank + 4] floats
    float       * d_out_all,      // [n_ctrl, n_embd]
    void        * cuda_stream,
    float       * d_pre_norm_0 = nullptr); // optional [n_embd] pre-norm copy of ctrl 0 (for QSA v3!)

// Fast 2-stage GPU argmax for LM-Head logits [0..n-1] (eliminates softcap+unpad+argmax 5-kernel 4MiB DRAM roundtrip!)
// Mathematically exact since tanh(x/cap)*cap is strictly increasing.
bool usuzumi_cuda_argmax_f32(
    const float * d_logits,
    int32_t       n,
    float       * d_tmp_vals, // >= 256 floats
    int32_t     * d_tmp_idxs, // >= 256 int32s
    int32_t     * d_out_idx,  // [1] int32 on device
    void        * cuda_stream);

// Super CUDA Graph helpers (captures entire 48L Attention + Evolved CED-MoE + LM-Head into 1 cudaGraphLaunch!)
void   usuzumi_cuda_disable_ggml_graph_for(void * ggml_backend, const void * first_node_ptr);
bool   usuzumi_cuda_graph_begin_capture(void * stream);
void * usuzumi_cuda_graph_end_and_instantiate(void * stream); // returns opaque cudaGraphExec_t or nullptr
bool   usuzumi_cuda_graph_launch(void * graph_exec, void * stream);
void   usuzumi_cuda_graph_destroy(void * graph_exec);

} // namespace usuzumi
