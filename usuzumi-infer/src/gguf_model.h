#pragma once

#include "platform_io.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace usuzumi {

struct HParams {
    std::string arch;
    std::string model_name;

    // Core dimensions
    int32_t n_embd           = 0;
    int32_t n_phys           = 0;  // physical layers (24)
    int32_t n_layer          = 0;  // expanded virtual layers (48)
    int32_t core_start       = 0;  // 4
    int32_t core_end         = 0;  // 20
    int32_t n_passes         = 1;  // 3
    int32_t gate_rank        = 0;  // loop gate rank
    bool    varying          = false;

    int32_t n_vocab_padded   = 0;
    int32_t n_vocab_unpadded = 0;
    int32_t n_ctx_train      = 0;

    // Attention & short conv
    int32_t n_head           = 0;
    int32_t n_head_kv        = 0;
    int32_t n_embd_head      = 0;
    int32_t n_swa            = 256;
    int32_t n_relative       = 0;
    int32_t n_relative_extent = 0;
    int32_t n_log_scale_floor = 0;
    float   f_log_scale_alpha = 0.0f;
    float   f_norm_rms_eps   = 1e-6f;
    float   f_qk_clip        = 0.0f;
    float   f_relative_clip  = 0.0f;
    int32_t attn_res_block_size = 4;
    int32_t n_shortconv_l_cache = 4;
    int32_t n_sconv_channels = 0; // max(2*n_embd_k_gqa + 2*n_embd)

    // MoE & SITU
    int32_t n_expert         = 0;
    int32_t n_expert_used    = 8;
    int32_t n_ff_exp         = 0;
    float   situ_beta        = 1.0f;
    float   situ_linear_beta = 0.0f;
    float   expert_weights_scale = 1.0f;
    float   f_final_logit_softcapping = 0.0f;

    // Per-physical-layer arrays (size n_phys), expanded via layer_phys(il)
    std::vector<int32_t> n_head_arr;
    std::vector<int32_t> n_head_kv_arr;
    std::vector<int32_t> n_ff_exp_arr;
    std::vector<uint8_t> is_swa_arr; // 1 = SWA, 0 = Full attention

    // Special token IDs & template
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t pad_id = -1;
    std::string chat_template;

    int32_t layer_phys(int32_t il) const {
        return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
    }
    bool is_swa(int32_t il) const { return is_swa_arr[layer_phys(il)] != 0; }
    int32_t head(int32_t il) const { return n_head_arr[layer_phys(il)]; }
    int32_t head_kv(int32_t il) const { return n_head_kv_arr[layer_phys(il)]; }
    int32_t ff_exp(int32_t il) const { return n_ff_exp_arr[layer_phys(il)]; }
    int32_t embd_k_gqa(int32_t il) const { return head_kv(il) * n_embd_head; }
};

struct TensorLoc {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int32_t     n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint64_t    file_offset = 0; // absolute byte offset in GGUF file
    uint64_t    n_bytes = 0;
};

struct PhysLayerWeights {
    // Attention
    ggml_tensor * wq = nullptr;
    ggml_tensor * wk = nullptr;
    ggml_tensor * wv = nullptr;
    ggml_tensor * wo = nullptr;
    ggml_tensor * wqkv_gate = nullptr;
    ggml_tensor * attn_q_clip = nullptr;
    ggml_tensor * attn_sink_proj = nullptr;
    ggml_tensor * attn_rel = nullptr;
    ggml_tensor * attn_rel_bias = nullptr;
    ggml_tensor * attn_rel_clip = nullptr;

    // Short convolutions
    ggml_tensor * attn_k_conv = nullptr;
    ggml_tensor * attn_v_conv = nullptr;
    ggml_tensor * attn_post_conv = nullptr;
    ggml_tensor * ffn_post_conv = nullptr;

    // Norms / dynamic conv projections
    ggml_tensor * attn_norm = nullptr;       // SWA only
    ggml_tensor * attn_q_inp_norm = nullptr; // Full only
    ggml_tensor * attn_k_inp_norm = nullptr;
    ggml_tensor * attn_v_inp_norm = nullptr;
    ggml_tensor * attn_k_conv_proj = nullptr;
    ggml_tensor * attn_v_conv_proj = nullptr;

    // Depth attention residual queries
    ggml_tensor * attn_res_query = nullptr; // phys > 0
    ggml_tensor * ffn_res_query = nullptr;

    // MoE router (always resident)
    ggml_tensor * ffn_norm = nullptr;
    ggml_tensor * ffn_gate_inp = nullptr;
    ggml_tensor * ffn_exp_probs_b = nullptr;

    // Vertically packed same-input projections (exact zero-error byte concat of same-dtype weights!)
    // w_q_pack combines wq + wqkv_gate + (optional attn_rel, attn_sink_proj if same dtype) -> 1 GEMV instead of 4!
    ggml_tensor * w_q_pack = nullptr;
    int64_t q_pack_off_q    = -1, q_pack_n_q    = 0;
    int64_t q_pack_off_gate = -1, q_pack_n_gate = 0;
    int64_t q_pack_off_rel  = -1, q_pack_n_rel  = 0;
    int64_t q_pack_off_sink = -1, q_pack_n_sink = 0;

    // w_kv_pack combines wk + wv when same dtype (used on SWA layers when K & V share inputs[0]) -> 1 GEMV instead of 2!
    ggml_tensor * w_kv_pack = nullptr;
    int64_t kv_pack_off_k = -1, kv_pack_n_k = 0;
    int64_t kv_pack_off_v = -1, kv_pack_n_v = 0;

    // w_qkv_pack combines ALL same-input SWA projections (Q + Gate + [Rel] + [Sink] + K + V) into ONE single GEMV!
    // Cuts 20 quantize_q8_1 + 20 mul_mat_vec_q launches/token with ZERO extra VRAM (w_q_pack/wk/wv are zero-copy views!).
    ggml_tensor * w_qkv_pack = nullptr;
    int64_t qkv_pack_off_k = -1, qkv_pack_n_k = 0;
    int64_t qkv_pack_off_v = -1, qkv_pack_n_v = 0;

    // w_rel_sink_pack combines attn_rel + attn_sink_proj in F16 (converts BF16->F16 + halves launches: -48 GEMVs/tok!)
    ggml_tensor * w_rel_sink_pack = nullptr;
    int64_t rel_sink_off_rel  = -1, rel_sink_n_rel  = 0;
    int64_t rel_sink_off_sink = -1, rel_sink_n_sink = 0;

    // MoE experts: either resident on GPU/RAM (when full_moe_resident == true) OR streamed per-expert!
    ggml_tensor * ffn_gate_up_exps   = nullptr;
    ggml_tensor * ffn_down_exps      = nullptr;
    ggml_tensor * ffn_gate_up_exps_s = nullptr; // optional per-expert F32 weight scale (e.g. NVFP4 `.scale`)
    ggml_tensor * ffn_down_exps_s    = nullptr; // optional per-expert F32 weight scale (e.g. Ora NVFP4 `ffn_down_exps.scale`)
    std::vector<float> ffn_down_scale_host;     // host copy [n_expert] for CPU / Portable GPU Tier-1 zero-overhead fold!

    // Exact file layout for zero-mmap per-expert streaming:
    TensorLoc gate_up_loc;
    TensorLoc down_loc;
    uint64_t  gate_up_expert_bytes = 0; // bytes per single expert [n_embd, 2*n_ff_exp]
    uint64_t  down_expert_bytes    = 0; // bytes per single expert [n_ff_exp, n_embd]
};

struct LoopLayerWeights {
    ggml_tensor * msg_query = nullptr;
    ggml_tensor * ctrl_down[4]   = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor * ctrl_gain[4]   = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor * ctrl_forget[4] = {nullptr, nullptr, nullptr, nullptr};
    // Packed F16 [64, 2*n_embd] combining ctrl_gain + ctrl_forget (-113 MiB/tok + -96 GEMV + -96 tanh/tok!)
    ggml_tensor * ctrl_gf[4]     = {nullptr, nullptr, nullptr, nullptr};
};

class InklingModel {
public:
    InklingModel() = default;
    ~InklingModel();

    InklingModel(const InklingModel &) = delete;
    InklingModel & operator=(const InklingModel &) = delete;

    // Open GGUF metadata & tensor table ONLY (no mmap, <20 ms, ~50 MB RSS)
    bool open_header(const std::string & path);

    // Load all always-resident Dense + Router + Loop weights onto target backend (GPU or CPU).
    // If load_all_experts == true, also loads all 24 physical MoE expert tensors onto the same backend.
    bool load_weights(ggml_backend_t backend, bool load_all_experts, bool allow_repack_experts = false);

    void print_summary() const;

    // Direct pread helper (thread-safe POSIX pread / Windows OVERLAPPED, zero mmap!)
    bool pread_exact(void * dst, size_t nbytes, uint64_t offset, bool drop_pagecache = false) const;

    const HParams & hp() const { return hp_; }
    const std::string & path() const { return path_; }
    int fd() const { return file_.native_fd(); }
    bool all_experts_resident() const { return all_experts_resident_; }

    // Global weights
    ggml_tensor * tok_embd = nullptr;
    ggml_tensor * tok_norm = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * output_norm = nullptr;
    ggml_tensor * output_res_query = nullptr;

    std::vector<PhysLayerWeights> layers;      // size n_phys (24)
    std::vector<LoopLayerWeights> loop_layers; // size core_end - core_start (16)

    // Raw vocabulary arrays from GGUF (for built-in tokenizer)
    std::string tok_model_type;
    std::string tok_pre_type;
    std::vector<std::string> vocab_tokens;
    std::vector<int32_t>     vocab_token_types;
    std::vector<std::string> vocab_merges;

    const std::unordered_map<std::string, TensorLoc> & tensor_locs() const { return locs_; }

private:
    std::string path_;
    DirectFileReader file_;
    HParams hp_;
    uint64_t data_offset_ = 0;
    bool all_experts_resident_ = false;

    std::unordered_map<std::string, TensorLoc> locs_;
    ggml_context * weight_ctx_ = nullptr;
    ggml_backend_buffer_t weight_buf_ = nullptr;
    ggml_context * repack_ctx_ = nullptr;
    ggml_backend_buffer_t repack_buf_ = nullptr;
};

} // namespace usuzumi
