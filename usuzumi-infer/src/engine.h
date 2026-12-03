#pragma once

#include "expert_cache.h"
#include "gguf_model.h"
#include "platform_io.h"
#include "usuzumi_cpu_ops.h"
#ifdef USUZUMI_USE_CUDA
#include "usuzumi_cuda_ops.h"
#endif
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace usuzumi {

struct EngineConfig {
    int32_t n_ctx           = 4096;
    int32_t max_batch       = 512;
    int32_t n_threads       = 8;
    bool    use_gpu         = true;
    int32_t gpu_device      = 0;

    // CED-MoE / Top-K runtime gears (same semantics as llama.cpp-inkling)
    int32_t topk_decode     = 4;     // INKLING_MOE_TOPK (set 4 with ced_theta=0.22, or 3 / 2 / 8)
    int32_t topk_prefill    = 3;     // INKLING_MOE_TOPK_PREFILL
    int32_t topk_core       = 3;     // INKLING_MOE_TOPK_CORE
    int32_t ced_native_k    = 8;     // 0 = disabled (renorm), 8 = non-renorm CED
    float   ced_theta       = 0.22f; // >0 = dynamic decode CED threshold
    bool    ced_on_prefill  = false;

    // KV cache quantization (GGML_TYPE_F16 or GGML_TYPE_Q8_0)
    ggml_type kv_type       = GGML_TYPE_Q8_0;

    // Phase 1: True 3-Tier Edge0 Streaming & Evolved Fused CUDA MoE
    int32_t vram_cache_mib    = 0;     // >0 enables 3-tier streaming (Tier-1 VRAM pool MiB)
    int32_t ram_cache_mib     = 1024;  // Tier-2 Pinned RAM pool MiB (used when vram_cache_mib > 0)
    int32_t io_threads        = 4;     // Tier-3 async NVMe pread workers
    bool    drop_os_pagecache = false; // POSIX_FADV_DONTNEED after disk reads (strict low-RAM cap)
    bool    use_fused_moe     = true;  // Default ON for CUDA (90 t/s Super CUDA Graph decode + 2000+ t/s MMQ prefill!)
    bool    hybrid_miss       = false; // Execute Tier-1 VRAM misses on CPU SIMD (0 VRAM eviction, 9 KiB merge!)
    bool    uma_mode          = false; // Unified-Memory zero-copy cache (auto-enabled on iGPU / Apple Metal!)
    bool    spec_ngram        = false; // Zero-training Prompt Lookup / N-gram speculative decoding (100% lossless!)
    int32_t spec_draft_k      = 4;     // Max draft tokens per step for --spec-ngram

    // Optional Coda-preserving LLKV+QSA v3 sidecar (LLK1 binary) for 24/48L or 36/48L prefill
    std::string llkv_path;
    int32_t     llkv_min_tokens = 128;

    // Optional QSA v3 block-sparse indexer (QSAW v1 binary, e.g. inkling2-qsa-indexer-v3.bin, 22.5 MiB)
    // Keeps Full-Attn 8L O(1) at 32K/64K/256K/1M context!
    std::string qsa_path;
    int32_t     qsa_budget  = 4096;
    int32_t     qsa_local   = 512;
    int32_t     qsa_sink    = 64;
    int32_t     qsa_min_ctx         = 0; // Decode QSA threshold (0 = auto: 24576 -> activates at 32K where Compact-Gather beats Dense!)
    int32_t     qsa_prefill_min_ctx = 0; // Prefill QSA threshold (0 = auto: 65536 -> keeps 16K-32K Prefill at full Dense speed!)

    bool    profile_ops     = false;
};

struct EngineCheckpoint {
    int32_t n_past = 0;
    std::vector<int32_t> tokens;      // exact token prefix represented by this checkpoint
    std::vector<uint8_t> sconv_bytes; // 48-layer ShortConv recurrent states (~3.66 MiB)
    bool valid() const { return !sconv_bytes.empty(); }
};

class InklingEngine {
public:
    InklingEngine() = default;
    ~InklingEngine();

    InklingEngine(const InklingEngine &) = delete;
    InklingEngine & operator=(const InklingEngine &) = delete;

    bool init(const std::string & model_path, const EngineConfig & cfg);
    void reset_state();

    // Lightweight state checkpointing (~3.66 MiB ShortConv snapshot) for Agent-Loop LCP Resume & N-gram Speculation!
    bool save_checkpoint(EngineCheckpoint & out, const std::vector<int32_t> & prefix_tokens = {}) const;
    bool can_restore_checkpoint(const EngineCheckpoint & ckpt) const;
    bool restore_checkpoint(const EngineCheckpoint & ckpt);

    bool eval_tokens(const std::vector<int32_t> & tokens, std::vector<float> & out_logits);
    // Evaluate a short verification batch (n_tokens = 2..8) and return GPU argmax for EVERY position (20 bytes D2H!)
    bool eval_tokens_batch_argmax(const int32_t * tokens, int32_t n_tokens, std::vector<int32_t> & out_argmaxes);
    // Zero-replay speculative commit: rolls back n_past and all 48 ShortConv states in O(1) (~0.03 ms, 0 FLOPs!)
    bool commit_speculative(int32_t n_accepted, int32_t n_batch);
    // Evaluate raw pre-encoded embeddings [n_tokens * n_embd] (e.g., mmproj ViT image tokens; skips tok_embd & tok_norm!)
    bool eval_embeddings(const float * embd, int32_t n_tokens, std::vector<float> * out_logits = nullptr);
    bool eval_token_greedy(int32_t token, int32_t & out_next_token);
    void print_profile_and_reset();
    void print_cache_stats() const;

    int32_t n_past() const { return n_past_; }
    const InklingModel & model() const { return model_; }
    const EngineConfig & config() const { return cfg_; }
    ggml_backend_t backend() const { return backend_main_; }

    static double get_peak_rss_mib();
    static double get_curr_rss_mib();

private:
    EngineConfig cfg_;
    InklingModel model_;

    ggml_backend_t backend_main_ = nullptr;
    ggml_backend_t backend_cpu_  = nullptr;
    ggml_gallocr_t alloc_decode_  = nullptr;
    ggml_gallocr_t alloc_prefill_ = nullptr;

    // Persistent KV caches (48 virtual layers) + Short-Conv recurrent states (48 virtual layers)
    ggml_context * state_ctx_ = nullptr;
    ggml_backend_buffer_t state_buf_ = nullptr;

    int32_t n_kv_swa_  = 0;
    int32_t n_kv_full_ = 0;
    int32_t n_past_    = 0;

    std::vector<ggml_tensor *> k_cache_;
    std::vector<ggml_tensor *> v_cache_;
    std::vector<ggml_tensor *> sconv_state_;
    std::vector<ggml_tensor *> spec_sconv_hist_; // [n_conv-1 + 8, n_sconv_channels] per layer for 0-replay spec rollback!
    static constexpr int32_t MAX_SPEC_BATCH = 8;
    ggml_tensor * zero_sinks_t_ = nullptr; // persistent [n_head] zero tensor (eliminates 48x fill_kernel/tok!)
    ggml_tensor * unit_scale_t_ = nullptr; // persistent [1] F32 = 1.0f scalar for NVFP4 ggml_mul_mat_id_ext!

    // Reusable host staging buffers
    std::vector<int32_t>     host_pos_;
    std::vector<int64_t>     host_k_idx_f_;
    std::vector<int64_t>     host_k_idx_s_;
    std::vector<ggml_fp16_t> host_mask_f_;
    std::vector<ggml_fp16_t> host_mask_s_;
    std::vector<int32_t>     host_rel_f_;
    std::vector<int32_t>     host_rel_s_;
    std::vector<int32_t>     host_swa_cell_pos_;

    // Phase 0: Full-graph mode
    struct CachedGraph {
        int32_t n_tokens = 0;
        int32_t n_kv_full_view = 0;
        int32_t n_kv_swa_view  = 0;
        int32_t k_edge = 0;
        int32_t k_core = 0;
        bool    use_ced_dyn = false;
        bool    use_llkv    = false;
        bool    is_embd_in  = false;
        bool    all_argmax  = false;

        ggml_context * ctx = nullptr;
        ggml_cgraph  * gf  = nullptr;

        ggml_tensor * inp_tokens   = nullptr;
        ggml_tensor * inp_embd     = nullptr;
        ggml_tensor * inp_pos      = nullptr;
        ggml_tensor * inp_k_idx_f  = nullptr;
        ggml_tensor * inp_k_idx_s  = nullptr;
        ggml_tensor * inp_mask_f   = nullptr;
        ggml_tensor * inp_mask_s   = nullptr;
        ggml_tensor * inp_rel_f    = nullptr;
        ggml_tensor * inp_rel_s    = nullptr;
        ggml_tensor * inp_qsa_pool_idxs = nullptr;
        ggml_tensor * inp_qsa_pool_mask = nullptr;
        ggml_tensor * inp_qsa_tail_idxs = nullptr;
        ggml_tensor * out_logits   = nullptr;
        ggml_tensor * out_argmax   = nullptr;

        void free_graph() {
            if (ctx) {
                ggml_free(ctx);
                ctx = nullptr;
                gf  = nullptr;
            }
            n_tokens = 0;
        }
    };

    CachedGraph decode_graph_;
    CachedGraph prefill_graph_;
    ggml_cgraph * decode_allocated_gf_  = nullptr;
    ggml_cgraph * prefill_allocated_gf_ = nullptr;

    // Phase 1: Layer-by-Layer 3-Tier Streaming + Universal Evolved Fused MoE (CUDA + CPU SIMD + Vulkan/Metal)
    bool streaming_mode_ = false;
    bool using_cuda_ops_ = false;
    ThreeTierExpertCache expert_cache_;
    CpuFusedMoE cpu_moe_;
#ifdef USUZUMI_USE_CUDA
    CudaRouterScratch cuda_scratch_;
    void  * cuda_stream_          = nullptr;
    bool    cuda_stream_owned_    = false;
    void  * super_cuda_graph_     = nullptr; // 1-launch Super CUDA Graph capturing ALL 48L Attn + Fused CED-MoE + LM-Head!
    int32_t super_graph_warmup_   = 0;
    float * d_hybrid_buf_         = nullptr; // [n_embd] 9 KiB device merge buffer for hybrid GPU+CPU miss execution
    std::vector<float> h_hybrid_in_;
    std::vector<float> h_hybrid_out_;
#endif

    // Persistent activation slots on GPU for layer-by-layer execution (up to max_batch tokens)
    ggml_context * act_ctx_ = nullptr;
    ggml_backend_buffer_t act_buf_ = nullptr;
    ggml_tensor * act_cur_      = nullptr; // [n_embd, max_batch]
    ggml_tensor * act_prelude_  = nullptr; // [n_embd, max_batch]
    ggml_tensor * act_ffn_inp_  = nullptr; // [n_embd, max_batch]
    ggml_tensor * act_moe_in_   = nullptr; // [n_embd, max_batch]
    ggml_tensor * act_moe_sum_  = nullptr; // [n_embd, max_batch] GPU prefill chunked MMQ MoE accumulator
    ggml_tensor * act_tau_      = nullptr; // [1, 1, max_batch]
    ggml_tensor * act_bank_out_ = nullptr; // [n_embd, max_batch]
    std::vector<ggml_tensor *> act_blocks_;      // up to 16 residual blocks (used in prefill)
    std::vector<ggml_tensor *> act_pre_blocks_;  // snapshot of prelude blocks (up to 4)
    std::vector<ggml_tensor *> act_bank_;        // previous pass core blocks (up to 4)
    // Pre-RMSNormed contiguous decode stacks: eliminates 164 rms_norm + 91 concat kernels/token!
    ggml_tensor * act_block_stack_ = nullptr;    // [n_embd, 12, 1]
    ggml_tensor * act_bank_stack_  = nullptr;    // [n_embd, 6, 1]
    ggml_tensor * act_qkv_in_      = nullptr;    // [n_embd, 3]
    ggml_tensor * act_qkv_tmp_     = nullptr;    // [n_embd, 3]
    ggml_tensor * act_msg_buf_     = nullptr;    // [n_embd, 4]
    ggml_tensor * act_ctrl_gate_   = nullptr;    // [256]
    ggml_tensor * act_qsa_feat_    = nullptr;    // [n_embd] pre-norm inputs[0] captured from fused F16 loop_ctrl for QSA!

    struct DecLayerCtrlMeta {
        bool    use_cuda_ctrl    = false;
        bool    use_cuda_swa_pre = false;
        bool    use_cuda_ffn_mix = false;
        bool    is_pass_boundary = false;
        bool    save_prelude     = false;
        int32_t pass             = 0;
        int32_t n_blocks_in      = 0;
        int32_t n_blocks_ffn     = 0;
        int32_t n_bank_in        = 0;
        int32_t n_pre_blocks     = 0;
    };
    std::vector<DecLayerCtrlMeta> dec_layer_meta_;

    // Reusable per-layer-step allocator for prefill streaming mode
    ggml_gallocr_t alloc_layer_ = nullptr;

    // Pre-built, zero-rebuild reusable 50 micro-graphs for Decode (n_tokens == 1) in Phase 1 layered mode!
    struct MicroGraph {
        ggml_context * ctx = nullptr;
        ggml_cgraph  * gf  = nullptr;
        ggml_gallocr_t alloc = nullptr;
        ggml_tensor  * out_logits = nullptr;
        ggml_tensor  * out_argmax = nullptr;
        void free_mg() {
            if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
            if (ctx)   { ggml_free(ctx); ctx = nullptr; gf = nullptr; }
            out_logits = out_argmax = nullptr;
        }
    };
    int32_t dec_layered_kv_f_ = 0;
    int32_t dec_layered_kv_s_ = 0;
    int32_t dec_post_n_blocks_ = 0;
    bool    dec_post_cuda_fused_ = false;
    bool    supports_flash_attn_ = true;
    int32_t dec_mask_synced_pos_ = -1; // Last qpos synced into dev_mask_f_/dev_rel_f_/dev_qsa_pool_mask_ for O(1) incremental H2D!
    ggml_context * dec_inp_ctx_ = nullptr;
    ggml_backend_buffer_t dec_inp_buf_ = nullptr;
    ggml_tensor * dev_inp_tok_   = nullptr;
    ggml_tensor * dev_inp_pos_   = nullptr;
    ggml_tensor * dev_k_idx_f_   = nullptr;
    ggml_tensor * dev_k_idx_s_   = nullptr;
    ggml_tensor * dev_mask_f_    = nullptr;
    ggml_tensor * dev_mask_s_    = nullptr;
    ggml_tensor * dev_rel_f_     = nullptr;
    ggml_tensor * dev_rel_s_     = nullptr;
    ggml_tensor * dev_qsa_pool_idxs_ = nullptr;
    ggml_tensor * dev_qsa_pool_mask_ = nullptr;
    ggml_tensor * dev_qsa_tail_idxs_ = nullptr;
    ggml_tensor * dev_moe_ids_       = nullptr; // [k_decode, 1] I32 for prebuilt GPU Tier-1 MoE micrographs
    ggml_tensor * dev_moe_wts_       = nullptr; // [1, k_decode, 1] F32
    MicroGraph dec_pre_mg_;
    MicroGraph dec_post_mg_;
    std::vector<MicroGraph> dec_attn_mgs_; // [48]
    std::vector<MicroGraph> dec_moe_mgs_;  // [48] prebuilt zero-copy GPU Tier-1 MoE decode micrographs (Vulkan/Metal/non-CUDA GPU!)

    // One-time host cache of constant MoE router weights [n_phys] (12 MiB total -> eliminates 24 MiB/tok & 288 D2H copies!)
    std::vector<std::vector<uint8_t>> host_router_w_;
    std::vector<std::vector<float>>   host_router_b_;
    std::vector<uint8_t>              pf_host_gu_tmp_;
    std::vector<uint8_t>              pf_host_dn_tmp_;
    int32_t                           host_moe_ids_[8] = {};
    float                             host_moe_wts_[8] = {};

    bool rebuild_layered_decode_graphs(int32_t n_kv_f_view, int32_t n_kv_s_view);
    void free_layered_decode_graphs();

    // Optional Coda-preserving 24/48L or 36/48L LLKV+QSA v3 sidecar (`LLK1` binary)
    struct LlkvTarget {
        int32_t src_slot = -1;
        ggml_tensor * wk   = nullptr;
        ggml_tensor * bk   = nullptr;
        ggml_tensor * wv   = nullptr;
        ggml_tensor * bv   = nullptr;
        ggml_tensor * wqsa = nullptr;
        ggml_tensor * bqsa = nullptr;
    };
    int32_t llkv_mode_   = 0; // 0 = off, 24 = 24/48L (1 core pass), 36 = 36/48L (2 core passes)
    int32_t llkv_hidden_ = 0;
    ggml_context * llkv_ctx_ = nullptr;
    ggml_backend_buffer_t llkv_buf_ = nullptr;
    ggml_tensor * llkv_fc1_w_ = nullptr;
    ggml_tensor * llkv_fc1_b_ = nullptr;
    ggml_tensor * llkv_fc2_w_ = nullptr;
    ggml_tensor * llkv_fc2_b_ = nullptr;
    std::map<int32_t, LlkvTarget> llkv_targets_;
    bool load_llkv(const std::string & path);

    // Optional QSA v3 block-sparse indexer (`QSAW` v1 binary, 8 global layers, kpool=4, d=128)
    struct QsaLayer {
        ggml_tensor * wq            = nullptr; // F16 [n_embd, 512]
        ggml_tensor * wk            = nullptr; // F16 [n_embd, 128]
        ggml_tensor * q_norm        = nullptr; // F32 [128]
        ggml_tensor * k_norm        = nullptr; // F32 [128]
        ggml_tensor * w_head_scaled = nullptr; // F32 [4]
    };
    ggml_context * qsa_ctx_ = nullptr;
    ggml_backend_buffer_t qsa_buf_ = nullptr;
    ggml_context * qsa_k_ctx_ = nullptr;
    ggml_backend_buffer_t qsa_k_buf_ = nullptr;
    std::map<int32_t, QsaLayer> qsa_layers_;      // keyed by virtual slot `il`
    std::map<int32_t, ggml_tensor *> qsa_k_cache_;  // F16 [128, n_kv_full_] keyed by `il`
    std::map<int32_t, ggml_tensor *> qsa_pk_cache_; // F16 [128, n_kv_full_/4] pre-pooled & RMSNormed block keys!
    int32_t qsa_pooled_blocks_ = 0;                 // number of completed 4-tok blocks cached in qsa_pk_cache_
    bool load_qsa(const std::string & path);
    void update_qsa_pooled_blocks(int32_t start_block, int32_t end_block);
    void fill_qsa_host_inputs(int32_t n_tokens, int32_t n_kv_f_view,
                              std::vector<int32_t> * pool_idxs,
                              std::vector<ggml_fp16_t> & pool_mask,
                              std::vector<int32_t> & tail_idxs) const;
    ggml_tensor * build_qsa_mask(ggml_context * ctx, ggml_cgraph * gf, int il, int32_t n_tokens, int32_t n_kv_f_view,
                                 ggml_tensor * qsa_feat, ggml_tensor * k_idx_f, ggml_tensor * base_mask_f,
                                 ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                                 bool use_prepooled = false) const;
    struct QsaCompactAttn {
        ggml_tensor * K_fa   = nullptr; // [head_dim, M, n_head_kv, 1] F16
        ggml_tensor * V_fa   = nullptr; // [head_dim, M, n_head_kv, 1] F16
        ggml_tensor * mask_c = nullptr; // [M, 1] F16
        ggml_tensor * rel_c  = nullptr; // [M, 1] I32
    };
    bool build_qsa_compact_attn(ggml_context * ctx, ggml_cgraph * gf, int il, int32_t n_kv_f_view,
                                int64_t head_dim, int64_t n_head_kv,
                                ggml_tensor * qsa_feat, ggml_tensor * k_idx_f,
                                ggml_tensor * base_mask_f, ggml_tensor * base_rel_f,
                                ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                                QsaCompactAttn & out) const;

    // Native GPU chunked staging buffers for streaming MMQ/DP4A tiled GEMM Prefill (CUDA/Vulkan/Metal)
    // and native non-CUDA GPU (Vulkan/Metal iGPU) Decode without CPU bounce!
    static constexpr int32_t PF_CHUNK_E = 32;
    ggml_backend_buffer_t gpu_stage_gu_buf_ = nullptr;
    ggml_backend_buffer_t gpu_stage_dn_buf_ = nullptr;
    size_t gpu_stage_gu_cap_ = 0;
    size_t gpu_stage_dn_cap_ = 0;
    bool ensure_gpu_stage_buffers(int32_t n_exps_needed);

    // Per-virtual-layer last-token expert IDs (used for zero-cost 1-layer-ahead NVMe prefetch!)
    std::vector<std::vector<int32_t>> last_expert_ids_; // [48][k]

    bool alloc_kv_and_conv_states();
    bool alloc_layer_activations();
    bool build_graph(CachedGraph & cg, int32_t n_tokens, int32_t n_kv_f_view, int32_t n_kv_s_view,
                     int32_t k_edge, int32_t k_core, bool use_ced_dyn, bool use_llkv,
                     bool is_embd_in = false, bool all_argmax = false);
    bool eval_chunk(const int32_t * tokens, const float * embd, int32_t n_tokens, std::vector<float> * out_logits,
                    int32_t * out_argmax = nullptr, bool allow_llkv = false, bool all_argmax = false);
    bool eval_chunk_layered(const int32_t * tokens, const float * embd, int32_t n_tokens, std::vector<float> * out_logits,
                            int32_t * out_argmax = nullptr, bool allow_llkv = false, bool all_argmax = false);

    double prof_prep_us_ = 0.0;
    double prof_h2d_us_  = 0.0;
    double prof_gpu_us_  = 0.0;
    double prof_moe_us_  = 0.0;
    double prof_d2h_us_  = 0.0;
    int32_t prof_steps_  = 0;
    int32_t prof_nodes_  = 0;
};

} // namespace usuzumi
