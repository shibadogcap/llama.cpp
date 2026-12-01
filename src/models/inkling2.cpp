#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    ggml_tensor * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states))); // [n_queries, n_embd, n_tokens]
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

// QSA block-sparse indexer graph inputs for Inkling-2-Mini (kpool=4, NoPE, Global 8 layers)
class llama_model_inkling2::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_kv_cache_context * mctx_idx, int32_t qsa_sink, int32_t qsa_local) :
        mctx_idx(mctx_idx), qsa_sink(qsa_sink), qsa_local(qsa_local) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!pool_idxs->buffer || !pool_mask->buffer || !tail_idxs->buffer) {
            return;
        }
        mctx_idx->set_input_kpool(pool_idxs, nullptr, pool_mask, tail_idxs, ubatch, 4, qsa_sink, qsa_local);
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * hm = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);
        mctx_idx = hm->get_idx();
        if (!mctx_idx) {
            return false;
        }
        bool ok = true;
        ok &= pool_idxs->ne[1] == n_pool(mctx_idx, params.cparams.n_seq_max);
        ok &= tail_idxs->ne[1] == params.ubatch.n_tokens;
        return ok;
    }

    static int64_t n_pool(const llama_kv_cache_context * mctx, uint32_t n_seq_max) {
        return mctx->get_n_kv() / 4 + n_seq_max;
    }

    ggml_tensor * pool_idxs = nullptr; // I32 [4, n_pool]
    ggml_tensor * pool_pos  = nullptr; // I32 [n_pool*n_pos_per_embd]
    ggml_tensor * pool_mask = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs = nullptr; // I32 [4, n_tokens]

    const llama_kv_cache_context * mctx_idx;
    int32_t qsa_sink;
    int32_t qsa_local;
};

llama_model_inkling2::llm_graph_input_qsa * llama_model_inkling2::graph::build_inp_qsa(int32_t qsa_sink, int32_t qsa_local) {
    const auto * mctx_idx = inp->mctx->get_idx();
    const ggml_tensor * base_mask = inp->get_attn()->self_attn_mask.raw;
    if (!mctx_idx || !base_mask || base_mask->ne[3] != 1) {
        return nullptr;
    }
    const int64_t np = llm_graph_input_qsa::n_pool(mctx_idx, cparams.n_seq_max);
    auto qin = std::make_unique<llm_graph_input_qsa>(mctx_idx, qsa_sink, qsa_local);
    qin->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 4, np);
    qin->pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, np * hparams.n_pos_per_embd());
    qin->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, np, n_tokens);
    qin->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 4, n_tokens);
    ggml_set_input(qin->pool_idxs);
    ggml_set_input(qin->pool_pos);
    ggml_set_input(qin->pool_mask);
    ggml_set_input(qin->tail_idxs);
    return (llm_graph_input_qsa *) res->add_input(std::move(qin));
}

ggml_tensor * llama_model_inkling2::graph::build_qsa_mask(
        ggml_tensor * feat, const qsa_layer & qsa_l, llm_graph_input_qsa * inp_qsa, int32_t qsa_budget, int il) {
    if (!inp_qsa || !inp_qsa->mctx_idx) {
        return nullptr;
    }
    const auto * mctx_idx = inp_qsa->mctx_idx;
    const int64_t n_kv = mctx_idx->get_n_kv();

    // Always project and store raw indexer keys (d=128) into the Global-only indexer cache
    ggml_tensor * k_raw = ggml_mul_mat(ctx0, qsa_l.wk, feat); // [128, n_tokens]
    ggml_tensor * k_3d  = ggml_reshape_3d(ctx0, k_raw, 128, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_3d, inp->get_attn()->get_k_idxs(), il));

    // Only sparsify once cached context exceeds the QSA budget
    if (n_kv <= qsa_budget) {
        return nullptr;
    }

    const int64_t n_pool = inp_qsa->pool_idxs->ne[1];
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il); // [128, 1, n_kv, 1]
    ggml_tensor * k_2d  = ggml_view_2d(ctx0, k_all, 128, n_kv, k_all->nb[2], 0);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_2d, ggml_reshape_1d(ctx0, inp_qsa->pool_idxs, 4 * n_pool));
    rows = ggml_reshape_3d(ctx0, rows, 128, 4, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t m = 0; m < 4; ++m) {
        ggml_tensor * sl = ggml_view_2d(ctx0, rows, 128, n_pool, rows->nb[2], m * rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, sl) : ggml_cont(ctx0, sl);
    }
    pooled = ggml_scale(ctx0, pooled, 0.25f);
    pooled = ggml_mul(ctx0, ggml_rms_norm(ctx0, pooled, 1e-6f), qsa_l.k_norm);
    pooled = ggml_reshape_3d(ctx0, pooled, 128, 1, n_pool);
    cb(pooled, "qsa_pool_k", il);

    ggml_tensor * iq = ggml_mul_mat(ctx0, qsa_l.wq, feat); // [512, n_tokens]
    iq = ggml_reshape_3d(ctx0, iq, 128, 4, n_tokens);
    iq = ggml_mul(ctx0, ggml_rms_norm(ctx0, iq, 1e-6f), qsa_l.q_norm);
    cb(iq, "qsa_q", il);

    ggml_tensor * w_rep = ggml_repeat(ctx0, qsa_l.w_head_scaled, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 4, n_tokens));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, w_rep, inp_qsa->pool_mask); // [n_pool, n_tokens]
    cb(score, "qsa_score", il);

    const int64_t n_top_pool = std::max<int64_t>(1, std::min<int64_t>(n_pool, qsa_budget / 4 - 1));
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens]
    cb(top_k, "qsa_top_k", il);

    ggml_tensor * base_mask = inp->get_attn()->self_attn_mask.raw; // [n_kv, n_tokens_pad, 1, 1]
    const int64_t n_tokens_pad = base_mask->ne[1];
    // View only the active `n_tokens` rows so top_k / score / tail_idxs (ne[1] == n_tokens) never read OOB!
    ggml_tensor * mask_2d = ggml_view_2d(ctx0, base_mask, base_mask->ne[0], n_tokens, base_mask->nb[1], 0);

    ggml_tensor * sel = nullptr;
    if (cparams.fused_top_k_mask) {
        sel = ggml_top_k_mask(ctx0, mask_2d, top_k, score, inp_qsa->pool_idxs, inp_qsa->tail_idxs);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
    } else {
        ggml_tensor * cells = ggml_get_rows(ctx0, inp_qsa->pool_idxs,
                ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_k), n_top_pool * n_tokens));
        cells = ggml_reshape_2d(ctx0, cells, 4 * n_top_pool, n_tokens);
        cells = ggml_concat(ctx0, cells, inp_qsa->tail_idxs, 0);
        sel   = build_top_k_mask(mask_2d, cells, il);
    }
    if (n_tokens_pad > n_tokens) {
        sel = ggml_pad(ctx0, sel, 0, n_tokens_pad - n_tokens, 0, 0);
    }
    cb(sel, "qsa_sel", il);
    return ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1], 1, 1);
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop,
        int32_t semi_shared_k, bool is_core_pass0, bool is_core_later,
        ggml_tensor ** pass0_pinned,
        ggml_tensor * prev_pred_biased,
        const prerouter_step * next_pr_step,
        ggml_tensor ** out_next_pred_biased,
        int32_t k_override,
        const qsa_layer * qsa_l,
        llm_graph_input_qsa * inp_qsa,
        int32_t qsa_budget,
        ggml_tensor ** out_k_cur,
        ggml_tensor ** out_v_cur) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, messages, 1, n_embd, n_tokens, messages->nb[1], messages->nb[2], ctrl*messages->nb[0])), n_embd, n_tokens);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[0])), n_embd, n_tokens);
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    // Save pre-norm Q input feature for optional QSA block-sparse indexer (matches Strata/QSAW v3)
    ggml_tensor * qsa_feat = (!is_swa && qsa_l != nullptr) ? inputs[0] : nullptr;

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);
        ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        if (out_k_cur) { *out_k_cur = Kcur; }
        if (out_v_cur) { *out_v_cur = Vcur; }

        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

        ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        ggml_tensor * qsa_mask = (qsa_feat != nullptr && inp_qsa != nullptr)
            ? build_qsa_mask(qsa_feat, *qsa_l, inp_qsa, qsa_budget, il)
            : nullptr;
        const int64_t qsa_n_kv_max = qsa_mask != nullptr ? qsa_budget : 0;

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il,
                qsa_mask, qsa_n_kv_max);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * router_logits_in    = nullptr;
    ggml_tensor * selected_experts_in = nullptr;
    const int64_t k_used = k_override > 0 ? k_override : hparams.n_expert_used(il);
    const bool need_custom_sel = (prev_pred_biased != nullptr) || (next_pr_step != nullptr) ||
                                 (semi_shared_k > 0 && (is_core_pass0 || is_core_later));

    if (need_custom_sel) {
        const int64_t n_exp  = hparams.n_expert;

        ggml_tensor * sel_scores = prev_pred_biased;
        if (sel_scores == nullptr) {
            router_logits_in = build_lora_mm(layer.ffn_gate_inp, cur); // [n_expert, n_tokens]
            ggml_tensor * p  = ggml_sigmoid(ctx0, router_logits_in);
            sel_scores = layer.ffn_exp_probs_b ? ggml_add(ctx0, p, layer.ffn_exp_probs_b) : p;
        }

        if (is_core_later && semi_shared_k > 0 && pass0_pinned != nullptr && *pass0_pinned != nullptr) {
            const int64_t pin_k = std::min<int64_t>(semi_shared_k, k_used);
            const int64_t rem_k = k_used - pin_k;
            ggml_tensor * pinned = *pass0_pinned; // [pin_k, n_tokens] I32
            if (rem_k > 0) {
                ggml_tensor * masked_3d = ggml_reshape_3d(ctx0, ggml_dup(ctx0, sel_scores), 1, n_exp, n_tokens);
                ggml_tensor * neg_inf   = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, pin_k, n_tokens), -INFINITY);
                ggml_tensor * masked    = ggml_reshape_2d(ctx0, ggml_set_rows(ctx0, masked_3d, neg_inf, pinned), n_exp, n_tokens);
                ggml_tensor * extra     = ggml_argsort_top_k(ctx0, masked, rem_k); // [rem_k, n_tokens] I32
                selected_experts_in     = ggml_concat(ctx0, pinned, extra, 0);     // [k_used, n_tokens] I32
            } else {
                selected_experts_in = pinned;
            }
        } else {
            selected_experts_in = ggml_argsort_top_k(ctx0, sel_scores, k_used); // [k_used, n_tokens] I32
        }

        if (is_core_pass0 && semi_shared_k > 0 && pass0_pinned != nullptr) {
            const int64_t pin_k = std::min<int64_t>(semi_shared_k, k_used);
            *pass0_pinned = ggml_cont(ctx0, ggml_view_2d(ctx0, selected_experts_in, pin_k, n_tokens, selected_experts_in->nb[1], 0));
        }

        if (next_pr_step != nullptr && out_next_pred_biased != nullptr) {
            // Compute 1-step lookahead prerouter scores for virtual step v+1 using standard GGML ops (Vulkan/CUDA/CPU compatible)
            ggml_tensor * h_norm = ggml_rms_norm(ctx0, cur, 1e-6f); // [n_embd, n_tokens]
            const int64_t oh_k   = std::min<int64_t>(3, k_used);
            ggml_tensor * oh_ids = oh_k == k_used ? selected_experts_in :
                ggml_cont(ctx0, ggml_view_2d(ctx0, selected_experts_in, oh_k, n_tokens, selected_experts_in->nb[1], 0));
            ggml_tensor * zeros  = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_exp, n_tokens), 0.0f);
            ggml_tensor * ones   = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, oh_k, n_tokens), 1.0f);
            ggml_tensor * onehot = ggml_reshape_2d(ctx0, ggml_set_rows(ctx0, zeros, ones, oh_ids), n_exp, n_tokens);

            ggml_tensor * pr_in = ggml_concat(ctx0, h_norm, onehot, 0); // [n_embd + n_exp, n_tokens]
            ggml_tensor * h1    = ggml_add(ctx0, ggml_mul_mat(ctx0, next_pr_step->fc1_w, pr_in), next_pr_step->fc1_b);
            h1                  = ggml_gelu_erf(ctx0, h1);
            ggml_tensor * delta = ggml_add(ctx0, ggml_mul_mat(ctx0, next_pr_step->fc2_w, h1), next_pr_step->fc2_b);
            ggml_tensor * sc    = ggml_add(ctx0, ggml_mul_mat(ctx0, next_pr_step->shortcut_w, h_norm), next_pr_step->shortcut_b);
            ggml_tensor * pred  = ggml_add(ctx0, sc, delta);
            *out_next_pred_biased = ggml_add(ctx0, ggml_sigmoid(ctx0, pred), next_pr_step->score_bias);
        }
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            k_used,
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            router_logits_in,
            layer.ffn_gate_up_exps,
            selected_experts_in);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::store_kv_only(
        ggml_tensor * k_cur, ggml_tensor * v_cur, int il,
        ggml_tensor * qsa_k_raw, llm_graph_input_qsa * inp_qsa) {
    const bool is_swa = hparams.is_swa(il);
    auto * inp_attn = inp->get_attn();

    auto * k_rot = is_swa ? inp_attn->self_k_rot_swa[il] : inp_attn->self_k_rot[il];
    auto * v_rot = is_swa ? inp_attn->self_v_rot_swa[il] : inp_attn->self_v_rot[il];
    if (k_rot && k_cur) {
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
    }
    if (v_rot && v_cur) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
    }

    const auto * mctx_iswa = inp_attn->mctx;
    const auto * mctx_cur  = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }
    if (v_cur) {
        const auto & v_idxs = is_swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }
    if (qsa_k_raw != nullptr && inp_qsa != nullptr && inp_qsa->mctx_idx != nullptr) {
        ggml_tensor * k_3d = ggml_reshape_3d(ctx0, qsa_k_raw, 128, 1, n_tokens);
        ggml_build_forward_expand(gf, inp_qsa->mctx_idx->cpy_k(ctx0, k_3d, inp_attn->get_k_idxs(), il));
    }
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
