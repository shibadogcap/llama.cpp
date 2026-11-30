#include "models.h"
#include "../llama-impl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // Optional runtime overrides for ultra-low-RAM looped MoE acceleration
    if (const char * env_k = std::getenv("INKLING_MOE_TOPK")) {
        const int32_t k = std::atoi(env_k);
        if (k > 0 && k <= (int32_t) hparams.n_expert) {
            moe_topk_override = k;
            hparams.n_expert_used_arr.fill(k);
            LLAMA_LOG_INFO("inkling2_loop: overriding n_expert_used -> %d (INKLING_MOE_TOPK)\n", k);
        }
    }
    if (const char * env_kp = std::getenv("INKLING_MOE_TOPK_PREFILL")) {
        const int32_t kp = std::atoi(env_kp);
        if (kp > 0 && kp <= (int32_t) hparams.n_expert) {
            moe_topk_prefill = kp;
            if (kp > (int32_t) hparams.n_expert_used_max()) {
                hparams.n_expert_used_arr.fill(kp);
            }
            LLAMA_LOG_INFO("inkling2_loop: prefill (n_tokens>1) n_expert_used -> %d (INKLING_MOE_TOPK_PREFILL)\n", kp);
        }
    }
    if (const char * env_kc = std::getenv("INKLING_MOE_TOPK_CORE")) {
        const int32_t kc = std::atoi(env_kc);
        if (kc > 0 && kc <= (int32_t) hparams.n_expert) {
            moe_topk_core = kc;
            LLAMA_LOG_INFO("inkling2_loop: prefill core sandwich n_expert_used -> %d (INKLING_MOE_TOPK_CORE)\n", kc);
        }
    }
    if (const char * env_ss = std::getenv("INKLING_LOOP_SEMI_SHARED")) {
        const int32_t ss = std::atoi(env_ss);
        if (ss > 0) {
            loop_semi_shared = ss;
            LLAMA_LOG_INFO("inkling2_loop: enabling semi-shared core loop pin_k=%d (INKLING_LOOP_SEMI_SHARED)\n", ss);
        }
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    const int32_t max_k_override = std::max(moe_topk_override, moe_topk_prefill);
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = max_k_override > 0 ? max_k_override : hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader & ml) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }

    // Optional: load 47-step 1-step lookahead Prerouter GGUF sidecar
    const char * pr_path = std::getenv("INKLING_PREROUTER_PATH");
    if (pr_path && pr_path[0] != '\0') {
        ggml_context * host_ctx = nullptr;
        struct gguf_init_params gparams = {
            /*.no_alloc =*/ ml.no_alloc,
            /*.ctx      =*/ &host_ctx,
        };
        gguf_context * gctx = gguf_init_from_file(pr_path, gparams);
        if (!gctx || !host_ctx) {
            throw std::runtime_error(format("inkling2_loop: failed to load prerouter GGUF from '%s'", pr_path));
        }

        const int n_steps = (int) hparams.n_layer() - 1;
        const size_t n_tensors = (size_t) n_steps * 7;
        ggml_init_params cparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        prerouter_ctx.reset(ggml_init(cparams));
        prerouter_steps.resize(n_steps);

        auto req_tensor = [&](const std::string & name) -> ggml_tensor * {
            ggml_tensor * src = ggml_get_tensor(host_ctx, name.c_str());
            if (!src) {
                gguf_free(gctx);
                ggml_free(host_ctx);
                throw std::runtime_error(format("inkling2_loop: prerouter GGUF missing tensor '%s'", name.c_str()));
            }
            ggml_tensor * dst = ggml_dup_tensor(prerouter_ctx.get(), src);
            ggml_set_name(dst, name.c_str());
            return dst;
        };

        for (int s = 0; s < n_steps; ++s) {
            auto & st = prerouter_steps[s];
            st.fc1_w      = req_tensor(format("heads.%d.fc1.weight", s));
            st.fc1_b      = req_tensor(format("heads.%d.fc1.bias", s));
            st.fc2_w      = req_tensor(format("heads.%d.fc2.weight", s));
            st.fc2_b      = req_tensor(format("heads.%d.fc2.bias", s));
            st.shortcut_w = req_tensor(format("heads.%d.shortcut.weight", s));
            st.shortcut_b = req_tensor(format("heads.%d.shortcut.bias", s));
            st.score_bias = req_tensor(format("heads.%d.score_bias", s));
        }

        if (!ml.no_alloc) {
            ggml_backend_buffer_type_t buft = select_buft(0);
            prerouter_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(prerouter_ctx.get(), buft));
            if (!prerouter_buf) {
                gguf_free(gctx);
                ggml_free(host_ctx);
                throw std::runtime_error("inkling2_loop: failed to allocate prerouter backend buffer");
            }
            for (ggml_tensor * dst = ggml_get_first_tensor(prerouter_ctx.get()); dst != nullptr; dst = ggml_get_next_tensor(prerouter_ctx.get(), dst)) {
                ggml_tensor * src = ggml_get_tensor(host_ctx, dst->name);
                ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
            }
            LLAMA_LOG_INFO("inkling2_loop: loaded %d-step prerouter (%.1f MiB) on %s from %s\n",
                    n_steps,
                    ggml_backend_buffer_get_size(prerouter_buf.get()) / (1024.0 * 1024.0),
                    ggml_backend_buffer_name(prerouter_buf.get()),
                    pr_path);
        }

        gguf_free(gctx);
        ggml_free(host_ctx);
    }

    // Optional: load QSA Indexer v3 (`QSAW` v1 binary, e.g. inkling2-qsa-indexer-v3.bin, 22.5 MiB)
    const char * qsa_path = std::getenv("INKLING_QSA_INDEXER_PATH");
    if (qsa_path && qsa_path[0] != '\0') {
        if (const char * eb = std::getenv("INKLING_QSA_BUDGET")) {
            const int32_t v = std::atoi(eb);
            if (v >= 256) { qsa_budget = v; }
        }
        if (const char * el = std::getenv("INKLING_QSA_LOCAL")) {
            const int32_t v = std::atoi(el);
            if (v >= 16) { qsa_local = v; }
        }
        if (const char * es = std::getenv("INKLING_QSA_SINK")) {
            const int32_t v = std::atoi(es);
            if (v >= 4) { qsa_sink = v; }
        }

        FILE * f = std::fopen(qsa_path, "rb");
        if (!f) {
            throw std::runtime_error(format("inkling2_loop: failed to open QSA indexer '%s'", qsa_path));
        }
        int32_t hdr_i[7] = {};
        float rope_theta = 0.0f;
        if (std::fread(hdr_i, sizeof(int32_t), 7, f) != 7 || std::fread(&rope_theta, sizeof(float), 1, f) != 1) {
            std::fclose(f);
            throw std::runtime_error("inkling2_loop: failed reading QSAW header");
        }
        const int32_t magic  = hdr_i[0];
        const int32_t ver    = hdr_i[1];
        const int32_t n_full = hdr_i[2];
        const int32_t n_embd = hdr_i[3];
        const int32_t h_idx  = hdr_i[4];
        const int32_t d_idx  = hdr_i[5];
        const int32_t blk_sz = hdr_i[6];
        if (magic != 0x51534157 || ver != 1 || n_embd != (int32_t) hparams.n_embd || h_idx != 4 || d_idx != 128 || blk_sz != 4) {
            std::fclose(f);
            throw std::runtime_error(format("inkling2_loop: unsupported QSAW header magic=0x%x v=%d n_embd=%d h=%d d=%d blk=%d",
                    magic, ver, n_embd, h_idx, d_idx, blk_sz));
        }
        std::vector<int32_t> full_vls(n_full);
        if (std::fread(full_vls.data(), sizeof(int32_t), (size_t) n_full, f) != (size_t) n_full) {
            std::fclose(f);
            throw std::runtime_error("inkling2_loop: failed reading QSAW virtual layer list");
        }

        const size_t n_tensors = (size_t) n_full * 5;
        ggml_init_params cparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        qsa_ctx.reset(ggml_init(cparams));
        qsa_layers.clear();
        for (int i = 0; i < n_full; ++i) {
            const int vl = full_vls[i];
            auto & ql = qsa_layers[vl];
            ql.wq            = ggml_new_tensor_2d(qsa_ctx.get(), GGML_TYPE_F16, n_embd, h_idx * d_idx);
            ql.wk            = ggml_new_tensor_2d(qsa_ctx.get(), GGML_TYPE_F16, n_embd, d_idx);
            ql.q_norm        = ggml_new_tensor_1d(qsa_ctx.get(), GGML_TYPE_F32, d_idx);
            ql.k_norm        = ggml_new_tensor_1d(qsa_ctx.get(), GGML_TYPE_F32, d_idx);
            ql.w_head_scaled = ggml_new_tensor_1d(qsa_ctx.get(), GGML_TYPE_F32, h_idx);
            ggml_format_name(ql.wq,            "qsa.vl%d.wq", vl);
            ggml_format_name(ql.wk,            "qsa.vl%d.wk", vl);
            ggml_format_name(ql.q_norm,        "qsa.vl%d.qn", vl);
            ggml_format_name(ql.k_norm,        "qsa.vl%d.kn", vl);
            ggml_format_name(ql.w_head_scaled, "qsa.vl%d.wh", vl);
        }

        if (!ml.no_alloc) {
            ggml_backend_buffer_type_t buft = select_buft(0);
            qsa_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(qsa_ctx.get(), buft));
            if (!qsa_buf) {
                std::fclose(f);
                throw std::runtime_error("inkling2_loop: failed to allocate QSA indexer buffer");
            }
            std::vector<uint8_t> tmp_wq((size_t) h_idx * d_idx * n_embd * 2);
            std::vector<uint8_t> tmp_wk((size_t) d_idx * n_embd * 2);
            std::vector<float>   tmp_qn((size_t) d_idx);
            std::vector<float>   tmp_kn((size_t) d_idx);
            std::vector<float>   tmp_wh((size_t) h_idx);
            const float inv_sqrt_d = 1.0f / std::sqrt((float) d_idx);

            for (int i = 0; i < n_full; ++i) {
                const int vl = full_vls[i];
                auto & ql = qsa_layers[vl];
                if (std::fread(tmp_wq.data(), 1, tmp_wq.size(), f) != tmp_wq.size() ||
                    std::fread(tmp_wk.data(), 1, tmp_wk.size(), f) != tmp_wk.size() ||
                    std::fread(tmp_qn.data(), sizeof(float), tmp_qn.size(), f) != tmp_qn.size() ||
                    std::fread(tmp_kn.data(), sizeof(float), tmp_kn.size(), f) != tmp_kn.size() ||
                    std::fread(tmp_wh.data(), sizeof(float), tmp_wh.size(), f) != tmp_wh.size()) {
                    std::fclose(f);
                    throw std::runtime_error(format("inkling2_loop: truncated QSAW payload at vl=%d", vl));
                }
                for (float & w : tmp_wh) {
                    w *= inv_sqrt_d;
                }
                ggml_backend_tensor_set(ql.wq,            tmp_wq.data(), 0, tmp_wq.size());
                ggml_backend_tensor_set(ql.wk,            tmp_wk.data(), 0, tmp_wk.size());
                ggml_backend_tensor_set(ql.q_norm,        tmp_qn.data(), 0, tmp_qn.size() * sizeof(float));
                ggml_backend_tensor_set(ql.k_norm,        tmp_kn.data(), 0, tmp_kn.size() * sizeof(float));
                ggml_backend_tensor_set(ql.w_head_scaled, tmp_wh.data(), 0, tmp_wh.size() * sizeof(float));
            }
            LLAMA_LOG_INFO("inkling2_loop: loaded QSA v3 indexer (%d full layers, %.2f MiB, budget=%d local=%d sink=%d) on %s\n",
                    n_full,
                    ggml_backend_buffer_get_size(qsa_buf.get()) / (1024.0 * 1024.0),
                    qsa_budget, qsa_local, qsa_sink,
                    ggml_backend_buffer_name(qsa_buf.get()));
        }
        std::fclose(f);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;
    const int32_t ss_k = m.loop_semi_shared;
    const bool has_pr  = !m.prerouter_steps.empty();
    const bool has_qsa = !m.qsa_layers.empty();
    const bool is_prefill = n_tokens > 1;
    const int32_t k_edge = (is_prefill && m.moe_topk_prefill > 0) ? m.moe_topk_prefill : m.moe_topk_override;
    const int32_t k_core = (is_prefill && m.moe_topk_core > 0) ? m.moe_topk_core : k_edge;

    auto * cur = build_inputs();
    llm_graph_input_qsa * inp_qsa = has_qsa ? build_inp_qsa(m.qsa_sink, m.qsa_local) : nullptr;
    std::vector<ggml_tensor *> blocks;
    std::vector<ggml_tensor *> pass0_pinned(end - start, nullptr);
    ggml_tensor * pred_biased = nullptr;

    auto next_pr = [&](int v) -> const prerouter_step * {
        return (has_pr && v < (int) m.prerouter_steps.size()) ? &m.prerouter_steps[v] : nullptr;
    };
    auto qsa_for = [&](int v) -> const qsa_layer * {
        if (!has_qsa) { return nullptr; }
        auto it = m.qsa_layers.find(v);
        return it != m.qsa_layers.end() ? &it->second : nullptr;
    };

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        const int v = visit++;
        res->t_layer_inp[v] = cur;
        ggml_tensor * next_pred = nullptr;
        cur = build_layer(il, il, cur, blocks, nullptr, nullptr,
                ss_k, false, false, nullptr,
                pred_biased, next_pr(v), &next_pred, k_edge,
                qsa_for(v), inp_qsa, m.qsa_budget);
        pred_biased = next_pred;
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            const int v = visit++;
            res->t_layer_inp[v] = cur;
            ggml_tensor * next_pred = nullptr;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks, nullptr, nullptr,
                        ss_k, true, false, &pass0_pinned[ip - start],
                        pred_biased, next_pr(v), &next_pred, k_core,
                        qsa_for(v), inp_qsa, m.qsa_budget);
            } else {
                const auto & loop = m.loop_layers[ip - start];
                cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop,
                        ss_k, false, true, &pass0_pinned[ip - start],
                        pred_biased, next_pr(v), &next_pred, k_core,
                        qsa_for(v), inp_qsa, m.qsa_budget);
            }
            pred_biased = next_pred;
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        const int v = visit++;
        res->t_layer_inp[v] = cur;
        ggml_tensor * next_pred = nullptr;
        cur = build_layer(il, il, cur, blocks, nullptr, nullptr,
                ss_k, false, false, nullptr,
                pred_biased, next_pr(v), &next_pred, k_edge,
                qsa_for(v), inp_qsa, m.qsa_budget);
        pred_biased = next_pred;
    }
    GGML_ASSERT(visit == n_layer);
    build_output(cur, blocks);
}
