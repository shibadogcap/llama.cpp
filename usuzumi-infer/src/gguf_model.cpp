#include "gguf_model.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace usuzumi {

namespace {

int64_t find_key_or_die(const gguf_context * ctx, const std::string & key) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        throw std::runtime_error("Missing required GGUF key: " + key);
    }
    return id;
}

int32_t get_i32_any(const gguf_context * ctx, const std::string & key, int32_t def_val, bool required = true) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        if (required) throw std::runtime_error("Missing GGUF key: " + key);
        return def_val;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, id);
        case GGUF_TYPE_UINT64: return (int32_t) gguf_get_val_u64(ctx, id);
        case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(ctx, id);
        case GGUF_TYPE_UINT16: return (int32_t) gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT8:  return (int32_t) gguf_get_val_u8(ctx, id);
        default: throw std::runtime_error("Unexpected integer type for key: " + key);
    }
}

float get_f32_any(const gguf_context * ctx, const std::string & key, float def_val, bool required = true) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        if (required) throw std::runtime_error("Missing GGUF key: " + key);
        return def_val;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(ctx, id);
        case GGUF_TYPE_FLOAT64: return (float) gguf_get_val_f64(ctx, id);
        default: throw std::runtime_error("Unexpected float type for key: " + key);
    }
}

std::vector<int32_t> get_i32_or_arr(const gguf_context * ctx, const std::string & key, int32_t n) {
    int64_t id = find_key_or_die(ctx, key);
    std::vector<int32_t> out(n, 0);
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_ARRAY) {
        const size_t an = gguf_get_arr_n(ctx, id);
        const void * raw = gguf_get_arr_data(ctx, id);
        const gguf_type at = gguf_get_arr_type(ctx, id);
        for (int32_t i = 0; i < n; ++i) {
            const size_t idx = (size_t) i < an ? (size_t) i : an - 1;
            if (at == GGUF_TYPE_UINT32) out[i] = (int32_t) ((const uint32_t *) raw)[idx];
            else if (at == GGUF_TYPE_INT32) out[i] = ((const int32_t *) raw)[idx];
            else if (at == GGUF_TYPE_UINT8) out[i] = (int32_t) ((const uint8_t *) raw)[idx];
            else if (at == GGUF_TYPE_BOOL) out[i] = (int32_t) ((const int8_t *) raw)[idx];
            else throw std::runtime_error("Unsupported array type for key: " + key);
        }
    } else {
        int32_t v = get_i32_any(ctx, key, 0, true);
        std::fill(out.begin(), out.end(), v);
    }
    return out;
}

} // namespace

InklingModel::~InklingModel() {
    if (repack_buf_) {
        ggml_backend_buffer_free(repack_buf_);
        repack_buf_ = nullptr;
    }
    if (repack_ctx_) {
        ggml_free(repack_ctx_);
        repack_ctx_ = nullptr;
    }
    if (weight_buf_) {
        ggml_backend_buffer_free(weight_buf_);
        weight_buf_ = nullptr;
    }
    if (weight_ctx_) {
        ggml_free(weight_ctx_);
        weight_ctx_ = nullptr;
    }
    file_.close();
}

bool InklingModel::pread_exact(void * dst, size_t nbytes, uint64_t offset, bool drop_pagecache) const {
    return file_.pread_exact(dst, nbytes, offset, drop_pagecache);
}

bool InklingModel::open_header(const std::string & path) {
    path_ = path;
    if (!file_.open(path, false)) {
        std::fprintf(stderr, "usuzumi-infer: failed to open %s\n", path.c_str());
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        std::fprintf(stderr, "usuzumi-infer: gguf_init_from_file failed for %s\n", path.c_str());
        return false;
    }

    data_offset_ = gguf_get_data_offset(gctx);

    // Read architecture & hparams
    {
        int64_t k = gguf_find_key(gctx, "general.architecture");
        hp_.arch = k >= 0 ? gguf_get_val_str(gctx, k) : "inkling2_loop";
        int64_t kn = gguf_find_key(gctx, "general.name");
        hp_.model_name = kn >= 0 ? gguf_get_val_str(gctx, kn) : path;
    }
    const std::string p = hp_.arch + ".";

    hp_.n_embd            = get_i32_any(gctx, p + "embedding_length", 0);
    hp_.n_phys            = get_i32_any(gctx, p + "block_count", 0);
    hp_.n_ctx_train       = get_i32_any(gctx, p + "context_length", 32768, false);
    hp_.n_embd_head       = get_i32_any(gctx, p + "attention.key_length", 128, false);
    hp_.f_norm_rms_eps    = get_f32_any(gctx, p + "attention.layer_norm_rms_epsilon", 1e-6f);
    hp_.f_qk_clip         = get_f32_any(gctx, p + "attention.qk_clip", 1.0f);
    hp_.attn_res_block_size = get_i32_any(gctx, p + "attn_res.block_size", 4);
    hp_.n_shortconv_l_cache = get_i32_any(gctx, p + "shortconv.l_cache", 4);
    hp_.n_relative        = get_i32_any(gctx, p + "attention.relative_length", 0);
    hp_.n_relative_extent = get_i32_any(gctx, p + "attention.relative_extent", 0);
    hp_.f_relative_clip   = get_f32_any(gctx, p + "attention.relative_clip", 1.0f);
    hp_.n_log_scale_floor = get_i32_any(gctx, p + "attention.log_scale_floor", 1);
    hp_.f_log_scale_alpha = get_f32_any(gctx, p + "attention.log_scale_alpha", 0.0f);
    hp_.n_swa             = get_i32_any(gctx, p + "attention.sliding_window", 256);

    hp_.n_vocab_padded    = get_i32_any(gctx, p + "vocab_size", 0);
    hp_.n_vocab_unpadded  = get_i32_any(gctx, p + "vocab_size_unpadded", hp_.n_vocab_padded, false);

    hp_.n_expert          = get_i32_any(gctx, p + "expert_count", 0);
    hp_.n_expert_used     = get_i32_any(gctx, p + "expert_used_count", 8);
    hp_.situ_beta         = get_f32_any(gctx, p + "activation.situ_beta", 1.0f);
    hp_.situ_linear_beta  = get_f32_any(gctx, p + "activation.situ_linear_beta", 0.0f);
    hp_.expert_weights_scale = get_f32_any(gctx, p + "expert_weights_scale", 1.0f, false);
    hp_.f_final_logit_softcapping = get_f32_any(gctx, p + "final_logit_softcapping", 0.0f, false);

    // Loop hparams
    hp_.core_start = get_i32_any(gctx, p + "loop.start", 0, false);
    hp_.core_end   = get_i32_any(gctx, p + "loop.end", 0, false);
    hp_.n_passes   = get_i32_any(gctx, p + "loop.count", 1, false);
    hp_.gate_rank  = get_i32_any(gctx, p + "loop.gate_rank", 0, false);
    {
        int64_t kv = gguf_find_key(gctx, (p + "loop.varying").c_str());
        hp_.varying = kv >= 0 ? gguf_get_val_bool(gctx, kv) : false;
    }
    hp_.n_layer = hp_.n_phys + (hp_.n_passes - 1) * (hp_.core_end - hp_.core_start);

    hp_.n_head_arr    = get_i32_or_arr(gctx, p + "attention.head_count", hp_.n_phys);
    hp_.n_head_kv_arr = get_i32_or_arr(gctx, p + "attention.head_count_kv", hp_.n_phys);
    hp_.n_ff_exp_arr  = get_i32_or_arr(gctx, p + "expert_feed_forward_length", hp_.n_phys);
    hp_.n_head        = hp_.n_head_arr[0];
    hp_.n_head_kv     = hp_.n_head_kv_arr[0];
    hp_.n_ff_exp      = hp_.n_ff_exp_arr[0];

    {
        auto swa_i = get_i32_or_arr(gctx, p + "attention.sliding_window_pattern", hp_.n_phys);
        hp_.is_swa_arr.resize(hp_.n_phys);
        for (int i = 0; i < hp_.n_phys; ++i) hp_.is_swa_arr[i] = (uint8_t)(swa_i[i] != 0 ? 1 : 0);
    }

    int32_t max_ch = 0;
    for (int i = 0; i < hp_.n_phys; ++i) {
        int32_t ch = 2 * hp_.n_head_kv_arr[i] * hp_.n_embd_head + 2 * hp_.n_embd;
        if (ch > max_ch) max_ch = ch;
    }
    hp_.n_sconv_channels = max_ch;

    // Tokenizer metadata
    hp_.bos_id = get_i32_any(gctx, "tokenizer.ggml.bos_token_id", -1, false);
    hp_.eos_id = get_i32_any(gctx, "tokenizer.ggml.eos_token_id", -1, false);
    hp_.pad_id = get_i32_any(gctx, "tokenizer.ggml.padding_token_id", -1, false);
    {
        int64_t k = gguf_find_key(gctx, "tokenizer.chat_template");
        if (k >= 0) hp_.chat_template = gguf_get_val_str(gctx, k);
        k = gguf_find_key(gctx, "tokenizer.ggml.model");
        if (k >= 0) tok_model_type = gguf_get_val_str(gctx, k);
        k = gguf_find_key(gctx, "tokenizer.ggml.pre");
        if (k >= 0) tok_pre_type = gguf_get_val_str(gctx, k);

        k = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (k >= 0) {
            size_t n = gguf_get_arr_n(gctx, k);
            vocab_tokens.resize(n);
            for (size_t i = 0; i < n; ++i) vocab_tokens[i] = gguf_get_arr_str(gctx, k, i);
        }
        k = gguf_find_key(gctx, "tokenizer.ggml.token_type");
        if (k >= 0) {
            size_t n = gguf_get_arr_n(gctx, k);
            const int32_t * raw = (const int32_t *) gguf_get_arr_data(gctx, k);
            vocab_token_types.assign(raw, raw + n);
        }
        k = gguf_find_key(gctx, "tokenizer.ggml.merges");
        if (k >= 0) {
            size_t n = gguf_get_arr_n(gctx, k);
            vocab_merges.resize(n);
            for (size_t i = 0; i < n; ++i) vocab_merges[i] = gguf_get_arr_str(gctx, k, i);
        }
    }

    // Index all tensors & absolute file offsets
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    locs_.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
        if (!t) continue;
        TensorLoc loc;
        loc.name = tname;
        loc.type = t->type;
        loc.n_dims = ggml_n_dims(t);
        for (int d = 0; d < 4; ++d) loc.ne[d] = t->ne[d];
        loc.file_offset = data_offset_ + gguf_get_tensor_offset(gctx, i);
        loc.n_bytes = ggml_nbytes(t);
        locs_.emplace(loc.name, std::move(loc));
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

bool InklingModel::load_weights(ggml_backend_t backend, bool load_all_experts, bool allow_repack_experts) {
    all_experts_resident_ = load_all_experts;
    layers.resize(hp_.n_phys);
    const int32_t n_core = hp_.core_end - hp_.core_start;
    loop_layers.resize(n_core > 0 ? n_core : 0);

    // Detect CPU_REPACK extra buffer type on CPU backends (x86 AVX2/AVX-512 Q5_K_8x8 / Q8_0_4x8, ARM NEON/i8mm!)
    ggml_backend_buffer_type_t repack_buft = nullptr;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto get_extra_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (get_extra_fn) {
            ggml_backend_buffer_type_t * ex = get_extra_fn(dev);
            if (ex && *ex) repack_buft = *ex;
        }
    }
    // Runtime-probe which quantized 2D weight types this CPU's repack_buft actually accelerates (t->extra != nullptr)!
    // 100% safe across x86 AVX2/AVX-512 (Q4_K/Q4_0/IQ4_NL), Apple Silicon & ARM NEON (Q5_K/Q6_K/Q8_0/Q4_K), RISC-V!
    std::unordered_map<int, bool> repack_supported_type;
    auto can_repack_2d = [&](ggml_type tp, int64_t ne0, int64_t ne1) -> bool {
        if (!repack_buft || !ggml_is_quantized(tp)) return false;
        const int64_t blck = ggml_blck_size(tp);
        if (blck <= 0 || (ne0 % blck) != 0 || (ne1 % 8) != 0) return false;
        auto it = repack_supported_type.find((int) tp);
        if (it != repack_supported_type.end()) return it->second;
        bool ok = false;
        if (ggml_is_quantized(tp)) {
            ggml_context * pctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
            ggml_tensor * pt = ggml_new_tensor_2d(pctx, tp, 256, 8);
            ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(pctx, repack_buft);
            if (pbuf) {
                ok = (pt->extra != nullptr);
                ggml_backend_buffer_free(pbuf);
            }
            ggml_free(pctx);
        }
        repack_supported_type[(int) tp] = ok;
        return ok;
    };

    // Count tensors to allocate in weight_ctx_ (and optional repack_ctx_)
    const size_t max_tensors = locs_.size() + 64;
    ggml_init_params p = {
        /*.mem_size   =*/ ggml_tensor_overhead() * max_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    weight_ctx_ = ggml_init(p);
    if (repack_buft) {
        repack_ctx_ = ggml_init({ ggml_tensor_overhead() * 256, nullptr, true });
    }

    struct LoadItem {
        ggml_tensor * tensor;
        std::vector<TensorLoc> parts; // 1 for normal tensors, >1 for vertically packed same-dtype projections!
        uint64_t total_bytes = 0;
        bool pad_ne1_by_1   = false;  // Pre-pad dim 1 by 1 zero row at load time (eliminates 48x pad_f32/tok!)
        bool is_repacked    = false;  // Must upload via ggml_backend_tensor_set so CPU_REPACK converts layout!
        bool f32_to_f16     = false;  // Convert F32 weight -> F16 at load time (halves bandwidth on GPU/iGPU/CPU!)
    };
    std::vector<LoadItem> items;
    items.reserve(locs_.size());
    int repacked_count = 0;

    auto make_tensor = [&](const std::string & name, bool required = true, bool pad_ne1 = false,
                           bool allow_repack = false, bool to_f16 = false) -> ggml_tensor * {
        auto it = locs_.find(name);
        if (it == locs_.end()) {
            if (required) {
                throw std::runtime_error("Missing tensor in GGUF: " + name);
            }
            return nullptr;
        }
        const TensorLoc & loc = it->second;
        int64_t ne[4] = { loc.ne[0], loc.ne[1], loc.ne[2], loc.ne[3] };
        if (pad_ne1) ne[1] = ((ne[1] + 1 + 15) / 16) * 16; // +1 zero row, 16-aligned so llamafile_sgemm (m%4==0) & TensorCore trigger!
        const bool do_f16 = to_f16 && (loc.type == GGML_TYPE_F32 || loc.type == GGML_TYPE_BF16);
        const ggml_type dst_type = do_f16 ? GGML_TYPE_F16 : loc.type;
        const bool do_rep = allow_repack && !pad_ne1 && !do_f16 && (loc.n_dims == 2 || loc.n_dims == 3) && can_repack_2d(dst_type, ne[0], ne[1]);
        ggml_tensor * t = ggml_new_tensor(do_rep ? repack_ctx_ : weight_ctx_, dst_type, loc.n_dims, ne);
        ggml_set_name(t, name.c_str());
        items.push_back({t, {loc}, (pad_ne1 || do_f16) ? ggml_nbytes(t) : loc.n_bytes, pad_ne1, do_rep, do_f16});
        if (do_rep) ++repacked_count;
        return t;
    };

    auto make_packed_2d = [&](const std::string & pack_name, const std::vector<TensorLoc> & parts,
                              bool allow_repack = false, bool to_f16 = false) -> ggml_tensor * {
        int64_t ne0 = parts[0].ne[0];
        int64_t ne1 = 0;
        uint64_t nbytes = 0;
        for (const auto & lc : parts) {
            ne1 += lc.ne[1];
            nbytes += lc.n_bytes;
        }
        const bool do_f16 = to_f16 && (parts[0].type == GGML_TYPE_F32 || parts[0].type == GGML_TYPE_BF16);
        const ggml_type dst_type = do_f16 ? GGML_TYPE_F16 : parts[0].type;
        const bool do_rep = allow_repack && !do_f16 && can_repack_2d(dst_type, ne0, ne1);
        ggml_tensor * t = ggml_new_tensor_2d(do_rep ? repack_ctx_ : weight_ctx_, dst_type, ne0, ne1);
        ggml_set_name(t, pack_name.c_str());
        items.push_back({t, parts, do_f16 ? ggml_nbytes(t) : nbytes, false, do_rep, do_f16});
        if (do_rep) ++repacked_count;
        return t;
    };

    // Global weights (tok_embd stays unpacked for GET_ROWS; output LM-head repacks to Q8_0_4x8 on CPU!)
    tok_embd         = make_tensor("token_embd.weight");
    tok_norm         = make_tensor("blk.0.token_embd_norm.weight", false);
    if (!tok_norm) tok_norm = make_tensor("token_embd_norm.weight");
    output           = make_tensor("output.weight", true, false, true);
    output_norm      = make_tensor("output_norm.weight");
    output_res_query = make_tensor("output_res_query.weight");

    // 24 physical layers
    int packed_q_count = 0, packed_kv_count = 0, packed_qkv_count = 0;
    for (int i = 0; i < hp_.n_phys; ++i) {
        auto & L = layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";

        // Pack same-input Q-side projections (wq + attn_gate + attn_rel + attn_sink_proj) when dtype matches!
        const TensorLoc & loc_q    = locs_.at(b + "attn_q.weight");
        const TensorLoc & loc_gate = locs_.at(b + "attn_gate.weight");
        const TensorLoc & loc_rel  = locs_.at(b + "attn_rel.weight");
        const TensorLoc & loc_sink = locs_.at(b + "attn_sink_proj.weight");
        const TensorLoc & loc_k    = locs_.at(b + "attn_k.weight");
        const TensorLoc & loc_v    = locs_.at(b + "attn_v.weight");

        std::vector<TensorLoc> q_parts;
        int64_t row_off = 0;
        uint64_t q_parts_bytes = 0;
        q_parts.push_back(loc_q);    L.q_pack_off_q    = row_off; L.q_pack_n_q    = loc_q.ne[1];    row_off += loc_q.ne[1];    q_parts_bytes += loc_q.n_bytes;
        if (loc_gate.type == loc_q.type && loc_gate.ne[0] == loc_q.ne[0]) {
            q_parts.push_back(loc_gate); L.q_pack_off_gate = row_off; L.q_pack_n_gate = loc_gate.ne[1]; row_off += loc_gate.ne[1]; q_parts_bytes += loc_gate.n_bytes;
        } else {
            L.wqkv_gate = make_tensor(b + "attn_gate.weight", true, false, true);
        }
        if (loc_rel.type == loc_q.type && loc_rel.ne[0] == loc_q.ne[0]) {
            q_parts.push_back(loc_rel);  L.q_pack_off_rel  = row_off; L.q_pack_n_rel  = loc_rel.ne[1];  row_off += loc_rel.ne[1];  q_parts_bytes += loc_rel.n_bytes;
            if (loc_sink.type == loc_q.type && loc_sink.ne[0] == loc_q.ne[0]) {
                q_parts.push_back(loc_sink); L.q_pack_off_sink = row_off; L.q_pack_n_sink = loc_sink.ne[1]; row_off += loc_sink.ne[1]; q_parts_bytes += loc_sink.n_bytes;
            } else {
                L.attn_sink_proj = make_tensor(b + "attn_sink_proj.weight", true, false, true, true);
            }
        } else if (loc_rel.type == loc_sink.type && loc_rel.ne[0] == loc_sink.ne[0] &&
                   (loc_rel.type == GGML_TYPE_BF16 || loc_rel.type == GGML_TYPE_F32 || loc_rel.type == GGML_TYPE_F16)) {
            // Pack attn_rel + attn_sink_proj into ONE F16 matrix (converts BF16->F16 + cuts 48 GEMVs/tok!)
            L.w_rel_sink_pack   = make_packed_2d(b + "attn_rel_sink_pack.weight", {loc_rel, loc_sink}, false, true);
            L.rel_sink_off_rel  = 0;             L.rel_sink_n_rel  = loc_rel.ne[1];
            L.rel_sink_off_sink = loc_rel.ne[1]; L.rel_sink_n_sink = loc_sink.ne[1];
        } else {
            L.attn_rel       = make_tensor(b + "attn_rel.weight", true, false, true, true);
            L.attn_sink_proj = make_tensor(b + "attn_sink_proj.weight", true, false, true, true);
        }

        // On GPU (or CPU when type won't be repacked), pack Q+Gate+K+V into ONE w_qkv_pack on SWA layers (0 extra VRAM)!
        const bool q_repack = can_repack_2d(loc_q.type, loc_q.ne[0], loc_q.ne[1]);
        const bool can_super_qkv = (!q_repack) && hp_.is_swa_arr[i] &&
                                   (loc_k.type == loc_q.type && loc_k.ne[0] == loc_q.ne[0]) &&
                                   (loc_v.type == loc_q.type && loc_v.ne[0] == loc_q.ne[0]);
        if (can_super_qkv) {
            std::vector<TensorLoc> qkv_parts = q_parts;
            L.qkv_pack_off_k = row_off; L.qkv_pack_n_k = loc_k.ne[1]; row_off += loc_k.ne[1];
            L.qkv_pack_off_v = row_off; L.qkv_pack_n_v = loc_v.ne[1]; row_off += loc_v.ne[1];
            qkv_parts.push_back(loc_k);
            qkv_parts.push_back(loc_v);
            L.w_qkv_pack = make_packed_2d(b + "attn_qkv_pack.weight", qkv_parts, false);
            // Zero-copy views for Pass 1/2 where inputs[0] != inputs[1] != inputs[2]
            const int64_t n_q_rows = L.qkv_pack_off_k;
            L.w_q_pack = ggml_view_2d(weight_ctx_, L.w_qkv_pack, loc_q.ne[0], n_q_rows, L.w_qkv_pack->nb[1], 0);
            L.wk       = ggml_view_2d(weight_ctx_, L.w_qkv_pack, loc_k.ne[0], loc_k.ne[1], L.w_qkv_pack->nb[1], q_parts_bytes);
            L.wv       = ggml_view_2d(weight_ctx_, L.w_qkv_pack, loc_v.ne[0], loc_v.ne[1], L.w_qkv_pack->nb[1], q_parts_bytes + loc_k.n_bytes);
            packed_q_count += (int) q_parts.size();
            ++packed_qkv_count;
        } else {
            if (q_parts.size() > 1) {
                L.w_q_pack = make_packed_2d(b + "attn_q_pack.weight", q_parts, true);
                packed_q_count += (int) q_parts.size();
            } else {
                L.wq = make_tensor(b + "attn_q.weight", true, false, true);
            }

            if (!can_repack_2d(loc_k.type, loc_k.ne[0], loc_k.ne[1]) && loc_k.type == loc_v.type && loc_k.ne[0] == loc_v.ne[0]) {
                L.w_kv_pack = make_packed_2d(b + "attn_kv_pack.weight", {loc_k, loc_v}, false);
                L.kv_pack_off_k = 0;           L.kv_pack_n_k = loc_k.ne[1];
                L.kv_pack_off_v = loc_k.ne[1]; L.kv_pack_n_v = loc_v.ne[1];
                L.wk = ggml_view_2d(weight_ctx_, L.w_kv_pack, loc_k.ne[0], loc_k.ne[1], L.w_kv_pack->nb[1], 0);
                L.wv = ggml_view_2d(weight_ctx_, L.w_kv_pack, loc_v.ne[0], loc_v.ne[1], L.w_kv_pack->nb[1], loc_k.n_bytes);
                ++packed_kv_count;
            } else {
                L.wk = make_tensor(b + "attn_k.weight", true, false, true);
                L.wv = make_tensor(b + "attn_v.weight", true, false, true);
            }
        }

        L.wo             = make_tensor(b + "attn_output.weight", true, false, true);
        L.attn_q_clip    = make_tensor(b + "attn_q_clip.weight");
        L.attn_rel_bias  = make_tensor(b + "attn_rel_bias.weight", true, true, false, false); // keep F32 for fast volta_sgemm; ffn_gate_inp stays F16!
        L.attn_rel_clip  = make_tensor(b + "attn_rel_clip.weight");

        L.attn_k_conv    = make_tensor(b + "attn_k_conv.weight");
        L.attn_v_conv    = make_tensor(b + "attn_v_conv.weight");
        L.attn_post_conv = make_tensor(b + "attn_post_conv.weight");
        L.ffn_post_conv  = make_tensor(b + "ffn_post_conv.weight");

        if (hp_.is_swa_arr[i]) {
            L.attn_norm = make_tensor(b + "attn_norm.weight");
        } else {
            L.attn_q_inp_norm  = make_tensor(b + "attn_q_inp_norm.weight");
            L.attn_k_inp_norm  = make_tensor(b + "attn_k_inp_norm.weight");
            L.attn_v_inp_norm  = make_tensor(b + "attn_v_inp_norm.weight");
            L.attn_k_conv_proj = make_tensor(b + "attn_k_conv_proj.weight", true, false, false, true); // BF16->F16
            L.attn_v_conv_proj = make_tensor(b + "attn_v_conv_proj.weight", true, false, false, true); // BF16->F16
        }

        if (i > 0) {
            L.attn_res_query = make_tensor(b + "attn_res_query.weight");
        }
        L.ffn_res_query    = make_tensor(b + "ffn_res_query.weight");
        L.ffn_norm         = make_tensor(b + "ffn_norm.weight");
        L.ffn_gate_inp     = make_tensor(b + "ffn_gate_inp.weight", true, false, false, true); // F32->F16 (-28.3 MiB/tok!)
        L.ffn_exp_probs_b  = make_tensor(b + "ffn_exp_probs_b.bias", false);

        // Expert file locations (always recorded for 3-tier streaming!)
        L.gate_up_loc = locs_.at(b + "ffn_gate_up_exps.weight");
        L.down_loc    = locs_.at(b + "ffn_down_exps.weight");
        L.gate_up_expert_bytes = L.gate_up_loc.n_bytes / (uint64_t) hp_.n_expert;
        L.down_expert_bytes    = L.down_loc.n_bytes    / (uint64_t) hp_.n_expert;

        // Optional NVFP4 per-expert F32 weight scales (e.g. Ora-2.6bpw / 2.4bpw `blk.X.ffn_down_exps.scale`)
        L.ffn_gate_up_exps_s = make_tensor(b + "ffn_gate_up_exps.scale", false);
        L.ffn_down_exps_s    = make_tensor(b + "ffn_down_exps.scale",    false);

        if (load_all_experts) {
            L.ffn_gate_up_exps = make_tensor(b + "ffn_gate_up_exps.weight", true, false, allow_repack_experts);
            L.ffn_down_exps    = make_tensor(b + "ffn_down_exps.weight",    true, false, allow_repack_experts);
        }
    }

    // Core loop controllers (12 physical core layers)
    // Convert F32 -> F16 (-113.2 MiB/tok!) and vertically pack gain + forget on ALL backends!
    // CUDA decode runs our fused half2 usuzumi_cuda_loop_ctrl_rmsnorm_f16_multi directly inside Super CUDA Graph!
    const char * ctrl_names[4] = {"loop_q", "loop_k", "loop_v", "loop_ffn"};
    for (int i = hp_.core_start; i < hp_.core_end; ++i) {
        auto & LP = loop_layers[i - hp_.core_start];
        const std::string b = "blk." + std::to_string(i) + ".";
        LP.msg_query = make_tensor(b + "loop_msg_query.weight");
        for (int c = 0; c < 4; ++c) {
            const std::string pfx = b + ctrl_names[c] + "_ctrl_";
            LP.ctrl_down[c] = make_tensor(pfx + "down.weight", true, false, false, true); // F32->F16 (-56.6 MiB/tok!)
            const auto & lg = locs_.at(pfx + "gain.weight");
            const auto & lf = locs_.at(pfx + "forget.weight");
            if (lg.type == lf.type && lg.ne[0] == lf.ne[0]) {
                LP.ctrl_gf[c] = make_packed_2d(pfx + "gf_pack.weight", {lg, lf}, false, true); // F32->F16 packed!
            } else {
                LP.ctrl_gain[c]   = make_tensor(pfx + "gain.weight",   true, false, false, true);
                LP.ctrl_forget[c] = make_tensor(pfx + "forget.weight", true, false, false, true);
            }
        }
    }

    weight_buf_ = ggml_backend_alloc_ctx_tensors(weight_ctx_, backend);
    if (!weight_buf_) {
        std::fprintf(stderr, "usuzumi-infer: failed to allocate weight buffer on backend %s\n", ggml_backend_name(backend));
        return false;
    }
    if (repack_ctx_ && repacked_count > 0) {
        repack_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(repack_ctx_, repack_buft);
        if (!repack_buf_) {
            std::fprintf(stderr, "usuzumi-infer: failed to allocate CPU_REPACK buffer\n");
            return false;
        }
    }

    // Read directly from disk via pread (zero mmap!) into a reusable staging buffer and upload to backend
    size_t max_bytes = 0;
    uint64_t total_bytes = 0;
    for (const auto & it : items) {
        if (it.total_bytes > max_bytes) max_bytes = (size_t) it.total_bytes;
        total_bytes += it.total_bytes;
    }

    const bool is_host = ggml_backend_buffer_is_host(weight_buf_);
    std::vector<uint8_t> staging((!is_host || repacked_count > 0) ? max_bytes : 0);

    for (const auto & it : items) {
        if (it.pad_ne1_by_1 || it.f32_to_f16) {
            uint8_t * dst_buf = is_host ? static_cast<uint8_t *>(it.tensor->data) : staging.data();
            if (it.pad_ne1_by_1) {
                const auto & pt = it.parts[0];
                std::vector<uint8_t> raw((size_t) pt.n_bytes);
                if (!pread_exact(raw.data(), raw.size(), pt.file_offset)) {
                    std::fprintf(stderr, "usuzumi-infer: pread failed for %s\n", pt.name.c_str());
                    return false;
                }
                const int64_t ne0      = pt.ne[0];
                const int64_t ne1_orig = pt.ne[1];
                const int64_t ne1_pad  = it.tensor->ne[1];
                const int64_t n_slices = std::max<int64_t>(1, pt.ne[2]) * std::max<int64_t>(1, pt.ne[3]);
                std::memset(dst_buf, 0, (size_t) it.total_bytes);
                if (it.f32_to_f16) {
                    const float * src_f32 = reinterpret_cast<const float *>(raw.data());
                    ggml_fp16_t * dst_f16 = reinterpret_cast<ggml_fp16_t *>(dst_buf);
                    for (int64_t s = 0; s < n_slices; ++s) {
                        ggml_fp32_to_fp16_row(src_f32 + (size_t) s * ne1_orig * ne0,
                                              dst_f16 + (size_t) s * ne1_pad  * ne0, ne1_orig * ne0);
                    }
                } else {
                    const size_t row_bytes   = ggml_row_size(pt.type, ne0);
                    const size_t src_slice_b = (size_t) ne1_orig * row_bytes;
                    const size_t dst_slice_b = (size_t) ne1_pad  * row_bytes;
                    for (int64_t s = 0; s < n_slices; ++s) {
                        std::memcpy(dst_buf + (size_t) s * dst_slice_b, raw.data() + (size_t) s * src_slice_b, src_slice_b);
                    }
                }
            } else {
                // F32 / BF16 -> F16 direct conversion (supports single & multi-part packed tensors!)
                ggml_fp16_t * dst_f16 = reinterpret_cast<ggml_fp16_t *>(dst_buf);
                size_t el_off = 0;
                std::vector<float> tmp_f32;
                for (const auto & pti : it.parts) {
                    std::vector<uint8_t> praw((size_t) pti.n_bytes);
                    if (!pread_exact(praw.data(), praw.size(), pti.file_offset)) {
                        std::fprintf(stderr, "usuzumi-infer: pread failed for %s\n", pti.name.c_str());
                        return false;
                    }
                    int64_t n_el = 1;
                    for (int32_t d = 0; d < pti.n_dims; ++d) n_el *= pti.ne[d];
                    if (pti.type == GGML_TYPE_F32) {
                        ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(praw.data()), dst_f16 + el_off, n_el);
                    } else if (pti.type == GGML_TYPE_BF16) {
                        tmp_f32.resize((size_t) n_el);
                        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(praw.data()), tmp_f32.data(), n_el);
                        ggml_fp32_to_fp16_row(tmp_f32.data(), dst_f16 + el_off, n_el);
                    } else {
                        std::memcpy(dst_f16 + el_off, praw.data(), (size_t) n_el * sizeof(ggml_fp16_t));
                    }
                    el_off += (size_t) n_el;
                }
            }
            if (!is_host) {
                ggml_backend_tensor_set(it.tensor, staging.data(), 0, (size_t) it.total_bytes);
            }
        } else if (is_host && !it.is_repacked) {
            uint8_t * dst = static_cast<uint8_t *>(it.tensor->data);
            size_t off = 0;
            for (const auto & pt : it.parts) {
                if (!pread_exact(dst + off, (size_t) pt.n_bytes, pt.file_offset)) {
                    std::fprintf(stderr, "usuzumi-infer: pread failed for %s\n", pt.name.c_str());
                    return false;
                }
                off += (size_t) pt.n_bytes;
            }
        } else {
            // GPU upload OR CPU_REPACK (ggml_backend_tensor_set automatically repacks Q5_K_8x8 / Q8_0_4x8!)
            size_t off = 0;
            for (const auto & pt : it.parts) {
                if (!pread_exact(staging.data() + off, (size_t) pt.n_bytes, pt.file_offset)) {
                    std::fprintf(stderr, "usuzumi-infer: pread failed for %s\n", pt.name.c_str());
                    return false;
                }
                off += (size_t) pt.n_bytes;
            }
            ggml_backend_tensor_set(it.tensor, staging.data(), 0, (size_t) it.total_bytes);
        }
    }

    // Cache host copy of optional per-expert down scales (e.g. Ora NVFP4 `ffn_down_exps.scale`, 512 B/layer!)
    int nvfp4_scaled_layers = 0;
    for (int i = 0; i < hp_.n_phys; ++i) {
        auto & L = layers[i];
        if (L.ffn_down_exps_s) {
            const size_t n_el = (size_t) ggml_nelements(L.ffn_down_exps_s);
            L.ffn_down_scale_host.resize(n_el);
            ggml_backend_tensor_get(L.ffn_down_exps_s, L.ffn_down_scale_host.data(), 0, n_el * sizeof(float));
            ++nvfp4_scaled_layers;
        }
    }

    std::printf("[usuzumi-infer] Loaded %zu resident tensors (%.2f MiB, packed Q=%d KV=%d QKV=%d, repacked=%d%s) onto %s (experts_resident=%s)\n",
        items.size(), (double) total_bytes / (1024.0 * 1024.0), packed_q_count, packed_kv_count, packed_qkv_count, repacked_count,
        nvfp4_scaled_layers > 0 ? ", nvfp4_scales=ON" : "",
        ggml_backend_name(backend), load_all_experts ? "ALL" : "STREAMED");
    return true;
}

void InklingModel::print_summary() const {
    uint64_t dense_bytes = 0, moe_bytes = 0;
    for (const auto & kv : locs_) {
        if (kv.first.find("_exps.weight") != std::string::npos) moe_bytes += kv.second.n_bytes;
        else dense_bytes += kv.second.n_bytes;
    }
    std::printf("=== Usuzumi GGUF Inspection ===\n");
    std::printf("  Model      : %s (%s)\n", hp_.model_name.c_str(), hp_.arch.c_str());
    std::printf("  Layers     : %d physical -> %d virtual (core [%d,%d) x %d passes, gate_rank=%d)\n",
        hp_.n_phys, hp_.n_layer, hp_.core_start, hp_.core_end, hp_.n_passes, hp_.gate_rank);
    std::printf("  Dims       : n_embd=%d, n_head=%d, n_head_kv=%d, head_dim=%d, n_ff_exp=%d\n",
        hp_.n_embd, hp_.n_head, hp_.n_head_kv, hp_.n_embd_head, hp_.n_ff_exp);
    std::printf("  Vocab      : unpadded=%d, padded=%d, tok_model=%s, pre=%s, tokens=%zu, merges=%zu, bos=%d, eos=%d\n",
        hp_.n_vocab_unpadded, hp_.n_vocab_padded, tok_model_type.c_str(), tok_pre_type.c_str(),
        vocab_tokens.size(), vocab_merges.size(), hp_.bos_id, hp_.eos_id);
    std::printf("  Attention  : SWA=%d, rel_len=%d, rel_ext=%d, qk_clip=%.3f, rel_clip=%.3f, log_floor=%d, log_alpha=%.4f\n",
        hp_.n_swa, hp_.n_relative, hp_.n_relative_extent, hp_.f_qk_clip, hp_.f_relative_clip,
        hp_.n_log_scale_floor, hp_.f_log_scale_alpha);
    std::printf("  MoE / SITU : n_expert=%d, top_k=%d, scale=%.4f, situ_beta=%.3f, situ_lin_beta=%.3f, softcap=%.3f\n",
        hp_.n_expert, hp_.n_expert_used, hp_.expert_weights_scale, hp_.situ_beta, hp_.situ_linear_beta,
        hp_.f_final_logit_softcapping);
    std::printf("  Footprint  : Dense+Router+Loop = %.2f MiB | 24L MoE Experts = %.2f MiB (%.2f GiB total)\n",
        dense_bytes / (1024.0 * 1024.0), moe_bytes / (1024.0 * 1024.0),
        (dense_bytes + moe_bytes) / (1024.0 * 1024.0 * 1024.0));
    auto it_gu = locs_.find("blk.0.ffn_gate_up_exps.weight");
    auto it_dn = locs_.find("blk.0.ffn_down_exps.weight");
    if (it_gu != locs_.end() && it_dn != locs_.end()) {
        double gu_e = (double) it_gu->second.n_bytes / hp_.n_expert / 1024.0;
        double dn_e = (double) it_dn->second.n_bytes / hp_.n_expert / 1024.0;
        std::printf("  Per-Expert : gate_up (%s) = %.1f KiB + down (%s) = %.1f KiB -> %.1f KiB/expert\n",
            ggml_type_name(it_gu->second.type), gu_e, ggml_type_name(it_dn->second.type), dn_e, gu_e + dn_e);
    }
    std::printf("  MoE dtypes (24L): ");
    for (int i = 0; i < hp_.n_phys; ++i) {
        auto g = locs_.find("blk." + std::to_string(i) + ".ffn_gate_up_exps.weight");
        auto d = locs_.find("blk." + std::to_string(i) + ".ffn_down_exps.weight");
        if (g != locs_.end() && d != locs_.end()) {
            std::printf("%d:%s/%s ", i, ggml_type_name(g->second.type), ggml_type_name(d->second.type));
        }
    }
    std::printf("\n");
    std::printf("  SWA pattern: ");
    for (int i = 0; i < hp_.n_phys; ++i) std::printf("%d", (int) hp_.is_swa_arr[i]);
    std::printf("\n");
}

} // namespace usuzumi
