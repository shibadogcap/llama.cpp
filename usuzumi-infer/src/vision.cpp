#include "vision.h"

#include "gguf.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace usuzumi {

namespace {

inline int32_t align_up(int32_t x, int32_t a) {
    return ((x + a - 1) / a) * a;
}

int32_t get_i32_opt(const gguf_context * ctx, const char * key, int32_t def_val) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, id);
        case GGUF_TYPE_UINT64: return (int32_t) gguf_get_val_u64(ctx, id);
        case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(ctx, id);
        default: return def_val;
    }
}

float get_f32_opt(const gguf_context * ctx, const char * key, float def_val) {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(ctx, id);
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT64) return (float) gguf_get_val_f64(ctx, id);
    return def_val;
}

// Bilinear RGB resize for oversized images exceeding max_pixels
void resize_rgb_bilinear(const uint8_t * src, int sw, int sh, std::vector<uint8_t> & dst, int dw, int dh) {
    dst.resize((size_t) dw * dh * 3);
    const float scale_x = (float) sw / (float) dw;
    const float scale_y = (float) sh / (float) dh;
    for (int y = 0; y < dh; ++y) {
        float fy = (y + 0.5f) * scale_y - 0.5f;
        int y0 = std::clamp((int) std::floor(fy), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = (x + 0.5f) * scale_x - 0.5f;
            int x0 = std::clamp((int) std::floor(fx), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float p00 = src[((size_t) y0 * sw + x0) * 3 + c];
                float p01 = src[((size_t) y0 * sw + x1) * 3 + c];
                float p10 = src[((size_t) y1 * sw + x0) * 3 + c];
                float p11 = src[((size_t) y1 * sw + x1) * 3 + c];
                float v = (p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy) +
                          (p10 * (1.0f - wx) + p11 * wx) * wy;
                dst[((size_t) y * dw + x) * 3 + c] = (uint8_t) std::clamp((int) std::lround(v), 0, 255);
            }
        }
    }
}

ggml_tensor * op_ln(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    x = ggml_norm(ctx, x, eps);
    if (w) x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

// Exact 2D RoPE matching mtmd-graph.cpp:631-678 (inkling2v: interleave_freq = false)
ggml_tensor * op_rope_2d(ggml_context * ctx, ggml_tensor * cur,
                         ggml_tensor * pos_w, ggml_tensor * pos_h, float freq_base) {
    const int64_t n_dim = cur->ne[0];
    cur = ggml_rope_ext(ctx, cur, pos_w, nullptr, n_dim / 2, 0, 0, freq_base,
                        1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    cur = ggml_rope_ext(ctx, cur, pos_h, nullptr, n_dim / 2, 0, 0, freq_base,
                        1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    cur = ggml_rope_set_offset(cur, n_dim / 2);
    return cur;
}

} // namespace

InklingVisionEncoder::~InklingVisionEncoder() {
    if (alloc_)      { ggml_gallocr_free(alloc_); alloc_ = nullptr; }
    if (weight_buf_) { ggml_backend_buffer_free(weight_buf_); weight_buf_ = nullptr; }
    if (weight_ctx_) { ggml_free(weight_ctx_); weight_ctx_ = nullptr; }
}

bool InklingVisionEncoder::load(const std::string & mmproj_path, ggml_backend_t backend) {
    backend_ = backend;
    DirectFileReader reader;
    if (!reader.open(mmproj_path, false)) {
        std::fprintf(stderr, "usuzumi-vision: failed to open mmproj '%s'\n", mmproj_path.c_str());
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(mmproj_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        std::fprintf(stderr, "usuzumi-vision: failed to parse GGUF '%s'\n", mmproj_path.c_str());
        return false;
    }

    const uint64_t data_off = gguf_get_data_offset(gctx);
    hp_.proj_dim   = get_i32_opt(gctx, "clip.vision.projection_dim", 2304);
    hp_.image_size = get_i32_opt(gctx, "clip.vision.image_size", 640);
    hp_.patch_size = get_i32_opt(gctx, "clip.vision.patch_size", 20);
    hp_.n_embd     = get_i32_opt(gctx, "clip.vision.embedding_length", 1024);
    hp_.n_ff       = get_i32_opt(gctx, "clip.vision.feed_forward_length", 4096);
    hp_.n_layer    = get_i32_opt(gctx, "clip.vision.block_count", 23);
    hp_.n_head     = get_i32_opt(gctx, "clip.vision.attention.head_count", 16);
    hp_.n_merge    = get_i32_opt(gctx, "clip.vision.spatial_merge_size", 2);
    hp_.eps        = get_f32_opt(gctx, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    hp_.rope_theta = 10000.0f;

    int64_t km = gguf_find_key(gctx, "clip.vision.image_mean");
    if (km >= 0 && gguf_get_arr_n(gctx, km) >= 3) {
        const float * p = static_cast<const float *>(gguf_get_arr_data(gctx, km));
        for (int c = 0; c < 3; ++c) hp_.image_mean[c] = p[c];
    }
    int64_t ks = gguf_find_key(gctx, "clip.vision.image_std");
    if (ks >= 0 && gguf_get_arr_n(gctx, ks) >= 3) {
        const float * p = static_cast<const float *>(gguf_get_arr_data(gctx, ks));
        for (int c = 0; c < 3; ++c) hp_.image_std[c] = p[c];
    }

    struct VLoc {
        ggml_type type;
        int32_t n_dims;
        int64_t ne[4];
        uint64_t offset;
        uint64_t nbytes;
    };
    std::unordered_map<std::string, VLoc> locs;
    const int64_t nt = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t) continue;
        VLoc loc;
        loc.type = t->type;
        loc.n_dims = ggml_n_dims(t);
        for (int d = 0; d < 4; ++d) loc.ne[d] = t->ne[d];
        loc.offset = data_off + gguf_get_tensor_offset(gctx, i);
        loc.nbytes = ggml_nbytes(t);
        locs[name] = loc;
    }
    gguf_free(gctx);
    ggml_free(meta_ctx);

    weight_ctx_ = ggml_init({ ggml_tensor_overhead() * (size_t)(nt + 64), nullptr, true });

    struct LoadItem {
        ggml_tensor * tensor;
        std::vector<VLoc> parts;
        uint64_t total_bytes = 0;
    };
    std::vector<LoadItem> items;
    items.reserve((size_t) nt);

    auto make_t = [&](const std::string & name, bool req = true) -> ggml_tensor * {
        auto it = locs.find(name);
        if (it == locs.end()) {
            if (req) {
                std::fprintf(stderr, "usuzumi-vision: missing required tensor '%s'\n", name.c_str());
                return nullptr;
            }
            return nullptr;
        }
        const VLoc & lc = it->second;
        ggml_tensor * t = ggml_new_tensor(weight_ctx_, lc.type, lc.n_dims, lc.ne);
        ggml_set_name(t, name.c_str());
        items.push_back({t, {lc}, lc.nbytes});
        return t;
    };

    class_embd_     = make_t("v.class_embd");
    class_pos_embd_ = make_t("v.class_position_embd.weight");
    patch_embd_     = make_t("v.patch_embd.weight");
    patch_bias_     = make_t("v.patch_embd.bias", false);
    pos_embd_       = make_t("v.position_embd.weight");
    pre_ln_w_       = make_t("v.pre_ln.weight");
    pre_ln_b_       = make_t("v.pre_ln.bias");
    post_ln_w_      = make_t("v.post_ln.weight", false);
    post_ln_b_      = make_t("v.post_ln.bias", false);
    mm_1_w_         = make_t("mm.1.weight");
    mm_1_b_         = make_t("mm.1.bias", false);
    mm_2_w_         = make_t("mm.2.weight");
    mm_2_b_         = make_t("mm.2.bias", false);
    if (!class_embd_ || !class_pos_embd_ || !patch_embd_ || !pos_embd_ || !mm_1_w_ || !mm_2_w_) {
        return false;
    }

    layers_.resize((size_t) hp_.n_layer);
    int packed_qkv = 0;
    for (int il = 0; il < hp_.n_layer; ++il) {
        auto & L = layers_[il];
        const std::string b = "v.blk." + std::to_string(il) + ".";
        L.ln1_w   = make_t(b + "ln1.weight");
        L.ln1_b   = make_t(b + "ln1.bias");
        L.ln2_w   = make_t(b + "ln2.weight");
        L.ln2_b   = make_t(b + "ln2.bias");
        L.ls1_w   = make_t(b + "ls1.weight", false);
        L.ls2_w   = make_t(b + "ls2.weight", false);
        L.o_w     = make_t(b + "attn_out.weight");
        L.o_b     = make_t(b + "attn_out.bias", false);
        L.ff_up_w = make_t(b + "ffn_up.weight");
        L.ff_up_b = make_t(b + "ffn_up.bias", false);
        L.ff_dn_w = make_t(b + "ffn_down.weight");
        L.ff_dn_b = make_t(b + "ffn_down.bias", false);

        // Vertically pack attn_q + attn_k + attn_v into ONE QKV projection (3 GEMMs -> 1 GEMM!)
        auto iq = locs.find(b + "attn_q.weight");
        auto ik = locs.find(b + "attn_k.weight");
        auto iv = locs.find(b + "attn_v.weight");
        if (iq != locs.end() && ik != locs.end() && iv != locs.end() &&
            iq->second.type == ik->second.type && iq->second.type == iv->second.type &&
            iq->second.ne[0] == ik->second.ne[0] && iq->second.ne[0] == iv->second.ne[0]) {
            int64_t rows = iq->second.ne[1] + ik->second.ne[1] + iv->second.ne[1];
            uint64_t nb  = iq->second.nbytes + ik->second.nbytes + iv->second.nbytes;
            L.qkv_w = ggml_new_tensor_2d(weight_ctx_, iq->second.type, iq->second.ne[0], rows);
            ggml_set_name(L.qkv_w, (b + "attn_qkv.weight").c_str());
            items.push_back({L.qkv_w, {iq->second, ik->second, iv->second}, nb});

            auto iqb = locs.find(b + "attn_q.bias");
            auto ikb = locs.find(b + "attn_k.bias");
            auto ivb = locs.find(b + "attn_v.bias");
            if (iqb != locs.end() && ikb != locs.end() && ivb != locs.end() &&
                iqb->second.type == ikb->second.type && iqb->second.type == ivb->second.type) {
                int64_t brows = iqb->second.ne[0] + ikb->second.ne[0] + ivb->second.ne[0];
                uint64_t bnb  = iqb->second.nbytes + ikb->second.nbytes + ivb->second.nbytes;
                L.qkv_b = ggml_new_tensor_1d(weight_ctx_, iqb->second.type, brows);
                ggml_set_name(L.qkv_b, (b + "attn_qkv.bias").c_str());
                items.push_back({L.qkv_b, {iqb->second, ikb->second, ivb->second}, bnb});
            }
            ++packed_qkv;
        } else {
            L.q_w = make_t(b + "attn_q.weight"); L.q_b = make_t(b + "attn_q.bias", false);
            L.k_w = make_t(b + "attn_k.weight"); L.k_b = make_t(b + "attn_k.bias", false);
            L.v_w = make_t(b + "attn_v.weight"); L.v_b = make_t(b + "attn_v.bias", false);
        }
    }

    weight_buf_ = ggml_backend_alloc_ctx_tensors(weight_ctx_, backend_);
    if (!weight_buf_) {
        std::fprintf(stderr, "usuzumi-vision: failed to allocate vision weight buffer\n");
        return false;
    }

    size_t max_b = 0;
    uint64_t total_b = 0;
    for (const auto & it : items) {
        max_b = std::max<size_t>(max_b, (size_t) it.total_bytes);
        total_b += it.total_bytes;
    }
    const bool is_host = ggml_backend_buffer_is_host(weight_buf_);
    std::vector<uint8_t> staging(is_host ? 0 : max_b);

    for (const auto & it : items) {
        uint8_t * dst = is_host ? static_cast<uint8_t *>(it.tensor->data) : staging.data();
        size_t off = 0;
        for (const auto & pt : it.parts) {
            if (!reader.pread_exact(dst + off, (size_t) pt.nbytes, pt.offset)) {
                std::fprintf(stderr, "usuzumi-vision: pread failed\n");
                return false;
            }
            off += (size_t) pt.nbytes;
        }
        if (!is_host) {
            ggml_backend_tensor_set(it.tensor, staging.data(), 0, (size_t) it.total_bytes);
        }
    }

    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    std::printf("[usuzumi-vision] Loaded inkling2v mmproj (%dL ViT, %.2f MiB, packed QKV=%d, patch=%d, merge=%d -> dim=%d) onto %s\n",
        hp_.n_layer, (double) total_b / (1024.0 * 1024.0), packed_qkv,
        hp_.patch_size, hp_.n_merge, hp_.proj_dim, ggml_backend_name(backend_));
    return true;
}

bool InklingVisionEncoder::encode_image_file(const std::string & image_path,
                                             std::vector<float> & out_embd,
                                             int32_t & out_n_tokens) {
    int w = 0, h = 0, c = 0;
    uint8_t * rgb = stbi_load(image_path.c_str(), &w, &h, &c, 3);
    if (!rgb) {
        std::fprintf(stderr, "usuzumi-vision: failed to decode image '%s': %s\n", image_path.c_str(), stbi_failure_reason());
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_embd, out_n_tokens);
    stbi_image_free(rgb);
    return ok;
}

bool InklingVisionEncoder::encode_image_bytes(const uint8_t * data, size_t len,
                                              std::vector<float> & out_embd,
                                              int32_t & out_n_tokens) {
    int w = 0, h = 0, c = 0;
    uint8_t * rgb = stbi_load_from_memory(data, (int) len, &w, &h, &c, 3);
    if (!rgb) {
        std::fprintf(stderr, "usuzumi-vision: failed to decode in-memory image: %s\n", stbi_failure_reason());
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_embd, out_n_tokens);
    stbi_image_free(rgb);
    return ok;
}

bool InklingVisionEncoder::encode_rgb(const uint8_t * rgb, int32_t src_w, int32_t src_h,
                                      std::vector<float> & out_embd,
                                      int32_t & out_n_tokens) {
    if (!is_loaded() || !rgb || src_w <= 0 || src_h <= 0) return false;
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    // 1) Exact inkling2v preprocessing (matches mtmd-image.cpp:2152-2189):
    //    - Downscale preserving aspect ratio ONLY if aligned pixels exceed max_pixels
    //    - Pad bottom/right to align = patch_size * n_merge with -1.0f
    //    - Normalize: (pixel - mean*255) / (std*255), store as planar CHW [W, H, 3]
    const int32_t align = hp_.patch_size * hp_.n_merge;
    const int64_t max_pixels = (int64_t) hp_.max_image_tokens * align * align;

    int32_t cur_w = src_w, cur_h = src_h;
    std::vector<uint8_t> resized;
    const uint8_t * src_ptr = rgb;
    if ((int64_t) align_up(cur_w, align) * align_up(cur_h, align) > max_pixels) {
        double scale = std::sqrt((double) max_pixels / ((double) cur_w * cur_h));
        cur_w = std::max(align, (int32_t) std::floor(cur_w * scale / align) * align);
        cur_h = std::max(align, (int32_t) std::floor(cur_h * scale / align) * align);
        resize_rgb_bilinear(rgb, src_w, src_h, resized, cur_w, cur_h);
        src_ptr = resized.data();
    }

    const int32_t W = align_up(cur_w, align);
    const int32_t H = align_up(cur_h, align);
    const int32_t grid_w = W / hp_.patch_size;
    const int32_t grid_h = H / hp_.patch_size;
    const int32_t n_patches = grid_w * grid_h;
    const int32_t n_pos = n_patches + 1; // +1 CLS token
    const int32_t out_w = grid_w / hp_.n_merge;
    const int32_t out_h = grid_h / hp_.n_merge;
    out_n_tokens = out_w * out_h;

    // Planar [W, H, 3] F32 normalized input
    const size_t plane = (size_t) W * H;
    std::vector<float> inp_raw(plane * 3);
    float mean255[3], inv_std255[3];
    for (int c = 0; c < 3; ++c) {
        mean255[c]    = hp_.image_mean[c] * 255.0f;
        inv_std255[c] = 1.0f / (hp_.image_std[c] * 255.0f);
    }
    for (int c = 0; c < 3; ++c) {
        float pad_val = (-1.0f - mean255[c]) * inv_std255[c];
        std::fill(inp_raw.begin() + c * plane, inp_raw.begin() + (c + 1) * plane, pad_val);
    }
    for (int y = 0; y < cur_h; ++y) {
        for (int x = 0; x < cur_w; ++x) {
            const size_t sidx = ((size_t) y * cur_w + x) * 3;
            const size_t didx = (size_t) y * W + x;
            for (int c = 0; c < 3; ++c) {
                inp_raw[c * plane + didx] = ((float) src_ptr[sidx + c] - mean255[c]) * inv_std255[c];
            }
        }
    }

    // 2D RoPE positions (CLS = 0, patches = 1-indexed)
    std::vector<int32_t> pos_w_host;
    std::vector<int32_t> pos_h_host;
    pos_w_host.reserve((size_t) n_pos);
    pos_h_host.reserve((size_t) n_pos);
    pos_w_host.push_back(0);
    pos_h_host.push_back(0);
    for (int y = 0; y < grid_h; ++y) {
        for (int x = 0; x < grid_w; ++x) {
            pos_w_host.push_back(x + 1);
            pos_h_host.push_back(y + 1);
        }
    }

    // 2) Build exact mtmd_graph_inkling2v computation graph
    const size_t max_nodes = 4096;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true });
    ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, max_nodes, false);

    ggml_tensor * inp_t   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, 3, 1);
    ggml_tensor * pos_w_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos);
    ggml_tensor * pos_h_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos);
    ggml_set_input(inp_t);
    ggml_set_input(pos_w_t);
    ggml_set_input(pos_h_t);

    // Patch embedding Conv2D -> [n_embd, n_patches]
    ggml_tensor * cur = ggml_conv_2d(ctx, patch_embd_, inp_t, hp_.patch_size, hp_.patch_size, 0, 0, 1, 1);
    cur = ggml_reshape_2d(ctx, cur, n_patches, hp_.n_embd);
    cur = ggml_cont(ctx, ggml_transpose(ctx, cur)); // [n_embd, n_patches]
    if (patch_bias_) cur = ggml_add(ctx, cur, patch_bias_);

    // Bilinear resize learned position embeddings if grid differs from native 32x32
    ggml_tensor * pe = pos_embd_;
    const int32_t n_per_side = (int32_t) std::lround(std::sqrt((double) pe->ne[1]));
    if (grid_w != n_per_side || grid_h != n_per_side) {
        pe = ggml_reshape_3d(ctx, pe, hp_.n_embd, n_per_side, n_per_side);
        pe = ggml_permute(ctx, pe, 2, 0, 1, 3); // [n_per_side, n_per_side, n_embd]
        pe = ggml_interpolate(ctx, pe, grid_w, grid_h, hp_.n_embd, 1, GGML_SCALE_MODE_BILINEAR);
        pe = ggml_permute(ctx, pe, 1, 2, 0, 3); // [n_embd, grid_w, grid_h]
        pe = ggml_cont_2d(ctx, pe, hp_.n_embd, n_patches);
    }
    cur = ggml_add(ctx, cur, pe);

    // Prepend CLS token: (class_embd + class_pos_embd)
    ggml_tensor * cls = ggml_reshape_2d(ctx, ggml_add(ctx, class_embd_, class_pos_embd_), hp_.n_embd, 1);
    cur = ggml_concat(ctx, cls, cur, 1); // [n_embd, n_pos]

    if (pre_ln_w_) {
        cur = op_ln(ctx, cur, pre_ln_w_, pre_ln_b_, hp_.eps);
    }

    const int64_t d_head = hp_.n_embd / hp_.n_head;
    const float kq_scale = 1.0f / std::sqrt((float) d_head);
    const bool use_fa = (backend_ != nullptr) && !ggml_backend_buffer_is_host(weight_buf_);

    for (int il = 0; il < hp_.n_layer; ++il) {
        const auto & L = layers_[il];
        ggml_tensor * inpL = cur;
        ggml_tensor * h = op_ln(ctx, cur, L.ln1_w, L.ln1_b, hp_.eps);

        ggml_tensor * Q = nullptr, * K = nullptr, * V = nullptr;
        if (L.qkv_w) {
            ggml_tensor * qkv = ggml_mul_mat(ctx, L.qkv_w, h);
            if (L.qkv_b) qkv = ggml_add(ctx, qkv, L.qkv_b);
            Q = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_head, hp_.n_head, n_pos,
                                            ggml_row_size(qkv->type, d_head), qkv->nb[1], 0));
            K = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_head, hp_.n_head, n_pos,
                                            ggml_row_size(qkv->type, d_head), qkv->nb[1],
                                            ggml_row_size(qkv->type, hp_.n_embd)));
            V = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_head, hp_.n_head, n_pos,
                                            ggml_row_size(qkv->type, d_head), qkv->nb[1],
                                            ggml_row_size(qkv->type, 2 * hp_.n_embd)));
        } else {
            Q = ggml_mul_mat(ctx, L.q_w, h); if (L.q_b) Q = ggml_add(ctx, Q, L.q_b);
            K = ggml_mul_mat(ctx, L.k_w, h); if (L.k_b) K = ggml_add(ctx, K, L.k_b);
            V = ggml_mul_mat(ctx, L.v_w, h); if (L.v_b) V = ggml_add(ctx, V, L.v_b);
            Q = ggml_reshape_3d(ctx, Q, d_head, hp_.n_head, n_pos);
            K = ggml_reshape_3d(ctx, K, d_head, hp_.n_head, n_pos);
            V = ggml_reshape_3d(ctx, V, d_head, hp_.n_head, n_pos);
        }

        // 2D RoPE on Q and K
        Q = op_rope_2d(ctx, Q, pos_w_t, pos_h_t, hp_.rope_theta);
        K = op_rope_2d(ctx, K, pos_w_t, pos_h_t, hp_.rope_theta);

        ggml_tensor * Qp = ggml_permute(ctx, Q, 0, 2, 1, 3); // [d_head, n_pos, n_head]
        ggml_tensor * Kp = ggml_permute(ctx, K, 0, 2, 1, 3);
        ggml_tensor * attn = nullptr;
        if (use_fa) {
            ggml_tensor * Vp = ggml_permute(ctx, V, 0, 2, 1, 3);
            attn = ggml_flash_attn_ext(ctx, Qp, ggml_cast(ctx, Kp, GGML_TYPE_F16), ggml_cast(ctx, Vp, GGML_TYPE_F16),
                                       nullptr, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(ctx, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
        } else {
            ggml_tensor * Vp = ggml_cont(ctx, ggml_permute(ctx, V, 1, 2, 0, 3));
            ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, Kp, Qp), nullptr, kq_scale, 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(ctx, Vp, kq);
            attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hp_.n_embd, n_pos);
        }

        attn = ggml_mul_mat(ctx, L.o_w, attn);
        if (L.o_b) attn = ggml_add(ctx, attn, L.o_b);
        if (L.ls1_w) attn = ggml_mul(ctx, attn, L.ls1_w);
        inpL = ggml_add(ctx, inpL, attn);

        // FFN (GELU-erf + LayerScale2)
        ggml_tensor * fh = op_ln(ctx, inpL, L.ln2_w, L.ln2_b, hp_.eps);
        fh = ggml_mul_mat(ctx, L.ff_up_w, fh);
        if (L.ff_up_b) fh = ggml_add(ctx, fh, L.ff_up_b);
        fh = ggml_gelu_erf(ctx, fh);
        fh = ggml_mul_mat(ctx, L.ff_dn_w, fh);
        if (L.ff_dn_b) fh = ggml_add(ctx, fh, L.ff_dn_b);
        if (L.ls2_w) fh = ggml_mul(ctx, fh, L.ls2_w);
        cur = ggml_add(ctx, inpL, fh);
    }

    if (post_ln_w_) {
        cur = op_ln(ctx, cur, post_ln_w_, post_ln_b_, hp_.eps);
    }

    // Remove CLS token -> [n_embd, n_patches]
    cur = ggml_view_2d(ctx, cur, hp_.n_embd, n_patches, cur->nb[1], cur->nb[1]);

    // 2x2 patch merge permute (exact match to mtmd-graph.cpp:718-747)
    const int32_t sf = hp_.n_merge;
    cur = ggml_cont(ctx, cur);
    cur = ggml_reshape_3d(ctx, cur, hp_.n_embd, grid_w, grid_h);
    cur = ggml_reshape_3d(ctx, cur, hp_.n_embd * sf, grid_w / sf, grid_h);
    cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
    cur = ggml_cont_3d(ctx, cur, hp_.n_embd * sf * sf, grid_h / sf, grid_w / sf);
    cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
    cur = ggml_cont_2d(ctx, cur, hp_.n_embd * sf * sf, out_n_tokens);

    // 2-layer projector MLP: mm.1 -> GELU-erf -> mm.2 -> [proj_dim (2304), out_n_tokens]
    cur = ggml_mul_mat(ctx, mm_1_w_, cur);
    if (mm_1_b_) cur = ggml_add(ctx, cur, mm_1_b_);
    cur = ggml_gelu_erf(ctx, cur);
    cur = ggml_mul_mat(ctx, mm_2_w_, cur);
    if (mm_2_b_) cur = ggml_add(ctx, cur, mm_2_b_);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    if (!ggml_gallocr_alloc_graph(alloc_, gf)) {
        std::fprintf(stderr, "usuzumi-vision: ggml_gallocr_alloc_graph failed\n");
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(inp_t,   inp_raw.data(),    0, inp_raw.size() * sizeof(float));
    ggml_backend_tensor_set(pos_w_t, pos_w_host.data(), 0, pos_w_host.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pos_h_t, pos_h_host.data(), 0, pos_h_host.size() * sizeof(int32_t));

    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "usuzumi-vision: ViT graph compute failed\n");
        ggml_free(ctx);
        return false;
    }

    out_embd.resize((size_t) out_n_tokens * hp_.proj_dim);
    ggml_backend_tensor_get(cur, out_embd.data(), 0, out_embd.size() * sizeof(float));
    ggml_free(ctx);

    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("[usuzumi-vision] Encoded %dx%d -> %dx%d (%d image tokens, dim=%d) in %.1f ms\n",
        src_w, src_h, W, H, out_n_tokens, hp_.proj_dim, ms);
    return true;
}

} // namespace usuzumi
