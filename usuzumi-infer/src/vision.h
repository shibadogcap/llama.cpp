#pragma once

#include "platform_io.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstdint>
#include <string>
#include <vector>

namespace usuzumi {

struct VisionHParams {
    int32_t n_embd           = 1024;
    int32_t n_ff             = 4096;
    int32_t n_layer          = 23;
    int32_t n_head           = 16;
    int32_t proj_dim         = 2304;
    int32_t image_size       = 640;
    int32_t patch_size       = 20;
    int32_t n_merge          = 2;
    int32_t max_image_tokens = 1024; // bounds huge inputs cleanly (up to 1280x1280)
    float   eps              = 1e-5f;
    float   rope_theta       = 10000.0f;
    float   image_mean[3]    = {0.5f, 0.5f, 0.5f};
    float   image_std[3]     = {0.5f, 0.5f, 0.5f};
};

// Native zero-libllama / zero-libmtmd Inkling-2-Mini ViT encoder (inkling2v):
//   - Direct pread GGUF loader (works with F16 / BF16 / F32 / Q8_0 mmproj on CUDA, Vulkan, Metal, CPU)
//   - Vertically packs attn_q + attn_k + attn_v into one QKV GEMM per layer
//   - Exact mtmd_graph_inkling2v parity: bilinear pos_embd resize, CLS token, 2D RoPE, LayerScale,
//     GELU-erf FFN, 2x2 patch merge permute, 2-layer projector MLP -> [proj_dim, n_img_tokens] F32!
class InklingVisionEncoder {
public:
    InklingVisionEncoder() = default;
    ~InklingVisionEncoder();

    InklingVisionEncoder(const InklingVisionEncoder &) = delete;
    InklingVisionEncoder & operator=(const InklingVisionEncoder &) = delete;

    bool load(const std::string & mmproj_path, ggml_backend_t backend);
    bool is_loaded() const { return weight_buf_ != nullptr; }
    const VisionHParams & hp() const { return hp_; }

    // Encode image file (PNG/JPEG/BMP/GIF/TGA/etc.) -> out_embd [n_tokens * proj_dim] F32
    bool encode_image_file(const std::string & image_path,
                           std::vector<float> & out_embd,
                           int32_t & out_n_tokens);

    // Encode raw encoded image bytes (e.g., base64-decoded PNG/JPEG from OpenAI image_url)
    bool encode_image_bytes(const uint8_t * data, size_t len,
                            std::vector<float> & out_embd,
                            int32_t & out_n_tokens);

    // Encode raw interleaved RGB uint8 pixels [H * W * 3]
    bool encode_rgb(const uint8_t * rgb, int32_t src_w, int32_t src_h,
                    std::vector<float> & out_embd,
                    int32_t & out_n_tokens);

private:
    struct ViTLayer {
        ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
        ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
        ggml_tensor * ls1_w = nullptr, * ls2_w = nullptr;
        // Vertically packed Q+K+V weights & bias when same dtype, else separate
        ggml_tensor * qkv_w = nullptr, * qkv_b = nullptr;
        ggml_tensor * q_w = nullptr, * q_b = nullptr;
        ggml_tensor * k_w = nullptr, * k_b = nullptr;
        ggml_tensor * v_w = nullptr, * v_b = nullptr;
        ggml_tensor * o_w = nullptr, * o_b = nullptr;
        ggml_tensor * ff_up_w = nullptr, * ff_up_b = nullptr;
        ggml_tensor * ff_dn_w = nullptr, * ff_dn_b = nullptr;
    };

    VisionHParams hp_;
    ggml_backend_t backend_ = nullptr;
    ggml_context * weight_ctx_ = nullptr;
    ggml_backend_buffer_t weight_buf_ = nullptr;
    ggml_gallocr_t alloc_ = nullptr;

    ggml_tensor * class_embd_     = nullptr;
    ggml_tensor * class_pos_embd_ = nullptr;
    ggml_tensor * patch_embd_     = nullptr;
    ggml_tensor * patch_bias_     = nullptr;
    ggml_tensor * pos_embd_       = nullptr;
    ggml_tensor * pre_ln_w_       = nullptr;
    ggml_tensor * pre_ln_b_       = nullptr;
    ggml_tensor * post_ln_w_      = nullptr;
    ggml_tensor * post_ln_b_      = nullptr;
    ggml_tensor * mm_1_w_         = nullptr;
    ggml_tensor * mm_1_b_         = nullptr;
    ggml_tensor * mm_2_w_         = nullptr;
    ggml_tensor * mm_2_b_         = nullptr;
    std::vector<ViTLayer> layers_;
};

} // namespace usuzumi
