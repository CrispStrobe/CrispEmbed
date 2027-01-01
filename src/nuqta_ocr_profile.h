#pragma once

// Structural checks for the upstream 0.8B and 4B split GGUF. Call only after the
// pinned file sizes and digests pass. No model allocation or inference here.
#include "gguf.h"
#include <string_view>
#include <cstdint>
#include <string>

namespace nuqta_ocr {
// The final NextN block is separate from the decoder. A periodic mask
// would miss the added full-attention layers in both OCR checkpoints.
struct profile {
    int width, intermediate, qkv, heads, vision_width, vision_layers, tensors;
    std::string_view recurrent;
    int layers() const { return static_cast<int>(recurrent.size()); }
};
constexpr profile small{ 1024, 3584, 6144, 16, 768, 12, 357, "11101110111001110111011100" };
constexpr profile large{ 2560, 9216, 8192, 32, 1024, 24, 463, "1110111011101110011101110111011100" };
constexpr int prediction_layers = 1;

inline bool match_u32(const gguf_context * g, const char * key, uint32_t expected) {
    const auto id = gguf_find_key(g, key);
    return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, id) == expected;
}

inline bool match_string(const gguf_context * g, const char * key, const std::string & expected) {
    const auto id = gguf_find_key(g, key);
    return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING && gguf_get_val_str(g, id) == expected;
}

inline bool shape(const gguf_context * g, const std::string & name, int64_t w, int64_t h = 1, int64_t c = 1,
                  int64_t n = 1) {
    const auto id = gguf_find_tensor(g, name.c_str());
    if (id < 0) return false;
    const auto * ne = gguf_get_tensor_ne(g, id);
    return ne[0] == w && ne[1] == h && ne[2] == c && ne[3] == n;
}

inline bool layer_map(const gguf_context * text, const profile & spec) {
    const int decoder_layers = spec.layers();
    const auto id = gguf_find_key(text, "qwen35.attention.recurrent_layers");
    if (id < 0 || gguf_get_kv_type(text, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(text, id) != GGUF_TYPE_BOOL ||
        gguf_get_arr_n(text, id) != spec.recurrent.size() + prediction_layers)
        return false;
    const auto * flags = static_cast<const uint8_t *>(gguf_get_arr_data(text, id));
    for (int i = 0; i < decoder_layers; ++i) {
        if (flags[i] != (spec.recurrent[i] == '1')) return false;
    }
    return flags[decoder_layers] == 0;
}

// Returns an empty string on success. Never feed the trailing NextN block
// into the causal decoder or infer the layer kind from the tensor count.
inline std::string check_pair(const gguf_context * text, const gguf_context * vision, const profile & spec = small) {
    const int decoder_layers = spec.layers(), dim = spec.width, vw = spec.vision_width;
    const auto mtp = "blk." + std::to_string(decoder_layers) + ".nextn.eh_proj.weight";
    if (!text || !vision) return "missing GGUF";
    if (!match_string(text, "general.architecture", "qwen35") || !match_string(text, "general.type", "model") ||
        !match_u32(text, "general.file_type", 15) || !match_u32(text, "qwen35.embedding_length", dim) ||
        !match_u32(text, "qwen35.block_count", decoder_layers + prediction_layers) ||
        !match_u32(text, "qwen35.nextn_predict_layers", prediction_layers) ||
        !match_u32(text, "tokenizer.ggml.eos_token_id", 248046) ||
        !match_u32(text, "tokenizer.ggml.padding_token_id", 248044) || !shape(text, "token_embd.weight", dim, 248320) ||
        !shape(text, "output_norm.weight", dim) || !shape(text, mtp, 2 * dim, dim) ||
        gguf_get_n_tensors(text) != spec.tensors)
        return "invalid Nuqta decoder";
    if (!layer_map(text, spec)) return "invalid Nuqta recurrent layer map";
    for (int i = 0; i < decoder_layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        const bool ok = spec.recurrent[i] == '1' ? shape(text, p + "attn_qkv.weight", dim, spec.qkv) &&
                                                       shape(text, p + "ssm_a", spec.heads) &&
                                                       shape(text, p + "ssm_conv1d.weight", 4, spec.qkv) &&
                                                       shape(text, p + "ssm_out.weight", spec.heads * 128, dim)
                                                 : shape(text, p + "attn_q.weight", dim, spec.heads * 256) &&
                                                       shape(text, p + "attn_k.weight", dim, spec.heads * 32) &&
                                                       shape(text, p + "attn_v.weight", dim, spec.heads * 32) &&
                                                       shape(text, p + "attn_output.weight", spec.heads * 128, dim);
        if (!ok || !shape(text, p + "ffn_down.weight", spec.intermediate, dim)) return "invalid " + p + "weights";
    }
    if (!match_string(vision, "general.architecture", "clip") || !match_string(vision, "general.type", "mmproj") ||
        !match_string(vision, "clip.projector_type", "qwen3vl_merger") || !match_u32(vision, "general.file_type", 1) ||
        !match_u32(vision, "clip.vision.block_count", spec.vision_layers) ||
        !match_u32(vision, "clip.vision.patch_size", 16) || !match_u32(vision, "clip.vision.spatial_merge_size", 2) ||
        !match_u32(vision, "clip.vision.projection_dim", dim) || !shape(vision, "v.patch_embd.weight", 16, 16, 3, vw) ||
        !shape(vision, "v.patch_embd.weight.1", 16, 16, 3, vw) || !shape(vision, "mm.0.weight", 4 * vw, 4 * vw) ||
        !shape(vision, "mm.2.weight", 4 * vw, dim) || gguf_get_n_tensors(vision) != 10 + 12 * spec.vision_layers)
        return "invalid Nuqta projector";
    for (int i = 0; i < spec.vision_layers; ++i) {
        const auto p = "v.blk." + std::to_string(i) + ".";
        if (!shape(vision, p + "attn_qkv.weight", vw, vw * 3)) return "invalid " + p + "weights";
    }
    return {};
}
} // namespace nuqta_ocr
