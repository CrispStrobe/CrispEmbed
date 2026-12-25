#include "qwen35_ocr.h"
#include "qwen35_image_bounds.h"
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
#include "../tests/qwen35_parity.h"
#endif
#include "qwen35_frontend.h"
#include "qwen35_decoder.h"
#include "qwen35_graph_kv_decoder.h"
#include "qwen35_ocr_gpu.h"
#include "core/generation_bounds.h"
#include "qwen35_positions.h"
#include "qwen35_vision.h"
#include "qwen35_math.h"
#include "qwen35_profile.h"
#include "qwen35_weight_cache.h"
#include "core/env_gate.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <memory>
#include <string>
#include <vector>
// Provided by image_preprocess.cpp when integrated into the main library.
extern "C" {
int stbi_info(const char *, int *, int *, int *);
unsigned char * stbi_load(const char *, int *, int *, int *, int);
void stbi_image_free(void *);
}
struct qwen35_ocr_context {
    ggml_backend_t backend = nullptr;
    core_gguf::WeightLoad loaded;
    qwen35_ocr::frontend_tokenizer tokenizer;
    qwen35_ocr::decoder_weights decoder;
    qwen35_ocr::vision_weights vision;
    qwen35_ocr::attention_config attention_cfg;
    qwen35_ocr::vision_config vision_cfg;
    qwen35_ocr::converted_weight_cache weights_cache;
    // Default-on CRISPEMBED_QWEN35_OCR_GRAPH_DECODER (bound at init; =0 off): one ggml graph per call
    // with persistent KV / delta-net state instead of decoder_cpu's per-step conversion.
    std::unique_ptr<qwen35_ocr::graph_kv_decoder> graph_kv;
    // Opt-in CRISPEMBED_QWEN35_OCR_GPU (bound at init): vision and decoder as standard-ggml-op
    // graphs on the preferred backend (GPU when available). Takes precedence over graph_kv.
    std::unique_ptr<qwen35_ocr::ggml_pipeline> pipeline;
    int threads = 1, max_tokens = 2048;
    std::string text, error;
    std::vector<int> ids;
    std::vector<float> confidences;
    qwen35_ocr_stop stop = QWEN35_OCR_NONE;
    qwen35_ocr_logit_observer logit_observer = nullptr;
    void * logit_observer_user = nullptr;
    qwen35_ocr_stage_observer stage_observer = nullptr;
    void * stage_observer_user = nullptr;
    ~qwen35_ocr_context() {
        pipeline.reset();
        graph_kv.reset();
        weights_cache.clear();
        core_gguf::free_weights(loaded);
        if (backend) ggml_backend_free(backend);
    }
    void clear() {
        text.clear();
        error.clear();
        ids.clear();
        confidences.clear();
        stop = QWEN35_OCR_NONE;
    }
    const char * fail(const char * message) noexcept {
        clear();
        stop = QWEN35_OCR_ERROR;
        try {
            error = message;
        } catch (...) {
        }
        return nullptr;
    }
};
namespace {
bool inference_enabled(const qwen35_ocr_context & c) {
    if (c.tokenizer.lector_size())
        return core_env::on("CRISPEMBED_QWEN35_OCR") && core_env::on("CRISPEMBED_LECTOR_OCR");
    if (c.tokenizer.is_medusa02())
        return core_env::on("CRISPEMBED_QWEN35_OCR") && core_env::on("CRISPEMBED_MEDUSA_HTR");
    if (c.tokenizer.is_xiaomi0())
        return core_env::on("CRISPEMBED_QWEN35_OCR") && core_env::on("CRISPEMBED_XIAOMI_OCR0_FRONTEND") &&
               core_env::on("CRISPEMBED_XIAOMI_OCR0_INFERENCE");
    if (c.tokenizer.is_ovisocr3())
        return core_env::on("CRISPEMBED_QWEN35_OCR") && core_env::on("CRISPEMBED_OVISOCR3_FRONTEND") &&
               core_env::on("CRISPEMBED_OVISOCR3_INFERENCE");
    return core_env::on("CRISPEMBED_QWEN35_OCR") &&
           (!c.tokenizer.is_ovisocr2() ||
            (core_env::on("CRISPEMBED_OVISOCR2_FRONTEND") && core_env::on("CRISPEMBED_OVISOCR2_INFERENCE")));
}
bool shape(ggml_tensor * t, int x, int y = 1, int z = 1) {
    return t && t->ne[0] == x && t->ne[1] == y && t->ne[2] == z && t->ne[3] == 1 &&
           ((t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) ||
            (y > 1 && z == 1 && qwen35_ocr::matrix_type_supported(t)));
}
bool map_dense_weights(const core_gguf::tensor_map & tensors, qwen35_ocr_context & c) {
    c.decoder = {};
    c.vision = {};
    c.attention_cfg = {};
    c.vision_cfg = {};
    auto get = [&](const std::string & name) { return core_gguf::try_get(tensors, name.c_str()); };
    c.decoder.embedding = get("l.embed_tokens.weight");
    c.decoder.norm = get("l.norm.weight");
    c.decoder.head = get("lm_head.weight");
    if (!c.decoder.head) c.decoder.head = c.decoder.embedding;
    const bool small = c.tokenizer.lector_size() == 2;
    for (int i = 0; i < (small ? 24 : 32); ++i) {
        const auto prefix = "l.layers." + std::to_string(i) + ".";
        auto field = [&](const char * name) { return get(prefix + name); };
        qwen35_ocr::decoder_layer_weights w;
        w.full_attention = i % 4 == 3;
        w.input_norm = field("input_layernorm.weight");
        w.post_norm = field("post_attention_layernorm.weight");
        w.gate = field("mlp.gate_proj.weight");
        w.up = field("mlp.up_proj.weight");
        w.down = field("mlp.down_proj.weight");
        if (w.full_attention) {
            w.attention = { field("self_attn.q_proj.weight"), field("self_attn.k_proj.weight"),
                            field("self_attn.v_proj.weight"), field("self_attn.o_proj.weight"),
                            field("self_attn.q_norm.weight"), field("self_attn.k_norm.weight") };
        } else {
            w.linear = { field("linear_attn.in_proj_qkv.weight"),
                         field("linear_attn.in_proj_z.weight"),
                         field("linear_attn.in_proj_a.weight"),
                         field("linear_attn.in_proj_b.weight"),
                         field("linear_attn.out_proj.weight"),
                         field("linear_attn.conv1d.weight"),
                         field("linear_attn.A_log"),
                         field("linear_attn.dt_bias"),
                         field("linear_attn.norm.weight") };
        }
        c.decoder.layers.push_back(w);
    }
    c.attention_cfg.query_heads = small ? 8 : 16;
    c.attention_cfg.kv_heads = small ? 2 : 4;
    c.attention_cfg.head_dim = 256;
    c.attention_cfg.rotary_dim = 64;

    c.vision.patch = get("v.patch_embed.proj.weight");
    c.vision.patch_bias = get("v.patch_embed.proj.bias");
    c.vision.position = get("v.pos_embed.weight");
    c.vision.merger_norm = get("v.merger.norm.weight");
    c.vision.merger_norm_bias = get("v.merger.norm.bias");
    c.vision.merger_up = get("v.merger.linear_fc1.weight");
    c.vision.merger_up_bias = get("v.merger.linear_fc1.bias");
    c.vision.merger_down = get("v.merger.linear_fc2.weight");
    c.vision.merger_down_bias = get("v.merger.linear_fc2.bias");
    for (int i = 0; i < 24; ++i) {
        const auto prefix = "v.blocks." + std::to_string(i) + ".";
        auto field = [&](const char * name) { return get(prefix + name); };
        c.vision.layers.push_back({ field("norm1.weight"), field("norm1.bias"), field("norm2.weight"),
                                    field("norm2.bias"), field("attn.qkv.weight"), field("attn.qkv.bias"),
                                    field("attn.proj.weight"), field("attn.proj.bias"), field("mlp.linear_fc1.weight"),
                                    field("mlp.linear_fc1.bias"), field("mlp.linear_fc2.weight"),
                                    field("mlp.linear_fc2.bias") });
    }
    c.vision_cfg.width = 1024;
    c.vision_cfg.heads = 16;
    c.vision_cfg.intermediate = 4096;
    c.vision_cfg.output = small ? 2048 : 2560;
    c.vision_cfg.lector_page = c.tokenizer.lector_size() != 0;
    return true;
}
bool valid_weights(const qwen35_ocr_context & c) {
    if (c.tokenizer.is_medusa02() || c.tokenizer.lector_size()) {
        const bool small = c.tokenizer.lector_size() == 2;
        const int width = small ? 2048 : 2560, ffn = small ? 6144 : 9216;
        const int q = small ? 2048 : 4096, kv = small ? 512 : 1024;
        const int heads = small ? 16 : 32, channels = 4096 + heads * 128;
        const auto & d = c.decoder;
        const auto & v = c.vision;
        if (c.loaded.tensors.size() != (small ? 617u : 723u) || d.layers.size() != (small ? 24u : 32u) ||
            v.layers.size() != 24 || !shape(d.embedding, width, 248320) || d.head != d.embedding ||
            !shape(d.norm, width) || !shape(v.patch, 1536, 1024) || !shape(v.patch_bias, 1024) ||
            !shape(v.position, 1024, 2304) || !shape(v.merger_norm, 1024) || !shape(v.merger_norm_bias, 1024) ||
            !shape(v.merger_up, 4096, 4096) || !shape(v.merger_up_bias, 4096) || !shape(v.merger_down, 4096, width) ||
            !shape(v.merger_down_bias, width))
            return false;
        for (const auto & l : d.layers) {
            if (!shape(l.input_norm, width) || !shape(l.post_norm, width) || !shape(l.gate, width, ffn) ||
                !shape(l.up, width, ffn) || !shape(l.down, ffn, width))
                return false;
            if (l.full_attention) {
                const auto & a = l.attention;
                if (!shape(a.q, width, 2 * q) || !shape(a.k, width, kv) || !shape(a.v, width, kv) ||
                    !shape(a.out, q, width) || !shape(a.q_norm, 256) || !shape(a.k_norm, 256))
                    return false;
            } else {
                const auto & a = l.linear;
                if (!shape(a.qkv, width, channels) || !shape(a.z, width, q) || !shape(a.a, width, heads) ||
                    !shape(a.b, width, heads) || !shape(a.out, q, width) || !shape(a.conv, 4, 1, channels) ||
                    !shape(a.a_log, heads) || !shape(a.dt_bias, heads) || !shape(a.norm, 128))
                    return false;
            }
        }
        for (const auto & a : v.layers)
            if (!shape(a.norm1, 1024) || !shape(a.norm1_bias, 1024) || !shape(a.norm2, 1024) ||
                !shape(a.norm2_bias, 1024) || !shape(a.qkv, 1024, 3072) || !shape(a.qkv_bias, 3072) ||
                !shape(a.out, 1024, 1024) || !shape(a.out_bias, 1024) || !shape(a.up, 1024, 4096) ||
                !shape(a.up_bias, 4096) || !shape(a.down, 4096, 1024) || !shape(a.down_bias, 1024))
                return false;
        return true;
    }
    if (c.tokenizer.is_xiaomi0())
        for (const auto & item : c.loaded.tensors)
            if (item.second->type != GGML_TYPE_F32 && item.second->type != GGML_TYPE_F16) return false;
    const auto & d = c.decoder;
    const auto & v = c.vision;
    if (c.loaded.tensors.size() != 473 || d.layers.size() != 24 || v.layers.size() != 12 ||
        !shape(d.embedding, 1024, 248320) || d.head != d.embedding || !shape(d.norm, 1024) ||
        !shape(v.patch, 1536, 768) || !shape(v.patch_bias, 768) || !shape(v.position, 768, 2304) ||
        !shape(v.merger_norm, 768) || !shape(v.merger_norm_bias, 768) || !shape(v.merger_up, 3072, 3072) ||
        !shape(v.merger_up_bias, 3072) || !shape(v.merger_down, 3072, 1024) || !shape(v.merger_down_bias, 1024))
        return false;
    for (const auto & l : d.layers) {
        if (!shape(l.input_norm, 1024) || !shape(l.post_norm, 1024) || !shape(l.gate, 1024, 3584) ||
            !shape(l.up, 1024, 3584) || !shape(l.down, 3584, 1024))
            return false;
        if (l.full_attention) {
            const auto & a = l.attention;
            if (!shape(a.q, 1024, 4096) || !shape(a.k, 1024, 512) || !shape(a.v, 1024, 512) ||
                !shape(a.out, 2048, 1024) || !shape(a.q_norm, 256) || !shape(a.k_norm, 256))
                return false;
        } else {
            const auto & a = l.linear;
            if (!shape(a.qkv, 1024, 6144) || !shape(a.z, 1024, 2048) || !shape(a.a, 1024, 16) ||
                !shape(a.b, 1024, 16) || !shape(a.out, 2048, 1024) || !shape(a.conv, 4, 1, 6144) ||
                !shape(a.a_log, 16) || !shape(a.dt_bias, 16) || !shape(a.norm, 128))
                return false;
        }
    }
    for (const auto & a : v.layers)
        if (!shape(a.norm1, 768) || !shape(a.norm1_bias, 768) || !shape(a.norm2, 768) || !shape(a.norm2_bias, 768) ||
            !shape(a.qkv, 768, 2304) || !shape(a.qkv_bias, 2304) || !shape(a.out, 768, 768) ||
            !shape(a.out_bias, 768) || !shape(a.up, 768, 3072) || !shape(a.up_bias, 3072) ||
            !shape(a.down, 3072, 768) || !shape(a.down_bias, 768))
            return false;
    return true;
}
bool image_bounds(int w, int h, int channels) {
    return w > 0 && h > 0 && w <= 32768 && h <= 32768 && int64_t(w) * h <= 16777216 &&
           double(std::max(w, h)) / std::min(w, h) <= 200 && (channels == 1 || channels == 3 || channels == 4);
}
// Rejection text for an image over the native patch bound: what it resizes
// to, the bound, and the largest size at its aspect ratio that fits. Images
// are not shrunk to the bound (the reference processor accepts far larger
// ones, docs/ovisocr2.md); the caller decides how to resize or crop.
std::string patch_bound_message(int w, int h, const qwen35_ocr::image_config & limits) {
    std::string m = "image exceeds native patch bound";
    int rh = 0, rw = 0, bound = 0;
    if (!qwen35_ocr::planned_size(h, w, limits, rh, rw, bound)) return m;
    const double s = std::sqrt(double(bound) * 256.0 / (double(w) * h));
    int fw = int(std::floor(w * s / 32)) * 32, fh = int(std::floor(h * s / 32)) * 32;
    while (fw >= 32 && fh >= 32 && int64_t(fw) * fh / 256 > bound) {
        if (fw >= fh)
            fw -= 32;
        else
            fh -= 32;
    }
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  ": %dx%d resizes to %dx%d = %lld patches, over the %d-patch bound; resize or crop it to at most "
                  "about %dx%d pixels",
                  w, h, rw, rh, (long long)rw * rh / 256, bound, std::max(fw, 32), std::max(fh, 32));
    return m + buf;
}
const char * recognize(qwen35_ocr_context & c, const uint8_t * pixels, int w, int h, int channels,
                       const char * prompt) {
    if (!inference_enabled(c)) return c.fail("experimental OCR gate is off");
    if (!pixels || !image_bounds(w, h, channels)) return c.fail("invalid image dimensions or channels");
    size_t length = 0;
    if (prompt) {
        while (length <= 65536 && prompt[length]) ++length;
    }
    if (length > 65536) return c.fail("prompt exceeds byte limit");
    using namespace qwen35_ocr;
    auto * weights_cache = core_env::on("CRISPEMBED_QWEN35_WEIGHT_CACHE") ? &c.weights_cache : nullptr;
    profile_timer stage(profile_event::preprocess);
    std::vector<uint8_t> rgb;
    if (channels != 3) {
        rgb.resize(size_t(w) * h * 3);
        for (size_t i = 0; i < size_t(w) * h; ++i)
            for (int k = 0; k < 3; ++k) rgb[i * 3 + k] = pixels[i * channels + (channels == 1 ? 0 : k)];
        pixels = rgb.data();
    }
    qwen35_ocr::image_inputs image;
    qwen35_ocr::image_config limits = c.tokenizer.image_limits();
#ifdef CRISPEMBED_OVISOCR3_AUDIT_4K
    if (!c.tokenizer.is_ovisocr3()) return c.fail("Markdown experiment expects OvisOCR3");
#ifndef CRISPEMBED_OVISOCR3_AUDIT_PAPER
    limits.fit_patches = qwen35_ocr::vision_token_limit;
#endif
#endif
    // OvisOCR2: the reference processor resizes up to 2880x2880; native
    // vision is qualified only up to its patch bound. Over it, run the
    // processor's smart-resize at the bound (a measured fit, reported here)
    // unless CRISPEMBED_OVISOCR2_NO_FIT=1 asks for the rejection instead.
    if (c.tokenizer.is_ovisocr2() && !c.tokenizer.is_ovisocr3() && !core_env::on("CRISPEMBED_OVISOCR2_NO_FIT")) {
        int rh = 0, rw = 0, bound = 0;
        if (qwen35_ocr::planned_size(h, w, limits, rh, rw, bound) && int64_t(rh) * rw / 256 > bound) {
            limits.fit_patches = bound;
            int fh = 0, fw = 0;
            qwen35_ocr::planned_size(h, w, limits, fh, fw, bound);
            std::fprintf(stderr,
                         "qwen35_ocr: the reference size for %dx%d is %dx%d (%lld patches), over the qualified "
                         "%d-patch bound; fitting to %dx%d (%lld patches). CRISPEMBED_OVISOCR2_NO_FIT=1 rejects "
                         "instead.\n",
                         w, h, rw, rh, (long long)rw * rh / 256, bound, fw, fh, (long long)fw * fh / 256);
        }
    }
    if (c.tokenizer.is_medusa02()) {
        int rh = 0, rw = 0, bound = 0;
        if (qwen35_ocr::planned_size(h, w, limits, rh, rw, bound) && int64_t(rh) * rw / 256 > bound)
            limits.fit_patches = bound;
    }
    if (!qwen35_ocr::preprocess_rgb(pixels, h, w, limits, image))
        return c.fail(patch_bound_message(w, h, limits).c_str());
#ifdef CRISPEMBED_OVISOCR3_AUDIT_4K
    if (image.patches.size() > size_t(qwen35_ocr::vision_token_limit) * 1536)
        return c.fail("Markdown test patch limit exceeded");
#else
    // Ovis2 large-image gates must not extend the distinct Ovis3 profile.
    if (c.tokenizer.is_ovisocr3() && image.patches.size() > size_t(1024) * 1536)
        return c.fail("OvisOCR3 image exceeds the 1024-patch qualification bound");
#endif
    stage.next(profile_event::prompt);
    std::vector<int> ids, modalities;
    std::string rendered;
    if (!c.tokenizer.image_prompt(prompt ? std::string(prompt, length) : "", int(image.patches.size() / 1536 / 4), ids,
                                  modalities, rendered))
        return c.fail("invalid or oversized image prompt");
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
    const auto trace = [](const char * name, const auto & values, const char * mode = "wb") {
        auto * file = std::fopen(name, mode);
        if (!file) return false;
        const auto count = std::fwrite(values.data(), sizeof(values[0]), values.size(), file);
        return std::fclose(file) == 0 && count == values.size();
    };
    if (!c.tokenizer.is_ovisocr3() || !trace("input_ids.bin", ids) || !trace("mm_token_type_ids.bin", modalities) ||
        !trace("pixel_values.bin", image.patches) || !trace("prompt.bin", rendered) ||
        !trace("image_grid_thw.bin", image.grid))
        return c.fail("Markdown input capture failed");
#endif
    qwen35_ocr::position_outputs pos;
    if (!qwen35_ocr::image_positions(modalities, image.grid, 2, pos)) return c.fail("invalid multimodal positions");
    stage.next(profile_event::vision, profile_phase::vision);
    qwen35_ocr::vision_outputs visual;
    // The ggml-op pipeline has no stage captures; observers keep the CPU reference.
    auto * pipeline = c.stage_observer ? nullptr : c.pipeline.get();
    if (pipeline) {
        if (!pipeline->vision(image.patches.data(), int(image.patches.size() / 1536), image.grid, visual.merged))
            return c.fail("vision inference failed");
    } else if (!qwen35_ocr::vision_cpu(c.vision, c.vision_cfg, image.patches.data(), int(image.patches.size() / 1536),
                                       image.grid, c.threads, visual))
        return c.fail("vision inference failed");
    stage.next(profile_event::embedding, profile_phase::other);
    std::vector<float> hidden;
    if (!qwen35_ocr::embed_cpu(c.decoder.embedding, ids, hidden)) return c.fail("embedding failed");
    const size_t width = size_t(c.decoder.embedding->ne[0]);
    size_t image_token = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (modalities[i] == 1) {
            if ((image_token + 1) * width > visual.merged.size()) return c.fail("image embedding count mismatch");
            std::copy_n(visual.merged.data() + image_token * width, width, hidden.data() + i * width);
            ++image_token;
        }
    if (image_token * width != visual.merged.size()) return c.fail("image embedding count mismatch");
    // Carried activations/KV state remain local to this recognition. Only
    // immutable converted weights can persist in the opt-in owning cache.
    stage.next(profile_event::prefill, profile_phase::prefill);
    qwen35_ocr::decoder_outputs current;
    // The graph decoder takes the same t/h/w axes; observers need decoder_cpu's captures.
    auto * graph_kv = c.stage_observer ? nullptr : c.graph_kv.get();
    const auto run_decoder = [&](const float * input, const float * coords, int count,
                                 const qwen35_ocr::decoder_cache * previous) {
        if (pipeline) {
            current = {};
            if (!pipeline->forward(input, count, coords, current.logits)) return false;
            current.cache.tokens = pipeline->tokens();
            return true;
        }
        if (!graph_kv)
            return qwen35_ocr::decoder_cpu(c.decoder, c.attention_cfg, input, coords, 1, count, c.threads, previous,
                                           current, weights_cache);
        current = {};
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
        if (!graph_kv->forward(input, count, c.threads, current.logits, previous ? nullptr : &current.hidden,
                               previous ? nullptr : &current.norm, coords))
            return false;
#else
        if (!graph_kv->forward(input, count, c.threads, current.logits, nullptr, nullptr, coords)) return false;
#endif
        current.cache.tokens = graph_kv->tokens();
        return true;
    };
    if (graph_kv) graph_kv->reset();
    if (pipeline) pipeline->reset();
    if (!run_decoder(hidden.data(), pos.axes.data(), int(ids.size()), nullptr)) return c.fail("decoder prefill failed");
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
    crispembed_diff::Ref reference;
    if (!reference.load("prefill.gguf")) return c.fail("Missing Markdown prefill reference");
    int failures = 0;
    const auto compare = [&](const std::string & name, const std::vector<float> & values) {
        if (!qwen35_compare(reference, "prefill." + name, values)) ++failures;
    };
    compare("vision.embedded", visual.embedded);
    for (size_t i = 0; i < visual.hidden.size(); ++i) compare("vision.layer." + std::to_string(i), visual.hidden[i]);
    compare("vision.merger", visual.merged);
    compare("decoder.inputs_embeds", hidden);
    for (size_t i = 0; i < current.hidden.size(); ++i) compare("decoder.layer." + std::to_string(i), current.hidden[i]);
    compare("decoder.norm", current.norm);
    // Keep decoding to determine whether a numerical difference changes the output.
    std::printf("MARKDOWN_PREFILL_FAILURES %d\n", failures);
#endif
    if (c.stage_observer) {
        const auto emit = [&](const std::string & name, const std::vector<float> & values) {
            c.stage_observer(c.stage_observer_user, name.c_str(), values.data(), int(values.size()));
        };
        emit("vision.embedded", visual.embedded);
        for (size_t i = 0; i < visual.hidden.size(); ++i) emit("vision.layer." + std::to_string(i), visual.hidden[i]);
        emit("vision.merger", visual.merged);
        emit("decoder.input", hidden);
        for (size_t i = 0; i < current.hidden.size(); ++i)
            emit("decoder.layer." + std::to_string(i), current.hidden[i]);
        emit("decoder.norm", current.norm);
    }
    core_decode::repetition_guard repeat_guard;
    for (int step = 0; step < c.max_tokens; ++step) {
        stage.next(profile_event::selection, profile_phase::other);
        if (current.logits.size() != 248320 ||
            !std::all_of(current.logits.begin(), current.logits.end(), [](float x) { return std::isfinite(x); }))
            return c.fail("nonfinite or missing vocabulary scores");
#if defined(CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT) && !defined(CRISPEMBED_OVISOCR3_AUDIT_4K)
        if (!trace("logits.bin", current.logits, step ? "ab" : "wb")) return c.fail("Markdown logits capture failed");
#endif
        if (c.logit_observer)
            c.logit_observer(c.logit_observer_user, step, current.logits.data(), int(current.logits.size()));
        const auto best = std::max_element(current.logits.begin(), current.logits.end());
        const int id = int(best - current.logits.begin());
        double total = 0;
        for (float x : current.logits) total += std::exp(double(x) - *best);
        c.ids.push_back(id);
        c.confidences.push_back(float(1.0 / total));
        if (c.tokenizer.is_stop(id)) {
            c.stop = QWEN35_OCR_EOS;
            break;
        }
        if (repeat_guard.push(id)) {
            core_decode::report_repetition_stop("qwen35_ocr", repeat_guard, step + 1);
            c.stop = QWEN35_OCR_REPETITION;
            break;
        }
        if (step + 1 == c.max_tokens) {
            c.stop = QWEN35_OCR_MAX_TOKENS;
            break;
        }
        if (current.cache.tokens >= qwen35_ocr::kv_token_limit) {
            c.stop = QWEN35_OCR_CONTEXT_LIMIT;
            break;
        }
        stage.next(profile_event::cached_prepare, profile_phase::other);
        auto cache = std::move(current.cache);
        std::vector<float> coords;
        if (!qwen35_ocr::embed_cpu(c.decoder.embedding, { id }, hidden) ||
            !qwen35_ocr::cached_positions(cache.tokens, 1, pos.rope_delta, coords))
            return c.fail("cached input preparation failed");
        stage.next(profile_event::cached_decode, profile_phase::decode);
        if (!run_decoder(hidden.data(), coords.data(), 1, &cache)) return c.fail("cached decoder failed");
    }
    stage.next(profile_event::text_decode, profile_phase::other);
    if (!c.tokenizer.decode(c.ids, c.text)) return c.fail("output decoding failed");
    return c.text.c_str();
}
} // namespace
extern "C" qwen35_ocr_context * qwen35_ocr_init(const char * path, int threads) {
    if (!core_env::on("CRISPEMBED_QWEN35_OCR") || !path || !*path || threads < 1 || threads > 256) return nullptr;
    try {
        auto c = std::make_unique<qwen35_ocr_context>();
        c->threads = threads;
        std::unique_ptr<gguf_context, decltype(&core_gguf::free_metadata)> metadata(core_gguf::open_metadata(path),
                                                                                    core_gguf::free_metadata);
        auto * meta = metadata.get();
        if (!meta) return nullptr;
        const auto format = core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0);
        const bool allowed_format = format == 1 ||
                                    (format == 2 && core_env::on("CRISPEMBED_OVISOCR2_INFERENCE") &&
                                     core_env::on("CRISPEMBED_OVISOCR2_FRONTEND")) ||
                                    (format == 3 && core_env::on("CRISPEMBED_OVISOCR3_INFERENCE") &&
                                     core_env::on("CRISPEMBED_OVISOCR3_FRONTEND")) ||
                                    (format == 4 && core_env::on("CRISPEMBED_XIAOMI_OCR0_INFERENCE") &&
                                     core_env::on("CRISPEMBED_XIAOMI_OCR0_FRONTEND")) ||
                                    ((format == 8 || format == 9) && core_env::on("CRISPEMBED_LECTOR_OCR")) ||
                                    (format == 7 && core_env::on("CRISPEMBED_MEDUSA_HTR"));
        const bool ready =
            allowed_format && core_gguf::kv_str(meta, "general.architecture", "") == "qwen35_ocr" &&
            core_gguf::kv_bool(meta, "qwen35_ocr.tie_word_embeddings", false) &&
            core_gguf::kv_bool(meta, "qwen35_ocr.zero_centered_text_norm", false) && c->tokenizer.load(meta) &&
            ((format == 2) == c->tokenizer.is_ovisocr2()) && ((format == 3) == c->tokenizer.is_ovisocr3()) &&
            ((format == 4) == c->tokenizer.is_xiaomi0()) && ((format == 7) == c->tokenizer.is_medusa02()) &&
            ((format == 8 || format == 9) == bool(c->tokenizer.lector_size()));
        metadata.reset();
        if (!ready) return nullptr;
        c->backend = ggml_backend_cpu_init();
        const bool mapped = c->backend && core_gguf::load_weights(path, c->backend, "qwen35-ocr", c->loaded) &&
                            ((c->tokenizer.is_medusa02() || c->tokenizer.lector_size())
                                 ? map_dense_weights(c->loaded.tensors, *c)
                                 : (qwen35_ocr::map_small_decoder(c->loaded.tensors, c->decoder) &&
                                    qwen35_ocr::map_small_vision(c->loaded.tensors, c->vision))) &&
                            valid_weights(*c);
        if (!mapped) return nullptr;
        if (c->tokenizer.is_xiaomi0()) c->max_tokens = 4096;
        if (c->tokenizer.lector_size()) c->max_tokens = 3500;
        if (c->tokenizer.is_medusa02()) c->max_tokens = 512;
        // Opt-in CRISPEMBED_QWEN35_OCR_GPU: standard-ggml-op vision + decoder graphs on the
        // preferred backend; takes precedence over the CPU graph decoder below.
        if (qwen35_ocr::ggml_pipeline::enabled()) {
            c->pipeline = std::make_unique<qwen35_ocr::ggml_pipeline>();
            if (!c->pipeline->init(c->decoder, c->vision, c->attention_cfg, c->vision_cfg, 4096, threads)) {
                std::fprintf(stderr, "qwen35_ocr: CRISPEMBED_QWEN35_OCR_GPU pipeline init failed\n");
                return nullptr;
            }
            // Default-on since 2026-11-11 (owner-approved, IDs/text/EOS-exact contract on the
            // eleven-case OvisOCR2 set); =0 restores decoder_cpu, the frozen reference path.
            // Matmul precision: CRISPEMBED_QWEN35_GRAPH_MATMUL, "native" when unset (stored F16
            // matrices, no F32 copies). Capacity follows the greedy loop (4096 except in the paper test).
        } else if (!core_env::explicitly_off("CRISPEMBED_QWEN35_OCR_GRAPH_DECODER") &&
                   qwen35_ocr::graph_kv_decoder::enabled()) {
            c->graph_kv = std::make_unique<qwen35_ocr::graph_kv_decoder>();
            if (!c->graph_kv->init(c->decoder, c->attention_cfg, c->backend, qwen35_ocr::kv_token_limit, true,
                                   "native"))
                return nullptr;
        }
        return c.release();
    } catch (...) {
        return nullptr;
    }
}
extern "C" void qwen35_ocr_free(qwen35_ocr_context * c) {
    delete c;
}
extern "C" int qwen35_ocr_set_max_tokens(qwen35_ocr_context * c, int n) {
    if (!c || n < 1 || n > 4096) return 0;
    c->max_tokens = n;
    return 1;
}
extern "C" int qwen35_ocr_is_ovisocr2(const qwen35_ocr_context * c) {
    return c && c->tokenizer.is_ovisocr2();
}
extern "C" int qwen35_ocr_is_ovisocr3(const qwen35_ocr_context * c) {
    return c && c->tokenizer.is_ovisocr3();
}
extern "C" int qwen35_ocr_is_xiaomi0(const qwen35_ocr_context * c) {
    return c && c->tokenizer.is_xiaomi0();
}
extern "C" int qwen35_ocr_lector_size(const qwen35_ocr_context * c) {
    return c ? c->tokenizer.lector_size() : 0;
}
extern "C" int qwen35_ocr_is_medusa02(const qwen35_ocr_context * c) {
    return c && c->tokenizer.is_medusa02();
}
extern "C" int qwen35_ocr_set_xiaomi0_logit_observer(qwen35_ocr_context * c, qwen35_ocr_logit_observer observer,
                                                     void * user) {
    if (!c || !c->tokenizer.is_xiaomi0() || !inference_enabled(*c)) return 0;
    c->logit_observer = observer;
    c->logit_observer_user = user;
    return 1;
}
extern "C" int qwen35_ocr_set_xiaomi0_stage_observer(qwen35_ocr_context * c, qwen35_ocr_stage_observer observer,
                                                     void * user) {
    if (!c || !c->tokenizer.is_xiaomi0() || !inference_enabled(*c)) return 0;
    c->stage_observer = observer;
    c->stage_observer_user = user;
    return 1;
}


extern "C" int qwen35_ocr_get_max_tokens(const qwen35_ocr_context * c) {
    return c ? c->max_tokens : 0;
}
extern "C" const char * qwen35_ocr_recognize_raw(qwen35_ocr_context * c, const uint8_t * p, int w, int h, int ch,
                                                 const char * prompt, int * len) {
    qwen35_ocr::profile_timer total(qwen35_ocr::profile_event::request_raw);
    if (len) *len = 0;
    if (!c) return nullptr;
    c->clear();
    try {
        const auto * text = recognize(*c, p, w, h, ch, prompt);
        if (text && len) *len = int(c->text.size());
        return text;
    } catch (...) {
        return c->fail("recognition exception");
    }
}
extern "C" const char * qwen35_ocr_recognize_file(qwen35_ocr_context * c, const char * path, const char * prompt,
                                                  int * len) {
    qwen35_ocr::profile_timer total(qwen35_ocr::profile_event::request_file);
    if (len) *len = 0;
    if (!c) return nullptr;
    c->clear();
    try {
        if (!inference_enabled(*c)) return c->fail("experimental OCR gate is off");
        qwen35_ocr::profile_timer file_decode(qwen35_ocr::profile_event::file_decode);
        int w = 0, h = 0, ch = 0;
        if (!path || !*path || !stbi_info(path, &w, &h, &ch) || !image_bounds(w, h, 3))
            return c->fail("invalid image file");
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(stbi_load(path, &w, &h, &ch, 3),
                                                                          stbi_image_free);
        if (!pixels) return c->fail("image file decoding failed");
        file_decode.stop();
        return qwen35_ocr_recognize_raw(c, pixels.get(), w, h, 3, prompt, len);
    } catch (...) {
        return c->fail("file recognition exception");
    }
}
extern "C" const int * qwen35_ocr_token_ids(const qwen35_ocr_context * c, int * n) {
    if (n) *n = c ? int(c->ids.size()) : 0;
    return c && !c->ids.empty() ? c->ids.data() : nullptr;
}
extern "C" const float * qwen35_ocr_confidences(const qwen35_ocr_context * c, int * n) {
    if (n) *n = c ? int(c->confidences.size()) : 0;
    return c && !c->confidences.empty() ? c->confidences.data() : nullptr;
}
extern "C" float qwen35_ocr_mean_confidence(const qwen35_ocr_context * c) {
    if (!c || c->confidences.empty()) return 0;
    double sum = 0;
    for (float p : c->confidences) sum += p;
    return float(sum / c->confidences.size());
}
extern "C" qwen35_ocr_stop qwen35_ocr_last_stop(const qwen35_ocr_context * c) {
    return c ? c->stop : QWEN35_OCR_ERROR;
}
extern "C" const char * qwen35_ocr_last_error(const qwen35_ocr_context * c) {
    return c ? c->error.c_str() : "null context";
}
