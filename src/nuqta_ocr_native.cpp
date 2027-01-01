#include "nuqta_ocr_native.h"

#include "core/env_gate.h"
#include "nuqta_ocr_profile.h"
#include "nuqta_ocr_tokenizer.h"
#include "qwen35_decoder.h"
#include "qwen35_frontend.h"
#include "qwen35_math.h"
#include "qwen35_positions.h"
#include "qwen35_vision.h"
#include "qwen35_weight_cache.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace qwen35_ocr;

constexpr int vocab_size = 248320;
constexpr int patch_values = 1536;
constexpr int patch_limit = 1024;
constexpr int token_limit = 256;
constexpr int image_token = 248056;
constexpr int head_tile_rows = 32768;

struct model_profile {
    const nuqta_ocr::profile & weights;
    const char * revision;
    const char * source_sha256;
    const char * tokenizer_file;
    nuqta_ocr::tokenizer::profile tokenizer;
    int tensor_count, query_heads, kv_heads;
};

constexpr model_profile small{
    nuqta_ocr::small,
    "a82bd43ace70f6bc3139a65e671541b6245a7ca6",
    "5a1b7aa447e4e972ad2d0e3c88cb856706b21d4ef0be0ca972cff0c756e1061b",
    "nuqta-08b-tokenizer.json",
    nuqta_ocr::tokenizer::profile::small,
    495,
    8,
    2,
};
constexpr model_profile large{
    nuqta_ocr::large,
    "fc8aea831e4280bbe6bd34418ad7d4bcd321e516",
    "486c438b0f9c5d27d16e4a26cef91d158f22a2b7047a54d33eb068a7f2c0f38c",
    "nuqta-4b-tokenizer.json",
    nuqta_ocr::tokenizer::profile::large,
    745,
    16,
    4,
};

const model_profile & select_profile(const gguf_context * metadata) {
    using nuqta_ocr::match_string;
    if (!metadata || !match_string(metadata, "general.architecture", "nuqta_ocr_probe"))
        throw std::runtime_error("expected a Nuqta native GGUF");
    for (auto * profile : { &small, &large }) {
        if (match_string(metadata, "nuqta.source_revision", profile->revision) &&
            match_string(metadata, "nuqta.source_sha256", profile->source_sha256) &&
            match_string(metadata, "nuqta.recurrent", std::string(profile->weights.recurrent)) &&
            gguf_get_n_tensors(metadata) == profile->tensor_count)
            return *profile;
    }
    throw std::runtime_error("unsupported Nuqta source, recurrent schedule or tensor inventory");
}

bool floating_weight(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_F32;
}

bool check_weight_types(const gguf_context * metadata) {
    bool quantized = false;
    for (int64_t i = 0; i < gguf_get_n_tensors(metadata); ++i) {
        const auto type = gguf_get_tensor_type(metadata, i);
        if (floating_weight(type)) continue;
        if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q8_0)
            throw std::runtime_error("unsupported Nuqta weight storage");
        quantized = true;
    }
    return quantized;
}

const char * gate_error(const model_profile & profile, bool quantized) {
    if (!core_env::on("CRISPEMBED_QWEN35_OCR")) return "Nuqta requires CRISPEMBED_QWEN35_OCR=1";
    if (quantized && !core_env::on("CRISPEMBED_QWEN35_QUANT"))
        return "quantized Nuqta requires CRISPEMBED_QWEN35_QUANT=1";
    if (&profile == &large && !core_env::on("CRISPEMBED_QWEN35_GDN_GROUPED_HEADS"))
        return "Nuqta 4B requires CRISPEMBED_QWEN35_GDN_GROUPED_HEADS=1";
    if (&profile == &large && quantized && !core_env::on("CRISPEMBED_LIGHTON4B_QUANT"))
        return "quantized Nuqta 4B requires CRISPEMBED_LIGHTON4B_QUANT=1";
    return nullptr;
}

ggml_tensor * tensor(const core_gguf::tensor_map & tensors, const std::string & name, int w, int h = 1, int z = 1) {
    auto * t = core_gguf::try_get(tensors, name.c_str());
    if (!t || t->ne[0] != w || t->ne[1] != h || t->ne[2] != z || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
        (!floating_weight(t->type) && (h == 1 || z != 1 || !matrix_type_supported(t))))
        throw std::runtime_error("invalid Nuqta tensor: " + name);
    return t;
}

decoder_weights map_decoder(const core_gguf::tensor_map & tensors, const model_profile & profile) {
    decoder_weights out;
    const auto & spec = profile.weights;
    const int width = spec.width, ffn = spec.intermediate;
    const int q_rows = 256 * profile.query_heads, kv_rows = 256 * profile.kv_heads;
    const int v_rows = 128 * spec.heads;
    out.head = out.embedding = tensor(tensors, "l.embed_tokens.weight", width, vocab_size);
    out.norm = tensor(tensors, "l.norm.weight", width);
    for (int i = 0; i < spec.layers(); ++i) {
        const auto prefix = "l.layers." + std::to_string(i) + ".";
        const auto get = [&](const char * name, int x, int y = 1, int z = 1) {
            return tensor(tensors, prefix + name, x, y, z);
        };
        decoder_layer_weights layer;
        layer.full_attention = spec.recurrent[i] == '0';
        layer.input_norm = get("input_layernorm.weight", width);
        layer.post_norm = get("post_attention_layernorm.weight", width);
        layer.gate = get("mlp.gate_proj.weight", width, ffn);
        layer.up = get("mlp.up_proj.weight", width, ffn);
        layer.down = get("mlp.down_proj.weight", ffn, width);
        if (layer.full_attention) {
            layer.attention = { get("self_attn.q_proj.weight", width, 2 * q_rows),
                                get("self_attn.k_proj.weight", width, kv_rows),
                                get("self_attn.v_proj.weight", width, kv_rows),
                                get("self_attn.o_proj.weight", q_rows, width),
                                get("self_attn.q_norm.weight", 256),
                                get("self_attn.k_norm.weight", 256) };
        } else {
            layer.linear = { get("linear_attn.in_proj_qkv.weight", width, spec.qkv),
                             get("linear_attn.in_proj_z.weight", width, v_rows),
                             get("linear_attn.in_proj_a.weight", width, spec.heads),
                             get("linear_attn.in_proj_b.weight", width, spec.heads),
                             get("linear_attn.out_proj.weight", v_rows, width),
                             get("linear_attn.conv1d.weight", 4, 1, spec.qkv),
                             get("linear_attn.A_log", spec.heads),
                             get("linear_attn.dt_bias", spec.heads),
                             get("linear_attn.norm.weight", 128) };
        }
        out.layers.push_back(layer);
    }
    return out;
}

vision_weights map_vision(const core_gguf::tensor_map & tensors, const nuqta_ocr::profile & spec) {
    const int width = spec.vision_width, expanded = 4 * width;
    const auto get = [&](const char * name, int w, int h = 1) { return tensor(tensors, name, w, h); };
    vision_weights out;
    out.patch = get("v.patch_embed.proj.weight", patch_values, width);
    out.patch_bias = get("v.patch_embed.proj.bias", width);
    out.position = get("v.pos_embed.weight", width, 2304);
    out.merger_norm = get("v.merger.norm.weight", width);
    out.merger_norm_bias = get("v.merger.norm.bias", width);
    out.merger_up = get("v.merger.linear_fc1.weight", expanded, expanded);
    out.merger_up_bias = get("v.merger.linear_fc1.bias", expanded);
    out.merger_down = get("v.merger.linear_fc2.weight", expanded, spec.width);
    out.merger_down_bias = get("v.merger.linear_fc2.bias", spec.width);
    for (int i = 0; i < spec.vision_layers; ++i) {
        const auto prefix = "v.blocks." + std::to_string(i) + ".";
        const auto get_layer = [&](const char * name, int w, int h = 1) {
            return tensor(tensors, prefix + name, w, h);
        };
        out.layers.push_back(
            { get_layer("norm1.weight", width), get_layer("norm1.bias", width), get_layer("norm2.weight", width),
              get_layer("norm2.bias", width), get_layer("attn.qkv.weight", width, 3 * width),
              get_layer("attn.qkv.bias", 3 * width), get_layer("attn.proj.weight", width, width),
              get_layer("attn.proj.bias", width), get_layer("mlp.linear_fc1.weight", width, expanded),
              get_layer("mlp.linear_fc1.bias", expanded), get_layer("mlp.linear_fc2.weight", expanded, width),
              get_layer("mlp.linear_fc2.bias", width) });
    }
    return out;
}

bool stop(int token) {
    return token == 248044 || token == 248046;
}
} // namespace

struct nuqta_ocr_native_context {
    const model_profile & profile;
    bool quantized;
    int threads, max_tokens = token_limit;
    bool invalid_cap = false;
    nuqta_ocr::tokenizer tokenizer;
    ggml_backend_t backend = nullptr;
    core_gguf::WeightLoad weights;
    attention_config attention;
    vision_config vision_config_;
    decoder_weights decoder;
    vision_weights vision;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> head_context{ nullptr, ggml_free };
    std::vector<ggml_tensor *> head_tiles;
    converted_weight_cache cache;
    std::vector<float> confidences;
    std::string text, error;

    nuqta_ocr_native_context(const model_profile & profile_, bool quantized_, int threads_, const char * path)
        : profile(profile_), quantized(quantized_), threads(threads_),
          tokenizer((std::filesystem::path(path).parent_path() / profile.tokenizer_file).string(), profile.tokenizer) {}

    ~nuqta_ocr_native_context() {
        cache.clear();
        head_context.reset();
        core_gguf::free_weights(weights);
        if (backend) ggml_backend_free(backend);
    }

    void load(const char * path) {
        backend = ggml_backend_cpu_init();
        if (!backend || !core_gguf::load_weights(path, backend, "nuqta", weights, &profile == &large))
            throw std::runtime_error("failed to load Nuqta CPU weights");
        decoder = map_decoder(weights.tensors, profile);
        vision = map_vision(weights.tensors, profile.weights);
        attention.query_heads = profile.query_heads;
        attention.kv_heads = profile.kv_heads;
        vision_config_.width = profile.weights.vision_width;
        vision_config_.heads = vision_config_.width / 64;
        vision_config_.intermediate = vision_config_.width * 4;
        vision_config_.output = profile.weights.width;
        if (&profile != &large) return;

        // Match the audited 4B vocabulary projection without a full F32 head copy.
        const size_t count = (vocab_size + head_tile_rows - 1) / head_tile_rows;
        head_context.reset(ggml_init({ count * ggml_tensor_overhead(), nullptr, true }));
        if (!head_context) throw std::runtime_error("failed to allocate Nuqta vocabulary tile metadata");
        auto * tied = decoder.embedding;
        for (int first = 0; first < vocab_size; first += head_tile_rows) {
            auto * tile =
                ggml_view_2d(head_context.get(), tied, profile.weights.width,
                             std::min(head_tile_rows, vocab_size - first), tied->nb[1], size_t(first) * tied->nb[1]);
            if (!tile || ggml_backend_view_init(tile) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("failed to map a Nuqta vocabulary tile");
            head_tiles.push_back(tile);
        }
        decoder.head = head_tiles.front();
    }

    bool decode_step(const std::vector<float> & hidden, const std::vector<float> & axes, int tokens,
                     const decoder_cache * previous, decoder_outputs & output) {
        if (!decoder_cpu(decoder, attention, hidden.data(), axes.data(), 1, tokens, threads, previous, output, &cache))
            return false;
        if (!head_tiles.empty()) {
            output.logits.reserve(vocab_size);
            const int width = profile.weights.width;
            const float * last = output.norm.data() + size_t(tokens - 1) * width;
            for (size_t i = 1; i < head_tiles.size(); ++i) {
                std::vector<std::vector<float>> logits;
                if (!project_cpu({ head_tiles[i] }, last, width, 1, threads, logits)) return false;
                output.logits.insert(output.logits.end(), logits[0].begin(), logits[0].end());
            }
        }
        return output.logits.size() == vocab_size && std::all_of(output.logits.begin(), output.logits.end(),
                                                                 [](float score) { return std::isfinite(score); });
    }

    const char * fail(const char * why) noexcept {
        text.clear();
        confidences.clear();
        try {
            error = why;
        } catch (...) {
            error.clear();
        }
        return nullptr;
    }
};

namespace {
bool image_bounds(int w, int h) {
    return w > 0 && h > 0 && w <= 32768 && h <= 32768 && int64_t(w) * h <= 2400000 &&
           (std::min(w, h) < 450 || std::max(w, h) > 2 * std::min(w, h));
}

const char * recognize(nuqta_ocr_native_context & c, const uint8_t * rgb, int w, int h, int * output_length) {
    int resized_h = 0, resized_w = 0, bound = 0;
    if (!planned_size(h, w, {}, resized_h, resized_w, bound) || resized_h < 32 || resized_w < 32 ||
        int64_t(resized_h) * resized_w > patch_limit * 256)
        return c.fail("Nuqta input exceeds the validated 1024-patch bound");
    image_inputs image;
    if (!preprocess_rgb(rgb, h, w, {}, image)) return c.fail("Nuqta image preparation failed");
    const int patches = int(image.patches.size() / patch_values);
    const auto ids = c.tokenizer.prompt(patches / 4);
    std::vector<int> modalities;
    modalities.reserve(ids.size());
    for (int id : ids) modalities.push_back(id == image_token);
    position_outputs positions;
    if (!image_positions(modalities, image.grid, 2, positions)) return c.fail("Nuqta image position setup failed");

    vision_outputs visual;
    if (!vision_cpu(c.vision, c.vision_config_, image.patches.data(), patches, image.grid, c.threads, visual))
        return c.fail("Nuqta vision inference failed");
    std::vector<float> hidden;
    if (!embed_cpu(c.decoder.embedding, ids, hidden)) return c.fail("Nuqta prompt embedding failed");
    const size_t width = c.profile.weights.width;
    size_t off = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!modalities[i]) continue;
        if (off + width > visual.merged.size()) return c.fail("Nuqta image embedding count mismatch");
        std::copy_n(visual.merged.data() + off, width, hidden.data() + width * i);
        off += width;
    }
    if (off != visual.merged.size()) return c.fail("Nuqta image embedding count mismatch");

    c.cache.get(c.decoder.head, c.threads);
    decoder_outputs current;
    if (!c.decode_step(hidden, positions.axes, int(ids.size()), nullptr, current))
        return c.fail("Nuqta decoder prefill failed");
    std::vector<int> generated;
    generated.reserve(c.max_tokens);
    for (int i = 0; i < c.max_tokens; ++i) {
        // Match the shared Qwen decoder's per-decision softmax, including EOS.
        const auto best = std::max_element(current.logits.begin(), current.logits.end());
        const int id = int(best - current.logits.begin());
        double total = 0;
        for (float score : current.logits) total += std::exp(double(score) - *best);
        c.confidences.push_back(float(1.0 / total));
        generated.push_back(id);
        if (stop(id)) {
            c.text = c.tokenizer.decode(generated);
            if (c.text.empty()) return c.fail("Nuqta produced empty text");
            if (c.text.find('\0') != std::string::npos || c.text.find("\xef\xbf\xbd") != std::string::npos)
                return c.fail("Nuqta produced invalid transcription bytes");
            if (output_length) *output_length = int(c.text.size());
            return c.text.c_str();
        }
        if (i + 1 == c.max_tokens) break;
        std::vector<float> token, axes;
        decoder_outputs next;
        if (!cached_positions(current.cache.tokens, 1, positions.rope_delta, axes) ||
            !embed_cpu(c.decoder.embedding, { id }, token) || !c.decode_step(token, axes, 1, &current.cache, next))
            return c.fail("Nuqta cached decoding failed");
        current = std::move(next);
    }
    return c.fail("Nuqta reached the generation limit before EOS");
}
} // namespace

nuqta_ocr_native_context * nuqta_ocr_native_init(const char * path, int threads) {
    try {
        if (!path || !*path || threads < 1 || threads > 256)
            throw std::runtime_error("invalid Nuqta model path or thread count");
        if (!core_env::on("CRISPEMBED_QWEN35_OCR")) throw std::runtime_error("Nuqta requires CRISPEMBED_QWEN35_OCR=1");
        std::unique_ptr<gguf_context, decltype(&core_gguf::free_metadata)> metadata(core_gguf::open_metadata(path),
                                                                                    core_gguf::free_metadata);
        const auto & profile = select_profile(metadata.get());
        const bool quantized = check_weight_types(metadata.get());
        if (const char * error = gate_error(profile, quantized)) throw std::runtime_error(error);
        metadata.reset();
        auto c = std::make_unique<nuqta_ocr_native_context>(profile, quantized, threads, path);
        c->load(path);
        return c.release();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Nuqta: %s\n", e.what());
        return nullptr;
    }
}

void nuqta_ocr_native_free(nuqta_ocr_native_context * c) {
    delete c;
}

const char * nuqta_ocr_native_recognize_raw(nuqta_ocr_native_context * c, const uint8_t * pixels, int w, int h,
                                            int channels, int * output_length) {
    if (output_length) *output_length = 0;
    if (!c) return nullptr;
    c->text.clear();
    c->confidences.clear();
    c->error.clear();
    if (c->invalid_cap) return c->fail("Nuqta generation limit must be at most 256 tokens");
    if (const char * error = gate_error(c->profile, c->quantized)) return c->fail(error);
    if (!pixels || !image_bounds(w, h) || (channels != 1 && channels != 3 && channels != 4))
        return c->fail("Nuqta requires a valid crop or bounded page raster in grayscale, RGB or RGBA");
    try {
        if (channels == 3) return recognize(*c, pixels, w, h, output_length);
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        for (size_t i = 0; i < rgb.size() / 3; ++i) {
            if (channels == 1) {
                std::fill_n(rgb.data() + 3 * i, 3, pixels[i]);
            } else {
                const int alpha = pixels[4 * i + 3];
                for (int j = 0; j < 3; ++j)
                    rgb[3 * i + j] = uint8_t((alpha * pixels[4 * i + j] + (255 - alpha) * 255 + 127) / 255);
            }
        }
        return recognize(*c, rgb.data(), w, h, output_length);
    } catch (const std::exception & e) {
        return c->fail(e.what());
    }
}

const char * nuqta_ocr_native_recognize_gray(nuqta_ocr_native_context * c, const float * pixels, int w, int h,
                                             int * output_length) {
    if (output_length) *output_length = 0;
    if (!c) return nullptr;
    if (!pixels || !image_bounds(w, h)) return c->fail("invalid Nuqta grayscale image");
    try {
        std::vector<uint8_t> gray(size_t(w) * h);
        for (size_t i = 0; i < gray.size(); ++i) {
            if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
                return c->fail("Nuqta grayscale values must be finite and in [0, 1]");
            gray[i] = uint8_t(pixels[i] * 255.0f + 0.5f);
        }
        return nuqta_ocr_native_recognize_raw(c, gray.data(), w, h, 1, output_length);
    } catch (const std::exception & e) {
        return c->fail(e.what());
    }
}

const float * nuqta_ocr_native_confidences(const nuqta_ocr_native_context * c, int * count) {
    if (count) *count = c ? int(c->confidences.size()) : 0;
    return c && !c->confidences.empty() ? c->confidences.data() : nullptr;
}

const char * nuqta_ocr_native_last_error(const nuqta_ocr_native_context * c) {
    return c ? c->error.c_str() : "";
}

int nuqta_ocr_native_set_max_tokens(nuqta_ocr_native_context * c, int limit) {
    if (!c) return 0;
    // The public setter returns void. Reject decoding until the caller
    // supplies a valid limit instead of silently reusing the previous cap.
    c->invalid_cap = limit < 0 || limit > token_limit;
    if (c->invalid_cap) {
        c->fail("Nuqta generation limit must be at most 256 tokens");
        return 0;
    }
    c->error.clear();
    c->max_tokens = limit == 0 ? token_limit : limit;
    return 1;
}

int nuqta_ocr_native_get_max_tokens(const nuqta_ocr_native_context * c) {
    return c ? c->max_tokens : 0;
}
