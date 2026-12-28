// Diagnostic only. Pinned Nuqta 0.8B weights and trusted reference from nuqta_ocr_dump.py.
// Default: replay original IDs and RGB. --png: independently compute both from
// the file. --read: free generation with no reference loaded. No registration.
#include "core/clean_exit.h"
#include "nuqta_ocr_tokenizer.h"
#include "nuqta_ocr_history.h"
#include "core/json.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "../ggml/examples/stb_image.h"
#include "crispembed_diff.h"
#include "ggml-cpu.h"
#include "nuqta_ocr_profile.h"
#include "qwen35_decoder.h"
#include "qwen35_math.h"
#include "qwen35_frontend.h"
#include "qwen35_positions.h"
#include "qwen35_parity.h"
#include <chrono>
#include <set>
#ifdef __linux__
#include <sys/resource.h>
#endif
#include "qwen35_vision.h"
#define CRISPEMBED_QWEN35_VISION_OPERATOR_AUDIT
#include "qwen35_vision_operators_impl.h"
#include "qwen35_weight_cache.h"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace qwen35_ocr;
using floats = std::vector<float>;
using dims = std::vector<int64_t>;
using std::string;
constexpr int vocab = 248320, threads = 4;
#ifdef CRISPEMBED_NUQTA_4B_PROBE
constexpr bool large = true;
#else
constexpr bool large = false;
#endif
constexpr auto spec = large ? nuqta_ocr::large : nuqta_ocr::small;
constexpr int decoder_width = spec.width, vision_width = spec.vision_width;
constexpr int kv_heads = large ? 4 : 2;
constexpr int compared_prefill = 122 + (spec.vision_layers - 12) + 3 * (int(spec.recurrent.size()) - 26);
constexpr int compared_full = compared_prefill + 112 + 4 * (int(spec.recurrent.size()) - 26);

vision_config vision_profile() {
    vision_config config;
    config.width = vision_width;
    config.heads = large ? 16 : 12;
    config.intermediate = vision_width * 4;
    config.output = decoder_width;
    return config;
}

attention_config attention_profile() {
    attention_config config;
    config.query_heads = large ? 16 : 8;
    config.kv_heads = kv_heads;
    return config;
}

bool map_probe_vision(const core_gguf::tensor_map & tensors, vision_weights & weights) {
    if (!map_small_vision(tensors, weights)) return false;
    for (int i = 12; i < spec.vision_layers; ++i) {
        const auto prefix = "v.blocks." + std::to_string(i) + ".";
        auto field = [&](const char * name) { return tensors.at(prefix + name); };
        weights.layers.push_back({ field("norm1.weight"), field("norm1.bias"), field("norm2.weight"),
                                   field("norm2.bias"), field("attn.qkv.weight"), field("attn.qkv.bias"),
                                   field("attn.proj.weight"), field("attn.proj.bias"), field("mlp.linear_fc1.weight"),
                                   field("mlp.linear_fc1.bias"), field("mlp.linear_fc2.weight"),
                                   field("mlp.linear_fc2.bias") });
    }
    return true;
}
void require(bool ok, const string & what) {
    if (!ok) throw std::runtime_error(what);
}
bool stop(int token) {
    return token == 248044 || token == 248046;
}

decoder_weights decoder_for(const core_gguf::tensor_map & tensors) {
    require(tensors.size() == (large ? 745 : 495), "main checkpoint tensor count");
    decoder_weights d;
    d.head = d.embedding = tensors.at("l.embed_tokens.weight");
    d.norm = tensors.at("l.norm.weight");
    require(d.head->ne[0] == decoder_width && d.head->ne[1] == vocab, "tied head shape");
    for (int i = 0; i < spec.layers(); ++i) {
        auto field = [&](const char * name) { return tensors.at("l.layers." + std::to_string(i) + "." + name); };
        decoder_layer_weights w;
        w.full_attention = spec.recurrent[i] == '0';
        w.input_norm = field("input_layernorm.weight");
        w.post_norm = field("post_attention_layernorm.weight");
        w.gate = field("mlp.gate_proj.weight");
        w.up = field("mlp.up_proj.weight");
        w.down = field("mlp.down_proj.weight");
        if (w.full_attention)
            w.attention = { field("self_attn.q_proj.weight"), field("self_attn.k_proj.weight"),
                            field("self_attn.v_proj.weight"), field("self_attn.o_proj.weight"),
                            field("self_attn.q_norm.weight"), field("self_attn.k_norm.weight") };
        else
            w.linear = { field("linear_attn.in_proj_qkv.weight"),
                         field("linear_attn.in_proj_z.weight"),
                         field("linear_attn.in_proj_a.weight"),
                         field("linear_attn.in_proj_b.weight"),
                         field("linear_attn.out_proj.weight"),
                         field("linear_attn.conv1d.weight"),
                         field("linear_attn.A_log"),
                         field("linear_attn.dt_bias"),
                         field("linear_attn.norm.weight") };
        d.layers.push_back(w);
    }
    return d;
}

struct diagnostic {
    crispembed_diff::Ref ref;
    std::set<string> names;
    int failures = 0, calibrated_failures = 0;
    const char * label = "DIFF";
    float minimum = 1;
    floats values(const string & name, const dims & shape) const {
        auto [p, n] = ref.get_f32(name);
        size_t count = 1;
        for (auto d : shape) {
            require(d > 0 && d <= vocab && count <= 16000000 / size_t(d), name);
            count *= d;
        }
        require(p && ref.shape(name) == shape && n == count &&
                    std::all_of(p, p + n, [](float x) { return std::isfinite(x); }),
                name);
        return { p, p + n };
    }
    std::vector<int> ids(const string & name, int max_count) const {
        auto s = ref.shape(name);
        require(s.size() == 2 && s[0] <= max_count && s[1] == 1, name);
        auto data = values(name, s);
        for (float x : data) require(x >= 0 && x < vocab && x == std::floor(x), name);
        return { data.begin(), data.end() };
    }
    void measure(const string & name, const floats & data, const dims & shape, bool exact = false,
                 const string & reference = {}) {
        require(names.insert(name).second, "duplicate " + name);
        const string & key = reference.empty() ? name : reference;
        auto original = values(key, shape);
        require(data.size() == original.size() &&
                    std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }),
                name);
        auto r = ref.compare(key, data.data(), data.size());
        require(r.found && r.n_elem == data.size() && std::isfinite(r.cos_min) && std::isfinite(r.cos_global) &&
                    std::isfinite(r.rms) && std::isfinite(r.mean_abs) && std::isfinite(r.max_abs) && r.mine_norm > 0 &&
                    r.ref_norm > 0 && std::isfinite(r.mine_norm) && std::isfinite(r.ref_norm),
                name);
        size_t argmax = 0;
        for (size_t j = 1; j < data.size(); ++j)
            if (std::abs(data[j] - original[j]) > std::abs(data[argmax] - original[argmax])) argmax = j;
        bool strict = r.cos_min >= 0.99999f && r.max_abs <= 0.002f;
        failures += !strict;
        // The shared allowance applies only to original backend variation at named stages.
        if (!strict && !qwen35_compare(ref, key, data, false)) ++calibrated_failures;
        // Ref::compare names raw dumps after the reference. Keep each intervention separately.
        if (key != name) {
            const char * dir = std::getenv("CRISPEMBED_DIFF_DUMP_DIR");
            if (dir && *dir) {
                const string root = string(dir) + "/";
                require(std::rename((root + key + ".f32").c_str(), (root + name + ".f32").c_str()) == 0, name);
            }
        }
        std::printf("%s %s %zu %.9g %.9g %.9g %.9g %.9g %.9g %.9g %zu %d\n", label, name.c_str(), data.size(),
                    r.cos_min, r.cos_global, r.max_abs, r.mean_abs, r.rms, r.mine_norm, r.ref_norm, argmax / shape[0],
                    int(strict));
        if (exact) require(original == data, name);
        if (name.rfind("generated.scores.", 0) == 0) minimum = std::min(minimum, r.cos_global);
    }
    void vision(const vision_outputs & v, int n) {
        string p = "prefill.vision.";
        measure(p + "patch_embed", v.patch, { vision_width, n });
        measure(p + "position", v.position, { vision_width, n });
        measure(p + "embedded", v.embedded, { vision_width, n });
        measure(p + "rotary_cos", v.rotary_cos, { 64, n });
        measure(p + "rotary_sin", v.rotary_sin, { 64, n });
        require(v.hidden.size() == spec.vision_layers && v.probes.size() == spec.vision_layers, "vision depth");
        for (int i = 0; i < spec.vision_layers; ++i) {
            if (i == 5 || i == 11) {
                const auto & b = v.probes[i];
                string q = p + "probe." + std::to_string(i) + ".";
                measure(q + "norm1", b.norm1, { vision_width, n });
                measure(q + "qkv", b.qkv, { 3 * vision_width, n });
                measure(q + "pooled", b.pooled, { vision_width, n });
                measure(q + "attention", b.attention, { vision_width, n });
                measure(q + "norm2", b.norm2, { vision_width, n });
                measure(q + "up", b.up, { 4 * vision_width, n });
                measure(q + "activation", b.activation, { 4 * vision_width, n });
                measure(q + "down", b.down, { vision_width, n });
            }
            measure(p + "layer." + std::to_string(i), v.hidden[i], { vision_width, n });
        }
        measure(p + "merger.norm", v.merger_norm, { vision_width, n });
        measure(p + "merger.up", v.merger_up, { 4 * vision_width, n / 4 });
        measure(p + "merger.activation", v.merger_activation, { 4 * vision_width, n / 4 });
        measure(p + "merger", v.merged, { decoder_width, n / 4 });
    }
    void decode(const string & phase, const decoder_outputs & o, int n) {
        require(int(o.hidden.size()) == spec.layers() && o.cache.layers.size() == o.hidden.size(), phase);
        for (int i = 0; i < spec.layers(); ++i) {
            auto index = std::to_string(i);
            measure(phase + ".decoder.layer." + index, o.hidden[i], { decoder_width, n, 1 });
            if (phase == "full_prefix") continue;
            const auto & c = o.cache.layers[i];
            auto key = phase + ".cache." + index + ".";
            if (spec.recurrent[i] == '1') {
                measure(key + "conv_states", c.conv, { 4, spec.qkv, 1 });
                measure(key + "recurrent_states", c.recurrent, { 128, 128, spec.heads, 1 });
            } else {
                measure(key + "keys", c.attention.keys, { 256, o.cache.tokens, kv_heads, 1 });
                measure(key + "values", c.attention.values, { 256, o.cache.tokens, kv_heads, 1 });
            }
        }
        measure(phase + ".decoder.norm", o.norm, { decoder_width, n, 1 });
        measure(phase + ".logits", o.logits, { vocab, 1 });
    }
};

int argmax(const floats & v) {
    require(v.size() == vocab && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "logits");
    return int(std::max_element(v.begin(), v.end()) - v.begin());
}
void top(const floats & v) {
    int a = argmax(v), b = a == 0 ? 1 : 0;
    for (int i = 0; i < vocab; ++i)
        if (i != a && v[i] > v[b]) b = i;
    std::printf(" %d %d %.9g", a, b, v[a] - v[b]);
}

struct crop {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;

    void load(const char * path) {
        // Restrict the probe to 8-bit PNG crops which Nuqta leaves at native
        // size. Refuse pages requiring the separate Lanczos preparation step.
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto length = file.tellg();
        require(length > 0 && length <= 16 * 1024 * 1024, "PNG file size");
        std::vector<uint8_t> bytes(static_cast<size_t>(length));
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char *>(bytes.data()), length)), "PNG input");
        int channels = 0;
        require(stbi_info_from_memory(bytes.data(), int(length), &w, &h, &channels) &&
                    !stbi_is_16_bit_from_memory(bytes.data(), int(length)) && w > 0 && h > 0 && w <= 32768 &&
                    h <= 32768 && w * h <= 2400000 && (std::min(w, h) < 450 || std::max(w, h) > 2 * std::min(w, h)),
                "expected an 8-bit PNG crop");
        int rh = 0, rw = 0, bound = 0;
        require(planned_size(h, w, {}, rh, rw, bound) && rh >= 32 && rw >= 32 && int64_t(rh) * rw / 256 <= bound,
                "outside native patch bound");
        int width = 0, height = 0;
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgba(
            stbi_load_from_memory(bytes.data(), int(length), &width, &height, &channels, 4), stbi_image_free);
        require(rgba && width == w && height == h, "PNG decode");
        rgb.resize(size_t(w) * h * 3);
        for (int i = 0; i < w * h; ++i) {
            int alpha = rgba.get()[4 * i + 3];
            for (int j = 0; j < 3; ++j)
                rgb[3 * i + j] = uint8_t((alpha * rgba.get()[4 * i + j] + (255 - alpha) * 255 + 127) / 255);
        }
    }
};

#include "test_nuqta_ocr_operators.h"
#include "test_nuqta_ocr_vision23.h"
#include "test_nuqta_ocr_cross.h"
#include "test_nuqta_ocr_prefill.h"

void run(diagnostic & test, const core_gguf::tensor_map & weights, const string & mode,
         const nuqta_ocr::tokenizer * tokenizer, const crop & input, diagnostic * history, cross_replay * cross) {
    auto decoder = decoder_for(weights);
    vision_weights visual;
    const bool independent = mode == "--read";
    const bool trace = mode == "--trace-prefill";
    if (trace) {
        test.label = "TRACE";
        decoder.layers.resize(2);
        require(test.ref.meta("general.architecture") == "nuqta_ocr_prefill" && test.ref.tensor_names().size() == 15,
                "prefill inventory");
    }
    image_inputs image;
    if (tokenizer) {
        require(preprocess_rgb(input.rgb.data(), input.h, input.w, {}, image), "native preprocess");
        if (!independent) {
            auto original = test.values("input.rgb", { 3, input.w, input.h });
            require(std::equal(original.begin(), original.end(), input.rgb.begin(), input.rgb.end()),
                    "original RGB mismatch");
        }
    } else {
        auto rgb_shape = test.ref.shape("input.rgb");
        require(rgb_shape.size() == 3 && rgb_shape[0] == 3 && rgb_shape[1] <= 32768 && rgb_shape[2] <= 32768,
                "RGB shape");
        auto pixels = test.values("input.rgb", rgb_shape);
        for (float x : pixels) require(x >= 0 && x <= 255 && x == std::floor(x), "RGB value");
        std::vector<uint8_t> rgb(pixels.begin(), pixels.end());
        require(preprocess_rgb(rgb.data(), int(rgb_shape[2]), int(rgb_shape[1]), {}, image), "preprocess");
    }
    int n = int(image.patches.size() / 1536);
    if (!independent)
        test.measure("input.image_grid_thw", floats(image.grid.begin(), image.grid.end()), { 3, 1 }, true);
    if (!independent) test.measure("input.pixel_values", image.patches, { 1536, n });
    auto ids = tokenizer ? tokenizer->prompt(n / 4) : test.ids("input.input_ids", 4096);
    if (tokenizer && !independent) {
        require(ids == test.ids("input.input_ids", 4096), "native prompt differs from original");
        std::printf("FRONTEND rgb=exact prompt=exact tokens=%zu\n", ids.size());
    }
    int t = int(ids.size());
    std::vector<int> modalities;
    for (int id : ids) modalities.push_back(id == 248056);
    if (!independent)
        test.measure("input.mm_token_type_ids", floats(modalities.begin(), modalities.end()), { t, 1 }, true);
    position_outputs positions;
    require(image_positions(modalities, image.grid, 2, positions), "positions");
    if (!independent && !trace) test.measure("prefill.decoder.position_ids", positions.generation, { t, 1, 4 }, true);
    vision_outputs v;
    require(map_probe_vision(weights, visual) &&
                vision_cpu(visual, vision_profile(), image.patches.data(), n, image.grid, threads, v),
            "vision");
    if (trace)
        test.measure("prefill.vision.merger", v.merged, { decoder_width, n / 4 });
    else if (!independent)
        test.vision(v, n);
    if (mode == "--inject-merger") v.merged = test.values("prefill.vision.merger", { decoder_width, n / 4 });
    floats hidden;
    require(embed_cpu(decoder.embedding, ids, hidden), "embedding");
    size_t off = 0;
    for (int i = 0; i < t; ++i)
        if (modalities[i]) {
            require(off + decoder_width <= v.merged.size(), "merge overflow");
            std::copy_n(v.merged.data() + off, decoder_width, hidden.data() + decoder_width * i);
            off += decoder_width;
        }
    require(off == v.merged.size(), "unused image tokens");
    if (!independent) test.measure("prefill.decoder.inputs_embeds", hidden, { decoder_width, t, 1 });
    decoder_outputs current;
    converted_weight_cache cache(converted_weight_cache::maximum_budget);
    // Each vocabulary row is independent. Reuse the decoder's first tile and
    // project the remaining tied rows from the same final normalized state.
    constexpr int tile_rows = 32768;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> head_context(nullptr, ggml_free);
    std::vector<ggml_tensor *> head_tiles;
    if (large) {
        const size_t count = (vocab + tile_rows - 1) / tile_rows;
        head_context.reset(ggml_init({ count * ggml_tensor_overhead(), nullptr, true }));
        require(bool(head_context), "head context");
        const auto row_bytes = decoder.head->nb[1];
        for (int first = 0; first < vocab; first += tile_rows) {
            auto * tile = ggml_view_2d(head_context.get(), decoder.head, decoder_width,
                                       std::min(tile_rows, vocab - first), row_bytes, size_t(first) * row_bytes);
            require(tile && ggml_backend_view_init(tile) == GGML_STATUS_SUCCESS, "head tile");
            head_tiles.push_back(tile);
        }
        decoder.head = head_tiles.front();
    }
    cache.get(decoder.head, threads);
    auto decode_step = [&](const floats & values, const floats & axes, int tokens, const decoder_cache * previous,
                           decoder_outputs & output) {
        if (!decoder_cpu(decoder, attention_profile(), values.data(), axes.data(), 1, tokens, threads, previous, output,
                         &cache))
            return false;
        if (large) {
            output.logits.reserve(vocab);
            const float * last = output.norm.data() + size_t(tokens - 1) * decoder_width;
            for (size_t i = 1; i < head_tiles.size(); ++i) {
                std::vector<floats> logits;
                if (!project_cpu({ head_tiles[i] }, last, decoder_width, 1, threads, logits)) return false;
                output.logits.insert(output.logits.end(), logits[0].begin(), logits[0].end());
            }
        }
        return output.logits.size() == vocab;
    };
    require(decode_step(hidden, positions.axes, t, nullptr, current), "prefill");
    if (trace) {
        trace_prefill(test, decoder, current, hidden, modalities, cache);
        require(test.names.size() == 51, "prefill trace coverage");
        std::printf("TRACED comparisons=%zu strict_failures=%d\n", test.names.size(), test.failures);
        return;
    }
    auto advance = [&](decoder_outputs & state, int id, bool observe) {
        floats token, axes;
        int past = state.cache.tokens;
        require(cached_positions(past, 1, positions.rope_delta, axes) && embed_cpu(decoder.embedding, { id }, token),
                "cache positions");
        if (observe) {
            test.measure("cached.decoder.position_ids", { axes[0] }, { 1, 1, 1 }, true);
            test.measure("cached.decoder.inputs_embeds", token, { decoder_width, 1, 1 });
        }
        decoder_outputs next;
        require(decode_step(token, axes, 1, &state.cache, next), "decode");
        state = std::move(next);
        if (observe) test.decode("cached", state, 1);
    };
    if (independent) {
        std::vector<int> generated;
        for (int i = 0; i < 256; ++i) {
            int selected = argmax(current.logits);
            generated.push_back(selected);
            if (stop(selected)) {
                auto text = tokenizer->decode(generated);
                require(!text.empty(), "empty generation");
                std::fprintf(stderr, "prompt=%zu generated=%zu eos=%d\n", ids.size(), generated.size(), selected);
                require(std::fwrite(text.data(), 1, text.size(), stdout) == text.size() && !std::fflush(stdout),
                        "output");
                return;
            }
            advance(current, selected, false);
        }
        throw std::runtime_error("truncated generation");
    }
    test.decode("prefill", current, t);
    if (mode != "full") {
        require(test.names.size() == compared_prefill, "prefill coverage");
        std::printf("PARTIAL %s strict_failures=%d\n", mode.c_str(), test.failures);
        return;
    }
    auto expected = test.ids("generated.ids", 256);
    require(expected.size() >= 2 && stop(expected.back()) && !std::any_of(expected.begin(), expected.end() - 1, stop),
            "EOS");
    // Share an identical prefix. At the first disagreement, fork the untouched cache
    // and finish independent greedy decoding without feeding it any reference IDs.
    std::vector<int> greedy;
    int first = -1;
    for (int i = 0; i < int(expected.size()); ++i) {
        string step = std::to_string(i);
        // State i precedes score i, after consuming exactly i original IDs.
        // Never observe the free-running branch after a decision mismatch.
        if (history) {
            require(current.cache.tokens == t + i, "cache history length");
            if (cross) cross->step(i, i ? 1 : t, decoder.layers.at(1), current, *history, cache);
            for (int layer : nuqta_ocr::history_layers) {
                string key = nuqta_ocr::history_key(i, layer);
                history->measure(key, current.cache.layers.at(layer).recurrent, { 128, 128, spec.heads, 1 });
            }
        }
        floats pos = positions.generation;
        if (i > 0) {
            require(cached_positions(t + i - 1, 1, positions.rope_delta, pos), "cached positions");
            pos.insert(pos.begin(), float(t + i - 1));
        }
        test.measure("generated." + step + ".decoder.position_ids", pos, { i == 0 ? t : 1, 1, 4 }, true);
        string name = "generated.scores." + step;
        test.measure(name, current.logits, { vocab, 1 });
        auto original = test.values(name, { vocab, 1 });
        require(argmax(original) == expected[i], "reference score/ID disagreement");
        std::printf("STEP %d", i);
        top(original);
        top(current.logits);
        std::puts("");
        std::fflush(stdout);
        if (first < 0) {
            greedy.push_back(argmax(current.logits));
            if (greedy.back() != expected[i]) {
                first = i;
                auto branch = current;
                while (!stop(greedy.back()) && greedy.size() < 256) {
                    advance(branch, greedy.back(), false);
                    greedy.push_back(argmax(branch.logits));
                }
            }
        }
        if (i + 1 < int(expected.size())) advance(current, expected[i], i == 0);
    }
    floats last;
    require(embed_cpu(decoder.embedding, { expected[0] }, last), "prefix embedding");
    hidden.insert(hidden.end(), last.begin(), last.end());
    modalities.push_back(0);
    require(image_positions(modalities, image.grid, 2, positions), "full positions");
    test.measure("full_prefix.decoder.position_ids", positions.generation, { t + 1, 1, 4 }, true);
    test.measure("full_prefix.decoder.inputs_embeds", hidden, { decoder_width, t + 1, 1 });
    decoder_outputs full;
    require(decode_step(hidden, positions.axes, t + 1, nullptr, full), "full prefix");
    test.decode("full_prefix", full, t + 1);
    require(test.names.size() == compared_full + 2 * expected.size(), "generation coverage");
    if (history) {
        require(history->names.size() == nuqta_ocr::history_layers.size() * expected.size(),
                "incomplete recurrent history");
        std::printf("HISTORY steps=%zu comparisons=%zu strict_failures=%d\n", expected.size(), history->names.size(),
                    history->failures);
    }
    if (tokenizer) {
        auto original = tokenizer->decode(expected);
        auto bytes = test.values("input.decoded_utf8", { int64_t(original.size()) });
        require(std::equal(bytes.begin(), bytes.end(), reinterpret_cast<const unsigned char *>(original.data())),
                "native decoding of original IDs differs");
        std::printf("NATIVE_TEXT \"%s\"\n", core_json::json_escape_strict(tokenizer->decode(greedy)).c_str());
    }
    std::printf("GREEDY");
    for (int token : greedy) std::printf(" %d", token);
    std::printf("\nCOMPLETE steps=%zu min_cos=%.9g strict_failures=%d first_diff=%d eos=%d\n", expected.size(),
                test.minimum, test.failures, first, int(stop(greedy.back())));
    require(stop(greedy.back()), "truncated generation");
}
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    try {
        auto start = std::chrono::steady_clock::now();
        const bool read = argc == 5 && string(argv[2]) == "--read";
        const bool replay = argc == 8 && string(argv[3]) == "--cross";
        const bool track = replay || (argc == 7 && string(argv[3]) == "--history");
        const bool png = track || (argc == 6 && string(argv[3]) == "--png");
        string mode = read ? "--read" : argc == 4 ? argv[3] : "full";
        const bool audit = mode == "--operators" || mode == "--linear";
        const bool last_vision = mode == "--vision23";
        require(read || png || audit || last_vision || argc == 3 ||
                    (argc == 4 && (mode == "--prefill" || mode == "--inject-merger" || mode == "--trace-prefill")),
                "weights.gguf {--read tokenizer.json crop.png | ref.gguf "
                "[--operators|--linear|--vision23|--prefill|--trace-prefill|--inject-merger|--png "
                "tokenizer.json crop.png|--history history.gguf tokenizer.json crop.png|"
                "--cross history.gguf cross.gguf tokenizer.json crop.png]}");
        crop input;
        std::unique_ptr<nuqta_ocr::tokenizer> tokenizer;
        require(!large || (!track && !audit && mode != "--trace-prefill"), "unsupported 4B diagnostic mode");
        require(!last_vision || large, "vision23 requires the 4B probe");
        if (read || png) {
            input.load(argv[argc - 1]);
            tokenizer = std::make_unique<nuqta_ocr::tokenizer>(
                argv[argc - 2], large ? nuqta_ocr::tokenizer::profile::large : nuqta_ocr::tokenizer::profile::small);
        }
        auto meta = std::unique_ptr<gguf_context, decltype(&gguf_free)>(core_gguf::open_metadata(argv[1]), gguf_free);
        require(
            meta && core_gguf::kv_str(meta.get(), "general.architecture", "") == "nuqta_ocr_probe" &&
                core_gguf::kv_str(meta.get(), "nuqta.recurrent", "") == spec.recurrent &&
                core_gguf::kv_str(meta.get(), "nuqta.source_revision", "") ==
                    (large ? "fc8aea831e4280bbe6bd34418ad7d4bcd321e516" : "a82bd43ace70f6bc3139a65e671541b6245a7ca6"),
            "unexpected weights");
        diagnostic test, history;
        cross_replay cross;
        if (!read) require(test.ref.load(argv[2]), "reference");
        if (track) {
            const auto steps = test.ids("generated.ids", 256).size();
            require(nuqta_ocr::load_history(history.ref, argv[4], argv[2], steps), "history reference mismatch");
            history.label = "STATE";
            if (replay) cross.load(argv[5], argv[4], steps);
        }
        auto backend =
            std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(ggml_backend_cpu_init(), ggml_backend_free);
        core_gguf::WeightLoad loaded;
        auto cleanup = std::unique_ptr<core_gguf::WeightLoad, void (*)(core_gguf::WeightLoad *)>(
            &loaded, [](auto * p) { core_gguf::free_weights(*p); });
        require(backend && core_gguf::load_weights(argv[1], backend.get(), "nuqta-probe", loaded, large), "load");
        if (last_vision) {
            vision23(test, loaded.tensors);
            return test.failures ? 1 : 0;
        }
        if (audit) {
            operators(test, loaded.tensors, mode == "--operators");
            return test.failures ? 1 : 0;
        }
        run(test, loaded.tensors, mode, tokenizer.get(), input, track ? &history : nullptr, replay ? &cross : nullptr);
        if (replay) {
            require(cross.names.size() == 4 + 10 * (test.ids("generated.ids", 256).size() - 1), "cross coverage");
            std::printf("CROSSED comparisons=%zu strict_failures=%d\n", cross.names.size(), cross.failures);
        }
        if (read) return 0;
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        long peak_kib = -1;
#ifdef __linux__
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) peak_kib = usage.ru_maxrss;
#endif
        std::printf("METRICS comparisons=%zu calibrated_failures=%d seconds=%.3f peak_kib=%ld\n", test.names.size(),
                    test.calibrated_failures, seconds, peak_kib);
        // Keep the strict exit status independent of calibrated or quantized decisions.
        return (test.failures || history.failures || cross.failures) ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Invalid or incomplete probe: %s\n", e.what());
        return 2;
    }
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
