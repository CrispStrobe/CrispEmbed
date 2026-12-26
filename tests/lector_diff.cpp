#include "core/clean_exit.h"
#include "qwen35_ocr.h"
#include "qwen35_frontend.h"
#include "qwen35_decoder.h"
#include "qwen35_positions.h"
#include "qwen35_vision.h"
#include "crispembed_diff.h"
#include "qwen35_parity.h"
#include "ggml-cpu.h"
#define STB_IMAGE_IMPLEMENTATION
#include "../ggml/examples/stb_image.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

static void gate(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
// Test-only access to the actual profile mapping and the read-only logit tap.
// No extra public ABI or changes to the production observers.
#include "../src/qwen35_ocr.cpp"
#include "../src/qwen35_decoder.cpp"

// Only the diagnostic decoder materializes F32 weights. A 2560 x 248320
// projection exceeds project_cpu's 512 Mi-element guard. Run the existing
// hidden-only implementation and the existing bounded row projector.
// Free generation below keeps the unmodified owning graph path.
static bool diagnostic_decoder(const qwen35_ocr::decoder_weights & w, const qwen35_ocr::attention_config & c,
                               const float * input, const float * positions, int batch, int tokens, int threads,
                               const qwen35_ocr::decoder_cache * previous, qwen35_ocr::decoder_outputs & output) {
    if (batch != 1 || !w.head || w.head != w.embedding || w.head->ne[0] != 2560 ||
        w.head->ne[1] != 248320 || w.layers.size() != 32) return false;
    if (!qwen35_ocr::decoder_impl(w, c, input, positions, batch, tokens, threads, previous, output, nullptr, true)) {
        std::printf("INCOMPLETE hidden layers=%zu tokens=%d\\n", output.hidden.size(), tokens);
        return false;
    }
    if (output.norm.size() != size_t(tokens) * 2560) return false;
    return qwen35_ocr::project_rows_cpu(w.head, output.norm.data() + (tokens - 1) * 2560, 2560,
                                        1, threads, 256, output.logits);
}

static int failures = 0;
static bool measure(const crispembed_diff::Ref & ref, const std::string & name, const std::vector<float> & values) {
    const auto r = ref.compare(name, values.data(), values.size());
    if (!r.found || r.n_elem != values.size() || values.empty() ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }) ||
        !std::isfinite(r.cos_min) || !std::isfinite(r.cos_global) || !std::isfinite(r.max_abs))
        return false;
    // Diagnostic measurements, never replace or relax the F16 parity gates.
    std::printf("METRIC %s n=%zu cos_min=%.9f cos_global=%.9f max_abs=%.9g mean_abs=%.9g rms=%.9g norms=%.9g/%.9g\n",
                name.c_str(), r.n_elem, r.cos_min, r.cos_global, r.max_abs, r.mean_abs, r.rms, r.mine_norm, r.ref_norm);
    if (!qwen35_compare(ref, name, values)) ++failures;
    return true;
}
static int best(const std::vector<float> & scores) {
    return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

static int run(int argc, char ** argv) {
    if (argc != 4) return 2;
    const int token_cap = 64;
    gate("CRISPEMBED_LECTOR_OCR", "1");
    gate("CRISPEMBED_QWEN35_STREAM_PROJECTION", "1");
    gate("CRISPEMBED_QWEN35_OCR", "1");
    gate("CRISPEMBED_QWEN35_QUANT", "1");
    crispembed_diff::Ref ref;
    if (!ref.load(argv[3])) return 2;
    const auto expected = ref.get_f32("generated.ids");
    const auto expected_bytes = ref.get_f32("input.decoded_utf8");
    const auto expected_length = ref.get_f32("input.decoded_length");
    if (!expected.first || !expected.second || expected.second > size_t(token_cap) || !expected_bytes.first) return 2;
    int w = 0, h = 0, channels = 0;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(stbi_load(argv[2], &w, &h, &channels, 3),
                                                                   stbi_image_free);
    if (!rgb) return 2;
    using owner = std::unique_ptr<qwen35_ocr_context, decltype(&qwen35_ocr_free)>;
    owner context(qwen35_ocr_init(argv[1], 4), qwen35_ocr_free);
    if (!context || !qwen35_ocr_lector_size(context.get()) ||
        !qwen35_ocr_set_max_tokens(context.get(), token_cap)) return 2;
    auto & decoder = context->decoder;
    auto & tokenizer = context->tokenizer;
    auto & visual = context->vision;
    const size_t width = decoder.embedding->ne[0];
    qwen35_ocr::image_inputs image;
    std::vector<int> ids, modalities;
    std::string rendered;
    if (!qwen35_ocr::preprocess_rgb(rgb.get(), h, w, tokenizer.image_limits(), image) ||
        !tokenizer.image_prompt("", int(image.patches.size() / 1536 / 4), ids, modalities, rendered))
        return 2;
    const auto official_ids = ref.get_f32("input.input_ids");
    if (!official_ids.first || official_ids.second != ids.size()) return 2;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] != int(official_ids.first[i])) return 1;
    qwen35_ocr::position_outputs positions;
    qwen35_ocr::vision_outputs vision;
    if (!qwen35_ocr::image_positions(modalities, image.grid, 2, positions) ||
        !qwen35_ocr::vision_cpu(visual, context->vision_cfg, image.patches.data(), int(image.patches.size() / 1536), image.grid, 4,
                                vision))
        return 2;
    bool ok = measure(ref, "input.pixel_values", image.patches);
    ok &= measure(ref, "input.image_grid_thw", std::vector<float>(image.grid.begin(), image.grid.end()));
    if (vision.hidden.size() != 24) return 2;
    ok &= measure(ref, "prefill.vision.embedded", vision.embedded);
    for (size_t i = 0; i < vision.hidden.size(); ++i)
        ok &= measure(ref, "prefill.vision.layer." + std::to_string(i), vision.hidden[i]);
    ok &= measure(ref, "prefill.vision.merger", vision.merged);
    std::vector<float> hidden;
    if (!qwen35_ocr::embed_cpu(decoder.embedding, ids, hidden)) return 2;
    size_t image_token = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (modalities[i] == 1) {
            if ((image_token + 1) * width > vision.merged.size()) return 2;
            std::copy_n(vision.merged.data() + image_token * width, width, hidden.data() + i * width);
            ++image_token;
        }
    if (image_token * width != vision.merged.size()) return 2;
    ok &= measure(ref, "prefill.decoder.inputs_embeds", hidden);
    qwen35_ocr::decoder_outputs current;
    if (!diagnostic_decoder(decoder, context->attention_cfg, hidden.data(), positions.axes.data(), 1, int(ids.size()), 4, nullptr,
                                 current))
        return 2;
    for (size_t i = 0; i < current.hidden.size(); ++i)
        ok &= measure(ref, "prefill.decoder.layer." + std::to_string(i), current.hidden[i]);
    ok &= measure(ref, "prefill.decoder.norm", current.norm);
    ok &= measure(ref, "prefill.logits", current.logits);
    for (size_t i = 0; i < current.cache.layers.size(); ++i) {
        const auto label = "prefill.cache." + std::to_string(i);
        const auto & c = current.cache.layers[i];
        if (decoder.layers[i].full_attention) {
            ok &= measure(ref, label + ".keys", c.attention.keys);
            ok &= measure(ref, label + ".values", c.attention.values);
        } else {
            ok &= measure(ref, label + ".conv_states", c.conv);
            ok &= measure(ref, label + ".recurrent_states", c.recurrent);
        }
    }
    // Replay just the tied output projection, fed the original last hidden row.
    const auto norm = ref.get_f32("prefill.decoder.norm");
    if (!norm.first || norm.second != ids.size() * width) return 2;
    std::vector<float> projected;
    if (!qwen35_ocr::project_rows_cpu(decoder.head, norm.first + norm.second - width,
                                      int(width), 1, 4, 256, projected)) return 2;
    std::puts("BEGIN_HEAD_ONLY");
    ok &= measure(ref, "prefill.logits", projected);
    std::puts("END_HEAD_ONLY");
    std::vector<int> probe_steps;
    const auto requested_probes = ref.get_f32("diagnostic.decode_probe_steps");
     {
        if (!requested_probes.first || requested_probes.second < 1 || requested_probes.second > 4) return 2;
        for (size_t i = 0; i < requested_probes.second; ++i) {
            const float value = requested_probes.first[i];
            if (!std::isfinite(value) || value != std::floor(value) || value <= 0 || value >= expected.second ||
                (!probe_steps.empty() && value <= probe_steps.back()))
                return 2;
            probe_steps.push_back(int(value));
        }
    }
    size_t probe_count = 0;
    // Teacher forcing is confined to this diagnostic arm. It keeps each score
    // comparison on the original Python prefix even after a quantized argmax differs.
    // The independent owning-context call below generates freely from image/prompt.
    for (size_t step = 0; step < expected.second; ++step) {
        ok &= measure(ref, "generated.scores." + std::to_string(step), current.logits);
        if (std::find(probe_steps.begin(), probe_steps.end(), int(step)) != probe_steps.end()) {
            const auto prefix = "generated.probe." + std::to_string(step) + ".";
            auto observe = [&](const std::string & label, const std::vector<float> & values) {
                ++probe_count;
                ok &= measure(ref, prefix + label, values);
            };
            observe("decoder.inputs_embeds", hidden);
            for (size_t i = 0; i < current.hidden.size(); ++i)
                observe("decoder.layer." + std::to_string(i), current.hidden[i]);
            observe("decoder.norm", current.norm);
            observe("logits", current.logits);
            for (size_t i = 0; i < current.cache.layers.size(); ++i) {
                const auto label = "cache." + std::to_string(i);
                const auto & cache = current.cache.layers[i];
                if (decoder.layers[i].full_attention) {
                    observe(label + ".keys", cache.attention.keys);
                    observe(label + ".values", cache.attention.values);
                } else {
                    observe(label + ".conv_states", cache.conv);
                    observe(label + ".recurrent_states", cache.recurrent);
                }
            }
        }
        const int original = int(expected.first[step]), selected = best(current.logits);
        std::printf("TEACHER step=%zu selected=%d reference=%d same=%d\n", step, selected, original,
                    selected == original);
        if (step + 1 == expected.second) break;
        std::vector<float> coords;
        auto cache = std::move(current.cache);
        if (!qwen35_ocr::embed_cpu(decoder.embedding, { original }, hidden) ||
            !qwen35_ocr::cached_positions(cache.tokens, 1, positions.rope_delta, coords) ||
            !diagnostic_decoder(decoder, context->attention_cfg, hidden.data(), coords.data(), 1, 1, 4, &cache, current))
            return 2;
    }
    if (probe_count != (3 + 3 * decoder.layers.size()) * probe_steps.size()) return 2;
    std::vector<std::vector<float>> free_scores;
    context->logit_observer_user = &free_scores;
    context->logit_observer = [](void * opaque, int step, const float * values, int n) {
        auto & rows = *static_cast<std::vector<std::vector<float>> *>(opaque);
        if (int(rows.size()) == step && n == 248320) rows.emplace_back(values, values + n);
    };
    gate("CRISPEMBED_QWEN35_STREAM_PROJECTION", "0");
    if (!context->graph_kv) return 2;
    int length = 0;
    const auto started = std::chrono::steady_clock::now();
    const char * text = qwen35_ocr_recognize_file(context.get(), argv[2], nullptr, &length);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    int count = 0;
    const auto * generated = qwen35_ocr_token_ids(context.get(), &count);
    int probability_count = 0;
    const auto * probabilities = qwen35_ocr_confidences(context.get(), &probability_count);
    if (!text || !generated || !probabilities || count < 1 || probability_count != count || length < 0) return 2;
    bool exact_ids = count == int(expected.second);
    for (int i = 0; i < count && i < int(expected.second); ++i) exact_ids &= generated[i] == int(expected.first[i]);
    std::string reference;
    size_t reference_length = expected_bytes.second;
    if (expected_length.first) {
        if (expected_length.second != 1 || !std::isfinite(expected_length.first[0]) || expected_length.first[0] < 0 ||
            expected_length.first[0] > float(expected_bytes.second))
            return 2;
        reference_length = size_t(expected_length.first[0]);
    }
    for (size_t i = 0; i < reference_length; ++i) reference.push_back(char(expected_bytes.first[i]));
    std::printf("FREE ids:");
    for (int i = 0; i < count; ++i) std::printf(" %d", generated[i]);
    std::printf("\nFREE confidences:");
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(probabilities[i]) || probabilities[i] < 0 || probabilities[i] > 1) return 2;
        std::printf(" %.9g", probabilities[i]);
    }
    std::printf("\nFREE utf8_hex:");
    for (int i = 0; i < length; ++i) std::printf("%02x", static_cast<unsigned char>(text[i]));
    std::printf("\nFREE ids_exact=%d text_exact=%d stop=%d mean_confidence=%.9g bytes=%d\n", exact_ids,
                std::string(text, size_t(length)) == reference, qwen35_ocr_last_stop(context.get()),
                qwen35_ocr_mean_confidence(context.get()), length);
    std::printf("FREE time_ms=%.9g\n", elapsed_ms);
    if (free_scores.size() != size_t(count)) return 2;
    std::printf("BEGIN_FREE graph=%d\n", bool(context->graph_kv));
    for (int i = 0; i < count && i < int(expected.second); ++i) {
        if (best(free_scores[i]) != generated[i]) return 2;
        ok &= measure(ref, "generated.scores." + std::to_string(i), free_scores[i]);
        if (generated[i] != int(expected.first[i])) break; // divergent prefix beyond this point
    }
    std::puts("END_FREE");
    ok &= exact_ids && std::string(text, size_t(length)) == reference &&
          qwen35_ocr_last_stop(context.get()) == QWEN35_OCR_EOS;
    const std::string observed(text, size_t(length));
    const std::vector<int> observed_ids(generated, generated + count);
    const auto observed_stop = qwen35_ocr_last_stop(context.get());
    context->logit_observer = nullptr;
    context->logit_observer_user = nullptr;
    const char * plain = qwen35_ocr_recognize_file(context.get(), argv[2], nullptr, &length);
    const auto * plain_ids = qwen35_ocr_token_ids(context.get(), &count);
    if (!plain || length < 0 || !plain_ids || count != int(observed_ids.size()) ||
        std::string(plain, size_t(length)) != observed || observed_stop != qwen35_ocr_last_stop(context.get()) ||
        !std::equal(observed_ids.begin(), observed_ids.end(), plain_ids)) return 2;
    std::puts("CONTROL native_observer_off_exact=1");
    std::printf("RESULT exact_finite=%d strict_failures=%d\n", ok, failures);
    if (!ok) return 1;
    return failures ? 3 : 0;
}
int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    core_util::clean_exit(run(argc, argv));
}
