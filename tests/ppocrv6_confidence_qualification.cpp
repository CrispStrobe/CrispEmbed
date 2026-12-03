// Explicit qualification driver: production line/page APIs, no alternate decoder.
#include "core/clean_exit.h"
#include "core/env_gate.h"
#include "ocr_orchestrator.h"
#include "ppocrv6_ocr.h"
#include "stb_image.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void hex(const std::string & value) {
    for (unsigned char c : value) std::printf("%02x", unsigned(c));
}

static int run(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "batch-controls") == 0) {
        auto * ctx = ppocrv6_ocr_init(argv[2], 2);
        if (!ctx) return 2;
        int w = 0, h = 0, channels = 0;
        auto * pixels = stbi_load(argv[3], &w, &h, &channels, 3);
        if (!pixels) {
            ppocrv6_ocr_free(ctx);
            return 3;
        }
        const int half = w / 2;
        std::vector<uint8_t> narrow(size_t(half) * h * 3);
        for (int y = 0; y < h; ++y)
            std::memcpy(narrow.data() + size_t(y) * half * 3, pixels + size_t(y) * w * 3, size_t(half) * 3);
        std::vector<uint8_t> blank(size_t(w) * h * 3, 255);
        constexpr int count = 6;
        const uint8_t * inputs[] = { pixels, narrow.data(), pixels, nullptr, pixels, blank.data() };
        int widths[] = { w, half, w, w, w, w }, heights[] = { h, h, h, h, h, h }, colors[] = { 3, 3, 3, 3, 3, 3 };
        int capacities[] = { 4096, 4096, 1, 4096, 4096, 4096 }, old_lengths[count] = {}, new_lengths[count] = {};
        char old_buffers[count][4096] = {}, new_buffers[count][4096] = {};
        char * old_outputs[] = {
            old_buffers[0], old_buffers[1], old_buffers[2], old_buffers[3], nullptr, old_buffers[5]
        };
        char * new_outputs[] = {
            new_buffers[0], new_buffers[1], new_buffers[2], new_buffers[3], nullptr, new_buffers[5]
        };
        float means[count] = { 0.123f, 0.123f, 0.123f, 0.123f, 0.123f, 0.123f };
        int old_count = ppocrv6_ocr_recognize_raw_batch(ctx, inputs, widths, heights, colors, count, old_outputs,
                                                        capacities, old_lengths);
        int new_count = ppocrv6_ocr_recognize_raw_batch_with_confidence(ctx, inputs, widths, heights, colors, count,
                                                                        new_outputs, capacities, new_lengths, means);
        bool valid = old_count == new_count && new_count == 4;
        for (int i = 0; i < count; ++i)
            valid = valid && old_lengths[i] == new_lengths[i] && std::strcmp(old_buffers[i], new_buffers[i]) == 0;
        for (int i : { 0, 1, 5 }) valid = valid && std::isfinite(means[i]) && means[i] >= 0 && means[i] <= 1;
        valid = valid && new_lengths[0] > 0 && new_lengths[1] > 0 && new_lengths[2] == 0 && means[2] == -1 &&
                means[3] == -1 && means[4] == -1;
        // Two different valid scores make an accidental constant/wrong-index
        // result observable. No decoded gold claim is made for the white crop.
        valid = valid && (std::fabs(means[0] - means[5]) > 1e-6f || std::fabs(means[1] - means[5]) > 1e-6f);
        // Reorder the same members, capacities and invalid/uncopied outputs.
        // Every width group keeps exactly the same shape: no scalar/fused or
        // different-batch-size numerical comparisons enter this order proof.
        const int permutation[count] = { 5, 2, 1, 4, 0, 3 };
        const uint8_t * permuted_inputs[count];
        int permuted_widths[count], permuted_heights[count], permuted_colors[count], permuted_capacities[count];
        int permuted_lengths[count] = {};
        char permuted_buffers[count][4096] = {};
        char * permuted_outputs[count];
        float permuted_means[count];
        for (int j = 0; j < count; ++j) {
            int i = permutation[j];
            permuted_inputs[j] = inputs[i];
            permuted_widths[j] = widths[i];
            permuted_heights[j] = heights[i];
            permuted_colors[j] = colors[i];
            permuted_capacities[j] = capacities[i];
            permuted_outputs[j] = i == 4 ? nullptr : permuted_buffers[j];
            permuted_means[j] = 0.123f;
        }
        int permuted_count = ppocrv6_ocr_recognize_raw_batch_with_confidence(
            ctx, permuted_inputs, permuted_widths, permuted_heights, permuted_colors, count, permuted_outputs,
            permuted_capacities, permuted_lengths, permuted_means);
        valid = valid && permuted_count == new_count;
        for (int j = 0; j < count; ++j) {
            int i = permutation[j];
            valid = valid && permuted_lengths[j] == new_lengths[i] &&
                    std::strcmp(permuted_buffers[j], new_buffers[i]) == 0 && std::isfinite(permuted_means[j]) &&
                    std::fabs(permuted_means[j] - means[i]) <= 1e-6f;
            if (means[i] == -1) valid = valid && permuted_means[j] == -1;
            std::printf("BATCH_ORDER %d %d %.9g %.9g\n", j, i, permuted_means[j], means[i]);
        }
        float unavailable = 0.123f;
        valid = valid && !ppocrv6_ocr_recognize_raw_with_confidence(nullptr, pixels, w, h, 3, nullptr, &unavailable) &&
                unavailable == -1;
        int failed = ppocrv6_ocr_recognize_raw_batch_with_confidence(nullptr, inputs, widths, heights, colors, count,
                                                                     new_outputs, capacities, new_lengths, means);
        valid = valid && failed == 0;
        for (float mean : means) valid = valid && mean == -1;
        stbi_image_free(pixels);
        ppocrv6_ocr_free(ctx);
        std::puts(valid ? "PASS same-shape permutation/score-order/truncation/uncopied/invalid/stale batch controls"
                        : "FAIL batch controls");
        return valid ? 0 : 7;
    }
    if (argc == 4 && std::strcmp(argv[1], "line") == 0) {
        auto * ctx = ppocrv6_ocr_init(argv[2], 2);
        if (!ctx) return 2;
        int w = 0, h = 0, channels = 0, bytes = 0;
        auto * pixels = stbi_load(argv[3], &w, &h, &channels, 3);
        if (!pixels) {
            ppocrv6_ocr_free(ctx);
            return 3;
        }
        const bool probability = core_env::on("CRISPEMBED_PPOCRV6_REC_CONFIDENCE");
        float mean = -1.0f;
        const char * text = probability ? ppocrv6_ocr_recognize_raw_with_confidence(ctx, pixels, w, h, 3, &bytes, &mean)
                                        : ppocrv6_ocr_recognize_raw(ctx, pixels, w, h, 3, &bytes);
        std::printf("TEXT ");
        if (text && bytes >= 0) hex(std::string(text, size_t(bytes)));
        std::printf("\n");
        if (probability) std::printf("CTC_MEAN %.9g\n", mean);
        stbi_image_free(pixels);
        ppocrv6_ocr_free(ctx);
        return text && bytes > 0 ? 0 : 4;
    }
    if (argc == 5 && std::strcmp(argv[1], "page") == 0) {
        using namespace ocr_orchestrator;
        config cfg;
        cfg.router = false;
        chain c;
        c.type = source_type::auto_detect;
        stage s;
        s.eng = engine::ppocrv6;
        s.model_a = argv[2];
        s.model_b = argv[3];
        s.accept.min_chars = 1;
        s.accept.min_confidence = 0;
        c.stages.push_back(s);
        cfg.chains.push_back(c);
        context * ctx = nullptr;
        if (!load(&ctx, cfg, 2)) return 5;
        const auto result = run_file(ctx, argv[4]);
        std::printf("PAGE %zu %.9g\n", result.regions.size(), result.mean_confidence);
        std::printf("TEXT ");
        hex(result.full_text);
        std::printf("\n");
        bool valid = result.stages_tried == 1 && !result.regions.empty();
        for (const auto & r : result.regions) {
            std::printf("REGION %.9g %.9g %.9g %.9g %.9g %.9g %.9g ", r.box.x, r.box.y, r.box.w, r.box.h, r.box.score,
                        r.confidence, r.rec_confidence);
            hex(r.text);
            std::printf("\n");
            valid = valid && std::isfinite(r.confidence) && r.confidence >= 0 && r.confidence <= 1 &&
                    r.confidence == r.box.score && r.char_conf.empty() &&
                    (core_env::on("CRISPEMBED_PPOCRV6_REC_CONFIDENCE")
                         ? std::isfinite(r.rec_confidence) && r.rec_confidence >= 0 && r.rec_confidence <= 1
                         : r.rec_confidence == -1.0f);
        }
        free(ctx);
        return valid ? 0 : 6;
    }
    std::fprintf(stderr, "usage: %s line REC IMAGE | page DET REC IMAGE\n", argv[0]);
    return 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
