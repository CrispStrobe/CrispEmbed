// Diff the native PP-LCNet text-line orientation classifier against the
// original Paddle predictor (tools/dump_pplcnet_orientation_reference.py).
//
//   test-pplcnet-orientation-diff <PP-LCNet_x1_0_textline_ori.gguf> <reference.gguf>
//
// For every sample: the preprocessed network input must match the blueprint's
// (row cosine and max-abs, plus the norms), the softmax output must match
// Paddle's within 2e-3, and the predicted angle must equal both Paddle's and
// the rendered orientation. PPLCNET_ORIENTATION_GRAPH=1 with
// PPLCNET_ORIENTATION_GRAPH_PIPELINE=1 runs the same checks on the ggml graph.
#include "core/clean_exit.h"
#include "crispembed_diff.h"
#include "pplcnet_orientation.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static double norm(const float * v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)v[i] * v[i];
    return std::sqrt(s);
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <pplcnet-orientation.gguf> <reference.gguf>\n", argv[0]);
        return 2;
    }
    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) return 3;
    auto * ctx = pplcnet_orientation::init(argv[1], 1);
    if (!ctx) return 4;

    int failures = 0, samples = 0;
    for (int i = 0;; ++i) {
        const std::string idx = std::to_string(i);
        const auto image = ref.get_f32("image_" + idx);
        if (!image.first) break;
        const auto shape = ref.shape("image_" + idx); // gguf order: [3, W, H]
        const auto input = ref.get_f32("input_" + idx);
        const auto probs = ref.get_f32("probs_" + idx);
        const auto expect = ref.get_f32("expect_" + idx);
        if (shape.size() != 3 || shape[0] != 3 || !input.first || !probs.first || probs.second != 2 || !expect.first) {
            std::printf("pplcnet-diff sample %d MALFORMED\n", i);
            failures++;
            continue;
        }
        samples++;
        const int width = (int)shape[1], height = (int)shape[2];
        std::vector<uint8_t> px(image.second);
        for (size_t k = 0; k < image.second; ++k) px[k] = (uint8_t)image.first[k];

        const auto x = pplcnet_orientation::preprocess(px.data(), width, height, 3);
        const auto in_report = ref.compare("input_" + idx, x.data(), x.size(), 0); // rows of 160 (ne[0])
        const bool in_ok = x.size() == input.second && in_report.is_pass(0.99999f) && in_report.max_abs < 1e-4f;

        const auto r = pplcnet_orientation::classify_raw(ctx, px.data(), width, height, 3);
        const float d0 = std::fabs(r.probabilities[0] - probs.first[0]);
        const float d1 = std::fabs(r.probabilities[1] - probs.first[1]);
        const int paddle_angle = probs.first[0] >= probs.first[1] ? 0 : 180;
        const bool out_ok = d0 < 2e-3f && d1 < 2e-3f && r.angle == paddle_angle && r.angle == (int)expect.first[0];
        std::printf("pplcnet-diff sample %d %dx%d input cos_min=%.7f max_abs=%.2e |mine|=%.4f |ref|=%.4f  "
                    "probs mine=%.6f/%.6f paddle=%.6f/%.6f angle=%d paddle=%d rendered=%d  %s\n",
                    i, width, height, in_report.cos_min, in_report.max_abs, norm(x.data(), x.size()),
                    norm(input.first, input.second), r.probabilities[0], r.probabilities[1], probs.first[0],
                    probs.first[1], r.angle, paddle_angle, (int)expect.first[0], in_ok && out_ok ? "PASS" : "FAIL");
        if (!in_ok || !out_ok) failures++;
    }
    pplcnet_orientation::free(ctx);
    std::printf("pplcnet-diff %d samples, %d failures\n", samples, failures);
    core_util::clean_exit(samples > 0 && failures == 0 ? 0 : 1);
}
