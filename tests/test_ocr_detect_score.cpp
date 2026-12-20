// Hermetic check of the DB postprocess score for thin text lines.
//
// A 5-row line at probability 0.62 on a 0.10 background loses its score to
// the one-pixel dilation ring when the ring is averaged in (issue 71 owner
// review: the first subtitle line of the DBNet street crop). With
// score_undilated the score is taken over thresholded pixels only, as in
// upstream PaddleOCR DBPostProcess, and the line is kept.
#include "core/clean_exit.h"
#include "ocr_detect.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int crispembed_test_main() {
    const int w = 120, h = 40;
    std::vector<float> prob(size_t(w) * h, 0.10f);
    for (int y = 18; y < 23; ++y)
        for (int x = 20; x < 100; ++x) prob[size_t(y) * w + x] = 0.62f;

    int failures = 0;
    auto check = [&](bool ok, const char * what) {
        std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    using ocr_detect::postprocess_probability_map;
    using ocr_detect::score_mode;
    const auto legacy = postprocess_probability_map(prob.data(), h, w, 0.3f, 0.5f, 1.5f, 10, 1.0f, 1.0f, 1, 1000,
                                                    score_mode::fast, false);
    const auto fixed = postprocess_probability_map(prob.data(), h, w, 0.3f, 0.5f, 1.5f, 10, 1.0f, 1.0f, 1, 1000,
                                                   score_mode::fast, true);
    const auto undilated = postprocess_probability_map(prob.data(), h, w, 0.3f, 0.5f, 1.5f, 10, 1.0f, 1.0f, 0, 1000,
                                                       score_mode::fast, true);
    check(legacy.empty(), "dilated-ring score drops the thin line (legacy behaviour kept)");
    check(fixed.size() == 1 && fixed[0].score > 0.61f && fixed[0].score < 0.63f,
          "score_undilated keeps it with the thresholded mean");
    check(fixed.size() == 1 && fixed[0].y <= 18.0f && fixed[0].y + fixed[0].h >= 23.0f, "box covers the line");
    check(undilated.size() == 1 && undilated[0].score == fixed[0].score, "no dilation: flag is a no-op on the score");

    // A hollow upright glyph can have a strong connected component but
    // a weak enclosing rectangle. The Paddle control must still reject it.
    {
        std::vector<float> glyph(size_t(w) * h, 0.0f);
        for (int y = 10; y < 25; ++y)
            for (int x = 20; x < 40; ++x)
                if (y < 13 || y >= 22 || x < 23 || x >= 37) glyph[y * w + x] = 0.92f;
        auto detect = [&](score_mode mode) {
            return postprocess_probability_map(glyph.data(), h, w, 0.2f, 0.6f, 1.4f, 1, 1, 1, 0, 3000, mode);
        };
        check(detect(score_mode::fast).empty(), "Paddle fast score retains the background penalty");
        const auto recovered = detect(score_mode::fast_adaptive);
        check(recovered.size() == 1 && std::fabs(recovered[0].score - 0.92f) < 1e-4f,
              "adaptive scoring recovers a high-confidence upright component");
        for (float & p : glyph) p *= 0.5f;
        check(detect(score_mode::fast_adaptive).empty(), "weak components remain rejected");
    }

    // Fast mode must still return the rotated min-area box, as upstream
    // DBPostProcess (cv2.minAreaRect) does. A 5-row line tilted by 4 degrees
    // used to come back as its axis-aligned extent at angle 0, so the quad
    // crop spanned a band about 26 rows tall instead of the line.
    {
        const int tw = 240, th = 80;
        const float tilt = 4.0f * 3.14159265f / 180.0f;
        std::vector<float> tilted(size_t(tw) * th, 0.05f);
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < tw; ++x) {
                const float u = (x - 120.0f) * std::cos(tilt) + (y - 40.0f) * std::sin(tilt);
                const float v = -(x - 120.0f) * std::sin(tilt) + (y - 40.0f) * std::cos(tilt);
                if (std::fabs(u) <= 100.0f && std::fabs(v) <= 2.5f) tilted[size_t(y) * tw + x] = 0.9f;
            }
        const auto boxes = postprocess_probability_map(tilted.data(), th, tw, 0.3f, 0.6f, 1.5f, 10, 1.0f, 1.0f, 0, 1000,
                                                       score_mode::fast, false);
        const auto adaptive = postprocess_probability_map(tilted.data(), th, tw, 0.3f, 0.6f, 1.5f, 10, 1, 1, 0,
                                                          1000, score_mode::fast_adaptive);
        check(boxes.size() == 1, "tilted line: one box");
        check(adaptive.size() == 1 && boxes.size() == 1 && adaptive[0].angle == boxes[0].angle &&
                  adaptive[0].score == boxes[0].score,
              "adaptive scoring preserves the rotated line");
        if (boxes.size() == 1) {
            const auto & b = boxes[0];
            const float side = std::hypot(b.qx[3] - b.qx[0], b.qy[3] - b.qy[0]);
            const float length = std::hypot(b.qx[1] - b.qx[0], b.qy[1] - b.qy[0]);
            std::printf("tilted line: angle=%.2f quad %.1fx%.1f score=%.3f\n", b.angle, length, side, b.score);
            check(std::fabs(std::fabs(b.angle) - 4.0f) < 1.0f || std::fabs(std::fabs(b.angle) - 176.0f) < 1.0f,
                  "tilted line: box angle follows the line");
            // 5 rows plus the unclip ring is ~12.5; the axis-aligned band was ~26.
            check(side < 16.0f && length > 190.0f, "tilted line: quad stays one line thick");
            check(b.score > 0.6f, "tilted line: scored inside the rotated box");
        }
    }
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
