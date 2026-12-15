// Native DB postprocess on a raw probability map, for parity against the
// upstream DBPostProcess (tools/ocr_detect_postprocess_parity.py feeds both the
// same map). Prints one JSON object per box: score, angle and the four quad
// corners in map coordinates.
//
// usage: ocr-detect-postprocess-dump MAP.f32 H W [thresh box_thresh unclip dilation]
// The defaults are the PP-OCRv6 detector's call (ppocrv6_det.cpp).
#include "core/clean_exit.h"
#include "ocr_detect.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int run(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MAP.f32 H W [thresh box_thresh unclip dilation]\n", argv[0]);
        return 2;
    }
    const int h = std::atoi(argv[2]), w = std::atoi(argv[3]);
    const float thresh = argc > 4 ? (float)std::atof(argv[4]) : 0.2f;
    const float box_thresh = argc > 5 ? (float)std::atof(argv[5]) : 0.6f;
    const float unclip = argc > 6 ? (float)std::atof(argv[6]) : 1.4f;
    const int dilation = argc > 7 ? std::atoi(argv[7]) : 0;
    std::vector<float> map((size_t)h * w);
    FILE * f = std::fopen(argv[1], "rb");
    if (!f || std::fread(map.data(), sizeof(float), map.size(), f) != map.size()) {
        std::fprintf(stderr, "cannot read %zu floats from %s\n", map.size(), argv[1]);
        if (f) std::fclose(f);
        return 1;
    }
    std::fclose(f);
    const auto boxes = ocr_detect::postprocess_probability_map(map.data(), h, w, thresh, box_thresh, unclip, 1, 1.0f,
                                                               1.0f, dilation, 3000, ocr_detect::score_mode::fast);
    for (const auto & b : boxes)
        std::printf("{\"score\":%.6f,\"angle\":%.4f,\"quad\":[[%.3f,%.3f],[%.3f,%.3f],[%.3f,%.3f],[%.3f,%.3f]]}\n",
                    b.score, b.angle, b.qx[0], b.qy[0], b.qx[1], b.qy[1], b.qx[2], b.qy[2], b.qx[3], b.qy[3]);
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
