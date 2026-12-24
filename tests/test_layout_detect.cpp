// test_layout_detect.cpp — smoke test for document layout detection.
// Usage: test-layout-detect model.gguf [image.png | --check-heron-coordinates]

#include "layout_detect.h"
#include "core/clean_exit.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// A black page stays black through resizing. Compare the public RGB path
// with raw 640x640 CHW predictions scaled once, on opposite sides of 640.
static bool check_heron_coordinates(layout_detect::context * ctx) {
    if (layout_detect::arch(ctx) != layout_detect::arch_id::rt_detr_v2) return false;
    constexpr int width = 1280, height = 320;
    std::vector<uint8_t> rgb(width * height * 3, 0);
    std::vector<float> chw(640 * 640 * 3, 0.f);
    auto raw = layout_detect::detect(ctx, chw.data(), 640, 640, 0.f);
    auto page = layout_detect::detect_rgb(ctx, rgb.data(), width, height, 3, 0.f);
    if (raw.empty() || raw.size() != page.size()) return false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const auto & a = raw[i];
        const auto & b = page[i];
        auto near = [](float x, float y) { return std::abs(x - y) < 0.01f; };
        if (a.label != b.label || !near(a.x1 * 2, b.x1) || !near(a.x2 * 2, b.x2) || !near(a.y1 * 0.5f, b.y1) ||
            !near(a.y2 * 0.5f, b.y2)) {
            fprintf(stderr, "Heron page-coordinate mismatch at region %zu\n", i);
            return false;
        }
    }
    return true;
}

static int crispembed_test_main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <layout.gguf> [image.png | --check-heron-coordinates]\n", argv[0]);
        return 1;
    }

    layout_detect::context * ctx = nullptr;
    if (!layout_detect::load(&ctx, argv[1], 4)) {
        fprintf(stderr, "Failed to load model: %s\n", argv[1]);
        return 1;
    }

    printf("Model loaded successfully.\n");

    if (argc == 3 && std::strcmp(argv[2], "--check-heron-coordinates") == 0) {
        const bool ok = check_heron_coordinates(ctx);
        layout_detect::free(ctx);
        return ok ? 0 : 1;
    }

    if (argc > 2) {
        float thresh = (argc > 3) ? (float)atof(argv[3]) : 0.3f;
        auto regions = layout_detect::detect_file(ctx, argv[2], thresh);
        printf("Detected %zu regions:\n", regions.size());
        for (size_t i = 0; i < regions.size(); i++) {
            auto & r = regions[i];
            printf("  [%zu] %s (%.0f,%.0f)-(%.0f,%.0f) score=%.3f\n", i, r.label_name, r.x1, r.y1, r.x2, r.y2, r.score);
        }
    }

    layout_detect::free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
