// Standalone driver and synthetic checks for the HeOCR scan-table detector.
//   test-heocr-table-det <model.gguf> <page-image> [--features f.json]
//   test-heocr-table-det --synthetic
#include <cmath>
#include "heocr_table_det.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int exercise_heocr_table_det_synthetic() {
    int failures = 0;
    if (std::fabs(heocr_table_det_sigmoid(0.0f) - 0.5f) > 1e-6f) {
        fprintf(stderr, "table-det synthetic: sigmoid(0) != 0.5\n");
        failures++;
    }
    const heocr_table_box a = { 0.9f, 0.0f, 0.0f, 10.0f, 10.0f };
    const heocr_table_box b = { 0.8f, 5.0f, 0.0f, 15.0f, 10.0f };
    const heocr_table_box c = { 0.7f, 20.0f, 20.0f, 30.0f, 30.0f };
    const float iou_ab = heocr_table_det_iou(&a, &b); // 50 / 150 = 1/3
    if (std::fabs(iou_ab - 1.0f / 3.0f) > 1e-5f || heocr_table_det_iou(&a, &c) != 0.0f) {
        fprintf(stderr, "table-det synthetic: iou %.6f != 1/3 or overlap != 0\n", iou_ab);
        failures++;
    }
    printf("table-det synthetic: sigmoid(0)=%.4f iou=%.6f %s\n", heocr_table_det_sigmoid(0.0f), iou_ab,
           failures ? "FAIL" : "PASS");
    return failures == 0 ? 0 : 1;
}

static int table_main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "--synthetic") == 0) return exercise_heocr_table_det_synthetic();
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <page-image> [--features f.json]\n       %s --synthetic\n", argv[0],
                argv[0]);
        return 2;
    }
    heocr_table_det_context * ctx = heocr_table_det_init(argv[1], 4);
    if (!ctx) {
        fprintf(stderr, "test-heocr-table-det: cannot load %s\n", argv[1]);
        return 3;
    }
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[2], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-heocr-table-det: cannot load %s\n", argv[2]);
        heocr_table_det_free(ctx);
        return 4;
    }
    heocr_table_box boxes[12];
    const int n = heocr_table_det_detect(ctx, pixels, width, height, channels, boxes, 12);
    stbi_image_free(pixels);
    heocr_table_det_timing tm = {};
    heocr_table_det_last_timing(ctx, &tm);
    printf("image=%dx%d ch=%d tables=%d (pre=%.2f graph=%.2f decode=%.2f ms)\n", width, height, channels, n,
           tm.preprocess_ms, tm.graph_ms, tm.decode_ms);
    for (int i = 0; i < n; i++)
        printf("  table %d score=%.6f box=[%.3f, %.3f, %.3f, %.3f]\n", i, boxes[i].score, boxes[i].x0, boxes[i].y0,
               boxes[i].x1, boxes[i].y1);
    if (argc > 4 && strcmp(argv[3], "--features") == 0) {
        std::vector<float> feat(68);
        for (int i = 0; i < 68; i++) feat[(size_t)i] = -1.0f + 2.0f * (float)i / 67.0f;
        float logit = 0.0f;
        if (heocr_table_det_continuation(ctx, feat.data(), 1, &logit) == 0)
            printf("  continuation_logit(linspace-1..1)=%.6f threshold=%.4f veto=%.1f\n", logit,
                   heocr_table_det_link_threshold(ctx), heocr_table_det_link_veto(ctx));
    }
    heocr_table_det_free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    const int rc = table_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
