// Manual/parity driver: test-heocr <heocr.gguf> <line.png> [--bench]
// Prints the recognized line (reading order) to stdout.
#include "heocr_ocr.h"
#include "core/clean_exit.h"
#include "core/env_gate.h"
#include "stb_image.h"

#include <cstdio>
#include <cstring>

static int crispembed_test_main(int argc, char ** argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s <heocr.gguf> <line-image> [--bench]\n", argv[0]);
        return 2;
    }
    const bool bench = argc == 4 && strcmp(argv[3], "--bench") == 0;
    int w = 0, h = 0, ch = 0;
    unsigned char * px = stbi_load(argv[2], &w, &h, &ch, 0);
    if (!px) {
        fprintf(stderr, "test-heocr: cannot load %s\n", argv[2]);
        return 3;
    }
    heocr_ocr_context * ctx = heocr_ocr_init(argv[1], 4);
    if (!ctx) {
        stbi_image_free(px);
        return 4;
    }
    int n = 0;
    const char * text = heocr_ocr_recognize(ctx, px, w, h, ch, &n);
    if (!text) {
        heocr_ocr_free(ctx);
        stbi_image_free(px);
        return 5;
    }
    printf("%s\n", text);
    if (bench) {
        heocr_ocr_timing t;
        heocr_ocr_last_timing(ctx, &t);
        fprintf(stderr, "heocr-bench preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms conf=%.9g visual=%s\n",
                t.preprocess_ms, t.graph_ms, t.decode_ms, t.total_ms, heocr_ocr_last_confidence(ctx),
                heocr_ocr_last_visual(ctx));
    }
    heocr_ocr_free(ctx);
    stbi_image_free(px);
    return n >= 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
