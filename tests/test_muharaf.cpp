// Manual/parity driver: test-muharaf <muharaf.gguf> <line.png> [--bench]
//   [--lm char_lm.json] [--dump-logits logits.f32]
// Prints the recognized line to stdout.  --lm enables the opt-in calibrated
// CTC beam + character 5-gram LM decoder (default-off greedy otherwise).
// --dump-logits writes raw little-endian float32 [steps][classes] logits.
#include "muharaf_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstring>
#include <string>

static int crispembed_test_main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <muharaf.gguf> <line-image> [--bench] [--lm char_lm.json] [--dump-logits file]\n",
                argv[0]);
        return 2;
    }
    bool bench = false;
    std::string lm_path, dump_path;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else if (strcmp(argv[i], "--lm") == 0 && i + 1 < argc) {
            lm_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else {
            fprintf(stderr, "test-muharaf: unknown argument '%s'\n", argv[i]);
            return 2;
        }
    }
    int w = 0, h = 0, ch = 0;
    unsigned char * px = stbi_load(argv[2], &w, &h, &ch, 0);
    if (!px) {
        fprintf(stderr, "test-muharaf: cannot load %s\n", argv[2]);
        return 3;
    }
    muharaf_ocr_context * ctx = muharaf_ocr_init(argv[1], 4);
    if (!ctx) {
        stbi_image_free(px);
        return 4;
    }
    if (!lm_path.empty() && !muharaf_ocr_set_lm(ctx, lm_path.c_str())) {
        fprintf(stderr, "test-muharaf: cannot load char LM %s\n", lm_path.c_str());
        muharaf_ocr_free(ctx);
        stbi_image_free(px);
        return 7;
    }
    int n = 0;
    const char * text = muharaf_ocr_recognize(ctx, px, w, h, ch, &n);
    if (!text) {
        muharaf_ocr_free(ctx);
        stbi_image_free(px);
        return 5;
    }
    printf("%s\n", text);
    if (!dump_path.empty()) {
        int steps = 0, classes = 0;
        const float * logits = muharaf_ocr_last_logits(ctx, &steps, &classes);
        FILE * f = fopen(dump_path.c_str(), "wb");
        if (!f || !logits || steps <= 0 || classes <= 0) {
            fprintf(stderr, "test-muharaf: cannot dump logits to %s\n", dump_path.c_str());
            if (f) fclose(f);
        } else {
            const size_t count = (size_t)steps * (size_t)classes;
            const size_t written = fwrite(logits, sizeof(float), count, f);
            fclose(f);
            if (written != count)
                fprintf(stderr, "test-muharaf: short logits write\n");
            else
                fprintf(stderr, "test-muharaf: wrote %d x %d logits to %s\n", steps, classes, dump_path.c_str());
        }
    }
    if (bench) {
        muharaf_ocr_timing t;
        muharaf_ocr_last_timing(ctx, &t);
        fprintf(stderr,
                "muharaf-bench preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms conf=%.9g lm=%d score=%.9g\n",
                t.preprocess_ms, t.graph_ms, t.decode_ms, t.total_ms, muharaf_ocr_last_confidence(ctx),
                muharaf_ocr_lm_enabled(ctx) ? 1 : 0, muharaf_ocr_last_score(ctx));
    }
    muharaf_ocr_free(ctx);
    stbi_image_free(px);
    return n >= 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
