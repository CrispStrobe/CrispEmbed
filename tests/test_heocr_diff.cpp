// Stage-by-stage crispembed-diff driver for the HeOCR Hebrew line reader.
// Reference archive: tools/dump_heocr_reference.py (actual ONNX Runtime
// intermediates of heocr-reader-handwriting-v1.4.onnx). Usage:
//   test-heocr-diff <heocr.gguf> <reference.gguf> <line-image>
// Prints the decoded line plus one line per stage (cos_min, cos_global,
// max_abs, rms, norms) and exits nonzero on any stage mismatch.
#include "heocr_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>

static int heocr_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <heocr.gguf> <reference.gguf> <line-image>\n", argv[0]);
        return 2;
    }
    heocr_ocr_context * ctx = heocr_ocr_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-heocr-diff: cannot load %s\n", argv[3]);
        heocr_ocr_free(ctx);
        return 4;
    }
    int text_len = 0;
    const char * text = heocr_ocr_recognize(ctx, pixels, width, height, channels, &text_len);
    stbi_image_free(pixels);
    if (!text) {
        heocr_ocr_free(ctx);
        return 5;
    }
    printf("decoded=%s\n", text);
    const int failures = heocr_ocr_diff(ctx, argv[2]);
    heocr_ocr_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = heocr_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
