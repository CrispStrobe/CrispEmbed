// Stage-by-stage crispembed-diff driver for the HeOCR 48 px CRNN line readers.
// Reference archive: tools/dump_heocr_crnn_reference.py (actual ONNX Runtime
// intermediates of the heocr.crnn.line.v1 graph).  Usage:
//   test-heocr-crnn-diff <heocr-crnn.gguf> <reference.gguf> <line-image>
// Prints the decoded line plus one line per stage (cos_min, cos_global,
// max_abs, rms, norms) and exits nonzero on any stage mismatch.
#include "heocr_crnn_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>

static int crnn_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <heocr-crnn.gguf> <reference.gguf> <line-image>\n", argv[0]);
        return 2;
    }
    heocr_crnn_context * ctx = heocr_crnn_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-heocr-crnn-diff: cannot load %s\n", argv[3]);
        heocr_crnn_free(ctx);
        return 4;
    }
    int text_len = 0;
    const char * text = heocr_crnn_recognize(ctx, pixels, width, height, channels, &text_len);
    stbi_image_free(pixels);
    if (!text) {
        heocr_crnn_free(ctx);
        return 5;
    }
    printf("decoded=%s\n", text);
    const int failures = heocr_crnn_diff(ctx, argv[2]);
    heocr_crnn_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = crnn_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
