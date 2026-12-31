// Stage-by-stage crispembed-diff driver for the PyLaia HOME-Alcar line recognizer.
// Reference archive: tools/dump_pylaia_reference.py (actual PyTorch
// intermediates of Teklia/pylaia-home-alcar). Usage:
//   test-pylaia-diff <pylaia.gguf> <reference.gguf> <line-image>
// Prints the decoded line plus one line per stage (cos_min, cos_global,
// max_abs, rms, norms) and exits nonzero on any stage mismatch.
#include "pylaia_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>

static int pylaia_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <pylaia.gguf> <reference.gguf> <line-image>\n", argv[0]);
        return 2;
    }
    pylaia_ocr_context * ctx = pylaia_ocr_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-pylaia-diff: cannot load %s\n", argv[3]);
        pylaia_ocr_free(ctx);
        return 4;
    }
    int text_len = 0;
    const char * text = pylaia_ocr_recognize(ctx, pixels, width, height, channels, &text_len);
    stbi_image_free(pixels);
    if (!text) {
        pylaia_ocr_free(ctx);
        return 5;
    }
    printf("decoded=%s\n", text);
    const int failures = pylaia_ocr_diff(ctx, argv[2]);
    pylaia_ocr_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = pylaia_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
