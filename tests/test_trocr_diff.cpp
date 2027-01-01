// Stage-by-stage crispembed-diff driver for medieval TrOCR recognizers.
// Reference archive: tools/dump_trocr_medieval_reference.py (actual PyTorch
// VisionEncoderDecoderModel + TrOCRProcessor intermediates/hooks).
//   test-trocr-diff <trocr.gguf> <reference.gguf> <line-image>
// Prints the decoded line plus one line per stage (cos_min, cos_global,
// max_abs, rms, norms), decoded/token/argmax checks and exits nonzero on any
// mismatch.
#include "math_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>

static int trocr_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <trocr.gguf> <reference.gguf> <line-image>\n", argv[0]);
        return 2;
    }
#ifdef _WIN32
    _putenv_s("MATH_OCR_DIFF_REF", argv[2]);
#else
    setenv("MATH_OCR_DIFF_REF", argv[2], 1);
#endif
    math_ocr_context * ctx = math_ocr_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 3);
    if (!pixels) {
        fprintf(stderr, "test-trocr-diff: cannot load %s\n", argv[3]);
        math_ocr_free(ctx);
        return 4;
    }
    int text_len = 0;
    const char * text = math_ocr_recognize_raw(ctx, pixels, width, height, 3, &text_len);
    stbi_image_free(pixels);
    if (!text) {
        math_ocr_free(ctx);
        return 5;
    }
    printf("decoded=%s\n", text);
    const int failures = math_ocr_diff(ctx, argv[2]);
    math_ocr_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = trocr_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
