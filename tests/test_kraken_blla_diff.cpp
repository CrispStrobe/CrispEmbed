// Stage-by-stage crispembed-diff driver for the Kraken BLLA segmentation model.
// Reference archive: tools/dump_kraken_blla_reference.py (actual kraken 7
// TorchVGSL intermediates). Usage:
//   test-kraken-blla-diff <blla.gguf> <reference.gguf> <page-image>
// Prints one line per stage (cos_min, cos_global, max_abs, rms, norms) plus the
// class-map argmax mismatch count and exits nonzero on any stage failure.
#include "core/clean_exit.h"
#include "kraken_blla.h"
#include "stb_image.h"

#include <cstdio>

static int kraken_blla_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <blla.gguf> <reference.gguf> <page-image>\n", argv[0]);
        return 2;
    }
    kraken_blla_context * ctx = kraken_blla_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-kraken-blla-diff: cannot load %s\n", argv[3]);
        kraken_blla_free(ctx);
        return 4;
    }
    const int failures = kraken_blla_diff(ctx, argv[2], pixels, width, height, channels);
    stbi_image_free(pixels);
    kraken_blla_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = kraken_blla_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
