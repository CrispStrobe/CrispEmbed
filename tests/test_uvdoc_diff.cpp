// Stage-by-stage crispembed-diff driver for the UVDoc / heocr-flatten-uvdoc
// helper model.  Reference archive: tools/dump_uvdoc_reference.py (actual ONNX
// Runtime intermediates of the published graph).
//   test-uvdoc-diff <uvdoc.gguf> <reference.gguf> <page-image>
#include "uvdoc.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int uvdoc_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <uvdoc.gguf> <reference.gguf> <page-image>\n", argv[0]);
        return 2;
    }
    uvdoc_context * ctx = uvdoc_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-uvdoc-diff: cannot load %s\n", argv[3]);
        uvdoc_free(ctx);
        return 4;
    }
    std::vector<float> grid(45 * 31 * 2);
    int rows = 0, cols = 0;
    int rc = uvdoc_grid_pixels(ctx, pixels, width, height, channels, grid.data(), (int)grid.size(), &rows, &cols);
    stbi_image_free(pixels);
    if (rc != 0) {
        uvdoc_free(ctx);
        return 5;
    }
    printf("grid=%dx%d bend=%.4f\n", rows, cols, [&]() {
        float b = 0.0f;
        uvdoc_bend_deg(grid.data(), rows, cols, &b);
        return b;
    }());
    const int failures = uvdoc_diff(ctx, argv[2]);
    uvdoc_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = uvdoc_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
