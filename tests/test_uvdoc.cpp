// Standalone driver and synthetic checks for the UVDoc page-flattening helper.
//   test-uvdoc <uvdoc.gguf> <page-image> [--flatten]
//   test-uvdoc --synthetic            (model-free pipeline + tiny GGUF checks)
#include "uvdoc.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int exercise_uvdoc_synthetic() {
    // Model-free pipeline math: a flat 45x31 grid bends near 0 degrees, a
    // curved (linear scale in x) grid bends; around expands 45x31 -> 53x37.
    int failures = 0;
    const int rows = 45, cols = 31;
    std::vector<float> flat((size_t)rows * cols * 2), curved = flat;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            const size_t i = ((size_t)r * cols + c) * 2;
            flat[i] = (float)c / (float)(cols - 1) * 100.0f;
            flat[i + 1] = (float)r / (float)(rows - 1) * 140.0f;
            curved[i] = flat[i];
            curved[i + 1] = (float)r / (float)(rows - 1) * 140.0f + 12.0f * std::sin((float)c / 30.0f * 3.14159f);
        }
    }
    float b_flat = 0.0f, b_curved = 0.0f;
    if (uvdoc_bend_deg(flat.data(), rows, cols, &b_flat) != 0 || std::fabs(b_flat) > 1e-3f) {
        fprintf(stderr, "uvdoc synthetic: flat grid bend %.4f != 0\n", b_flat);
        failures++;
    }
    if (uvdoc_bend_deg(curved.data(), rows, cols, &b_curved) != 0 || b_curved <= 7.5f) {
        fprintf(stderr, "uvdoc synthetic: curved grid bend %.4f should exceed 7.5\n", b_curved);
        failures++;
    }
    std::vector<float> around((size_t)(rows + 8) * (cols + 6) * 2);
    int ar = 0, ac = 0;
    if (uvdoc_around_grid(flat.data(), rows, cols, 4, 3, 4, around.data(), &ar, &ac) != 0 || ar != 53 || ac != 37) {
        fprintf(stderr, "uvdoc synthetic: around size %dx%d != 53x37\n", ar, ac);
        failures++;
    } else {
        // Linear extrapolation: the first expanded column is col0 - 3*step.
        const float stepx = (flat[2] - flat[0]) / 1.0f;
        const float expect = flat[0] - 3.0f * stepx;
        if (std::fabs(around[0] - expect) > 1e-3f) {
            fprintf(stderr, "uvdoc synthetic: around extrapolation %.3f != %.3f\n", around[0], expect);
            failures++;
        }
    }
    printf("uvdoc synthetic: bend flat=%.4f curved=%.4f around=%dx%d %s\n", b_flat, b_curved, ar, ac,
           failures ? "FAIL" : "PASS");
    return failures == 0 ? 0 : 1;
}

static int uvdoc_main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "--synthetic") == 0) return exercise_uvdoc_synthetic();
    if (argc < 3) {
        fprintf(stderr, "usage: %s <uvdoc.gguf> <page-image> [--flatten]\n       %s --synthetic\n", argv[0], argv[0]);
        return 2;
    }
    const bool flatten = argc > 3 && strcmp(argv[3], "--flatten") == 0;
    uvdoc_context * ctx = uvdoc_init(argv[1], 4);
    if (!ctx) {
        fprintf(stderr, "test-uvdoc: cannot load %s\n", argv[1]);
        return 3;
    }
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[2], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-uvdoc: cannot load %s\n", argv[2]);
        uvdoc_free(ctx);
        return 4;
    }
    std::vector<float> grid(45 * 31 * 2);
    int rows = 0, cols = 0;
    if (uvdoc_grid_pixels(ctx, pixels, width, height, channels, grid.data(), (int)grid.size(), &rows, &cols) != 0) {
        stbi_image_free(pixels);
        uvdoc_free(ctx);
        return 5;
    }
    float bend = 0.0f;
    uvdoc_bend_deg(grid.data(), rows, cols, &bend);
    printf("image=%dx%d ch=%d grid=%dx%d bend=%.4f\n", width, height, channels, rows, cols, bend);
    for (int r = 0; r < rows; r += 11) {
        float cx = 0, cy = 0;
        for (int c = 0; c < cols; c++) {
            cx += grid[((size_t)r * cols + c) * 2];
            cy += grid[((size_t)r * cols + c) * 2 + 1];
        }
        printf("  row %2d centre=(%.2f, %.2f)\n", r, cx / cols, cy / cols);
    }
    if (flatten) {
        uint8_t * out = nullptr;
        int ow = 0, oh = 0, och = 0;
        float fb = 0.0f;
        const int rc = uvdoc_flatten(ctx, pixels, width, height, channels, &out, &ow, &oh, &och, &fb);
        printf("flatten rc=%d bend=%.4f size=%dx%d ch=%d\n", rc, fb, ow, oh, och);
        if (rc == 1 && out) {
            FILE * f = fopen("uvdoc-flattened.pgm", "wb");
            if (f) {
                fprintf(f, "P5\n%d %d\n255\n", ow, oh);
                if (och == 1) {
                    fwrite(out, 1, (size_t)ow * oh, f);
                } else {
                    for (int i = 0; i < ow * oh; i++) {
                        const uint8_t * p = out + (size_t)i * och;
                        fputc((p[0] * 19595 + p[1] * 38470 + p[2] * 7471 + 0x8000) >> 16, f);
                    }
                }
                fclose(f);
            }
            uvdoc_free_image(out);
        }
    }
    stbi_image_free(pixels);
    uvdoc_free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    const int rc = uvdoc_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
