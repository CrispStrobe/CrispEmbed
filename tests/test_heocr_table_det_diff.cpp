// Stage-by-stage crispembed-diff driver for the HeOCR scan-table detector v1.3.
// Reference archive: tools/dump_heocr_table_det_reference.py.
//   test-heocr-table-det-diff <model.gguf> <reference.gguf> <page-image>
#include "heocr_table_det.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>

static int table_diff_main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <heocr-table-det.gguf> <reference.gguf> <page-image>\n", argv[0]);
        return 2;
    }
    heocr_table_det_context * ctx = heocr_table_det_init(argv[1], 4);
    if (!ctx) return 3;
    int width = 0, height = 0, channels = 0;
    unsigned char * pixels = stbi_load(argv[3], &width, &height, &channels, 0);
    if (!pixels) {
        fprintf(stderr, "test-heocr-table-det-diff: cannot load %s\n", argv[3]);
        heocr_table_det_free(ctx);
        return 4;
    }
    heocr_table_box boxes[12];
    const int n = heocr_table_det_detect(ctx, pixels, width, height, channels, boxes, 12);
    stbi_image_free(pixels);
    if (n < 0) {
        heocr_table_det_free(ctx);
        return 5;
    }
    printf("tables=%d\n", n);
    for (int i = 0; i < n; i++)
        printf("  box %.6f [%.4f, %.4f, %.4f, %.4f]\n", boxes[i].score, boxes[i].x0, boxes[i].y0, boxes[i].x1,
               boxes[i].y1);
    const int failures = heocr_table_det_diff(ctx, argv[2]);
    heocr_table_det_free(ctx);
    return failures == 0 ? 0 : 6;
}

int main(int argc, char ** argv) {
    const int rc = table_diff_main(argc, argv);
    core_util::clean_exit(rc);
    return rc;
}
