#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct eynollah_seg_context eynollah_seg_context;

// Load an Eynollah segmentation model (arch="eynollah_seg"), made by
// models/convert-eynollah-to-gguf.py. CRISPEMBED_EYNOLLAH_SEG=0 disables it.
eynollah_seg_context * eynollah_seg_init(const char * model_path, int n_threads);
void eynollah_seg_free(eynollah_seg_context * ctx);

// "textline", "regions" or "custom", and the class names.
const char * eynollah_seg_role(const eynollah_seg_context * ctx);
int eynollah_seg_n_classes(const eynollah_seg_context * ctx);
const char * eynollah_seg_class_name(const eynollah_seg_context * ctx, int index);

// Label every pixel of a page (gray, RGB or RGBA). The page is first scaled to
// work_width pixels; pass 0 for 1000, the width Eynollah uses for one column. It uses
// 1500, 2000, 2500, 3000 and 4000 for two to six columns. Overlapping tiles are
// blended. With 0, a "regions" model sees the whole page at once, as Eynollah does for
// one or two columns; it uses 1200, 1400, 1600 and 1800 for three to six.
// Returns [out_h, out_w] class indices owned by ctx until the next call, or NULL on
// error.
const uint8_t * eynollah_seg_labels(eynollah_seg_context * ctx, const uint8_t * pixels, int width, int height,
                                    int channels, int work_width, int * out_w, int * out_h);

typedef struct eynollah_seg_line {
    const float * boundary; // n_points x,y pairs in page pixels
    int n_points;
    float x0, y0, x1, y1;
    float score;
} eynollah_seg_line;

// Outline each text line of a page with a "textline" model. With work_width 0 the page
// is scanned at 1000 pixels, and again at the width for its columns if the line widths
// show more than one; CRISPEMBED_EYNOLLAH_COLUMNS=1..6 sets the number instead.
// Lines are sorted from top to bottom, which is not a reading order for columns. The
// array is owned by ctx until the next call; NULL with *n_lines = -1 is an error.
const eynollah_seg_line * eynollah_seg_find_lines(eynollah_seg_context * ctx, const uint8_t * pixels, int width,
                                                  int height, int channels, int work_width, int * n_lines);

// The same in reading order, column by column, as JSON owned by ctx. It has the fields of
// crispembed_blla_segment(); lines have no baseline until they are read, see
// eynollah_ocr_baseline_path().
//   {"width": W, "height": H,
//    "regions": [{"id": "r0", "type": "text", "score": 1, "bbox": [x0,y0,x1,y1], "polygon": [[x,y],...]}],
//    "lines": [{"id": "l0", "type": "default", "region_id": "r0", "score": 0.98,
//               "bbox": [x0,y0,x1,y1], "baseline": [], "boundary": [[x,y],...]}]}
const char * eynollah_seg_lines(eynollah_seg_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                int work_width);

const char * eynollah_seg_last_error(const eynollah_seg_context * ctx);

// For tests: the blended class scores [classes, h, w] of the last page.
const float * eynollah_seg_scores(const eynollah_seg_context * ctx, int * classes, int * h, int * w);

#ifdef __cplusplus
}
#endif
