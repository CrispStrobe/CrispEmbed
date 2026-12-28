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
// one or two columns; it uses 1200, 1400, 1600 and 1800 for three to six. Returns [out_h, out_w] class indices owned by ctx until the next call, or
// NULL on error.
const uint8_t * eynollah_seg_labels(eynollah_seg_context * ctx, const uint8_t * pixels, int width, int height,
                                    int channels, int work_width, int * out_w, int * out_h);

// Outline each text line of a page with a "textline" model. Returns JSON owned by ctx:
//   {"width": W, "height": H, "lines": [{"id": "l0", "boundary": [[x,y],...],
//    "bbox": [x0,y0,x1,y1], "score": 0.98}]}
// Lines are sorted from top to bottom. This is not a reading order for columns.
const char * eynollah_seg_lines(eynollah_seg_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                int work_width);

const char * eynollah_seg_last_error(const eynollah_seg_context * ctx);

// For tests: the blended class scores [classes, h, w] of the last page.
const float * eynollah_seg_scores(const eynollah_seg_context * ctx, int * classes, int * h, int * w);

#ifdef __cplusplus
}
#endif
