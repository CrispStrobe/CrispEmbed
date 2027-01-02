#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// HeOCR scan-table detector v1.3 (HeOCR/heocr-scan-table-detector, Apache-2.0):
// page-level helper model, no text output.  Two heads on one GGUF:
//   box head: page_ink [1,1,512,384] grey ink letterboxed page -> 32x24 grid
//     of table-centre logits and 4 box distances (sigmoid) per cell;
//   link head: pair_features [pairs,68] (heocr.pdf.scanlinks.link_features)
//     -> continuation_logit [pairs].
// Preprocessing, score threshold / NMS box decoding and the link head mirror
// upstream heocr.pdf.scantables (0.4.31) and heocr.pdf.scanlinks.  The
// published ONNX file is int8-quantized; this runtime computes the
// dequantized-weight float graph (the converter dequantizes (q-zp)*scale).
// Tensor names/metadata come from models/convert-heocr-table-det-to-gguf.py.

typedef struct heocr_table_det_context heocr_table_det_context;

typedef struct heocr_table_box {
    float score;
    float x0, y0, x1, y1; // page pixels
} heocr_table_box;

typedef struct heocr_table_det_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} heocr_table_det_timing;

// Load the GGUF model (arch heocr_table_det).  Returns NULL on failure.
heocr_table_det_context * heocr_table_det_init(const char * model_path, int n_threads);
void heocr_table_det_free(heocr_table_det_context * ctx);

// Detect tables on an upright page from packed uint8 pixels (channels 1, 3 or
// 4; RGB/RGBA use PIL's luma formula).  Writes up to `capacity` boxes (surest
// first) into `out_boxes` (may be NULL when capacity is 0) and returns the
// number of tables found (0..12).  Returns -1 on invalid arguments/run error.
int heocr_table_det_detect(heocr_table_det_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                           heocr_table_box * out_boxes, int capacity);

// Detect from already-grayscale uint8 pixels.
int heocr_table_det_detect_gray(heocr_table_det_context * ctx, const uint8_t * gray, int width, int height,
                                heocr_table_box * out_boxes, int capacity);

// Link head: pair_features is [pairs][68] float (upstream
// heocr.pdf.scanlinks.link_features, values clipped to [-1,1] by the caller).
// Writes `pairs` continuation logits into out_logits (caller allocates) and
// returns 0 on success, -1 on failure.  Upstream joins at >= 4.4017 and undoes
// a rule join at <= -12.0 (heocr_table_det_link_threshold()).
int heocr_table_det_continuation(heocr_table_det_context * ctx, const float * pair_features, int pairs,
                                 float * out_logits);

// Model metadata helpers (upstream decode constants, stored in the GGUF).
int heocr_table_det_page_width(const heocr_table_det_context * ctx);
int heocr_table_det_page_height(const heocr_table_det_context * ctx);
int heocr_table_det_link_dim(const heocr_table_det_context * ctx);
float heocr_table_det_score_threshold(const heocr_table_det_context * ctx);
float heocr_table_det_link_threshold(const heocr_table_det_context * ctx);
float heocr_table_det_link_veto(const heocr_table_det_context * ctx);

// Last page outcomes (valid until the next detect/free): the 384x512 page ink
// canvas, the 32x24 center logits and 4x32x24 box distances (sigmoid output)
// in upstream layout ([y][x], [c][y][x]).
const float * heocr_table_det_last_page_ink(const heocr_table_det_context * ctx, int * count);
const float * heocr_table_det_last_center_logits(const heocr_table_det_context * ctx, int * count);
const float * heocr_table_det_last_box_ltrb(const heocr_table_det_context * ctx, int * count);
bool heocr_table_det_last_timing(const heocr_table_det_context * ctx, heocr_table_det_timing * timing);

// Stage-by-stage comparison against an archive from
// tools/dump_heocr_table_det_reference.py.  Uses the last detect() page and
// the archive's pair_features tensor for the link head; compares decoded boxes
// and link logits against the archive metadata.  Prints one line per stage and
// returns the failure count (0 = PASS at cos_min >= 0.999).
int heocr_table_det_diff(heocr_table_det_context * ctx, const char * ref_path);

// Pure helpers mirroring upstream decode constants.
float heocr_table_det_sigmoid(float x);
// Non-maximum suppression IoU overlap test (upstream NMS = 0.45).
float heocr_table_det_iou(const heocr_table_box * a, const heocr_table_box * b);

#ifdef __cplusplus
}
#endif
