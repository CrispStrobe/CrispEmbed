#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// HeOCR Hebrew handwriting line reader (HeOCR/heocr-reader-handwriting v1.4
// and its distilled sibling heocr-reader-handwriting-mobile v1.0, Apache-2.0,
// HTR-VT + CTC; engine id 29).  Topology (layers, hidden, heads, head_dim, FFN,
// conv channels, classes) comes from the GGUF metadata, defaults = v1.4.
// Input is a single cropped text line (grayscale or RGB/RGBA pixels).
// Preprocessing mirrors upstream
// heocr.ocr.handwriting_reader.line_pixels: PIL grayscale -> bilinear resize
// to (line_width(image, scale), 64) where line_width = clamp(round(
// ceil(width*64/height) * scale) rounded up to a multiple of 4, 4, max_width),
// three width scales (1.0, 0.9, 1.1), input = 1 - gray/255.  Decoding mirrors
// upstream HandwritingLineReader.read: CTC top-k prefix beam search (beam 12,
// top-k 8) fused with the six-gram character LM (weight 0.25, length bonus 0.6,
// stupid backoff 0.4) and soft word unigram prior (weight 0.10, logical-order
// lookup), greedy-CTC confidence selecting the width scale (strict highest,
// ties keep the earlier scale), and logical_with_order Unicode bidi conversion
// for the returned Hebrew reading order.  The decoder priors and every
// hyperparameter come from the GGUF metadata written by
// models/convert-heocr-to-gguf.py.

typedef struct heocr_ocr_context heocr_ocr_context;

typedef struct heocr_ocr_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} heocr_ocr_timing;

heocr_ocr_context * heocr_ocr_init(const char * model_path, int n_threads);
void heocr_ocr_free(heocr_ocr_context * ctx);

// Recognize one line from packed pixels (channels 1, 3 or 4; RGB/RGBA use the
// PIL luma formula (r*19595 + g*38470 + b*7471 + 0x8000) >> 16).
const char * heocr_ocr_recognize(heocr_ocr_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                 int * out_len);
// Recognize one line from already-grayscale uint8 pixels.
const char * heocr_ocr_recognize_gray(heocr_ocr_context * ctx, const uint8_t * gray, int width, int height,
                                      int * out_len);

// Model metadata helpers.
int heocr_ocr_line_height(const heocr_ocr_context * ctx);
int heocr_ocr_max_width(const heocr_ocr_context * ctx);
int heocr_ocr_num_classes(const heocr_ocr_context * ctx);

// Last recognition diagnostics (valid until the next recognize/free).
// last_logits are the raw pre-LogSoftmax head outputs of the scale 1.0 run
// ([time_steps][classes], row-major), which is also the canvas the
// crispembed-diff reference archive is dumped for.
float heocr_ocr_last_confidence(const heocr_ocr_context * ctx);
const char * heocr_ocr_last_visual(const heocr_ocr_context * ctx);
const float * heocr_ocr_last_confidences(const heocr_ocr_context * ctx, int * count);
const float * heocr_ocr_last_logits(const heocr_ocr_context * ctx, int * time_steps, int * classes);
bool heocr_ocr_last_timing(const heocr_ocr_context * ctx, heocr_ocr_timing * timing);
// Compare native stage tensors (scale 1.0 canvas) against a reference GGUF
// archive produced by tools/dump_heocr_reference.py (crispembed-diff). Returns
// the failure count (0 = all stages pass at cos_min >= 0.999); prints one line
// per stage.
int heocr_ocr_diff(heocr_ocr_context * ctx, const char * ref_path);

// Pure helpers: upstream reading-order conversions (heocr.ocr.bidi).
// heocr_ocr_logical_from_visual mirrors logical_with_order (Hebrew line),
// heocr_ocr_logical_left_to_right mirrors logical_left_to_right.  Return a
// thread-local buffer, valid until the next call on the same thread.
const char * heocr_ocr_logical_from_visual(const char * visual);
const char * heocr_ocr_logical_left_to_right(const char * visual);

#ifdef __cplusplus
}
#endif
