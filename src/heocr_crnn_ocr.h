#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// HeOCR 48 px CRNN Hebrew line readers (heocr.crnn.line.v1, Apache-2.0):
//   print v1.1, modern v1.1, literature v1.0, pointed v2.0, fullypointed v1.0,
//   table v1.2.  Engine id 32 (CRISPEMBED_HEOCR_CRNN_OCR).  Topology comes from
// the GGUF metadata written by models/convert-heocr-crnn-to-gguf.py.
// Input is a single cropped line (grayscale or RGB/RGBA pixels).  Preprocessing
// mirrors upstream heocr.ocr.crnn.CrnnReader: PIL grayscale -> bilinear or
// Lanczos resize to (input_width(w, h, 48), 48) where
// input_width = clamp(ceil(w*48/h) rounded up to a multiple of 4, 4, 2048),
// input = 1 - gray/255.  Output is raw CTC logits [T, classes] decoded with
// greedy CTC, softmax confidence over nonblank frames, the upstream round /
// samekh / bidi text clean-up and optional canonical mark ordering; models with
// a convention input apply the in-graph per-convention correction head and
// editable-class guard in host code.  Below heocr.crnn.min_confidence the
// upstream reader returns None and the caller keeps Tesseract's text; this
// runtime always returns the reading and reports accepted/last_confidence.

typedef struct heocr_crnn_context heocr_crnn_context;

typedef struct heocr_crnn_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} heocr_crnn_timing;

heocr_crnn_context * heocr_crnn_init(const char * model_path, int n_threads);
void heocr_crnn_free(heocr_crnn_context * ctx);

// Recognize one line from packed pixels (channels 1, 3 or 4; RGB/RGBA use the
// PIL luma formula (r*19595 + g*38470 + b*7471 + 0x8000) >> 16).
const char * heocr_crnn_recognize(heocr_crnn_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                  int * out_len);
// Recognize one line from already-grayscale uint8 pixels.
const char * heocr_crnn_recognize_gray(heocr_crnn_context * ctx, const uint8_t * gray, int width, int height,
                                       int * out_len);

// Model metadata helpers.
int heocr_crnn_line_height(const heocr_crnn_context * ctx);
int heocr_crnn_max_width(const heocr_crnn_context * ctx);
int heocr_crnn_num_classes(const heocr_crnn_context * ctx);
float heocr_crnn_min_confidence(const heocr_crnn_context * ctx);

// Convention-aware models (pointed v2.0, fullypointed v1.0): convention index
// 0 modern, 1 biblical, 2 liturgical; -1 (default) auto-selects with the
// metadata cantillation router (modern unless the visual cue is positive).
int heocr_crnn_convention_count(const heocr_crnn_context * ctx);
const char * heocr_crnn_convention_name(const heocr_crnn_context * ctx, int index);
int heocr_crnn_set_convention(heocr_crnn_context * ctx, int convention);
int heocr_crnn_last_convention(const heocr_crnn_context * ctx);

// Last recognition diagnostics (valid until the next recognize/free).
// last_logits are the final head outputs (after any convention correction),
// [time_steps][classes] row-major; last_confidence is the upstream softmax
// mean over frames that emit a character (class != blank).
float heocr_crnn_last_confidence(const heocr_crnn_context * ctx);
bool heocr_crnn_last_accepted(const heocr_crnn_context * ctx);
const char * heocr_crnn_last_visual(const heocr_crnn_context * ctx);
const float * heocr_crnn_last_confidences(const heocr_crnn_context * ctx, int * count);
const float * heocr_crnn_last_logits(const heocr_crnn_context * ctx, int * time_steps, int * classes);
bool heocr_crnn_last_timing(const heocr_crnn_context * ctx, heocr_crnn_timing * timing);

// Compare native stage tensors against a reference GGUF archive produced by
// tools/dump_heocr_crnn_reference.py (crispembed-diff).  Returns the failure
// count (0 = all stages pass at cos_min >= 0.999); prints one line per stage.
int heocr_crnn_diff(heocr_crnn_context * ctx, const char * ref_path);

// Pure helpers: upstream reading-order conversions (heocr.ocr.bidi) and the
// visual-order round-letter clean-up.  Return a thread-local buffer valid
// until the next call on the same thread.
const char * heocr_crnn_logical_from_visual(const char * visual);
const char * heocr_crnn_logical_left_to_right(const char * visual);
const char * heocr_crnn_round_letters(const char * visual);

#ifdef __cplusplus
}
#endif
