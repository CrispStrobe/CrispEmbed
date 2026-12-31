#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Waraqa v1 Arabic printed-line CTC recognizer (ieasybooks-org/waraqa,
// Apache-2.0). Input is a single cropped text line (grayscale or RGB/RGBA
// pixels). Preprocessing mirrors upstream waraqa.ocr.scale_to_height:
// grayscale -> aspect-preserving resize to line_height (64) using
// cv2.resize INTER_CUBIC when the source is shorter and INTER_AREA when it is
// taller (max width clamp 2048), input = 1 - gray/255, 16 blank columns of
// padding rounded up to a multiple of 4. Decoding mirrors upstream
// waraqa.ocr.Waraqa._decode (greedy CTC, class 0 blank, alphabet from GGUF
// metadata) plus waraqa.bidi.logical_from_visual (Arabic reading order).

typedef struct waraqa_ocr_context waraqa_ocr_context;

typedef struct waraqa_ocr_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} waraqa_ocr_timing;

waraqa_ocr_context * waraqa_ocr_init(const char * model_path, int n_threads);
void waraqa_ocr_free(waraqa_ocr_context * ctx);

// Recognize one line from packed pixels (channels 1, 3 or 4; 3/4 use the
// channel order expected by cv2 RGB2GRAY, i.e. first channel = R).
const char * waraqa_ocr_recognize(waraqa_ocr_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                  int * out_len);
// Recognize one line from already-grayscale uint8 pixels.
const char * waraqa_ocr_recognize_gray(waraqa_ocr_context * ctx, const uint8_t * gray, int width, int height,
                                       int * out_len);

// Model metadata helpers.
int waraqa_ocr_line_height(const waraqa_ocr_context * ctx);
int waraqa_ocr_max_width(const waraqa_ocr_context * ctx);
int waraqa_ocr_num_classes(const waraqa_ocr_context * ctx);

// Last recognition diagnostics (valid until the next recognize/free).
float waraqa_ocr_last_confidence(const waraqa_ocr_context * ctx);
const char * waraqa_ocr_last_visual(const waraqa_ocr_context * ctx);
const float * waraqa_ocr_last_confidences(const waraqa_ocr_context * ctx, int * count);
const float * waraqa_ocr_last_logits(const waraqa_ocr_context * ctx, int * time_steps, int * classes);
bool waraqa_ocr_last_timing(const waraqa_ocr_context * ctx, waraqa_ocr_timing * timing);
// Compare native stage tensors against a reference GGUF archive produced by
// tools/dump_waraqa_reference.py (crispembed-diff). Returns the failure count
// (0 = all stages pass at cos_min >= 0.999); prints one line per stage.
int waraqa_ocr_diff(waraqa_ocr_context * ctx, const char * ref_path);

// Pure helper: upstream memory-order conversion (waraqa.bidi.logical_from_visual).
// Returns a process/thread-local buffer, valid until the next call on the same
// thread.
const char * waraqa_ocr_logical_from_visual(const char * visual);

#ifdef __cplusplus
}
#endif
