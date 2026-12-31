#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// PyLaia HOME-Alcar medieval Latin line recognizer (Teklia/pylaia-home-alcar,
// MIT). Input is a single cropped text line (grayscale or RGB/RGBA pixels).
// Preprocessing mirrors upstream PyLaia dataset decoding: PIL convert("L")
// (ITU-R 601-2 integer luma for RGB), ImageOps.invert (255 - gray), an
// aspect-preserving Pillow-LANCZOS resize to line_height (128) when the crop
// is not already 128 px tall (HOME-Alcar line crops are), then float /255.
// Graph: four 3x3 Conv2d + folded BatchNorm + LeakyReLU(0.01) blocks with
// max-pool 2x2, 2x2, none, 2x2 (height 128 -> 16), the PyLaia columnwise
// sequencer (feature index c*16 + h), three stacked bidirectional LSTMs
// (256 units per direction) and a 512 -> 130 linear head. Decoding mirrors
// laia.decoders.CTCGreedyDecoder: log-softmax argmax, collapse consecutive
// repeats, drop class 0 (<ctc>), map the <space> symbol to ' ', join, strip;
// the reported confidence is the mean softmax probability of the kept
// characters at the first timestep of each run. The optional external 6-gram
// character language model (language_model.arpa.gz) is not part of this
// greedy decoder.

typedef struct pylaia_ocr_context pylaia_ocr_context;

typedef struct pylaia_ocr_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} pylaia_ocr_timing;

pylaia_ocr_context * pylaia_ocr_init(const char * model_path, int n_threads);
void pylaia_ocr_free(pylaia_ocr_context * ctx);

// Recognize one line from packed pixels (channels 1, 3 or 4; 3/4 use RGB order
// and the Pillow convert("L") luma formula).
const char * pylaia_ocr_recognize(pylaia_ocr_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                  int * out_len);
// Recognize one line from already-grayscale uint8 pixels.
const char * pylaia_ocr_recognize_gray(pylaia_ocr_context * ctx, const uint8_t * gray, int width, int height,
                                       int * out_len);

// Model metadata helpers.
int pylaia_ocr_line_height(const pylaia_ocr_context * ctx);
int pylaia_ocr_max_width(const pylaia_ocr_context * ctx);
int pylaia_ocr_num_classes(const pylaia_ocr_context * ctx);

// Last recognition diagnostics (valid until the next recognize/free).
float pylaia_ocr_last_confidence(const pylaia_ocr_context * ctx);
const float * pylaia_ocr_last_confidences(const pylaia_ocr_context * ctx, int * count);
const float * pylaia_ocr_last_logits(const pylaia_ocr_context * ctx, int * time_steps, int * classes);
bool pylaia_ocr_last_timing(const pylaia_ocr_context * ctx, pylaia_ocr_timing * timing);
// Compare native stage tensors against a reference GGUF archive produced by
// tools/dump_pylaia_reference.py (crispembed-diff). Returns the failure count
// (0 = all stages pass at cos_min >= 0.999, decoded text and argmax match).
int pylaia_ocr_diff(pylaia_ocr_context * ctx, const char * ref_path);

#ifdef __cplusplus
}
#endif
