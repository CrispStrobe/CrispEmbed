#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct eynollah_ocr_context eynollah_ocr_context;

// Load an Eynollah CNN-RNN line recogniser (arch="eynollah_ocr"), made by
// models/convert-eynollah-to-gguf.py. CRISPEMBED_EYNOLLAH_OCR=0 disables it.
eynollah_ocr_context * eynollah_ocr_init(const char * model_path, int n_threads);
void eynollah_ocr_free(eynollah_ocr_context * ctx);

// Set the page that eynollah_ocr_line() reads. Pixels are copied (gray, RGB or RGBA).
// The model reads each line twice, as scanned and as black on white; the second copy
// comes from one Otsu threshold for the page. Returns 1 on success.
int eynollah_ocr_set_page(eynollah_ocr_context * ctx, const uint8_t * pixels, int width, int height, int channels);

// Read one line of the page. boundary holds n_points x,y pairs; everything outside it
// is painted white. Returns UTF-8 text owned by ctx until the next call, or NULL on
// error. confidence (optional) receives the mean per-step probability.
const char * eynollah_ocr_line(eynollah_ocr_context * ctx, const float * boundary, int n_points, float * confidence);

// Where the letters of the last eynollah_ocr_line() stand: x0,y0,x1,y1 in page pixels, a
// straight line fitted to the lower ends of the ink that leaves out descenders.
// Returns 0 if the line has no ink.
int eynollah_ocr_baseline(const eynollah_ocr_context * ctx, float out[4]);

// The same line bent where it would leave the outline that was read, as PAGE XML needs it.
// Sets *xy to x,y pairs owned by ctx until the next line and returns their number, or 0.
int eynollah_ocr_baseline_path(eynollah_ocr_context * ctx, const float ** xy);

// Read a whole image as one line.
const char * eynollah_ocr_recognize(eynollah_ocr_context * ctx, const uint8_t * pixels, int width, int height,
                                    int channels, float * confidence);

const char * eynollah_ocr_last_error(const eynollah_ocr_context * ctx);

// For tests: the averaged class probabilities [steps, classes] of the last piece read.
const float * eynollah_ocr_probabilities(const eynollah_ocr_context * ctx, int * steps, int * classes);

#ifdef __cplusplus
}
#endif
