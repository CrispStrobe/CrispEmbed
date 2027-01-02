#pragma once
#include "crispembed.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct greek_compact_ocr_context greek_compact_ocr_context;

// CPU recognizer for a single already segmented text line. One caller per context.
CRISPEMBED_API greek_compact_ocr_context * greek_compact_ocr_init(const char * path, int threads);
CRISPEMBED_API void greek_compact_ocr_free(greek_compact_ocr_context * ctx);
// Interleaved 8-bit gray, RGB or RGBA. Null denotes an error. Empty text is valid.
// Resized lines are limited to 2048 pixels wide at 48 pixels high.
// Result is owned by ctx until the next call or free. Confidence is uncalibrated
// and is reported as -1, matching CrispEmbed's convention for unavailable values.
CRISPEMBED_API const char * greek_compact_ocr_recognize_raw_with_confidence(greek_compact_ocr_context * ctx,
                                                                            const uint8_t * pixels, int width,
                                                                            int height, int channels, int * out_len,
                                                                            float * confidence);

#ifdef __cplusplus
}
#endif
