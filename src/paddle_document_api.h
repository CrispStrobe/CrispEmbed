// SPDX-License-Identifier: Apache-2.0
// Experimental resident PP-DocLayoutV4 + PaddleOCR-VL-1.8 parser.
#pragma once

#include "crispembed.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct crispembed_paddle_document crispembed_paddle_document;

// ABI 1. Callers must opt in with CRISPEMBED_PP_DOCLAYOUT_V4=1 and
// CRISPEMBED_PADDLE_BATCH=1. The caller verifies the recognizer file digest
// and keeps both files immutable for the lifetime of the engine. Init checks
// the layout digest and recognizer source metadata and returns NULL on error.
CRISPEMBED_API int crispembed_paddle_document_abi(void);
CRISPEMBED_API crispembed_paddle_document * crispembed_paddle_document_init(const char * layout_path,
                                                                            const char * recognizer_path, int threads,
                                                                            int slots, int max_tokens, float threshold,
                                                                            int charts, int seals);
// As above, optionally request page correction with rectify=1. This also
// requires CRISPEMBED_PADDLE_RECTIFY=1. The original initializer never rectifies.
CRISPEMBED_API crispembed_paddle_document * crispembed_paddle_document_init_ex(const char * layout_path,
                                                                               const char * recognizer_path,
                                                                               int threads, int slots, int max_tokens,
                                                                               float threshold, int charts, int seals,
                                                                               int rectify);

// One caller at a time per engine, including teardown. A concurrent parse is
// rejected. Input is exactly width * height * 3 bytes of tightly packed RGB8.
// Returns owned UTF-8 JSON (size excludes trailing NUL), or NULL and size 0
// on invalid input or inference failure. Inspect complete, blocks and stop
// evidence even for non-NULL results. Layout-only pages contain no OCR proof.
// Graph counters describe only this call. Free each result independently.
CRISPEMBED_API const char * crispembed_paddle_document_parse(crispembed_paddle_document * engine, const uint8_t * rgb,
                                                             size_t size, int width, int height, size_t * json_size);
CRISPEMBED_API void crispembed_paddle_document_json_free(const char * json);
CRISPEMBED_API void crispembed_paddle_document_free(crispembed_paddle_document * engine);

#ifdef __cplusplus
}
#endif
