#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ppocrv6_ocr_context ppocrv6_ocr_context;

ppocrv6_ocr_context * ppocrv6_ocr_init(const char * model_path, int n_threads);
void ppocrv6_ocr_free(ppocrv6_ocr_context * ctx);
// Override the opt-in graph acceptance for a routed page without mutating the
// process environment. Use -1 to restore environment-controlled behavior.
void ppocrv6_ocr_set_graph_accept(ppocrv6_ocr_context * ctx, int accept);
const char * ppocrv6_ocr_recognize_raw(ppocrv6_ocr_context * ctx, const uint8_t * pixels, int width, int height,
                                       int channels, int * out_len);
// Recognize a group of line crops while retaining caller order. Crops are
// internally visited by dynamic model width so width-keyed graph state can be
// reused; output strings are copied into caller-owned buffers.
int ppocrv6_ocr_recognize_raw_batch(ppocrv6_ocr_context * ctx, const uint8_t * const * pixels, const int * widths,
                                    const int * heights, const int * channels, int count, char * const * outputs,
                                    const int * capacities, int * lengths);
// Optional internal entry points: legacy APIs above never compute probability.
// Means follow Paddle CTCLabelDecode: selected softmax probabilities averaged
// over emitted vocabulary units, not UTF-8 bytes or guaranteed Unicode chars.
// Valid blank-only output is 0; invalid/nonfinite/unsupported output is -1.
// Batch means retain caller order; truncated or uncopied outputs remain -1.
// Nullable destinations disable probability work. No calibrated-error claim.
const char * ppocrv6_ocr_recognize_raw_with_confidence(ppocrv6_ocr_context * ctx, const uint8_t * pixels, int width,
                                                       int height, int channels, int * out_len,
                                                       float * mean_confidence);
int ppocrv6_ocr_recognize_raw_batch_with_confidence(ppocrv6_ocr_context * ctx, const uint8_t * const * pixels,
                                                    const int * widths, const int * heights, const int * channels,
                                                    int count, char * const * outputs, const int * capacities,
                                                    int * lengths, float * mean_confidences);

const char * ppocrv6_ocr_recognize(ppocrv6_ocr_context * ctx, const float * pixels, int width, int height,
                                   int * out_len);

#ifdef __cplusplus
}
#endif
