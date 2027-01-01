#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kraken_blla_context kraken_blla_context;

// Load a Kraken BLLA baseline/region segmentation model from GGUF (arch="kraken_blla").
// Disabled cleanly if CRISPEMBED_KRAKEN_BLLA=0. Returns NULL on failure.
kraken_blla_context * kraken_blla_init(const char * model_path, int n_threads);
void kraken_blla_free(kraken_blla_context * ctx);

// Segment an RGB, RGBA, or grayscale uint8 page image.
// Returns an owned JSON string valid until the next call or kraken_blla_free():
//   {
//     "width": W, "height": H, "heatmap_width": HW, "heatmap_height": HH,
//     "regions": [{"id":"r0","type":"text","bbox":[x0,y0,x1,y1],"polygon":[[x,y],...],"score":0.9}],
//     "lines": [{"id":"l0","type":"default","region_id":"r0","column":0,
//                "baseline":[[x,y],...],"boundary":[[x,y],...],"bbox":[x0,y0,x1,y1],"score":0.9}]
//   }
// Pass <= 0 for baseline_threshold or region_threshold to use defaults (0.30 / 0.50).
// Returns NULL on error (see kraken_blla_last_error).
const char * kraken_blla_segment(kraken_blla_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                 float baseline_threshold, float region_threshold);

// Order columns from right to left (Arabic, Hebrew, Persian) with Kraken's region-aware
// rule and number them from the right. Off by default. Applies to later calls on ctx.
// CRISPEMBED_BLLA_KRAKEN_ORDER=1 uses the same rule for left-to-right pages.
void kraken_blla_set_right_to_left(kraken_blla_context * ctx, int right_to_left);

// Access the last forward pass's [channels, hm_h, hm_w] float32 sigmoid probability map.
// Owned by ctx; valid until the next kraken_blla_segment call or kraken_blla_free().
const float * kraken_blla_heatmap(const kraken_blla_context * ctx, int * out_c, int * out_h, int * out_w);

// Run only the vectorization/reading-order post-processor on a caller-supplied
// [channels, hm_h, hm_w] sigmoid probability map (useful for deterministic unit tests).
// Returns owned JSON string matching kraken_blla_segment().
const char * kraken_blla_vectorize_heatmap(kraken_blla_context * ctx, const float * heatmap, int channels, int hm_h,
                                           int hm_w, int orig_w, int orig_h, float baseline_threshold,
                                           float region_threshold);

const char * kraken_blla_last_error(const kraken_blla_context * ctx);

// Stage-by-stage parity harness against an archive written by
// tools/dump_kraken_blla_reference.py (real kraken 7 TorchVGSL intermediates).
// Runs preprocessing + the full VGSL forward, compares the input canvas and
// every layer output with the 0.999 per-row cosine gate ("F16 PASS"), checks
// that the class-map argmax is identical (mismatches over all heatmap pixels)
// and returns the failure count (0 = pass). `f16 PASS` means all stages pass
// the 0.999 per-row cosine gate with zero argmax mismatches.
int kraken_blla_diff(kraken_blla_context * ctx, const char * ref_path, const uint8_t * pixels, int width, int height,
                     int channels);

#ifdef __cplusplus
}
#endif
