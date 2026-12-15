// vlm_fit.h — fit a VLM's image budget to the GPU's free memory before the
// page is encoded, and shrink it again when an allocation still fails.
//
// A VLM's memory grows with the image: the vision encoder's activations per
// patch, the decoder's prefill activations and KV cache per image token. A
// large scan at the reference processor's max_pixels can need more than a
// 4 GB card has left after the weights (Qwen3-VL-2B: a 1920x2985 page gave a
// 9701-token context, the KV cache could not be allocated, and ggml aborted).
// Engines estimate the per-pixel cost from their hyperparameters, lower
// max_pixels until the estimate fits, never below the reference min_pixels,
// and retry with a smaller budget if an allocation fails anyway.
#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace core_vlm_fit {

// Share of the free memory an estimate may use: the estimate leaves out the
// graph's smaller tensors and the driver's own overhead.
constexpr double kHeadroom = 0.8;

// Free bytes on the backend's device plus memory the engine already holds and
// will reuse (its compute buffer, a previous page's KV cache). 0 = do not fit:
// CPU backends (host RAM has its own guard) and devices that report nothing.
inline size_t device_budget(ggml_backend_t backend, size_t reusable_bytes = 0) {
    if (!backend) return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) return 0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if (free_b == 0) return 0;
    return free_b + reusable_bytes;
}

// Off with CRISPEMBED_VLM_FIT_MEMORY=0 (the reference max_pixels is then used
// even when it cannot fit; allocation failures still return errors).
inline bool enabled() {
    const char * e = std::getenv("CRISPEMBED_VLM_FIT_MEMORY");
    return !(e && e[0] == '0' && e[1] == '\0');
}

// Bytes per image token in a decoder: K and V for every layer, plus the
// prefill activations (residual, norm, attention in/out, gated MLP), F32.
inline double decoder_bytes_per_token(int layers, int kv_dim, int kv_elem_bytes, int hidden, int intermediate) {
    return 2.0 * layers * kv_dim * kv_elem_bytes + 4.0 * (6.0 * hidden + 3.0 * intermediate);
}

// Bytes per vision patch in an encoder graph using fused (flash) attention.
inline double encoder_bytes_per_patch(int hidden, int intermediate) {
    return 4.0 * (6.0 * hidden + 3.0 * intermediate);
}

struct cost {
    double pixels_per_patch = 196; // patch_size^2
    double pixels_per_token = 784; // (patch_size * merge)^2
    double encoder_per_patch = 0;  // encoder_bytes_per_patch
    double decoder_per_token = 0;  // decoder_bytes_per_token (incl. KV)
    double kv_per_token = 0;       // KV part of decoder_per_token
    double fixed_tokens = 0;       // prompt text + max_new_tokens (KV only)
};

// Estimated bytes for a page of `pixels`: KV for every position plus the
// larger of the encoder's and the decoder's activations (they share one
// compute buffer and run one after the other).
inline double estimate(const cost & c, double pixels) {
    const double patches = pixels / c.pixels_per_patch;
    const double tokens = pixels / c.pixels_per_token;
    const double kv = c.kv_per_token * (tokens + c.fixed_tokens);
    const double act = std::max(c.encoder_per_patch * patches, (c.decoder_per_token - c.kv_per_token) * tokens);
    return kv + act;
}

// Largest pixel budget <= max_pixels whose estimate fits kHeadroom * budget,
// never below min_pixels. budget 0 (unknown) returns max_pixels unchanged.
inline long long fit_pixels(const cost & c, long long max_pixels, long long min_pixels, size_t budget) {
    if (budget == 0 || max_pixels <= min_pixels) return max_pixels;
    const double room = kHeadroom * (double)budget;
    if (estimate(c, (double)max_pixels) <= room) return max_pixels;
    double lo = (double)min_pixels, hi = (double)max_pixels;
    for (int i = 0; i < 48; ++i) { // estimate() is increasing in pixels
        const double mid = 0.5 * (lo + hi);
        (estimate(c, mid) <= room ? lo : hi) = mid;
    }
    return std::max(min_pixels, (long long)lo);
}

// fit_pixels with the engine's message when the budget is lowered.
inline long long fit_and_report(const char * engine, const cost & c, long long max_pixels, long long min_pixels,
                                size_t budget) {
    if (!enabled()) return max_pixels;
    const long long fitted = fit_pixels(c, max_pixels, min_pixels, budget);
    if (fitted < max_pixels)
        std::fprintf(stderr,
                     "%s: the %.1f MP image budget needs ~%.1f GB on the GPU (%.1f GB available); "
                     "lowering it to %.1f MP (CRISPEMBED_VLM_FIT_MEMORY=0 disables)\n",
                     engine, max_pixels / 1e6, estimate(c, (double)max_pixels) / 1e9, budget / 1e9, fitted / 1e6);
    return fitted;
}

// Pixel budget for a retry after an allocation failure: 60% of the pixels the
// failed attempt used, or 0 when that would drop below min_pixels.
inline long long retry_pixels(long long used_pixels, long long min_pixels) {
    const long long next = (long long)(0.6 * (double)used_pixels);
    return next >= min_pixels ? next : 0;
}

} // namespace core_vlm_fit
