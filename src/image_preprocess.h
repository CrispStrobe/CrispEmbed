// image_preprocess.h — in-process image preprocessing for BidirLM-Omni /
// Qwen2VL-style vision towers. Removes the runtime dependency on the
// Python `transformers` AutoImageProcessor for the CLI / mobile builds.
//
// Pipeline (mirrors HF Qwen2VLImageProcessorFast):
//   1. Load image (stb_image, JPG/PNG/etc).
//   2. RGB-convert if needed.
//   3. smart_resize: round H and W to multiples of `factor = patch_size *
//      merge_size`, clamping the total pixel count to [min_pixels, max_pixels]
//      while keeping the aspect ratio as close as possible.
//   4. Resize the image to the new dimensions (Catmull-Rom bicubic with
//      antialiasing for downscale — same kernel/sampling torchvision v2
//      uses by default, so output should match HF byte-tight on the resize
//      step alone).
//   5. Rescale to [0, 1] and normalize per-channel with OpenAI CLIP mean/std.
//   6. Pad on the temporal axis to a multiple of `temporal_patch_size` by
//      repeating the last frame.
//   7. Patchify into (n_patches, in_C * T_patch * patch_size * patch_size)
//      flattened rows + (1, 3) grid_thw triplet (t=1, h, w).
//
// PARITY: bicubic + antialias matches torchvision v2's default for uint8
// tensor inputs (with rounded uint8 round-trip after resize). With the
// correct mean/std/min_pixels/max_pixels for the model, cosine vs HF's
// `Qwen2VLImageProcessorFast` lands at ~0.99998 on typical photographs;
// the residual is sub-pixel bicubic kernel weight quantization (PyTorch
// uses int16-quantized weights for uint8 input; we use float weights).

#pragma once

#include <stdint.h>
#include <stddef.h>

#include <string>
#include <vector>

namespace image_preproc {

// Default OpenAI CLIP normalization (per-channel RGB) — used by some VL models.
constexpr float kCLIPMean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
constexpr float kCLIPStd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };

// Defaults for BidirLM-Omni / Qwen2-VL: mean=std=0.5 (maps [0,1] → [-1,1]),
// min_pixels=256² (`shortest_edge`), max_pixels=1024² (`longest_edge`). Match
// the values in the model's `preprocessor_config.json`. Other VL models
// (e.g. CLIP-based) override mean/std via the `config` struct.
struct config {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int merge_size = 2;
    int min_pixels = 256 * 256;   // 65536
    int max_pixels = 1024 * 1024; // 1048576
    float mean[3] = { 0.5f, 0.5f, 0.5f };
    float std[3] = { 0.5f, 0.5f, 0.5f };
    // Optional document deskew before smart_resize (scan_cleanup consensus
    // detector + bilinear rotation, white fill). Off by default: photographs
    // must not be rotated; enable for scanned-document embeddings.
    int deskew = 0;
    float deskew_max_angle = 15.0f;
    // If > 0, pre-scale the nominal input dims so the longest side equals this
    // value before smart_resize (both up and down). Emulates pipelines that
    // render every page at a fixed longest side and then apply the standard
    // HF resize; the actual pixel resample still happens in one step.
    int target_longest = 0;
};

struct result {
    // (n_patches, in_C * T_patch * patch_size * patch_size) row-major float32.
    // For the BidirLM-Omni defaults (in_C=3, T=2, P=16) the row width is 1536.
    std::vector<float> patches;
    int32_t grid_thw[3] = { 1, 0, 0 }; // (t, h_in_patches, w_in_patches)
    int n_patches = 0;
    int row_dim = 0;
    // Resized H, W in pixels — useful for diagnostics / parity tests.
    int resized_h = 0;
    int resized_w = 0;
};

// HF parity smart_resize: round H and W to the nearest multiple of `factor`,
// clamp to [min_pixels, max_pixels], preserve aspect ratio.
// Returns (h_bar, w_bar) via out params. Aborts (returns false) if the
// aspect ratio exceeds 200:1.
bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels, int * out_h, int * out_w);

// Run the full preprocessing pipeline on a JPG/PNG/BMP/etc. file.
// Returns false on disk read / decode failure or absurd aspect ratio.
bool preprocess_file(const char * path, const config & cfg, result & out);

// Same, but takes pre-decoded RGB (or RGBA — alpha is dropped) interleaved
// uint8 pixels. Useful when the caller already has the bytes (e.g. from a
// Python wrapper).
bool preprocess_rgb(const uint8_t * rgb, int height, int width, int channels, const config & cfg, result & out);

// ── InternVL2 dynamic tiling ────────────────────────────────────────

struct internvl_config {
    int image_size = 448; // tile size
    int min_dynamic_patch = 1;
    int max_dynamic_patch = 12;
    bool use_thumbnail = true;
    float mean[3] = { 0.485f, 0.456f, 0.406f };
    float std[3] = { 0.229f, 0.224f, 0.225f };

    // MSAC second pass only (see preprocess_internvl_msac_rgb). When both are
    // non-zero, candidate grids (r, c) are rejected unless
    // `prior_cols % c != 0 && prior_rows % r != 0`, which is how H2OVL forces
    // the fine grid to not be a sub-grid of the coarse one. 0 = no exclusion,
    // i.e. ordinary single-scale behaviour.
    int exclude_prior_rows = 0;
    int exclude_prior_cols = 0;
    bool reference_resize = false; // Pillow bicubic grid and thumbnail, as in InternVL2
};

struct internvl_result {
    // (n_tiles, 3, image_size, image_size) planar float32, normalized.
    // When present, the last tile is the full-image thumbnail.
    std::vector<float> tiles;
    int n_tiles = 0;
    int tile_size = 0; // = image_size (448)
    int grid_rows = 0;
    int grid_cols = 0;
};

// Dynamic tiling: split image into 1-12 tiles of 448x448.
// Finds optimal (rows, cols) grid that best matches the image aspect ratio.
// Optionally appends a thumbnail (whole image resized to 448x448).
bool preprocess_internvl_file(const char * path, const internvl_config & cfg, internvl_result & out);

bool preprocess_internvl_rgb(const uint8_t * rgb, int height, int width, int channels, const internvl_config & cfg,
                             internvl_result & out);

// H2OVL Multi-Scale Adaptive Cropping. Tiles the page twice — the ordinary
// coarse grid, then a finer grid constrained to not divide the coarse one —
// and returns them in the order the model was trained on:
//
//     fine[:-1] + coarse[:-1] + fine[-1:]      (thumbnail last)
//
// i.e. both grids' tiles, each without its own thumbnail, followed by the fine
// thumbnail. Roughly double the tiles of a single-scale pass. Models with
// `use_msac` in their config (h2ovl-mississippi-2b) require this; feeding them
// single-scale tiles yields fluent nonsense rather than a transcription.
//
// Returns false when the exclusion leaves no admissible fine grid, which the
// caller should treat as "cannot serve this image", not as a reason to fall
// back to single-scale.
bool preprocess_internvl_msac_rgb(const uint8_t * rgb, int height, int width, int channels, const internvl_config & cfg,
                                  internvl_result & out);

// Standalone separable bicubic resize (a = -0.5 Catmull-Rom) with antialiasing
// on downscale, matching PIL's uint8 resize (round + clamp) — i.e. the resample
// used by HF ViTImageProcessor / torchvision. `src` is HWC uint8 (src_h, src_w,
// channels); `dst` is HWC float32 (dst_h, dst_w, channels) in [0, 255].
// Reusable by any fixed-size preprocessor that needs HF-parity resizing.
void resize_bicubic_u8_hwc(const uint8_t * src, int src_h, int src_w, float * dst, int dst_h, int dst_w, int channels);

// PIL-exact separable bicubic (Pillow Resample.c precompute_coeffs + the two
// 8-bit passes). Use this when the reference is an HF SLOW image processor
// (`resample: 3` going through PIL) rather than a torchvision fast one — the
// two resamplers differ by up to 18/255 on real pages. Same signature as
// resize_bicubic_u8_hwc; `dst` is HWC float32 holding integral [0, 255] values.
//
// Measured vs `Image.resize(..., BICUBIC)`: bit-exact on 452x317 -> 448x320,
// and <= 1/255 on ~100 pixels of 750k on four other page resizes.
void resize_bicubic_pil_u8_hwc(const uint8_t * src, int src_h, int src_w, float * dst, int dst_h, int dst_w,
                               int channels);

// Pillow-exact BILINEAR (`resample: 2`, ViTImageProcessor's config value on
// the medieval-data TrOCR fine-tunes) with the same 22-bit fixed-point,
// 8-bit-intermediate code path as the bicubic variant.
void resize_bilinear_pil_u8_hwc(const uint8_t * src, int src_h, int src_w, float * dst, int dst_h, int dst_w,
                                int channels);

} // namespace image_preproc
