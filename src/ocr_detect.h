// ocr_detect.h — DBNet text detection via ggml.
//
// Loads GGUF models (from convert-dbnet-to-gguf.py), runs ResNet-18 +
// FPNC + DBHead forward pass, and returns text bounding boxes.
//
// Usage:
//   ocr_detect::context *ctx;
//   ocr_detect::load(&ctx, "dbnet-ic15-q4_k.gguf");
//   auto boxes = ocr_detect::detect_file(ctx, "document.png");
//   for (auto& b : boxes) {
//       printf("text at (%.0f,%.0f)-(%.0f,%.0f) conf=%.2f\n",
//              b.x, b.y, b.x + b.w, b.y + b.h, b.score);
//   }
//   ocr_detect::free(ctx);

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ocr_detect {

struct text_box {
    float x, y, w, h; // axis-aligned bounding box in original image coords
    float score;      // mean probability inside the detected region
    float angle;      // rotation angle (degrees), 0 for axis-aligned
    // Oriented quad (4 corners in original image coords, clockwise from top-left)
    float qx[4], qy[4];
};

struct context;

enum class score_mode {
    fast,
    accurate,
    fast_adaptive, // PP-OCRv6 opt-in: component scoring for pixel-aligned boxes
};

// Geometry and DB post-processing controls shared by routed detector callers.
struct detect_options {
    float prob_threshold = 0.3f;
    float box_threshold = 0.5f;
    float unclip_ratio = 1.5f;
    int target_short_side = 736;
    int max_side = 2000;
    // Cap on how far the short-side target may *enlarge* the source. The
    // upstream DBNet/PaddleOCR convention (limit_type="max") only ever shrinks;
    // resizing a page that already resolves its text up to short-side 736 can
    // cost >10x the pixels for detail the scan never contained, and measurably
    // *hurts* accuracy as well as speed. 0 disables the cap;
    // CRISPEMBED_OCR_DET_MAX_UPSCALE overrides it without a rebuild.
    float max_upscale = 1.0f;
    // ...but a genuine thumbnail still needs the enlargement to be detectable
    // at all: a 200x102 crop drops from one region to zero when capped. So the
    // cap only applies once the short side is already at least this many
    // pixels. Below it the old uncapped behaviour is kept.
    //
    // 120 is measured, not picked: the 616x149 low-DPI fixtures are BETTER
    // capped (CER 0.025 at 1.25 s vs 0.066 at 58 s), so the exemption must not
    // reach them, while the 200x102 thumbnail loses its only region without it.
    // The boundary therefore sits between 102 and 149.
    // CRISPEMBED_OCR_DET_UPSCALE_FLOOR overrides it.
    int upscale_floor = 120;
    int min_height = 30;
    float width_height_ratio = 8.0f;
    int max_candidates = 1000;
    int dilation = 1;
    // Score each component only over pixels that passed prob_threshold, not
    // over pixels added by `dilation` (upstream DBPostProcess never scores the
    // dilated ring). Off by default for OCR; the inpainting text-mask route
    // enables it (CRISPEMBED_INPAINT_TEXT_MASK_SCORE_UNDILATED=0 opts out).
    bool score_undilated = false;
    score_mode scoring = score_mode::fast;
};

detect_options rapid_defaults();

// Load DBNet GGUF. Returns true on success.
bool load(context ** ctx, const char * path, int n_threads = 1);

// Detect text regions from preprocessed pixels [3, H, W] CHW float32
// (already normalized with ImageNet mean/std and padded to multiple of 32).
// Coordinates are in the pixel space of the input.
std::vector<text_box> detect(context * ctx, const float * pixels, int H, int W, float prob_threshold = 0.3f,
                             float box_threshold = 0.5f, float unclip_ratio = 1.5f);

std::vector<text_box> detect_preprocessed_ex(context * ctx, const float * pixels, int H, int W,
                                             const detect_options & options);

// Detect from image file. Handles resize, normalize, pad, and coordinate
// rescaling back to original image space.
std::vector<text_box> detect_file(context * ctx, const char * path, float prob_threshold = 0.3f,
                                  float box_threshold = 0.5f, float unclip_ratio = 1.5f, int target_short_side = 736);

// Detect from interleaved uint8 pixels. RGB and grayscale input are accepted;
// coordinates in the returned boxes refer to the original image dimensions.
std::vector<text_box> detect_rgb(context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                 float prob_threshold = 0.3f, float box_threshold = 0.5f, float unclip_ratio = 1.5f,
                                 int target_short_side = 736);

std::vector<text_box> detect_rgb_ex(context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                    const detect_options & options);

// Checked variant for callers that must distinguish "no text" from a failed
// detection. Discards stale probability maps, checks backend completion and
// finite output, and clears boxes on failure. The context remains serial.
bool detect_rgb_checked(context * ctx, const uint8_t * pixels, int width, int height, int channels,
                        const detect_options & options, std::vector<text_box> & boxes, std::string & error);

std::vector<text_box> detect_file_ex(context * ctx, const char * path, const detect_options & options);

// Apply the shared DB postprocessor to an already-computed probability map.
// This is used by detector ports whose neural graph is not the legacy DBNet
// graph, so Python/C++ geometry stays identical.
std::vector<text_box> postprocess_probability_map(const float * prob_map, int map_h, int map_w,
                                                  float prob_threshold = 0.3f, float box_threshold = 0.5f,
                                                  float unclip_ratio = 1.5f, int min_area = 1, float scale_x = 1.0f,
                                                  float scale_y = 1.0f, int dilation = 0, int max_candidates = 1000,
                                                  score_mode scoring = score_mode::fast, bool score_undilated = false);

// Get probability map from last detection (for debugging/visualization).
// Returns nullptr if no detection has been run yet.
// Shape: [H_padded, W_padded], row-major, values in [0, 1].
const float * get_prob_map(const context * ctx, int * out_h, int * out_w);

bool get_intermediate(const context * ctx, const char * name, const float ** data, size_t * n_elem);

// Free resources.
void free(context * ctx);

} // namespace ocr_detect
