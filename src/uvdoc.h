#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// UVDoc / HeOCR flatten-uvdoc v1.0 (MIT, upstream tanguymagne/UVDoc):
// page-level unwarping helper model, no text output.  Input image [1,3,712,488]
// RGB / 255 -> grid [1,2,45,31] of points on the photo for points evenly spread
// over the flat sheet, in [-1,1].  The runtime reproduces upstream
// heocr.ocr.flatsheet: Pillow RGB bilinear preprocessing, the 45x31 grid in
// source pixel coordinates, the bend check (degrees; a flatter sheet is left
// as it lies), the AROUND edge extrapolation and the MESH bicubic flattening.
// Graph: resnet_head 2 convs -> 3 residual blocks (32ch) -> layer2 (64ch,
// 4 blocks) -> layer3 (128ch, 6 blocks) -> 6 dilated bridge branches (768ch
// concat) -> 1x1 ->128 -> reflect-pad -> 5x5 conv -> PRelu -> reflect-pad ->
// 5x5 conv -> grid.

typedef struct uvdoc_context uvdoc_context;

typedef struct uvdoc_timing {
    double preprocess_ms;
    double graph_ms;
    double post_ms;
    double total_ms;
} uvdoc_timing;

// Load the GGUF model (arch uvdoc).  Returns NULL on failure.
uvdoc_context * uvdoc_init(const char * model_path, int n_threads);
void uvdoc_free(uvdoc_context * ctx);

// Run the grid head on packed uint8 pixels (channels 1, 3 or 4; converted to
// RGB like PIL convert("RGB")).  Writes rows*cols*2 floats interleaved (x,y)
// in [-1,1] into out_xy (capacity >= rows*cols*2); returns 0 on success.
int uvdoc_grid(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels, float * out_xy,
               int capacity, int * out_rows, int * out_cols);

// Same, but returns the grid in source image pixel coordinates
// ((grid + 1) / 2 * [width - 1, height - 1]), as upstream Flattener.grid.
int uvdoc_grid_pixels(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels, float * out_xy,
                      int capacity, int * out_rows, int * out_cols);

// Upstream heocr.ocr.flatsheet.bend(): spread in degrees of the line directions
// on the photo (3/97 percentile of column-step angles in three-step groups).
int uvdoc_bend_deg(const float * grid_xy, int rows, int cols, float * out_deg);

// Upstream heocr.ocr.flatsheet.around(): extrapolate the grid by around_rows /
// around_cols steps using edge slopes over `edge` steps.
int uvdoc_around_grid(const float * grid_xy, int rows, int cols, int around_rows, int around_cols, int edge,
                      float * out_xy, int * out_rows, int * out_cols);

// Full upstream Flattener.flat() pipeline: grid -> pixel grid -> bend check
// (>= bent_deg) -> around -> MESH bicubic transform.  Returns 1 when the sheet
// was flattened (*out_pixels receives a malloc'd buffer freed with
// uvdoc_free_image), 0 when the sheet is already flat (bend < bent_deg;
// *out_w = *out_h = 0), -1 on error.  Output channels match input (1 or 3).
int uvdoc_flatten(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                  uint8_t ** out_pixels, int * out_w, int * out_h, int * out_ch, float * out_bend_deg);
void uvdoc_free_image(void * pixels);

// Model metadata helpers.
int uvdoc_input_width(const uvdoc_context * ctx);
int uvdoc_input_height(const uvdoc_context * ctx);
int uvdoc_grid_rows(const uvdoc_context * ctx);
int uvdoc_grid_cols(const uvdoc_context * ctx);
float uvdoc_bent_threshold(const uvdoc_context * ctx);

// Last run diagnostics (valid until the next grid/flatten/free).
const float * uvdoc_last_grid(const uvdoc_context * ctx, int * count);        // raw model grid [2,45,31]
const float * uvdoc_last_input(const uvdoc_context * ctx, int * count);       // RGB NCHW [3,712,488]
const float * uvdoc_last_grid_pixels(const uvdoc_context * ctx, int * count); // [rows,cols,2]
bool uvdoc_last_timing(const uvdoc_context * ctx, uvdoc_timing * timing);

// Stage-by-stage comparison against a reference archive from
// tools/dump_uvdoc_reference.py.  Uses the last grid() input; compares the
// input canvas, every named graph stage, grid pixels and the bend angle.
// Prints one line per stage and returns the failure count (0 = PASS at
// cos_min >= 0.999).
int uvdoc_diff(uvdoc_context * ctx, const char * ref_path);

#ifdef __cplusplus
}
#endif
