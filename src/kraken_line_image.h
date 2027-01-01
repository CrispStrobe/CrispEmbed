// Masked and straightened text line images from a baseline and its outline.
#pragma once

#include <cstdint>
#include <vector>

namespace kraken_line_image {

struct point {
    int x = 0;
    int y = 0;
};

// Cuts one text line out of a page the way Kraken 7.3 does for its baseline
// recognisers (kraken.lib.segmentation.extract_polygons, Apache-2.0):
//   - pixels outside the outline become black, so neighbouring lines vanish
//   - a two-point baseline is rotated level
//   - a longer baseline is straightened by bilinear quads along the polyline
//   - the empty margin is cropped away
// Grey (1 channel) and RGB (3 channels) input give the bytes of the original.
// Coordinates are image pixels. Points outside the page are moved to its edge
// and repeated baseline points are dropped, where the original stops instead.
// Returns interleaved pixels with the input's channel count, or an empty
// vector for a baseline shorter than 5 px, fewer than 3 outline points, an
// all-black line or a result above 64 megapixels.
std::vector<uint8_t> extract(const uint8_t * pixels, int width, int height, int channels,
                             const std::vector<point> & baseline, const std::vector<point> & boundary, int * out_width,
                             int * out_height);

} // namespace kraken_line_image
