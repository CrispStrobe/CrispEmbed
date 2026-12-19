// PP-DocLayoutV4 postprocessing only; this does not implement the neural model.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <optional>
#include <vector>

namespace pp_doclayout_v4 {

constexpr int max_queries = 300;
constexpr int num_classes = 25;

// Raw class names of the official December 2026 checkpoint. Do not silently
// collapse these to the older canonical layout enum (e.g. seal, aside_text).
const char * label_name(int label);

struct page_output {
    // All vectors are row-major. The forward graph emits the box parameters
    // already in sigmoid space, whereas classification and order are logits.
    int queries = 0;
    std::vector<float> logits;          // [queries, num_classes]
    std::vector<float> pred_boxes;      // [queries, 10]
    std::vector<float> relative_logits; // [queries, queries]
    std::vector<float> successor_logits;
    // Roll, quadrant confidence, shear, kx, ky; not applied to the boxes.
    std::optional<std::array<float, 5>> warp_params;
};

struct region {
    int query;
    int label;
    int rank;
    float score;
    std::array<float, 8> quad; // TL, TR, BR, BL; page pixel coordinates
    std::array<float, 4> box;  // enclosing x1, y1, x2, y2
};

struct page_result {
    std::vector<region> regions;
    std::optional<std::array<float, 5>> warp_params;
};

// Decode exactly one page, preserving multiple labels for a query with a shared
// reading rank. Dimensions are the original page dimensions (not model input).
// Throws std::invalid_argument for out-of-contract sizes/values. Coordinate
// overshoot is preserved, matching upstream; a downstream cropper must clip.
// Equal-score top-k ties prefer smaller flat indices for reproducibility;
// torch.topk does not guarantee tie order.
page_result postprocess(const page_output & page, int width, int height, float threshold = 0.5f);

} // namespace pp_doclayout_v4
