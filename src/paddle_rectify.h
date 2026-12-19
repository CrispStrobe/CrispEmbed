// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace paddle_document {

using matrix3 = std::array<double, 9>; // row-major, mapping [x,y,1] column vectors

struct correction {
    std::optional<matrix3> homography;
    int rot90_k = 0; // counterclockwise quarter turns, only for the integer path
};

correction plan_correction(int width, int height, const std::optional<std::array<float, 5>> & warp);

struct rectified_crop {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    // The full page-to-crop transform when corrected. Absent for plain slicing.
    std::optional<matrix3> crop_matrix;
    std::array<float, 8> crop_quad{}; // inverse-mapped crop pixel centres, possibly beyond the page
};

// Tightly packed RGB8, four detector points in original page pixels. Failure
// to produce a bounded crop returns an empty result.
rectified_crop rectify(const uint8_t * rgb, int width, int height, const std::array<float, 8> & quad,
                       const correction & plan);

} // namespace paddle_document
