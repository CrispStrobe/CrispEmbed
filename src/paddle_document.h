// SPDX-License-Identifier: Apache-2.0
// Experimental one-page PP-DocLayoutV4 + PaddleOCR-VL-1.8 parser.
#pragma once

#include "paddle_batch.h"
#include "paddle_rectify.h"
#include "pp_doclayout_v4.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace paddle_document {

struct options {
    int max_tokens = 2048;
    int slots = 4;
    float threshold = 0.5f;
    bool charts = false;
    bool seals = false;
    bool rectify = false; // PaddleX page correction, requires CRISPEMBED_PADDLE_RECTIFY=1
};

enum class task { image, ocr, table, formula, chart, seal };
const char * prompt(task t);

struct recognition {
    crispembed_paddle_status status = CRISPEMBED_PADDLE_ERROR;
    int terminal_token = -1;
    std::string text;
    std::vector<int32_t> token_ids;
    std::optional<float> mean_confidence;
};

struct block {
    pp_doclayout_v4::region layout{};
    task route = task::image;
    std::array<float, 8> crop_quad{}; // actual sampled corners, in original pixel coordinates
    int crop_width = 0, crop_height = 0;
    std::optional<recognition> output;
    std::string table_html;
    std::vector<std::string> warnings;
    std::optional<matrix3> crop_matrix; // original page to crop, if corrected
    bool complete() const;
};

struct page {
    int width = 0, height = 0;
    options settings;
    std::optional<std::array<float, 5>> warp_params;
    int clockwise_quarter_turns = 0;
    std::vector<block> blocks;
    std::optional<matrix3> page_homography; // includes any rotation when present
    // No detections are reported separately from successful nonempty pages.
    bool complete() const;
};

struct crop {
    size_t block_index;
    task route;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
};
// Callbacks must return one ordered result per crop. Batches hold up to
// 2 * slots crops (allowing decoder refill), with a separate pixel budget.
using recognizer = std::function<std::vector<recognition>(const std::vector<crop> &, int max_tokens)>;

// Both entry points take tightly packed RGB8, preserving original page coordinates.
// parse() requires an exclusively owned, idle batch engine with settings.slots slots.
page parse(const pp_doclayout_v4::Model & model, crispembed_paddle_batch * engine, const uint8_t * rgb, int width,
           int height, const options & settings = {});
page parse_layout(const pp_doclayout_v4::page_output & layout, const recognizer & recognize, const uint8_t * rgb,
                  int width, int height, const options & settings = {});
std::string to_json(const page & result);

} // namespace paddle_document
