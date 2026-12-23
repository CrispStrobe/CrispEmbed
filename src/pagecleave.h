// pagecleave.h - split an ordered stack of pages into separate documents.
//
// Native port of PageCleave 1.0.2 (https://github.com/arbazsiddiqui/pagecleave,
// Apache-2.0, Copyright 2026 Arbaz Siddiqui; see NOTICE.marker). For every
// pair of neighbouring pages 401 numbers are computed from the pages' text and
// a 224 x 224 grey thumbnail; 300 gradient-boosted trees turn them into the
// probability that the second page starts a new document.
//
// The model is the upstream tiny.json (format "pagecleave-trees-2") or the same
// trees as GGUF (models/convert-pagecleave-to-gguf.py). No ggml graph is run.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pagecleave {

constexpr int page_size = 224; // side of a prepared page square
constexpr size_t square_bytes = size_t(page_size) * page_size;
constexpr int n_features = 401;

struct document {
    int first_page = 0; // 1-based, inclusive
    int last_page = 0;  // 1-based, inclusive
    double start_probability = 0;
};

struct model {
    double baseline = 0;
    double cut = 0.48;
    // Flattened trees. A leaf has left == -1.
    std::vector<int32_t> roots, feature, left, right;
    std::vector<uint8_t> missing_left;
    std::vector<double> threshold, value;
};

// Load tiny.json or the converted GGUF. Throws std::runtime_error.
model load(const std::string & path);

// Page image (tightly packed uint8, 1 to 4 channels; alpha is ignored) to the
// 224 x 224 grey square the model reads. False on invalid input.
bool prepare(const uint8_t * pixels, int width, int height, int channels, uint8_t * square);

// Row-major (pages - 1) x 401 features. `squares` holds pages * square_bytes
// prepared bytes, or is null for text only (much less accurate).
std::vector<float> features(const std::vector<std::string> & texts, const uint8_t * squares);

// Probability that the join described by one feature row starts a document.
double predict(const model & m, const float * row);

// One probability per page; page 1 is always 1.
std::vector<double> start_probabilities(const model & m, const std::vector<std::string> & texts,
                                        const uint8_t * squares);

// Group pages: a page starts a document when its probability is at least cut.
std::vector<document> documents(const std::vector<double> & probabilities, double cut);

} // namespace pagecleave
