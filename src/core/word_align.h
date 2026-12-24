// src/core/word_align.h — which words of two sentences belong together, by the
// rule of awesome-align (Dou & Neubig, EACL 2021).
//
// Input are the hidden states of the subword tokens of both sentences and, for
// every token, the index of the word it came from (-1 for [CLS]/[SEP]). The dot
// products of all token pairs go through a softmax once along the rows and once
// along the columns; a pair counts when BOTH probabilities exceed the threshold.
// Two words are linked when any pair of their tokens counts.
//
// The dot products need the RAW hidden states: the checkpoints were trained on
// them, and L2-normalised vectors make every softmax nearly flat.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace core_word_align {

struct link {
    int32_t source; // word index in the first sentence
    int32_t target; // word index in the second sentence
    float score;    // best min(row probability, column probability) of the token pairs
};

// Links ordered by source word, then target word.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline std::vector<link> align(const float * a, const std::vector<int32_t> & a_words, const float * b,
                               const std::vector<int32_t> & b_words, int dim, float threshold) {
    std::vector<size_t> rows, cols;
    for (size_t i = 0; i < a_words.size(); i++)
        if (a_words[i] >= 0) rows.push_back(i);
    for (size_t j = 0; j < b_words.size(); j++)
        if (b_words[j] >= 0) cols.push_back(j);
    const size_t R = rows.size(), C = cols.size();
    if (R == 0 || C == 0 || dim <= 0) return {};

    // Kept in double: exact ties and probabilities near the threshold must not
    // depend on the order in which the compiler vectorises a sum.
    std::vector<double> dot(R * C);
    for (size_t r = 0; r < R; r++) {
        const float * x = a + rows[r] * (size_t)dim;
        for (size_t c = 0; c < C; c++) {
            const float * y = b + cols[c] * (size_t)dim;
            double sum = 0;
            for (int d = 0; d < dim; d++) sum += (double)x[d] * y[d];
            dot[r * C + c] = sum;
        }
    }

    std::vector<double> by_row(R * C), col_max(C, -HUGE_VAL), col_sum(C, 0.0);
    for (size_t r = 0; r < R; r++) {
        const double * line = &dot[r * C];
        const double top = *std::max_element(line, line + C);
        double sum = 0;
        for (size_t c = 0; c < C; c++) sum += by_row[r * C + c] = std::exp(line[c] - top);
        for (size_t c = 0; c < C; c++) by_row[r * C + c] /= sum;
        for (size_t c = 0; c < C; c++) col_max[c] = std::max(col_max[c], line[c]);
    }
    for (size_t r = 0; r < R; r++)
        for (size_t c = 0; c < C; c++) col_sum[c] += std::exp(dot[r * C + c] - col_max[c]);

    std::map<std::pair<int32_t, int32_t>, double> found;
    for (size_t r = 0; r < R; r++) {
        for (size_t c = 0; c < C; c++) {
            const double by_col = std::exp(dot[r * C + c] - col_max[c]) / col_sum[c];
            const double p = std::min(by_row[r * C + c], by_col);
            if (!(p > threshold)) continue;
            double & best = found[{ a_words[rows[r]], b_words[cols[c]] }];
            best = std::max(best, p);
        }
    }
    std::vector<link> out;
    out.reserve(found.size());
    for (const auto & f : found) out.push_back({ f.first.first, f.first.second, (float)f.second });
    return out;
}

} // namespace core_word_align
