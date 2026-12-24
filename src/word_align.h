// word_align.h: word-alignment heads of awesome-align and SimAlign.
//
// Pure functions over two matrices of contextual subword embeddings; the
// encoder forward lives in crispembed.cpp (crispembed_word_align).
//
// Ported from, with identical extraction rules:
//   awesome-align (Dou & Neubig 2021, BSD-3-Clause)
//     awesome_align/modeling.py   BertGuideHead.forward, get_aligned_word
//     awesome_align/sparsemax.py  entmax15
//   SimAlign (Jalili Sabet et al. 2020, MIT)
//     simalign/simalign.py        SentenceAligner
// Copyright notices: licenses/word-align.txt.

#pragma once

#include <cstdint>
#include <vector>

namespace word_align {

// One sentence: row-major [n_tokens, dim] hidden states WITHOUT special tokens,
// and the word each token belongs to (non-decreasing).
struct sentence {
    const float * hidden = nullptr;
    int n_tokens = 0;
    int dim = 0;
    const int32_t * word_ids = nullptr;
};

struct link {
    int32_t src = 0; // source word index
    int32_t tgt = 0; // target word index
    float score = 0.0f;
};

enum class extraction { softmax, entmax15 };
enum class matching { inter, itermax, mwmf, fwd, rev };

// awesome-align: S = h_src . h_tgt^T on raw hidden states, normalized over rows
// and over columns; a token pair is linked when both probabilities exceed
// `threshold` (entmax15 ignores it and uses 0, as upstream does). `score` is
// upstream's --output_prob_file value, the maximum over a word pair's tokens.
std::vector<link> awesome(const sentence & src, const sentence & tgt, extraction ex, float threshold);

// SimAlign: (cos + 1) / 2 similarity, optional distortion penalty, then the
// selected matching. `average_words` is upstream's token_type="word": subword
// vectors are averaged per word first. `score` is the similarity of the matched
// cell (maximum over a word pair's tokens); upstream reports none.
std::vector<link> simalign(const sentence & src, const sentence & tgt, matching mode, bool average_words,
                           float distortion);

} // namespace word_align
