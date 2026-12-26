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

// Not from upstream, which aligns single sentences: the longer a text, the more
// words find a wrong partner far away. These two find where to divide a pair of
// texts, given the links of a first pass. *_ends[k] says that a sentence can end
// after word k, and sizes the texts. A cut is the number of words before it.
struct cut {
    int src = 0;
    int tgt = 0;
};
// Sentence ends that belong together, in order. A sentence without a partner stays
// together with the next one.
std::vector<cut> sentence_cuts(const std::vector<link> & links, const std::vector<char> & src_ends,
                               const std::vector<char> & tgt_ends);
// A late place that few links cross, for a part without such sentence ends.
// Without links, in proportion to the words left: rest_* follow after this part.
cut any_cut(const std::vector<link> & links, int n_src, int n_tgt, int rest_src, int rest_tgt);

// Which sentences of two texts belong together, from the hidden states of both:
// a sentence matches where its tokens find closer partners than in the others.
// Unlike sentence_cuts this compares all sentences with each other, so it works
// with models whose word links are poor. *_at[i] is the first token of sentence i,
// and the last entry the number of tokens. The blocks rise on both sides; one has
// up to three sentences on a side, and a sentence in no block has no partner.
// Texts of more than `longest` tokens are compared stretch by stretch, up to one
// without any match.
struct block {
    cut from, to; // sentences [from, to)
};
std::vector<block> match_sentences(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                                   const std::vector<int> & tgt_at, int longest = 2048);

// The same question for texts without sentence ends, cut into pieces of a few words
// anywhere: a path of pieces {i, j} that belong together. It rises on both sides, a
// piece may appear several times, and one without a clear partner is not in it.
std::vector<cut> match_pieces(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                              const std::vector<int> & tgt_at, int longest = 2048);

// Whether a sentence can end after word k, for each word: it closes with . ! ? or
// a similar mark, or it is a quote or bracket after such a word.
std::vector<char> sentence_ends(const char * const * words, int n_words);

} // namespace word_align
