// tests/test_word_align.cpp — the link rule of awesome-align (core/word_align.h).
//
// Hermetic: no model, no network. The expected probabilities are worked out by
// hand in the comments.
//
//   c++ -std=c++17 -O1 -Isrc tests/test_word_align.cpp -o /tmp/test-word-align && /tmp/test-word-align

#include "core/word_align.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) failures++;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

int main() {
    using core_word_align::align;
    const int dim = 2;

    // Tokens: <s>, word 0, word 1 (two pieces), </s>. The special tokens carry
    // huge vectors: if they took part, their softmax would swallow all others.
    const std::vector<float> a = { 99, 99, 10, 0, 0, 10, 0, 10, 99, 99 };
    const std::vector<int32_t> a_words = { -1, 0, 1, 1, -1 };
    const std::vector<float> b = { 99, 99, 0, 1, 1, 0, 99, 99 };
    const std::vector<int32_t> b_words = { -1, 0, 1, -1 };
    auto links = align(a.data(), a_words, b.data(), b_words, dim, 1e-3f);
    check(links.size() == 2, "two links, special tokens left out");
    if (links.size() == 2) {
        check(links[0].source == 0 && links[0].target == 1, "first word to second word");
        check(links[1].source == 1 && links[1].target == 0, "both pieces give one link");
        // Row of word 0: exp(0), exp(10) -> 0.9999546; its column: exp(10), 1, 1.
        check(std::fabs(links[0].score - 1 / (1 + 2 * std::exp(-10.0))) < 1e-6, "score is the smaller probability");
        // Word 1 has two equal pieces, so each gets half of the column.
        check(std::fabs(links[1].score - 0.5) < 1e-4, "pieces share the column");
    }

    // Both directions must agree: every row of this pair points at column 0,
    // but the column belongs to the stronger row.
    const std::vector<float> c = { 1, 0, 20, 0 }, d = { 1, 0, 0, 1 };
    links = align(c.data(), { 0, 1 }, d.data(), { 0, 1 }, dim, 1e-3f);
    // Row 0: e^1 against 1; column 0: e^1 against e^20 -> no link 0-0.
    // Column 1 is flat (0 and 0), row 0 gives it 1/(1+e) -> link 0-1.
    check(links.size() == 2 && links[0].source == 0 && links[0].target == 1 && links[1].source == 1 &&
              links[1].target == 0,
          "a pair needs both directions");

    // Dot products of 1e4 overflow exp() unless the maximum is taken off.
    const std::vector<float> big = { 100, 0, 0, 100 };
    links = align(big.data(), { 0, 1 }, big.data(), { 0, 1 }, dim, 1e-3f);
    check(links.size() == 2 && links[0].score == 1.0f, "no overflow");

    check(align(a.data(), { -1, -1 }, b.data(), b_words, dim, 1e-3f).empty(), "nothing but special tokens");
    check(align(a.data(), {}, b.data(), b_words, dim, 1e-3f).empty(), "no tokens");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> broken = { nan, nan };
    check(align(broken.data(), { 0 }, d.data(), { 0, 1 }, dim, 1e-3f).empty(), "NaN never links");

    printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
