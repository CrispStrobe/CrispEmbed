// Replays tests/regression/word-align/heads.h: links and scores produced by the
// original awesome-align and SimAlign code on random hidden states. No model.
// Regenerate with tools/dump_word_align_reference.py heads.

#include "word_align.h"
#include "regression/word-align/heads.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace word_align;

static std::vector<link> run(const head_case & c, const head_result & r) {
    const sentence src{ c.src.data(), c.m, k_head_dim, c.src_ids.data() };
    const sentence tgt{ c.tgt.data(), c.n, k_head_dim, c.tgt_ids.data() };
    const std::string name = r.name;
    if (name == "softmax") return awesome(src, tgt, extraction::softmax, 0.001f);
    if (name == "entmax15") return awesome(src, tgt, extraction::entmax15, 0.001f);
    const matching mode = name == "inter"     ? matching::inter
                          : name == "itermax" ? matching::itermax
                          : name == "mwmf"    ? matching::mwmf
                          : name == "fwd"     ? matching::fwd
                                              : matching::rev;
    return simalign(src, tgt, mode, r.words, r.distortion);
}

int main() {
    int failures = 0, checks = 0;
    double worst = 0.0;
    for (const head_case & c : k_head_cases) {
        for (const head_result & r : c.results) {
            const std::vector<link> got = run(c, r);
            bool same = got.size() == r.links.size();
            for (size_t i = 0; same && i < got.size(); i++) {
                const double error = std::fabs((double)got[i].score - r.links[i].score);
                worst = std::fmax(worst, error);
                same = got[i].src == r.links[i].src && got[i].tgt == r.links[i].tgt && error < 2e-6;
            }
            checks++;
            if (!same) {
                failures++;
                printf("FAIL %dx%d %s distortion=%.1f words=%d: %zu links, expected %zu\n", c.m, c.n, r.name,
                       r.distortion, r.words, got.size(), r.links.size());
            }
        }
    }

    // Unusable input yields no links instead of reading through null pointers.
    const float one[k_head_dim] = { 1.0f };
    const int32_t id[1] = { 0 };
    const sentence ok{ one, 1, k_head_dim, id }, none;
    const sentence narrow{ one, 1, 1, id };
    for (const auto & pair : { std::make_pair(ok, none), std::make_pair(none, ok), std::make_pair(ok, narrow) }) {
        checks++;
        if (!awesome(pair.first, pair.second, extraction::softmax, 0.001f).empty() ||
            !simalign(pair.first, pair.second, matching::itermax, false, 0.0f).empty()) {
            failures++;
            printf("FAIL: links from an unusable sentence\n");
        }
    }
    printf("word-align heads: %d/%d checks, max score error %.2e\n", checks - failures, checks, worst);
    return failures ? 1 : 0;
}
