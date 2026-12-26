// Replays tests/regression/word-align/heads.h: links and scores produced by the
// original awesome-align and SimAlign code on random hidden states. No model.
// Regenerate with tools/dump_word_align_reference.py heads.
// Also checks where long texts are divided, which upstream does not do.

#include "core/clean_exit.h"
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

// Two sentences of `len` words each, translated word by word; `noise` adds links
// from the start of one text to the end of the other.
static std::vector<link> two_sentences(int len, int noise) {
    std::vector<link> out;
    for (int i = 0; i < 2 * len; i++) out.push_back({ i, i, 1.0f });
    for (int i = 0; i < noise; i++) out.push_back({ i, 2 * len - 1 - i, 1.0f });
    return out;
}

static std::vector<char> ends_at(int n, std::vector<int> words) {
    std::vector<char> out(n, 0);
    for (int w : words) out[w] = 1;
    return out;
}

static std::string show(const std::vector<cut> & cuts) {
    std::string out;
    for (const cut & c : cuts) out += std::to_string(c.src) + "/" + std::to_string(c.tgt) + " ";
    return out;
}

// Texts whose tokens are given as one letter each: equal letters have equal
// vectors, all others are orthogonal.
struct lettered {
    static constexpr int dim = 128;
    std::vector<float> hidden;
    std::vector<int> at = { 0 };
    explicit lettered(const std::vector<std::string> & text) {
        for (const std::string & one : text) {
            for (char c : one) {
                hidden.resize(hidden.size() + dim, 0.0f);
                hidden[hidden.size() - dim + (unsigned char)c] = 2.0f; // the length must not matter
            }
            at.push_back((int)(hidden.size() / dim));
        }
    }
    sentence view() const { return { hidden.data(), at.back(), dim, nullptr }; }
};

static std::string match(const std::vector<std::string> & src, const std::vector<std::string> & tgt,
                         int longest = 2048) {
    const lettered a(src), b(tgt);
    std::string out;
    for (const block & k : match_sentences(a.view(), a.at, b.view(), b.at, longest))
        out += std::to_string(k.from.src) + "-" + std::to_string(k.to.src) + "/" + std::to_string(k.from.tgt) + "-" +
               std::to_string(k.to.tgt) + " ";
    return out;
}

static std::string path(const std::vector<std::string> & src, const std::vector<std::string> & tgt,
                        int longest = 2048) {
    const lettered a(src), b(tgt);
    return show(match_pieces(a.view(), a.at, b.view(), b.at, longest));
}

static int check_division(int & checks) {
    int failures = 0;
    const auto same = [&](const std::string & got, const std::string & want, const char * what) {
        checks++;
        if (got == want) return;
        failures++;
        printf("FAIL %s: %s, expected %s\n", what, got.c_str(), want.c_str());
    };
    const char * const words[] = {
        "One",          ".",   "Two!", "\"",    "\"", "three",        "\xe3\x80\x82",
        "\xe3\x80\x8d", "3.5", "",     nullptr, ")",  "\xe0\xa5\xa4", "Hm\xe2\x80\xa6\xe2\x80\x9d"
    };
    std::string got;
    for (char e : sentence_ends(words, 14)) got += e ? '1' : '0';
    same(got, "01111011000011", "sentence ends");

    const std::vector<char> both = ends_at(20, { 9, 19 });
    same(show(sentence_cuts(two_sentences(10, 0), both, both)), "10/10 20/20 ", "two sentences");
    same(show(sentence_cuts(two_sentences(10, 3), both, both)), "20/20 ", "links that contradict the first end");
    same(show(sentence_cuts({}, both, both)), "", "no links");
    same(show(sentence_cuts(two_sentences(10, 0), ends_at(20, {}), both)), "", "no end in the source");
    // "Dr." in the source only, then a sentence that only the source has.
    std::vector<link> gap;
    for (int i = 0; i < 10; i++) gap.push_back({ i, i, 1.0f });
    for (int i = 20; i < 30; i++) gap.push_back({ i, i - 10, 1.0f });
    same(show(sentence_cuts(gap, ends_at(30, { 5, 9, 19, 29 }), both)), "10/10 30/20 ",
         "a sentence without counterpart");

    // The edge of an unfinished window is left to the next one.
    same(show({ any_cut(two_sentences(15, 0), 30, 30, 50, 50) }), "20/20 ", "no sentence ends");
    same(show({ any_cut(two_sentences(15, 0), 30, 30, 0, 50) }), "20/20 ", "one text ends here");
    same(show({ any_cut({}, 30, 30, 30, 90) }), "15/30 ", "in proportion, long target");
    same(show({ any_cut({}, 30, 30, 90, 30) }), "30/15 ", "in proportion, long source");
    same(show({ any_cut({}, 1, 30, 5000, 0) }), "1/1 ", "always goes on");

    same(match({ "abcd", "efgh", "ijkl" }, { "badc", "fehg", "lkji" }), "0-1/0-1 1-2/1-2 2-3/2-3 ", "same sentences");
    same(match({ "abcd", "efghijkl", "mnop" }, { "abcd", "efgh", "ijkl", "mnop" }), "0-1/0-1 1-2/1-3 2-3/3-4 ",
         "one sentence translated as two");
    same(match({ "abcd", "efgh", "ijkl", "mnop" }, { "abcd", "ijkl", "mnop" }), "0-1/0-1 2-3/1-2 3-4/2-3 ",
         "a sentence that was not translated");
    same(match({ "abcd", "mnop" }, { "abcd", "qrstuvwx", "mnop" }), "0-1/0-1 1-2/2-3 ", "an added sentence");
    same(match({ "abcd", "", "mnop" }, { "abcd", "mnop" }), "0-1/0-1 2-3/1-2 ", "a sentence without tokens");
    same(match({ "abcd" }, {}), "", "no target");
    same(match({ "abcd" }, { "" }), "", "empty-token target sentence");
    const std::vector<std::string> many = { "abcd", "efgh", "ijkl", "mnop", "qrst", "uvwx", "ABCD", "EFGH" };
    const std::string pairs = match(many, many);
    same(pairs, "0-1/0-1 1-2/1-2 2-3/2-3 3-4/3-4 4-5/4-5 5-6/5-6 6-7/6-7 7-8/7-8 ", "many sentences");
    same(match(many, many, 16), pairs, "in stretches of four sentences");
    same(match(many, many, 1), pairs, "sentences longer than a stretch");
    same(match({ "abcd", "efgh", "ijkl" }, { "abcd", "....", ",,,,", "::::", ";;;;", "efgh", "ijkl" }, 16), "0-1/0-1 ",
         "partners behind the next stretch");

    same(path({ "abcd", "efgh", "ijkl" }, { "abcd", "efgh", "ijkl" }), "0/0 1/1 2/2 ", "pieces one to one");
    same(path({ "abcd", "efgh", "ijkl" }, { "abcd", "qrst", "uvwx", "efgh", "ijkl" }), "0/0 1/3 2/4 ",
         "added pieces are passed over");
    same(path({ "abcd", "qrst", "uvwx", "efgh" }, { "abcd", "efgh" }), "0/0 3/1 ", "pieces that were not translated");
    same(path({ "abcdefgh", "ijkl" }, { "abcd", "efgh", "ijkl" }), "0/0 0/1 1/2 ", "one piece translated as two");
    same(path({ "abcd", "", "mnop" }, { "abcd", "mnop" }), "0/0 2/1 ", "a piece without tokens");
    same(path({ "abcd" }, {}), "", "no target pieces");
    const std::string steps = path(many, many);
    same(steps, "0/0 1/1 2/2 3/3 4/4 5/5 6/6 7/7 ", "many pieces");
    same(path(many, many, 16), steps, "pieces in stretches of four");
    same(path(many, many, 1), "", "stretches of one piece have nothing to compare");
    return failures;
}

static int crispembed_test_main() {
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
    failures += check_division(checks);
    printf("word-align heads: %d/%d checks, max score error %.2e\n", checks - failures, checks, worst);
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
