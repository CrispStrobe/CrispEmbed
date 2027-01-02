// SimAlign reference comparison for open-greek/dragoman, see docs/word-alignment.md.
#include "core/clean_exit.h"
#include "crispembed.h"
#include "crispembed_diff.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static bool exact(const crispembed_diff::Ref & ref, const string & key, const int32_t * values, int n) {
    auto expected = ref.get_f32(key);
    if (!values || !expected.first || expected.second != size_t(n) ||
        !equal(values, values + n, expected.first)) {
        fprintf(stderr, "%s mismatch\n", key.c_str());
        return false;
    }
    return true;
}

static int crispembed_test_main(int argc, char ** argv) {
    bool quantized = argc == 4 && string(argv[3]) == "--quantized";
    if (argc != 3 && !quantized) {
        fprintf(stderr, "usage: %s model.gguf refs.gguf [--quantized]\n", argv[0]);
        return 2;
    }
    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) return 2;
    int count = atoi(ref.meta("count").c_str());
    unique_ptr<crispembed_context, decltype(&crispembed_free)> ctx(crispembed_init(argv[1], 2), crispembed_free);
    if (!ctx || count <= 0) return 2;
    auto params = crispembed_word_align_default_params();
    // Exercise the file defaults, including the matching policy stored by the converter.
    bool pass = true;
    for (int i = 0; i < count; ++i) {
        vector<string> words[2];
        vector<const char *> ptrs[2];
        for (int side : {0, 1}) {
            string key = to_string(i) + (side ? ".tgt" : ".src");
            string sentence = ref.meta(key);
            istringstream stream(sentence);
            for (string word; stream >> word;) words[side].push_back(word);
            for (auto & word : words[side]) ptrs[side].push_back(word.c_str());
            int n = 0, dim = 0;
            if (!crispembed_encode_tokens_raw(ctx.get(), sentence.c_str(), &n, &dim) ||
                !exact(ref, key + ".ids", crispembed_last_token_ids(ctx.get()), n)) return 1;
            for (int layer = 0; layer <= 8; ++layer) {
                const int32_t * map = nullptr;
                const auto & p = ptrs[side];
                const float * data = crispembed_encode_words(ctx.get(), p.data(), int(p.size()), layer, &map, &n, &dim);
                if (!data || dim != 768 || !exact(ref, key + ".words", map, n)) return 1;
                string stage = key + ".layer." + to_string(layer);
                auto r = ref.compare(stage, data, size_t(n) * dim, dim);
                printf("%s cos_min=%.8f global=%.8f norm=%.7f max_abs=%.8f mean_abs=%.8f\n",
                       stage.c_str(), r.cos_min, r.cos_global, r.mine_norm / r.ref_norm, r.max_abs, r.mean_abs);
                if (!r.found || !isfinite(r.cos_global) || !(r.ref_norm > 0) ||
                    (!quantized && (r.cos_min < .99999f || r.max_abs > .001f))) pass = false;
            }
        }
        const crispembed_word_link * links = nullptr;
        int n = crispembed_word_align(ctx.get(), ptrs[0].data(), int(ptrs[0].size()), ptrs[1].data(),
                                     int(ptrs[1].size()), &params, &links);
        auto expected = ref.get_f32(to_string(i) + ".links");
        if (n < 0 || !links || !expected.first || expected.second == 0 || expected.second % 2) return 1;
        vector<bool> seen(expected.second / 2);
        int matched = 0;
        for (int j = 0; j < n; ++j) {
            for (size_t k = 0; k < expected.second; k += 2) {
                if (!seen[k / 2] && links[j].src == expected.first[k] && links[j].tgt == expected.first[k+1]) {
                    seen[k / 2] = true;
                    ++matched;
                    break;
                }
            }
        }
        printf("%d links: matched=%d actual=%d expected=%zu\n", i, matched, n, expected.second / 2);
        if (matched != n || size_t(n) != expected.second / 2) pass = false;
    }
    return pass ? 0 : 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
