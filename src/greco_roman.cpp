// Research-only MiniCPM5 Greco-Roman worker. Isolate llama.cpp b13729 from CrispEmbed's ggml.
#include "crispembed_diff.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

namespace {
template <auto release, class T> auto own(T * value) {
    if (!value) throw runtime_error("initialization failed");
    return unique_ptr<T, decltype(release)>(value, release);
}

string prompt(const string & src, const string & tgt, const string & passage) {
    if (src == tgt || passage.empty() || passage.size() > 32768 || passage.find("<|") != string::npos)
        throw runtime_error("expected a nonempty passage and two distinct languages");
    string from = src == "grc" ? "Ancient Greek" : src == "la" ? "Classical Latin" : src == "en" ? "English" : "";
    string to = tgt == "en" ? "natural scholarly English" :
                tgt == "grc" ? "Ancient Greek (polytonic UTF-8)" :
                tgt == "la" ? "Classical Roman Latin (Ciceronian/early imperial register, non verbum pro verbo)" : "";
    if (from.empty() || to.empty()) throw runtime_error("supported languages: grc, la, en");
    string direct = src != "en" && tgt != "en" ? " directly" : "";
    return "<s><|im_start|>user\nTranslate the following " + from + " passage" + direct + " into " + to +
           ". Output only the translation.\n\n" + passage + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

constexpr int layers[] = {0, 1, 21, 41};
constexpr int dim = 2048, vocab_size = 130560;

bool compare(const crispembed_diff::Ref & ref, llama_context * ctx, int n) {
    bool pass = true;
    auto check = [&](const string & key, const float * data, int rows, int cols) {
        if (!data) throw runtime_error("missing " + key);
        auto r = ref.compare(key, data, size_t(rows) * cols, cols);
        float ratio = r.mine_norm / r.ref_norm;
        printf("%s min=%.8f global=%.8f norm=%.7f max_abs=%.8f mean_abs=%.8f\n",
               key.c_str(), r.cos_min, r.cos_global, ratio, r.max_abs, r.mean_abs);
        if (!r.found || !(r.cos_min >= .999f && r.cos_global >= .999f && abs(ratio - 1) < .01f)) pass = false;
    };
    for (int layer : layers)
        check("layer." + to_string(layer), llama_get_embeddings_layer_inp(ctx, layer), n, dim);
    check("norm", llama_get_embeddings_ith(ctx, -1), 1, dim);
    const float * logits = llama_get_logits_ith(ctx, -1);
    check("logits", logits, 1, vocab_size);
    auto expected = ref.get_f32("logits");
    if (!expected.first || expected.second != vocab_size) return false;
    auto next = [](const float * p) { return int(max_element(p, p + vocab_size) - p); };
    printf("first token=%d expected=%d\n", next(logits), next(expected.first));
    return pass && next(logits) == next(expected.first);
}
} // namespace

int main(int argc, char ** argv) {
    try {
        bool diff = argc == 4 && string(argv[2]) == "--diff";
        if (!diff && argc != 5)
            throw runtime_error("usage: greco-roman model.gguf {src tgt passage | --diff refs.gguf}");
        crispembed_diff::Ref ref;
        if (diff && !ref.load(argv[3])) return 2;
        string text = diff ? prompt("grc", "en", ref.meta("passage")) : prompt(argv[2], argv[3], argv[4]);
        if (diff && ref.meta("prompt") != text) throw runtime_error("prompt mismatch");
        fprintf(stderr, "Research checkpoint. Translations require expert review.\n");
        ggml_backend_load_all();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto model = own<llama_model_free>(llama_model_load_from_file(argv[1], mp));
        auto * vocab = llama_model_get_vocab(model.get());
        if (llama_vocab_n_tokens(vocab) != vocab_size || llama_model_n_layer(model.get()) != 42 ||
            llama_model_n_embd(model.get()) != dim || llama_model_n_head(model.get()) != 16 ||
            llama_model_n_head_kv(model.get()) != 2) throw runtime_error("invalid MiniCPM5 profile");
        vector<llama_token> ids(1024);
        int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, true);
        if (n <= 0) throw runtime_error("prompt exceeds 1024 tokens or failed tokenization");
        if (diff) {
            auto expect = ref.get_f32("ids");
            if (!expect.first || expect.second != size_t(n) || !equal(ids.begin(), ids.begin() + n, expect.first))
                throw runtime_error("token mismatch");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 1536;
        cp.n_batch = cp.n_ubatch = 1024;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.embeddings = diff;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        auto ctx = own<llama_free>(llama_init_from_model(model.get(), cp));
        if (diff) for (int layer : layers) llama_set_embeddings_layer_inp(ctx.get(), layer, true);
        auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(ctx.get()));
        llama_pos pos = 0;
        auto add = [&](llama_token id, bool last) {
            int row = llama_batch_ext_add_token(batch.get(), 0, id);
            if (row < 0 || !llama_batch_ext_set_pos(batch.get(), row, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), row, last) ||
                (diff && !llama_batch_ext_set_output_embd(batch.get(), row, last))) throw runtime_error("invalid batch");
            ++pos;
        };
        for (int i = 0; i < n; ++i) add(ids[i], i + 1 == n);
        string output;
        for (int step = 0; step < 512; ++step) {
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) throw runtime_error("decode failed");
            if (diff) return compare(ref, ctx.get(), n) ? 0 : 1;
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) throw runtime_error("missing logits");
            llama_token id = llama_token(max_element(logits, logits + vocab_size) - logits);
            if (id == 1 || id == 130073 || llama_vocab_is_eog(vocab, id)) {
                if (output.empty()) throw runtime_error("empty response");
                cout << output << '\n';
                return 0;
            }
            char piece[4096];
            int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
            if (len <= 0) throw runtime_error("invalid token");
            output.append(piece, len);
            llama_batch_ext_clear(batch.get());
            add(id, true);
        }
        throw runtime_error("truncated after 512 tokens");
    } catch (const exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
