// SPDX-License-Identifier: MIT
//
// Every way through a BERT-style encoder has to fill the same graph inputs and
// wrap the text in the model's own special tokens. Tiny random models with
// known vocabularies show both without published weights:
//
//   MPNet  relative position bias; </s> and [UNK] away from BERT's 102 and 100,
//          named as the converters for Ollama and llama.cpp do
//   RoPE   no position table, so the embedding layer needs no positions
//   BPE    byte-level vocabulary, where the blank before a word belongs to it
//
// The mean of the raw token vectors must be the pooled embedding: the two come
// from different paths (run_encoder_raw and encode_tokens).
#include "core/clean_exit.h"
#include "crispembed.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int width = 16, heads = 2, buckets = 32, positions = 40, inner = 24;
const char * const path = "test-encoder-inputs.gguf";
int failures = 0;

void check(bool ok, const std::string & what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

struct options {
    bool rope = false;
    bool bpe = false; // byte-level, "Ġ" before a word
    bool vocabulary = true;
    const char * separator = "tokenizer.ggml.separator_token_id";
    bool names_unknown = false;
    float bias_scale = 4.0f;
    float first_weight = 0.0f; // of the output projection; NaN makes a broken model
};

// Letters only: byte-level BPE cuts between letters and digits.
std::string filler(int i) {
    return { 'w', (char)('a' + i / 26), (char)('a' + i % 26) };
}

void write_model(const options & o) {
    std::vector<std::string> words = { "<s>", "<pad>", "</s>", "red", "green", "blue", "house" };
    while (words.size() < 104) words.push_back(filler((int)words.size()));
    words.push_back("[UNK]");
    std::vector<std::string> merges;
    if (o.bpe) {
        // Each word grows letter by letter from the blank before it.
        const auto piece = [&](const std::string & p) {
            const bool isnew = std::find(words.begin(), words.end(), p) == words.end();
            if (isnew) words.push_back(p);
            return isnew;
        };
        const std::string blank = "\xc4\xa0"; // "Ġ"
        piece(blank);
        for (size_t i = 3; i < 104; ++i) words[i] = blank + words[i];
        for (size_t i = 3; i < 104; ++i) {
            const std::string word = words[i];
            for (size_t n = blank.size(); n < word.size(); ++n) {
                const std::string merge = word.substr(0, n) + " " + word[n];
                if (std::find(merges.begin(), merges.end(), merge) == merges.end()) merges.push_back(merge);
                piece(word.substr(n, 1));
                piece(word.substr(0, n + 1));
            }
        }
    }
    std::vector<const char *> tokens;
    for (const auto & w : words) tokens.push_back(w.c_str());

    ggml_context * ctx = ggml_init({ 1 << 20, nullptr, false });
    gguf_context * g = gguf_init_empty();
    std::mt19937 random(7);
    const auto add = [&](const std::string & name, int64_t ne0, int64_t ne1, float scale, float offset = 0.0f) {
        ggml_tensor * t =
            ne1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        auto * data = static_cast<float *>(t->data);
        // Not std::normal_distribution, whose numbers depend on the library.
        for (int64_t i = 0; i < ggml_nelements(t); ++i)
            data[i] = offset + scale * (float)((double)random() / 4294967295.0 * 2.0 - 1.0);
        gguf_add_tensor(g, t);
        return data;
    };
    gguf_set_val_str(g, "general.architecture", "bert");
    gguf_set_val_u32(g, "bert.vocab_size", (uint32_t)words.size());
    gguf_set_val_u32(g, "bert.embedding_length", width);
    gguf_set_val_u32(g, "bert.block_count", 2);
    gguf_set_val_u32(g, "bert.attention.head_count", heads);
    gguf_set_val_u32(g, "bert.feed_forward_length", inner);
    gguf_set_val_u32(g, "bert.context_length", positions);
    gguf_set_val_f32(g, "bert.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(g, "bert.pooling_type", 1); // mean
    gguf_set_val_u32(g, "bert.position_offset", o.rope ? 0 : 2);
    if (o.rope) gguf_set_val_f32(g, "bert.rope_theta", 10000.0f);
    if (o.vocabulary) {
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
        gguf_set_val_str(g, "tokenizer.ggml.model", o.bpe ? "gpt2" : "bert");
        std::vector<const char *> list;
        for (const auto & m : merges) list.push_back(m.c_str());
        if (o.bpe) gguf_set_arr_str(g, "tokenizer.ggml.merges", list.data(), list.size());
        gguf_set_val_u32(g, "tokenizer.ggml.cls_token_id", 0);
        gguf_set_val_u32(g, o.separator, 2);
        if (o.names_unknown) gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 104);
    }
    add("token_embd.weight", width, (int64_t)words.size(), 1.0f);
    if (!o.rope) {
        add("position_embd.weight", width, positions, 0.3f);
        add("rel_attn_bias.weight", heads, buckets, o.bias_scale);
    }
    add("token_embd_norm.weight", width, 0, 0.1f, 1.0f);
    add("token_embd_norm.bias", width, 0, 0.1f);
    for (int i = 0; i < 2; ++i) {
        const std::string blk = "blk." + std::to_string(i) + ".";
        for (const char * part : { "attn_q", "attn_k", "attn_v", "attn_output" }) {
            float * data = add(blk + part + ".weight", width, width, 0.6f);
            if (o.first_weight != 0.0f && i == 0 && !std::strcmp(part, "attn_output")) data[0] = o.first_weight;
            add(blk + part + ".bias", width, 0, 0.1f);
        }
        add(blk + "ffn_up.weight", width, inner, 0.5f);
        add(blk + "ffn_up.bias", inner, 0, 0.1f);
        add(blk + "ffn_down.weight", inner, width, 0.5f);
        add(blk + "ffn_down.bias", width, 0, 0.1f);
        for (const char * part : { "attn_output_norm", "layer_output_norm" }) {
            add(blk + part + ".weight", width, 0, 0.1f, 1.0f);
            add(blk + part + ".bias", width, 0, 0.1f);
        }
    }
    check(gguf_write_to_file(g, path, false), "write the model");
    gguf_free(g);
    ggml_free(ctx);
}

crispembed_context * open(const options & o) {
    write_model(o);
    crispembed_context * ctx = crispembed_init(path, 2);
    std::remove(path);
    check(ctx != nullptr, "open the model");
    if (!ctx) core_util::clean_exit(1);
    return ctx;
}

std::vector<float> embedding(crispembed_context * ctx, const char * text) {
    int n = 0;
    const float * v = crispembed_encode(ctx, text, &n);
    return v ? std::vector<float>(v, v + n) : std::vector<float>();
}

float distance(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float largest = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!(d <= largest)) largest = d; // also takes NaN, which stays
        if (std::isnan(d)) return std::numeric_limits<float>::infinity();
    }
    return largest;
}

void same_on_both_paths(crispembed_context * ctx, const std::string & label) {
    for (const char * text : { "red", "red green blue", "the red house house blue green red green blue house" }) {
        const auto pooled = embedding(ctx, text);
        // The per-token path has to be right as the first call and after others.
        for (int round = 0; round < 2; ++round) {
            int n = 0, dim = 0;
            const float * rows = crispembed_encode_tokens_raw(ctx, text, &n, &dim);
            check(rows && dim == width, label + "token vectors");
            if (!rows) continue;
            std::vector<float> mean(dim, 0.0f);
            for (int t = 0; t < n; ++t)
                for (int d = 0; d < dim; ++d) mean[d] += rows[t * dim + d];
            float norm = 0.0f;
            for (float x : mean) norm += x * x;
            for (float & x : mean) x /= std::sqrt(norm);
            const float d = distance(mean, pooled);
            check(d < 1e-5f, label + "mean of the token vectors of '" + text + "' is off by " + std::to_string(d));
        }
    }
}

void word_vectors(crispembed_context * ctx, const std::string & label) {
    const char * const words[] = { "red", "house" };
    for (int layer = 0; layer <= 2; ++layer) {
        const int32_t * ids = nullptr;
        int n = 0, dim = 0;
        const float * rows = crispembed_encode_words(ctx, words, 2, layer, &ids, &n, &dim);
        check(rows && n == 2 && ids[1] == 1,
              label + "words on layer " + std::to_string(layer) + ": " + crispembed_word_align_error(ctx));
    }
    check(crispembed_word_align(ctx, words, 2, words, 2, nullptr, nullptr) >= 2, label + "align a text with itself");
}

// Byte-level BPE: a word is cut as it stands in a sentence, after a blank.
void bpe_words(crispembed_context * ctx) {
    const char * const words[] = { "redw", "", "red", " " };
    const int32_t * ids = nullptr;
    int n = 0, dim = 0;
    const float * rows = crispembed_encode_words(ctx, words, 4, 1, &ids, &n, &dim);
    check(rows && n == 3 && ids[0] == 0 && ids[1] == 0 && ids[2] == 2,
          "BPE: \"red\" and \"w\", \"red\", no rows for blanks, got " + std::to_string(n));
    if (!rows || n != 3) return;
    const std::vector<float> got(rows, rows + (size_t)n * dim);
    // Layer 2 is the last one, so the plain call gives the same with its wrap.
    rows = crispembed_encode_words(ctx, words, 4, 2, &ids, &n, &dim);
    check(rows && n == 3, "BPE: last layer");
    if (!rows || n != 3) return;
    const std::vector<float> last(rows, rows + (size_t)n * dim);
    int whole = 0;
    rows = crispembed_encode_tokens_raw(ctx, " redw red", &whole, &dim);
    check(rows && whole == 5, "BPE: a sentence has the same pieces and <s> </s>, got " + std::to_string(whole));
    if (!rows || whole != 5) return;
    const float d = distance(last, std::vector<float>(rows + dim, rows + (size_t)4 * dim));
    check(d < 1e-5f, "BPE: words and sentence differ by " + std::to_string(d));
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// 96 different words against themselves, with room for fewer than 40 at once.
void long_text(crispembed_context * ctx) {
    std::vector<std::string> words;
    for (int i = 8; i < 104; ++i) words.push_back(filler(i));
    std::vector<const char *> list;
    for (const auto & w : words) list.push_back(w.c_str());
    crispembed_word_align_params p = crispembed_word_align_default_params();
    p.layer = 0; // equal words have equal vectors
    const auto diagonal = [&](int n_words, const std::string & label) {
        const crispembed_word_link * links = nullptr;
        const int n = crispembed_word_align(ctx, list.data(), n_words, list.data(), n_words, &p, &links);
        bool same = n >= 0;
        for (int i = 0; i < n; ++i) same = same && links[i].src == i && links[i].tgt == i && links[i].score > 0.999f;
        check(same, label + ": each word is linked to itself, in order");
        return n;
    };
    for (int window : { 0, 1, 8, 1 << 30 }) {
        p.window = window;
        check(diagonal(96, "long text") == 96, "all words of a long text, window " + std::to_string(window));
        check(diagonal(20, "short text") == 20, "all words of a short text, window " + std::to_string(window));
    }
    // Sentences are matched by comparing all, or with the gate off by their links.
    // The full stops are all alike, so only the words between them count.
    std::vector<const char *> sentences = list;
    for (size_t i = 5; i < sentences.size(); i += 6) sentences[i] = ".";
    p.window = 32;
    for (const char * gate : { "0", "1" }) {
        set_env("CRISPEMBED_WORD_ALIGN_SENTENCES", gate);
        const crispembed_word_link * links = nullptr;
        const int n = crispembed_word_align(ctx, sentences.data(), 96, sentences.data(), 96, &p, &links);
        int right = 0, wrong = 0;
        for (int i = 0; i < n; ++i)
            if (links[i].src % 6 != 5 && links[i].tgt % 6 != 5) (links[i].src == links[i].tgt ? right : wrong)++;
        check(right == 80 && wrong == 0, std::string("words of 16 sentences, gate ") + gate + ": " +
                                             std::to_string(right) + " right, " + std::to_string(wrong) + " wrong");
    }
    p.window = 0;
    set_env("CRISPEMBED_WORD_ALIGN_WINDOW", "0");
    const int cut = diagonal(96, "gate off");
    check(cut > 20 && cut < 40, "the gate restores the length limit, got " + std::to_string(cut));
    set_env("CRISPEMBED_WORD_ALIGN_WINDOW", "1");
    p.window = -1;
    check(crispembed_word_align(ctx, list.data(), 2, list.data(), 2, &p, nullptr) == -1, "negative window");
}

} // namespace

int main() {
    // The reference has every key; the others must come to the same tokens.
    options full;
    full.separator = "tokenizer.ggml.sep_token_id";
    full.names_unknown = true;
    crispembed_context * ctx = open(full);
    same_on_both_paths(ctx, "MPNet: ");
    word_vectors(ctx, "MPNet: ");
    const char * const unknown = "red zebra";
    const auto expected = embedding(ctx, "red blue"), expected_unknown = embedding(ctx, unknown);
    crispembed_free(ctx);

    options flat = full;
    flat.bias_scale = 0.0f;
    ctx = open(flat);
    check(distance(embedding(ctx, "red blue"), expected) > 1e-3f, "the position bias changes the result");
    crispembed_free(ctx);

    for (const char * key : { "tokenizer.ggml.separator_token_id", "tokenizer.ggml.seperator_token_id" }) {
        options o;
        o.separator = key;
        ctx = open(o);
        check(distance(embedding(ctx, "red blue"), expected) < 1e-6f, std::string("end token from ") + key);
        check(distance(embedding(ctx, unknown), expected_unknown) < 1e-6f, "unknown token from the vocabulary");
        crispembed_free(ctx);
    }

    options rope = full;
    rope.rope = true;
    ctx = open(rope);
    same_on_both_paths(ctx, "RoPE: ");
    word_vectors(ctx, "RoPE: ");
    long_text(ctx);
    crispembed_free(ctx);

    options bpe = rope;
    bpe.bpe = true;
    ctx = open(bpe);
    word_vectors(ctx, "BPE: ");
    bpe_words(ctx);
    long_text(ctx);
    crispembed_free(ctx);

    // Alignment has to give an error, not hang or crash.
    const char * const words[] = { "red", "house" };
    options broken = rope;
    broken.first_weight = std::numeric_limits<float>::quiet_NaN();
    ctx = open(broken);
    crispembed_word_align_params mwmf = crispembed_word_align_default_params();
    mwmf.matching = CRISPEMBED_WORD_ALIGN_MWMF;
    check(crispembed_word_align(ctx, words, 2, words, 2, &mwmf, nullptr) == -1, "NaN is an error");
    crispembed_free(ctx);

    options bare = rope;
    bare.vocabulary = false;
    ctx = open(bare);
    check(crispembed_word_align(ctx, words, 2, words, 2, nullptr, nullptr) == -1, "no vocabulary is an error");
    crispembed_free(ctx);

    std::printf("encoder inputs: %d failures\n", failures);
    core_util::clean_exit(failures ? 1 : 0);
}
