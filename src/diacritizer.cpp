// diacritizer.cpp — character tagger for vowel points and accents.
//
// embedding -> bidirectional LSTM or GRU layers -> [residual, norm]
//   -> [pre-norm attention blocks] -> [dense] -> [up, GELU, down] -> [norm] -> heads
//
// Everything is one ggml graph. ggml has no recurrent operator, so the scan
// over time is a custom operator. The products with the layer input need no
// scan: they are ordinary matrix products before it, and may be quantized.

#include "diacritizer.h"

#include "core/env_gate.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/greek_accents.h"
#include "core/nfc.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t max_layers = 64;
constexpr uint32_t max_window = 1u << 16;
constexpr size_t max_batch = 16;
constexpr float norm_epsilon = 1e-5f;

[[noreturn]] void fail(const std::string & message) {
    throw std::runtime_error(message);
}

struct direction_weights {
    ggml_tensor * wx = nullptr; // [input, gates * hidden]
    ggml_tensor * wh = nullptr; // [gates * hidden, hidden]: a row for each hidden unit
    ggml_tensor * bx = nullptr;
    ggml_tensor * bh = nullptr; // GRU only, where the reset gate comes after it
};

struct linear_weights {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct attention_weights {
    linear_weights norm1, norm2, qkv, out, up, down;
    ggml_tensor * scale1 = nullptr;
    ggml_tensor * scale2 = nullptr;
};

struct head {
    std::vector<std::vector<uint32_t>> labels; // marks of each label
    std::unordered_set<uint32_t> letters;
    std::unordered_set<uint32_t> own_marks; // marks that no other head can give
    linear_weights out;
    size_t offset = 0; // of its first score in a row
};

struct metadata_closer {
    void operator()(gguf_context * p) const { core_gguf::free_metadata(p); }
};
struct context_closer {
    void operator()(ggml_context * p) const { ggml_free(p); }
};
struct allocator_closer {
    void operator()(ggml_gallocr * p) const { ggml_gallocr_free(p); }
};
struct backend_closer {
    void operator()(ggml_backend * p) const { ggml_backend_free(p); }
};

// Within 2e-7 of the exact value, relative. Without a call or a branch, so that
// compilers compute several at a time.
inline float exponential(float x) {
    x = x < -87.0f ? -87.0f : x;
    x = x > 87.0f ? 87.0f : x;
    const float shifted = x * 1.44269504f + 12582912.0f; // The nearest whole number is in its lowest bits.
    const float n = shifted - 12582912.0f;
    const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    uint32_t bits;
    std::memcpy(&bits, &shifted, sizeof(bits));
    bits = (bits << 23) + 0x3f800000u;
    float power;
    std::memcpy(&power, &bits, sizeof(power));
    return p * power;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + exponential(-x));
}

inline float hyperbolic_tangent(float x) {
    return 2.0f * sigmoid(2.0f * x) - 1.0f;
}

// x times the normal distribution function. The error function is the Chebyshev
// fit from Numerical Recipes, right to 1.2e-7.
inline float gelu(float x) {
    const float z = std::fabs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.5f * z);
    float p = 0.17087277f;
    p = p * t - 0.82215223f;
    p = p * t + 1.48851587f;
    p = p * t - 1.13520398f;
    p = p * t + 0.27886807f;
    p = p * t - 0.18628806f;
    p = p * t + 0.09678418f;
    p = p * t + 0.37409196f;
    p = p * t + 1.00002368f;
    p = p * t - 1.26551223f;
    const float tail = 0.5f * t * exponential(p - z * z);
    return x * (x < 0.0f ? tail : 1.0f - tail);
}

void apply_gelu(ggml_tensor * dst, const ggml_tensor * x, int ith, int nth, void *) {
    const int64_t n = ggml_nelements(dst), from = n * ith / nth, to = n * (ith + 1) / nth;
    const auto * in = static_cast<const float *>(x->data);
    auto * out = static_cast<float *>(dst->data);
    for (int64_t i = from; i < to; ++i) out[i] = gelu(in[i]);
}

constexpr int64_t block = 8;

// Adds up `block` rows of m, weighted with v. The loop needs no reassociation
// over i, so compilers vectorise it without -ffast-math.
void add_block(float * out, const float * m, const float * v, int64_t width) {
    const float *m0 = m, *m1 = m0 + width, *m2 = m1 + width, *m3 = m2 + width;
    const float *m4 = m3 + width, *m5 = m4 + width, *m6 = m5 + width, *m7 = m6 + width;
    const float v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3], v4 = v[4], v5 = v[5], v6 = v[6], v7 = v[7];
    for (int64_t i = 0; i < width; ++i)
        out[i] +=
            (v0 * m0[i] + v1 * m1[i] + v2 * m2[i] + v3 * m3[i]) + (v4 * m4[i] + v5 * m5[i] + v6 * m6[i] + v7 * m7[i]);
}

void add_row(float * out, const float * m, float v, int64_t width) {
    for (int64_t i = 0; i < width; ++i) out[i] += v * m[i];
}

void lstm_step(const float * gates, float * cell, float * out, int64_t hidden) {
    const float *gi = gates, *gf = gi + hidden, *gc = gf + hidden, *go = gc + hidden;
    for (int64_t i = 0; i < hidden; ++i) {
        cell[i] = sigmoid(gf[i]) * cell[i] + sigmoid(gi[i]) * hyperbolic_tangent(gc[i]);
        out[i] = sigmoid(go[i]) * hyperbolic_tangent(cell[i]);
    }
}

// in holds the part from the layer input, gates the part from the last state.
void gru_step(const float * in, const float * gates, const float * last, float * out, int64_t hidden) {
    const float *gr = gates, *gz = gr + hidden, *gn = gz + hidden;
    for (int64_t i = 0; i < hidden; ++i) {
        const float r = sigmoid(in[i] + gr[i]);
        const float z = sigmoid(in[hidden + i] + gz[i]);
        const float n = hyperbolic_tangent(in[2 * hidden + i] + r * gn[i]);
        out[i] = (1.0f - z) * n + z * last[i];
    }
}

// Both directions of one layer.
// src: for each direction the product with the input and its bias
//      [gates * hidden, time, batch], then for each wh, then for the GRU bh.
// dst: [hidden, time, batch, 2]
void scan(ggml_tensor * dst, int ith, int nth, void *) {
    const int64_t hidden = dst->ne[0], time = dst->ne[1], batch = dst->ne[2], width = dst->src[0]->ne[0];
    for (int direction = 0; direction < 2; ++direction) {
        // A thread takes some sequences of one direction, or of both if it is alone.
        if (nth > 1 && ith % 2 != direction) continue;
        const int64_t share = nth > 1 ? ith / 2 : 0, shares = nth > 1 ? (nth + 1 - direction) / 2 : 1;
        const int64_t first = batch * share / shares, count = batch * (share + 1) / shares - first;
        if (count == 0) continue;
        const ggml_tensor * x = dst->src[direction];
        const auto * wh = static_cast<const float *>(dst->src[2 + direction]->data);
        const auto * bh = dst->src[4 + direction] ? static_cast<const float *>(dst->src[4 + direction]->data) : nullptr;
        std::vector<float> gates(count * width), cells(count * hidden, 0.0f), start(hidden, 0.0f);
        std::vector<const float *> last(count, start.data());
        for (int64_t step = 0; step < time; ++step) {
            const int64_t t = direction ? time - 1 - step : step;
            const auto input = [&](int64_t k) {
                return reinterpret_cast<const float *>(static_cast<const char *>(x->data) + (first + k) * x->nb[2] +
                                                       t * x->nb[1]);
            };
            for (int64_t k = 0; k < count; ++k) std::copy_n(bh ? bh : input(k), width, gates.data() + k * width);
            // All sequences use a block of weights while it is in the cache.
            int64_t row = 0;
            for (; row + block <= hidden; row += block)
                for (int64_t k = 0; k < count; ++k)
                    add_block(gates.data() + k * width, wh + row * width, last[k] + row, width);
            for (; row < hidden; ++row)
                for (int64_t k = 0; k < count; ++k)
                    add_row(gates.data() + k * width, wh + row * width, last[k][row], width);
            for (int64_t k = 0; k < count; ++k) {
                auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + direction * dst->nb[3] +
                                                       (first + k) * dst->nb[2] + t * dst->nb[1]);
                if (bh)
                    gru_step(input(k), gates.data() + k * width, last[k], out, hidden);
                else
                    lstm_step(gates.data() + k * width, cells.data() + k * hidden, out, hidden);
                last[k] = out;
            }
        }
    }
}

struct code_point {
    uint32_t value;
    uint32_t offset;
    uint32_t length;
};

// Strict: no overlong forms, surrogates or values past U+10FFFF.
bool decode_utf8(const char * text, size_t size, std::vector<code_point> & out) {
    for (size_t i = 0; i < size;) {
        const auto c = static_cast<unsigned char>(text[i]);
        const size_t n = c < 0x80                ? 1
                         : c >= 0xC2 && c < 0xE0 ? 2
                         : (c & 0xF0) == 0xE0    ? 3
                         : c >= 0xF0 && c < 0xF5 ? 4
                                                 : 0;
        if (n == 0 || n > size - i) return false;
        uint32_t cp = n == 1 ? c : c & (0x7Fu >> n);
        for (size_t k = 1; k < n; ++k) {
            const auto d = static_cast<unsigned char>(text[i + k]);
            if ((d & 0xC0) != 0x80) return false;
            cp = cp << 6 | (d & 0x3F);
        }
        if ((n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) || cp > 0x10FFFF || (cp >= 0xD800 && cp < 0xE000))
            return false;
        out.push_back({ cp, static_cast<uint32_t>(i), static_cast<uint32_t>(n) });
        i += n;
    }
    return true;
}

std::vector<uint32_t> code_points(const std::string & s) {
    std::vector<code_point> parts;
    if (!decode_utf8(s.data(), s.size(), parts)) fail("a label is not valid UTF-8");
    std::vector<uint32_t> out;
    for (const auto & p : parts) out.push_back(p.value);
    return out;
}

bool contains(const std::vector<uint32_t> & marks, uint32_t mark) {
    return std::find(marks.begin(), marks.end(), mark) != marks.end();
}

// One character as the model sees it. It covers the code points [first, last)
// of the input: a letter with everything after it that the model does not see.
struct token {
    int32_t id;
    uint32_t letter; // composed, if the input was not
    uint32_t first, last;
    bool sentence_end;
};

// What the model says about a character.
struct reading {
    std::vector<uint32_t> added; // marks
    float probability = 1.0f;
    bool letter = false;   // that has a label and may change
    bool no_tone = false;  // Greek: another letter of the word has the accent
    bool to_grave = false; // Greek: an acute is a grave here
};

} // namespace

struct crispembed_diacritizer {
    std::unique_ptr<ggml_backend, backend_closer> backend;
    core_gguf::WeightLoad weights;
    std::unique_ptr<ggml_gallocr, allocator_closer> allocator;

    std::string language;
    bool gru = false, sum = false, residual = false;
    uint32_t window = 0, overlap = 0, attention_heads = 0;
    int32_t unknown_id = 0;
    int64_t vocabulary = 0, hidden = 0;
    std::unordered_map<uint32_t, int32_t> ids;
    std::unordered_set<uint32_t> skip, spaces, known_marks;
    std::vector<head> heads;
    size_t labels = 0;

    ggml_tensor * embedding = nullptr;
    std::vector<std::pair<direction_weights, direction_weights>> layers;
    linear_weights norm, dense, up, down, head_norm;
    std::vector<attention_weights> attention;

    ~crispembed_diacritizer() {
        allocator.reset();
        core_gguf::free_weights(weights);
    }

    void open(const char * path, int threads);
    void read_metadata(const char * path, uint32_t & rnn_layers, uint32_t & attention_layers);
    ggml_tensor * tensor(const std::string & name, int64_t ne0, int64_t ne1 = 1, bool matrix = false);
    linear_weights linear(const std::string & name, int64_t in, int64_t out);
    linear_weights layer_norm(const std::string & name, int64_t width);
    ggml_tensor * graph(ggml_context * ctx, ggml_tensor * input) const;
    void run(const int32_t * input, size_t time, size_t batch, float * scores);
    std::vector<float> score(const std::vector<token> & tokens);
    uint32_t read_as(uint32_t mark) const;
    bool has_label(uint32_t letter) const;
    std::vector<std::pair<size_t, size_t>> words(const std::vector<token> & tokens, bool greek) const;
    std::vector<token> tokenise(const std::vector<code_point> & text) const;
    void restore(const char * text, const std::vector<code_point> & input, size_t length, uint32_t flags,
                 crispembed_diacritizer_result & result);
};

void crispembed_diacritizer::read_metadata(const char * path, uint32_t & rnn_layers, uint32_t & attention_layers) {
    std::unique_ptr<gguf_context, metadata_closer> file(core_gguf::open_metadata(path));
    auto * meta = file.get();
    if (!meta) fail("cannot read the model file");
    const auto key = [](const std::string & name) { return "diacritizer." + name; };
    const auto number = [&](const char * name, uint32_t fallback) {
        return core_gguf::kv_u32(meta, key(name).c_str(), fallback);
    };
    if (core_gguf::kv_str(meta, "general.architecture", "") != "diacritizer") fail("not a diacritizer model");
    if (number("version", 0) != 1) fail("unsupported version of the model format");
    language = core_gguf::kv_str(meta, key("language").c_str(), "");

    const std::string kind = core_gguf::kv_str(meta, key("rnn.kind").c_str(), "");
    const std::string merge = core_gguf::kv_str(meta, key("rnn.merge").c_str(), "");
    if (kind != "lstm" && kind != "gru") fail("unknown kind of recurrent layer");
    if (merge != "sum" && merge != "concat") fail("unknown way to merge the directions");
    gru = kind == "gru";
    sum = merge == "sum";
    residual = core_gguf::kv_bool(meta, key("residual").c_str(), false);
    rnn_layers = number("rnn.layers", 0);
    attention_layers = number("attention_layers", 0);
    attention_heads = number("attention_heads", 0);
    window = number("window", 0);
    overlap = number("overlap", 0);
    unknown_id = static_cast<int32_t>(number("unknown_id", 0));
    if (unknown_id < 0) fail("invalid number of the unknown character");
    if (rnn_layers == 0 || rnn_layers > max_layers || attention_layers > max_layers) fail("invalid number of layers");
    if (window == 0 || window > max_window || overlap >= window) fail("invalid window");

    const auto list = [&](const std::string & name) { return core_gguf::kv_i32_array(meta, key(name).c_str()); };
    const auto characters = list("char.codepoints"), numbers = list("char.ids");
    if (characters.empty() || characters.size() != numbers.size()) fail("invalid vocabulary");
    for (size_t i = 0; i < characters.size(); ++i) ids[static_cast<uint32_t>(characters[i])] = numbers[i];
    for (int c : list("char.skip")) skip.insert(static_cast<uint32_t>(c));
    for (int c : list("char.spaces")) spaces.insert(static_cast<uint32_t>(c));

    std::unordered_map<uint32_t, int> users; // heads that can give a mark
    for (const auto & name : core_gguf::kv_str_array(meta, key("heads").c_str())) {
        head h;
        for (const auto & label : core_gguf::kv_str_array(meta, key("head." + name + ".labels").c_str()))
            h.labels.push_back(code_points(label));
        for (int c : list("head." + name + ".letters")) h.letters.insert(static_cast<uint32_t>(c));
        if (h.labels.empty() || h.letters.empty()) fail("head " + name + " has no labels or letters");
        for (const auto & label : h.labels) h.own_marks.insert(label.begin(), label.end());
        for (uint32_t mark : h.own_marks) {
            if (!skip.count(mark)) fail("the model would see a mark that it is to add");
            ++users[mark];
        }
        h.offset = labels;
        labels += h.labels.size();
        heads.push_back(std::move(h));
    }
    if (heads.empty()) fail("the model has no heads");
    for (const auto & user : users) {
        known_marks.insert(user.first);
        if (user.second > 1)
            for (auto & h : heads) h.own_marks.erase(user.first);
    }
}

ggml_tensor * crispembed_diacritizer::tensor(const std::string & name, int64_t ne0, int64_t ne1, bool matrix) {
    ggml_tensor * t = core_gguf::try_get(weights.tensors, name.c_str());
    if (!t) fail("tensor " + name + " is missing");
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1)
        fail("tensor " + name + " has a wrong shape");
    if (!matrix && t->type != GGML_TYPE_F32) fail("tensor " + name + " must have 32 bits");
    if (matrix && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_Q8_0)
        fail("tensor " + name + " must be f32, f16 or q8_0");
    return t;
}

linear_weights crispembed_diacritizer::linear(const std::string & name, int64_t in, int64_t out) {
    return { tensor(name + ".weight", in, out, true), tensor(name + ".bias", out) };
}

linear_weights crispembed_diacritizer::layer_norm(const std::string & name, int64_t width) {
    return { tensor(name + ".weight", width), tensor(name + ".bias", width) };
}

void crispembed_diacritizer::open(const char * path, int threads) {
    uint32_t rnn_layers = 0, attention_layers = 0;
    read_metadata(path, rnn_layers, attention_layers);

    backend.reset(core_cpu_backend::init());
    if (!backend) fail("no CPU backend");
    core_cpu_backend::set_n_threads(backend.get(), std::max(1, threads));
    if (!core_gguf::load_weights(path, backend.get(), "diacritizer", weights)) fail("cannot load the weights");
    allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));

    embedding = core_gguf::try_get(weights.tensors, "embed.weight");
    ggml_tensor * first = core_gguf::try_get(weights.tensors, "rnn.0.fwd.wh");
    if (!embedding || !first) fail("tensors are missing");
    vocabulary = embedding->ne[1];
    hidden = first->ne[1];
    tensor("embed.weight", embedding->ne[0], vocabulary);
    for (const auto & entry : ids)
        if (entry.second < 0 || entry.second >= vocabulary) fail("the vocabulary is larger than the embedding");
    if (unknown_id >= vocabulary) fail("the vocabulary is larger than the embedding");

    const int64_t gates = (gru ? 3 : 4) * hidden, merged = sum ? hidden : 2 * hidden;
    int64_t width = embedding->ne[0];
    for (uint32_t i = 0; i < rnn_layers; ++i) {
        const auto direction = [&](const char * name) {
            const std::string prefix = "rnn." + std::to_string(i) + "." + name;
            return direction_weights{ tensor(prefix + ".wx", width, gates, true), tensor(prefix + ".wh", gates, hidden),
                                      tensor(prefix + ".bx", gates), gru ? tensor(prefix + ".bh", gates) : nullptr };
        };
        layers.emplace_back(direction("fwd"), direction("bwd"));
        width = merged;
    }
    if (residual && width != embedding->ne[0]) fail("the residual connection does not fit");
    if (core_gguf::try_get(weights.tensors, "norm.weight")) norm = layer_norm("norm", width);
    if (attention_layers && (attention_heads == 0 || width % attention_heads))
        fail("invalid number of attention heads");
    for (uint32_t i = 0; i < attention_layers; ++i) {
        const std::string prefix = "attn." + std::to_string(i) + ".";
        ggml_tensor * up = core_gguf::try_get(weights.tensors, (prefix + "up.weight").c_str());
        if (!up) fail("tensors are missing");
        attention_weights a;
        a.norm1 = layer_norm(prefix + "norm1", width);
        a.norm2 = layer_norm(prefix + "norm2", width);
        a.qkv = linear(prefix + "qkv", width, 3 * width);
        a.out = linear(prefix + "out", width, width);
        a.up = linear(prefix + "up", width, up->ne[1]);
        a.down = linear(prefix + "down", up->ne[1], width);
        a.scale1 = tensor(prefix + "scale1", width);
        a.scale2 = tensor(prefix + "scale2", width);
        attention.push_back(a);
    }
    if (ggml_tensor * d = core_gguf::try_get(weights.tensors, "dense.weight")) {
        dense = linear("dense", width, d->ne[1]);
        width = d->ne[1];
    }
    if (ggml_tensor * d = core_gguf::try_get(weights.tensors, "ff.down.weight")) {
        up = linear("ff.up", width, d->ne[0]);
        down = linear("ff.down", d->ne[0], d->ne[1]);
        width = d->ne[1];
    }
    if (core_gguf::try_get(weights.tensors, "head_norm.weight")) head_norm = layer_norm("head_norm", width);

    std::unique_ptr<gguf_context, metadata_closer> file(core_gguf::open_metadata(path));
    const auto names = core_gguf::kv_str_array(file.get(), "diacritizer.heads");
    for (size_t i = 0; i < heads.size(); ++i)
        heads[i].out = linear("head." + names.at(i), width, static_cast<int64_t>(heads[i].labels.size()));
}

namespace {

ggml_tensor * apply(ggml_context * ctx, const linear_weights & w, ggml_tensor * x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w.weight, x), w.bias);
}

ggml_tensor * gelu(ggml_context * ctx, ggml_tensor * x) {
    return ggml_map_custom1(ctx, x, apply_gelu, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor * normalise(ggml_context * ctx, const linear_weights & w, ggml_tensor * x) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, norm_epsilon), w.weight), w.bias);
}

} // namespace

// input: [time, batch]
ggml_tensor * crispembed_diacritizer::graph(ggml_context * ctx, ggml_tensor * input) const {
    const int64_t time = input->ne[0], batch = input->ne[1];
    ggml_tensor * x = ggml_get_rows(ctx, embedding, ggml_reshape_1d(ctx, input, time * batch));
    x = ggml_reshape_3d(ctx, x, embedding->ne[0], time, batch);
    ggml_tensor * embedded = x;

    for (const auto & layer : layers) {
        const direction_weights &f = layer.first, &b = layer.second;
        ggml_tensor * sources[] = {
            apply(ctx, { f.wx, f.bx }, x), apply(ctx, { b.wx, b.bx }, x), f.wh, b.wh, f.bh, b.bh
        };
        ggml_tensor * both = ggml_custom_4d(ctx, GGML_TYPE_F32, hidden, time, batch, 2, sources, gru ? 6 : 4, scan,
                                            GGML_N_TASKS_MAX, nullptr);
        const auto part = [&](size_t i) {
            return ggml_view_3d(ctx, both, hidden, time, batch, both->nb[1], both->nb[2], i * both->nb[3]);
        };
        x = sum ? ggml_add(ctx, part(0), part(1)) : ggml_concat(ctx, part(0), part(1), 0);
    }
    if (residual) x = ggml_add(ctx, x, embedded);
    if (norm.weight) x = normalise(ctx, norm, x);

    for (const auto & a : attention) {
        const int64_t width = x->ne[0], size = width / attention_heads;
        ggml_tensor * qkv = apply(ctx, a.qkv, normalise(ctx, a.norm1, x));
        const auto part = [&](int64_t i) {
            ggml_tensor * p = ggml_view_4d(ctx, qkv, size, attention_heads, time, batch, size * sizeof(float),
                                           qkv->nb[1], qkv->nb[2], i * width * sizeof(float));
            return ggml_cont(ctx, ggml_permute(ctx, p, 0, 2, 1, 3)); // [size, time, heads, batch]
        };
        ggml_tensor * q = part(0);
        ggml_tensor * k = part(1);
        ggml_tensor * v = part(2);
        ggml_tensor * match = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / std::sqrt(static_cast<float>(size)));
        match = ggml_soft_max(ctx, match);
        ggml_tensor * mixed = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), match);
        mixed = ggml_cont_3d(ctx, ggml_permute(ctx, mixed, 0, 2, 1, 3), width, time, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, apply(ctx, a.out, mixed), a.scale1));
        ggml_tensor * f = gelu(ctx, apply(ctx, a.up, normalise(ctx, a.norm2, x)));
        x = ggml_add(ctx, x, ggml_mul(ctx, apply(ctx, a.down, f), a.scale2));
    }

    if (dense.weight) x = apply(ctx, dense, x);
    if (up.weight) x = apply(ctx, down, gelu(ctx, apply(ctx, up, x)));
    if (head_norm.weight) x = normalise(ctx, head_norm, x);

    ggml_tensor * scores = nullptr;
    for (const auto & h : heads) {
        ggml_tensor * s = apply(ctx, h.out, x);
        scores = scores ? ggml_concat(ctx, scores, s, 0) : s;
    }
    return scores;
}

// scores: [labels, time, batch]
void crispembed_diacritizer::run(const int32_t * input, size_t time, size_t batch, float * scores) {
    const size_t nodes = 256 + 32 * layers.size() + 64 * attention.size() + 8 * heads.size();
    std::unique_ptr<ggml_context, context_closer> ctx(
        ggml_init({ nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true }));
    if (!ctx) fail("out of memory");
    ggml_tensor * tokens =
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, static_cast<int64_t>(time), static_cast<int64_t>(batch));
    ggml_set_input(tokens);
    ggml_tensor * out = graph(ctx.get(), tokens);
    ggml_set_output(out);
    ggml_cgraph * g = ggml_new_graph_custom(ctx.get(), nodes, false);
    ggml_build_forward_expand(g, out);
    if (!ggml_gallocr_alloc_graph(allocator.get(), g)) fail("out of memory");
    ggml_backend_tensor_set(tokens, input, 0, time * batch * sizeof(int32_t));
    if (ggml_backend_graph_compute(backend.get(), g) != GGML_STATUS_SUCCESS) fail("the computation failed");
    ggml_backend_tensor_get(out, scores, 0, time * batch * labels * sizeof(float));
}

std::vector<float> crispembed_diacritizer::score(const std::vector<token> & tokens) {
    const size_t n = tokens.size();
    std::vector<int32_t> input(n);
    for (size_t i = 0; i < n; ++i) input[i] = tokens[i].id;
    std::vector<float> scores(n * labels);
    if (n <= window) {
        run(input.data(), n, 1, scores.data());
        return scores;
    }
    if (overlap == 0) {
        // Parts of at most one window, cut after a sentence, else after a word.
        for (size_t begin = 0; begin < n;) {
            size_t end = std::min(n, begin + window);
            if (end < n) {
                size_t sentence = 0, word = 0;
                for (size_t i = begin; i < end; ++i) {
                    if (tokens[i].sentence_end) sentence = i + 1;
                    if (spaces.count(tokens[i].letter)) word = i + 1;
                }
                if (sentence) {
                    end = sentence;
                } else if (word) {
                    end = word;
                }
            }
            run(input.data() + begin, end - begin, 1, scores.data() + begin * labels);
            begin = end;
        }
        return scores;
    }
    // Overlapping windows, the last one flush with the end. Each character is
    // taken from the window where it is nearest to the middle.
    std::vector<size_t> starts;
    for (size_t s = 0; s + window < n; s += window - overlap) starts.push_back(s);
    starts.push_back(n - window);
    std::vector<int32_t> rows;
    std::vector<float> part;
    size_t done = 0;
    for (size_t first = 0; first < starts.size(); first += max_batch) {
        const size_t batch = std::min(max_batch, starts.size() - first);
        rows.clear();
        for (size_t b = 0; b < batch; ++b)
            rows.insert(rows.end(), input.begin() + starts[first + b], input.begin() + starts[first + b] + window);
        part.resize(batch * window * labels);
        run(rows.data(), window, batch, part.data());
        for (size_t b = 0; b < batch; ++b) {
            const size_t w = first + b, start = starts[w];
            const size_t end = w + 1 < starts.size() ? (starts[w + 1] + start + window) / 2 : n;
            const float * from = part.data() + (b * window + (done - start)) * labels;
            std::copy(from, from + (end - done) * labels, scores.begin() + done * labels);
            done = end;
        }
    }
    return scores;
}

// Two Hebrew points have a second form for some words: holam haser for vav and
// qamats qatan. For a model that has only the common form they are the same.
uint32_t crispembed_diacritizer::read_as(uint32_t mark) const {
    if (known_marks.count(mark)) return mark;
    // Models for Greek have only the acute.
    return mark == 0x5BA ? 0x5B9 : mark == 0x5C7 ? 0x5B8 : mark == core_greek::grave ? core_greek::acute : mark;
}

bool crispembed_diacritizer::has_label(uint32_t letter) const {
    return std::any_of(heads.begin(), heads.end(), [&](const head & h) { return h.letters.count(letter) != 0; });
}

// Ranges of tokens. In Greek only vowels and rho have labels, so that other
// letters do not end a word.
std::vector<std::pair<size_t, size_t>> crispembed_diacritizer::words(const std::vector<token> & tokens,
                                                                     bool greek) const {
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t begin = 0; begin < tokens.size();) {
        size_t end = begin;
        while (end < tokens.size() &&
               (has_label(tokens[end].letter) || (greek && core_greek::is_letter(tokens[end].letter))))
            ++end;
        if (end > begin) out.emplace_back(begin, end);
        begin = std::max(end, begin + 1);
    }
    return out;
}

std::vector<token> crispembed_diacritizer::tokenise(const std::vector<code_point> & text) const {
    std::vector<token> out;
    const auto sentence_end = [](uint32_t c) {
        return c == '.' || c == '!' || c == '?' || c == '\n' || c == 0x61F || c == 0x61B || c == 0x6D4;
    };
    for (uint32_t i = 0; i < text.size(); ++i) {
        const uint32_t c = text[i].value;
        if (skip.count(c)) {
            if (out.empty()) continue;
            token & last = out.back();
            // A letter whose hamza or madda is a mark of its own. In canonical
            // order, vowels stand between the two.
            bool joins = last.last == i;
            for (uint32_t k = last.first + 1; joins && k < i; ++k) {
                const unsigned order = core_nfc::combining_class(text[k].value);
                joins = order != 0 && order < core_nfc::combining_class(c);
            }
            if (joins)
                if (const uint32_t joined = core_nfc::compose(last.letter, c)) {
                    const auto known = ids.find(joined);
                    if (known != ids.end()) {
                        last.letter = joined;
                        last.id = known->second;
                    }
                }
            last.last = i + 1;
            continue;
        }
        if (spaces.count(c)) {
            // A run of spaces is one space, and none stands at the ends.
            if (out.empty()) continue;
            if (spaces.count(out.back().letter)) {
                out.back().last = i + 1;
                out.back().sentence_end |= sentence_end(c);
                continue;
            }
        }
        const auto known = ids.find(c);
        out.push_back({ known == ids.end() ? unknown_id : known->second, c, i, i + 1, sentence_end(c) });
    }
    while (!out.empty() && spaces.count(out.back().letter)) out.pop_back();
    return out;
}

// Letters and marks apart. Both are at the place of the character.
static std::vector<code_point> decomposed(const std::vector<code_point> & text) {
    std::vector<code_point> out;
    std::vector<uint32_t> parts;
    out.reserve(text.size());
    for (const code_point & c : text) {
        parts.clear();
        core_nfc::decompose(c.value, parts);
        for (const uint32_t part : parts) out.push_back({ part, c.offset, c.length });
    }
    return out;
}

void crispembed_diacritizer::restore(const char * text, const std::vector<code_point> & characters, size_t length,
                                     uint32_t flags, crispembed_diacritizer_result & result) {
    // CRISPEMBED_DIACRITIZER_GREEK=0 leaves out what makes Greek look as it is printed (grave, one accent, NFC).
    const bool wanted = !core_env::explicitly_off("CRISPEMBED_DIACRITIZER_GREEK");
    const bool greek = wanted && (flags & CRISPEMBED_DIACRITIZER_GREEK_SPELLING) != 0 && language.rfind("grc", 0) == 0;
    const auto input = greek ? decomposed(characters) : characters;
    const auto tokens = tokenise(input);
    std::vector<float> scores;
    if (!tokens.empty()) scores = score(tokens);

    std::vector<reading> readings(tokens.size());
    for (size_t t = 0; t < tokens.size(); ++t) readings[t].letter = has_label(tokens[t].letter);
    const auto any_mark = [&](size_t t, const auto & is) {
        for (uint32_t i = tokens[t].first + 1; i < tokens[t].last; ++i)
            if (is(input[i].value)) return true;
        return false;
    };
    std::vector<std::pair<size_t, size_t>> ranges;
    if (greek || (flags & CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS)) ranges = words(tokens, greek);
    if (flags & CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS)
        for (const auto & [begin, end] : ranges) {
            bool marked = false;
            for (size_t t = begin; t < end; ++t)
                marked |= any_mark(t, [&](uint32_t c) { return known_marks.count(read_as(c)) != 0; });
            if (marked)
                for (size_t t = begin; t < end; ++t) readings[t].letter = false;
        }
    if (greek)
        for (const auto & [begin, end] : ranges) {
            bool marked = false;
            for (size_t t = begin; t < end; ++t) marked |= any_mark(t, core_greek::is_tone);
            if (marked)
                for (size_t t = begin; t < end; ++t) readings[t].no_tone = !any_mark(t, core_greek::is_tone);
        }

    std::vector<uint32_t> present;
    for (size_t t = 0; t < tokens.size(); ++t) {
        const token & at = tokens[t];
        reading & read = readings[t];
        if (!read.letter) continue;
        present.clear();
        for (uint32_t i = at.first + 1; i < at.last; ++i) present.push_back(read_as(input[i].value));
        // Rafe says that a letter has no dagesh.
        const bool no_dagesh = contains(present, 0x5BF) && !contains(present, 0x5BC);
        for (const head & h : heads) {
            if (!h.letters.count(at.letter)) continue;
            const float * s = scores.data() + t * labels + h.offset;
            size_t best = h.labels.size();
            for (size_t l = 0; l < h.labels.size(); ++l) {
                const auto & marks = h.labels[l];
                const bool fits = !(no_dagesh && contains(marks, 0x5BC)) &&
                                  !(read.no_tone && std::any_of(marks.begin(), marks.end(), core_greek::is_tone)) &&
                                  std::all_of(present.begin(), present.end(), [&](uint32_t mark) {
                                      return !h.own_marks.count(mark) || contains(marks, mark);
                                  });
                if (fits && (best == h.labels.size() || s[l] > s[best])) best = l;
            }
            if (best == h.labels.size()) continue; // Marks that no label has together stay as they are.
            const float top = *std::max_element(s, s + h.labels.size());
            float total = 0.0f;
            for (size_t l = 0; l < h.labels.size(); ++l) total += std::exp(s[l] - top);
            read.probability *= std::exp(s[best] - top) / total;
            for (uint32_t mark : h.labels[best])
                if (!contains(present, mark) && !contains(read.added, mark)) read.added.push_back(mark);
        }
    }

    // An acute on the last syllable is a grave before another word.
    if (greek)
        for (size_t w = 0; w + 1 < ranges.size(); ++w) {
            const auto [begin, end] = ranges[w];
            const auto [next, next_end] = ranges[w + 1];
            // Only spaces may stand between them.
            bool apart = next > end;
            for (size_t t = end; t < next; ++t) {
                const uint32_t c = tokens[t].letter;
                apart &=
                    c == ' ' || (c >= '\t' && c <= '\r') || c == 0xA0 || (c >= 0x2000 && c <= 0x200A) || c == 0x202F;
            }
            if (!apart) continue;
            const auto letters_of = [&](size_t from, size_t to) {
                std::string out;
                for (size_t t = from; t < to; ++t) out += core_greek::beta(tokens[t].letter);
                return out;
            };
            bool tone = false;
            for (size_t t = next; t < next_end; ++t) {
                const auto & added = readings[t].added;
                tone |=
                    any_mark(t, core_greek::is_tone) || std::any_of(added.begin(), added.end(), core_greek::is_tone);
            }
            const bool elided = next_end < tokens.size() && core_greek::is_apostrophe(tokens[next_end].letter);
            if ((!tone && core_greek::is_enclitic(letters_of(next, next_end), elided)) ||
                core_greek::stays_acute(letters_of(begin, end)))
                continue;
            for (size_t t = end; t-- > begin;) {
                readings[t].to_grave = true;
                if (core_greek::is_vowel(tokens[t].letter)) break;
            }
        }

    std::string out;
    out.reserve(length * 2);
    std::vector<crispembed_diacritizer_letter> letters;
    size_t copied = 0; // bytes of the input
    for (size_t t = 0; t < tokens.size(); ++t) {
        const token & at = tokens[t];
        if (!readings[t].letter) continue;
        auto & added = readings[t].added;
        const code_point & letter = input[at.first];
        out.append(text + copied, letter.offset - copied);
        const size_t output_offset = out.size();
        uint32_t i = at.first + 1;
        if (greek) {
            while (i < at.last && core_nfc::combining_class(input[i].value) != 0) ++i;
            copied = input[i - 1].offset + input[i - 1].length;
            if (added.empty()) {
                out.append(text + letter.offset, copied - letter.offset);
            } else {
                std::vector<uint32_t> marks;
                for (uint32_t k = at.first + 1; k < i; ++k) marks.push_back(input[k].value);
                for (const uint32_t mark : added)
                    marks.push_back(mark == core_greek::acute && readings[t].to_grave ? core_greek::grave : mark);
                for (const uint32_t c : core_greek::spell(letter.value, marks)) core_bpe::utf8_encode(c, out);
            }
        } else {
            out.append(text + letter.offset, letter.length);
            // Canonical order, without moving the marks that are there.
            std::stable_sort(added.begin(), added.end(), [](uint32_t a, uint32_t b) {
                return core_nfc::combining_class(a) < core_nfc::combining_class(b);
            });
            size_t next = 0;
            for (; i < at.last; ++i) {
                const unsigned order = core_nfc::combining_class(input[i].value);
                if (order == 0) break;
                while (next < added.size() && core_nfc::combining_class(added[next]) < order)
                    core_bpe::utf8_encode(added[next++], out);
                out.append(text + input[i].offset, input[i].length);
            }
            while (next < added.size()) core_bpe::utf8_encode(added[next++], out);
            copied = input[i - 1].offset + input[i - 1].length;
        }
        letters.push_back({ letter.offset, static_cast<uint32_t>(copied - letter.offset),
                            static_cast<uint32_t>(output_offset), static_cast<uint32_t>(out.size() - output_offset),
                            readings[t].probability, static_cast<uint32_t>(added.size()) });
    }
    out.append(text + copied, length - copied);
    if (out.size() > UINT32_MAX) fail("the text is too long");

    result.text = static_cast<char *>(std::malloc(out.size() + 1));
    if (!result.text) throw std::bad_alloc();
    std::memcpy(result.text, out.c_str(), out.size() + 1);
    result.text_length = out.size();
    if (!letters.empty()) {
        const size_t bytes = letters.size() * sizeof(letters[0]);
        result.letters = static_cast<crispembed_diacritizer_letter *>(std::malloc(bytes));
        if (!result.letters) throw std::bad_alloc();
        std::memcpy(result.letters, letters.data(), bytes);
        result.letter_count = letters.size();
    }
}

extern "C" {

uint32_t crispembed_diacritizer_abi_version(void) {
    return CRISPEMBED_DIACRITIZER_ABI_VERSION;
}

crispembed_diacritizer * crispembed_diacritizer_open(const char * model_path, int n_threads, char * error,
                                                     size_t error_capacity) {
    const auto say = [&](const char * message) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "%s", message);
    };
    say("");
    // CRISPEMBED_DIACRITIZER=0 turns off the engine for Hebrew and Arabic marks.
    if (core_env::explicitly_off("CRISPEMBED_DIACRITIZER")) {
        say("turned off by CRISPEMBED_DIACRITIZER");
        return nullptr;
    }
    if (!model_path) {
        say("no model path");
        return nullptr;
    }
    try {
        auto model = std::make_unique<crispembed_diacritizer>();
        model->open(model_path, n_threads);
        return model.release();
    } catch (const std::exception & e) {
        say(e.what());
        return nullptr;
    }
}

void crispembed_diacritizer_close(crispembed_diacritizer * model) {
    delete model;
}

const char * crispembed_diacritizer_language(const crispembed_diacritizer * model) {
    return model ? model->language.c_str() : "";
}

int crispembed_diacritizer_restore(crispembed_diacritizer * model, const char * text, size_t length, uint32_t flags,
                                   crispembed_diacritizer_result * result) {
    if (!result) return CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT;
    *result = {};
    if (!model || (!text && length) || length > UINT32_MAX ||
        (flags & ~(CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS | CRISPEMBED_DIACRITIZER_GREEK_SPELLING)))
        return CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT;
    try {
        std::vector<code_point> input;
        if (!decode_utf8(text, length, input)) return CRISPEMBED_DIACRITIZER_INPUT_ERROR;
        model->restore(text, input, length, flags, *result);
        return CRISPEMBED_DIACRITIZER_OK;
    } catch (const std::exception &) {
        crispembed_diacritizer_result_free(result);
        return CRISPEMBED_DIACRITIZER_RUNTIME_ERROR;
    }
}

void crispembed_diacritizer_result_free(crispembed_diacritizer_result * result) {
    if (!result) return;
    std::free(result->text);
    std::free(result->letters);
    *result = {};
}

size_t crispembed_diacritizer_label_count(const crispembed_diacritizer * model) {
    return model ? model->labels : 0;
}

int crispembed_diacritizer_scores(crispembed_diacritizer * model, const int32_t * ids, size_t count, float * scores,
                                  size_t scores_capacity) {
    if (!model || !ids || !scores || count == 0 || count > model->window || scores_capacity < count * model->labels)
        return CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= model->vocabulary) return CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT;
    try {
        model->run(ids, count, 1, scores);
        return CRISPEMBED_DIACRITIZER_OK;
    } catch (const std::exception &) {
        return CRISPEMBED_DIACRITIZER_RUNTIME_ERROR;
    }
}

} // extern "C"
