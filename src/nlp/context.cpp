#include "context.h"
#include "core/py_str.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <limits>
namespace crisparabic {
namespace {
constexpr int inputs = 1024, outputs = 32;
const char * tags[] = { "NOUN", "VERB", "ADJ",   "ADP",  "PROPN", "PRON",  "DET", "CCONJ",
                        "ADV",  "NUM",  "PUNCT", "PART", "AUX",   "SCONJ", "X",   "SYM" };
const char * relations[] = { "root", "nsubj", "obj",    "case", "obl",  "amod",
                             "nmod", "punct", "advmod", "cc",   "conj", "other" };
const char * classes[] = { "O", "PER", "LOC", "ORG" };
// Keep in sync with tools/arabic_nlp/train.py. Feature 0 is the affine term.
void features(float * x, const Doc & d, Sentence s, size_t i) {
    auto add = [&](const std::string & f) {
        uint32_t h = 2166136261u;
        for (unsigned char c : f) h = (h ^ c) * 16777619u;
        x[1 + h % (inputs - 1)] = 1;
    };
    x[0] = 1;
    const auto & w = d.tokens[i].norm;
    auto u = py_str::from_utf8(w);
    add("w" + w);
    add("p" + (i == s.begin ? std::string("^") : d.tokens[i - 1].norm));
    add("n" + (i + 1 == s.end ? std::string("$") : d.tokens[i + 1].norm));
    for (size_t k = 1; k <= 2 && k <= u.size(); ++k) {
        add("a" + py_str::to_utf8(u.substr(0, k)));
        add("z" + py_str::to_utf8(u.substr(u.size() - k)));
    }
}
int best(const float * p, int n) {
    return int(std::max_element(p, p + n) - p);
}
} // namespace

struct Context::State {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights{ nullptr, ggml_free };
    ggml_tensor *encoder, *labels, *arc, *bias;
    explicit State(const std::string & path) {
        ggml_context * raw = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(path.c_str(), { false, &raw }),
                                                                 gguf_free);
        weights.reset(raw);
        if (!meta || !raw) throw std::runtime_error("cannot read Arabic GGUF");
        auto key = gguf_find_key(meta.get(), "general.architecture");
        if (key < 0 || gguf_get_kv_type(meta.get(), key) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(meta.get(), key)) != "crisp_ar_v1")
            throw std::runtime_error("expected crisp_ar_v1 model");
        auto matrix = [&](const char * name, int in, int out) {
            auto * t = ggml_get_tensor(raw, name);
            bool supported = t && (t->type == GGML_TYPE_F32 ||
                                   (out != 1 && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0 ||
                                                 t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q4_K)));
            if (!supported || t->ne[0] != in || t->ne[1] < 1 || t->ne[1] > 256 || (out && t->ne[1] != out) ||
                t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error(std::string("invalid tensor: ") + name);
            return t;
        };
        encoder = matrix("encoder.weight", inputs, 0);
        int h = int(encoder->ne[1]);
        labels = matrix("labels.weight", h, outputs);
        arc = matrix("arc.weight", h, h);
        bias = matrix("arc.bias", h, 1);
    }
};
Context::Context(const std::string & path) : state(std::make_shared<State>(path)) {}
Scores Context::predict(const Doc & doc, Sentence s, int threads) const {
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    int n = int(s.end - s.begin);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> pool(ggml_init({ 16 * 1024 * 1024, nullptr, false }),
                                                             ggml_free);
    auto * c = pool.get();
    if (!c) throw std::bad_alloc();
    auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, inputs, n);
    std::memset(x->data, 0, ggml_nbytes(x));
    for (int i = 0; i < n; ++i) features(static_cast<float *>(x->data) + i * inputs, doc, s, s.begin + i);
    auto * h = ggml_tanh(c, ggml_mul_mat(c, state->encoder, x));
    auto * y = ggml_mul_mat(c, state->labels, h);
    // Each row scores every possible governor of one dependent.
    auto * projected = ggml_add(c, ggml_mul_mat(c, state->arc, h), state->bias);
    auto * arcs = ggml_mul_mat(c, h, projected);
    auto * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_build_forward_expand(g, arcs);
    if (ggml_graph_compute_with_ctx(c, g, threads) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Arabic graph failed");
    auto read = [](ggml_tensor * t) {
        auto * p = static_cast<float *>(t->data);
        std::vector<float> v(p, p + ggml_nelements(t));
        for (auto f : v)
            if (!std::isfinite(f)) throw std::runtime_error("nonfinite Arabic score");
        return v;
    };
    return { read(h), read(y), read(arcs) };
}
void Context::decode(Doc & d, Sentence s, const Scores & r, bool entities) const {
    const size_t n = s.end - s.begin;
    if (!n || n > 512 || s.end > d.tokens.size() || r.labels.size() != outputs * n || r.arcs.size() != n * n)
        throw std::invalid_argument("score dimensions");
    size_t root = 0;
    float high = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        auto & t = d.tokens[s.begin + i];
        const float * y = r.labels.data() + i * outputs;
        if (t.pos.empty()) t.pos = tags[best(y, 16)];
        t.dep = relations[1 + best(y + 17, 11)];
        float margin = y[16] - *std::max_element(y + 17, y + 28);
        if (margin > high) {
            high = margin;
            root = i;
        }
        int entity = best(y + 28, 4);
        if (entities && entity && t.pos != "PUNCT") d.entities.push_back({ t.start, t.end, classes[entity] });
    }
    // Greedy rooted expansion. Only attach to already connected nodes.
    std::vector<bool> used(n);
    std::vector<float> score(n, -std::numeric_limits<float>::infinity());
    auto & rt = d.tokens[s.begin + root];
    rt.head = int(s.begin + root);
    rt.dep = "root";
    size_t parent = root;
    for (size_t k = 1; k < n; ++k) {
        used[parent] = true;
        size_t next = n;
        for (size_t i = 0; i < n; ++i)
            if (!used[i]) {
                float f = r.arcs[i * n + parent];
                if (f > score[i]) {
                    score[i] = f;
                    d.tokens[s.begin + i].head = int(s.begin + parent);
                }
                if (next == n || score[i] > score[next]) next = i;
            }
        parent = next;
    }
}
} // namespace crisparabic
