#include "context.h"
#include "arborescence.h"
#include <cstdlib>
#include "pos.h"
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
constexpr int buckets = 32768, slots = 10, radius = 32;
const char * tags[] = { "NOUN", "VERB", "ADJ",   "ADP",  "PROPN", "PRON",  "DET", "CCONJ",
                        "ADV",  "NUM",  "PUNCT", "PART", "AUX",   "SCONJ", "X",   "SYM" };
const char * relations[] = { "root", "nsubj", "obj",    "case", "obl",  "amod",
                             "nmod", "punct", "advmod", "cc",   "conj", "other" };
const char * classes[] = { "O", "PER", "LOC", "ORG" };
// V1 uses a binary vector. V2 sums embeddings, retaining repeated feature
// indices and filling missing affix slots with the affine index zero.
template <typename Add> void features(const Doc & d, Sentence s, size_t i, size_t affixes, int vocabulary, Add emit) {
    auto add = [&](const std::string & f) {
        uint32_t h = 2166136261u;
        for (unsigned char c : f) h = (h ^ c) * 16777619u;
        emit(1 + h % (vocabulary - 1));
    };
    emit(0);
    const auto & w = d.tokens[i].norm;
    auto u = py_str::from_utf8(w);
    add("w" + w);
    add("p" + (i == s.begin ? std::string("^") : d.tokens[i - 1].norm));
    add("n" + (i + 1 == s.end ? std::string("$") : d.tokens[i + 1].norm));
    for (size_t k = 1; k <= affixes && k <= u.size(); ++k) {
        add("a" + py_str::to_utf8(u.substr(0, k)));
        add("z" + py_str::to_utf8(u.substr(u.size() - k)));
    }
}
int best(const float * p, int n) {
    return int(std::max_element(p, p + n) - p);
}
} // namespace

struct Context::State {
    std::unique_ptr<crispnlp::Tagger> pos;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights{ nullptr, ggml_free };
    ggml_tensor *encoder, *labels, *arc, *bias;
    ggml_tensor *mixer = nullptr, *distance = nullptr;
    bool ner = true, hebrew_v3 = false, arabic_continued = false, hebrew_library = false;
    explicit State(const std::string & path, const std::string & language) {
        ggml_context * raw = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(path.c_str(), { false, &raw }),
                                                                 gguf_free);
        weights.reset(raw);
        if (!meta || !raw) throw std::runtime_error("cannot read Arabic GGUF");
        auto key = gguf_find_key(meta.get(), "general.architecture");
        if (key < 0 || gguf_get_kv_type(meta.get(), key) != GGUF_TYPE_STRING)
            throw std::runtime_error("missing Arabic model architecture");
        const std::string arch = gguf_get_val_str(meta.get(), key);
        if (!supported_language(language)) throw std::invalid_argument("unsupported language");
        if (arch == "crisp_nlp_v2" || arch == "crisp_nlp_v3") {
            auto lang = gguf_find_key(meta.get(), (arch + ".language").c_str());
            auto has = gguf_find_key(meta.get(), (arch + ".ner").c_str());
            if (lang < 0 || gguf_get_kv_type(meta.get(), lang) != GGUF_TYPE_STRING ||
                language != gguf_get_val_str(meta.get(), lang))
                throw std::runtime_error("model language mismatch");
            if (has < 0 || gguf_get_kv_type(meta.get(), has) != GGUF_TYPE_BOOL)
                throw std::runtime_error("missing entity supervision flag");
            ner = gguf_get_val_bool(meta.get(), has);
            if (arch == "crisp_nlp_v3") {
                hebrew_v3 = language == "he";
                // Restrict calibration to the POS and entity weights measured together on IAHLT.
                const auto matches = [&](const char * name, const char * hash) {
                    const auto id = gguf_find_key(meta.get(), name);
                    return id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_STRING &&
                           !std::strcmp(gguf_get_val_str(meta.get(), id), hash);
                };
                // These checkpoints were trained with cantillation omitted.
                const bool hebrew_clitics =
                    hebrew_v3 &&
                    (matches("pos.sha256", "b0adcfa359da2841dc387c80d1d5d122cf65962cd132a14ec2fa7c9206687a52"));
                hebrew_library =
                    hebrew_clitics ||
                    (hebrew_v3 &&
                     (matches("pos.sha256", "d1062f1049d7e040c59c4a93fc32f50fa6668802eda30acf4125834998463fc1") ||
                      matches("pos.sha256", "26fc6ddb43f3b85e1248db8b8b5c0af4ab1555725946bd5392595485f18d61bb")));
                // The general Hebrew POS weights were trained on unpointed Hebrew.
                const bool hebrew_unpointed_pos =
                    hebrew_v3 &&
                    matches("pos.sha256", "fd17e87ce1cd50d77aa498cb1f76a1e1fa784cef02513e86c022f2a2a3dc265f");
                pos = std::make_unique<crispnlp::Tagger>(meta.get(), raw, hebrew_library, hebrew_clitics,
                                                         hebrew_unpointed_pos, language == "ar");
                arabic_continued =
                    language == "ar" &&
                    matches("pos.sha256", "7528cf2fe717baf7c57f323ae331c1ae210a86e389d84300307ae1022205dea3") &&
                    matches("base.sha256", "2c3120d4705c7c14da49a0f12c770f2af0c570670dd2e85ac68cee3e7c70a443");
            }
        } else if (language != "ar" || (arch != "crisp_ar_v1" && arch != "crisp_ar_v2")) {
            throw std::runtime_error("incompatible NLP architecture or language");
        }
        auto matrix = [&](const char * name, int in, int out) {
            auto * t = ggml_get_tensor(raw, name);
            bool supported = t && (t->type == GGML_TYPE_F32 ||
                                   (out != 1 && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0 ||
                                                 t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q4_K)));
            if (!supported || (in && t->ne[0] != in) || t->ne[1] < 1 || (out ? t->ne[1] != out : t->ne[1] > 256) ||
                t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error(std::string("invalid tensor: ") + name);
            return t;
        };
        int h;
        if (arch == "crisp_ar_v2" || arch == "crisp_nlp_v2" || arch == "crisp_nlp_v3") {
            encoder = matrix("encoder.weight", 0, buckets);
            if (encoder->ne[0] != 32 && encoder->ne[0] != 96 && encoder->ne[0] != 192)
                throw std::runtime_error("invalid Arabic embedding width");
            h = int(encoder->ne[0]);
            mixer = matrix("mixer.weight", 3 * h, h);
            distance = matrix("distance.bias", 2 * radius + 1, 1);
        } else {
            encoder = matrix("encoder.weight", inputs, 0);
            h = int(encoder->ne[1]);
        }
        labels = matrix("labels.weight", h, outputs);
        arc = matrix("arc.weight", h, h);
        bias = matrix("arc.bias", h, 1);
    }
};
Context::Context(const std::string & path, const std::string & language)
    : state(std::make_shared<State>(path, language)) {}
bool literal_split(const Token & token, const std::vector<std::string> & parts) {
    if (parts.size() < 2 || token.end < token.start || token.end - token.start != token.text.size()) return false;
    size_t cursor = 0;
    for (const auto & part : parts) {
        if (part.empty() || (static_cast<unsigned char>(part.front()) & 0xc0) == 0x80 ||
            token.text.compare(cursor, part.size(), part) != 0)
            return false;
        cursor += part.size();
    }
    return cursor == token.text.size();
}
std::vector<PosSpan> Context::component_spans(const Doc & doc, Sentence s) const {
    if (!state->pos) throw std::runtime_error("component POS requires a v3 tagger");
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    // This path skips the dependency graph, which normally initializes the
    // CPU backend (including the fp16 tables used by the quantized kernels).
    ggml_cpu_init();
    Scores scratch;
    std::vector<PosSpan> spans;
    state->pos->run(doc, s, scratch, &spans);
    return spans;
}
std::vector<PosTrace> Context::component_trace(const Doc & doc, Sentence s, bool compatible_only) const {
    if (!state->pos) throw std::runtime_error("component POS requires a v3 tagger");
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    ggml_cpu_init();
    Scores scratch;
    std::vector<PosTrace> trace;
    auto expansion = state->pos->prepare(doc, s, compatible_only);
    state->pos->run_expanded(doc, s, std::move(expansion), scratch, nullptr, &trace, nullptr);
    return trace;
}
PosActivations Context::pos_activations(const Doc & doc, Sentence s) const {
    if (!state->pos) throw std::runtime_error("POS activations require a v3 tagger");
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    ggml_cpu_init();
    Scores scratch;
    PosActivations result;
    state->pos->run(doc, s, scratch, nullptr, nullptr, &result);
    return result;
}
PairedPosContext::PairedPosContext(Context base, Context second, bool reuse)
    : primary(std::move(base)), alternate(std::move(second)), reuse(reuse) {
    if (!primary.state->pos || !alternate.state->pos || !primary.state->pos->same_pos_parameters(*alternate.state->pos))
        throw std::invalid_argument("paired POS requires identical tagger tensors and metadata");
}

PairedPosTrace PairedPosContext::trace(const Doc & doc, Sentence s) const {
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    const auto & base = *primary.state->pos;
    const auto & second = *alternate.state->pos;
    auto first = base.prepare(doc, s);
    auto next = second.prepare(doc, s);
    ggml_cpu_init();
    Scores scratch;
    PairedPosTrace result;
    if (reuse && first == next) {
        base.run_expanded(doc, s, std::move(first), scratch, nullptr, &result.primary, nullptr);
        result.alternate = result.primary;
        result.passes = 1;
    } else {
        crispnlp::Tagger::Embeddings embeddings;
        auto * shared = reuse ? &embeddings : nullptr;
        base.run_expanded(doc, s, std::move(first), scratch, nullptr, &result.primary, nullptr, shared);
        second.run_expanded(doc, s, std::move(next), scratch, nullptr, &result.alternate, nullptr, shared);
        result.passes = 2;
    }
    return result;
}
Scores Context::predict(const Doc & doc, Sentence s, int threads) const {
    if (s.begin >= s.end || s.end > doc.tokens.size() || s.end - s.begin > 512)
        throw std::length_error("expected 1..512 tokens per sentence");
    int n = int(s.end - s.begin);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> pool(ggml_init({ 16 * 1024 * 1024, nullptr, false }),
                                                             ggml_free);
    auto * c = pool.get();
    if (!c) throw std::bad_alloc();
    ggml_tensor * h;
    if (state->mixer) {
        const int width = int(state->encoder->ne[0]);
        auto * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, slots * n);
        auto * neighbors = ggml_new_tensor_1d(c, GGML_TYPE_I32, 3 * n);
        std::memset(ids->data, 0, ggml_nbytes(ids));
        for (int i = 0; i < n; ++i) {
            auto * slot = static_cast<int32_t *>(ids->data) + i * slots;
            features(doc, s, s.begin + i, 3, buckets, [&](int id) { *slot++ = id; });
            for (int offset = -1; offset <= 1; ++offset)
                static_cast<int32_t *>(neighbors->data)[3 * i + offset + 1] = std::clamp(i + offset, 0, n - 1);
        }
        auto * rows = ggml_reshape_3d(c, ggml_get_rows(c, state->encoder, ids), width, slots, n);
        auto * sums = ggml_sum_rows(c, ggml_cont(c, ggml_permute(c, rows, 1, 0, 2, 3)));
        auto * tokens = ggml_tanh(c, ggml_reshape_2d(c, sums, width, n));
        auto * window = ggml_reshape_2d(c, ggml_get_rows(c, tokens, neighbors), 3 * width, n);
        h = ggml_tanh(c, ggml_mul_mat(c, state->mixer, window));
    } else {
        auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, inputs, n);
        std::memset(x->data, 0, ggml_nbytes(x));
        for (int i = 0; i < n; ++i) {
            auto * row = static_cast<float *>(x->data) + i * inputs;
            features(doc, s, s.begin + i, 2, inputs, [&](int id) { row[id] = 1; });
        }
        h = ggml_tanh(c, ggml_mul_mat(c, state->encoder, x));
    }
    auto * y = ggml_mul_mat(c, state->labels, h);
    // Each row scores every possible governor of one dependent.
    auto * projected = ggml_add(c, ggml_mul_mat(c, state->arc, h), state->bias);
    auto * arcs = ggml_mul_mat(c, h, projected);
    auto * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_build_forward_expand(g, arcs);
    if (ggml_graph_compute_with_ctx(c, g, threads) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Arabic graph failed");
    if (state->distance) {
        const auto * distance = static_cast<const float *>(state->distance->data);
        auto * scores = static_cast<float *>(arcs->data);
        for (int dep = 0; dep < n; ++dep)
            for (int head = 0; head < n; ++head)
                scores[dep * n + head] += distance[std::clamp(head - dep, -radius, radius) + radius];
    }
    auto read = [](ggml_tensor * t) {
        auto * p = static_cast<float *>(t->data);
        std::vector<float> v(p, p + ggml_nelements(t));
        for (auto f : v)
            if (!std::isfinite(f)) throw std::runtime_error("nonfinite Arabic score");
        return v;
    };
    Scores result;
    result.hidden = read(h);
    result.labels = read(y);
    result.arcs = read(arcs);
    if (state->pos) state->pos->run(doc, s, result);
    return result;
}
void Context::decode(Doc & d, Sentence s, const Scores & r, bool entities) const {
    const char * legacy = std::getenv("CRISPEMBED_NLP_LEGACY_DECODE");
    decode(d, s, r, entities, legacy && !std::strcmp(legacy, "1"));
}

void Context::decode(Doc & d, Sentence s, const Scores & r, bool entities, bool legacy) const {
    const size_t n = s.end - s.begin;
    if (!n || n > 512 || s.end > d.tokens.size() || r.labels.size() != outputs * n || r.arcs.size() != n * n)
        throw std::invalid_argument("score dimensions");
    size_t root = 0;
    float high = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        auto & t = d.tokens[s.begin + i];
        const float * y = r.labels.data() + i * outputs;
        if (!r.segments.empty()) t.segments = r.segments.at(i);
        if (!r.segment_pos.empty()) t.segment_pos = r.segment_pos.at(i);
        if (!r.pos_tags.empty())
            t.pos = r.pos_tags.at(i);
        else if (t.pos.empty())
            t.pos = tags[best(y, 16)];
        t.dep = relations[1 + best(y + 17, 11)];
        float margin = y[16] - *std::max_element(y + 17, y + 28);
        if (margin > high) {
            high = margin;
            root = i;
        }
        int entity = best(y + 28, 4);
        if (!legacy && state->hebrew_v3) {
            // Fixed on IAHLT development data. Only the outside-class margin changes.
            const int named = 1 + best(y + 29, 3);
            entity = y[28 + named] - y[28] > -2.0f ? named : 0;
        } else if (!legacy && state->arabic_continued) {
            // IAHLT validation margins for PER, LOC and ORG. Row two covers the Arabic X tag.
            constexpr float thresholds[2][3] = { { 0.25f, -0.75f, -0.25f }, { -2.0f, -1.5f, -0.5f } };
            const int named = 1 + best(y + 29, 3);
            entity = y[28 + named] - y[28] > thresholds[t.pos == "X"][named - 1] ? named : 0;
        }
        if (entities && state->ner && entity && t.pos != "PUNCT")
            d.entities.push_back({ t.start, t.end, classes[entity] });
    }
    if (!legacy && state->pos) {
        const auto heads = maximum_tree(r.arcs, n, root);
        for (size_t i = 0; i < n; ++i) d.tokens[s.begin + i].head = int(s.begin + heads[i]);
        if (state->hebrew_library) {
            // A maqaf joining two words attaches to the following word.
            // Reattach only leaves so the tree stays connected and acyclic.
            for (size_t i = 1; i + 1 < n; ++i) {
                auto & mark = d.tokens[s.begin + i];
                if (mark.text != "\u05be" || i == root) continue;
                const auto & left = d.tokens[s.begin + i - 1];
                const auto & right = d.tokens[s.begin + i + 1];
                if (left.end != mark.start || mark.end != right.start || left.pos == "PUNCT" || right.pos == "PUNCT" ||
                    std::find(heads.begin(), heads.end(), i) != heads.end())
                    continue;
                mark.head = int(s.begin + i + 1);
                mark.dep = "punct";
            }
        }
        d.tokens[s.begin + root].dep = "root";
        return;
    }
    // Preserve the v1/v2 decoder and the reproducible v3 comparison path.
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
