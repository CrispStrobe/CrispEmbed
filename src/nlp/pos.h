#pragma once
#include "context.h"
#include "split.h"
#include "core/nfc.h"
#include "ggml-cpu.h"
#include <unordered_map>
#include <numeric>
#include <algorithm>
#include <cstring>

namespace crispnlp {
// CPU inference for character and sentence LSTMs. Recurrent state is per call.
class Tagger {
    using Vec = std::vector<float>;
    using Words = std::vector<std::string>;
    using Index = std::unordered_map<std::string, size_t>;
    bool compact, strip_hebrew_accents, restore_hebrew_accents, strip_hebrew_vowels, expose_component_pos;
    Splitter splitter;
    Words tags, hebrew_names;
    float hebrew_name_margin = 0;
    size_t propn_index = 0;
    Index chars, words, pre;
    std::unordered_map<char32_t, std::string> lower;
    std::unordered_map<std::string, ggml_tensor *> tensors;

    static Words strings(gguf_context * meta, const std::string & name) {
        auto k = gguf_find_key(meta, ("pos." + name).c_str());
        if (k < 0 || gguf_get_kv_type(meta, k) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, k) != GGUF_TYPE_STRING ||
            gguf_get_arr_n(meta, k) < 5 || gguf_get_arr_n(meta, k) > 1000000)
            throw std::runtime_error("invalid POS vocabulary " + name);
        Words out;
        for (size_t i = 0; i < gguf_get_arr_n(meta, k); ++i) out.emplace_back(gguf_get_arr_str(meta, k, i));
        return out;
    }
    bool hebrew_name(const std::string & text) const {
        std::u32string bare;
        for (auto c : py_str::from_utf8(text)) {
            if (c >= 0x05d0 && c <= 0x05ea)
                bare.push_back(c);
            else if (!is_hebrew_point(c))
                return false;
        }
        return !bare.empty() &&
               (std::binary_search(hebrew_names.begin(), hebrew_names.end(), core_nfc::normalize(text)) ||
                std::binary_search(hebrew_names.begin(), hebrew_names.end(), py_str::to_utf8(bare)));
    }
    static bool is_hebrew_accent(char32_t c) { return c >= 0x0591 && c <= 0x05af; }
    static bool is_hebrew_point(char32_t c) {
        return (c >= 0x05b0 && c <= 0x05bd) || c == 0x05bf || c == 0x05c1 || c == 0x05c2 || c == 0x05c4 ||
               c == 0x05c5 || c == 0x05c7;
    }
    bool ignore_hebrew_mark(char32_t c) const {
        return is_hebrew_accent(c) || (strip_hebrew_vowels && is_hebrew_point(c));
    }
    bool restore_marks(const std::string & original, Words & parts) const {
        const auto text = py_str::from_utf8(original);
        size_t cursor = 0;
        const auto skip_marks = [&] {
            while (cursor < text.size() && ignore_hebrew_mark(text[cursor])) ++cursor;
        };
        Words restored;
        for (const auto & part : parts) {
            const auto start = cursor;
            for (char32_t c : py_str::from_utf8(part)) {
                skip_marks();
                if (cursor == text.size() || text[cursor++] != c) return false;
            }
            skip_marks();
            restored.push_back(py_str::to_utf8(text.substr(start, cursor - start)));
        }
        if (cursor != text.size()) return false;
        parts.swap(restored);
        return true;
    }
    static size_t id(const Index & v, const std::string & s) {
        auto it = v.find(s);
        return it == v.end() ? 1 : it->second;
    }
    static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
    static void append(Vec & a, const Vec & b) { a.insert(a.end(), b.begin(), b.end()); }
    Vec row(const std::string & name, size_t i = 0) const {
        auto * t = tensors.at(name);
        if (i >= size_t(t->ne[1])) throw std::out_of_range(name);
        auto * p = static_cast<const uint8_t *>(t->data) + i * t->nb[1];
        if (t->type == GGML_TYPE_F32) {
            auto * f = reinterpret_cast<const float *>(p);
            return Vec(f, f + t->ne[0]);
        }
        Vec out(t->ne[0]);
        ggml_get_type_traits(t->type)->to_float(p, out.data(), t->ne[0]);
        return out;
    }
    Vec linear(const std::string & name, Vec x) const {
        auto * w = tensors.at(name + ".weight");
        auto b = tensors.find(name + ".bias");
        Vec y = b == tensors.end() ? Vec(w->ne[1]) : row(b->first);
        x.resize(w->ne[0]);
        auto * traits = ggml_get_type_traits_cpu(w->type);
        auto type = traits->vec_dot_type;
        Vec scratch;
        const void * input = x.data();
        if (type != GGML_TYPE_F32) {
            scratch.resize((ggml_row_size(type, w->ne[0]) + 3) / 4);
            ggml_get_type_traits_cpu(type)->from_float(x.data(), scratch.data(), w->ne[0]);
            input = scratch.data();
        }
        for (size_t i = 0; i < y.size(); ++i) {
            float v;
            traits->vec_dot(int(w->ne[0]), &v, 0, static_cast<const uint8_t *>(w->data) + i * w->nb[1], 0, input, 0, 1);
            y[i] += v;
        }
        return y;
    }
    void step(const std::string & name, Vec x, Vec & h, Vec & c) const {
        append(x, h);
        auto g = linear(name, std::move(x));
        const size_t n = h.size();
        for (size_t i = 0; i < n; ++i) {
            c[i] = sigmoid(g[i + n]) * c[i] + sigmoid(g[i]) * std::tanh(g[i + 2 * n]);
            h[i] = sigmoid(g[i + 3 * n]) * std::tanh(c[i]);
        }
    }
    Vec embed(const std::string & s) const {
        auto h = row("chars.h"), c = row("chars.c"), attn = row("attn");
        Vec pool(h.size());
        std::string key;
        auto units = py_str::from_utf8(s);
        if (units.size() > 512) throw std::length_error("POS word exceeds 512 characters");
        for (auto u : units) {
            std::string letter;
            py_str::append_utf8(letter, u);
            auto it = lower.find(u);
            key += it == lower.end() ? letter : it->second;
            auto x = row("char.weight", id(chars, letter));
            x.resize(compact ? 32 : 100);
            step("chars", std::move(x), h, c);
            float a = sigmoid(std::inner_product(h.begin(), h.end(), attn.begin(), 0.f));
            for (size_t i = 0; i < h.size(); ++i) pool[i] += a * h[i];
        }
        auto x = row("word.weight", id(words, key));
        if (!compact) {
            x.resize(75);
            append(x, row("pre.weight", id(pre, key)));
            x.resize(200);
        }
        append(x, linear("trans", std::move(pool)));
        return x;
    }

public:
    Tagger(gguf_context * meta, ggml_context * raw, bool strip_accents = false, bool restore_parts = false,
           bool strip_vowels = false, bool arabic_components = false)
        : compact(gguf_find_key(meta, "pos.training_sha256") >= 0), strip_hebrew_accents(strip_accents),
          restore_hebrew_accents(restore_parts), strip_hebrew_vowels(strip_vowels),
          expose_component_pos(restore_parts || arabic_components), splitter(meta, raw), tags(strings(meta, "upos")) {
        if (tags.size() > 64) throw std::runtime_error("invalid POS classes");
        const auto names_key = gguf_find_key(meta, "pos.hebrew_name_forms");
        if (names_key >= 0) {
            const auto margin_key = gguf_find_key(meta, "pos.hebrew_name_margin");
            const auto tag = tags.size() > 4 ? std::find(tags.begin() + 4, tags.end(), "PROPN") : tags.end();
            if (!strip_hebrew_accents || tag == tags.end() || margin_key < 0 ||
                gguf_get_kv_type(meta, margin_key) != GGUF_TYPE_FLOAT32 ||
                gguf_get_kv_type(meta, names_key) != GGUF_TYPE_ARRAY || gguf_get_arr_n(meta, names_key) > 5000)
                throw std::runtime_error("invalid Biblical Hebrew name metadata");
            hebrew_name_margin = gguf_get_val_f32(meta, margin_key);
            if (!(hebrew_name_margin > 0 && hebrew_name_margin <= 8))
                throw std::runtime_error("invalid Biblical Hebrew name margin");
            hebrew_names = strings(meta, "hebrew_name_forms");
            if (!std::is_sorted(hebrew_names.begin(), hebrew_names.end()))
                throw std::runtime_error("unsorted Biblical Hebrew name list");
            propn_index = size_t(tag - tags.begin());
        }
        for (auto & s : strings(meta, "lower")) {
            auto u = py_str::from_utf8(s);
            if (u.size() < 2) throw std::runtime_error("invalid lowercase map");
            lower[u.front()] = py_str::to_utf8(u.substr(1));
        }
        auto check = [&](std::string name, int64_t width, int64_t rows = 0) {
            auto * t = ggml_get_tensor(raw, ("pos." + name).c_str());
            if (!t || t->ne[0] != (rows ? (width + 31) / 32 * 32 : width) || t->ne[1] != (rows ? rows : 1) ||
                t->ne[2] != 1 || t->ne[3] != 1 ||
                (t->type != GGML_TYPE_F32 &&
                 (!rows || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_0))))
                throw std::runtime_error("invalid POS tensor " + name);
            auto * traits = ggml_get_type_traits_cpu(t->type);
            if (!traits || !traits->vec_dot ||
                (traits->vec_dot_type != GGML_TYPE_F32 &&
                 !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float) ||
                (t->type != GGML_TYPE_F32 && !ggml_get_type_traits(t->type)->to_float))
                throw std::runtime_error("unsupported ggml POS kernel");
            tensors[name] = t;
        };
        auto vocab = [&](Index & idx, std::string name, int width) {
            auto list = strings(meta, name);
            check(name + ".weight", width, list.size());
            for (size_t i = 0; i < list.size(); ++i) idx[list[i]] = i;
        };
        vocab(chars, "char", compact ? 32 : 100);
        vocab(words, "word", compact ? 64 : 75);
        if (!compact) vocab(pre, "pre", 125);
        auto affine = [&](std::string name, int in, int out) {
            check(name + ".weight", in, out);
            check(name + ".bias", out);
        };
        auto cell = [&](std::string name, int in, int hidden) {
            affine(name, in + hidden, hidden * 4);
            check(name + ".h", hidden);
            check(name + ".c", hidden);
        };
        const int ch = compact ? 96 : 400, width = compact ? 256 : 400;
        cell("chars", compact ? 32 : 100, ch);
        check("attn", ch);
        check("trans.weight", ch, compact ? 128 : 125);
        for (int i = 0; i < 2; ++i) {
            auto l = std::to_string(i);
            int in = i ? width : (compact ? 192 : 325);
            cell("l" + l + "_0", in, width / 2);
            cell("l" + l + "_1", in, width / 2);
            affine("gate" + l, in, width);
            affine("highway" + l, in, width);
        }
        affine("upos_hid", width, width);
        affine("upos_clf", width, int(tags.size()));
    }
    struct Expansion {
        Words surface, expanded;
        std::vector<size_t> indices;
        std::vector<Words> segments;

        bool operator==(const Expansion & other) const {
            return surface == other.surface && expanded == other.expanded && indices == other.indices &&
                   segments == other.segments;
        }
    };
    using Embeddings = std::unordered_map<std::string, Vec>;

    bool same_pos_parameters(const Tagger & other) const {
        if (compact != other.compact || strip_hebrew_accents != other.strip_hebrew_accents ||
            restore_hebrew_accents != other.restore_hebrew_accents ||
            strip_hebrew_vowels != other.strip_hebrew_vowels || expose_component_pos != other.expose_component_pos ||
            tags != other.tags || lower != other.lower || chars != other.chars || words != other.words ||
            pre != other.pre || hebrew_names != other.hebrew_names || hebrew_name_margin != other.hebrew_name_margin ||
            propn_index != other.propn_index || tensors.size() != other.tensors.size())
            return false;
        for (const auto & [name, tensor] : tensors) {
            const auto found = other.tensors.find(name);
            if (found == other.tensors.end()) return false;
            const auto * match = found->second;
            if (tensor->type != match->type || !ggml_are_same_shape(tensor, match) ||
                std::memcmp(tensor->data, match->data, ggml_nbytes(tensor)) != 0)
                return false;
        }
        return true;
    }

    Expansion prepare(const crisparabic::Doc & doc, crisparabic::Sentence s, bool compatible_only = false) const {
        Expansion result;
        auto & surface = result.surface;
        for (size_t i = s.begin; i < s.end; ++i) {
            surface.push_back(doc.tokens[i].text);
            if (!strip_hebrew_accents && !strip_hebrew_vowels) continue;
            // The token and its byte offsets remain in the original document.
            auto u = py_str::from_utf8(surface.back());
            if (!std::any_of(u.begin(), u.end(), [](char32_t c) { return c >= 0x05d0 && c <= 0x05ea; })) continue;
            auto last = std::remove_if(u.begin(), u.end(), [&](char32_t c) { return ignore_hebrew_mark(c); });
            if (last != u.end()) {
                u.erase(last, u.end());
                surface.back() = py_str::to_utf8(u);
            }
        }
        splitter.expand(surface, result.expanded, result.indices, &result.segments, compatible_only);
        return result;
    }

    void run(const crisparabic::Doc & doc, crisparabic::Sentence s, crisparabic::Scores & out,
             std::vector<crisparabic::PosSpan> * spans = nullptr, std::vector<crisparabic::PosTrace> * trace = nullptr,
             crisparabic::PosActivations * activations = nullptr) const {
        run_expanded(doc, s, prepare(doc, s), out, spans, trace, activations);
    }

    void run_expanded(const crisparabic::Doc & doc, crisparabic::Sentence s, Expansion expansion,
                      crisparabic::Scores & out, std::vector<crisparabic::PosSpan> * spans,
                      std::vector<crisparabic::PosTrace> * trace, crisparabic::PosActivations * activations,
                      Embeddings * shared_embeddings = nullptr) const {
        const auto & surface = expansion.surface;
        const auto & expanded = expansion.expanded;
        auto & indices = expansion.indices;
        out.segments = std::move(expansion.segments);
        if (restore_hebrew_accents || strip_hebrew_vowels) {
            for (size_t j = 0; j < out.segments.size(); ++j) {
                const auto & original = doc.tokens.at(s.begin + j).text;
                auto & parts = out.segments[j];
                if (parts.empty() || original == surface[j]) continue;
                // Keep the internal part count when computing component spans.
                if (!restore_marks(original, parts) && strip_hebrew_vowels && !spans && !trace &&
                    !restore_hebrew_accents)
                    parts.clear();
            }
        }
        std::vector<Vec> x;
        if (shared_embeddings) {
            for (const auto & word : expanded) {
                auto found = shared_embeddings->find(word);
                if (found == shared_embeddings->end()) found = shared_embeddings->emplace(word, embed(word)).first;
                x.push_back(found->second);
            }
        } else {
            std::unordered_map<std::string, size_t> cache;
            for (const auto & word : expanded) {
                auto hit = cache.emplace(word, x.size());
                x.push_back(hit.second ? embed(word) : x[hit.first->second]);
            }
        }
        for (int layer = 0; layer < 2; ++layer) {
            auto l = std::to_string(layer);
            std::vector<Vec> y(x.size());
            for (int reverse = 0; reverse < 2; ++reverse) {
                auto name = "l" + l + "_" + std::to_string(reverse);
                auto h = row(name + ".h"), c = row(name + ".c");
                for (size_t t = 0; t < x.size(); ++t) {
                    size_t i = reverse ? x.size() - 1 - t : t;
                    step(name, x[i], h, c);
                    append(y[i], h);
                }
            }
            for (size_t i = 0; i < x.size(); ++i) {
                auto g = linear("gate" + l, x[i]), r = linear("highway" + l, x[i]);
                for (size_t j = 0; j < g.size(); ++j) y[i][j] += sigmoid(g[j]) * std::tanh(r[j]);
            }
            x.swap(y);
        }
        auto pos_hidden = [&](size_t i) {
            auto h = linear("upos_hid", x.at(i));
            for (float & v : h) v = std::max(v, 0.f);
            return h;
        };
        if (activations) {
            for (size_t i = 0; i < x.size(); ++i) {
                auto h = pos_hidden(i);
                append(activations->hidden, h);
                append(activations->logits, linear("upos_clf", std::move(h)));
            }
            activations->representatives = std::move(indices);
            return;
        }
        auto classify = [&](size_t i, const std::string * word, bool collect = false) {
            auto scores = linear("upos_clf", pos_hidden(i));
            for (float v : scores)
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite POS score");
            if (collect) append(out.pos_logits, scores);
            // The biblical projection omits punctuation. Keep standalone
            // maqaf, paseq and sof pasuq out of the stem classes.
            if (strip_hebrew_accents && (expanded[i] == "\u05be" || expanded[i] == "\u05c0" || expanded[i] == "\u05c3"))
                return std::string("PUNCT");
            const auto best = std::max_element(scores.begin() + 4, scores.end());
            if (!hebrew_names.empty() && word && *best - scores[propn_index] <= hebrew_name_margin &&
                hebrew_name(*word))
                return tags[propn_index];
            return tags[best - scores.begin()];
        };
        if (!spans && !trace) {
            for (size_t j = 0; j < indices.size(); ++j) out.pos_tags.push_back(classify(indices[j], &surface[j], true));
            if (!expose_component_pos) return;
            out.segment_pos.resize(indices.size());
        }
        // Keep the original surface and its predicted representative for nonliteral edits.
        size_t first = 0;
        const Words empty;
        for (size_t j = 0; j < indices.size(); ++j) {
            const auto & token = doc.tokens.at(s.begin + j);
            const auto & parts = out.segments.empty() ? empty : out.segments.at(j);
            const bool literal = crisparabic::literal_split(token, parts);
            if (trace) {
                auto & row = trace->emplace_back();
                row.representative = indices[j] - first;
                row.literal = literal;
                const size_t count = parts.empty() ? 1 : parts.size();
                for (size_t k = 0; k < count; ++k) {
                    row.forms.push_back(literal ? parts[k] : expanded.at(first + k));
                    row.tags.push_back(classify(first + k, k == row.representative ? &surface[j] : nullptr));
                }
                row.surface = { token.start, token.end, row.tags.at(row.representative) };
            } else if (literal) {
                size_t start = token.start;
                for (size_t k = 0; k < parts.size(); ++k) {
                    const size_t end = start + parts[k].size();
                    if (spans) {
                        spans->push_back(
                            { start, end, classify(first + k, first + k == indices[j] ? &surface[j] : nullptr) });
                    } else {
                        out.segment_pos[j].push_back(first + k == indices[j] ? out.pos_tags[j]
                                                                             : classify(first + k, nullptr));
                    }
                    start = end;
                }
            } else if (spans) {
                spans->push_back({ token.start, token.end, classify(indices[j], &surface[j]) });
            }
            first += parts.empty() ? 1 : parts.size();
        }
    }
};
} // namespace crispnlp
