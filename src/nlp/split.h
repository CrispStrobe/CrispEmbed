#pragma once

// Joint surface edits and representative prediction. Mirrors tools/nlp/train_split.py.
// The caller owns the unquantized model tensors for this object's lifetime.
#include "core/py_str.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crispnlp {
class Splitter {
    static constexpr size_t width = 32, buckets = 32768, limit = 512;
    struct Rule {
        std::string left, right, before, after;
        size_t representative;
    };
    std::vector<Rule> rules;
    const float *table = nullptr, *head = nullptr, *bias = nullptr;
    float margin = 0;

    static Rule parse(const std::string & encoded) {
        if (encoded.size() > 1024) throw std::runtime_error("oversize split rule");
        std::array<std::string, 4> fields;
        size_t begin = 0;
        for (auto & field : fields) {
            const size_t tab = encoded.find('\t', begin);
            if (tab == std::string::npos) throw std::runtime_error("invalid split rule");
            field = encoded.substr(begin, tab - begin);
            for (auto c : py_str::from_utf8(field))
                if (c != U' ' && py_str::isspace(c)) throw std::runtime_error("invalid split whitespace");
            begin = tab + 1;
        }
        // Validate the expansion using a nonempty stand-in for the copied stem.
        const std::string sample = fields[2] + "*" + fields[3];
        const size_t n = 1 + std::count(sample.begin(), sample.end(), ' ');
        if (fields[0].find(' ') != std::string::npos || fields[1].find(' ') != std::string::npos ||
            sample.front() == ' ' || sample.back() == ' ' || sample.find("  ") != std::string::npos || n > 8 ||
            encoded.size() != begin + 1 || encoded[begin] < '0' || encoded[begin] > '7' ||
            size_t(encoded[begin] - '0') >= n)
            throw std::runtime_error("invalid split representative or boundaries");
        return { fields[0], fields[1], fields[2], fields[3], size_t(encoded[begin] - '0') };
    }

    static bool applies(const std::string & word, const Rule & rule) {
        return rule.left.size() + rule.right.size() < word.size() &&
               word.compare(0, rule.left.size(), rule.left) == 0 &&
               word.compare(word.size() - rule.right.size(), rule.right.size(), rule.right) == 0;
    }

    size_t classify(const std::vector<std::string> & words, size_t i, bool compatible_only) const {
        const auto & w = words[i];
        if (w.empty() || w.size() > 256) return 0;
        auto u = py_str::from_utf8(w);
        if (u.size() > 64) return 0;
        const std::string p = i ? words[i - 1] : "^";
        const std::string n = i + 1 < words.size() ? words[i + 1] : "$";
        std::array<float, width> x{};
        auto add = [&](const std::string & feature) {
            uint32_t h = 2166136261u;
            for (unsigned char c : feature) h = (h ^ c) * 16777619u;
            const float * row = table + (1 + h % (buckets - 1)) * width;
            for (size_t j = 0; j < width; ++j) x[j] += row[j];
        };
        auto prefix = [](const py_str::u32 & text, size_t k) { return py_str::to_utf8(text.substr(0, k)); };
        auto suffix = [](const py_str::u32 & text, size_t k) {
            return py_str::to_utf8(text.substr(text.size() - std::min(k, text.size())));
        };
        add("w" + w);
        add("l" + std::to_string(std::min<size_t>(10, u.size())));
        add("p" + p);
        add("n" + n);
        add("P" + suffix(py_str::from_utf8(p), 2));
        add("N" + prefix(py_str::from_utf8(n), 2));
        add("x" + prefix(u, 1) + suffix(u, 1));
        add("y" + prefix(u, 2) + suffix(u, 2));
        for (size_t k = 1; k <= 4 && k <= u.size(); ++k) {
            add("a" + prefix(u, k));
            add("z" + suffix(u, k));
        }
        for (float & v : x) v = std::tanh(v);
        float best = -std::numeric_limits<float>::infinity(), second = best;
        size_t label = 0;
        for (size_t k = 0; k <= rules.size(); ++k) {
            if (compatible_only && k && !applies(w, rules[k - 1])) continue;
            float score = bias[k];
            for (size_t j = 0; j < width; ++j) score += x[j] * head[k * width + j];
            if (!std::isfinite(score)) throw std::runtime_error("nonfinite split score");
            if (score > best) {
                second = best;
                best = score;
                label = k;
            } else if (score > second) {
                second = score;
            }
        }
        return best - second >= margin ? label : 0;
    }

public:
    Splitter(gguf_context * meta, ggml_context * raw) {
        if (!meta) return;
        const auto key = gguf_find_key(meta, "split.rules");
        if (key < 0) return;
        const auto cutoff = gguf_find_key(meta, "split.margin");
        if (!raw || gguf_get_kv_type(meta, key) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(meta, key) != GGUF_TYPE_STRING || cutoff < 0 ||
            gguf_get_kv_type(meta, cutoff) != GGUF_TYPE_FLOAT32)
            throw std::runtime_error("invalid split metadata");
        margin = gguf_get_val_f32(meta, cutoff);
        const size_t count = gguf_get_arr_n(meta, key);
        if (!count || count > 255 || !std::isfinite(margin) || margin < 0)
            throw std::runtime_error("invalid split dimensions or margin");
        for (size_t i = 0; i < count; ++i) rules.push_back(parse(gguf_get_arr_str(meta, key, i)));
        auto matrix = [&](const char * name, size_t columns, size_t rows) {
            const auto * t = ggml_get_tensor(raw, name);
            // Read the flat CPU buffers and the original row-major F32 matrices.
            const bool shape = t && ((t->ne[0] == int64_t(columns * rows) && t->ne[1] == 1) ||
                                     (t->ne[0] == int64_t(columns) && t->ne[1] == int64_t(rows)));
            if (!shape || !t->data || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2] != 1 ||
                t->ne[3] != 1)
                throw std::runtime_error(std::string("invalid split tensor: ") + name);
            return static_cast<const float *>(t->data);
        };
        table = matrix("split.table", width, buckets);
        head = matrix("split.head", width, count + 1);
        bias = matrix("split.bias", count + 1, 1);
    }

    void expand(const std::vector<std::string> & words, std::vector<std::string> & expanded,
                std::vector<size_t> & indices, std::vector<std::vector<std::string>> * segments = nullptr,
                bool compatible_only = false) const {
        if (words.size() > limit) throw std::length_error("too many surface tokens");
        expanded.clear();
        indices.clear();
        if (segments) {
            segments->clear();
            if (!rules.empty()) segments->resize(words.size());
        }
        for (size_t i = 0; i < words.size(); ++i) {
            const auto & w = words[i];
            const size_t label = rules.empty() ? 0 : classify(words, i, compatible_only);
            if (label) {
                const auto & r = rules[label - 1];
                const size_t trim = r.left.size() + r.right.size();
                if (applies(w, r)) {
                    const std::string text = r.before + w.substr(r.left.size(), w.size() - trim) + r.after;
                    // Reserve one slot for each remaining surface before accepting a split.
                    const size_t extra = std::count(text.begin(), text.end(), ' ');
                    if (expanded.size() + extra + words.size() - i <= limit) {
                        indices.push_back(expanded.size() + r.representative);
                        const size_t first = expanded.size();
                        for (size_t begin = 0;;) {
                            const size_t space = text.find(' ', begin);
                            expanded.push_back(text.substr(begin, space - begin));
                            if (space == std::string::npos) break;
                            begin = space + 1;
                        }
                        if (segments && extra) (*segments)[i].assign(expanded.begin() + first, expanded.end());
                        continue;
                    }
                }
            }
            indices.push_back(expanded.size());
            expanded.push_back(w);
        }
    }
};
} // namespace crispnlp
