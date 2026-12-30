#include "arabic.h"
#include "classical.h"
#include "core/env_gate.h"
#include "context.h"
#include "arabic_morph.h"
#include "diacritizer.h"
#include "core/json_value.h"
#include "core/py_str.h"
#include "core/nfc.h"
#ifdef CRISP_AR_FULL
#include "crispembed.h"
#endif
#include <tuple>
#include <cmath>
#include <stdexcept>
#include <algorithm>

namespace crisparabic {
namespace {
std::string attr(const Analysis & a, const char * k) {
    auto it = a.find(k);
    return it == a.end() ? "" : it->second;
}
std::string upos(const std::string & pos) {
    static const std::map<std::string, std::string> map = {
        { "noun", "NOUN" }, { "noun_prop", "PROPN" }, { "noun_num", "NUM" }, { "verb", "VERB" },     { "adj", "ADJ" },
        { "prep", "ADP" },  { "conj", "CCONJ" },      { "pron", "PRON" },    { "pron_dem", "PRON" }, { "adv", "ADV" },
        { "part", "PART" }, { "conj_sub", "SCONJ" },  { "det", "DET" }
    };
    auto it = map.find(pos);
    return it == map.end() ? "" : it->second;
}
// Compare letter-aligned marks. Camel commonly omits sukun and marks on
// definite articles. An unmarked input carries no vocalization evidence.
using Marks = std::vector<std::pair<size_t, char32_t>>;
Marks marks(const std::string & word) {
    Marks result;
    size_t index = 0;
    for (auto c : py_str::from_utf8(core_nfc::normalize(word))) {
        if (c >= 0x64b && c <= 0x652) {
            if (c != 0x652) result.emplace_back(index, c);
        } else if (c != 0x640 && c != 0x670)
            ++index;
    }
    std::sort(result.begin(), result.end());
    return result;
}
int overlap(const Marks & hint, const Marks & candidate) {
    int n = 0;
    for (const auto & m : hint)
        if (std::binary_search(candidate.begin(), candidate.end(), m)) ++n;
    return n;
}
void analyze(crispembed_ar_morph * m, Token & t, const std::string & marked, bool classical_mode) {
    char *raw = nullptr, error[512] = {};
    size_t size = 0;
    int status = crispembed_ar_morph_analyze(m, t.text.data(), t.text.size(), &raw, &size, error, sizeof(error));
    std::unique_ptr<char, decltype(&crispembed_ar_morph_string_free)> owner(raw, crispembed_ar_morph_string_free);
    if (status || !raw) throw std::runtime_error(error);
    auto json = core_json_value::parse(std::string(raw, size));
    std::tuple<int, bool, bool, bool, int, bool> best;
    auto supplied = marks(t.text), predicted = marks(marked);
    const auto spelling = classical_mode ? classical::bare(t.text) : std::string{};
    for (auto & row : json.a) {
        Analysis a;
        for (auto & kv : row.o)
            if (kv.second.kind == core_json_value::value::string_t) a[kv.first] = kv.second.s;
        auto reading = marks(attr(a, "diac"));
        int agreement = overlap(supplied, reading);
        // Reward matching marks and penalize extra predicted ones, e.g.
        // an otherwise indistinguishable geminated verb.
        // The raw database also supplies interrogative أَلِـ analyses
        // for written ال. Prefer faithful spelling before breaking POS ties.
        const bool faithful = classical_mode && classical::bare(attr(a, "diac")) == spelling;
        const auto pos = attr(a, "pos");
        const bool agrees =
            !t.pos.empty() && (upos(pos) == t.pos || (classical_mode && ((t.pos == "PART" && pos == "part_neg") ||
                                                                         (t.pos == "NOUN" && pos == "noun_quant"))));
        const auto score = std::make_tuple(
            agreement, faithful, agrees, !supplied.empty() && supplied == reading,
            predicted.empty() ? 0 : 2 * overlap(predicted, reading) - int(reading.size()), attr(a, "root") != "NTWS");
        if (t.selected < 0 || score > best) {
            best = score;
            t.selected = int(t.analyses.size());
        }
        t.analyses.push_back(std::move(a));
    }
}
void project(Token & t) {
    if (t.selected < 0) return;
    const auto & a = t.analyses[t.selected];
    t.lemma = attr(a, "lex");
    t.root = attr(a, "root");
    if (t.root == "NTWS" || t.root == "UNK") t.root.clear();
    t.pattern = attr(a, "pattern");
    auto seg = t.segments.empty() ? attr(a, "d3seg") : std::string{};
    for (size_t i = 0; i < seg.size();) {
        auto j = seg.find('_', i);
        auto part = seg.substr(i, j - i);
        if (!part.empty() && part.front() == '+') part.erase(0, 1);
        if (!part.empty() && part.back() == '+') part.pop_back();
        if (!part.empty()) t.segments.push_back(part);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    if (t.pos.empty()) t.pos = upos(attr(a, "pos"));
}
} // namespace

struct Arabic::Impl {
    int threads;
    std::string language;
    std::unique_ptr<Context> context;
    std::unique_ptr<crispembed_ar_morph, decltype(&crispembed_ar_morph_free)> morph{ nullptr,
                                                                                     crispembed_ar_morph_free };
    std::unique_ptr<crispembed_diacritizer, decltype(&crispembed_diacritizer_close)> dia{
        nullptr, crispembed_diacritizer_close
    };
#ifdef CRISP_AR_FULL
    std::unique_ptr<crispembed_context, decltype(&crispembed_free)> enc{ nullptr, crispembed_free };
    std::unique_ptr<void, decltype(&crispembed_ner_free)> ner{ nullptr, crispembed_ner_free };
#endif
    bool external = false, use_classical = false;
    explicit Impl(const Options & o) : threads(o.threads), language(o.language) {
        use_classical = o.classical;
        if (use_classical && (language != "ar" || o.manifest.empty()))
            throw std::invalid_argument("classical needs Arabic morphology");
        if (!supported_language(language)) throw std::invalid_argument("unsupported language");
        if (language != "ar" && !o.manifest.empty()) throw std::invalid_argument("Camel Morph requires Arabic");
        // CRISPEMBED_ARABIC_NLP=0 disables document NLP for all five languages.
        if (core_env::explicitly_off("CRISPEMBED_ARABIC_NLP"))
            throw std::runtime_error("document NLP disabled by CRISPEMBED_ARABIC_NLP");
        if (threads < 1 || threads > 64) throw std::invalid_argument("threads outside 1..64");
        char error[512] = {};
        if (!o.model.empty()) context = std::make_unique<Context>(o.model, language);
        if (o.manifest.empty() != o.sha256.empty()) throw std::invalid_argument("provide both manifest and sha256");
        if (!o.manifest.empty()) {
            morph.reset(crispembed_ar_morph_open(o.manifest.c_str(), o.sha256.c_str(), 0, error, sizeof(error)));
            if (!morph) throw std::runtime_error(error);
        }
        if (!o.diacritizer.empty()) {
            dia.reset(crispembed_diacritizer_open(o.diacritizer.c_str(), threads, error, sizeof(error)));
            if (!dia) throw std::runtime_error(error);
            if (std::string(crispembed_diacritizer_language(dia.get())) != language)
                throw std::invalid_argument("diacritizer language mismatch");
        }
#ifdef CRISP_AR_FULL
        if (!o.encoder.empty()) {
            enc.reset(crispembed_init(o.encoder.c_str(), threads));
            if (!enc) throw std::runtime_error("cannot open encoder");
        }
        if (!o.ner.empty()) {
            ner.reset(crispembed_ner_init(o.ner.c_str(), threads));
            if (!ner) throw std::runtime_error("cannot open NER");
            external = true;
        }
#else
        if (!o.encoder.empty() || !o.ner.empty())
            throw std::invalid_argument("encoder and external NER require the full CrispEmbed target");
#endif
    }
    void enrich(Doc & d) {
#ifdef CRISP_AR_FULL
        if (enc) {
            int n = 0;
            auto * p = crispembed_encode(enc.get(), d.text.c_str(), &n);
            if (!p || n < 1) throw std::runtime_error("embedding failed");
            d.embedding.assign(p, p + n);
            for (float f : d.embedding)
                if (!std::isfinite(f)) throw std::runtime_error("invalid embedding");
        }
        if (ner)
            for (auto s : d.sentences) {
                auto offset = d.tokens[s.begin].start;
                auto text = d.text.substr(offset, d.tokens[s.end - 1].end - offset);
                const char * names[] = { "person", "organization", "location" };
                crispembed_ner_entity * e = nullptr;
                int n = crispembed_ner_extract(ner.get(), text.c_str(), names, 3, 0.5f, &e);
                if (n < 0 || (n && !e)) throw std::runtime_error("NER failed");
                for (int i = 0; i < n; ++i) {
                    auto & v = e[i];
                    if (v.start_char < 0 || v.end_char <= v.start_char || size_t(v.end_char) > text.size() || !v.text ||
                        !v.label || text.substr(v.start_char, v.end_char - v.start_char) != v.text)
                        throw std::runtime_error("unaligned NER output");
                    py_str::from_utf8(v.text);
                    d.entities.push_back({ offset + v.start_char, offset + v.end_char, v.label });
                }
            }
#else
        (void)d;
#endif
    }
};
Arabic::Arabic(const Options & o) : impl(std::make_shared<Impl>(o)) {}
Doc Arabic::process(const std::string & text) {
    Doc d = tokenize(text, impl->language);
    if (d.tokens.empty()) {
        if (impl->dia) d.diacritized = text;
        return d;
    }
    std::vector<std::string> marked(d.tokens.size());
    if (impl->dia) {
        crispembed_diacritizer_result r{};
        std::unique_ptr<crispembed_diacritizer_result, decltype(&crispembed_diacritizer_result_free)> guard(
            &r, crispembed_diacritizer_result_free);
        if (crispembed_diacritizer_restore(impl->dia.get(), text.data(), text.size(),
                                           impl->language == "grc" ? CRISPEMBED_DIACRITIZER_GREEK_SPELLING : 0, &r))
            throw std::runtime_error("diacritization failed");
        d.diacritized.assign(r.text, r.text_length);
        auto m = tokenize(d.diacritized, impl->language);
        if (m.tokens.size() == d.tokens.size())
            for (size_t i = 0; i < m.tokens.size(); ++i)
                if (m.tokens[i].norm == d.tokens[i].norm) marked[i] = m.tokens[i].text;
    }
    std::vector<classical::Choice> choices(impl->use_classical ? d.tokens.size() : 0);
    for (auto s : d.sentences) {
        if (impl->context) {
            auto scores = impl->context->predict(d, s, impl->threads);
            impl->context->decode(d, s, scores, !impl->external);
        }
        if (impl->morph) {
            for (size_t i = s.begin; i < s.end; ++i)
                if (d.tokens[i].arabic) analyze(impl->morph.get(), d.tokens[i], marked[i], impl->use_classical);
            if (impl->use_classical) {
                size_t start = s.begin;
                bool report = false;
                for (size_t i = s.begin; i < s.end; ++i) {
                    const auto & t = d.tokens[i];
                    if (!t.arabic || classical::bare(t.text) != t.text || t.pos == "PUNCT") {
                        classical::rank(d.tokens, start, i, choices, t.text, report);
                        report = t.text == "،" && classical::reported(d.tokens, start, i);
                        start = i + 1;
                    }
                }
                classical::rank(d.tokens, start, s.end, choices, {}, report);
            }
            for (size_t i = s.begin; i < s.end; ++i) {
                auto & t = d.tokens[i];
                if (impl->use_classical && choices[i].index >= 0) {
                    t.selected = choices[i].index;
                    t.classical_rule = choices[i].rule;
                }
                project(t);
            }
        }
    }
    impl->enrich(d);
    return d;
}
} // namespace crisparabic
