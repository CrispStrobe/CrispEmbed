#include "internal.h"
#include "core/json.h"
#include "core/env_gate.h"
#include <algorithm>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
string quote(const string & s) {
    return "\"" + core_json::json_escape_strict(s) + "\"";
}
string present(const string & s) {
    return s.empty() ? "_" : s;
}
struct Trie {
    map<string, Trie> next;
    string label;
};
} // namespace
struct Analyzer::Impl {
    string lang;
    Pipeline pipeline;
    Morphology morph;
    Inflections inflections;
    Trie ruler;
    explicit Impl(const Config & cfg) : lang(cfg.runtime.language), pipeline(cfg.runtime), morph(lang) {
        if (core_env::explicitly_off("CRISPNLP_EXTENSIONS")) return;
        if (!cfg.morphology.empty()) {
            auto input = open_file(cfg.morphology);
            morph.load(input);
        }
        if (!cfg.inflections.empty()) inflections.load(cfg.inflections, lang);
        if (!cfg.entities.empty()) {
            auto input = open_file(cfg.entities);
            string line;
            while (getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                auto row = fields(line);
                if (row.size() != 3 || !supported_language(row[0]) || row[1].empty())
                    throw invalid_argument("invalid entity rule");
                if (row[0] != lang) continue;
                auto phrase = tokenize(row[2], lang);
                if (phrase.sentences.size() != 1) throw invalid_argument("entity must be one nonempty phrase");
                auto node = &ruler;
                for (auto & t : phrase.tokens) node = &node->next[key(t.text, lang)];
                if (!node->label.empty() && node->label != row[1]) throw invalid_argument("conflicting entity labels");
                node->label = row[1];
            }
            if (!input.eof()) throw runtime_error("cannot read entity rules");
        }
    }
    void enrich(Document & out) const {
        auto & doc = out.native;
        auto & tokens = doc.tokens;
        vector<string> forms;
        for (auto & t : tokens) forms.push_back(key(t.text, lang));
        out.children.resize(tokens.size());
        for (auto s : doc.sentences) {
            for (size_t i = s.begin; i < s.end; ++i) {
                auto & t = tokens[i];
                auto r = morph.predict(t.text, t.pos, i == s.begin ? "^" : tokens[i - 1].pos);
                r.candidates = inflections.lookup(forms[i]);
                if (!t.lemma.empty()) {
                    if (t.lemma != r.lemma) r.feats.clear();
                    r.lemma = t.lemma;
                    r.source = "native";
                } else if (r.lemma.empty() && r.candidates.size() == 1) {
                    r.lemma = r.candidates.front();
                    r.source = "inflection";
                }
                out.readings.push_back(move(r));
                if (t.head >= 0 && size_t(t.head) != i) out.children.at(t.head).push_back(i);
            }
            // Longest match at the leftmost start, bounded by the sentence.
            for (size_t i = s.begin; i < s.end;) {
                const Trie * node = &ruler;
                Span match{ i, i, {} };
                for (size_t j = i; j < s.end; ++j) {
                    auto it = node->next.find(forms[j]);
                    if (it == node->next.end()) break;
                    node = &it->second;
                    if (!node->label.empty()) match = { i, j + 1, node->label };
                }
                if (match.end > i) {
                    out.entities.push_back(match);
                    i = match.end;
                } else
                    ++i;
            }
            for (size_t i = s.begin; i < s.end; ++i) {
                auto & t = tokens[i];
                if (t.pos != "NOUN" && t.pos != "PROPN") continue;
                auto modifier = [&](size_t j) {
                    const auto & m = tokens[j];
                    return m.head == int(i) && (m.pos == "ADJ" || m.pos == "DET" || m.pos == "NUM");
                };
                size_t a = i, b = i + 1;
                while (a > s.begin && modifier(a - 1)) --a;
                while (b < s.end && modifier(b)) ++b;
                out.noun_chunks.push_back({ a, b, "NP" });
            }
        }
        // Native predictions stay in the original document, including ones
        // overridden by an explicit phrase rule.
        vector<bool> occupied(tokens.size());
        for (auto & s : out.entities) fill(occupied.begin() + s.begin, occupied.begin() + s.end, true);
        for (auto & e : doc.entities) {
            auto a = lower_bound(tokens.begin(), tokens.end(), e.start, [](auto & t, size_t p) { return t.start < p; });
            auto b = lower_bound(tokens.begin(), tokens.end(), e.end, [](auto & t, size_t p) { return t.end < p; });
            if (a == tokens.end() || b == tokens.end() || b < a || a->start != e.start || b->end != e.end) continue;
            size_t i = a - tokens.begin(), j = b - tokens.begin() + 1;
            if (find(occupied.begin() + i, occupied.begin() + j, true) == occupied.begin() + j)
                out.entities.push_back({ i, j, e.label });
        }
        sort(out.entities.begin(), out.entities.end(), [](auto & a, auto & b) { return a.begin < b.begin; });
    }
};
Analyzer::Analyzer(const Config & cfg) : impl(make_unique<Impl>(cfg)) {}
Analyzer::~Analyzer() = default;
Document Analyzer::process(const string & text) {
    Document doc;
    doc.native = impl->pipeline.process(text);
    impl->enrich(doc);
    return doc;
}

string Document::json() const {
    ostringstream out;
    out << "{\"native\":" << native.json() << ",\"readings\":[";
    bool comma = false;
    for (auto & r : readings) {
        if (comma) out << ',';
        comma = true;
        out << "{\"lemma\":" << quote(r.lemma) << ",\"feats\":" << quote(r.feats) << ",\"source\":" << quote(r.source)
            << ",\"candidates\":[";
        for (size_t i = 0; i < r.candidates.size(); ++i) out << (i ? "," : "") << quote(r.candidates[i]);
        out << "]}";
    }
    auto spans = [&](const vector<Span> & rows) {
        bool sep = false;
        for (auto & s : rows) {
            if (sep) out << ',';
            sep = true;
            out << "{\"begin\":" << s.begin << ",\"end\":" << s.end
                << ",\"start_byte\":" << native.tokens.at(s.begin).start
                << ",\"end_byte\":" << native.tokens.at(s.end - 1).end << ",\"label\":" << quote(s.label) << "}";
        }
    };
    out << "],\"entities\":[";
    spans(entities);
    out << "],\"noun_chunks\":[";
    spans(noun_chunks);
    out << "]}";
    return out.str();
}
string Document::conllu() const {
    ostringstream out;
    size_t number = 0;
    for (auto s : native.sentences) {
        out << "# sent_id = " << ++number << '\n';
        for (size_t i = s.begin; i < s.end; ++i) {
            auto & t = native.tokens[i];
            auto & r = readings.at(i);
            string head = "_";
            if (t.head >= 0) {
                if (size_t(t.head) < s.begin || size_t(t.head) >= s.end) throw logic_error("cross-sentence head");
                head = t.head == int(i) ? "0" : to_string(size_t(t.head) - s.begin + 1);
            }
            out << i - s.begin + 1 << '\t' << t.text << '\t' << present(r.lemma) << '\t' << present(t.pos) << "\t_\t"
                << present(r.feats) << '\t' << head << '\t' << (t.dep == "other" ? "dep" : present(t.dep))
                << "\t_\tStartByte=" << t.start << "|EndByte=" << t.end;
            if (i + 1 < native.tokens.size() && native.tokens[i + 1].start == t.end) out << "|SpaceAfter=No";
            out << '\n';
        }
        out << '\n';
    }
    return out.str();
}
} // namespace crispnlp
