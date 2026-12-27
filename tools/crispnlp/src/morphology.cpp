#include "internal.h"
#include "core/py_str.h"
#include "core/unicode_lower.h"
#include <algorithm>
#include <charconv>
#include <tuple>

namespace crispnlp {
using namespace std;
string key(const string & text, const string & language) {
    auto u = py_str::from_utf8(normalize(text, language));
    using namespace core_unicode_lower;
    for (auto & ch : u) {
        auto r = lower_bound(ROWS, ROWS + N_ROWS, ch, [](const Row & a, char32_t b) { return a.cp < b; });
        if (r != ROWS + N_ROWS && r->cp == ch && r->payload < 0x110000) ch = r->payload;
        if (ch == U'ς') ch = U'σ';
    }
    return py_str::to_utf8(u);
}

vector<string> fields(const string & line) {
    vector<string> out;
    size_t i = 0;
    for (;;) {
        auto j = line.find('\t', i);
        out.push_back(line.substr(i, j - i));
        if (j == string::npos) return out;
        i = j + 1;
    }
}

namespace {
size_t number(const string & s) {
    size_t n = 0;
    auto r = from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != errc{} || r.ptr != s.data() + s.size()) throw invalid_argument("invalid integer: " + s);
    return n;
}
struct Example {
    string form, lemma, pos, feats, prev;
};
template <class F> size_t read_rows(istream & in, F visit) {
    string line, prev = "^";
    size_t next = 1, through = 0, count = 0;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            if (through >= next) throw invalid_argument("unfinished multiword token");
            next = 1;
            through = 0;
            prev = "^";
            continue;
        }
        if (line.front() == '#') continue;
        auto f = fields(line);
        if (f.size() != 10 || f[1].empty() || f[2].empty() || f[3].empty() || f[5].empty())
            throw invalid_argument("expected ten CoNLL-U columns");
        auto dash = f[0].find('-');
        if (dash != string::npos) {
            if (number(f[0].substr(0, dash)) != next || through >= next ||
                (through = number(f[0].substr(dash + 1))) <= next)
                throw invalid_argument("bad multiword range");
            prev = "?";
            continue;
        }
        if (f[0].find('.') != string::npos) continue;
        size_t id = number(f[0]);
        if (id != next++) throw invalid_argument("nonconsecutive CoNLL-U IDs");
        if (id <= through) continue;
        if (f[2] != "_" && f[3] != "_" && f[3] != "PUNCT" && f[3] != "SYM") {
            visit(Example{ f[1], f[2], f[3], f[5], prev });
            ++count;
        }
        prev = f[3];
    }
    if (!in.eof() || through >= next || !count) throw invalid_argument("incomplete or empty corpus");
    return count;
}
// Order the backoffs from most specific to least specific. The prefix
// distinguishes a suffix from a whole word of the same length.
vector<string> keys(const u32string & word, const string & pos, const string & prev) {
    const string form = py_str::to_utf8(word);
    vector<string> k{ "C:" + prev + ":" + pos + ":" + form, "W:" + pos + ":" + form };
    for (size_t n = min<size_t>(6, word.size()); n >= 2 && n < word.size() + 1; --n)
        if (n < word.size()) k.push_back("S:" + pos + ":" + py_str::to_utf8(word.substr(word.size() - n)));
    return k;
}
string header(const string & lang) {
    return "CrispNLP-morph-1\t" + lang;
}
} // namespace

void train(const string & lang, istream & input, ostream & model) {
    using Edit = tuple<size_t, string, string>;
    map<string, map<Edit, size_t>> counts;
    auto total = read_rows(input, [&](const Example & e) {
        auto w = py_str::from_utf8(key(e.form, lang)), lemma = py_str::from_utf8(e.lemma);
        size_t common = 0;
        while (common < w.size() && common < lemma.size() && w[common] == lemma[common]) ++common;
        Edit edit{ w.size() - common, py_str::to_utf8(lemma.substr(common)), e.feats };
        for (auto & k : keys(w, e.pos, e.prev)) {
            if (k[0] == 'S' && (common < 2 || w.size() - common > py_str::from_utf8(k.substr(k.rfind(':') + 1)).size()))
                continue;
            ++counts[k][edit];
        }
    });
    model << header(lang) << '\n';
    size_t written = 0;
    for (const auto & [k, v] : counts) {
        auto best = v.begin();
        size_t n = 0;
        for (auto i = v.begin(); i != v.end(); ++i) {
            n += i->second;
            if (i->second > best->second) best = i;
        }
        if (k[0] == 'S' && (best->second < 4 || best->second * 4 < 3 * n)) continue;
        if (k[0] == 'C' && best->second < 2) continue;
        if (best->second * 2 <= n) continue;
        const auto & [remove, append, feats] = best->first;
        model << k << '\t' << remove << '\t' << append << '\t' << feats << '\n';
        ++written;
    }
    if (!written || !total || !model) throw runtime_error("no usable model written");
}
void Morphology::load(istream & in) {
    string line;
    if (!getline(in, line) || line != header(lang)) throw invalid_argument("wrong morphology language or format");
    while (getline(in, line)) {
        auto f = fields(line);
        if (f.size() != 4 || f[0].size() < 3 || string("CWS").find(f[0][0]) == string::npos || f[0][1] != ':' ||
            !rules.emplace(f[0], Rule{ number(f[1]), f[2], f[3] }).second)
            throw invalid_argument("invalid morphology row");
    }
    if (!in.eof() || rules.empty()) throw invalid_argument("empty or incomplete morphology");
}
Reading Morphology::predict(const string & text, const string & pos, const string & prev) const {
    if (rules.empty()) return {};
    auto w = py_str::from_utf8(key(text, lang));
    for (auto & k : keys(w, pos, prev)) {
        auto it = rules.find(k);
        if (it == rules.end()) continue;
        auto & r = it->second;
        if (r.remove > w.size()) throw invalid_argument("invalid edit");
        return { py_str::to_utf8(w.substr(0, w.size() - r.remove)) + r.append,
                 r.feats,
                 k[0] == 'S'   ? "suffix"
                 : k[0] == 'C' ? "context"
                               : "form",
                 {} };
    }
    return {};
}
void evaluate(const string & lang, istream & model, istream & gold, ostream & report) {
    Morphology m(lang);
    m.load(model);
    size_t covered = 0, correct = 0, identity = 0, feats = 0, labeled = 0, joint = 0;
    size_t n = read_rows(gold, [&](const Example & e) {
        Reading r = m.predict(e.form, e.pos, e.prev);
        covered += !r.lemma.empty();
        identity += e.form == e.lemma;
        correct += (r.lemma.empty() ? e.form : r.lemma) == e.lemma;
        if (e.feats != "_") {
            ++labeled;
            feats += r.feats == e.feats;
            joint += r.feats == e.feats && r.lemma == e.lemma;
        }
    });
    report << "language\twords\tcovered\tidentity_correct\tlemma_correct_with_identity\tfeature_targets\tfeatures_"
              "correct\tjoint_correct\n"
           << lang << '\t' << n << '\t' << covered << '\t' << identity << '\t' << correct << '\t' << labeled << '\t'
           << feats << '\t' << joint << '\n';
}
} // namespace crispnlp
