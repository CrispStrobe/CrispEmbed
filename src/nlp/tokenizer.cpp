#include "arabic.h"
#include "latin.h"
#include <string_view>
#include "core/nfc.h"
#include "core/py_str.h"
#include "core/unicode_categ.h"
#include "core/json.h"
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace crisparabic {
static bool ar(char32_t c) {
    return (c >= 0x600 && c <= 0x6ff) || (c >= 0x750 && c <= 0x77f) || (c >= 0x870 && c <= 0x8ff) ||
           (c >= 0xfb50 && c <= 0xfdff) || (c >= 0xfe70 && c <= 0xfefc);
}
static bool mark(char32_t c) {
    return core_unicode::category(c) == core_unicode::CAT_M;
}
bool supported_language(const std::string & language) {
    return language == "ar" || language == "grc" || language == "he" || language == "la" || language == "fa";
}
std::string normalize(const std::string & text, const std::string & language) {
    if (!supported_language(language)) throw std::invalid_argument("unsupported language");
    if (language == "la") return plain_latin(text);
    if (language != "ar") {
        auto nfc = core_nfc::normalize(text);
        if (language != "fa") return nfc;
        auto u = py_str::from_utf8(nfc);
        for (auto & c : u) {
            if (c == U'ي') c = U'ی';
            if (c == U'ك') c = U'ک';
        }
        return py_str::to_utf8(u);
    }
    std::string out;
    for (auto c : py_str::from_utf8(core_nfc::normalize(text))) {
        if (c == 0x640 || (ar(c) && mark(c))) continue;
        if (c == U'أ' || c == U'إ' || c == U'آ' || c == U'ٱ') c = U'ا';
        if (c == U'ى') c = U'ي';
        if (c >= 0x660 && c <= 0x669) c -= 0x660 - 48;
        if (c >= 0x6f0 && c <= 0x6f9) c -= 0x6f0 - 48;
        if (c >= 0xfef5 && c <= 0xfefc) {
            out += "لا";
            continue;
        }
        py_str::append_utf8(out, c);
    }
    return out;
}

Doc tokenize(const std::string & text, const std::string & language) {
    if (!supported_language(language)) throw std::invalid_argument("unsupported language");
    if (text.find('\0') != std::string::npos) throw std::invalid_argument("embedded NUL");
    auto s = py_str::from_utf8(text);
    Doc doc;
    doc.text = text;
    size_t first = 0, byte = 0;
    bool pending = false, newline = false;
    auto finish = [&]() {
        if (first < doc.tokens.size()) doc.sentences.push_back({ first, doc.tokens.size() });
        first = doc.tokens.size();
        pending = newline = false;
    };
    for (size_t i = 0; i < s.size();) {
        auto c = s[i];
        if (py_str::isspace(c)) {
            newline |= c == '\n' || c == '\r' || c == 0x2028 || c == 0x2029;
            byte += c < 128 ? 1 : c < 2048 ? 2 : 3;
            ++i;
            continue;
        }
        bool terminal = (language == "grc" && (c == U';' || c == 0x37e)) || (language == "he" && c == 0x5c3) ||
                        std::u32string_view(U".!?؟۔…").find(c) != std::u32string_view::npos;
        bool closing = std::u32string_view(U"»”’\")]}").find(c) != std::u32string_view::npos;
        if (newline || (pending && !terminal && !closing)) finish();
        Token t;
        size_t a = i++;
        if (py_str::isalpha(c)) {
            t.arabic = ar(c);
            while (i < s.size() &&
                   (mark(s[i]) || s[i] == 0x200c || s[i] == 0x200d || (py_str::isalpha(s[i]) && ar(s[i]) == t.arabic)))
                ++i;
        } else if (py_str::isdecimal(c)) {
            t.pos = "NUM";
            while (i < s.size()) {
                if (py_str::isdecimal(s[i]))
                    ++i;
                else if (i + 1 < s.size() && py_str::isdecimal(s[i + 1]) &&
                         std::u32string_view(U".,٫٬").find(s[i]) != std::u32string_view::npos)
                    ++i;
                else
                    break;
            }
        } else {
            if (terminal || closing || (language == "he" && c == 0x5be) ||
                (language == "grc" && (c == 0xb7 || c == 0x387)) ||
                std::u32string_view(U"،؛:«([{-;,").find(c) != std::u32string_view::npos)
                t.pos = "PUNCT";
            else
                t.pos = "SYM";
            while (i < s.size() && mark(s[i])) ++i;
        }
        t.text = py_str::to_utf8(s.substr(a, i - a));
        t.norm = normalize(t.text, language);
        if (language == "la" && latin_enclitic(t.text)) {
            auto start = t.text.size() - 3;
            t.segments = { t.text.substr(0, start), t.text.substr(start) };
        }
        t.start = byte;
        t.end = byte += t.text.size();
        pending |= terminal && !(c == '.' && first < doc.tokens.size() && doc.tokens.back().text == "د");
        doc.tokens.push_back(std::move(t));
    }
    finish();
    return doc;
}

double similarity(const Doc & a, const Doc & b) {
    if (a.embedding.empty() || a.embedding.size() != b.embedding.size())
        throw std::invalid_argument("incompatible embeddings");
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.embedding.size(); ++i) {
        double x = a.embedding[i], y = b.embedding[i];
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if (!aa || !bb) throw std::invalid_argument("zero vector");
    return ab / std::sqrt(aa * bb);
}

static std::string q(const std::string & s) {
    return "\"" + core_json::json_escape_strict(s) + "\"";
}
std::string Doc::json() const {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o.precision(9);
    o << "{\"text\":" << q(text) << ",\"diacritized\":" << q(diacritized) << ",\"tokens\":[";
    bool comma = false;
    for (auto & t : tokens) {
        if (comma) o << ',';
        comma = true;
        o << "{\"start\":" << t.start << ",\"end\":" << t.end << ",\"text\":" << q(t.text) << ",\"norm\":" << q(t.norm)
          << ",\"pos\":" << q(t.pos) << ",\"lemma\":" << q(t.lemma) << ",\"root\":" << q(t.root)
          << ",\"pattern\":" << q(t.pattern) << ",\"head\":" << t.head << ",\"dep\":" << q(t.dep)
          << ",\"selected\":" << t.selected;
        if (!t.classical_rule.empty()) o << ",\"classical_rule\":" << q(t.classical_rule);
        o << ",\"segments\":[";
        for (size_t j = 0; j < t.segments.size(); ++j) {
            if (j) o << ',';
            o << q(t.segments[j]);
        }
        if (!t.segment_pos.empty()) {
            o << "],\"segment_pos\":[";
            for (size_t j = 0; j < t.segment_pos.size(); ++j) {
                if (j) o << ',';
                o << q(t.segment_pos[j]);
            }
        }
        o << "],\"analyses\":[";
        for (size_t j = 0; j < t.analyses.size(); ++j) {
            if (j) o << ',';
            o << '{';
            bool sep = false;
            for (auto & kv : t.analyses[j]) {
                if (sep) o << ',';
                sep = true;
                o << q(kv.first) << ':' << q(kv.second);
            }
            o << '}';
        }
        o << "]}";
    }
    o << "],\"sentences\":[";
    comma = false;
    for (auto & s : sentences) {
        if (comma) o << ',';
        comma = true;
        o << '[' << s.begin << ',' << s.end << ']';
    }
    o << "],\"entities\":[";
    comma = false;
    for (auto & e : entities) {
        if (comma) o << ',';
        comma = true;
        o << "{\"start\":" << e.start << ",\"end\":" << e.end << ",\"label\":" << q(e.label) << '}';
    }
    o << "],\"embedding\":[";
    comma = false;
    for (float f : embedding) {
        if (comma) o << ',';
        comma = true;
        o << f;
    }
    o << "]}";
    return o.str();
}
} // namespace crisparabic
