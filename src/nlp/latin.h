#pragma once
// Adapted from CrispFolio folio_analysis and LatinCy. See NOTICE.latincy.
#include "core/nfc.h"
#include "core/py_str.h"
#include "core/unicode_categ.h"
#include <string_view>
#include <unordered_set>
namespace crisparabic {
inline std::string plain_latin(const std::string & input) {
    std::vector<uint32_t> parts;
    for (auto c : py_str::from_utf8(input)) core_nfc::decompose(c, parts);
    std::string out;
    for (auto c : parts) {
        switch (c) {
        case U'æ':
            out += "ae";
            break;
        case U'Æ':
            out += "Ae";
            break;
        case U'œ':
            out += "oe";
            break;
        case U'Œ':
            out += "Oe";
            break;
        case U'v':
            out += 'u';
            break;
        case U'V':
            out += 'U';
            break;
        case U'j':
            out += 'i';
            break;
        case U'J':
            out += 'I';
            break;
        default:
            if (core_unicode::category(c) != core_unicode::CAT_M) py_str::append_utf8(out, c);
        }
    }
    return out;
}
inline bool latin_enclitic(std::string text) {
    static const std::unordered_set<std::string_view> exceptions = {
        "absque",      "abusque",         "adaeque",        "adusque",       "aeque",         "antique",
        "atque",       "circumundique",   "conseque",       "cuicumque",     "cuique",        "cuiuscumque",
        "cuiusque",    "cumque",          "cunque",         "denique",       "deque",         "donique",
        "hucusque",    "inique",          "inseque",        "itaque",        "longinque",     "namque",
        "neque",       "oblique",         "peraeque",       "pleraeque",     "pleramque",     "pleraque",
        "plerarumque", "plerasque",       "plerique",       "plerisque",     "pleroque",      "plerorumque",
        "plerosque",   "plerumque",       "plerusque",      "praecoque",     "propinque",     "quacumque",
        "quaecumque",  "quaeque",         "qualiscumque",   "quamcumque",    "quamque",       "quandocumque",
        "quandoque",   "quantuluscumque", "quantumcumque",  "quantuscumque", "quaque",        "quarumcumque",
        "quarumque",   "quascumque",      "quasque",        "quemcumque",    "quemque",       "quibuscumque",
        "quibusque",   "quicque",         "quicumque",      "quidcumque",    "quidque",       "quinque",
        "quique",      "quisque",         "quocumque",      "quodcumque",    "quodque",       "quomodocumque",
        "quomque",     "quoque",          "quorumcumque",   "quorumque",     "quoscumque",    "quosque",
        "quotacumque", "quotcumque",      "quotienscumque", "quotiensque",   "quotusquisque", "quousque",
        "relinque",    "simulatque",      "torque",         "ubicumque",     "ubique",        "unamquamque",
        "unaquaeque",  "unaquaque",       "undecumque",     "undique",       "unicuique",     "uniuscuiusque",
        "unoquoque",   "unumquemque",     "unumquidque",    "unumquodque",   "unusquisque",   "usque",
        "usquequaque", "utcumque",        "utercumque",     "uterque",       "utique",        "utraeque",
        "utramque",    "utraque",         "utrarumque",     "utrasque",      "utrimque",      "utrique",
        "utrisque",    "utriusque",       "utrobique",      "utroque",       "utrorumque",    "utrosque",
        "utrubique",   "utrumque"
    };
    for (auto & c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text.size() > 3 && text.compare(text.size() - 3, 3, "que") == 0 && exceptions.count(text) == 0;
}
} // namespace crisparabic
