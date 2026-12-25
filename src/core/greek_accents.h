// greek_accents.h — what a model for Ancient Greek accents does not say: which
// acutes are graves, and how a letter with several marks is written.
#pragma once
#include "nfc.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace core_greek {

constexpr uint32_t grave = 0x300, acute = 0x301, circumflex = 0x342;

inline bool is_tone(uint32_t mark) {
    return mark == grave || mark == acute || mark == circumflex;
}

inline bool is_apostrophe(uint32_t c) {
    return c == 0x27 || c == 0x2019 || c == 0x1FBD || c == 0x2BC || c == 0x1FBF;
}

// A letter without marks, small or capital.
inline bool is_letter(uint32_t c) {
    return (c >= 0x391 && c <= 0x3A9 && c != 0x3A2) || (c >= 0x3B1 && c <= 0x3C9) || c == 0x3DD || c == 0x3F2 ||
           c == 0x3F9;
}

// The letter in Beta Code: `a` for alpha, `w` for omega; 0 for any other character.
inline char beta(uint32_t c) {
    if (c == 0x3F2 || c == 0x3F9) return 's';
    if (!is_letter(c)) return 0;
    if (c < 0x3B1) c += 0x20;
    return c <= 0x3C9 ? "abgdezhqiklmncoprsstufxyw"[c - 0x3B1] : 0;
}

inline bool is_vowel(uint32_t c) {
    const char b = beta(c);
    return b != 0 && std::string("aehiouw").find(b) != std::string::npos;
}

// Whether a word without an accent leans on the one before it, which then keeps
// its acute. `elided`: an apostrophe stands for its last vowel. The pronoun hoi
// looks like the article, so it is left out.
inline bool is_enclitic(const std::string & word, bool elided) {
    static const std::unordered_set<std::string> whole{
        "mou",    "moi",  "me",    "sou",    "soi",   "se",    "min",   "nin",   "sfi",   "sfin", "sfisi",
        "sfisin", "sfe",  "sfeas", "sfewn",  "sfas",  "sfwn",  "tis",   "ti",    "tinos", "tou",  "tini",
        "tw",     "tina", "tine",  "tinoin", "tines", "tinwn", "tisi",  "tisin", "tinas", "pou",  "poi",
        "poqen",  "poqi", "pote",  "pw",     "pws",   "ph",    "ge",    "te",    "toi",   "per",  "nun",
        "ke",     "ken",  "ra",    "qhn",    "eimi",  "esti",  "estin", "esmen", "este",  "eisi", "eisin",
        "fhmi",   "fhsi", "fhsin", "famen",  "fate",  "fasi",  "fasin",
    };
    static const std::unordered_set<std::string> cut{ "t",   "q",   "g",   "m",   "s",   "k",   "r",
                                                      "pot", "poq", "tin", "est", "esq", "fhm", "fhs" };
    return (elided ? cut : whole).count(word) != 0;
}

// tis and ti: with an accent they are questions, whose acute never turns.
inline bool stays_acute(const std::string & word) {
    return word == "tis" || word == "ti";
}

// The letter with its marks in the order in which they compose: what stands
// below, such as the dot of an editor, then length and diaeresis, breathing,
// accent, and the iota below.
inline std::vector<uint32_t> spell(uint32_t letter, std::vector<uint32_t> marks) {
    const auto rank = [](uint32_t m) {
        if (core_nfc::combining_class(m) < 230) return 0;
        return m == 0x313 || m == 0x314 ? 2 : is_tone(m) ? 3 : m == 0x345 ? 4 : 1;
    };
    std::stable_sort(marks.begin(), marks.end(), [&](uint32_t a, uint32_t b) { return rank(a) < rank(b); });
    std::vector<uint32_t> out{ letter };
    unsigned last = 0; // the class of the last mark that did not compose
    for (const uint32_t mark : marks) {
        const unsigned order = core_nfc::combining_class(mark);
        const uint32_t joined = last < order ? core_nfc::compose(out[0], mark) : 0;
        if (joined) {
            out[0] = joined;
        } else {
            out.push_back(mark);
            last = order;
        }
    }
    return out;
}

} // namespace core_greek
