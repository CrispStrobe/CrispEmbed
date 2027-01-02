#pragma once
#include "arabic.h"
#include <algorithm>
#include <initializer_list>

// A conservative second pass over existing CAMeL analyses. Never synthesize
// forms or mutate the model's scores. Each proposal sees the same baseline.
namespace crisparabic::classical {
using S = std::string;
struct Choice {
    int index = -1;
    S rule;
};
inline const S & field(const Analysis & a, const S & key) {
    static const S empty;
    auto it = a.find(key);
    return it == a.end() ? empty : it->second;
}
inline bool one(const S & s, std::initializer_list<const char *> values) {
    return std::find(values.begin(), values.end(), s) != values.end();
}
inline bool ends(const S & s, const S & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
// Strict identity of the consonantal text. Partially vocalized input is
// reserved for the mark-aware first pass. Do not fold hamza or weak letters.
inline S bare(const S & s) {
    S out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i + 1 < s.size()) {
            auto a = (unsigned char)s[i], b = (unsigned char)s[i + 1];
            if ((a == 0xd9 && b >= 0x8b && b <= 0x92) || (a == 0xd9 && b == 0xb0)) {
                ++i;
                continue;
            }
        }
        out += s[i];
    }
    return out;
}
inline const Analysis & base(const Token & t) {
    static const Analysis empty;
    return t.selected >= 0 && size_t(t.selected) < t.analyses.size() ? t.analyses[t.selected] : empty;
}
template <class F> int find(const Token & t, F accepts) {
    for (size_t i = 0; i < t.analyses.size(); ++i) {
        const auto & a = t.analyses[i];
        if (accepts(a) && !t.text.empty() && bare(field(a, "diac")) == t.text) return int(i);
    }
    return -1;
}
inline int exact(const Token & t, const S & form, const S & pos) {
    return find(t, [&](const Analysis & a) { return field(a, "pos") == pos && field(a, "diac") == form; });
}
inline int genitive(const Token & t, bool construct, const Analysis * preferred = nullptr) {
    const auto & b = preferred ? *preferred : base(t);
    auto f = field(b, "diac");
    if (field(b, "lex").empty() ||
        !(ends(f, "ٌ") || ends(f, "ٍ") || (construct && (ends(f, "ُ") || ends(f, "ِ") || ends(f, "َ")))))
        return -1;
    f.replace(f.size() - 2, 2, construct ? "ِ" : "ٍ");
    return find(t, [&](const Analysis & a) {
        if (field(a, "cas") != "g" || field(a, "diac") != f) return false;
        for (auto k : { "lex", "pos", "root", "num", "gen" })
            if (field(a, k) != field(b, k)) return false;
        return true;
    });
}
// Only an immediately preceding reported statement may provide
// evidence across one Arabic comma before لم.
inline bool reported(const std::vector<Token> & ts, size_t begin, size_t end) {
    for (size_t n = 3; n <= 5 && n <= end - begin; ++n) {
        const size_t j = end - n;
        if (one(ts[j].text, { "حكي", "وحكي", "روي", "وروي", "قيل", "وقيل" }) &&
            one(ts[j + 1].text, { "له", "لها", "لي", "لهم" }) &&
            one(ts[j + 2].text, { "ذلك", "هذا", "الخبر", "الحديث" }))
            return true;
    }
    return false;
}
// A lexical frame can change voice or stem only inside a verified
// particle/verb pair. A bare pronominal object is insufficient.
inline std::pair<S, S> verb_frame(const std::vector<Token> & ts, size_t begin, size_t end, size_t v, bool report) {
    auto w = [&](int offset) -> S {
        if (offset < 0 && size_t(-offset) > v - begin) return {};
        const size_t j = v + offset;
        return j < end ? ts[j].text : S{};
    };
    const S root = field(base(ts[v]), "root"), next = w(1);
    if (root == "ط.ل.ع") {
        if (one(next, { "الشمس", "القمر", "الفجر", "النجم", "البدر", "الهلال" })) return {};
        auto topic = [&](int at) {
            if (one(w(at), { "عليه", "عليها", "عليهم", "عليهما", "عليك" })) return true;
            if (w(at) != "على") return false;
            const auto noun = w(at + 1);
            if (one(noun, { "ما", "الأمر", "السر", "الكتاب", "الحقيقة", "الخبر" })) return true;
            for (auto stem : { "حقيقة", "حقيقت", "باطني", "عزم", "أسرار", "أحوال", "مذهب", "مضمون", "مقالة", "كتاب" })
                if (noun.find(stem) == 0) return true;
            return false;
        };
        if (topic(1) ||
            (next.find("ال") == 0 && (topic(2) || (w(2).find("و") == 0 && w(3).find("ال") == 0 && topic(4)))))
            return { "ٱِطَّلَع", "a" };
    }
    if (root == "ع.ر.ف") {
        if (w(-1) == "لم" && next == "قط" && w(2).find("بال") == 0) return { "عَرَف", "p" };
        if (next == "أن" || (one(w(-2), { "بين", "وبين" }) && one(next, { "حد", "حقيقة", "ماهية" })))
            return { "عَرَف", "a" };
    }
    if (root == "ر.ز.ق" && one(w(-2), { "من", "فمن", "ومن" }) && w(-1) == "لم" &&
        (one(next, { "الذوق", "العلم", "الفهم", "الحكمة", "الإيمان", "التوفيق", "صحبتهم" }) ||
         (next == "منه" && w(2) == "شيئا")))
        return { "رَزَق", "p" };
    if (root == "ف.ه.م") {
        if (next == "أن" || (next == "بعد" && w(2).find("حجت") == 0)) return { "فَهِم", "a" };
        if (w(-1) == "لم" && ends(w(0), "ها") && ((report && v == begin + 1) || reported(ts, begin, v - 1)))
            return { "فَهِم", "a" };
    }
    return {};
}
// Nominal and lexical rules run after the stronger phrase preferences.
// Every candidate comes from the unchanged, spelling-compatible analyses.
inline void nominal(const std::vector<Token> & ts, size_t begin, size_t end, std::vector<Choice> & out,
                    const std::map<S, S> & preps, const S & punctuation) {
    static const std::map<S, std::pair<S, S>> particles = {
        { "أن", { "أَنَّ", "conj_sub" } },    { "وأن", { "وَأَنَّ", "conj_sub" } },    { "فأن", { "فَأَنَّ", "conj_sub" } },
        { "إن", { "إِنَّ", "verb_pseudo" } }, { "وإن", { "وَإِنَّ", "verb_pseudo" } }, { "فإن", { "فَإِنَّ", "verb_pseudo" } }
    };
    static const std::map<S, std::pair<S, S>> closed = { { "إلا", { "إِلَّا", "part_restrict" } },
                                                         { "إنما", { "إِنَّمَا", "part_restrict" } },
                                                         { "هو", { "هُوَ", "pron" } },
                                                         { "هي", { "هِيَ", "pron" } } };
    static const std::map<S, S> company = {
        { "معه", "مَعَهُ" }, { "معها", "مَعَهَا" }, { "معهم", "مَعَهُم" }, { "معهما", "مَعَهُمَا" }
    };
    static const std::map<S, S> said = { { "قلت", "قُلْتُ" }, { "وقلت", "وَقُلْتُ" }, { "فقلت", "فَقُلْتُ" } };
    auto w = [&](size_t i) -> S { return i >= begin && i < end ? ts[i].text : ""; };
    auto prop = [&](size_t i, const char * key) -> S { return i >= begin && i < end ? field(base(ts[i]), key) : ""; };
    auto put = [&](size_t i, int n, const char * reason) {
        if (n >= 0 && out[i].index < 0) out[i] = { n, reason };
    };
    auto acc = [&](size_t i) {
        if (prop(i, "cas") != "n" || prop(i, "lex").empty()) return -1;
        return find(ts[i], [&](const Analysis & a) {
            for (auto key : { "pos", "lex", "root", "num", "gen" })
                if (field(a, key) != prop(i, key)) return false;
            return field(a, "cas") == "a";
        });
    };
    auto terminal = [&](size_t i) {
        return w(i).find("ال") == 0 && prop(i, "cas") == "g" && one(prop(i, "pos"), { "noun", "noun_prop" });
    };
    auto locative = [&](size_t i) { return one(w(i), { "في", "وفي", "ففي" }) && prop(i, "pos") == "prep"; };
    for (size_t i = begin; i < end; ++i) {
        const auto & word = ts[i].text;
        const auto prev = w(i - 1), next = w(i + 1), pos = prop(i, "pos");
        if (word == "بسم" && next == "الله" && w(i + 2) == "الرحمن" && w(i + 3) == "الرحيم") {
            size_t j = i;
            for (auto form : { "بِسْمِ", "اللَّٰهِ", "الرَّحْمَٰنِ", "الرَّحِيمِ" }) {
                put(j,
                    find(ts[j], [&](const Analysis & a) { return field(a, "cas") == "g" && field(a, "diac") == form; }),
                    "invocation");
                ++j;
            }
        }
        if (word == "أما" && next == "بعد" && i + 2 == end && punctuation.find(':') != S::npos) {
            put(i, exact(ts[i], "أَمَّا", "part_focus"), "introduction");
            put(i + 1, exact(ts[i + 1], "بَعْدُ", "noun"), "introduction");
        }
        if (word == "ما" && pos == "noun_prop" && one(next, { "هو", "هي" }) && i + 2 == end &&
            punctuation.find("؟") != S::npos)
            put(i, exact(ts[i], "مَا", "part_interrog"), "interrogative");
        if (one(word, { "لا", "ولا", "فلا" }) && next == "بد") {
            const int neg = find(ts[i], [](const Analysis & a) { return field(a, "pos") == "part_neg"; });
            const int noun = exact(ts[i + 1], "بُدَّ", "noun");
            if (neg >= 0 && noun >= 0) {
                put(i, neg, "negation");
                put(i + 1, noun, "negated-noun");
            }
        }
        if (said.count(word) && next == "في" && w(i + 2) == "نفسي" && prop(i + 2, "diac") == "نَفْسِي")
            put(i, exact(ts[i], said.at(word), "verb"), "direct-thought");
        if (closed.count(word) && one(pos, { "noun_prop", "verb_pseudo", "prep" }))
            put(i, exact(ts[i], closed.at(word).first, closed.at(word).second), "closed-class");
        if (company.count(word) && !preps.count(prev) && pos == "noun" && prop(i, "lex") == "مَع")
            put(i, exact(ts[i], company.at(word), "noun"), "accompaniment");
        if (i > begin && i + 1 < end && one(pos, { "noun_prop", "verb" }) &&
            !one(prev, { "لم", "ولم", "فلم", "لن", "ولن", "فلن", "أن", "وأن", "فأن" })) {
            S unprefixed = word;
            if (word.find("و") == 0 || word.find("ف") == 0 || word.find("ب") == 0 || word.find("ل") == 0)
                unprefixed.erase(0, 2);
            if (one(unprefixed, { "أنه", "أنها", "أنهما", "أنهم", "أنهن", "أني", "أننا" }) &&
                (pos == "noun_prop" || one(prev, { "علم",  "اعلم",  "يعلم",  "تعلم",  "علمت", "أعلم",  "ظن",  "ظننت",
                                                   "يظن",  "فيظن",  "ويظن",  "يزعم",  "تزعم", "ويزعم", "زعم", "يزعمون",
                                                   "يدعي", "يدعون", "اعتقد", "يعتقد", "عرف",  "يعرف" })))
                put(i,
                    find(ts[i],
                         [](const Analysis & a) { return field(a, "lex") == "أَنَّ" && field(a, "pos") == "conj_sub"; }),
                    "complementizer");
        }
        auto particle = particles.find(prev);
        bool governed = particle != particles.end() && prop(i - 1, "diac") == particle->second.first &&
                        prop(i - 1, "pos") == particle->second.second;
        // The surface إِنَّ can also be the verb آن. Require a tagged
        // particle and an immediately following definite nominal, and
        // commit both choices only when the accusative is available.
        if (!governed && prev == "إن" && word.find("ال") == 0 && one(ts[i - 1].pos, { "PART", "SCONJ" }) &&
            one(ts[i].pos, { "NOUN", "PROPN" }) && one(pos, { "noun", "noun_prop" }) && out[i - 1].index < 0 &&
            out[i].index < 0 && next != "إلا" && acc(i) >= 0) {
            int n = exact(ts[i - 1], "إِنَّ", "verb_pseudo");
            if (n >= 0) {
                put(i - 1, n, "emphatic-particle");
                governed = true;
            }
        }
        if (word == "العالم" && one(pos, { "noun", "noun_prop" })) {
            S lex;
            if (governed && prop(i, "cas") == "n") {
                if (next == "لم" && w(i + 2) == "يزل" && w(i + 3) == "موجودا") lex = "عَالَم";
                if (next == "اتخذ" && w(i + 2) == "علمه") lex = "عَالِم";
            } else if (!particles.count(prev) && prop(i, "cas") == "g") {
                if (prev == "هيئة" && one(w(i - 2), { "علم", "وعلم" })) lex = "عَالَم";
                if (prev == "على" && next == "الراسخ") lex = "عَالِم";
            }
            if (!lex.empty())
                put(i,
                    find(ts[i],
                         [&](const Analysis & a) {
                             return field(a, "pos") == "noun" && field(a, "lex") == lex &&
                                    field(a, "cas") == (governed ? "a" : "g");
                         }),
                    "world-or-scholar");
        }
        if (governed && word.find("ال") == 0 && one(pos, { "noun", "noun_num", "noun_prop" })) {
            int head = acc(i);
            put(i, head, "accusative-subject");
            if ((head >= 0 || prop(i, "cas") == "a") && next.find("ال") == 0 && prop(i + 1, "pos") == "adj" &&
                prop(i, "num") == "s" && prop(i + 1, "num") == "s" && prop(i, "gen") == prop(i + 1, "gen") &&
                ((prop(i, "gen") == "m" && w(i + 2) == "هو") || (prop(i, "gen") == "f" && w(i + 2) == "هي")))
                put(i + 1, acc(i + 1), "accusative-agreement");
        }
        if ((locative(i) || one(word, { "عن", "وعن", "من" })) && prop(i + 1, "pos") == "noun" &&
            (word != "من" || next.find("ال") == 0 || prev == "بد") &&
            (prop(i + 1, "cas") == "g" || (locative(i) && terminal(i + 2))))
            put(i, exact(ts[i], preps.at(word), "prep"), "genitive-preposition");
        if (pos != "noun" || word.find("ال") == 0 || i + 1 >= end) continue;
        bool supported = preps.count(prev) != 0;
        if (prev == "من" && prop(i - 1, "diac") != "مِنْ")
            supported = w(i - 2) == "بد" && one(w(i - 3), { "لا", "ولا", "فلا" });
        if (!preps.count(prev)) {
            S f = prop(i, "diac"), lex = prop(i, "lex");
            if (f.find("وَ") == 0 || f.find("فَ") == 0) f.erase(0, 4);
            for (S prefix : { "بِ", "لِ", "كَ" })
                if (f.find(prefix) == 0 && !lex.empty() && lex.find(prefix.substr(0, 2)) != 0) supported = true;
        }
        supported = supported && prop(i, "cas") == "g";
        if (terminal(i + 1) && (supported || (locative(i - 1) && prop(i - 1, "lex") == "فِي"))) {
            int n = genitive(ts[i], true);
            if (n < 0) continue;
            if (supported && one(word, { "ذكر", "بذكر" }) && one(next, { "الله", "الشرع" }))
                put(i, exact(ts[i], word == "ذكر" ? "ذِكْرِ" : "بِذِكْرِ", "noun"), "remembrance");
            if (supported && word == "بحكم" && one(next, { "الحال", "النطق" }))
                put(i, exact(ts[i], "بِحُكْمِ", "noun"), "judgment");
            put(i, n, "genitive-construct");
        } else if (supported && preps.count(prev) && next.find("ال") != 0 && prop(i + 1, "pos") == "noun" &&
                   terminal(i + 2)) {
            int a = genitive(ts[i], true), b = genitive(ts[i + 1], true);
            if (a >= 0 && b >= 0) {
                put(i, a, "nested-construct");
                put(i + 1, b, "nested-construct");
            }
        }
    }
}

// After a confirmed preposition, require a complete two- or three-noun
// iḍāfa. Each head must have an explicit construct analysis and the final
// dependent must carry the article. Never apply a partial chain.
inline bool governed_chain(const std::vector<Token> & ts, size_t i, size_t end, std::vector<Choice> & out) {
    int indices[3];
    for (size_t j = i; j < end && j - i < 3; ++j) {
        const auto & t = ts[j];
        const auto & b = base(t);
        const bool last = t.text.find("ال") == 0;
        if (out[j].index >= 0 || t.pos != "NOUN" || field(b, "pos") != "noun" || field(b, "enc0") != "0" ||
            field(b, "prc0") != (last ? "Al_det" : "0") || field(b, "stt") != (last ? "d" : "i") ||
            field(b, "cas") != "n")
            return false;
        int n = genitive(t, true);
        if (n < 0 || field(t.analyses[n], "stt") != (last ? "d" : "c")) return false;
        indices[j - i] = n;
        if (last) {
            for (size_t k = i; k <= j; ++k) out[k] = { indices[k - i], "prepositional-construct" };
            return true;
        }
    }
    return false;
}

// UPOS is optional. With no tag, replay of offline CAMeL packs is unchanged.
inline void tagged(const std::vector<Token> & ts, size_t begin, size_t end, std::vector<Choice> & out,
                   const std::map<S, S> & preps) {
    static const std::map<S, S> attached = {
        { "بها", "بِهَا" },     { "به", "بِهِ" },       { "بهم", "بِهِم" },     { "عليكم", "عَلَيْكُم" }, { "عليهم", "عَلَيْهِم" },
        { "إليهم", "إِلَيْهِم" }, { "إليكم", "إِلَيْكُم" }, { "لكم", "لَكُم" },     { "بكم", "بِكُم" },     { "منكم", "مِنْكُم" },
        { "منهم", "مِنْهُم" },   { "له", "لَهُ" },       { "لها", "لَهَا" },     { "لهم", "لَهُم" },     { "عليه", "عَلَيْهِ" },
        { "عليها", "عَلَيْهَا" }, { "إليه", "إِلَيْهِ" },   { "إليها", "إِلَيْهَا" }, { "فيه", "فِيهِ" },     { "فيها", "فِيهَا" }
    };
    static const std::map<S, S> relatives = {
        { "الذي", "الَّذِي" }, { "التي", "الَّتِي" }, { "والذي", "وَالَّذِي" }, { "والتي", "وَالَّتِي" }
    };
    static const std::map<S, S> pronouns = { { "وهو", "وَهُوَ" }, { "وهي", "وَهِيَ" }, { "فهو", "فَهُوَ" }, { "فهي", "فَهِيَ" } };
    for (size_t i = begin; i < end; ++i) {
        const auto & t = ts[i];
        if (t.pos.empty() || out[i].index >= 0) continue;
        const auto & w = t.text;
        auto put = [&](int n, const char * why) {
            if (n >= 0 && n != t.selected) out[i] = { n, why };
        };
        if (w == "لو" && one(t.pos, { "CCONJ", "SCONJ" }) && i + 1 < end && one(ts[i + 1].pos, { "VERB", "AUX" }))
            put(exact(t, "لَوْ", "conj_sub"), "conditional-particle");
        // يا أهلَ البلدِ. Some taggers leave the particle unclassified.
        // Require the complete construction and preserve the complement lemma.
        if (w == "يا" && one(t.pos, { "PART", "X" }) && i + 2 < end && ts[i + 1].pos == "NOUN" &&
            ts[i + 1].text == "أهل" && ts[i + 2].text.find("ال") == 0 &&
            one(field(base(ts[i + 2]), "pos"), { "noun", "noun_prop" }) && out[i + 1].index < 0 &&
            out[i + 2].index < 0) {
            const int voc = exact(t, "يَا", "part_voc"), head = exact(ts[i + 1], "أَهْلَ", "noun"),
                      tail = genitive(ts[i + 2], true);
            if (voc >= 0 && head >= 0 && tail >= 0) {
                put(voc, "vocative");
                if (head != ts[i + 1].selected) out[i + 1] = { head, "vocative-construct" };
                if (tail != ts[i + 2].selected) out[i + 2] = { tail, "vocative-complement" };
            }
        }
        if (one(t.pos, { "PRON", "ADP" }) && attached.count(w))
            put(exact(t, attached.at(w), "prep"), "attached-preposition");
        if (one(t.pos, { "PRON", "DET", "CCONJ" }) && relatives.count(w) && i + 1 < end &&
            field(base(t), "pos") != "pron_rel")
            put(exact(t, relatives.at(w), "pron_rel"), "definite-relative");
        if (one(t.pos, { "PRON", "CCONJ" }) && pronouns.count(w))
            put(exact(t, pronouns.at(w), "pron"), "conjoined-pronoun");
        if (one(w, { "قد", "لقد" }) && i + 1 < end && one(ts[i + 1].pos, { "VERB", "AUX" }) &&
            (w == "لقد" || one(t.pos, { "PART", "AUX" })))
            put(exact(t, w == "قد" ? "قَدْ" : "لَقَدْ", "part_verb"), "verbal-particle");
        // Do not infer the case of an indefinite construct head from a
        // standalone form with tanwin. The construct rules own that decision.
        if (i == begin || !one(t.pos, { "NOUN", "PROPN" }) || !one(field(base(t), "pos"), { "noun", "noun_prop" }) ||
            field(base(t), "cas") != "n")
            continue;
        const auto & p = ts[i - 1];
        const auto it = preps.find(p.text);
        if (it == preps.end() || p.pos != "ADP" || field(base(p), "pos") != "prep" ||
            field(base(p), "diac") != it->second || out[i - 1].index >= 0)
            continue;
        const bool definite = w.find("ال") == 0;
        if (!definite && governed_chain(ts, i, end, out)) continue;
        if (!definite && i + 1 < end && !one(ts[i + 1].pos, { "VERB", "AUX" })) continue;
        if (!ends(field(base(t), "diac"), definite ? "ُ" : "ٌ")) continue;
        put(genitive(t, definite), "prepositional-case");
    }
}

// [begin,end) is a contiguous punctuation-free span. The host can split
// spans at editorial decisions to keep them independent of later rankings.
inline void rank(const std::vector<Token> & ts, size_t begin, size_t end, std::vector<Choice> & out,
                 const S & punctuation = {}, bool report = false) {
    if (begin >= end || end > ts.size() || out.size() != ts.size()) return;
    static const std::map<S, S> preps = { { "ففي", "فَفِي" }, { "في", "فِي" },    { "عن", "عَنْ" },   { "من", "مِنْ" },
                                          { "إلى", "إِلَى" }, { "على", "عَلَى" },  { "وفي", "وَفِي" }, { "وعلى", "وَعَلَى" },
                                          { "وعن", "وَعَنْ" }, { "وإلى", "وَإِلَى" } };
    static const std::map<S, S> heads = { { "كل", "كُلّ" }, { "وكل", "وَكُلّ" }, { "لكل", "لِكُلّ" }, { "غير", "غَيْر" } };
    static const std::map<S, S> periods = { { "سنة", "سَنَة" }, { "عام", "عَام" }, { "يوم", "يَوْم" }, { "شهر", "شَهْر" } };
    static const std::map<S, S> numbers = { { "مئة", "مِئَة" }, { "مائة", "مِائَة" }, { "ألف", "أَلْف" } };
    auto put = [&](size_t i, int n, const char * why) {
        if (n >= 0 && out[i].index < 0) out[i] = { n, why };
    };
    auto word = [&](size_t i) -> const S & { return ts[i].text; };
    auto prop = [&](size_t i, const S & k) -> const S & { return field(base(ts[i]), k); };
    for (size_t i = begin; i < end; ++i) {
        if (word(i) != "القبلة" || !one(prop(i, "pos"), { "noun", "noun_prop" })) continue;
        const bool oblique = i >= begin + 2 && word(i - 1) == "غير" && preps.count(word(i - 2));
        const S grammatical_case = oblique ? "g" : prop(i, "cas");
        bool cue = false;
        for (size_t j = i - begin > 6 ? i - 6 : begin; j < std::min(end, i + 7); ++j)
            cue |= one(word(j), { "الصلاة", "يصلي", "نصلي", "الكعبة", "المحراب" });
        cue |= i > begin && one(word(i - 1), { "لمعرفة", "بدلائل", "اتجاه", "جهة", "استقبال", "تحديد" });
        cue |=
            i >= begin + 2 && word(i - 1) == "في" && one(word(i - 2), { "المجتهد", "كالمجتهد", "المقلد", "فالمقلد" });
        if (cue && one(grammatical_case, { "g", "n", "a" }))
            put(i,
                find(ts[i],
                     [&](const Analysis & a) {
                         return field(a, "lex") == "قِبْلَة" && field(a, "pos") == "noun" &&
                                field(a, "cas") == grammatical_case &&
                                field(a, "diac") == S("القِبْلَة") + (grammatical_case == "g"   ? "ِ"
                                                                   : grammatical_case == "n" ? "ُ"
                                                                                             : "َ");
                     }),
                "prayer-direction");
    }
    for (size_t i = begin; i + 1 < end; ++i) {
        const auto & w = word(i);
        size_t r = i + 1;
        auto it = heads.find(w);
        if (it == heads.end()) continue;
        bool other = w == "غير";
        const S prev = i > begin ? word(i - 1) : "";
        S cas;
        size_t prep = end;
        int p = -1, outer = -1, part = -1;
        if (w == "لكل")
            cas = "g";
        else if (w != "وكل" && preps.count(prev)) {
            prep = i - 1;
            cas = "g";
        } else if (w == "كل" && one(prev, { "أن", "إن" }) && one(prop(i - 1, "diac"), { "أَنَّ", "إِنَّ" }))
            cas = "a";
        else if (other && one(prev, { "هو", "هي" }) && prop(i - 1, "pos") == "pron")
            cas = "n";
        else if (other && one(prev, { "كان", "كانت" }) && prop(i - 1, "lex") == "كَان")
            cas = "a";
        else if (w == "كل" && i > begin && prop(i - 1, "pos") == "noun" &&
                 (prop(i - 1, "cas") == "g" ||
                  (i >= begin + 2 && ts[i - 2].pos == "ADP" && preps.count(word(i - 2))))) {
            if (i >= begin + 2 && preps.count(word(i - 2)))
                prep = i - 2;
            else {
                auto & f = prop(i - 1, "diac");
                auto & lex = prop(i - 1, "lex");
                if (lex.empty() ||
                    !((f.find("بِ") == 0 && lex.find("ب") != 0) || (f.find("لِ") == 0 && lex.find("ل") != 0) ||
                      (f.find("كَ") == 0 && lex.find("ك") != 0)))
                    continue;
            }
            outer = genitive(ts[i - 1], true);
            if (outer < 0) continue;
            cas = "g";
        } else if (!other &&
                   ((prop(i, "pos") == "noun_quant" && prop(i, "cas") == "n") ||
                    (w == "وكل" && prop(i, "lex") == "وَكَل" && r + 1 < end && prop(r + 1, "pos") == "verb")) &&
                   !one(word(r),
                        { "يوم", "ليلة", "مرة", "ساعة", "حين", "وقت", "عام", "سنة", "شهر", "أسبوع", "صباح", "مساء" })) {
            if (i != begin) {
                if (w != "وكل" || r + 2 >= end || word(r + 1) != "من" || word(r + 2).find("ال") != 0 ||
                    prop(r, "pos") != "noun" || prop(r, "num") != "s" || prop(r + 2, "num") != "p" ||
                    prop(r + 2, "cas") != "g" || prop(r + 2, "pos") != "noun" || prop(r, "lex").empty() ||
                    prop(r, "lex") != prop(r + 2, "lex"))
                    continue;
                part = exact(ts[r + 1], "مِنْ", "prep");
                if (part < 0) continue;
            }
            cas = "n";
        } else
            continue;
        if (prep < end) {
            p = exact(ts[prep], preps.at(word(prep)), "prep");
            if (p < 0) continue;
        }
        S form = it->second + (cas == "g" ? "ِ" : cas == "a" ? "َ" : "ُ");
        int h = find(ts[i], [&](const Analysis & a) {
            return field(a, "pos") == (other ? "noun" : "noun_quant") && field(a, "lex") == (other ? "غَيْر" : "كُلّ") &&
                   field(a, "cas") == cas && field(a, "diac") == form;
        });
        if (h < 0) continue;
        int n = -1, unit = -1;
        if (!other && numbers.count(word(r)) && r + 1 < end) {
            if (!periods.count(word(r + 1)) || (r + 2 < end && word(r + 2).find("ال") == 0)) continue;
            auto counted = [&](size_t j, const S & lex, const S & pos, const S & suffix) {
                return find(ts[j], [&](const Analysis & a) {
                    return field(a, "lex") == lex && field(a, "diac") == lex + suffix && field(a, "cas") == "g" &&
                           field(a, "pos") == pos && field(a, "num") == "s";
                });
            };
            n = counted(r, numbers.at(word(r)), "noun_num", "ِ");
            unit = counted(r + 1, periods.at(word(r + 1)), "noun", "ٍ");
            if (unit < 0) continue;
        } else if (one(word(r), { "من", "ما" }) && r + 1 < end &&
                   (prop(r + 1, "pos") == "verb" ||
                    (word(r) == "ما" && one(prop(r + 1, "pos"), { "pron", "part_neg" })))) {
            n = exact(ts[r], word(r) == "ما" ? "مَا" : "مَنْ", "pron_rel");
        } else if (other && prep < end && word(r) == "الله")
            n = exact(ts[r], "اللَّٰهِ", "noun_prop");
        else if (other && prep < end && word(r) == "القبلة")
            n = out[r].index;
        else if (one(prop(r, "pos"), { "noun", "noun_num", "adj" }) &&
                 (!other || prep < end || prop(r, "pos") == "adj")) {
            bool definite = word(r).find("ال") == 0;
            if (!definite && r + 1 < end && word(r + 1).find("ال") == 0) continue;
            n = genitive(ts[r], definite);
        }
        if (n < 0) continue;
        // Belief or affiliation supplies lexical evidence for a sect
        // (فِرْقَة), distinct from separation (فُرْقَة).
        if (outer >= 0 && one(prev, { "عقيدة", "مذهب", "رأي" }) && word(r) == "فرقة") {
            const int group = exact(ts[r], "فِرْقَةٍ", "noun");
            if (group >= 0) n = group;
            if (group >= 0 && prev == "عقيدة") {
                const int belief = exact(ts[i - 1], "عَقِيدَةِ", "noun");
                if (belief >= 0) outer = belief;
            }
        }
        if (prep < end) put(prep, p, "governing-preposition");
        if (outer >= 0) put(i - 1, outer, "nested-construct");
        put(i, h, "construct-head");
        put(r, n, "construct-complement");
        if (unit >= 0) put(r + 1, unit, "counted-period");
        if (part >= 0) put(r + 1, part, "partitive");
        if (outer >= 0 && r + 1 < end && prop(r, "pos") == "noun" && prop(r, "num") == "s" &&
            ends(field(ts[r].analyses[n], "diac"), "ٍ") && prop(r + 1, "pos") == "adj" && prop(r + 1, "num") == "s" &&
            !prop(r, "gen").empty() && prop(r, "gen") == prop(r + 1, "gen"))
            put(r + 1, genitive(ts[r + 1], false), "adjective-agreement");
    }
    const bool question = punctuation.find("؟") != S::npos || punctuation.find('?') != S::npos;
    // Demonstratives can be indeclinable. Retain the unspecified case
    // when the database offers no genitive. Require context for من
    // and leave direct questions unchanged.
    static const std::map<S, S> demonstratives = {
        { "هذا", "هَٰذَا" }, { "هذه", "هَٰذِهِ" }, { "ذلك", "ذَٰلِكَ" }, { "تلك", "تِلْكَ" }, { "هؤلاء", "هَٰؤُلَاءِ" }
    };
    static const std::map<S, S> adverbs = { { "مع", "مَعَ" },   { "عند", "عِنْدَ" }, { "قبل", "قَبْلَ" },
                                            { "بعد", "بَعْدَ" }, { "بين", "بَيْنَ" }, { "وبين", "وَبَيْنَ" } };
    for (size_t i = begin; i + 1 < end; ++i) {
        const auto & w = word(i);
        const size_t j = i + 1;
        if (preps.count(w) && demonstratives.count(word(j))) {
            int p = exact(ts[i], preps.at(w), "prep"), d = -1;
            for (auto cas : { "g", "u" }) {
                d = find(ts[j], [&](const Analysis & a) {
                    return field(a, "pos") == "pron_dem" && field(a, "diac") == demonstratives.at(word(j)) &&
                           field(a, "cas") == cas;
                });
                if (d >= 0) break;
            }
            if (p < 0 || d < 0) continue;
            const size_t k = j + 1;
            int n = -1;
            if (k < end && word(k).find("ال") == 0) {
                const auto & dem = ts[j].analyses[d];
                const auto & num = field(dem, "num");
                const auto & gen = field(dem, "gen");
                const Analysis * noun = &base(ts[k]);
                if (prop(k, "pos") == "noun_prop" && prop(k, "diac") == word(k) + "ٌ") {
                    // Only rescue a guessed name when there is one possible noun.
                    noun = nullptr;
                    for (auto & c : ts[k].analyses) {
                        if (field(c, "pos") == "noun" && field(c, "cas") == "g" && bare(field(c, "diac")) == word(k)) {
                            if (noun) {
                                noun = nullptr;
                                break;
                            }
                            noun = &c;
                        }
                    }
                }
                if (noun && field(*noun, "pos") == "noun") {
                    auto & number = field(*noun, "num");
                    if ((number == "p" && (num == "p" || (num == "s" && gen == "f"))) ||
                        (num == "s" && number == "s" && !gen.empty() && gen == field(*noun, "gen")))
                        n = genitive(ts[k], true, noun);
                }
            }
            if (w == "من" && (i == begin || n < 0 || (k + 1 == end && question))) continue;
            put(i, p, "demonstrative-preposition");
            put(j, d, "demonstrative");
            if (n >= 0) put(k, n, "demonstrative-agreement");
            continue;
        }
        auto it = adverbs.find(w);
        if (it == adverbs.end()) continue;
        S prev = i > begin ? word(i - 1) : "", next = j + 1 < end ? word(j + 1) : "";
        if (preps.count(prev) || prev == "أما") continue;
        if (w == "بين" &&
            !one(prev, { "فرق", "الفرق", "الخلاف", "التفرقة", "التمييز", "والتمييز", "الجوار", "فيما" }) &&
            next != "وبين")
            continue;
        if (w == "وبين" && !one(prev, { "بينه", "بيني", "بينها", "بينهم", "بيننا" }) &&
            !(i >= begin + 2 && word(i - 2) == "بين"))
            continue;
        const bool temporal = one(w, { "قبل", "بعد" }) && ts[i].pos == "ADP";
        const bool clause =
            temporal && word(j) == "أن" && ts[j].pos == "SCONJ" && j + 1 < end && one(ts[j + 1].pos, { "VERB", "AUX" });
        if (w == "قبل" && !clause && !(temporal && ts[j].pos == "NOUN" && word(j).find("ال") == 0) &&
            !one(word(j), { "بلوغ", "الانتهاء", "الفراغ", "الوصول", "دخول", "طلوع", "غروب", "الفجر" }))
            continue;
        const int adverb = find(ts[i], [&](const Analysis & a) {
            return field(a, "pos") == "noun" && field(a, "cas") == "a" && field(a, "diac") == it->second;
        });
        if (adverb < 0) continue;
        if (clause || prop(j, "pos") == "pron_dem") {
            put(i, adverb, "adverbial");
            continue;
        }
        if (prop(j, "pos") != "noun" || prop(j, "lex").empty()) continue;
        int n = -1;
        if (word(j).find("ال") == 0) {
            n = genitive(ts[j], true);
            if (w == "بين" && word(j) == "الخلق" && prev == "الخلاف") {
                int people = exact(ts[j], "الخَلْقِ", "noun");
                if (people >= 0) n = people;
            }
        } else if (next.find("ال") == 0 && prop(j + 1, "cas") == "g" &&
                   one(prop(j + 1, "pos"), { "noun", "noun_prop" })) {
            n = genitive(ts[j], true);
        } else if (prop(j, "cas") == "n") {
            static const std::map<S, S> changes = { { "ُهُ", "ِهِ" }, { "ُهَا", "ِهَا" }, { "ُهُم", "ِهِم" }, { "ُهُمَا", "ِهِمَا" } };
            for (auto & change : changes) {
                auto form = prop(j, "diac");
                if (!ends(form, change.first)) continue;
                form.replace(form.size() - change.first.size(), change.first.size(), change.second);
                n = find(ts[j], [&](const Analysis & a) {
                    for (auto key : { "pos", "lex", "root", "num", "gen" })
                        if (field(a, key) != prop(j, key)) return false;
                    return field(a, "cas") == "g" && field(a, "diac") == form;
                });
            }
        }
        if (n >= 0) {
            put(i, adverb, "adverbial");
            put(j, n, "adverbial-complement");
        }
    }
    // By default retain the stem and voice. A frame needs independent evidence.
    struct Mood {
        S form, pos, mode;
    };
    static const std::map<S, Mood> governors = {
        { "لم", { "لَمْ", "part_neg", "j" } },   { "ولم", { "وَلَمْ", "part_neg", "j" } },
        { "فلم", { "فَلَمْ", "part_neg", "j" } }, { "لن", { "لَنْ", "part_neg", "s" } },
        { "ولن", { "وَلَنْ", "part_neg", "s" } }, { "فلن", { "فَلَنْ", "part_neg", "s" } },
        { "أن", { "أَنْ", "conj_sub", "s" } },   { "وأن", { "وَأَنْ", "conj_sub", "s" } },
        { "فأن", { "فَأَنْ", "conj_sub", "s" } }
    };
    static const std::map<S, S> conditionals = { { "إن", "إِنْ" }, { "وإن", "وَإِنْ" }, { "فإن", "فَإِنْ" } };
    struct Object {
        S root, lemma, form, next;
    };
    static const std::map<S, Object> objects = { { "يضل", { "ض.ل.ل", "أَضَلّ", "يُضِلُّ", "شَاء" } },
                                                 { "يهدي", { "ه.د.ي", "هَدَى", "يَهْدِي", "شَاء" } },
                                                 { "ويهدي", { "ه.د.ي", "هَدَى", "وَيَهْدِي", "شَاء" } },
                                                 { "تنذر", { "ن.ذ.ر", "أَنْذَر", "تُنْذِرُ", "ٱِتَّبَع" } } };
    for (size_t i = begin; i + 1 < end; ++i) {
        const auto & w = word(i);
        const size_t v = i + 1;
        if (auto it = governors.find(w); it != governors.end()) {
            const auto & g = it->second;
            const bool until = w == "أن" && i > begin && word(i - 1) == "إلى" && prop(i, "pos") == "noun_prop";
            const bool joined_negation =
                one(w, { "فلم", "ولم", "فلن", "ولن" }) && ts[i].pos == "CCONJ" && ts[v].pos == "VERB";
            if ((!until && !joined_negation && prop(i, "pos") != g.pos) || prop(v, "pos") != "verb" ||
                !one(prop(v, "mod"), { "i", "j", "s" }) || prop(v, "lex").empty())
                continue;
            int p = exact(ts[i], g.form, g.pos);
            const auto frame = verb_frame(ts, begin, end, v, report);
            int verb = -1;
            if (!frame.first.empty())
                verb = find(ts[v], [&](const Analysis & a) {
                    for (auto key : { "pos", "root", "num" })
                        if (field(a, key) != prop(v, key)) return false;
                    return field(a, "mod") == g.mode && field(a, "lex") == frame.first &&
                           field(a, "vox") == frame.second &&
                           (field(a, "gen") == prop(v, "gen") || (word(v).find("أ") == 0 && field(a, "gen") == "u"));
                });
            if (verb < 0)
                verb = find(ts[v], [&](const Analysis & a) {
                    for (auto k : { "pos", "lex", "root", "vox", "gen", "num" })
                        if (field(a, k) != prop(v, k)) return false;
                    return field(a, "mod") == g.mode;
                });
            if (p >= 0 && verb >= 0) {
                put(i, p, "mood-governor");
                put(v, verb, g.mode == "j" ? "jussive" : "subjunctive");
            }
        } else if (auto it = conditionals.find(w); it != conditionals.end()) {
            if (prop(i, "pos") != "verb_pseudo" &&
                !(prop(i, "pos") == "verb" && one(prop(i, "diac"), { "إِنَّ", "وَإِنَّ", "فَإِنَّ" })))
                continue;
            if (prop(v, "pos") == "verb" || (prop(v, "diac") == "لَمْ" && prop(v, "pos") == "part_neg" && v + 1 < end &&
                                             prop(v + 1, "pos") == "verb"))
                put(i,
                    find(ts[i],
                         [&](const Analysis & a) {
                             return field(a, "lex") == "إِنْ" && field(a, "pos") == "conj_sub" &&
                                    field(a, "diac") == it->second;
                         }),
                    "conditional");
        } else if (word(v) == "من" && v + 1 < end && prop(v + 1, "pos") == "verb") {
            // Short questions after a preposition keep an interrogative reading.
            int relative = find(ts[v], [](const Analysis & a) {
                return field(a, "lex") == "مَنْ" && field(a, "pos") == "pron_rel" && field(a, "diac") == "مَنْ";
            });
            if (relative < 0) continue;
            if (auto obj = objects.find(w); obj != objects.end()) {
                const auto & f = obj->second;
                if (prop(i, "pos") != "verb" || prop(i, "root") != f.root || prop(v + 1, "lex") != f.next) continue;
                int verb = find(ts[i], [&](const Analysis & a) {
                    return field(a, "pos") == "verb" && field(a, "lex") == f.lemma && field(a, "root") == f.root &&
                           field(a, "diac") == f.form && field(a, "vox") == "a" && field(a, "mod") == "i";
                });
                if (verb < 0) continue;
                put(i, verb, "relative-object");
            } else if (one(w, { "منهم", "ومنهم" })) {
                int prep = find(ts[i], [&](const Analysis & a) {
                    return field(a, "pos") == "prep" && field(a, "lex") == "مِنْ" &&
                           field(a, "diac") == (w == "منهم" ? "مِنْهُم" : "وَمِنْهُم");
                });
                if (prep < 0) continue;
                put(i, prep, "partitive");
            } else if (one(w, { "على", "إلى" })) {
                if (prop(i, "pos") != "prep" || i == begin || (question && end <= v + 5)) continue;
            } else if (!(w == "إلا" || (w == "الناس" && i > begin && word(i - 1) == "من") ||
                         (one(w, { "رأي", "إيمان" }) && prop(i, "pos") == "noun") ||
                         (one(w, { "كل", "وكل" }) && prop(i, "lex") == "كُلّ")))
                continue;
            put(v, relative, "relative-pronoun");
        }
    }
    nominal(ts, begin, end, out, preps, punctuation);
    tagged(ts, begin, end, out, preps);
    // Keep these lexical repairs last. A question prefix, an
    // imperative object and an active participle are all valid elsewhere.
    for (size_t i = begin + 1; i + 1 < end; ++i) {
        if (out[i].index >= 0) continue;
        const S & w = word(i);
        if (w == "أوحي" &&
            ((prop(i, "prc3") == ">a_ques" && prop(i, "prc2") == "wa_conj" &&
              one(prop(i, "pos"), { "noun", "adj", "noun_prop" })) ||
             (prop(i, "pos") == "verb" && prop(i, "asp") == "c" && prop(i, "lex") == "أَوْحَى" &&
              one(word(i - 1), { "قد", "لقد", "بما", "فيما" }))) &&
            one(word(i + 1), { "إلى", "إليه", "إليها", "إليك", "إليهم" }) &&
            one(word(i - 1), { "ولهذا", "فلذلك", "ولذلك", "قد", "لقد", "بما", "فيما" }) && punctuation != "؟" &&
            punctuation != "?") {
            // The first pass may treat إليك as an imperative interjection.
            // Verify a prepositional analysis without guessing the addressee's gender.
            if (find(ts[i + 1], [](const Analysis & a) { return field(a, "pos") == "prep"; }) < 0) continue;
            put(i,
                find(ts[i],
                     [](const Analysis & a) {
                         return field(a, "pos") == "verb" && field(a, "lex") == "أَوْحَى" && field(a, "root") == "و.ح.ي" &&
                                field(a, "asp") == "p" && field(a, "vox") == "p" && field(a, "diac") == "أُوْحِيَ";
                     }),
                "passive-revelation");
        } else if (w == "مسكنه" && word(i - 1) == "الذي" && prop(i - 1, "pos") == "pron_rel" &&
                   prop(i, "pos") == "verb" && prop(i, "asp") == "c" && prop(i, "enc0") == "3ms_dobj" &&
                   prop(i + 1, "pos") == "noun" && prop(i + 1, "cas") == "n" && prop(i + 1, "stt") == "d" &&
                   word(i + 1).find("ال") == 0) {
            // A relative clause with a definite predicate.
            // مُسَكِّنُهُ (his painkiller) is another nominative candidate.
            put(i,
                find(ts[i],
                     [](const Analysis & a) {
                         return field(a, "pos") == "noun" && field(a, "lex") == "مَسْكَن" && field(a, "root") == "س.ك.ن" &&
                                field(a, "cas") == "n" && field(a, "stt") == "c" && field(a, "enc0") == "3ms_poss";
                     }),
                "relative-residence");
        } else if (i + 2 < end && one(w, { "منعم", "منعمة" }) && word(i - 1) == "إما" && word(i + 1) == "وإما" &&
                   word(i + 2) == (w == "منعم" ? "معذب" : "معذبة") && prop(i, "lex") == "مُنْعِم" &&
                   prop(i + 2, "lex") == "مُعَذَّب" && prop(i + 2, "pos") == "adj" &&
                   one(prop(i + 2, "cas"), { "n", "a", "g" }) && prop(i + 2, "num") == "s" &&
                   prop(i + 2, "stt") == "i") {
            // Opposed passive predicates: blessed or tormented.
            put(i,
                find(ts[i],
                     [&](const Analysis & a) {
                         return field(a, "pos") == "adj" && field(a, "lex") == "مُنَعَّم" && field(a, "root") == "ن.ع.م" &&
                                field(a, "gen") == (w == "منعم" ? "m" : "f") && field(a, "enc0") == "0" &&
                                field(a, "gen") == prop(i + 2, "gen") && field(a, "cas") == prop(i + 2, "cas") &&
                                field(a, "stt") == "i" && field(a, "num") == "s";
                     }),
                "opposed-participles");
        }
    }
}
} // namespace crisparabic::classical
