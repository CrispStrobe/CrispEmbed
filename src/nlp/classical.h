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
inline int genitive(const Token & t, bool construct) {
    auto & b = base(t);
    auto f = field(b, "diac");
    if (field(b, "lex").empty() || !(ends(f, "ٌ") || ends(f, "ٍ") || (construct && (ends(f, "ُ") || ends(f, "ِ")))))
        return -1;
    f.replace(f.size() - 2, 2, construct ? "ِ" : "ٍ");
    return find(t, [&](const Analysis & a) {
        if (field(a, "cas") != "g" || field(a, "diac") != f) return false;
        for (auto k : { "lex", "pos", "root", "num", "gen" })
            if (field(a, k) != field(b, k)) return false;
        return true;
    });
}
// [begin,end) is a contiguous punctuation-free span. The host can split
// spans at editorial decisions to keep them independent of later rankings.
inline void rank(const std::vector<Token> & ts, size_t begin, size_t end, std::vector<Choice> & out) {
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
        } else if (!other && prop(i, "pos") == "noun_quant" && prop(i, "cas") == "n" &&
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
    // Demonstratives can be indeclinable. Retain the unspecified case
    // when the database offers no genitive. Leave ambiguous من to hosts
    // with punctuation evidence for direct questions.
    static const std::map<S, S> demonstratives = {
        { "هذا", "هَٰذَا" }, { "هذه", "هَٰذِهِ" }, { "ذلك", "ذَٰلِكَ" }, { "تلك", "تِلْكَ" }, { "هؤلاء", "هَٰؤُلَاءِ" }
    };
    static const std::map<S, S> adverbs = { { "مع", "مَعَ" },   { "عند", "عِنْدَ" }, { "قبل", "قَبْلَ" },
                                            { "بعد", "بَعْدَ" }, { "بين", "بَيْنَ" }, { "وبين", "وَبَيْنَ" } };
    for (size_t i = begin; i + 1 < end; ++i) {
        const auto & w = word(i);
        const size_t j = i + 1;
        if (preps.count(w) && w != "من" && demonstratives.count(word(j))) {
            int p = exact(ts[i], preps.at(w), "prep"), d = -1;
            for (auto cas : { "g", "u" }) {
                d = find(ts[j], [&](const Analysis & a) {
                    return field(a, "pos") == "pron_dem" && field(a, "diac") == demonstratives.at(word(j)) &&
                           field(a, "cas") == cas;
                });
                if (d >= 0) break;
            }
            if (p < 0 || d < 0) continue;
            put(i, p, "demonstrative-preposition");
            put(j, d, "demonstrative");
            const size_t k = j + 1;
            if (k >= end || word(k).find("ال") != 0 || prop(k, "pos") != "noun") continue;
            const auto & dem = ts[j].analyses[d];
            const auto & num = field(dem, "num");
            const auto & gen = field(dem, "gen");
            if ((prop(k, "num") == "p" && (num == "p" || (num == "s" && gen == "f"))) ||
                (num == "s" && prop(k, "num") == "s" && !gen.empty() && gen == prop(k, "gen")))
                put(k, genitive(ts[k], true), "demonstrative-agreement");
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
        if (w == "قبل" && !one(word(j), { "بلوغ", "الانتهاء", "الفراغ", "الوصول", "دخول", "طلوع", "غروب", "الفجر" }))
            continue;
        const int adverb = find(ts[i], [&](const Analysis & a) {
            return field(a, "pos") == "noun" && field(a, "cas") == "a" && field(a, "diac") == it->second;
        });
        if (adverb < 0) continue;
        if (prop(j, "pos") == "pron_dem") {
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
    // Keep mood changes within the baseline stem and voice. Leave frames
    // with an independent stem or voice preference to the host for now.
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
            if ((!until && prop(i, "pos") != g.pos) || prop(v, "pos") != "verb" ||
                !one(prop(v, "mod"), { "i", "j", "s" }) || prop(v, "lex").empty() ||
                one(prop(v, "root"), { "ط.ل.ع", "ع.ر.ف", "ر.ز.ق", "ف.ه.م" }))
                continue;
            int p = exact(ts[i], g.form, g.pos);
            int verb = find(ts[v], [&](const Analysis & a) {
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
            // Without question punctuation do not guess after على or إلى.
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
            } else if (!(w == "إلا" || (w == "الناس" && i > begin && word(i - 1) == "من") ||
                         (one(w, { "رأي", "إيمان" }) && prop(i, "pos") == "noun") ||
                         (one(w, { "كل", "وكل" }) && prop(i, "lex") == "كُلّ")))
                continue;
            put(v, relative, "relative-pronoun");
        }
    }
}
} // namespace crisparabic::classical
