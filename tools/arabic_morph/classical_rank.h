#pragma once

// Keep the portable feature rules in sync with classical_rank.dart.
#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace classical_arabic {

using Analysis = std::unordered_map<std::string, std::string>;

inline std::string feature(const Analysis & analysis, const char * name) {
    const auto item = analysis.find(name);
    return item == analysis.end() ? std::string() : item->second;
}

// The Arabic blocks used here are all encoded as two-byte UTF-8 sequences.
inline uint32_t arabic_codepoint(const std::string & word, size_t i) {
    const auto head = static_cast<unsigned char>(word[i]);
    if (head != 0xd8 && head != 0xd9) return 0;
    if (i + 1 == word.size()) return 0;
    const auto tail = static_cast<unsigned char>(word[i + 1]);
    return (tail & 0xc0) == 0x80 ? ((head & 0x1f) << 6) | (tail & 0x3f) : 0;
}

inline std::string spelling(std::string word) {
    const char * decomposed[] = { "آ", "أ", "إ", "ؤ", "ئ" };
    const char * composed[] = { "آ", "أ", "إ", "ؤ", "ئ" };
    for (size_t j = 0; j < 5; ++j) {
        size_t pos = 0;
        while ((pos = word.find(decomposed[j], pos)) != std::string::npos) {
            word.replace(pos, 4, composed[j]);
            pos += 2;
        }
    }
    std::string result;
    for (size_t i = 0; i < word.size();) {
        const auto cp = arabic_codepoint(word, i);
        const size_t bytes = cp == 0 ? 1 : 2;
        if (cp == 0x0671) result += "ا";
        else if (cp != 0x0640 && cp != 0x0670 && (cp < 0x064b || cp > 0x0652)) result.append(word, i, bytes);
        i += bytes;
    }
    return result;
}

inline bool begins_with(const std::string & word, const char * prefix) {
    return word.compare(0, std::char_traits<char>::length(prefix), prefix) == 0;
}

inline bool has_article(const std::string & word) {
    const char * prefixes[] = { "ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل" };
    for (const char * prefix : prefixes) {
        if (begins_with(word, prefix)) return true;
    }
    return false;
}

inline bool arabic_word(const std::string & word) {
    if (word.empty()) return false;
    for (size_t i = 0; i < word.size(); i += 2) {
        const auto cp = arabic_codepoint(word, i);
        if (!((cp >= 0x0621 && cp <= 0x063a) || (cp >= 0x0641 && cp <= 0x064a))) return false;
    }
    return true;
}

inline bool nominal(const Analysis & analysis) {
    const auto pos = feature(analysis, "pos");
    return pos == "noun" || begins_with(pos, "noun_") || pos == "adj" || begins_with(pos, "adj_");
}

inline bool likely_construct(const std::string & previous, const std::vector<Analysis> & analyses,
                             const std::vector<uint32_t> & ranks) {
    if (ranks.empty() || !arabic_word(previous) || has_article(previous)) return false;
    const auto best = *std::min_element(ranks.begin(), ranks.end());
    bool has_construct = false;
    for (size_t i = 0; i < analyses.size(); ++i) {
        if (ranks[i] != best) continue;
        if (!nominal(analyses[i])) return false;
        const auto enclitic = feature(analyses[i], "enc0");
        if (feature(analyses[i], "stt") == "c" &&
            (enclitic.empty() || enclitic == "0" || enclitic == "na") &&
            spelling(feature(analyses[i], "diac")) == previous) {
            has_construct = true;
        }
    }
    return has_construct;
}

inline int spelling_penalty(const std::string & word, bool article, const Analysis & analysis) {
    if (article && feature(analysis, "prc3") == ">a_ques") return 2;
    return spelling(feature(analysis, "diac")) == word ? 0 : 1;
}

inline int case_penalty(const Analysis & analysis) {
    if (!nominal(analysis)) return 1;
    const auto grammatical_case = feature(analysis, "cas");
    if (grammatical_case == "g") return 0;
    return grammatical_case == "n" || grammatical_case == "a" ? 2 : 1;
}

// Returns an ordinal per input candidate. Raw model group ranks stay separate.
inline std::vector<size_t> rank(const std::string & word, const std::vector<Analysis> & analyses,
                                const std::vector<uint32_t> & native_ranks, const std::string & previous_word,
                                const std::vector<Analysis> & previous_analyses,
                                const std::vector<uint32_t> & previous_native_ranks) {
    const auto normalized = spelling(word);
    const auto previous = spelling(previous_word);
    const bool article = has_article(normalized);
    const bool follows_preposition = previous == "من" || previous == "إلى" || previous == "عن" ||
                                     previous == "على" || previous == "في";
    const bool follows_construct = article && likely_construct(previous, previous_analyses, previous_native_ranks);
    std::vector<std::tuple<int, int, uint32_t, int, size_t>> keys;
    keys.reserve(analyses.size());
    for (size_t i = 0; i < analyses.size(); ++i) {
        keys.emplace_back(spelling_penalty(normalized, article, analyses[i]),
                          follows_preposition ? case_penalty(analyses[i]) : 0,
                          native_ranks.empty() ? 0 : native_ranks[i],
                          follows_construct ? case_penalty(analyses[i]) : 0, i);
    }
    std::sort(keys.begin(), keys.end());
    std::vector<size_t> inverse(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) inverse[std::get<4>(keys[i])] = i;
    return inverse;
}

} // namespace classical_arabic
