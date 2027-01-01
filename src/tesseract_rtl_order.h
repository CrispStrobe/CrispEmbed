#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tesseract_rtl {
enum class script { unknown, hebrew, persian };

// Identify the measured tessdata_best networks by source digest. Never infer
// direction from a filename or the characters guessed by a different model.
inline script source_script(const std::string & digest) {
    if (digest == "dbaa827aea6bc21215638447f17783a1004987c2d0bf5573d111fee397abdae5") return script::hebrew;
    if (digest == "99e420969b5ddd2cb135b416316a7ed417c59c4faf9e0d28941348f6448114df") return script::persian;
    return script::unknown;
}

inline bool letter(script lang, uint32_t cp) {
    if (lang == script::hebrew) return cp >= 0x05d0 && cp <= 0x05ea;
    return lang == script::persian &&
           ((cp >= 0x0621 && cp <= 0x063a) || (cp >= 0x0641 && cp <= 0x064a) || cp == 0x067e || cp == 0x0686 ||
            cp == 0x0698 || cp == 0x06a9 || cp == 0x06af || cp == 0x06cc);
}

// Hebrew prose without digits may contain repeated internal spaces,
// commas, periods, colons, semicolons, question marks and exclamation marks.
// Otherwise require unmarked words separated by single spaces and at most
// one standalone number with a single optional dot, colon or slash.
// On rejection, keep the original bytes and confidence alignment intact.
inline bool to_logical(script lang, std::string & text, std::vector<float> & scores) {
    if (lang == script::unknown || text.empty()) return false;
    std::vector<size_t> offsets;
    size_t number_begin = 0, number_end = 0;
    uint32_t digit_base = 0;
    bool separator = false, prose_only = false;
    bool in_word = false, has_letter = false;
    for (size_t i = 0; i < text.size();) {
        offsets.push_back(i);
        uint32_t cp = static_cast<unsigned char>(text[i++]);
        // All supported code points have one or two UTF-8 bytes.
        if (cp >= 0x80) {
            if (cp < 0xc2 || cp > 0xdf || i == text.size()) return false;
            const auto next = static_cast<unsigned char>(text[i++]);
            if ((next & 0xc0) != 0x80) return false;
            cp = ((cp & 31) << 6) | (next & 63);
        }
        if (cp == ' ') {
            if (!in_word) {
                if (lang != script::hebrew || number_end || offsets.size() == 1) return false;
                prose_only = true;
            }
            if (digit_base && number_end != offsets.size() - 1) return false;
            in_word = false;
            digit_base = 0;
        } else if (letter(lang, cp)) {
            if (digit_base) return false;
            has_letter = in_word = true;
        } else if (lang == script::hebrew && !number_end &&
                   (cp == '.' || cp == ',' || cp == '?' || cp == '!' || cp == ':' || cp == ';')) {
            prose_only = in_word = true;
        } else if (cp == '.' || cp == ':' || cp == '/') {
            // number_end is exclusive. A following digit must extend it
            // past this separator before the word can end.
            if (!digit_base || separator) return false;
            separator = true;
        } else {
            uint32_t base = 0;
            for (uint32_t zero : { 0x30u, 0x660u, 0x6f0u }) {
                if (cp >= zero && cp < zero + 10) base = zero;
            }
            if (prose_only || !base || (in_word && digit_base != base) || (!in_word && number_end)) return false;
            if (!in_word) number_begin = offsets.size() - 1;
            number_end = offsets.size();
            digit_base = base;
            in_word = true;
        }
    }
    const size_t count = offsets.size();
    if (!in_word || (digit_base && number_end != count) || !has_letter || (!scores.empty() && scores.size() != count))
        return false;
    offsets.push_back(text.size());
    std::string logical;
    logical.reserve(text.size());
    std::vector<float> aligned;
    aligned.reserve(scores.size());
    for (size_t i = count; i-- > 0;) {
        const size_t j = (i >= number_begin && i < number_end) ? number_begin + (number_end - 1 - i) : i;
        logical.append(text, offsets[j], offsets[j + 1] - offsets[j]);
        if (!scores.empty()) aligned.push_back(scores[j]);
    }
    text.swap(logical);
    scores.swap(aligned);
    return true;
}
} // namespace tesseract_rtl
