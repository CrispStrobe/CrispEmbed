// src/core/token_offsets.h — where in the text each token came from.
//
// Tokenizers change text before they cut it (lower case, accents, width), and an
// unknown token says nothing about its length. So the tokens are matched against
// the text from left to right instead of adding up their lengths.

#pragma once

#include "core/bert_norm.h"
#include "core/bert_pretok.h"
#include "core/spm_norm.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace core_offsets {

struct piece {
    std::string text;     // surface text, without "##", "▁" or "Ġ"
    bool special = false; // [CLS], </s>: no place in the text
    bool unknown = false;
    bool starts_word = false; // says the tokenizer; false if it cannot tell
};

struct span {
    int start = -1, end = -1; // bytes, on character borders; -1 = none
};

// One character; a stray byte counts as one.
inline uint32_t next(const std::string & s, size_t & p) {
    const unsigned char c = (unsigned char)s[p];
    const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
    if (n == 1 || p + n > s.size()) {
        p++;
        return c < 0x80 ? c : 0xFFFD;
    }
    uint32_t cp = c & (0xFF >> (n + 1));
    for (size_t i = 1; i < n; i++) cp = (cp << 6) | ((unsigned char)s[p + i] & 0x3F);
    p += n;
    return cp;
}

inline bool blank(uint32_t cp) {
    return cp == ' ' || (cp >= 9 && cp <= 13) || cp == 0xA0 || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200A);
}

inline size_t skip_blanks(const std::string & s, size_t p, size_t end) {
    for (size_t q = p; p < end && blank(next(s, q)); p = q) {
    }
    return std::min(p, end);
}

// Can a word start at `p`? After a blank, and on both sides of a character that
// is a word of its own: punctuation, Chinese.
inline bool word_start(const std::string & s, size_t p) {
    const auto alone = [](uint32_t cp) { return core_bert::is_bert_punct(cp) || core_bert::is_cjk_ideograph(cp); };
    if (p == 0 || p >= s.size()) return true;
    size_t before = p - 1, at = p;
    while (before > 0 && ((unsigned char)s[before] & 0xC0) == 0x80) before--;
    const uint32_t last = next(s, before);
    return blank(last) || alone(last) || alone(next(s, at));
}

// The end of `piece` if it stands at `p`, as it is or folded as BERT and
// SentencePiece do; 0 otherwise.
inline size_t match(const std::string & s, size_t p, const std::string & piece) {
    if (s.compare(p, piece.size(), piece) == 0) return p + piece.size();
    size_t done = 0;
    std::string folded[2];
    while (done < piece.size()) {
        if (p >= s.size()) return 0;
        const size_t from = p;
        const uint32_t cp = next(s, p);
        if (piece.compare(done, p - from, s, from, p - from) == 0) {
            done += p - from;
            continue;
        }
        folded[0].clear();
        folded[1].clear();
        core_bert::lower_strip_cp(cp, folded[0]);
        core_spm::normalize_cp(cp, folded[1]);
        const auto fits = [&](const std::string & f) { return piece.compare(done, f.size(), f) == 0; };
        if (!folded[0].empty() && fits(folded[0]))
            done += folded[0].size();
        else if (!folded[1].empty() && fits(folded[1]))
            done += folded[1].size();
        else if (done == 0 || !folded[0].empty())
            return 0;
    }
    // Marks that folding removed belong to the character before them.
    for (size_t q = p; p < s.size(); p = q) {
        folded[0].clear();
        core_bert::lower_strip_cp(next(s, q), folded[0]);
        if (!folded[0].empty()) break;
    }
    return p;
}

inline std::vector<span> locate(const std::string & s, const std::vector<piece> & pieces) {
    std::vector<span> out(pieces.size());
    std::vector<size_t> open; // tokens whose text is known only once the next one is found
    size_t pos = 0;

    // Shares s[pos, end) out among the open tokens, a word each.
    const auto close = [&](size_t end, bool to_end) {
        for (size_t i = 0; i < open.size(); i++) {
            const size_t start = skip_blanks(s, pos, end);
            if (start == end) {
                if (i) out[open[i]] = out[open[i - 1]];
                continue;
            }
            size_t stop = start, last = start;
            for (size_t q = start; q < end;) {
                const bool is_blank = blank(next(s, q));
                if (is_blank && (i + 1 < open.size() || !to_end)) break;
                if (!is_blank) last = std::min(q, end);
                stop = q;
            }
            out[open[i]] = { (int)start, (int)last };
            pos = std::min(stop, end);
        }
        open.clear();
    };

    for (size_t t = 0; t < pieces.size(); t++) {
        if (pieces[t].special) continue;
        if (pieces[t].unknown) {
            open.push_back(t);
            continue;
        }
        const std::string text = pieces[t].text.substr(skip_blanks(pieces[t].text, 0, pieces[t].text.size()));
        if (text.empty()) continue;
        // Straight on; or a little further, past characters the tokenizer dropped;
        // or anywhere after an unknown token, which has at least one character.
        size_t from = skip_blanks(s, pos, s.size()), at = from, end = 0;
        if (!open.empty() && from < s.size()) next(s, from);
        const auto search = [&](bool at_word) {
            at = from;
            for (int steps = 0; at < s.size() && (steps <= 8 || !open.empty()); steps++) {
                at = skip_blanks(s, at, s.size());
                if (at >= s.size() || ((!at_word || word_start(s, at)) && (end = match(s, at, text)))) break;
                next(s, at);
            }
        };
        // The end of an unknown word can look like the next one ("Ƣanna anna").
        if (!open.empty() && pieces[t].starts_word) search(true);
        if (!end) search(false);
        if (!end) {
            open.push_back(t);
            continue;
        }
        close(at, true);
        out[t] = { (int)at, (int)end };
        pos = end;
    }
    close(s.size(), false);

    // Byte-level vocabularies can cut a character in two.
    const auto inside = [&](int p) { return p < (int)s.size() && ((unsigned char)s[p] & 0xC0) == 0x80; };
    for (auto & x : out) {
        if (x.start < 0) continue;
        while (x.start > 0 && inside(x.start)) x.start--;
        while (inside(x.end)) x.end++;
    }
    return out;
}

} // namespace core_offsets
