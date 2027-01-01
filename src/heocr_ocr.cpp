// HeOCR Hebrew handwriting line reader (Apache-2.0).  Native ggml port of the
// HTR-VT ONNX family:
//   HeOCR/heocr-reader-handwriting v1.4 (8 layers, 512d, 8 heads, 2048 FFN)
//   and its distilled sibling HeOCR/heocr-reader-handwriting-mobile v1.0
//   (4 layers, 256d, 4 heads, 768 FFN, static int8 QDQ convolutions).
// Graph: conv stem (80) -> heocr.cnn_channels residual conv blocks (5 for both
// models, ReLU, MaxPool 2x2,2x2,2x1,2x1) -> flatten [T, 320*4] -> projection ->
// learned positional table -> heocr.num_layers transformer encoder layers
// (heocr.hidden_size, heocr.num_heads x head_dim 64, heocr.ffn_size FFN, exact
// GELU) -> final LayerNorm -> 55-class head.  The ONNX LogSoftmax is applied
// analytically on the raw logits for decoding.  All topology values come from
// the GGUF metadata (defaults = v1.4).
//
// Preprocessing, multi-width reading, CTC prefix beam search with the six-gram
// character LM and word prior, greedy-confidence scale selection and
// logical-order conversion mirror the upstream Python decoder
// (heocr.ocr.handwriting_reader + heocr.ocr.bidi) exactly; the priors and
// hyperparameters come from the GGUF metadata written by
// models/convert-heocr-to-gguf.py.

#include "heocr_ocr.h"

#include "crispembed_diff.h"

#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Pillow 12.x Resample.c uint8 bilinear resize (horizontal then vertical pass,
// 22-bit fixed-point coefficients, clip8 table semantics), used by upstream
// line_pixels() as image.convert('L').resize((width, 64), BILINEAR).
// ---------------------------------------------------------------------------
constexpr int kPrecisionBits = 22;
constexpr int kPrecisionScale = 1 << kPrecisionBits;

struct pillow_coeffs {
    int ksize = 0;
    std::vector<int> bounds; // 2 per output index
    std::vector<int> kk;     // ksize fixed-point ints per output index
};

inline double bilinear_filter(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return 1.0 - x;
    return 0.0;
}

pillow_coeffs pillow_precompute(int in_size, int out_size) {
    pillow_coeffs c;
    const double scale = (double)in_size / (double)out_size;
    double filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 1.0 * filterscale;
    c.ksize = (int)std::ceil(support) * 2 + 1;
    c.bounds.assign((size_t)out_size * 2, 0);
    c.kk.assign((size_t)out_size * (size_t)c.ksize, 0);
    std::vector<double> kd((size_t)c.ksize);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) {
            const double w = bilinear_filter((x + xmin - center + 0.5) * ss);
            kd[(size_t)x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) kd[(size_t)x] /= ww;
        }
        for (int x = xmax; x < c.ksize; x++) kd[(size_t)x] = 0.0;
        c.bounds[(size_t)xx * 2 + 0] = xmin;
        c.bounds[(size_t)xx * 2 + 1] = xmax;
        for (int x = 0; x < c.ksize; x++) {
            const double v = kd[(size_t)x];
            c.kk[(size_t)xx * c.ksize + (size_t)x] =
                v < 0.0 ? (int)(-0.5 + v * (double)kPrecisionScale) : (int)(0.5 + v * (double)kPrecisionScale);
        }
    }
    return c;
}

inline uint8_t pillow_clip8(int v) {
    const int idx = v >> kPrecisionBits;
    if (idx < 0) return 0;
    if (idx > 255) return 255;
    return (uint8_t)idx;
}

std::vector<uint8_t> pillow_bilinear_resize_u8(const uint8_t * src, int w, int h, int dst_w, int dst_h) {
    const pillow_coeffs ch = pillow_precompute(w, dst_w);
    const pillow_coeffs cv = pillow_precompute(h, dst_h);
    std::vector<uint8_t> tmp((size_t)dst_w * h);
    for (int yy = 0; yy < h; yy++) {
        const uint8_t * row = src + (size_t)yy * w;
        for (int xx = 0; xx < dst_w; xx++) {
            const int xmin = ch.bounds[(size_t)xx * 2 + 0];
            const int xmax = ch.bounds[(size_t)xx * 2 + 1];
            const int * k = ch.kk.data() + (size_t)xx * ch.ksize;
            int ss0 = 1 << (kPrecisionBits - 1);
            for (int x = 0; x < xmax; x++) ss0 += (int)row[x + xmin] * k[x];
            tmp[(size_t)yy * dst_w + xx] = pillow_clip8(ss0);
        }
    }
    std::vector<uint8_t> out((size_t)dst_w * dst_h);
    for (int yy = 0; yy < dst_h; yy++) {
        const int ymin = cv.bounds[(size_t)yy * 2 + 0];
        const int ymax = cv.bounds[(size_t)yy * 2 + 1];
        const int * k = cv.kk.data() + (size_t)yy * cv.ksize;
        for (int xx = 0; xx < dst_w; xx++) {
            int ss0 = 1 << (kPrecisionBits - 1);
            for (int y = 0; y < ymax; y++) ss0 += (int)tmp[(size_t)(y + ymin) * dst_w + xx] * k[y];
            out[(size_t)yy * dst_w + xx] = pillow_clip8(ss0);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------
std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = 0;
        size_t n = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            n = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((uint32_t)(c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) |
                 ((unsigned char)s[i + 2] & 0x3F);
            n = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((uint32_t)(c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
                 (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            n = 4;
        } else {
            cp = c;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

void utf8_append(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char)cp;
    } else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
}

std::string utf8_from_cp(uint32_t cp) {
    std::string s;
    utf8_append(s, cp);
    return s;
}

// Byte offset of the codepoint starting at index `ci` in `s`.
size_t cp_offset(const std::string & s, int ci) {
    size_t off = 0;
    int idx = 0;
    while (off < s.size() && idx < ci) {
        const unsigned char c = (unsigned char)s[off];
        size_t n = 1;
        if (c >= 0xF0)
            n = 4;
        else if (c >= 0xE0)
            n = 3;
        else if (c >= 0xC0)
            n = 2;
        off += n;
        idx++;
    }
    return off;
}

int cp_count(const std::string & s) {
    int n = 0;
    for (size_t i = 0; i < s.size(); i++) {
        const unsigned char c = (unsigned char)s[i];
        if ((c & 0xC0) != 0x80) n++;
    }
    return n;
}

std::string last_codepoints(const std::string & s, int k) {
    const int n = cp_count(s);
    if (k >= n) return s;
    return s.substr(cp_offset(s, n - k));
}

std::string last_codepoint_string(const std::string & s) {
    if (s.empty()) return std::string();
    return s.substr(cp_offset(s, cp_count(s) - 1));
}

// ---------------------------------------------------------------------------
// Unicode bidirectional ordering, mirroring heocr.ocr.bidi (_types, _levels,
// _reorder, logical_with_order, logical_left_to_right).  Only the character
// repertoire of the HeOCR alphabet plus Latin/digits/punctuation is classified;
// any other character falls back to ON.
// ---------------------------------------------------------------------------
enum bidi_kind { B_L, B_R, B_AL, B_EN, B_AN, B_ES, B_CS, B_ET, B_ON, B_WS, B_NSM, B_BN };

bool is_py_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
        cp == 0x3000)
        return true;
    return cp >= 0x2000 && cp <= 0x200A;
}

bidi_kind bidi_class(uint32_t cp) {
    if (cp < 0x80) {
        const char c = (char)cp;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return B_L;
        if (c >= '0' && c <= '9') return B_EN;
        if (c == '+' || c == '-') return B_ES;
        if (c == ',' || c == '.' || c == ':' || c == '/') return B_CS;
        if (c == '#' || c == '$' || c == '%') return B_ET;
        if (c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == ' ') return B_WS;
        if (cp == 0x1B) return B_BN;
        return B_ON;
    }
    if (cp >= 0x05D0 && cp <= 0x05EA) return B_R;
    if (cp >= 0x05F0 && cp <= 0x05F2) return B_R;
    if ((cp >= 0x0590 && cp <= 0x05BD) || cp == 0x05BF || (cp >= 0x05C1 && cp <= 0x05C2) || cp == 0x05C4 ||
        cp == 0x05C5 || cp == 0x05C7 || (cp >= 0x0610 && cp <= 0x061A) || (cp >= 0x064B && cp <= 0x065F) ||
        cp == 0x0670 || (cp >= 0x06D6 && cp <= 0x06ED))
        return B_NSM;
    if ((cp >= 0x0620 && cp <= 0x063F) || (cp >= 0x0641 && cp <= 0x064A) || cp == 0x0671 ||
        (cp >= 0x066E && cp <= 0x06D3))
        return B_AL;
    if (cp >= 0x0660 && cp <= 0x0669) return B_AN;
    if (cp >= 0x06F0 && cp <= 0x06F9) return B_AN;
    if (cp == 0x200E) return B_L;
    if (cp == 0x200F) return B_R;
    if (cp == 0x00A0) return B_CS;
    if (cp >= 0x202A && cp <= 0x202E) return B_BN;
    if (cp >= 0x2066 && cp <= 0x2069) return B_BN;
    if (cp == 0x061C) return B_BN;
    return B_ON;
}

bool is_mirrored(uint32_t cp, uint32_t & out) {
    switch (cp) {
    case '(':
        out = ')';
        return true;
    case ')':
        out = '(';
        return true;
    case '[':
        out = ']';
        return true;
    case ']':
        out = '[';
        return true;
    case '{':
        out = '}';
        return true;
    case '}':
        out = '{';
        return true;
    case '<':
        out = '>';
        return true;
    case '>':
        out = '<';
        return true;
    case 0x00AB:
        out = 0x00BB;
        return true; // « »
    case 0x00BB:
        out = 0x00AB;
        return true;
    case 0x2039:
        out = 0x203A;
        return true; // ‹ ›
    case 0x203A:
        out = 0x2039;
        return true;
    case 0x2264:
        out = 0x2265;
        return true; // ≤ ≥
    case 0x2265:
        out = 0x2264;
        return true;
    default:
        return false;
    }
}

bool bracket_open(uint32_t cp) {
    return cp == '(' || cp == '[' || cp == '{';
}
bool bracket_close(uint32_t cp) {
    return cp == ')' || cp == ']' || cp == '}';
}
uint32_t bracket_match_open(uint32_t cp) {
    return cp == '(' ? ')' : cp == '[' ? ']' : cp == '{' ? '}' : 0;
}

// Python string membership tests: kind in "LR" etc. on the single-letter kinds.
char kind_char(bidi_kind k) {
    switch (k) {
    case B_L:
        return 'L';
    case B_R:
        return 'R';
    case B_EN:
        return 'E';
    case B_ES:
        return 'S';
    case B_CS:
        return 'C';
    case B_ET:
        return 'T';
    case B_ON:
        return 'O';
    case B_WS:
        return 'W';
    default:
        return '?';
    }
}

// Kinds in the _types fix-up are tracked as single chars: 'L','R','E'(EN),'S','C','T','O'.
std::vector<char> bidi_types(const std::vector<uint32_t> & cps, char base) {
    const size_t n = cps.size();
    std::vector<char> t(n, 'O');
    for (size_t i = 0; i < n; i++) {
        bidi_kind k = bidi_class(cps[i]);
        if (k == B_AL) k = B_R;
        if (k == B_NSM || k == B_BN) {
            t[i] = i ? t[i - 1] : base;
        } else if (k == B_AN) {
            t[i] = 'A';
        } else if (k == B_WS) {
            t[i] = 'W';
        } else if (k == B_ES) {
            t[i] = 'S';
        } else if (k == B_CS) {
            t[i] = 'C';
        } else if (k == B_ET) {
            t[i] = 'T';
        } else if (k == B_ON) {
            t[i] = 'O';
        } else {
            t[i] = kind_char(k);
        }
    }
    // W4: single ES/CS between EN becomes EN.
    for (size_t i = 1; i + 1 < n; i++) {
        if ((t[i] == 'S' || t[i] == 'C') && t[i - 1] == 'E' && t[i + 1] == 'E') t[i] = 'E';
    }
    // W5: ET runs adjacent to EN become EN.
    size_t i = 0;
    while (i < n) {
        size_t stop = i;
        while (stop < n && t[stop] == 'T') stop++;
        if (stop > i && ((i && t[i - 1] == 'E') || (stop < n && t[stop] == 'E'))) {
            for (size_t k = i; k < stop; k++) t[k] = 'E';
        }
        i = std::max(stop, i + 1);
    }
    // W7: EN becomes L after L; everything not L/R/EN becomes ON.
    char strong = 0;
    for (size_t k = 0; k < n; k++) {
        if (t[k] == 'L' || t[k] == 'R') {
            strong = t[k];
        } else if (t[k] == 'E') {
            if (strong == 'L') t[k] = 'L';
        } else {
            t[k] = 'O';
        }
    }
    return t;
}

char bidi_side(char kind) {
    return kind == 'E' ? 'R' : kind;
}

std::vector<int> bidi_levels(const std::vector<uint32_t> & cps, bool rtl, bool pair_brackets) {
    const size_t n = cps.size();
    const char base = rtl ? 'R' : 'L';
    std::vector<char> t = bidi_types(cps, base);
    if (!rtl) {
        char strong = 'L';
        for (size_t i = 0; i < n; i++) {
            if (t[i] == 'L' || t[i] == 'R')
                strong = t[i];
            else if (t[i] == 'E' && strong == 'L')
                t[i] = 'L';
        }
    }
    if (pair_brackets) {
        std::vector<std::pair<size_t, size_t>> pairs;
        std::vector<std::pair<uint32_t, size_t>> stack;
        for (size_t i = 0; i < n; i++) {
            if (t[i] != 'O') continue;
            if (bracket_open(cps[i])) {
                stack.push_back({ bracket_match_open(cps[i]), i });
            } else if (bracket_close(cps[i])) {
                for (int k = (int)stack.size() - 1; k >= 0; k--) {
                    if (stack[(size_t)k].first == cps[i]) {
                        pairs.push_back({ stack[(size_t)k].second, i });
                        stack.resize((size_t)k);
                        break;
                    }
                }
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto & pr : pairs) {
            const size_t one = pr.first, two = pr.second;
            bool has_base = false, has_any = false;
            for (size_t k = one + 1; k < two; k++) {
                const char s = bidi_side(t[k]);
                if (s == 'O') continue;
                has_any = true;
                if (s == base) has_base = true;
            }
            if (has_base) {
                t[one] = base;
                t[two] = base;
            } else if (has_any) {
                char before = base;
                for (size_t k = one; k > 0; k--) {
                    if (t[k - 1] != 'O') {
                        before = bidi_side(t[k - 1]);
                        break;
                    }
                }
                t[one] = before;
                t[two] = before;
            }
        }
    }
    // N1/N2: runs of ON take the surrounding type when equal, else base.
    {
        size_t i = 0;
        while (i < n) {
            size_t stop = i;
            while (stop < n && t[stop] == 'O') stop++;
            if (stop > i) {
                const char before = i ? bidi_side(t[i - 1]) : base;
                const char after = stop < n ? bidi_side(t[stop]) : base;
                const char fill = before == after ? before : base;
                for (size_t k = i; k < stop; k++) t[k] = fill;
            }
            i = std::max(stop, i + 1);
        }
    }
    std::vector<int> levels(n);
    for (size_t i = 0; i < n; i++) {
        if (rtl)
            levels[i] = t[i] == 'L' ? 2 : t[i] == 'R' ? 1 : t[i] == 'E' ? 2 : 1;
        else
            levels[i] = t[i] == 'L' ? 0 : t[i] == 'R' ? 1 : t[i] == 'E' ? 2 : 1;
    }
    for (size_t i = n; i-- > 0;) {
        if (!is_py_space(cps[i])) break;
        levels[i] = rtl ? 1 : 0;
    }
    return levels;
}

bool bidi_balanced(const std::vector<uint32_t> & cps) {
    std::vector<uint32_t> stack;
    for (uint32_t cp : cps) {
        if (bracket_open(cp)) {
            stack.push_back(bracket_match_open(cp));
        } else if (bracket_close(cp)) {
            if (stack.empty() || stack.back() != cp) return false;
            stack.pop_back();
        }
    }
    return stack.empty();
}

std::vector<uint32_t> bidi_reorder(const std::vector<uint32_t> & cps, bool rtl, bool pair_brackets) {
    const std::vector<int> levels = bidi_levels(cps, rtl, pair_brackets);
    const size_t n = cps.size();
    std::vector<uint32_t> chars(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t m = 0;
        if ((levels[i] % 2) && is_mirrored(cps[i], m))
            chars[i] = m;
        else
            chars[i] = cps[i];
    }
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;
    int max_level = 0;
    for (int lv : levels) max_level = std::max(max_level, lv);
    for (int level = max_level; level > 0; level--) {
        size_t i = 0;
        while (i < n) {
            size_t stop = i;
            while (stop < n && levels[order[stop]] >= level) stop++;
            std::reverse(order.begin() + (long)i, order.begin() + (long)stop);
            i = std::max(stop, i + 1);
        }
    }
    std::vector<uint32_t> out;
    out.reserve(n);
    for (size_t idx : order) {
        const uint32_t cp = chars[idx];
        if (cp == 0x200E || cp == 0x200F || cp == 0x061C || (cp >= 0x202A && cp <= 0x202E) ||
            (cp >= 0x2066 && cp <= 0x2069))
            continue;
        out.push_back(cp);
    }
    return out;
}

std::string bidi_reorder_str(const std::string & input, bool rtl, bool pair_brackets, bool logical_with_order_rule) {
    const std::vector<uint32_t> cps = utf8_decode(input);
    std::vector<uint32_t> res = bidi_reorder(cps, rtl, pair_brackets);
    if (logical_with_order_rule) {
        bool has_open = false;
        for (uint32_t cp : cps)
            if (bracket_open(cp)) {
                has_open = true;
                break;
            }
        if (has_open && bidi_balanced(cps) && !bidi_balanced(res)) {
            std::vector<uint32_t> paired = bidi_reorder(cps, true, true);
            if (bidi_balanced(paired)) res = paired;
        }
    }
    std::string out;
    for (uint32_t cp : res) utf8_append(out, cp);
    return out;
}

std::string logical_with_order(const std::string & visual) {
    return bidi_reorder_str(visual, true, false, true);
}
std::string logical_left_to_right(const std::string & visual) {
    return bidi_reorder_str(visual, false, true, false);
}

// ---------------------------------------------------------------------------
// Decoder priors (character six-gram counts + word unigram prior) parsed from
// the GGUF metadata text written by models/convert-heocr-to-gguf.py.
// ---------------------------------------------------------------------------
struct heocr_priors {
    bool loaded = false;
    int order = 6;
    double backoff = 0.4;
    double log_backoff = std::log(0.4);
    long long char_total = 1;
    std::vector<std::unordered_map<std::string, long long>> counts; // index = key length
    long long word_total = 1;
    double oov_logprob = -14.0;
    double prefix_discount = -2.5;
    std::unordered_map<std::string, long long> word_counts;
    mutable std::unordered_map<std::string, double> char_cache;
    mutable std::unordered_map<std::string, double> word_cache;

    double char_logprob(const std::string & context_in, const std::string & ch) const;
    double word_bonus(const std::string & visual_word) const;
};

bool parse_priors(const std::string & text, heocr_priors & p) {
    if (text.empty()) return false;
    std::vector<std::string> lines;
    {
        size_t start = 0;
        while (start < text.size()) {
            size_t nl = text.find('\n', start);
            if (nl == std::string::npos) nl = text.size();
            if (nl > start) lines.push_back(text.substr(start, nl - start));
            start = nl + 1;
        }
    }
    size_t li = 0;
    if (li >= lines.size() || lines[li].rfind("heocr-handwriting-decoder-priors 1", 0) != 0) return false;
    li++;
    if (li >= lines.size()) return false;
    {
        char tag[16] = { 0 };
        int order = 0;
        double backoff = 0.0;
        long long total = 0;
        if (sscanf(lines[li].c_str(), "%15s %d %lf %lld", tag, &order, &backoff, &total) != 4) return false;
        if (std::string(tag) != "char" || order < 1 || order > 10 || total < 1) return false;
        p.order = order;
        p.backoff = backoff;
        p.log_backoff = std::log(backoff);
        p.char_total = total;
        p.counts.assign((size_t)order + 1, {});
        li++;
    }
    for (int n = 0; n <= p.order; n++) {
        if (li >= lines.size()) return false;
        char tag[16] = { 0 };
        long long count = 0;
        if (sscanf(lines[li].c_str(), "%15s %lld", tag, &count) != 2) return false;
        if (std::string(tag) != ("c" + std::to_string(n)) || count < 0) return false;
        li++;
        for (long long row = 0; row < count; row++) {
            if (li >= lines.size()) return false;
            const size_t tab = lines[li].find_last_of('\t');
            if (tab == std::string::npos) return false;
            const std::string key = lines[li].substr(0, tab);
            const long long value = strtoll(lines[li].c_str() + tab + 1, nullptr, 10);
            p.counts[(size_t)n][key] = value;
            li++;
        }
    }
    if (li >= lines.size()) return false;
    {
        char tag[16] = { 0 };
        long long total = 0;
        double oov = 0.0, discount = 0.0;
        if (sscanf(lines[li].c_str(), "%15s %lld %lf %lf", tag, &total, &oov, &discount) != 4) return false;
        if (std::string(tag) != "word" || total < 1) return false;
        p.word_total = total;
        p.oov_logprob = oov;
        p.prefix_discount = discount;
        li++;
    }
    if (li >= lines.size()) return false;
    {
        char tag[16] = { 0 };
        long long count = 0;
        if (sscanf(lines[li].c_str(), "%15s %lld", tag, &count) != 2) return false;
        if (std::string(tag) != "w" || count < 0) return false;
        li++;
        for (long long row = 0; row < count; row++) {
            if (li >= lines.size()) return false;
            const size_t tab = lines[li].find_last_of('\t');
            if (tab == std::string::npos) return false;
            p.word_counts[lines[li].substr(0, tab)] = strtoll(lines[li].c_str() + tab + 1, nullptr, 10);
            li++;
        }
    }
    p.loaded = true;
    return true;
}

double heocr_priors::char_logprob(const std::string & context_in, const std::string & ch) const {
    const std::string context = last_codepoints(context_in, order - 1);
    const std::string cache_key = context + "\x01" + ch;
    auto hit = char_cache.find(cache_key);
    if (hit != char_cache.end()) return hit->second;
    const int ctx_len = cp_count(context);
    double score = 0.0;
    bool found = false;
    double penalty = 0.0;
    for (int length = ctx_len; length >= 0; length--) {
        const std::string prefix = length ? last_codepoints(context, length) : std::string();
        long long numerator = 0;
        if ((size_t)(length + 1) < counts.size()) {
            auto it = counts[(size_t)length + 1].find(prefix + ch);
            if (it != counts[(size_t)length + 1].end()) numerator = it->second;
        }
        if (numerator) {
            long long denominator = 0;
            if (length) {
                auto it = counts[(size_t)length].find(prefix);
                if (it != counts[(size_t)length].end()) denominator = it->second;
            } else {
                denominator = char_total;
            }
            if (denominator) {
                score = penalty + std::log((double)numerator / (double)denominator);
                found = true;
                break;
            }
        }
        penalty += log_backoff;
    }
    if (!found) score = penalty + std::log(1.0 / (double)std::max(char_total, 1LL));
    char_cache[cache_key] = score;
    return score;
}

double heocr_priors::word_bonus(const std::string & visual_word) const {
    auto hit = word_cache.find(visual_word);
    if (hit != word_cache.end()) return hit->second;
    double logprob = 0.0;
    if (!visual_word.empty()) {
        const std::string word = logical_left_to_right(visual_word);
        const int ncp = cp_count(word);
        auto it = word_counts.find(word);
        if (it != word_counts.end() && it->second > 0) {
            logprob = std::log((double)it->second / (double)word_total);
        } else {
            const std::string first = last_codepoint_string(word.substr(0, cp_offset(word, 1)));
            static const uint32_t kPrefixes[] = { 0x05D1, 0x05D4, 0x05D5, 0x05DB, 0x05DC, 0x05DE, 0x05E9 };
            bool prefix_letter = false;
            if (ncp == 0 || word.empty()) {
                prefix_letter = false;
            } else {
                const std::vector<uint32_t> fcps = utf8_decode(first);
                if (!fcps.empty())
                    for (uint32_t cp : kPrefixes)
                        if (cp == fcps[0]) prefix_letter = true;
            }
            if (ncp > 2 && prefix_letter) {
                const std::string rest = word.substr(cp_offset(word, 1));
                auto it2 = word_counts.find(rest);
                if (it2 != word_counts.end() && it2->second > 0) {
                    logprob = std::log((double)it2->second / (double)word_total) + prefix_discount;
                } else {
                    logprob = oov_logprob;
                }
            } else {
                logprob = oov_logprob;
            }
        }
    }
    const double bonus = std::max(0.0, logprob - oov_logprob);
    word_cache[visual_word] = bonus;
    return bonus;
}

// ---------------------------------------------------------------------------
// torch-exact float32 helpers for the greedy CTC confidence (upstream
// handwriting_reader.greedy_confidence: SLEEF expf_u10 emulation + cascade sum)
// ---------------------------------------------------------------------------
inline float fma32(float a, float b, float c) {
    return std::fmaf(a, b, c);
}

float torch_expf(float d) {
    if (std::isnan(d)) return d;
    const float r_ln2 = 1.442695040888963407359924681001892137f;
    const float l2u = 0.693145751953125f;
    const float l2l = 1.428606765330187045e-06f;
    static const float poly[6] = { 0.000198527617612853646278381f, 0.00139304355252534151077271f,
                                   0.00833336077630519866943359f,  0.0416664853692054748535156f,
                                   0.166666671633720397949219f,    0.5f };
    const float q = ::nearbyintf(d * r_ln2);
    float s = fma32(q, -l2u, d);
    s = fma32(q, -l2l, s);
    float u = poly[0];
    for (int i = 1; i < 6; i++) u = fma32(u, s, poly[i]);
    u = 1.0f + fma32(s * s, u, s);
    int qi = (int)q;
    if (std::isnan(q)) qi = 0;
    if (qi < -300) qi = -300;
    if (qi > 300) qi = 300;
    u = ::ldexpf(u, qi);
    if (d < -104.0f) u = 0.0f;
    if (d > 104.0f) u = std::numeric_limits<float>::infinity();
    return u;
}

using vec4 = std::array<float, 4>;
using mat4 = std::array<vec4, 4>; // [row][lane]

inline void vec4_add(vec4 & a, const vec4 & b) {
    for (int k = 0; k < 4; k++) a[k] += b[k];
}

inline void mat4_add(mat4 & a, const mat4 & b) {
    for (int r = 0; r < 4; r++) vec4_add(a[(size_t)r], b[(size_t)r]);
}

inline void mat4_zero(mat4 & a) {
    for (int r = 0; r < 4; r++) a[(size_t)r] = vec4{ 0, 0, 0, 0 };
    a[0] = vec4{ 0, 0, 0, 0 };
}

// numpy 4-lane cascade sum over stacked 4-unit rows.
mat4 torch_cascade(const std::vector<mat4> & rows) {
    const int size = (int)rows.size();
    int ceil_log2 = 0;
    if (size > 1) {
        int v = size - 1;
        while (v > 0) {
            ceil_log2++;
            v >>= 1;
        }
    }
    const int level_power = std::max(4, ceil_log2 / 4);
    const int level_step = 1 << level_power;
    const int level_mask = level_step - 1;
    mat4 acc[4];
    for (int k = 0; k < 4; k++) mat4_zero(acc[k]);
    int i = 0;
    while (i + level_step <= size) {
        for (int s = 0; s < level_step; s++) {
            mat4_add(acc[0], rows[(size_t)i]);
            i++;
        }
        for (int j = 1; j < 4; j++) {
            mat4_add(acc[j], acc[j - 1]);
            mat4_zero(acc[j - 1]);
            if (i & (level_mask << (j * level_power))) break;
        }
    }
    while (i < size) {
        mat4_add(acc[0], rows[(size_t)i]);
        i++;
    }
    for (int j = 1; j < 4; j++) mat4_add(acc[0], acc[j]);
    return acc[0];
}

// upstream _row_sum over 4-lane vectors.
vec4 torch_row_sum(const std::vector<vec4> & units) {
    const int ilp = (int)units.size() / 4;
    mat4 zero;
    mat4_zero(zero);
    mat4 partial = zero;
    if (ilp > 0) {
        std::vector<mat4> rows((size_t)ilp);
        for (int r = 0; r < ilp; r++)
            for (int j = 0; j < 4; j++) rows[(size_t)r][(size_t)j] = units[(size_t)(r * 4 + j)];
        partial = torch_cascade(rows);
    }
    vec4 total = partial[0];
    for (size_t i = (size_t)ilp * 4; i < units.size(); i++) vec4_add(total, units[i]);
    for (int k = 1; k < 4; k++) vec4_add(total, partial[(size_t)k]);
    return total;
}

float torch_mean32(const std::vector<float> & x) {
    const size_t n = x.size();
    if (n == 0) return 0.0f;
    if (n >= 4) {
        const size_t vectors = n / 4;
        std::vector<vec4> units(vectors);
        for (size_t i = 0; i < vectors; i++) units[i] = vec4{ x[i * 4 + 0], x[i * 4 + 1], x[i * 4 + 2], x[i * 4 + 3] };
        const vec4 vector_sum = torch_row_sum(units);
        float total = 0.0f;
        for (size_t k = vectors * 4; k < n; k++) total = total + x[k];
        for (int lane = 0; lane < 4; lane++) total = total + vector_sum[(size_t)lane];
        return total / (float)n;
    }
    std::vector<vec4> units(n);
    for (size_t i = 0; i < n; i++) units[i] = vec4{ x[i], 0.0f, 0.0f, 0.0f };
    const vec4 r = torch_row_sum(units);
    return r[0] / (float)n;
}

// ---------------------------------------------------------------------------
// Greedy CTC confidence + prefix beam search (upstream decode)
// ---------------------------------------------------------------------------
double greedy_confidence(const std::vector<float> & logprobs, int T, int C, std::vector<float> * keep_out) {
    std::vector<int> best((size_t)T, 0);
    std::vector<float> peak((size_t)T, 0.0f);
    for (int t = 0; t < T; t++) {
        const float * row = logprobs.data() + (size_t)t * C;
        int bi = 0;
        float mx = row[0];
        for (int k = 1; k < C; k++)
            if (row[k] > mx) {
                mx = row[k];
                bi = k;
            }
        best[(size_t)t] = bi;
        float pm = torch_expf(row[0]);
        for (int k = 1; k < C; k++) {
            const float v = torch_expf(row[k]);
            if (v > pm) pm = v;
        }
        peak[(size_t)t] = pm;
    }
    std::vector<float> keep;
    for (int j = 0; j < T; j++) {
        const int idx = best[(size_t)j];
        if (idx != 0 && (j == 0 || idx != best[(size_t)j - 1])) keep.push_back(peak[(size_t)j]);
    }
    if (keep_out) *keep_out = keep;
    if (keep.empty()) return 0.0;
    return (double)torch_mean32(keep);
}

struct beam_entry {
    std::string prefix;
    double p_blank;
    double p_nonblank;
};

inline double lse(double a, double b) {
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double hi = a > b ? a : b;
    const double lo = a > b ? b : a;
    return hi + std::log1p(std::exp(lo - hi));
}

std::string rsplit_last(const std::string & s, char sep) {
    const size_t pos = s.rfind(sep);
    if (pos == std::string::npos) return s;
    return s.substr(pos + 1);
}

std::string beam_decode(const std::vector<float> & logprobs, int T, int C, const std::vector<std::string> & chars,
                        const heocr_priors & priors, int beam_width, int top_k, double lm_weight, double length_bonus,
                        double word_weight) {
    std::vector<std::vector<int>> cand((size_t)T);
    for (int t = 0; t < T; t++) {
        const float * row = logprobs.data() + (size_t)t * C;
        std::vector<int> idx((size_t)C);
        for (int k = 0; k < C; k++) idx[(size_t)k] = k;
        std::stable_sort(idx.begin(), idx.end(), [row](int a, int b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });
        const int n = std::min(top_k, C);
        cand[(size_t)t].assign(idx.begin(), idx.begin() + n);
    }
    std::vector<beam_entry> beams;
    beams.push_back({ "", 0.0, -std::numeric_limits<double>::infinity() });
    for (int t = 0; t < T; t++) {
        const float * row = logprobs.data() + (size_t)t * C;
        std::vector<beam_entry> next;
        std::unordered_map<std::string, size_t> index;
        auto get = [&](const std::string & p) -> beam_entry & {
            auto it = index.find(p);
            if (it != index.end()) return next[it->second];
            index[p] = next.size();
            next.push_back({ p, -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity() });
            return next.back();
        };
        for (const beam_entry & b : beams) {
            const double p_total = lse(b.p_blank, b.p_nonblank);
            for (int ci : cand[(size_t)t]) {
                const double p = (double)row[ci];
                if (ci == 0) {
                    beam_entry & e = get(b.prefix);
                    e.p_blank = lse(e.p_blank, p_total + p);
                    continue;
                }
                const std::string & ch = chars[(size_t)ci];
                double extended_from;
                if (!b.prefix.empty() && last_codepoint_string(b.prefix) == ch) {
                    beam_entry & e = get(b.prefix);
                    e.p_nonblank = lse(e.p_nonblank, b.p_nonblank + p);
                    extended_from = b.p_blank;
                } else {
                    extended_from = p_total;
                }
                if (extended_from == -std::numeric_limits<double>::infinity()) continue;
                const std::string extended = b.prefix + ch;
                double bonus = lm_weight * priors.char_logprob(b.prefix, ch) + length_bonus;
                if (word_weight != 0.0 && ch == " ") {
                    const std::string closed = rsplit_last(b.prefix, ' ');
                    if (!closed.empty()) bonus += word_weight * priors.word_bonus(closed);
                }
                beam_entry & e = get(extended);
                e.p_nonblank = lse(e.p_nonblank, extended_from + p + bonus);
            }
        }
        std::stable_sort(next.begin(), next.end(), [](const beam_entry & a, const beam_entry & b) {
            return lse(a.p_blank, a.p_nonblank) > lse(b.p_blank, b.p_nonblank);
        });
        if ((int)next.size() > beam_width) next.resize((size_t)beam_width);
        if (next.empty()) next.push_back({ "", 0.0, -std::numeric_limits<double>::infinity() });
        beams = std::move(next);
    }
    std::string best;
    double best_score = -std::numeric_limits<double>::infinity();
    bool first = true;
    for (const beam_entry & b : beams) {
        double score = lse(b.p_blank, b.p_nonblank);
        if (word_weight != 0.0) {
            const std::string tail = rsplit_last(b.prefix, ' ');
            if (!tail.empty()) score += word_weight * priors.word_bonus(tail);
        }
        if (first || score > best_score) {
            best = b.prefix;
            best_score = score;
            first = false;
        }
    }
    return best;
}

} // namespace

// ---------------------------------------------------------------------------
// Context, graph and API
// ---------------------------------------------------------------------------
struct heocr_ocr_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * logits = nullptr;

    int line_height = 64;
    int max_width = 2048;
    int min_width = 4;
    int width_stride = 4;
    int height_stride = 16;
    int num_classes = 0;
    int hidden = 512;
    int proj_in = 1280;
    int ffn = 2048;
    int num_layers = 8;
    int num_heads = 8;
    int head_dim = 64;
    float attn_scale = 0.125f;
    std::vector<int> cnn_channels;
    std::vector<double> scales;
    int beam_width = 12;
    int top_k = 8;
    int lm_order = 6;
    double lm_weight = 0.25;
    double length_bonus = 0.6;
    double word_weight = 0.10;
    std::string version;
    std::vector<std::string> alphabet; // size num_classes - 1
    std::vector<std::string> chars;    // size num_classes, chars[0] = ""
    heocr_priors priors;

    int canvas_width = 0;
    std::vector<float> input_host;
    std::vector<float> scale_logprobs;
    std::vector<float> scale_logits;

    std::string result;
    std::string visual;
    std::vector<float> last_confidences;
    std::vector<float> last_logits;
    int last_steps = 0;
    float last_confidence = 0.0f;
    heocr_ocr_timing last_timing = {};

    std::vector<uint8_t> last_gray;
    int last_gray_w = 0;
    int last_gray_h = 0;
};

namespace {

ggml_tensor * req(heocr_ocr_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "heocr");
}

ggml_tensor * bias2d(ggml_context * g, ggml_tensor * b) {
    return ggml_reshape_2d(g, b, b->ne[0], 1);
}

ggml_tensor * layer_norm(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_norm(g, x, 1e-5f);
    y = ggml_mul(g, y, bias2d(g, w));
    y = ggml_add(g, y, bias2d(g, b));
    return y;
}

ggml_tensor * linear(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(g, ggml_mul_mat(g, w, x), bias2d(g, b));
}

int line_width(const heocr_ocr_context * c, int width, int height, double scale) {
    if (width < 1 || height < 1) return -1;
    const int64_t raw_width = ((int64_t)width * c->line_height + height - 1) / height;
    const double scaled = (double)raw_width * scale;
    const long r = (long)std::nearbyint(scaled);
    long v = ((r + 3) / 4) * 4;
    if (v < c->min_width) v = c->min_width;
    if (v > c->max_width) v = c->max_width;
    return (int)v;
}

bool build_graph(heocr_ocr_context * c, int canvas_width) {
    if (c->canvas_width != 0) {
        c->canvas_width = 0;
        c->input = nullptr;
        c->logits = nullptr;
        if (c->alloc) {
            ggml_gallocr_free(c->alloc);
            c->alloc = nullptr;
        }
        if (c->graph_ctx) {
            ggml_free(c->graph_ctx);
            c->graph_ctx = nullptr;
            c->graph = nullptr;
        }
    }
    const int T = canvas_width / c->width_stride;
    ggml_init_params ip = { 256ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;

    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, canvas_width, c->line_height, 1, 1);
    ggml_set_name(c->input, "heocr.input");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;

    auto conv = [&](ggml_tensor * in, const std::string & wn, const std::string & bn, int s0, int s1, int p0, int p1) {
        ggml_tensor * w = req(c, wn);
        ggml_tensor * y = ggml_conv_2d(g, w, in, s0, s1, p0, p1, 1, 1);
        if (!bn.empty()) {
            ggml_tensor * b = req(c, bn);
            y = ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
        }
        return y;
    };
    auto gelu = [&](ggml_tensor * t) { return ggml_gelu_erf(g, t); };
    auto stage = [&](ggml_tensor * t, const std::string & name) {
        ggml_set_name(t, name.c_str());
        ggml_set_output(t);
        return t;
    };
    auto pool = [&](ggml_tensor * in, int k0, int k1, int s0, int s1) {
        return ggml_pool_2d(g, in, GGML_OP_POOL_MAX, k0, k1, s0, s1, 0.0f, 0.0f);
    };

    // HTR-VT conv front end: stem + one residual block per heocr.cnn_channels
    // entry (5 blocks for v1.4 and mobile v1.0; the pool pattern of the family
    // is 2x2, 2x2, 2x1, 2x1 so the frames stay width/4).
    const int num_blocks = c->cnn_channels.empty() ? 5 : (int)c->cnn_channels.size();
    x = stage(ggml_relu(g, conv(x, "stem.0.weight", "stem.0.bias", 1, 1, 1, 1)), "heocr.stem");
    for (int b = 0; b < num_blocks; b++) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const std::string sn = "heocr.b" + std::to_string(b) + "_";
        ggml_tensor * c1 = stage(ggml_relu(g, conv(x, p + "conv1.weight", p + "conv1.bias", 1, 1, 1, 1)), sn + "conv1");
        ggml_tensor * c2 = stage(conv(c1, p + "conv2.weight", p + "conv2.bias", 1, 1, 1, 1), sn + "conv2");
        ggml_tensor * residual = x;
        if (core_gguf::try_get(c->wl.tensors, (p + "skip.weight").c_str()) != nullptr) {
            residual = conv(x, p + "skip.weight", p + "skip.bias", 1, 1, 0, 0);
        }
        ggml_tensor * add = stage(ggml_add(g, c2, residual), sn + "add");
        ggml_tensor * out = stage(ggml_relu(g, add), sn + "out");
        if (b < num_blocks - 1) {
            if (b < 2)
                out = stage(pool(out, 2, 2, 2, 2), sn + "pool");
            else
                out = stage(pool(out, 1, 2, 1, 2), sn + "pool");
        }
        x = out;
    }

    const int feat_h = c->line_height / c->height_stride;
    const int c_last = (int)req(c, "blk." + std::to_string(num_blocks - 1) + ".conv2.weight")->ne[3];
    if (feat_h * c_last != c->proj_in) {
        fprintf(stderr, "heocr: proj input mismatch (feat_h %d * channels %d != %d)\n", feat_h, c_last, c->proj_in);
        return false;
    }
    // [T, 4, C, 1] -> permute to [4, C, T] -> [4*C, T] with feature index h + 4*c
    x = ggml_permute(g, x, 2, 0, 1, 3);
    x = ggml_cont(g, x);
    x = ggml_reshape_2d(g, x, (int64_t)feat_h * c_last, T);
    x = stage(linear(g, x, req(c, "proj.weight"), req(c, "proj.bias")), "heocr.proj");

    {
        ggml_tensor * pos = req(c, "position_embedding");
        if (pos->ne[0] != c->hidden || pos->ne[1] < T) {
            fprintf(stderr, "heocr: positional table too small (%lld x %lld) for T=%d\n", (long long)pos->ne[0],
                    (long long)pos->ne[1], T);
            return false;
        }
        ggml_tensor * pv = ggml_view_2d(g, pos, c->hidden, T, pos->nb[1], 0);
        x = stage(ggml_add(g, x, pv), "heocr.pos_add");
    }

    const int qkv_dim = 3 * c->hidden;
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string p = "enc.blk." + std::to_string(layer) + ".";
        const std::string ln = "heocr.l" + std::to_string(layer) + "_";
        ggml_tensor * xn = stage(layer_norm(g, x, req(c, p + "norm1.weight"), req(c, p + "norm1.bias")), ln + "norm1");
        ggml_tensor * qkv =
            stage(linear(g, xn, req(c, p + "attn.qkv.weight"), req(c, p + "attn.qkv.bias")), ln + "qkv");
        if (qkv->ne[0] != qkv_dim) {
            fprintf(stderr, "heocr: qkv width %lld != %d\n", (long long)qkv->ne[0], qkv_dim);
            return false;
        }
        const float qk_scale = c->attn_scale; // ONNX Mul constant on q: 1/sqrt(head_dim) (0.125 for 64)
        ggml_tensor * ctx = nullptr;
        for (int h = 0; h < c->num_heads; h++) {
            const int64_t off = (int64_t)h * c->head_dim;
            ggml_tensor * qh = ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)off * qkv->nb[0]));
            ggml_tensor * kh =
                ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(c->hidden + off) * qkv->nb[0]));
            ggml_tensor * vh = ggml_cont(
                g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(2 * c->hidden + off) * qkv->nb[0]));
            qh = ggml_scale(g, qh, qk_scale);
            ggml_tensor * scores = ggml_mul_mat(g, kh, qh); // [T_k, T_q]
            ggml_tensor * probs = ggml_soft_max(g, scores);
            ggml_tensor * vt = ggml_cont(g, ggml_transpose(g, vh)); // [T_k, head_dim]
            ggml_tensor * out_h = ggml_mul_mat(g, probs, vt);       // [T_q, head_dim]
            out_h = ggml_cont(g, ggml_transpose(g, out_h));         // [head_dim, T]
            ctx = h == 0 ? out_h : ggml_concat(g, ctx, out_h, 0);
        }
        ggml_tensor * attn = linear(g, ctx, req(c, p + "attn.out.weight"), req(c, p + "attn.out.bias"));
        x = stage(ggml_add(g, x, attn), ln + "attn_resid");

        ggml_tensor * xn2 = stage(layer_norm(g, x, req(c, p + "norm2.weight"), req(c, p + "norm2.bias")), ln + "norm2");
        ggml_tensor * ff = linear(g, xn2, req(c, p + "ffn.up.weight"), req(c, p + "ffn.up.bias"));
        ff = stage(gelu(ff), ln + "ffn_gelu");
        ggml_tensor * ffn_out =
            stage(linear(g, ff, req(c, p + "ffn.down.weight"), req(c, p + "ffn.down.bias")), ln + "ffn_linear");
        x = stage(ggml_add(g, x, ffn_out), ln + "out");
    }

    x = stage(layer_norm(g, x, req(c, "enc.norm.weight"), req(c, "enc.norm.bias")), "heocr.final_norm");
    c->logits = linear(g, x, req(c, "head.weight"), req(c, "head.bias"));
    ggml_set_name(c->logits, "heocr.logits");
    ggml_set_output(c->logits);

    c->graph = ggml_new_graph_custom(g, 131072, false);
    ggml_build_forward_expand(c->graph, c->logits);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    c->canvas_width = canvas_width;
    return true;
}

// Prepare the [width, line_height] float canvas (1 - gray/255) at one scale.
std::vector<float> preprocess_canvas(const heocr_ocr_context * c, const uint8_t * gray, int w, int h, int width) {
    std::vector<uint8_t> resized = pillow_bilinear_resize_u8(gray, w, h, width, c->line_height);
    std::vector<float> host((size_t)width * c->line_height);
    for (int y = 0; y < c->line_height; y++) {
        const uint8_t * row = resized.data() + (size_t)y * width;
        float * dst = host.data() + (size_t)y * width;
        for (int x = 0; x < width; x++) dst[x] = 1.0f - (float)row[x] / 255.0f;
    }
    return host;
}

// Run one canvas width; logits_out receives the raw pre-LogSoftmax [T][classes].
bool run_scale(heocr_ocr_context * c, const std::vector<float> & host, int width, std::vector<float> & logits_out) {
    if (width != c->canvas_width && !build_graph(c, width)) return false;
    ggml_backend_tensor_set(c->input, host.data(), 0, host.size() * sizeof(float));
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    const int T = width / c->width_stride;
    logits_out.assign((size_t)T * c->num_classes, 0.0f);
    ggml_backend_tensor_get(c->logits, logits_out.data(), 0, logits_out.size() * sizeof(float));
    return true;
}

// float32 LogSoftmax matching the ONNX graph's final LogSoftmax.
void log_softmax_rows(const std::vector<float> & logits, int T, int C, std::vector<float> & out) {
    out.resize((size_t)T * C);
    for (int t = 0; t < T; t++) {
        const float * row = logits.data() + (size_t)t * C;
        float mx = row[0];
        for (int k = 1; k < C; k++) mx = std::max(mx, row[k]);
        float sum = 0.0f;
        for (int k = 0; k < C; k++) sum += std::exp(row[k] - mx);
        const float lse_v = mx + std::log(sum);
        float * dst = out.data() + (size_t)t * C;
        for (int k = 0; k < C; k++) dst[k] = row[k] - lse_v;
    }
}

bool recognize_gray_internal(heocr_ocr_context * c, const uint8_t * gray, int w, int h, int * out_len) {
    if (!c || !gray || w <= 0 || h <= 0) return false;
    const auto total_start = std::chrono::steady_clock::now();
    c->last_gray.assign(gray, gray + (size_t)w * h);
    c->last_gray_w = w;
    c->last_gray_h = h;
    const auto preprocess_start = total_start;

    double best_score = -1.0;
    std::string best_visual;
    std::vector<float> best_keep;
    double graph_ms_total = 0.0, decode_ms_total = 0.0;
    double preprocess_ms_total = 0.0;
    bool have_scale1 = false;

    for (size_t si = 0; si < c->scales.size(); si++) {
        const double scale = c->scales[si];
        const int width = line_width(c, w, h, scale);
        if (width <= 0) return false;
        const auto pre_start = std::chrono::steady_clock::now();
        std::vector<float> host = preprocess_canvas(c, gray, w, h, width);
        const auto pre_end = std::chrono::steady_clock::now();
        std::vector<float> logits;
        const auto graph_start = std::chrono::steady_clock::now();
        if (!run_scale(c, host, width, logits)) return false;
        const auto graph_end = std::chrono::steady_clock::now();
        const int T = width / c->width_stride;
        if (si == 0) {
            c->input_host = host;
            c->last_logits = logits;
            c->last_steps = T;
            have_scale1 = true;
        }
        log_softmax_rows(logits, T, c->num_classes, c->scale_logprobs);
        std::vector<float> keep;
        const double conf = greedy_confidence(c->scale_logprobs, T, c->num_classes, &keep);
        const std::string visual = beam_decode(c->scale_logprobs, T, c->num_classes, c->chars, c->priors, c->beam_width,
                                               c->top_k, c->lm_weight, c->length_bonus, c->word_weight);
        const auto decode_end = std::chrono::steady_clock::now();
        preprocess_ms_total += std::chrono::duration<double, std::milli>(pre_end - pre_start).count();
        graph_ms_total += std::chrono::duration<double, std::milli>(graph_end - graph_start).count();
        decode_ms_total += std::chrono::duration<double, std::milli>(decode_end - graph_end).count();
        if (conf > best_score) {
            best_score = conf;
            best_visual = visual;
            best_keep = keep;
        }
    }
    (void)have_scale1;
    c->visual = best_visual;
    c->result = logical_with_order(best_visual);
    c->last_confidence = (float)best_score;
    c->last_confidences = best_keep;
    const auto total_end = std::chrono::steady_clock::now();
    c->last_timing.preprocess_ms = preprocess_ms_total;
    c->last_timing.graph_ms = graph_ms_total;
    c->last_timing.decode_ms = decode_ms_total;
    c->last_timing.total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();
    if (core_env::on("CRISPEMBED_HEOCR_BENCH")) {
        fprintf(stderr, "[heocr-bench] preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms steps=%d scales=%zu\n",
                c->last_timing.preprocess_ms, c->last_timing.graph_ms, c->last_timing.decode_ms,
                c->last_timing.total_ms, c->last_steps, c->scales.size());
    }
    if (out_len) *out_len = (int)c->result.size();
    return true;
}

} // namespace

static bool copy_heocr_graph_tensor(ggml_cgraph * graph, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "heocr-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

extern "C" int heocr_ocr_diff(heocr_ocr_context * c, const char * ref_path) {
    if (!c || !ref_path || c->last_gray.empty()) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    // Row-cosine gate.  The shared harness scores a row as cos=0 when one side
    // is ~zero and the other is not; a dead-ReLU conv row (reference norm below
    // kDegenerateRowNorm) has no meaningful direction, so it is checked by
    // absolute error instead and reported as ignored.  Every row of a normal
    // magnitude (the whole tensor in every other stage) uses the plain 0.999
    // per-row cosine gate.
    constexpr double kDegenerateRowNorm = 2e-3;
    constexpr float kDegenerateRowAbs = 2e-3f;
    auto check = [&](const std::string & ref_name, const float * data, size_t n) {
        if (!ref.has(ref_name)) {
            fprintf(stderr, "heocr-diff: reference is missing '%s'\n", ref_name.c_str());
            failures++;
            return;
        }
        auto report = ref.compare(ref_name, data, n, -1);
        bool pass = report.is_pass(0.999f);
        float cos_min = report.cos_min;
        if (!pass) {
            auto rv = ref.get_f32(ref_name);
            auto shape = ref.shape(ref_name);
            const size_t D = shape.empty() ? 1 : (size_t)shape.front();
            const size_t rows = D ? n / D : 0;
            if (rv.first && D > 1 && rows > 0) {
                bool degenerate_only = true;
                float worst = 1.0f;
                for (size_t row = 0; row < rows; row++) {
                    const float * a = data + row * D;
                    const float * b = rv.first + row * D;
                    double dot = 0, na = 0, nb = 0;
                    float row_abs = 0.0f;
                    for (size_t j = 0; j < D; j++) {
                        dot += (double)a[j] * b[j];
                        na += (double)a[j] * a[j];
                        nb += (double)b[j] * b[j];
                        row_abs = std::max(row_abs, std::fabs(a[j] - b[j]));
                    }
                    const double rn = std::sqrt(nb), mn = std::sqrt(na);
                    if (std::max(rn, mn) <= kDegenerateRowNorm) {
                        if (row_abs <= kDegenerateRowAbs) continue;
                        degenerate_only = false;
                        break;
                    }
                    const float cos = (float)(dot / (rn * mn));
                    if (cos < worst) worst = cos;
                    if (cos < 0.999f) {
                        degenerate_only = false;
                        break;
                    }
                }
                if (degenerate_only && worst >= 0.999f) {
                    pass = true;
                    cos_min = worst;
                }
            }
        }
        printf("%-20s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", ref_name.c_str(),
               cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };

    const auto pre_start = std::chrono::steady_clock::now();
    const int width = line_width(c, c->last_gray_w, c->last_gray_h, 1.0);
    const int T = width / c->width_stride;
    const std::string ref_width = ref.meta("heocr.input_width");
    if (!ref_width.empty() && atoi(ref_width.c_str()) != width) {
        printf("input_width         mine=%d ref=%s FAIL\n", width, ref_width.c_str());
        failures++;
    }
    std::vector<float> host = preprocess_canvas(c, c->last_gray.data(), c->last_gray_w, c->last_gray_h, width);
    std::vector<float> logits;
    if (!run_scale(c, host, width, logits)) {
        fprintf(stderr, "heocr-diff: scale 1.0 graph run failed\n");
        return failures + 1;
    }
    (void)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pre_start);
    if (ref.has("input_image")) {
        check("input_image", host.data(), host.size());
    } else {
        fprintf(stderr, "heocr-diff: reference is missing 'input_image'\n");
        failures++;
    }

    std::vector<float> raw;
    auto graph_stage = [&](const std::string & key) {
        if (!copy_heocr_graph_tensor(c->graph, "heocr." + key, raw)) {
            failures++;
            return;
        }
        check(key, raw.data(), raw.size());
    };
    graph_stage("stem");
    const int num_blocks = c->cnn_channels.empty() ? 5 : (int)c->cnn_channels.size();
    for (int b = 0; b < num_blocks; b++) {
        const std::string sn = "b" + std::to_string(b) + "_";
        graph_stage(sn + "conv1");
        graph_stage(sn + "conv2");
        graph_stage(sn + "add");
        graph_stage(sn + "out");
        if (b < num_blocks - 1) graph_stage(sn + "pool");
    }
    graph_stage("proj");
    graph_stage("pos_add");
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string ln = "l" + std::to_string(layer) + "_";
        for (const char * suffix : { "norm1", "qkv", "attn_resid", "norm2", "ffn_gelu", "ffn_linear", "out" }) {
            graph_stage(ln + suffix);
        }
    }
    graph_stage("final_norm");
    graph_stage("logits");

    const std::string expected = ref.meta("heocr.decoded");
    if (!expected.empty()) {
        const bool match = expected == c->result;
        printf("decoded_vs_ref      mine=%s ref=%s %s\n", c->result.c_str(), expected.c_str(), match ? "PASS" : "FAIL");
        if (!match) failures++;
    }
    {
        auto ref_logits = ref.get_f32("logits");
        if (ref_logits.first && ref_logits.second && c->num_classes > 0) {
            const size_t steps = ref_logits.second / (size_t)c->num_classes;
            size_t mismatches = 0;
            const size_t mine_steps = logits.size() / (size_t)c->num_classes;
            const size_t cmp_steps = std::min(steps, mine_steps);
            if (cmp_steps != steps) {
                printf("logits_steps        mine=%zu ref=%zu FAIL\n", mine_steps, steps);
                failures++;
            }
            for (size_t t = 0; t < cmp_steps; t++) {
                const float * a = logits.data() + t * (size_t)c->num_classes;
                const float * b = ref_logits.first + t * (size_t)c->num_classes;
                int am = 0, bm = 0;
                for (int k = 1; k < c->num_classes; k++) {
                    if (a[k] > a[am]) am = k;
                    if (b[k] > b[bm]) bm = k;
                }
                if (am != bm) mismatches++;
            }
            printf("logits_argmax       mismatches=%zu/%zu %s\n", mismatches, cmp_steps,
                   mismatches == 0 ? "PASS" : "FAIL");
            if (mismatches != 0) failures++;
        }
    }
    (void)T;
    return failures;
}

extern "C" heocr_ocr_context * heocr_ocr_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new heocr_ocr_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        heocr_ocr_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "heocr") {
        fprintf(stderr, "heocr: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        heocr_ocr_free(c);
        return nullptr;
    }
    c->version = core_gguf::kv_str(meta, "heocr.version", "unknown");
    c->line_height = (int)core_gguf::kv_u32(meta, "heocr.line_height", 64);
    c->max_width = (int)core_gguf::kv_u32(meta, "heocr.max_width", 2048);
    c->min_width = (int)core_gguf::kv_u32(meta, "heocr.min_width", 4);
    c->width_stride = (int)core_gguf::kv_u32(meta, "heocr.width_stride", 4);
    c->height_stride = (int)core_gguf::kv_u32(meta, "heocr.height_stride", 16);
    c->num_classes = (int)core_gguf::kv_u32(meta, "heocr.num_classes", 0);
    c->hidden = (int)core_gguf::kv_u32(meta, "heocr.hidden_size", 512);
    c->proj_in = (int)core_gguf::kv_u32(meta, "heocr.proj_in", 1280);
    c->ffn = (int)core_gguf::kv_u32(meta, "heocr.ffn_size", 2048);
    c->num_layers = (int)core_gguf::kv_u32(meta, "heocr.num_layers", 8);
    c->num_heads = (int)core_gguf::kv_u32(meta, "heocr.num_heads", 8);
    c->head_dim = (int)core_gguf::kv_u32(meta, "heocr.head_dim", 64);
    c->beam_width = (int)core_gguf::kv_u32(meta, "heocr.beam_width", 12);
    c->top_k = (int)core_gguf::kv_u32(meta, "heocr.top_k", 8);
    c->lm_order = (int)core_gguf::kv_u32(meta, "heocr.lm_order", 6);
    const uint32_t lm_x = core_gguf::kv_u32(meta, "heocr.lm_weight_x1000", 250);
    const uint32_t len_x = core_gguf::kv_u32(meta, "heocr.length_bonus_x10", 6);
    const uint32_t word_x = core_gguf::kv_u32(meta, "heocr.word_weight_x100", 10);
    c->lm_weight = (double)lm_x / 1000.0;
    c->length_bonus = (double)len_x / 10.0;
    c->word_weight = (double)word_x / 100.0;
    if (core_gguf::kv_u32(meta, "heocr.format_version", 0) != 1) {
        fprintf(stderr, "heocr: unsupported format_version\n");
        core_gguf::free_metadata(meta);
        heocr_ocr_free(c);
        return nullptr;
    }
    c->cnn_channels = core_gguf::kv_i32_array(meta, "heocr.cnn_channels");
    std::vector<int> permille = core_gguf::kv_i32_array(meta, "heocr.width_scales_permille");
    if (permille.empty()) permille = { 1000, 900, 1100 };
    for (int p : permille) {
        if (p <= 0) {
            fprintf(stderr, "heocr: invalid width scale permille %d\n", p);
            core_gguf::free_metadata(meta);
            heocr_ocr_free(c);
            return nullptr;
        }
        c->scales.push_back((double)p / 1000.0);
    }
    c->alphabet = core_gguf::kv_str_array(meta, "heocr.alphabet");
    // heocr.activation_quant documents how the source ONNX quantizes its
    // MatMul activations ("u8-per-tensor" for the published dynamic-int8 v1.4
    // graph).  The native graph computes the float model with the exactly
    // dequantized int8 weights; see docs/heocr-ocr.md for the measured effect.
    (void)core_gguf::kv_str(meta, "heocr.activation_quant", "none");
    const std::string priors_text = core_gguf::kv_str(meta, "heocr.priors", "");
    core_gguf::free_metadata(meta);
    if (c->line_height <= 0 || c->line_height % c->height_stride != 0 || c->width_stride != 4 || c->num_classes <= 0 ||
        c->alphabet.size() + 1 != (size_t)c->num_classes || c->num_heads <= 0 || c->hidden % c->num_heads != 0 ||
        c->head_dim <= 0 || c->num_layers <= 0 || c->beam_width <= 0 || c->top_k <= 0) {
        fprintf(stderr,
                "heocr: inconsistent GGUF metadata (line_height=%d classes=%d alphabet=%zu heads=%d hidden=%d)\n",
                c->line_height, c->num_classes, c->alphabet.size(), c->num_heads, c->hidden);
        heocr_ocr_free(c);
        return nullptr;
    }
    if (c->hidden % c->num_heads != 0 || c->head_dim != c->hidden / c->num_heads) {
        fprintf(stderr, "heocr: head_dim %d does not match hidden %d / heads %d\n", c->head_dim, c->hidden,
                c->num_heads);
        heocr_ocr_free(c);
        return nullptr;
    }
    // Both published HTR-VT graphs scale q by the ONNX Mul constant
    // 1/sqrt(head_dim) (0.125 for head_dim 64); derive it from the topology.
    c->attn_scale = 1.0f / std::sqrt((float)c->head_dim);
    if (!parse_priors(priors_text, c->priors) || c->priors.order != c->lm_order) {
        fprintf(stderr, "heocr: GGUF metadata is missing valid decoder priors (heocr.priors)\n");
        heocr_ocr_free(c);
        return nullptr;
    }
    c->chars.assign((size_t)c->num_classes, std::string());
    for (size_t i = 0; i < c->alphabet.size(); i++) c->chars[i + 1] = c->alphabet[i];
    if (!core_gguf::load_weights(model_path, c->backend, "heocr", c->wl)) {
        heocr_ocr_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void heocr_ocr_free(heocr_ocr_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" const char * heocr_ocr_recognize_gray(heocr_ocr_context * c, const uint8_t * gray, int width, int height,
                                                 int * out_len) {
    if (!c || !gray) return nullptr;
    if (!recognize_gray_internal(c, gray, width, height, out_len)) return nullptr;
    return c->result.c_str();
}

extern "C" const char * heocr_ocr_recognize(heocr_ocr_context * c, const uint8_t * pixels, int width, int height,
                                            int channels, int * out_len) {
    if (!c || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4) return nullptr;
    if (channels == 1) return heocr_ocr_recognize_gray(c, pixels, width, height, out_len);
    std::vector<uint8_t> gray((size_t)width * height, 0);
    if (channels == 3 || channels == 4) {
        // PIL Image.convert("L"): (r*19595 + g*38470 + b*7471 + 0x8000) >> 16.
        for (size_t i = 0; i < (size_t)width * height; i++) {
            const uint8_t * px = pixels + i * (size_t)channels;
            const int32_t v = (int32_t)px[0] * 19595 + (int32_t)px[1] * 38470 + (int32_t)px[2] * 7471 + 0x8000;
            gray[i] = (uint8_t)(v >> 16);
        }
    } else {
        gray.assign(pixels, pixels + (size_t)width * height * channels);
    }
    return heocr_ocr_recognize_gray(c, gray.data(), width, height, out_len);
}

extern "C" int heocr_ocr_line_height(const heocr_ocr_context * c) {
    return c ? c->line_height : 0;
}
extern "C" int heocr_ocr_max_width(const heocr_ocr_context * c) {
    return c ? c->max_width : 0;
}
extern "C" int heocr_ocr_num_classes(const heocr_ocr_context * c) {
    return c ? c->num_classes : 0;
}
extern "C" float heocr_ocr_last_confidence(const heocr_ocr_context * c) {
    return c ? c->last_confidence : 0.0f;
}
extern "C" const char * heocr_ocr_last_visual(const heocr_ocr_context * c) {
    return c ? c->visual.c_str() : nullptr;
}
extern "C" const float * heocr_ocr_last_confidences(const heocr_ocr_context * c, int * count) {
    if (count) *count = c ? (int)c->last_confidences.size() : 0;
    return c && !c->last_confidences.empty() ? c->last_confidences.data() : nullptr;
}
extern "C" const float * heocr_ocr_last_logits(const heocr_ocr_context * c, int * time_steps, int * classes) {
    if (time_steps) *time_steps = c ? c->last_steps : 0;
    if (classes) *classes = c ? c->num_classes : 0;
    return c && !c->last_logits.empty() ? c->last_logits.data() : nullptr;
}
extern "C" bool heocr_ocr_last_timing(const heocr_ocr_context * c, heocr_ocr_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}
extern "C" const char * heocr_ocr_logical_from_visual(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? logical_with_order(visual) : std::string();
    return buffer.c_str();
}
extern "C" const char * heocr_ocr_logical_left_to_right(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? logical_left_to_right(visual) : std::string();
    return buffer.c_str();
}
