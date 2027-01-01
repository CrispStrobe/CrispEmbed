// HeOCR 48 px CRNN line-reader runtime (Apache-2.0).  Native ggml port of the
// heocr.crnn.line.v1 ONNX family:
//   print v1.1 / literature v1.0 / pointed v2.0 / fullypointed v1.0 (384d)
//   modern v1.1 / table v1.2 (320d).
// Graph: six 3x3 convs 32/64/128/128/192/192 with ReLU and MaxPool after convs
// 0 (2x2), 1 (2x2), 3 (2x1), 5 (2x1) -> collapse conv 3x1 -> hidden + ReLU ->
// depthwise 1-D positional conv k=7 pad=3 with residual add -> transformer
// blocks (LayerNorm eps 1e-5, GELU erf, attention scale 1/sqrt(head_dim)) ->
// final LayerNorm -> CTC head (raw logits, no LogSoftmax).  Pointed and
// fullypointed add a convention input and two post-head correction stages run
// on the final normalised hidden state, reproduced from the GGUF metadata
// written by models/convert-heocr-crnn-to-gguf.py.
//
// Preprocessing, greedy CTC decoding, confidence gating, text clean-up
// (round letters, samekh, bidi logical order, canonical mark order) mirror
// upstream heocr.ocr.crnn (0.4.31) exactly.

#include "heocr_crnn_ocr.h"

#include "crispembed_diff.h"

#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Pillow 12.x Resample.c uint8 resize (horizontal then vertical pass, 22-bit
// fixed-point coefficients, clip8 semantics), bilinear or Lanczos.  Upstream
// crnn.CrnnReader._tensor uses crop.convert('L').resize((width, height),
// Image.Resampling[BILINEAR|LANCZOS]).
// ---------------------------------------------------------------------------
constexpr int kPrecisionBits = 22;
constexpr int kPrecisionScale = 1 << kPrecisionBits;

struct pillow_coeffs {
    int ksize = 0;
    std::vector<int> bounds; // 2 per output index
    std::vector<int> kk;     // ksize fixed-point ints per output index
};

inline double pillow_bilinear_filter(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return 1.0 - x;
    return 0.0;
}

inline double pillow_sinc_filter(double x) {
    if (x == 0.0) return 1.0;
    x *= 3.14159265358979323846;
    return std::sin(x) / x;
}

inline double pillow_lanczos_filter(double x) {
    if (-3.0 <= x && x < 3.0) return pillow_sinc_filter(x) * pillow_sinc_filter(x / 3.0);
    return 0.0;
}

pillow_coeffs pillow_precompute(int in_size, int out_size, bool lanczos) {
    pillow_coeffs c;
    const double filter_support = lanczos ? 3.0 : 1.0;
    const double scale = (double)in_size / (double)out_size;
    double filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = filter_support * filterscale;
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
            const double arg = (x + xmin - center + 0.5) * ss;
            const double w = lanczos ? pillow_lanczos_filter(arg) : pillow_bilinear_filter(arg);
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

std::vector<uint8_t> pillow_resize_u8(const uint8_t * src, int w, int h, int dst_w, int dst_h, bool lanczos) {
    const pillow_coeffs ch = pillow_precompute(w, dst_w, lanczos);
    const pillow_coeffs cv = pillow_precompute(h, dst_h, lanczos);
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
// Upstream text clean-up helpers (heocr.ocr.crnn / heocr.ocr.settle).
// ---------------------------------------------------------------------------
inline bool is_hebrew_letter(uint32_t cp) {
    return cp >= 0x05D0 && cp <= 0x05EA;
}

inline bool is_hebrew_mark(uint32_t cp) {
    return (cp >= 0x0591 && cp <= 0x05BD) || cp == 0x05BF || cp == 0x05C1 || cp == 0x05C2 || cp == 0x05C4 ||
           cp == 0x05C5 || cp == 0x05C7;
}

inline int hebrew_combining_class(uint32_t cp) {
    switch (cp) {
    case 0x0591:
    case 0x0596:
    case 0x059B:
    case 0x05A2:
    case 0x05A3:
    case 0x05A4:
    case 0x05A5:
    case 0x05A6:
    case 0x05A7:
    case 0x05AA:
    case 0x05C5:
        return 220;
    case 0x0592:
    case 0x0593:
    case 0x0594:
    case 0x0595:
    case 0x0597:
    case 0x0598:
    case 0x0599:
    case 0x059C:
    case 0x059D:
    case 0x059E:
    case 0x059F:
    case 0x05A0:
    case 0x05A1:
    case 0x05A8:
    case 0x05A9:
    case 0x05AB:
    case 0x05AC:
    case 0x05AF:
    case 0x05C4:
        return 230;
    case 0x059A:
    case 0x05AD:
        return 222;
    case 0x05AE:
        return 228;
    case 0x05B0:
        return 10;
    case 0x05B1:
        return 11;
    case 0x05B2:
        return 12;
    case 0x05B3:
        return 13;
    case 0x05B4:
        return 14;
    case 0x05B5:
        return 15;
    case 0x05B6:
        return 16;
    case 0x05B7:
        return 17;
    case 0x05B8:
    case 0x05C7:
        return 18;
    case 0x05B9:
    case 0x05BA:
        return 19;
    case 0x05BB:
        return 20;
    case 0x05BC:
        return 21;
    case 0x05BD:
        return 22;
    case 0x05BF:
        return 23;
    case 0x05C1:
        return 24;
    case 0x05C2:
        return 25;
    default:
        return 0;
    }
}

inline bool is_word_char(uint32_t cp) {
    if (cp < 128) return std::isalnum((int)cp) || cp == '_';
    if (is_hebrew_letter(cp)) return true;
    if (cp >= 0x00C0 && cp <= 0x024F) return true;
    if (cp >= 0x0370 && cp <= 0x03FF) return true;
    if (cp >= 0x0400 && cp <= 0x04FF) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    return false;
}

inline bool is_edge_quote(uint32_t cp) {
    return cp == '"' || cp == '\'' || cp == 0x05F4 || cp == 0x05F3;
}

// settle._SEEN_ROUND.sub("ס", seen) on a codepoint vector.
void apply_round_letters(std::vector<uint32_t> & cps) {
    const uint32_t samekh = 0x05E1;
    const size_t n = cps.size();
    auto boundary_after = [&](size_t i) -> bool {
        if (i + 1 >= n) return true;
        const uint32_t nx = cps[i + 1];
        if (nx == ',' || nx == '.' || nx == ';' || nx == ':' || nx == ')' || nx == ']' || nx == '|' || nx == '!' ||
            nx == '?')
            return true;
        return is_py_space(nx);
    };
    for (size_t i = 0; i < n; i++) {
        const uint32_t ch = cps[i];
        if (ch != '0' && ch != 'o' && ch != 'O') continue;
        const bool prev_heb = i >= 1 && is_hebrew_letter(cps[i - 1]);
        const bool prev_heb_quote = i >= 2 && is_hebrew_letter(cps[i - 2]) && is_edge_quote(cps[i - 1]);
        bool match = (prev_heb || prev_heb_quote) && boundary_after(i);
        if (!match && (ch == 'o' || ch == 'O')) {
            const bool prev_not_word = i == 0 || !is_word_char(cps[i - 1]);
            const bool next_heb = i + 1 < n && is_hebrew_letter(cps[i + 1]);
            const bool next_quote_heb = i + 2 < n && is_edge_quote(cps[i + 1]) && is_hebrew_letter(cps[i + 2]);
            const bool between_heb = prev_heb && next_heb;
            if ((prev_not_word && (next_heb || next_quote_heb)) || between_heb) match = true;
        }
        if (match) cps[i] = samekh;
    }
}

std::vector<uint32_t> samekh_pass_doubled_in_word(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> out;
    out.reserve(in.size());
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        if (i + 3 < n && is_hebrew_letter(in[i]) && is_edge_quote(in[i + 1]) && is_edge_quote(in[i + 2]) &&
            is_hebrew_letter(in[i + 3])) {
            const uint32_t a = in[i + 1], b = in[i + 2];
            const bool exact = (a == '"' && b == '"') || (a == '"' && b == '\'') || (a == '\'' && b == '"') ||
                               (a == 0x05F4 && b == 0x05F4) || (a == 0x05F4 && b == 0x05F3) ||
                               (a == 0x05F3 && b == 0x05F4);
            if (exact) {
                out.push_back(in[i]);
                const bool has_hebrew_quote = a == 0x05F4 || b == 0x05F4 || a == 0x05F3 || b == 0x05F3;
                out.push_back(has_hebrew_quote ? 0x05F4 : '"');
                i += 3;
                continue;
            }
        }
        out.push_back(in[i]);
        i += 1;
    }
    return out;
}

std::vector<uint32_t> samekh_pass_doubled_at_edge(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> out;
    out.reserve(in.size());
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        if (i + 1 < n && (in[i] == '"' || in[i] == 0x05F4) && in[i + 1] == in[i]) {
            const uint32_t q = in[i];
            const bool prev_space = i == 0 || is_py_space(in[i - 1]);
            const bool prev_heb = i > 0 && is_hebrew_letter(in[i - 1]);
            const bool next_heb = i + 2 < n && is_hebrew_letter(in[i + 2]);
            const bool next_end_space = i + 2 >= n || is_py_space(in[i + 2]);
            if ((prev_space && next_heb) || (prev_heb && next_end_space)) {
                out.push_back(q);
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
        i += 1;
    }
    return out;
}

std::vector<uint32_t> samekh_pass_zero_in_word(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> out(in);
    const size_t n = out.size();
    for (size_t i = 1; i + 1 < n; i++) {
        if (out[i] == '0' && is_hebrew_letter(out[i - 1]) && is_hebrew_letter(out[i + 1])) out[i] = 0x05E1;
    }
    return out;
}

std::vector<uint32_t> samekh_in_words(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> v = samekh_pass_doubled_in_word(in);
    v = samekh_pass_doubled_at_edge(v);
    v = samekh_pass_zero_in_word(v);
    return v;
}

void canonical_mark_order(std::vector<uint32_t> & cps) {
    const size_t n = cps.size();
    size_t i = 0;
    while (i < n) {
        if (!is_hebrew_letter(cps[i])) {
            i++;
            continue;
        }
        size_t j = i + 1;
        while (j < n && is_hebrew_mark(cps[j])) j++;
        if (j - (i + 1) >= 2) {
            std::stable_sort(cps.begin() + (long)(i + 1), cps.begin() + (long)j, [](uint32_t a, uint32_t b) {
                return hebrew_combining_class(a) < hebrew_combining_class(b);
            });
        }
        i = j;
    }
}

std::string cps_to_utf8(const std::vector<uint32_t> & cps) {
    std::string out;
    for (uint32_t cp : cps) utf8_append(out, cp);
    return out;
}

std::string round_letters_str(const std::string & s) {
    std::vector<uint32_t> cps = utf8_decode(s);
    apply_round_letters(cps);
    return cps_to_utf8(cps);
}

// ---------------------------------------------------------------------------
// GGUF metadata helpers for the convention correction stages.
// ---------------------------------------------------------------------------
struct heocr_crnn_router_stage {
    bool present = false;
    bool gated = false;
    int nconv = 0;
    int hidden = 0;
    int mid = 0;
    int classes = 0;
    std::vector<float> w1, b1, w2, b2;
    std::vector<uint8_t> cpoints;
    float cfloor = -1e6f;
    float cmargin = 0.2f;
    std::vector<uint8_t> eligible;
};

std::vector<std::string> parse_json_string_array(const std::string & s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] != '"') {
            i++;
            continue;
        }
        i++;
        std::string cur;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                i++;
                cur.push_back(s[i]);
            } else {
                cur.push_back(s[i]);
            }
            i++;
        }
        if (i < s.size()) i++;
        out.push_back(cur);
    }
    return out;
}

bool parse_cantillation_router(const std::string & s, std::vector<float> & weights, float & bias, float & threshold) {
    weights.clear();
    auto find_key = [&](const char * key) -> const char * {
        std::string pat = std::string("\"") + key + "\"";
        const size_t pos = s.find(pat);
        if (pos == std::string::npos) return nullptr;
        const char * p = s.c_str() + pos + pat.size();
        while (*p && (*p == ' ' || *p == ':' || *p == '\t')) p++;
        return p;
    };
    const char * w = find_key("weights");
    if (!w || *w != '[') return false;
    w++;
    while (*w && *w != ']') {
        while (*w == ' ' || *w == ',' || *w == '\n' || *w == '\t') w++;
        if (*w == ']') break;
        char * end = nullptr;
        double v = strtod(w, &end);
        if (end == w) return false;
        weights.push_back((float)v);
        w = end;
    }
    if (!*w) return false;
    const char * b = find_key("bias");
    const char * t = find_key("threshold");
    if (!b || !t) return false;
    bias = (float)strtod(b, nullptr);
    threshold = (float)strtod(t, nullptr);
    return weights.size() == 32;
}

bool load_router_stage(gguf_context * meta, const char * prefix, int hidden, int classes, bool gated,
                       heocr_crnn_router_stage & st) {
    const std::string p(prefix);
    const int nconv = (int)core_gguf::kv_u32(meta, (p + ".nconv").c_str(), 0);
    if (nconv <= 0) return false;
    st.w1 = core_gguf::kv_f32_array(meta, (p + ".w1").c_str());
    st.b1 = core_gguf::kv_f32_array(meta, (p + ".b1").c_str());
    st.w2 = core_gguf::kv_f32_array(meta, (p + ".w2").c_str());
    st.b2 = core_gguf::kv_f32_array(meta, (p + ".b2").c_str());
    if (st.w1.empty() || st.w2.empty()) return false;
    if (st.w1.size() % ((size_t)nconv * hidden) != 0) return false;
    const int mid = (int)(st.w1.size() / ((size_t)nconv * hidden));
    if (st.w1.size() != (size_t)nconv * hidden * mid || st.w2.size() != (size_t)nconv * mid * classes ||
        st.b1.size() != (size_t)nconv * mid || st.b2.size() != (size_t)nconv * classes)
        return false;
    const std::vector<int> cp = core_gguf::kv_i32_array(meta, (p + ".cpoints").c_str());
    if (cp.size() != (size_t)classes) return false;
    st.cpoints.resize(cp.size());
    for (size_t i = 0; i < cp.size(); i++) st.cpoints[i] = cp[i] ? 1 : 0;
    st.cfloor = core_gguf::kv_f32(meta, (p + ".cfloor").c_str(), -1e6f);
    st.cmargin = core_gguf::kv_f32(meta, (p + ".cmargin").c_str(), 0.2f);
    st.nconv = nconv;
    st.hidden = hidden;
    st.mid = mid;
    st.classes = classes;
    st.gated = gated;
    if (gated) {
        const std::vector<int> el = core_gguf::kv_i32_array(meta, (p + ".eligible").c_str());
        st.eligible.assign((size_t)nconv, 1);
        for (size_t i = 0; i < el.size() && i < (size_t)nconv; i++) st.eligible[i] = el[i] ? 1 : 0;
    }
    st.present = true;
    return true;
}

// ---------------------------------------------------------------------------
// Cantillation visual router (heocr.ocr.convention.cantillation_features).
// ---------------------------------------------------------------------------
bool numpy_quantile_sorted(const std::vector<double> & v, double q, double & out) {
    if (v.empty()) return false;
    const double idx = (double)(v.size() - 1) * q;
    const size_t lo = (size_t)std::floor(idx);
    const size_t hi = (size_t)std::ceil(idx);
    const double frac = idx - (double)lo;
    out = v[lo] + (v[hi] - v[lo]) * frac;
    return true;
}

bool cantillation_features(const uint8_t * gray, int w, int h, double out_features[32]) {
    if (w <= 0 || h <= 0) return false;
    int width = (int)std::nearbyint((double)w * 48.0 / (double)h);
    if (width < 1) width = 1;
    if (width > 2048) width = 2048;
    std::vector<uint8_t> pixels = pillow_resize_u8(gray, w, h, width, 48, false);
    std::vector<double> sample;
    for (int y = 0; y < 48; y += 8)
        for (int x = 0; x < width; x += 8) sample.push_back((double)pixels[(size_t)y * width + x]);
    std::sort(sample.begin(), sample.end());
    double paper = 0.0;
    if (!sample.empty()) {
        const double rank = (double)(sample.size() - 1) * 0.85;
        const size_t lo = (size_t)std::floor(rank), hi = (size_t)std::ceil(rank);
        const double frac = rank - (double)lo;
        paper = sample[lo] + (sample[hi] - sample[lo]) * frac;
    }
    if (paper < 32.0) paper = 32.0;
    const size_t npix = (size_t)width * 48;
    std::vector<float> ink(npix);
    for (size_t i = 0; i < npix; i++) {
        const float v = 1.0f - (float)pixels[i] / (float)paper;
        ink[i] = v > 0.0f ? v : 0.0f;
    }
    std::vector<double> ink_sorted(npix);
    for (size_t i = 0; i < npix; i++) ink_sorted[i] = (double)ink[i];
    std::sort(ink_sorted.begin(), ink_sorted.end());
    double q96 = 0.0;
    if (!numpy_quantile_sorted(ink_sorted, 0.96, q96)) return false;
    const double level = std::max(0.13, std::min(0.30, q96 * 0.46));
    std::vector<uint8_t> mask(npix);
    for (size_t i = 0; i < npix; i++) mask[i] = ((double)ink[i] >= level) ? 1 : 0;

    struct run {
        int row, left, right;
    };
    std::vector<run> runs;
    for (int y = 0; y < 48; y++) {
        int x = 0;
        while (x < width) {
            if (!mask[(size_t)y * width + x]) {
                x++;
                continue;
            }
            const int x0 = x;
            while (x < width && mask[(size_t)y * width + x]) x++;
            runs.push_back({ y, x0, x });
        }
    }
    const int nr = (int)runs.size();
    std::vector<int> parent((size_t)nr);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int idx) {
        while (parent[(size_t)idx] != idx) {
            parent[(size_t)idx] = parent[(size_t)parent[(size_t)idx]];
            idx = parent[(size_t)idx];
        }
        return idx;
    };
    int previous = 0, start = 0;
    for (int i = 0; i < nr; i++) {
        if (runs[(size_t)i].row != runs[(size_t)start].row) {
            previous = start;
            start = i;
        }
        if (previous == start || runs[(size_t)previous].row != runs[(size_t)i].row - 1) continue;
        while (previous < start && runs[(size_t)previous].right < runs[(size_t)i].left) previous++;
        int j = previous;
        while (j < start && runs[(size_t)j].left <= runs[(size_t)i].right) {
            parent[(size_t)root(j)] = root(i);
            j++;
        }
    }
    struct box {
        int top, bottom, left, right, area;
    };
    std::vector<box> boxes;
    std::vector<int> group_to_box((size_t)nr, -1);
    for (int i = 0; i < nr; i++) {
        const int g = root(i);
        const run & r = runs[(size_t)i];
        if (group_to_box[(size_t)g] < 0) {
            group_to_box[(size_t)g] = (int)boxes.size();
            boxes.push_back({ r.row, r.row + 1, r.left, r.right, r.right - r.left });
        } else {
            box & b = boxes[(size_t)group_to_box[(size_t)g]];
            b.bottom = r.row + 1;
            b.left = std::min(b.left, r.left);
            b.right = std::max(b.right, r.right);
            b.area += r.right - r.left;
        }
    }
    std::vector<box> body;
    for (const auto & b : boxes) {
        if (b.bottom - b.top >= 15 && b.right - b.left >= 4 && b.right - b.left <= 105 && b.area >= 45)
            body.push_back(b);
    }
    if (body.size() < 5) return false;
    std::vector<double> tops, bottoms;
    for (const auto & b : body) {
        tops.push_back((double)b.top);
        bottoms.push_back((double)b.bottom);
    }
    std::sort(tops.begin(), tops.end());
    std::sort(bottoms.begin(), bottoms.end());
    auto median = [](const std::vector<double> & v) {
        const size_t n = v.size();
        return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    const double cap = median(tops), baseline = median(bottoms);
    const double height = baseline - cap;
    if (height < 13.0) return false;
    double result[32] = { 0.0 };
    for (const auto & b : boxes) {
        const double dx = (double)(b.right - b.left) / height;
        const double dy = (double)(b.bottom - b.top) / height;
        if (!(dx >= 0.075 && dx <= 0.53 && dy >= 0.075 && dy <= 0.53 && b.area >= 4)) continue;
        const double x = (double)(b.right + b.left) / 2.0;
        const double y = (double)(b.top + b.bottom) / 2.0;
        int zone;
        if (cap - 0.48 * height <= y && y <= cap + 0.02 * height)
            zone = 0;
        else if (baseline - 0.02 * height <= y && y <= baseline + 0.63 * height)
            zone = 1;
        else
            continue;
        bool near_letter = false;
        for (const auto & L : body) {
            if ((double)(L.left - 2) <= x && x <= (double)(L.right + 2)) {
                near_letter = true;
                break;
            }
        }
        if (!near_letter) continue;
        const int bx = std::min(3, (int)(dx * 9.0));
        const int by = std::min(3, (int)(dy * 9.0));
        result[zone * 16 + bx * 4 + by] += 1.0;
    }
    for (int i = 0; i < 32; i++) out_features[i] = result[i] / (double)body.size();
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Model context and inference.
// ---------------------------------------------------------------------------
struct heocr_crnn_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * trunk_logits = nullptr;
    ggml_tensor * final_norm = nullptr;

    int line_height = 48;
    int max_width = 2048;
    int min_width = 4;
    int stride = 4;
    int height_stride = 16;
    int num_classes = 0;
    int hidden = 384;
    int ffn = 1536;
    int num_layers = 8;
    int num_heads = 8;
    int head_dim = 48;
    int pos_kernel = 7;
    int pos_pad = 3;
    int collapse_kh = 3;
    int collapse_kw = 1;
    std::vector<int> cnn_channels;
    std::vector<int> pool_kh, pool_kw;
    std::vector<uint32_t> alphabet_cp;
    std::vector<std::string> alphabet_str;
    float min_confidence = 0.0f;
    bool resample_lanczos = false;
    float margin_y = 0.0f;
    bool canonical_marks = false;
    bool router_present = false;
    bool has_cantillation_router = false;
    std::vector<float> router_weights;
    float router_bias = 0.0f;
    float router_threshold = 0.0f;
    int num_conventions = 0;
    std::vector<std::string> conventions;
    int convention = -1; // -1 auto
    heocr_crnn_router_stage router1, router2;
    std::string version;
    std::string activation_quant;

    int canvas_width = 0;
    std::vector<float> input_host;
    std::vector<float> last_logits;
    std::vector<float> last_trunk_logits;
    std::vector<float> last_hidden;
    std::vector<float> last_confidences;
    int last_steps = 0;
    float last_confidence = 0.0f;
    bool last_accepted = true;
    int last_convention = 0;
    std::string result;
    std::string visual;
    heocr_crnn_timing last_timing = {};

    std::vector<uint8_t> last_gray;
    int last_gray_w = 0;
    int last_gray_h = 0;
    int last_width = 0;
};

namespace {

ggml_tensor * req(heocr_crnn_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "heocr_crnn");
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

int crnn_input_width(const heocr_crnn_context * c, int width, int height) {
    if (width < 1 || height < 1) return -1;
    const int64_t proportional = ((int64_t)width * c->line_height + height - 1) / height;
    int64_t v = ((proportional + c->stride - 1) / c->stride) * c->stride;
    if (v < c->min_width) v = c->min_width;
    if (v > c->max_width) v = c->max_width;
    return (int)v;
}

bool build_graph(heocr_crnn_context * c, int canvas_width) {
    if (c->canvas_width != 0) {
        c->canvas_width = 0;
        c->input = nullptr;
        c->trunk_logits = nullptr;
        c->final_norm = nullptr;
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
    const int T = canvas_width / c->stride;
    ggml_init_params ip = { 384ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;

    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, canvas_width, c->line_height, 1, 1);
    ggml_set_name(c->input, "heocr_crnn.input");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;

    auto conv = [&](ggml_tensor * in, const std::string & wn, const std::string & bn, int p0, int p1) {
        ggml_tensor * w = req(c, wn);
        ggml_tensor * y = ggml_conv_2d(g, w, in, 1, 1, p0, p1, 1, 1);
        if (!bn.empty()) {
            ggml_tensor * b = req(c, bn);
            y = ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
        }
        return y;
    };
    auto stage = [&](ggml_tensor * t, const std::string & name) {
        ggml_set_name(t, name.c_str());
        ggml_set_output(t);
        return t;
    };
    auto pool = [&](ggml_tensor * in, int kh, int kw) {
        return ggml_pool_2d(g, in, GGML_OP_POOL_MAX, kw, kh, kw, kh, 0.0f, 0.0f);
    };

    const int nconv = (int)c->cnn_channels.size();
    for (int i = 0; i < nconv; i++) {
        const std::string p = "cnn." + std::to_string(i) + ".";
        x = conv(x, p + "weight", p + "bias", 1, 1);
        x = stage(ggml_relu(g, x), "heocr_crnn.cnn" + std::to_string(i) + "_relu");
        if (i < (int)c->pool_kh.size() && c->pool_kh[(size_t)i] > 0) {
            x = stage(pool(x, c->pool_kh[(size_t)i], c->pool_kw[(size_t)i]),
                      "heocr_crnn.cnn" + std::to_string(i) + "_pool");
        }
    }
    x = stage(conv(x, "collapse.weight", "collapse.bias", 0, 0), "heocr_crnn.collapse");
    x = stage(ggml_relu(g, x), "heocr_crnn.collapse_relu");
    ggml_tensor * x2 = stage(ggml_reshape_2d(g, x, T, c->hidden), "heocr_crnn.squeeze");

    const int K = c->pos_kernel, pad = c->pos_pad;
    ggml_tensor * zero1 = ggml_cont(g, ggml_view_2d(g, x2, 1, c->hidden, x2->nb[1], 0));
    zero1 = ggml_scale(g, zero1, 0.0f);
    ggml_tensor * zero = ggml_repeat(g, zero1, ggml_new_tensor_2d(g, GGML_TYPE_F32, pad, c->hidden));
    ggml_tensor * padded = ggml_concat(g, ggml_concat(g, zero, x2, 0), zero, 0);
    ggml_tensor * wpos = req(c, "positional.pos.weight");
    ggml_tensor * pos = nullptr;
    for (int k = 0; k < K; k++) {
        ggml_tensor * tap = ggml_view_2d(g, padded, T, c->hidden, padded->nb[1], (size_t)k * padded->nb[0]);
        tap = ggml_cont(g, tap);
        ggml_tensor * wk = ggml_view_1d(g, wpos, c->hidden, (size_t)k * wpos->nb[1]);
        wk = ggml_reshape_2d(g, wk, 1, c->hidden);
        ggml_tensor * term = ggml_mul(g, tap, wk);
        pos = pos ? ggml_add(g, pos, term) : term;
    }
    pos = ggml_add(g, pos, ggml_reshape_2d(g, req(c, "positional.pos.bias"), 1, c->hidden));
    pos = stage(pos, "heocr_crnn.pos_conv");
    ggml_tensor * xa = stage(ggml_add(g, x2, pos), "heocr_crnn.pos_add");
    ggml_tensor * xt = stage(ggml_cont(g, ggml_transpose(g, xa)), "heocr_crnn.transpose");

    const int qkv_dim = 3 * c->hidden;
    const float qk_scale = 1.0f / std::sqrt((float)c->head_dim);
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string p = "enc.blk." + std::to_string(layer) + ".";
        const std::string ln = "heocr_crnn.l" + std::to_string(layer) + "_";
        ggml_tensor * xn = stage(layer_norm(g, xt, req(c, p + "norm1.weight"), req(c, p + "norm1.bias")), ln + "norm1");
        ggml_tensor * qkv =
            stage(linear(g, xn, req(c, p + "attn.qkv.weight"), req(c, p + "attn.qkv.bias")), ln + "qkv");
        if (qkv->ne[0] != qkv_dim) {
            fprintf(stderr, "heocr_crnn: qkv width %lld != %d\n", (long long)qkv->ne[0], qkv_dim);
            return false;
        }
        ggml_tensor * ctx = nullptr;
        for (int h = 0; h < c->num_heads; h++) {
            const int64_t off = (int64_t)h * c->head_dim;
            ggml_tensor * qh = ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)off * qkv->nb[0]));
            ggml_tensor * kh =
                ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(c->hidden + off) * qkv->nb[0]));
            ggml_tensor * vh = ggml_cont(
                g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(2 * c->hidden + off) * qkv->nb[0]));
            qh = ggml_scale(g, qh, qk_scale);
            ggml_tensor * scores = ggml_mul_mat(g, kh, qh);
            ggml_tensor * probs = ggml_soft_max(g, scores);
            ggml_tensor * vt = ggml_cont(g, ggml_transpose(g, vh));
            ggml_tensor * out_h = ggml_mul_mat(g, probs, vt);
            out_h = ggml_cont(g, ggml_transpose(g, out_h));
            ctx = h == 0 ? out_h : ggml_concat(g, ctx, out_h, 0);
        }
        ggml_tensor * attn = linear(g, ctx, req(c, p + "attn.out.weight"), req(c, p + "attn.out.bias"));
        xt = stage(ggml_add(g, xt, attn), ln + "attn_resid");

        ggml_tensor * xn2 =
            stage(layer_norm(g, xt, req(c, p + "norm2.weight"), req(c, p + "norm2.bias")), ln + "norm2");
        ggml_tensor * ff = linear(g, xn2, req(c, p + "ffn.up.weight"), req(c, p + "ffn.up.bias"));
        ff = stage(ggml_gelu_erf(g, ff), ln + "ffn_gelu");
        ggml_tensor * ffn_out =
            stage(linear(g, ff, req(c, p + "ffn.down.weight"), req(c, p + "ffn.down.bias")), ln + "ffn_linear");
        xt = stage(ggml_add(g, xt, ffn_out), ln + "out");
    }

    c->final_norm =
        stage(layer_norm(g, xt, req(c, "enc.norm.weight"), req(c, "enc.norm.bias")), "heocr_crnn.final_norm");
    c->trunk_logits =
        stage(linear(g, c->final_norm, req(c, "head.weight"), req(c, "head.bias")), "heocr_crnn.trunk_logits");

    c->graph = ggml_new_graph_custom(g, 262144, false);
    ggml_build_forward_expand(c->graph, c->trunk_logits);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    c->canvas_width = canvas_width;
    return true;
}

std::vector<float> preprocess_canvas(const heocr_crnn_context * c, const uint8_t * gray, int w, int h, int width) {
    std::vector<uint8_t> resized = pillow_resize_u8(gray, w, h, width, c->line_height, c->resample_lanczos);
    std::vector<float> host((size_t)width * c->line_height);
    for (int y = 0; y < c->line_height; y++) {
        const uint8_t * row = resized.data() + (size_t)y * width;
        float * dst = host.data() + (size_t)y * width;
        for (int x = 0; x < width; x++) dst[x] = 1.0f - (float)row[x] / 255.0f;
    }
    return host;
}

bool run_graph(heocr_crnn_context * c, const std::vector<float> & host, int width, std::vector<float> & logits_out,
               std::vector<float> * norm_out) {
    if (width != c->canvas_width && !build_graph(c, width)) return false;
    ggml_backend_tensor_set(c->input, host.data(), 0, host.size() * sizeof(float));
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    const int T = width / c->stride;
    logits_out.assign((size_t)T * c->num_classes, 0.0f);
    ggml_backend_tensor_get(c->trunk_logits, logits_out.data(), 0, logits_out.size() * sizeof(float));
    if (norm_out) {
        norm_out->assign((size_t)T * c->hidden, 0.0f);
        ggml_backend_tensor_get(c->final_norm, norm_out->data(), 0, norm_out->size() * sizeof(float));
    }
    return true;
}

void router_stage_apply(const heocr_crnn_router_stage & st, int T, const std::vector<float> & hidden_in, int conv,
                        std::vector<float> & logits) {
    if (!st.present) return;
    if (conv < 0 || conv >= st.nconv) return;
    if (st.gated && conv < (int)st.eligible.size() && !st.eligible[(size_t)conv]) return;
    const int H = st.hidden, M = st.mid, C = st.classes;
    const float * w1c = st.w1.data() + (size_t)conv * H * M;
    const float * b1c = st.b1.data() + (size_t)conv * M;
    const float * w2c = st.w2.data() + (size_t)conv * M * C;
    const float * b2c = st.b2.data() + (size_t)conv * C;
    std::vector<float> a((size_t)M), d((size_t)C);
    for (int t = 0; t < T; t++) {
        const float * hrow = hidden_in.data() + (size_t)t * H;
        float * lrow = logits.data() + (size_t)t * C;
        for (int m = 0; m < M; m++) {
            float s = b1c[m];
            for (int h = 0; h < H; h++) s += hrow[h] * w1c[(size_t)h * M + (size_t)m];
            a[(size_t)m] = s > 0.0f ? s : 0.0f;
        }
        for (int k = 0; k < C; k++) {
            float s = b2c[k];
            for (int m = 0; m < M; m++) s += a[(size_t)m] * w2c[(size_t)m * C + (size_t)k];
            d[(size_t)k] = s;
        }
        int am = 0;
        for (int k = 1; k < C; k++)
            if (lrow[k] > lrow[am]) am = k;
        if (!st.cpoints[(size_t)am]) continue;
        float maxp = -std::numeric_limits<float>::infinity();
        float maxq = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < C; k++) {
            const bool pt = st.cpoints[(size_t)k] != 0;
            const float p = pt ? (lrow[k] + d[(size_t)k]) : st.cfloor;
            const float q = pt ? st.cfloor : lrow[k];
            if (p > maxp) maxp = p;
            if (q > maxq) maxq = q;
        }
        float lift = maxq - maxp + st.cmargin;
        if (lift < 0.0f) lift = 0.0f;
        for (int k = 0; k < C; k++) {
            if (st.cpoints[(size_t)k]) lrow[k] = lrow[k] + d[(size_t)k] + lift;
        }
    }
}

int auto_convention(const heocr_crnn_context * c, const uint8_t * gray, int w, int h) {
    if (!c->has_cantillation_router) return 0;
    double feats[32];
    if (!cantillation_features(gray, w, h, feats)) return 0;
    double score = (double)c->router_bias;
    for (int i = 0; i < 32; i++) score += feats[i] * (double)c->router_weights[(size_t)i];
    return score > (double)c->router_threshold ? 1 : 0;
}

bool recognize_gray_internal(heocr_crnn_context * c, const uint8_t * gray, int w, int h, int * out_len) {
    if (!c || !gray || w <= 0 || h <= 0) return false;
    const auto total_start = std::chrono::steady_clock::now();
    c->last_gray.assign(gray, gray + (size_t)w * h);
    c->last_gray_w = w;
    c->last_gray_h = h;

    int conv_idx = 0;
    if (c->num_conventions > 0) {
        if (c->convention >= 0 && c->convention < c->num_conventions) {
            conv_idx = c->convention;
        } else {
            conv_idx = auto_convention(c, gray, w, h);
        }
    }
    c->last_convention = conv_idx;

    const int width = crnn_input_width(c, w, h);
    if (width <= 0) return false;
    const auto pre_start = std::chrono::steady_clock::now();
    std::vector<float> host = preprocess_canvas(c, gray, w, h, width);
    const auto pre_end = std::chrono::steady_clock::now();
    std::vector<float> trunk;
    std::vector<float> hidden;
    if (!run_graph(c, host, width, trunk, (c->router_present || c->router1.present) ? &hidden : nullptr)) return false;
    const auto graph_end = std::chrono::steady_clock::now();
    const int T = width / c->stride;
    if (T <= 0) return false;
    c->input_host = host;
    c->last_width = width;
    c->last_steps = T;
    c->last_trunk_logits = trunk;
    c->last_hidden = hidden;
    c->last_logits = trunk;
    if (c->router1.present) {
        router_stage_apply(c->router1, T, hidden, conv_idx, c->last_logits);
        if (c->router2.present) router_stage_apply(c->router2, T, hidden, conv_idx, c->last_logits);
    }

    // greedy CTC decode
    const int C = c->num_classes;
    std::vector<int> tokens((size_t)T, 0);
    std::vector<float> best((size_t)T, 0.0f);
    double conf_sum = 0.0;
    size_t conf_count = 0;
    for (int t = 0; t < T; t++) {
        const float * row = c->last_logits.data() + (size_t)t * C;
        int am = 0;
        float mx = row[0];
        for (int k = 1; k < C; k++) {
            if (row[k] > mx) {
                mx = row[k];
                am = k;
            }
        }
        double sum = 0.0;
        std::vector<float> probs((size_t)C);
        for (int k = 0; k < C; k++) {
            const float p = std::exp(row[k] - mx);
            probs[(size_t)k] = p;
            sum += p;
        }
        const float inv = (float)(1.0 / sum);
        float bestp = probs[(size_t)am] * inv;
        tokens[(size_t)t] = am;
        best[(size_t)t] = bestp;
        if (am != 0) {
            conf_sum += bestp;
            conf_count++;
        }
    }
    const bool has_conf = conf_count > 0;
    const double confidence = has_conf ? conf_sum / (double)conf_count : 0.0;
    c->last_confidence = (float)confidence;
    c->last_accepted = !has_conf || c->min_confidence <= 0.0f || confidence >= (double)c->min_confidence;

    std::vector<uint32_t> chars;
    std::vector<float> certainties;
    int previous = 0;
    int last = -1;
    const double wide = (4.0 / 3.0) * (double)c->line_height / (double)c->stride;
    for (int t = 0; t < T; t++) {
        const int token = tokens[(size_t)t];
        const float prob = best[(size_t)t];
        if (token != 0 && token != previous) {
            uint32_t cp = c->alphabet_cp[(size_t)(token - 1)];
            if (cp == 0x05BA) cp = 0x05B9;
            if (last >= 0 && (double)(t - last) >= wide && cp != ' ' && !chars.empty() && chars.back() != ' ') {
                chars.push_back(' ');
                certainties.push_back(1.0f);
            }
            chars.push_back(cp);
            certainties.push_back(prob);
        } else if (token != 0) {
            if (!certainties.empty()) certainties.back() = std::max(certainties.back(), prob);
        }
        if (token != 0) last = t;
        previous = token;
    }
    std::vector<uint32_t> rounded = chars;
    apply_round_letters(rounded);
    c->visual = cps_to_utf8(rounded);
    const std::string logical = logical_with_order(c->visual);
    std::vector<uint32_t> logical_cp = utf8_decode(logical);
    if (c->canonical_marks) canonical_mark_order(logical_cp);
    logical_cp = samekh_in_words(logical_cp);
    c->result = cps_to_utf8(logical_cp);
    if (out_len) *out_len = (int)c->result.size();
    c->last_confidences = certainties;
    const auto decode_end = std::chrono::steady_clock::now();
    c->last_timing.preprocess_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();
    c->last_timing.graph_ms = std::chrono::duration<double, std::milli>(graph_end - pre_end).count();
    c->last_timing.decode_ms = std::chrono::duration<double, std::milli>(decode_end - graph_end).count();
    c->last_timing.total_ms = std::chrono::duration<double, std::milli>(decode_end - total_start).count();
    if (core_env::on("CRISPEMBED_HEOCR_CRNN_BENCH")) {
        fprintf(stderr,
                "[heocr-crnn-bench] preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms steps=%d width=%d conv=%d\n",
                c->last_timing.preprocess_ms, c->last_timing.graph_ms, c->last_timing.decode_ms,
                c->last_timing.total_ms, T, width, conv_idx);
    }
    return true;
}

bool copy_graph_tensor(ggml_cgraph * graph, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "heocr-crnn-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

} // namespace

static bool copy_stage(heocr_crnn_context * c, const std::string & key, std::vector<float> & out) {
    return copy_graph_tensor(c->graph, "heocr_crnn." + key, out);
}

extern "C" int heocr_crnn_diff(heocr_crnn_context * c, const char * ref_path) {
    if (!c || !ref_path || c->last_gray.empty()) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    constexpr double kDegenerateRowNorm = 2e-3;
    constexpr float kDegenerateRowAbs = 2e-3f;
    auto check = [&](const std::string & ref_name, const float * data, size_t n) {
        if (!ref.has(ref_name)) {
            fprintf(stderr, "heocr-crnn-diff: reference is missing '%s'\n", ref_name.c_str());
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

    // Use the reference's resolved convention when present (the dumper stores
    // the index it ran with; -1 means the native auto router).
    const std::string ref_conv = ref.meta("heocr.convention");
    if (!ref_conv.empty()) c->convention = atoi(ref_conv.c_str());
    int text_len = 0;
    if (!recognize_gray_internal(c, c->last_gray.data(), c->last_gray_w, c->last_gray_h, &text_len)) {
        fprintf(stderr, "heocr-crnn-diff: native run failed\n");
        return failures + 1;
    }
    const int width = c->last_width;
    const int T = c->last_steps;
    const std::string ref_width = ref.meta("heocr.input_width");
    if (!ref_width.empty() && atoi(ref_width.c_str()) != width) {
        printf("input_width         mine=%d ref=%s FAIL\n", width, ref_width.c_str());
        failures++;
    }
    check("input_image", c->input_host.data(), c->input_host.size());

    std::vector<float> raw;
    auto graph_stage = [&](const std::string & key) {
        if (!copy_stage(c, key, raw)) {
            failures++;
            return;
        }
        check(key, raw.data(), raw.size());
    };
    const int nconv = (int)c->cnn_channels.size();
    for (int i = 0; i < nconv; i++) {
        graph_stage("cnn" + std::to_string(i) + "_relu");
        if (i < (int)c->pool_kh.size() && c->pool_kh[(size_t)i] > 0) graph_stage("cnn" + std::to_string(i) + "_pool");
    }
    for (const char * key : { "collapse", "collapse_relu", "squeeze", "pos_conv", "pos_add", "transpose" })
        graph_stage(key);
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string ln = "l" + std::to_string(layer) + "_";
        for (const char * suffix : { "norm1", "qkv", "attn_resid", "norm2", "ffn_gelu", "ffn_linear", "out" })
            graph_stage(ln + suffix);
    }
    graph_stage("final_norm");
    if (ref.has("trunk_logits")) {
        graph_stage("trunk_logits");
    }
    check("logits", c->last_logits.data(), c->last_logits.size());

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
            const size_t mine_steps = c->last_logits.size() / (size_t)c->num_classes;
            const size_t cmp_steps = std::min(steps, mine_steps);
            if (cmp_steps != steps || mine_steps != steps) {
                printf("logits_steps        mine=%zu ref=%zu FAIL\n", mine_steps, steps);
                failures++;
            }
            for (size_t t = 0; t < cmp_steps; t++) {
                const float * a = c->last_logits.data() + t * (size_t)c->num_classes;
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

extern "C" heocr_crnn_context * heocr_crnn_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new heocr_crnn_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        heocr_crnn_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "heocr_crnn") {
        fprintf(stderr, "heocr_crnn: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        heocr_crnn_free(c);
        return nullptr;
    }
    if (core_gguf::kv_u32(meta, "heocr.format_version", 0) != 1) {
        fprintf(stderr, "heocr_crnn: unsupported format_version\n");
        core_gguf::free_metadata(meta);
        heocr_crnn_free(c);
        return nullptr;
    }
    c->version = core_gguf::kv_str(meta, "heocr.version", "unknown");
    c->line_height = (int)core_gguf::kv_u32(meta, "heocr.line_height", 48);
    c->max_width = (int)core_gguf::kv_u32(meta, "heocr.max_width", 2048);
    c->min_width = (int)core_gguf::kv_u32(meta, "heocr.min_width", 4);
    c->stride = (int)core_gguf::kv_u32(meta, "heocr.stride", 4);
    c->height_stride = (int)core_gguf::kv_u32(meta, "heocr.height_stride", 16);
    c->num_classes = (int)core_gguf::kv_u32(meta, "heocr.num_classes", 0);
    c->hidden = (int)core_gguf::kv_u32(meta, "heocr.hidden_size", 384);
    c->ffn = (int)core_gguf::kv_u32(meta, "heocr.ffn_size", 1536);
    c->num_layers = (int)core_gguf::kv_u32(meta, "heocr.num_layers", 8);
    c->num_heads = (int)core_gguf::kv_u32(meta, "heocr.num_heads", 8);
    c->head_dim = (int)core_gguf::kv_u32(meta, "heocr.head_dim", 48);
    c->pos_kernel = (int)core_gguf::kv_u32(meta, "heocr.pos_kernel", 7);
    c->pos_pad = (int)core_gguf::kv_u32(meta, "heocr.pos_pad", 3);
    c->collapse_kh = (int)core_gguf::kv_u32(meta, "heocr.collapse_kernel_h", 3);
    c->collapse_kw = (int)core_gguf::kv_u32(meta, "heocr.collapse_kernel_w", 1);
    c->cnn_channels = core_gguf::kv_i32_array(meta, "heocr.cnn_channels");
    c->pool_kh = core_gguf::kv_i32_array(meta, "heocr.cnn_pool_kh");
    c->pool_kw = core_gguf::kv_i32_array(meta, "heocr.cnn_pool_kw");
    c->min_confidence = core_gguf::kv_f32(meta, "heocr.min_confidence", 0.0f);
    const std::string resample = core_gguf::kv_str(meta, "heocr.resample", "bilinear");
    c->resample_lanczos = resample == "lanczos";
    if (resample != "bilinear" && resample != "lanczos") {
        fprintf(stderr, "heocr_crnn: unknown resample filter '%s'\n", resample.c_str());
        core_gguf::free_metadata(meta);
        heocr_crnn_free(c);
        return nullptr;
    }
    c->margin_y = core_gguf::kv_f32(meta, "heocr.margin_y", 0.0f);
    c->canonical_marks = core_gguf::kv_u32(meta, "heocr.canonical_marks", 0) != 0;
    c->activation_quant = core_gguf::kv_str(meta, "heocr.activation_quant", "none");
    c->alphabet_str = core_gguf::kv_str_array(meta, "heocr.alphabet");
    for (const auto & a : c->alphabet_str) {
        std::vector<uint32_t> cp = utf8_decode(a);
        if (cp.size() != 1) {
            fprintf(stderr, "heocr_crnn: alphabet entry '%s' is not one codepoint\n", a.c_str());
            core_gguf::free_metadata(meta);
            heocr_crnn_free(c);
            return nullptr;
        }
        c->alphabet_cp.push_back(cp[0]);
    }
    const std::string conv_json = core_gguf::kv_str(meta, "heocr.conventions", "");
    if (!conv_json.empty()) {
        c->conventions = parse_json_string_array(conv_json);
        c->num_conventions = (int)c->conventions.size();
    }
    const std::string cant_json = core_gguf::kv_str(meta, "heocr.cantillation_router", "");
    if (!cant_json.empty()) {
        if (!parse_cantillation_router(cant_json, c->router_weights, c->router_bias, c->router_threshold)) {
            fprintf(stderr, "heocr_crnn: invalid cantillation_router metadata\n");
            core_gguf::free_metadata(meta);
            heocr_crnn_free(c);
            return nullptr;
        }
        c->has_cantillation_router = true;
    }
    c->router1.present = load_router_stage(meta, "heocr.router", c->hidden, c->num_classes, true, c->router1);
    c->router2.present = load_router_stage(meta, "heocr.router2", c->hidden, c->num_classes, false, c->router2);
    c->router_present = c->router1.present || c->router2.present;
    core_gguf::free_metadata(meta);
    if (c->line_height <= 0 || c->stride != 4 || c->num_classes <= 0 ||
        c->alphabet_cp.size() + 1 != (size_t)c->num_classes || c->num_heads <= 0 || c->hidden % c->num_heads != 0 ||
        c->head_dim <= 0 || c->head_dim != c->hidden / c->num_heads || c->num_layers <= 0 ||
        c->cnn_channels.size() != 6 || c->pool_kh.size() != c->cnn_channels.size() ||
        c->pool_kw.size() != c->cnn_channels.size() || c->pos_kernel != 7 || c->pos_pad != 3) {
        fprintf(stderr,
                "heocr_crnn: inconsistent GGUF metadata (height=%d classes=%d alphabet=%zu hidden=%d heads=%d)\n",
                c->line_height, c->num_classes, c->alphabet_cp.size(), c->hidden, c->num_heads);
        heocr_crnn_free(c);
        return nullptr;
    }
    if (c->num_conventions > 0 && c->router1.present && c->router1.nconv != c->num_conventions) {
        fprintf(stderr, "heocr_crnn: router conventions %d != metadata conventions %d\n", c->router1.nconv,
                c->num_conventions);
        heocr_crnn_free(c);
        return nullptr;
    }
    if (!core_gguf::load_weights(model_path, c->backend, "heocr_crnn", c->wl)) {
        heocr_crnn_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void heocr_crnn_free(heocr_crnn_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" const char * heocr_crnn_recognize_gray(heocr_crnn_context * c, const uint8_t * gray, int width, int height,
                                                  int * out_len) {
    if (!c || !gray) return nullptr;
    if (!recognize_gray_internal(c, gray, width, height, out_len)) return nullptr;
    return c->result.c_str();
}

extern "C" const char * heocr_crnn_recognize(heocr_crnn_context * c, const uint8_t * pixels, int width, int height,
                                             int channels, int * out_len) {
    if (!c || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4) return nullptr;
    if (channels == 1) return heocr_crnn_recognize_gray(c, pixels, width, height, out_len);
    std::vector<uint8_t> gray((size_t)width * height, 0);
    if (channels == 3 || channels == 4) {
        for (size_t i = 0; i < (size_t)width * height; i++) {
            const uint8_t * px = pixels + i * (size_t)channels;
            const int32_t v = (int32_t)px[0] * 19595 + (int32_t)px[1] * 38470 + (int32_t)px[2] * 7471 + 0x8000;
            gray[i] = (uint8_t)(v >> 16);
        }
    } else {
        gray.assign(pixels, pixels + (size_t)width * height * channels);
    }
    return heocr_crnn_recognize_gray(c, gray.data(), width, height, out_len);
}

extern "C" int heocr_crnn_line_height(const heocr_crnn_context * c) {
    return c ? c->line_height : 0;
}
extern "C" int heocr_crnn_max_width(const heocr_crnn_context * c) {
    return c ? c->max_width : 0;
}
extern "C" int heocr_crnn_num_classes(const heocr_crnn_context * c) {
    return c ? c->num_classes : 0;
}
extern "C" float heocr_crnn_min_confidence(const heocr_crnn_context * c) {
    return c ? c->min_confidence : 0.0f;
}
extern "C" int heocr_crnn_convention_count(const heocr_crnn_context * c) {
    return c ? c->num_conventions : 0;
}
extern "C" const char * heocr_crnn_convention_name(const heocr_crnn_context * c, int index) {
    if (!c || index < 0 || index >= (int)c->conventions.size()) return nullptr;
    return c->conventions[(size_t)index].c_str();
}
extern "C" int heocr_crnn_set_convention(heocr_crnn_context * c, int convention) {
    if (!c) return -1;
    if (convention == -1) {
        c->convention = -1;
        return 0;
    }
    if (convention < 0 || convention >= c->num_conventions) return -1;
    c->convention = convention;
    return 0;
}
extern "C" int heocr_crnn_last_convention(const heocr_crnn_context * c) {
    return c ? c->last_convention : -1;
}
extern "C" float heocr_crnn_last_confidence(const heocr_crnn_context * c) {
    return c ? c->last_confidence : 0.0f;
}
extern "C" bool heocr_crnn_last_accepted(const heocr_crnn_context * c) {
    return c ? c->last_accepted : false;
}
extern "C" const char * heocr_crnn_last_visual(const heocr_crnn_context * c) {
    return c ? c->visual.c_str() : nullptr;
}
extern "C" const float * heocr_crnn_last_confidences(const heocr_crnn_context * c, int * count) {
    if (count) *count = c ? (int)c->last_confidences.size() : 0;
    return c && !c->last_confidences.empty() ? c->last_confidences.data() : nullptr;
}
extern "C" const float * heocr_crnn_last_logits(const heocr_crnn_context * c, int * time_steps, int * classes) {
    if (time_steps) *time_steps = c ? c->last_steps : 0;
    if (classes) *classes = c ? c->num_classes : 0;
    return c && !c->last_logits.empty() ? c->last_logits.data() : nullptr;
}
extern "C" bool heocr_crnn_last_timing(const heocr_crnn_context * c, heocr_crnn_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}
extern "C" const char * heocr_crnn_logical_from_visual(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? logical_with_order(visual) : std::string();
    return buffer.c_str();
}
extern "C" const char * heocr_crnn_logical_left_to_right(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? logical_left_to_right(visual) : std::string();
    return buffer.c_str();
}
extern "C" const char * heocr_crnn_round_letters(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? round_letters_str(visual) : std::string();
    return buffer.c_str();
}
