// SPDX-License-Identifier: Apache-2.0
// Native port of PageCleave 1.0.2 (Copyright 2026 Arbaz Siddiqui). See
// NOTICE.marker and pagecleave.h.
//
// The trees compare against float64 thresholds learned from features computed
// by CPython 3.12, Pillow and numpy, so this file reproduces their arithmetic:
// code-point string semantics, Pillow's fixed-point bilinear resize, numpy's
// pairwise summation and the OpenBLAS Haswell sdot lane order. Do not simplify
// a sum or reorder a reduction here without rerunning tests/test_pagecleave.cpp
// against tools/dump_pagecleave_reference.py. CMake builds this file with
// -ffp-contract=off for the same reason.
#include "pagecleave.h"

#include "core/gguf_loader.h"
#include "core/json_value.h"
#include "core/py_str.h"
#include "pagecleave_unicode.h"
#include "pyre.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace pagecleave {
namespace {

using ustr = std::u32string;
namespace uni = pagecleave_unicode;

// ------------------------------------------------------------ characters ----
template <size_t N> bool in_table(const uint32_t (&t)[N], char32_t c) {
    size_t lo = 0, hi = N / 2;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c < t[mid * 2])
            hi = mid;
        else if (c > t[mid * 2 + 1])
            lo = mid + 1;
        else
            return true;
    }
    return false;
}
bool isspace(char32_t c) {
    return c < 128 ? c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f) : py_str::isspace(c);
}
bool isalpha(char32_t c) {
    return c < 128 ? (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') : py_str::isalpha(c);
}
bool isdigit(char32_t c) { // str.isdigit: decimals plus superscripts, circled digits, ...
    return c < 128 ? c >= '0' && c <= '9' : in_table(uni::digit_ranges, c);
}
bool isalnum(char32_t c) {
    return c < 128 ? isalpha(c) || isdigit(c) : py_str::isalnum(c);
}
bool isword(char32_t c) {
    return c == '_' || isalnum(c);
}
bool isupper(char32_t c) {
    return c < 128 ? c >= 'A' && c <= 'Z' : in_table(uni::upper_ranges, c);
}
bool iscased(char32_t c) {
    return c < 128 ? isalpha(c) : in_table(uni::cased_ranges, c);
}
// unicodedata.decimal, or -1.
int decimal(char32_t c) {
    if (c < 128) return c >= '0' && c <= '9' ? int(c - '0') : -1;
    const auto * end = std::end(uni::decimal_zeros);
    const auto * it = std::upper_bound(std::begin(uni::decimal_zeros), end, uint32_t(c));
    if (it == std::begin(uni::decimal_zeros)) return -1;
    const uint32_t d = uint32_t(c) - *(it - 1);
    return d < 10 ? int(d) : -1;
}
int script(char32_t c) {
    if (c < 0x250) return 0;
    if (0x370 <= c && c < 0x530) return 1;
    if (0x590 <= c && c < 0x800) return 2;
    if (0x900 <= c && c < 0xE80) return 3;
    if ((0x1100 <= c && c < 0x11FF) || (0xAC00 <= c && c < 0xD7B0)) return 4;
    if ((0x3040 <= c && c < 0x3100) || (0x3400 <= c && c < 0xA000) || (0xF900 <= c && c < 0xFB00)) return 5;
    return 6;
}

// ------------------------------------------------------------------ NFKC ----
unsigned ccc(char32_t c) {
    size_t lo = 0, hi = std::size(uni::ccc_ranges) / 3;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const uint32_t * r = uni::ccc_ranges + mid * 3;
        if (c < r[0])
            hi = mid;
        else if (c > r[1])
            lo = mid + 1;
        else
            return r[2];
    }
    return 0;
}
void nfkd(char32_t c, ustr & out) {
    if (c >= 0xAC00 && c < 0xAC00 + 11172) {
        const uint32_t i = uint32_t(c) - 0xAC00;
        out.push_back(0x1100 + i / 588);
        out.push_back(0x1161 + (i % 588) / 28);
        if (i % 28) out.push_back(0x11A7 + i % 28);
        return;
    }
    size_t lo = 0, hi = std::size(uni::nfkd_index) / 3;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const uint32_t * r = uni::nfkd_index + mid * 3;
        if (c < r[0]) {
            hi = mid;
        } else if (c > r[0]) {
            lo = mid + 1;
        } else {
            for (uint32_t k = 0; k < r[2]; ++k) out.push_back(uni::nfkd_pool[r[1] + k]);
            return;
        }
    }
    out.push_back(c);
}
char32_t compose(char32_t a, char32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
        return 0xAC00 + ((uint32_t(a) - 0x1100) * 21 + (uint32_t(b) - 0x1161)) * 28;
    if (a >= 0xAC00 && a < 0xAC00 + 11172 && (uint32_t(a) - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3)
        return a + (b - 0x11A7);
    size_t lo = 0, hi = std::size(uni::compositions) / 3;
    const uint64_t key = (uint64_t(a) << 32) | b;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const uint32_t * r = uni::compositions + mid * 3;
        const uint64_t k = (uint64_t(r[0]) << 32) | r[1];
        if (key < k)
            hi = mid;
        else if (key > k)
            lo = mid + 1;
        else
            return r[2];
    }
    return 0;
}
bool is_ascii(const ustr & s) {
    return std::all_of(s.begin(), s.end(), [](char32_t c) { return c < 128; });
}
ustr nfkc(const ustr & s) {
    if (is_ascii(s)) return s;
    ustr d;
    d.reserve(s.size());
    for (char32_t c : s) nfkd(c, d);
    for (size_t i = 0; i < d.size();) { // canonical ordering
        if (!ccc(d[i])) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < d.size() && ccc(d[j])) ++j;
        std::stable_sort(d.begin() + long(i), d.begin() + long(j),
                         [](char32_t a, char32_t b) { return ccc(a) < ccc(b); });
        i = j;
    }
    ustr out;
    out.reserve(d.size());
    size_t starter = ustr::npos;
    unsigned last = 0; // class of the last character kept after the starter
    for (char32_t c : d) {
        const unsigned k = ccc(c);
        if (starter != ustr::npos && (out.size() == starter + 1 || (last != 0 && last < k))) {
            if (const char32_t joined = compose(out[starter], c)) {
                out[starter] = joined;
                continue;
            }
        }
        out.push_back(c);
        if (!k) starter = out.size() - 1;
        last = k;
    }
    return out;
}
// _text._norm: NFKC, then every non-ASCII decimal digit as ASCII.
ustr norm(const ustr & s) {
    ustr t = nfkc(s);
    for (char32_t & c : t)
        if (c >= 128) {
            const int d = decimal(c);
            if (d >= 0) c = U'0' + char32_t(d);
        }
    return t;
}

// ----------------------------------------------------------------- str -----
ustr head_of(const ustr & s, size_t n) {
    return s.substr(0, n);
}
ustr tail_of(const ustr & s, size_t n) {
    return s.size() > n ? s.substr(s.size() - n) : s;
}
bool blank(const ustr & s) {
    return std::all_of(s.begin(), s.end(), [](char32_t c) { return isspace(c); });
}
std::vector<ustr> nonblank_lines(const ustr & s) {
    std::vector<ustr> lines = pyre::splitlines(s);
    lines.erase(std::remove_if(lines.begin(), lines.end(), blank), lines.end());
    return lines;
}
ustr join(const std::vector<ustr> & v, size_t from, size_t to, const char32_t * sep) {
    ustr out;
    for (size_t i = from; i < std::min(to, v.size()); ++i) {
        if (i > from) out += sep;
        out += v[i];
    }
    return out;
}
ustr without_space(const ustr & s) {
    ustr out;
    for (char32_t c : s)
        if (!isspace(c)) out.push_back(c);
    return out;
}
// re.sub(r"\s+", " ", s).strip()
ustr collapse(const ustr & s) {
    ustr out;
    for (char32_t c : s) {
        if (!isspace(c))
            out.push_back(c);
        else if (!out.empty() && out.back() != ' ')
            out.push_back(' ');
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}
// re.sub(r"[0-9]+", "0", s)
ustr mask_ascii_digits(const ustr & s) {
    ustr out;
    bool run = false;
    for (char32_t c : s) {
        const bool d = c >= '0' && c <= '9';
        if (!d)
            out.push_back(c);
        else if (!run)
            out.push_back(U'0');
        run = d;
    }
    return out;
}
ustr mask_digits(const ustr & s) {
    return mask_ascii_digits(norm(s));
}
// re.findall(r"\d{1,4}", s) as integers
std::vector<int> ints(const ustr & s) {
    std::vector<int> out;
    int n = 0, value = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        const int d = i < s.size() ? decimal(s[i]) : -1;
        if (n && (d < 0 || n == 4)) {
            out.push_back(value);
            n = value = 0;
        }
        if (d >= 0) {
            value = value * 10 + d;
            ++n;
        }
    }
    return out;
}
int small_int(const ustr & digits) {
    int v = 0;
    for (char32_t c : digits) v = v * 10 + decimal(c);
    return v;
}
// Decimal digit string without leading zeros, for exact comparisons.
std::string big_int(const ustr & digits) {
    std::string s;
    for (char32_t c : digits)
        if (!(s.empty() && decimal(c) == 0)) s.push_back(char('0' + decimal(c)));
    return s.empty() ? "0" : s;
}
std::string plus_one(std::string s) {
    for (size_t i = s.size(); i-- > 0;) {
        if (s[i] != '9') {
            ++s[i];
            return s;
        }
        s[i] = '0';
    }
    return "1" + s;
}

// Compiled once. sre's IGNORECASE also matches U+0131 for "i" and U+017F for
// "s"; folding both in the haystack keeps offsets and word boundaries.
struct ci_regex {
    pyre::regex re;
    explicit ci_regex(const char * pattern) : re(pattern, pyre::IGNORECASE) {}
    static ustr fold(const ustr & s) {
        ustr f = s;
        for (char32_t & c : f) c = c == 0x131 ? U'i' : c == 0x17F ? U's' : c;
        return f;
    }
    template <typename F> void each(const ustr & s, F && f) const { re.for_each(fold(s), f); }
    bool search(const ustr & s) const { return re.search(fold(s)); }
    int count(const ustr & s) const {
        int n = 0;
        each(s, [&](const pyre::match &) { ++n; });
        return n;
    }
};

// ------------------------------------------------- sorted-vector sets ----
template <typename T> void make_set(std::vector<T> & v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}
template <typename T> size_t common(const std::vector<T> & a, const std::vector<T> & b) {
    size_t n = 0;
    for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
        if (a[i] < b[j])
            ++i;
        else if (b[j] < a[i])
            ++j;
        else
            ++n, ++i, ++j;
    }
    return n;
}
using gram_set = std::vector<uint64_t>;
// Character trigrams after lowercasing and removing whitespace.
gram_set grams(const ustr & s) {
    const ustr t = without_space(pyre::lower(s));
    gram_set out;
    for (size_t i = 0; i + 3 <= t.size(); ++i)
        out.push_back((uint64_t(t[i]) << 42) | (uint64_t(t[i + 1]) << 21) | uint64_t(t[i + 2]));
    make_set(out);
    return out;
}
double jaccard(const gram_set & a, const gram_set & b) {
    if (a.empty() || b.empty()) return 0.0;
    const double n = double(common(a, b));
    return n / (double(a.size()) + double(b.size()) - n);
}

// ------------------------------------------------- numpy reductions -------
template <typename T> T pairwise(const T * a, size_t n) {
    if (n < 8) {
        T r = 0;
        for (size_t i = 0; i < n; ++i) r = r + a[i];
        return r;
    }
    if (n <= 128) {
        T r[8];
        std::copy_n(a, 8, r);
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (size_t j = 0; j < 8; ++j) r[j] = r[j] + a[i + j];
        T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res = res + a[i];
        return res;
    }
    size_t half = n / 2;
    half -= half % 8;
    return pairwise(a, half) + pairwise(a + half, n - half);
}
template <typename T> T mean(const T * a, size_t n) {
    return pairwise(a, n) / T(n);
}
double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size(), k = n / 2;
    return n % 2 ? v[k] : (v[k - 1] + v[k]) / 2;
}
double quantile(std::vector<double> v, double q) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.empty()) return nan;
    std::sort(v.begin(), v.end());
    const double at = double(v.size() - 1) * q, low = std::floor(at), g = at - low;
    const double x = v[size_t(low)], y = v[std::min(size_t(low) + 1, v.size() - 1)], d = y - x;
    return g >= 0.5 ? y - d * (1 - g) : x + d * g;
}

// ----------------------------------------------------------------- image ---
constexpr int S = page_size;

// Pillow ImagingResample, 8-bit, BILINEAR, whole image: s x s to 224 x 224.
std::vector<uint8_t> resize_square(const std::vector<uint8_t> & src, int s) {
    if (s == S) return src;
    static constexpr int bits = 22; // static: MSVC does not let the lambda below read an automatic one
    const double scale = double(s) / S, filter = std::max(1.0, scale), inv = 1.0 / filter;
    std::vector<int> begin(S);
    std::vector<std::vector<int32_t>> k(S);
    for (int i = 0; i < S; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, int(center - filter + 0.5)), hi = std::min(s, int(center + filter + 0.5));
        std::vector<double> w;
        double sum = 0;
        for (int x = lo; x < hi; ++x) {
            const double t = std::fabs((x - center + 0.5) * inv);
            w.push_back(t < 1 ? 1 - t : 0);
            sum += w.back();
        }
        begin[i] = lo;
        for (double v : w) k[i].push_back(int32_t(0.5 + (sum != 0 ? v / sum : v) * double(1 << bits)));
    }
    auto clip = [](int64_t v) { return uint8_t(std::clamp<int64_t>(v >> bits, 0, 255)); };
    std::vector<uint8_t> mid(size_t(s) * S), out(square_bytes);
    for (int y = 0; y < s; ++y)
        for (int x = 0; x < S; ++x) {
            const uint8_t * row = src.data() + size_t(y) * s + begin[x];
            int64_t acc = int64_t(1) << (bits - 1);
            for (size_t j = 0; j < k[x].size(); ++j) acc += int64_t(row[j]) * k[x][j];
            mid[size_t(y) * S + x] = clip(acc);
        }
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            int64_t acc = int64_t(1) << (bits - 1);
            for (size_t j = 0; j < k[y].size(); ++j) acc += int64_t(mid[size_t(begin[y] + int(j)) * S + x]) * k[y][j];
            out[size_t(y) * S + x] = clip(acc);
        }
    return out;
}
uint8_t luma(int r, int g, int b) { // Pillow convert("L")
    return uint8_t((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16);
}
double rint_even(double x) {
    return double(py_str::round_half_even(x));
}
// _image.paper_white: stretch grey paper (most common level from 128 up) to white.
void paper_white(std::vector<uint8_t> & g) {
    std::array<size_t, 256> hist{};
    for (uint8_t v : g) ++hist[v];
    int paper = 128;
    for (int v = 129; v < 256; ++v)
        if (hist[size_t(v)] > hist[size_t(paper)]) paper = v;
    if (paper >= 240) return;
    std::array<uint8_t, 256> lut{};
    for (int v = 0; v < 256; ++v) lut[size_t(v)] = uint8_t(std::min(255.0, rint_even(double(v * 255) / paper)));
    for (uint8_t & v : g) v = lut[v];
}
// _image.white_lut applied in place: the 99th percentile maps to 255.
void white_point(std::vector<uint8_t> & g) {
    std::array<size_t, 256> hist{};
    for (uint8_t v : g) ++hist[v];
    size_t c = 0;
    int w = 256;
    for (int i = 0; i < 256; ++i) {
        c += hist[size_t(i)];
        if (double(c) >= 0.99 * double(g.size())) {
            w = i;
            break;
        }
    }
    const double q = 255.0 / std::max(w, 1);
    for (uint8_t & v : g) v = uint8_t(std::clamp(double(v) * q, 0.0, 255.0));
}

std::vector<float> ink_of(const uint8_t * g, int rows) {
    std::vector<float> x(size_t(rows) * S);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 1.0f - float(g[i]) / 255.0f;
    return x;
}
std::vector<float> row_means(const std::vector<float> & ink) {
    std::vector<float> rows(S);
    for (int r = 0; r < S; ++r) rows[size_t(r)] = mean(ink.data() + size_t(r) * S, size_t(S));
    return rows;
}
constexpr int n_ink = 29;
std::vector<double> ink_profile(const std::vector<float> & x) {
    const std::vector<float> rows = row_means(x);
    std::vector<float> cols(x.begin(), x.begin() + S);
    for (int r = 1; r < S; ++r)
        for (int c = 0; c < S; ++c) cols[size_t(c)] += x[size_t(r) * S + size_t(c)];
    for (float & c : cols) c /= float(S);
    std::vector<double> out;
    for (int i = 0; i < 16; ++i) out.push_back(mean(rows.data() + i * 14, 14));
    for (int i = 0; i < 8; ++i) out.push_back(mean(cols.data() + i * 28, 28));
    const size_t top = size_t(S * .12), bottom = size_t(S * .88);
    out.push_back(mean(x.data(), x.size()));
    out.push_back(mean(x.data(), top * S));
    out.push_back(mean(x.data() + bottom * S, (S - bottom) * S));
    out.push_back(double(std::count_if(rows.begin(), rows.end(), [](float v) { return v > 0.02f; })) / S);
    out.push_back(double(std::count_if(x.begin(), x.end(), [](float v) { return v > 0.5f; })) / double(x.size()));
    return out;
}

// Top 32 rows pooled to 8 x 28 ink densities, centred.
using band_t = std::vector<float>;
band_t top_band(const std::vector<float> & x) {
    band_t v(8 * 28);
    for (int a = 0; a < 8; ++a)
        for (int c = 0; c < 28; ++c) {
            float s = 0;
            for (int b = 0; b < 4; ++b) s = s + pairwise(x.data() + size_t(a * 4 + b) * S + c * 8, 8);
            v[size_t(a * 28 + c)] = s / 32.0f;
        }
    const float m = mean(v.data(), v.size());
    for (float & f : v) f = f - m;
    return v;
}
// OpenBLAS Haswell sdot (4 accumulators of 8 lanes, fused multiply-add).
float sdot(const band_t & x, const band_t & y) {
    float acc[4][8] = {};
    for (size_t i = 0; i + 32 <= x.size(); i += 32)
        for (size_t k = 0; k < 4; ++k)
            for (size_t l = 0; l < 8; ++l) acc[k][l] = std::fma(x[i + k * 8 + l], y[i + k * 8 + l], acc[k][l]);
    float lane[4];
    for (size_t j = 0; j < 4; ++j) {
        float h[4];
        for (size_t k = 0; k < 4; ++k) h[k] = acc[k][j] + acc[k][j + 4];
        lane[j] = (h[0] + h[1]) + (h[2] + h[3]);
    }
    return (lane[0] + lane[1]) + (lane[2] + lane[3]); // 224 is a multiple of 32: no tail
}
double cosine(const band_t & a, const band_t & b) {
    if (a.empty() || b.empty()) return -1.0;
    const float d = std::sqrt(sdot(a, a)) * std::sqrt(sdot(b, b));
    return double(d) > 1e-9 ? double(sdot(a, b) / d) : 0.0;
}

// ----------------------------------------------------- per-page text ------
constexpr size_t edge_chars = 160;
struct counter_set {
    std::vector<std::pair<int, int>> pairs; // (page, total)
    std::vector<int> edge;
};
using int_pairs = std::vector<std::pair<int, int>>;

int_pairs counter_matches(const ustr & zone) {
    static const ci_regex plain(
        "(\\d{1,4})\\s*(?:/|\\||of|van|von|sur|de|di|da|z|из|из|के|จาก|trên|dari|من|中|之|から|の)\\s*(\\d{1,4})");
    static const pyre::regex cjk("第\\s*(\\d{1,4})\\s*[页頁][^\\d]{0,6}?共\\s*(\\d{1,4})\\s*[页頁]|"
                                 "(\\d{1,4})\\s*[页頁]\\s*/\\s*共?\\s*(\\d{1,4})");
    int_pairs out;
    plain.each(zone, [&](const pyre::match & m) { out.push_back({ small_int(m.str(1)), small_int(m.str(2)) }); });
    cjk.for_each(zone, [&](const pyre::match & m) {
        const int g = m.has(1) ? 1 : 3;
        out.push_back({ small_int(m.str(g)), small_int(m.str(g + 1)) });
    });
    return out;
}
counter_set counters(const ustr & normalized) {
    static const ci_regex worded("\\b(?:pagina|page|seite|página|pagina|strona)\\s+(\\d{1,4})\\s+"
                                 "(?:van|of|von|de|di|z|/)\\s+(\\d{1,4})");
    const ustr s = pyre::strip(normalized), h = head_of(s, edge_chars), t = tail_of(s, edge_chars);
    const ustr zone = h + U" " + t;
    counter_set out;
    out.pairs = counter_matches(zone);
    worded.each(zone,
                [&](const pyre::match & m) { out.pairs.push_back({ small_int(m.str(1)), small_int(m.str(2)) }); });
    out.pairs.erase(std::remove_if(out.pairs.begin(), out.pairs.end(),
                                   [](const std::pair<int, int> & p) { return !(0 < p.first && p.first <= p.second); }),
                    out.pairs.end());
    make_set(out.pairs);
    for (const ustr & part : { h, t })
        for (int v : ints(part))
            if (0 < v && v < 1000) out.edge.push_back(v);
    make_set(out.edge);
    return out;
}

void probe_stats(const ustr & t, std::vector<double> & out, std::vector<ustr> & words) {
    const ustr low = pyre::lower(t);
    size_t n_words = 0;
    for (size_t i = 0; i < low.size();) {
        size_t j = i;
        while (j < low.size() && isword(low[j])) ++j;
        if (j > i) {
            words.push_back(low.substr(i, j - i));
            ++n_words;
        }
        i = std::max(j, i + 1);
    }
    make_set(words);
    const ustr stripped = pyre::strip(t);
    const std::vector<ustr> lines = pyre::splitlines(stripped);
    for (size_t v :
         { t.size(), lines.size(), n_words, words.size(), stripped.size(),
           lines.empty() ? size_t(0) : lines.front().size(), lines.empty() ? size_t(0) : lines.back().size() })
        out.push_back(double(v));
    for (const ustr & s : { t, head_of(t, 120), tail_of(t, 120) }) {
        int upper = 0, digit = 0, space = 0, punct = 0, at = 0, colon = 0, one = 0, small = 0;
        size_t run = 0, digits = 0;
        for (size_t i = 0; i <= s.size(); ++i) {
            const char32_t c = i < s.size() ? s[i] : U' ';
            if (isword(c)) {
                ++run;
                digits += decimal(c) >= 0;
            } else { // \b1\b and \b\d{1,2}\b
                one += run == 1 && s[i - 1] == '1';
                small += (run == 1 || run == 2) && digits == run;
                run = digits = 0;
            }
            if (i == s.size()) break;
            upper += c >= 'A' && c <= 'Z';
            digit += decimal(c) >= 0;
            space += isspace(c);
            punct += !isword(c) && !isspace(c);
            at += c == '@';
            colon += c == ':';
        }
        for (int v : { upper, digit, space, punct, at, colon, one, small }) out.push_back(v);
    }
}

struct char_counts {
    size_t space = 0, digit = 0, letter = 0, punct = 0;
    std::array<size_t, 7> scripts{};
    explicit char_counts(const ustr & s) {
        for (char32_t c : s) {
            const bool sp = isspace(c);
            space += sp;
            digit += isdigit(c);
            punct += !sp && !isalnum(c);
            if (isalpha(c)) {
                ++letter;
                ++scripts[size_t(script(c))];
            }
        }
    }
};
double total_length(const std::vector<ustr> & v) {
    size_t n = 0;
    for (const ustr & s : v) n += s.size();
    return double(n);
}

void script_stats(const ustr & normalized, std::vector<double> & out, std::array<gram_set, 3> & sets) {
    const ustr s = pyre::strip(normalized);
    const std::vector<ustr> lines = nonblank_lines(s);
    const double n = double(std::max<size_t>(s.size(), 1));
    const char_counts c(s);
    const double letters = double(std::max<size_t>(c.letter, 1));
    const ustr h = head_of(s, edge_chars), t = tail_of(s, edge_chars);
    const std::vector<int> hi = ints(h), ti = ints(t);
    int cur = -1, total = -1, small = -1;
    for (const auto & p : counter_matches(h + U" " + t))
        if (p.first <= p.second) {
            cur = cur < 0 ? p.first : std::min(cur, p.first);
            total = std::max(total, p.second);
        }
    for (const auto * v : { &hi, &ti })
        for (int x : *v)
            if (0 < x && x < 1000) small = small < 0 ? x : std::min(small, x);
    ustr distinct = s;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    const auto add = [&](double v) { out.push_back(v); };
    add(double(s.size()));
    add(double(lines.size()));
    add(double(c.space) / n);
    add(double(c.digit) / n);
    add(double(c.letter) / n);
    add(double(c.punct) / n);
    for (size_t v : c.scripts) add(double(v) / letters);
    add(total_length(lines) / double(std::max<size_t>(lines.size(), 1)));
    add(lines.empty() ? 0 : double(lines.front().size()));
    add(lines.empty() ? 0 : double(lines.back().size()));
    add(double(distinct.size()) / n);
    add(cur);
    add(total);
    add(cur == 1);
    add(cur > 1);
    add(cur == total && cur > 0);
    add(small);
    add(small == 1);
    add(double(hi.size()));
    add(double(ti.size()));
    add(s.size() < 30);
    sets = { grams(s), grams(h), grams(t) };
}

void cue_stats(const ustr & t, std::vector<double> & out) {
    // "$" carries re.M upstream: the end of the text or just before "\n".
    static const std::vector<ci_regex> cues = [] {
        std::vector<ci_regex> v;
        for (const char * p : { "\\bpagina\\s+(\\d+)\\s+(van|/)\\s+(\\d+)",
                                "\\bpage\\s+(\\d+)\\s+of\\s+(\\d+)",
                                "\\b(\\d+)\\s*/\\s*(\\d+)\\s*(?=\\n|\\Z)",
                                "\\bgeachte\\b",
                                "\\bdear\\b",
                                "retouradres",
                                "\\bonderwerp\\b",
                                "\\bkenmerk\\b",
                                "\\bdatum\\b",
                                "\\bons kenmerk\\b",
                                "\\buw kenmerk\\b",
                                "\\bbesluit\\b",
                                "\\bbijlage\\b",
                                "met vriendelijke groet",
                                "hoogachtend",
                                "\\bsincerely\\b",
                                "\\bpostbus\\b",
                                "\\bbezoekadres\\b",
                                "\\btelefoon\\b",
                                "\\bform\\s+\\d{3,4}\\b" })
            v.emplace_back(p);
        return v;
    }();
    static const ci_regex page("\\b(?:pagina|page)\\s+(\\d+)\\s+(?:van|of|/)\\s+(\\d+)");
    const ustr h = head_of(t, 400), e = tail_of(t, 300);
    for (const ci_regex & c : cues) {
        out.push_back(c.count(h));
        out.push_back(c.count(e));
    }
    double cur = -1, total = -1;
    const ustr folded = ci_regex::fold(t); // the match refers to it
    pyre::match m;
    if (page.re.search(folded, 0, m)) {
        // int() is exact and unbounded; strtod rounds the digits the same way.
        cur = std::strtod(big_int(m.str(1)).c_str(), nullptr);
        total = std::strtod(big_int(m.str(2)).c_str(), nullptr);
    }
    out.push_back(cur);
    out.push_back(total);
    out.push_back(cur == 1);
    out.push_back(cur > 1);
}

std::vector<double> ocr_quality(const ustr & compat) {
    const ustr s = pyre::strip(compat);
    const double n = double(std::max<size_t>(s.size(), 1));
    const std::vector<ustr> tokens = pyre::split_ws(s), lines = nonblank_lines(s);
    const double nt = double(std::max<size_t>(tokens.size(), 1));
    const char_counts c(s);
    size_t mixed = 0, single = 0, repeated = 0, bad = 0;
    for (const ustr & w : tokens) {
        unsigned kinds = 0, scripts = 0;
        for (char32_t ch : w) {
            const bool a = isalpha(ch);
            kinds |= a ? 1u : isdigit(ch) ? 2u : 4u;
            if (a) scripts |= 1u << script(ch);
        }
        mixed += (w.size() >= 3 && kinds == 7) || (scripts & (scripts - 1)) != 0;
        single += w.size() == 1;
    }
    for (size_t i = 0; i < s.size();) { // (.)\1{3,}
        size_t j = i;
        while (j < s.size() && s[j] == s[i]) ++j;
        if (j - i >= 4 && s[i] != '\n') repeated += j - i;
        i = j;
    }
    for (char32_t ch : s)
        bad += ch == 0xFFFD || (ch != '\n' && ch != '\t' && ch != '\r' && in_table(uni::unassigned_ranges, ch));
    return { double(s.empty()),
             std::log1p(double(s.size())),
             double(c.letter) / n,
             double(c.digit) / n,
             double(c.punct) / n,
             double(char_counts(compat).space) / double(std::max<size_t>(compat.size(), 1)),
             double(*std::max_element(c.scripts.begin(), c.scripts.end())) / double(std::max<size_t>(c.letter, 1)),
             double(mixed) / nt,
             double(single) / nt,
             double(bad) / n,
             total_length(tokens) / nt,
             double(repeated) / n,
             std::log1p(double(lines.size())),
             total_length(lines) / double(std::max<size_t>(lines.size(), 1)) };
}

// _pile.form_features inputs
struct form_ids {
    std::vector<ustr> form, schedule, omb, revision, year;
    bool page_one = false, page_any = false;
};
form_ids read_form_ids(const ustr & text) {
    static const ci_regex form("\\bform\\s+(?:no\\.?\\s*)?([0-9]{1,5}[0-9a-z\\-]*)\\b");
    static const ci_regex schedule("\\bschedule\\s+([a-z0-9]{1,3}(?:-[a-z0-9]{1,3})?)\\b");
    static const ci_regex omb("\\bomb\\s+no\\.?\\s*([0-9]{4}\\s*-\\s*[0-9]{4})");
    static const ci_regex revision("\\brev\\.?\\s*\\(?\\s*([0-9]{1,2}\\s*[-/]\\s*[0-9]{2,4})");
    static const pyre::regex year("(?<![0-9])((?:19|20)[0-9]{2})(?![0-9])");
    static const ci_regex one("\\b(?:page|pag(?:e|ina)?|seite|strona|p\\.)\\s*1\\b(?!\\s*[0-9])");
    static const ci_regex any("\\b(?:page|pag(?:e|ina)?|seite|strona|p\\.)\\s*[0-9]{1,4}\\b");
    std::vector<ustr> lines;
    for (const ustr & x : nonblank_lines(text)) lines.push_back(pyre::strip(x));
    const ustr h = join(lines, 0, 6, U"\n"),
               t = join(lines, lines.size() > 6 ? lines.size() - 6 : 0, lines.size(), U"\n");
    const ustr zone = h + U"\n" + t;
    const auto collect = [&](const ci_regex & re) {
        std::vector<ustr> out;
        re.each(zone, [&](const pyre::match & m) { // slice the unfolded text
            out.push_back(pyre::lower(without_space(zone.substr(size_t(m.start(1)), size_t(m.end(1) - m.start(1))))));
        });
        make_set(out);
        return out;
    };
    form_ids ids;
    ids.form = collect(form);
    ids.schedule = collect(schedule);
    ids.omb = collect(omb);
    ids.revision = collect(revision);
    year.for_each(h, [&](const pyre::match & m) { ids.year.push_back(m.str(1)); });
    make_set(ids.year);
    ids.page_one = one.search(zone);
    ids.page_any = any.search(zone);
    return ids;
}

// ---------------------------------------------------- template features ---
struct number_group {
    ustr shape;
    std::vector<std::string> values;
};
using field_map = std::map<std::pair<char, std::pair<ustr, int>>, number_group>;
void read_fields(char zone, const std::vector<ustr> & lines, size_t from, size_t to, field_map & out) {
    static const pyre::regex group("[0-9]+(?:\\s?[./-]\\s?[0-9]+)*"), digits("[0-9]+");
    ustr text;
    bool first = true;
    for (size_t i = from; i < std::min(to, lines.size()); ++i) {
        if (lines[i].size() > 100) continue;
        if (!first) text += U' ';
        first = false;
        text += norm(lines[i]);
    }
    std::map<ustr, int> seen;
    group.for_each(text, [&](const pyre::match & m) {
        const ustr g = without_space(m.str());
        number_group v;
        v.shape = mask_ascii_digits(g);
        digits.for_each(g, [&](const pyre::match & d) { v.values.push_back(big_int(d.str())); });
        const int k = seen[v.shape]++;
        out[{ zone, { v.shape, k } }] = v;
    });
}
bool is_date(const ustr & s) { // ^0[./-]0[./-]0[.,;:]?$
    const auto sep = [](char32_t c) { return c == '.' || c == '/' || c == '-'; };
    return s.size() == 5 && s[0] == '0' && sep(s[1]) && s[2] == '0' && sep(s[3]) && s[4] == '0';
}
std::array<double, 7> header_diff(const field_map & a, const field_map & b) {
    size_t aligned = 0, diffs = 0, plus = 0;
    bool date = false, reset = false, other = false;
    for (const auto & kv : a) {
        const auto it = b.find(kv.first);
        if (it == b.end() || it->second.values.size() != kv.second.values.size()) continue;
        ++aligned;
        const bool dated = is_date(kv.second.shape);
        for (size_t i = 0; i < kv.second.values.size(); ++i) {
            const std::string &x = kv.second.values[i], &y = it->second.values[i];
            if (x == y) continue;
            const bool next = y == plus_one(x), to_one = y == "1" && x != "0"; // x != y, so x > 1
            ++diffs;
            plus += next;
            date |= dated;
            reset |= to_one && !dated;
            other |= !dated && !next && !to_one;
        }
    }
    if (!aligned) return { 0, 0, -1, -1, -1, -1, -1 };
    return { 1,
             std::log1p(double(aligned)),
             double(diffs == 0),
             double(diffs == 1 && plus == 1),
             double(date),
             double(other),
             double(reset) };
}

struct page_info {
    // hand features
    std::vector<double> stats, quality, ink;
    std::vector<ustr> words;
    std::array<gram_set, 3> gram_sets; // page, head, tail
    counter_set count;
    form_ids forms;
    // template features
    std::vector<ustr> lines;
    std::vector<std::vector<ustr>> keys; // sorted masked tokens per line
    gram_set head, body;
    ustr first;
    band_t band;
    field_map fields;
    std::array<double, 4> cues{};
    std::array<double, 7> shape{};
    double row_ratio = -1, band_ink = -1;
    ustr normalized;
};

page_info read_page(const std::string & text, const uint8_t * square) {
    page_info p;
    ustr t = pyre::from_utf8(text);
    for (char32_t & c : t)
        if (c >= 0xDC80 && c <= 0xDCFF) c = 0xFFFD; // invalid UTF-8 byte
    const ustr compat = nfkc(t);
    p.normalized = norm(t);
    probe_stats(t, p.stats, p.words);
    script_stats(p.normalized, p.stats, p.gram_sets);
    cue_stats(t, p.stats);
    p.quality = ocr_quality(compat);
    p.count = counters(p.normalized);
    p.forms = read_form_ids(t);
    for (const ustr & line : nonblank_lines(p.normalized)) {
        p.lines.push_back(collapse(line));
        p.keys.push_back(pyre::split_ws(pyre::lower(mask_digits(p.lines.back()))));
        std::sort(p.keys.back().begin(), p.keys.back().end());
    }
    if (!square) {
        p.ink.assign(n_ink, 0.0);
        return p;
    }
    const std::vector<float> ink = ink_of(square, S);
    p.ink = ink_profile(ink);
    p.band = top_band(ink);
    p.band_ink = mean(ink.data(), size_t(32) * S);
    std::vector<double> bands; // heights of the runs of inked rows
    double run = 0;
    for (float r : row_means(ink)) {
        if (r > 0.02f) {
            ++run;
        } else if (run) {
            bands.push_back(run);
            run = 0;
        }
    }
    if (run) bands.push_back(run);
    if (!bands.empty()) {
        const double tallest =
            *std::max_element(bands.begin(), bands.begin() + long(std::min<size_t>(3, bands.size())));
        p.row_ratio = tallest / std::max(median_of(bands), 1.0);
    }
    return p;
}

// Second pass: strip the lines most of the pile repeats, then read the rest.
void finish_templates(std::vector<page_info> & pages) {
    static const ci_regex page_one(
        "(?:\\b(?:page|seite|pagina|página|strona|blatt|feuille|folha|foglio|hoja)\\s*1\\b(?!\\s*[0-9]))"
        "|第\\s*1\\s*[页頁]|หน้า\\s*1\\b(?!\\s*[0-9])|1\\s*페이지");
    std::map<std::vector<ustr>, size_t> seen;
    for (const page_info & p : pages) {
        const std::set<std::vector<ustr>> unique(p.keys.begin(), p.keys.end());
        for (const auto & k : unique) ++seen[k];
    }
    const size_t need = std::max<size_t>(2, (pages.size() + 1) / 2);
    for (page_info & p : pages) {
        std::vector<ustr> kept, masked;
        for (size_t i = 0; i < p.lines.size(); ++i)
            if (p.keys[i].empty() || seen[p.keys[i]] < need) {
                kept.push_back(p.lines[i]);
                masked.push_back(mask_digits(p.lines[i]));
            }
        p.head = grams(join(masked, 0, 3, U" "));
        p.body = grams(head_of(join(masked, 3, masked.size(), U" "), 2000));
        if (!masked.empty()) p.first = pyre::lower(masked[0]);
        read_fields('h', p.lines, 0, 3, p.fields);
        read_fields('f', p.lines, std::max<size_t>(3, p.lines.size() < 3 ? 3 : p.lines.size() - 3), p.lines.size(),
                    p.fields);
        for (const auto & c : p.count.pairs) {
            if (c.first == 1) p.cues[0] = 1;
            if (c.first > 1) p.cues[1] = 1;
            if (c.first == c.second && c.second > 1) p.cues[3] = 1;
        }
        p.cues[2] = page_one.search(head_of(p.normalized, edge_chars) + U" " + tail_of(p.normalized, edge_chars));
        double upper = 0, cased = 0, letters = 0;
        for (size_t i = 0; i < std::min<size_t>(3, kept.size()); ++i)
            for (char32_t c : kept[i])
                if (isalpha(c)) {
                    ++letters;
                    if (iscased(c)) {
                        ++cased;
                        upper += isupper(c);
                    }
                }
        std::vector<double> lengths;
        for (const ustr & k : kept) lengths.push_back(double(k.size()));
        const double med = lengths.empty() ? 0 : median_of(lengths);
        const size_t top = std::min<size_t>(3, lengths.size());
        const double top_mean =
            top ? std::accumulate(lengths.begin(), lengths.begin() + long(top), 0.0) / double(top) : 0;
        p.shape = { cased ? upper / cased : -1.0,
                    letters ? cased / letters : -1.0,
                    lengths.empty() ? 0.0 : std::log1p(lengths[0]),
                    med ? top_mean / med : -1.0,
                    p.row_ratio,
                    p.band_ink,
                    p.lines.empty() ? 0.0 : 1.0 - double(kept.size()) / double(p.lines.size()) };
    }
}

// ------------------------------------------------------------- features ---
constexpr size_t n_base = 369;
constexpr size_t n_overlap = 12;
constexpr size_t col_prev_ink = 277, col_cur_ink = 306, col_template = 335;
// Template columns that need the page image.
constexpr size_t image_templates[] = { 4, 7, 8, 13, 31, 32 };

std::vector<double> pair_features(const page_info & a, const page_info & b) {
    std::vector<double> out;
    const auto overlap = [&](size_t n, size_t na, size_t nb) {
        out.push_back(double(n));
        out.push_back(double(n) / double(std::max<size_t>(1, na + nb - n)));
        out.push_back(double(n) / double(std::max<size_t>(1, std::min(na, nb))));
    };
    overlap(common(a.words, b.words), a.words.size(), b.words.size());
    for (size_t i = 0; i < 3; ++i)
        overlap(common(a.gram_sets[i], b.gram_sets[i]), a.gram_sets[i].size(), b.gram_sets[i].size());
    const auto &pa = a.count.pairs, &pb = b.count.pairs;
    bool continues = false, same_total = false, next_edge = false;
    for (const auto & x : pa)
        for (const auto & y : pb) {
            same_total |= y.second == x.second;
            continues |= y.second == x.second && y.first == x.first + 1;
        }
    for (int x : a.count.edge) next_edge |= std::binary_search(b.count.edge.begin(), b.count.edge.end(), x + 1);
    const auto any = [](const int_pairs & v, auto && test) { return double(std::any_of(v.begin(), v.end(), test)); };
    out.push_back(!pa.empty());
    out.push_back(!pb.empty());
    out.push_back(continues);
    out.push_back(any(pb, [](const auto & y) { return y.first == 1; }));
    out.push_back(any(pa, [](const auto & x) { return x.first == x.second; }));
    out.push_back(!pa.empty() && !pb.empty() && !same_total);
    out.push_back(any(pb, [](const auto & y) { return y.first > 1; }));
    out.push_back(next_edge);
    out.push_back(std::binary_search(b.count.edge.begin(), b.count.edge.end(), 1));
    return out;
}

std::vector<double> template_join(const std::vector<page_info> & pages, size_t i) {
    const page_info &c = pages[i], &p = pages[i - 1], &p0 = pages[0];
    const auto head = [](const page_info & a, const page_info & b) { return jaccard(a.head, b.head); };
    const auto band = [](const page_info & a, const page_info & b) { return cosine(a.band, b.band); };
    const auto equal = [](const page_info & a, const page_info & b) {
        return double(!a.first.empty() && a.first == b.first);
    };
    const auto lagged = [&](size_t at, size_t from, size_t to, auto && sim) {
        std::pair<double, double> best(-1.0, 0.0);
        for (size_t k = from; k <= to && k <= at; ++k) {
            const double s = sim(pages[at], pages[at - k]);
            if (s > best.first) best = { s, double(k) };
        }
        if (!(best.first > 0)) best.second = 0;
        return best;
    };
    const double h1 = head(c, p), b1 = jaccard(c.body, p.body), h0 = head(c, p0);
    const auto hk = lagged(i, 2, 6, head), prev = lagged(i - 1, 1, 5, head);
    const auto tk = c.band.empty() ? std::pair<double, double>(-1.0, 0.0) : lagged(i, 2, 6, band);
    std::vector<double> out = { h1,         b1,          h1 - b1,  equal(c, p), band(c, p),
                                hk.first,   hk.second,   tk.first, tk.second,   hk.first >= 0 ? hk.first - h1 : -1.0,
                                prev.first, prev.second, h0,       band(c, p0), equal(c, p0),
                                h0 - h1 };
    const auto diff = header_diff(p.fields, c.fields);
    out.insert(out.end(), diff.begin(), diff.end());
    out.insert(out.end(), { c.cues[0], c.cues[1], c.cues[2], p.cues[3] });
    out.insert(out.end(), c.shape.begin(), c.shape.end());
    return out;
}

std::array<float, 10> form_features(const form_ids & a, const form_ids & b) {
    const auto same = [](const std::vector<ustr> & x, const std::vector<ustr> & y) { return float(common(x, y) > 0); };
    const auto changed = [](const std::vector<ustr> & x, const std::vector<ustr> & y) {
        return float(!x.empty() && !y.empty() && common(x, y) == 0);
    };
    return { float(!a.form.empty()),
             float(!b.form.empty()),
             same(a.form, b.form),
             changed(a.form, b.form),
             same(a.schedule, b.schedule),
             changed(a.schedule, b.schedule),
             changed(a.omb, b.omb),
             std::max(changed(a.revision, b.revision), changed(a.year, b.year)),
             float(b.page_one),
             float(!b.page_any) };
}

// _pile.pile_context: 22 columns read back from the pile's own rows.
void pile_context(std::vector<float> & x, size_t m) {
    const auto at = [&](size_t r, size_t c) { return double(x[r * n_features + c]); };
    const auto column = [&](size_t c) {
        std::vector<double> v(m);
        for (size_t r = 0; r < m; ++r) v[r] = at(r, c);
        return v;
    };
    const auto per_page = [&](size_t prev, size_t cur) {
        std::vector<double> v = column(cur);
        v.insert(v.begin(), at(0, prev));
        return v;
    };
    const auto share = [](const std::vector<double> & v, auto && test) {
        return double(std::count_if(v.begin(), v.end(), test)) / double(v.size());
    };
    const auto set = [](double v) { return v > 0.5; };
    const std::vector<double> gj = column(236);
    const double med = quantile(gj, 0.5);
    std::vector<size_t> order(m);
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return gj[a] < gj[b]; });
    std::vector<double> rank(m), lay(m), finite;
    for (size_t k = 0; k < m; ++k) rank[order[k]] = double(k) / double(std::max<size_t>(m - 1, 1));
    for (size_t r = 0; r < m; ++r) {
        double d[16];
        for (size_t k = 0; k < 16; ++k) d[k] = std::fabs(at(r, col_prev_ink + k) - at(r, col_cur_ink + k));
        lay[r] = mean(d, 16);
        if (std::isfinite(lay[r])) finite.push_back(lay[r]);
    }
    double lay_med = std::numeric_limits<double>::quiet_NaN(), lay_mean = lay_med, lay_std = lay_med;
    if (!finite.empty()) {
        lay_med = median_of(finite);
        lay_mean = mean(finite.data(), finite.size());
        std::vector<double> sq;
        for (double v : finite) sq.push_back((v - lay_mean) * (v - lay_mean));
        lay_std = std::sqrt(mean(sq.data(), sq.size()));
    }
    std::vector<double> has_form(m);
    for (size_t r = 0; r < m; ++r) has_form[r] = std::max(at(r, 369), at(r, 370));
    const double pile[22] = { std::log1p(double(m + 1)),
                              mean(gj.data(), m),
                              quantile(gj, 0.1),
                              med,
                              quantile(gj, 0.9),
                              share(gj, [](double v) { return v < 0.05; }),
                              0,
                              0,
                              quantile(column(233), 0.5),
                              quantile(column(239), 0.5),
                              share(per_page(244, 245), set),
                              share(column(246), set),
                              share(column(247), set),
                              share(per_page(204, 218), set),
                              share(per_page(0, 102), [](double v) { return v < 20; }),
                              lay_mean,
                              lay_std,
                              0,
                              quantile(column(335), 0.5),
                              quantile(column(347), 0.5),
                              share(has_form, set),
                              share(column(372), set) };
    for (size_t r = 0; r < m; ++r) {
        float * out = x.data() + r * n_features + 379;
        for (size_t k = 0; k < 22; ++k) out[k] = float(pile[k]);
        out[6] = float(gj[r] - med);
        out[7] = float(rank[r]);
        out[17] = float(lay[r] - lay_med);
    }
}

// ---------------------------------------------------------------- model ---
[[noreturn]] void fail(const std::string & path, const std::string & what) {
    throw std::runtime_error(path + ": " + what);
}
// Every walk must stay in its tree and end: children come after their parent.
void validate(const model & m, const std::string & path) {
    const size_t n = m.feature.size();
    if (m.roots.empty() || !n || m.threshold.size() != n || m.missing_left.size() != n || m.left.size() != n ||
        m.right.size() != n || m.value.size() != n)
        fail(path, "inconsistent tree arrays");
    if (!(m.cut >= 0 && m.cut <= 1) || !std::isfinite(m.baseline)) fail(path, "invalid baseline or decision cut");
    for (size_t t = 0; t < m.roots.size(); ++t) {
        const long begin = m.roots[t], end = t + 1 < m.roots.size() ? long(m.roots[t + 1]) : long(n);
        if (begin < 0 || end <= begin || end > long(n) || (t == 0 && begin != 0)) fail(path, "invalid tree offsets");
        for (long i = begin; i < end; ++i) {
            const size_t k = size_t(i);
            if (m.left[k] < 0) {
                if (m.right[k] >= 0 || !std::isfinite(m.value[k])) fail(path, "invalid leaf");
            } else if (m.left[k] <= i || m.right[k] <= i || m.left[k] >= end || m.right[k] >= end || m.feature[k] < 0 ||
                       m.feature[k] >= n_features || std::isnan(m.threshold[k])) {
                fail(path, "invalid tree node");
            }
        }
    }
}

model load_json(const std::string & text, const std::string & path) {
    using core_json_value::value;
    const value root = core_json_value::parser(text).parse();
    const auto need = [&](const value & o, const char * key) -> const value & {
        const value * v = o.get(key);
        if (!v) fail(path, std::string("missing ") + key);
        return *v;
    };
    if (need(root, "format").s != "pagecleave-trees-2") fail(path, "unsupported format");
    if (need(root, "n_features").number() != n_features) fail(path, "expected 401 features");
    if (const value * a = root.get("pile_adjustment"))
        if (a->kind != value::null_t) fail(path, "pile adjustment is not supported");
    model m;
    m.baseline = need(root, "baseline").number();
    m.cut = need(root, "decision_cut").number();
    for (const value & t : need(root, "trees").a) {
        const int32_t offset = int32_t(m.feature.size());
        m.roots.push_back(offset);
        const auto array = [&](const char * key) -> const std::vector<value> & { return need(t, key).a; };
        for (const value & v : array("feature")) m.feature.push_back(int32_t(v.number()));
        for (const value & v : array("threshold")) m.threshold.push_back(v.number());
        for (const value & v : array("missing_left")) m.missing_left.push_back(v.number() != 0);
        for (const value & v : array("left")) m.left.push_back(v.number() < 0 ? -1 : offset + int32_t(v.number()));
        for (const value & v : array("right")) m.right.push_back(v.number() < 0 ? -1 : offset + int32_t(v.number()));
        for (const value & v : array("value")) m.value.push_back(v.number());
        const size_t n = m.feature.size();
        if (m.threshold.size() != n || m.missing_left.size() != n || m.left.size() != n || m.right.size() != n ||
            m.value.size() != n)
            fail(path, "tree arrays differ in length");
    }
    return m;
}

model load_gguf(const std::string & path) {
    const std::unique_ptr<gguf_context, void (*)(gguf_context *)> g(core_gguf::open_metadata(path.c_str()),
                                                                    core_gguf::free_metadata);
    if (!g) fail(path, "cannot read GGUF");
    if (core_gguf::kv_str(g.get(), "general.architecture", "") != "pagecleave") fail(path, "not a PageCleave model");
    if (core_gguf::kv_str(g.get(), "pagecleave.format", "") != "pagecleave-trees-2") fail(path, "unsupported format");
    if (core_gguf::kv_u32(g.get(), "pagecleave.feature_count", 0) != uint32_t(n_features))
        fail(path, "expected 401 features");
    const auto key = [&](const char * name, gguf_type type) {
        const int64_t id = gguf_find_key(g.get(), name);
        if (id < 0 || gguf_get_kv_type(g.get(), id) != type) fail(path, std::string("missing or mistyped ") + name);
        return id;
    };
    const auto f64_array = [&](const char * name) {
        const int64_t id = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(g.get(), id) != GGUF_TYPE_FLOAT64) fail(path, std::string("mistyped ") + name);
        const auto * p = static_cast<const double *>(gguf_get_arr_data(g.get(), id));
        return std::vector<double>(p, p + gguf_get_arr_n(g.get(), id));
    };
    const auto i32_array = [&](const char * name) {
        const std::vector<int> v = core_gguf::kv_i32_array(g.get(), name);
        return std::vector<int32_t>(v.begin(), v.end());
    };
    model m;
    m.baseline = gguf_get_val_f64(g.get(), key("pagecleave.baseline", GGUF_TYPE_FLOAT64));
    m.cut = gguf_get_val_f64(g.get(), key("pagecleave.decision_cut", GGUF_TYPE_FLOAT64));
    m.roots = i32_array("pagecleave.tree.root");
    m.feature = i32_array("pagecleave.tree.feature");
    m.left = i32_array("pagecleave.tree.left");
    m.right = i32_array("pagecleave.tree.right");
    m.missing_left = core_gguf::kv_u8_array(g.get(), "pagecleave.tree.missing_left");
    m.threshold = f64_array("pagecleave.tree.threshold");
    m.value = f64_array("pagecleave.tree.value");
    return m;
}

} // namespace

model load(const std::string & path) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    if (!in) fail(path, "cannot open model");
    char magic[4] = {};
    in.read(magic, 4);
    model m;
    if (in.gcount() == 4 && std::memcmp(magic, "GGUF", 4) == 0) {
        m = load_gguf(path);
    } else {
        in.clear();
        in.seekg(0);
        std::ostringstream text;
        text << in.rdbuf();
        m = load_json(text.str(), path);
    }
    validate(m, path);
    return m;
}

bool prepare(const uint8_t * pixels, int width, int height, int channels, uint8_t * square) {
    if (!pixels || !square || width <= 0 || height <= 0 || width > 32768 || height > 32768 || channels < 1 ||
        channels > 4)
        return false;
    std::vector<uint8_t> grey(size_t(width) * size_t(height));
    for (size_t i = 0; i < grey.size(); ++i) {
        const uint8_t * p = pixels + i * size_t(channels);
        grey[i] = channels < 3 ? p[0] : luma(p[0], p[1], p[2]);
    }
    paper_white(grey);
    const int side = std::max(width, height), ox = (side - width) / 2, oy = (side - height) / 2;
    std::vector<uint8_t> canvas(size_t(side) * size_t(side), 255);
    for (int y = 0; y < height; ++y)
        std::memcpy(canvas.data() + size_t(y + oy) * size_t(side) + ox, grey.data() + size_t(y) * size_t(width),
                    size_t(width));
    std::vector<uint8_t> out = resize_square(canvas, side);
    // The training pages were stored as tinted thumbnails and read back as grey.
    std::array<uint8_t, 256> tint{};
    for (int v = 0; v < 256; ++v) {
        const double g = v * 157.0 / 255.0 - 20.0;
        const auto byte = [](double x) { return int(std::clamp(rint_even(x), 0.0, 255.0)); };
        tint[size_t(v)] = luma(byte(g - 7.0), byte(g), byte(g + 13.0));
    }
    for (uint8_t & v : out) v = tint[v];
    white_point(out);
    std::copy(out.begin(), out.end(), square);
    return true;
}

std::vector<float> features(const std::vector<std::string> & texts, const uint8_t * squares) {
    const size_t n = texts.size();
    if (n < 2) return {};
    std::vector<page_info> pages;
    pages.reserve(n);
    for (size_t i = 0; i < n; ++i) pages.push_back(read_page(texts[i], squares ? squares + i * square_bytes : nullptr));
    finish_templates(pages);
    const size_t m = n - 1;
    std::vector<std::vector<double>> pair;
    for (size_t j = 0; j < m; ++j) pair.push_back(pair_features(pages[j], pages[j + 1]));
    std::vector<float> x(m * n_features);
    for (size_t j = 0; j < m; ++j) {
        const page_info &a = pages[j], &b = pages[j + 1];
        std::vector<double> row;
        row.reserve(n_base);
        const auto add = [&](const std::vector<double> & v, size_t count) {
            row.insert(row.end(), v.begin(), v.begin() + long(count));
        };
        const std::vector<double> none(n_overlap, -1.0);
        for (const std::vector<double> * v : { &a.stats, &b.stats, &a.quality, &b.quality }) add(*v, v->size());
        add(pair[j], pair[j].size());
        add(j > 0 ? pair[j - 1] : none, n_overlap);
        add(j + 1 < m ? pair[j + 1] : none, n_overlap);
        add(a.ink, n_ink);
        add(b.ink, n_ink);
        const std::vector<double> tpl = template_join(pages, j + 1);
        add(tpl, tpl.size());
        if (row.size() != n_base) throw std::logic_error("pagecleave: feature layout mismatch");
        float * out = x.data() + j * n_features;
        for (size_t k = 0; k < n_base; ++k) out[k] = float(row[k]);
        if (!squares) {
            std::fill(out + col_prev_ink, out + col_template, std::numeric_limits<float>::quiet_NaN());
            for (size_t k : image_templates) out[col_template + k] = std::numeric_limits<float>::quiet_NaN();
        }
        const auto form = form_features(a.forms, b.forms);
        std::copy(form.begin(), form.end(), out + n_base);
    }
    pile_context(x, m);
    return x;
}

double predict(const model & m, const float * row) {
    double score = m.baseline;
    for (int32_t root : m.roots) {
        size_t i = size_t(root);
        while (m.left[i] >= 0) {
            const double v = double(row[m.feature[i]]);
            const bool left = std::isnan(v) ? m.missing_left[i] != 0 : v <= m.threshold[i];
            i = size_t(left ? m.left[i] : m.right[i]);
        }
        score += m.value[i];
    }
    return 1.0 / (1.0 + std::exp(-score));
}

std::vector<double> start_probabilities(const model & m, const std::vector<std::string> & texts,
                                        const uint8_t * squares) {
    std::vector<double> out;
    if (texts.empty()) return out;
    out.push_back(1.0);
    const std::vector<float> x = features(texts, squares);
    for (size_t j = 0; j + 1 < texts.size(); ++j) out.push_back(predict(m, x.data() + j * n_features));
    return out;
}

std::vector<document> documents(const std::vector<double> & probabilities, double cut) {
    std::vector<document> out;
    for (size_t i = 0; i < probabilities.size(); ++i) {
        if (i == 0 || probabilities[i] >= cut) out.push_back({ int(i) + 1, int(i) + 1, probabilities[i] });
        out.back().last_page = int(i) + 1;
    }
    return out;
}

} // namespace pagecleave
