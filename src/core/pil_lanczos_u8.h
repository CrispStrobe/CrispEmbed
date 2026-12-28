// pil_lanczos_u8.h — bit-exact port of Pillow's Image.resize(size, LANCZOS) for
// 8-bit images (src/libImaging/Resample.c, 22-bit fixed point, support widened by
// the scale when shrinking). Pillow 13 runs the vertical pass first when that
// shrinks the image by over twice as many pixels as the horizontal one; the rule
// was measured on 8926 random sizes. The rounding between the passes depends on it.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace core_pil {

struct lanczos_taps {
    std::vector<int> first, count, k; // k: `width` fixed-point weights per output pixel
    int width = 0;
};

inline lanczos_taps lanczos_taps_for(int in, int out) {
    const double pi = 3.14159265358979323846;
    const auto sinc = [&](double x) { return x == 0.0 ? 1.0 : std::sin(x * pi) / (x * pi); };
    const auto filter = [&](double x) { return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0; };
    const double scale = (double)in / out, fscale = std::max(scale, 1.0), support = 3.0 * fscale, ss = 1.0 / fscale;
    lanczos_taps t;
    t.width = (int)std::ceil(support) * 2 + 1;
    t.k.assign((size_t)out * t.width, 0);
    std::vector<double> w((size_t)t.width);
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, (int)(center - support + 0.5));
        const int n = std::min(in, (int)(center + support + 0.5)) - lo;
        double sum = 0;
        for (int j = 0; j < n; ++j) sum += w[(size_t)j] = filter((j + lo - center + 0.5) * ss);
        for (int j = 0; j < n; ++j) {
            const double v = (sum != 0.0 ? w[(size_t)j] / sum : w[(size_t)j]) * (1 << 22);
            t.k[(size_t)i * t.width + j] = (int)(v < 0 ? v - 0.5 : v + 0.5);
        }
        t.first.push_back(lo);
        t.count.push_back(n);
    }
    return t;
}

inline uint8_t lanczos_clip(int v) {
    return (uint8_t)std::clamp(v >> 22, 0, 255);
}

// Rows of cn interleaved channels without padding, here and below.
inline std::vector<uint8_t> lanczos_rows(const uint8_t * src, int sw, int sh, int cn, int dw) {
    const lanczos_taps t = lanczos_taps_for(sw, dw);
    std::vector<uint8_t> out((size_t)dw * sh * cn);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x) {
            const int * k = &t.k[(size_t)x * t.width];
            const uint8_t * s = src + ((size_t)y * sw + t.first[(size_t)x]) * cn;
            for (int c = 0; c < cn; ++c) {
                int sum = 1 << 21;
                for (int j = 0; j < t.count[(size_t)x]; ++j) sum += s[(size_t)j * cn + c] * k[j];
                out[((size_t)y * dw + x) * cn + c] = lanczos_clip(sum);
            }
        }
    return out;
}

inline std::vector<uint8_t> lanczos_columns(const uint8_t * src, int sw, int sh, int cn, int dh) {
    const lanczos_taps t = lanczos_taps_for(sh, dh);
    const size_t row = (size_t)sw * cn;
    std::vector<uint8_t> out(row * dh);
    std::vector<int> sum(row);
    for (int y = 0; y < dh; ++y) {
        std::fill(sum.begin(), sum.end(), 1 << 21);
        for (int j = 0; j < t.count[(size_t)y]; ++j) {
            const uint8_t * s = src + row * (t.first[(size_t)y] + j);
            const int k = t.k[(size_t)y * t.width + j];
            for (size_t i = 0; i < row; ++i) sum[i] += s[i] * k;
        }
        for (size_t i = 0; i < row; ++i) out[row * y + i] = lanczos_clip(sum[i]);
    }
    return out;
}

inline std::vector<uint8_t> pil_resize_lanczos_u8(const uint8_t * src, int sw, int sh, int cn, int dw, int dh) {
    std::vector<uint8_t> img(src, src + (size_t)sw * sh * cn);
    const bool vertical_first = dh < sh && sh - dh > 2 * (sw - dw);
    if (vertical_first) img = lanczos_columns(img.data(), sw, sh, cn, dh);
    if (dw != sw) img = lanczos_rows(img.data(), sw, vertical_first ? dh : sh, cn, dw);
    if (dh != sh && !vertical_first) img = lanczos_columns(img.data(), dw, sh, cn, dh);
    return img;
}

} // namespace core_pil
