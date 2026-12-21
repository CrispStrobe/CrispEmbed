#pragma once

#include "image_preprocess.h"
#include "core/torch_bicubic_u8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Granite Vision 3.3, ibm-granite/granite-vision-3.3-2b@bf66a824.
// The grid order matters when two layouts tie on both effective area and waste.
namespace granite_anyres {
constexpr int tile = 384;
constexpr int side = tile / 14;
constexpr int tokens = side * side;

struct Grid {
    int rows = 0, cols = 0;
    int height = 0, width = 0;  // resized content, excluding black pad
    int trim_y = 0, trim_x = 0; // symmetric trim in feature space

    int count() const { return 1 + rows * cols; }
    int packed() const { return tokens + (rows * side - 2 * trim_y) * (cols * side - 2 * trim_x + 1); }
};

inline Grid select(int h, int w) {
    Grid g;
    if (h <= 0 || w <= 0) return g;
    int64_t best = -1, waste = 0;
    for (int r = 1; r <= 10; ++r) {
        for (int c = 1; c * r <= 10; ++c) {
            if (r * c == 1) continue;
            const int th = tile * r, tw = tile * c;
            const double scale = std::min(double(th) / h, double(tw) / w);
            const int64_t area = std::min(int64_t(h) * w, int64_t(h * scale) * int64_t(w * scale));
            const int64_t lost = int64_t(th) * tw - area;
            if (area < best || (area == best && lost >= waste)) continue;
            best = area;
            waste = lost;
            g.rows = r;
            g.cols = c;
            g.height = std::min(th, int(std::ceil(h * scale)));
            g.width = std::min(tw, int(std::ceil(w * scale)));
        }
    }
    // unpad_image removes the same number on both sides, retaining any odd remainder.
    const int fh = g.rows * side, fw = g.cols * side;
    if (int64_t(w) * fh > int64_t(h) * fw)
        g.trim_y = (fh - int(std::round(h * (double(fw) / w) * 1e7) / 1e7)) / 2;
    else
        g.trim_x = (fw - int(std::round(w * (double(fh) / h) * 1e7) / 1e7)) / 2;
    return g;
}

// Emit CHW thumbnail first, then row-major crops of the aspect-preserving canvas.
template <class Emit>
bool images(const Grid & g, const uint8_t * pixels, int h, int w, int channels, Emit emit, bool torch_resize = true) {
    if (!pixels || !g.rows || (channels != 1 && channels != 3 && channels != 4)) return false;
    std::vector<uint8_t> rgb, resized;
    std::vector<float> pillow, chw(3 * tile * tile);
    if (torch_resize && channels != 3) {
        rgb.resize(size_t(h) * w * 3);
        for (size_t i = 0; i < size_t(h) * w; ++i)
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = pixels[i * channels + (channels == 1 ? 0 : c)];
        pixels = rgb.data();
        channels = 3;
    }
    const int top = (g.rows * tile - g.height) / 2, left = (g.cols * tile - g.width) / 2;
    for (int i = 0; i < g.count(); ++i) {
        const int rh = i ? g.height : tile, rw = i ? g.width : tile;
        if (i <= 1) {
            if (torch_resize) {
                core_torch_resize::resize_rgb(pixels, h, w, rh, rw, resized);
            } else {
                pillow.resize(size_t(rh) * rw * channels);
                image_preproc::resize_bicubic_pil_u8_hwc(pixels, h, w, pillow.data(), rh, rw, channels);
            }
        }
        const int y0 = i ? (i - 1) / g.cols * tile - top : 0;
        const int x0 = i ? (i - 1) % g.cols * tile - left : 0;
        for (int y = 0; y < tile; ++y) {
            for (int x = 0; x < tile; ++x) {
                const int sy = y0 + y, sx = x0 + x;
                for (int c = 0; c < 3; ++c) {
                    float u = 0;
                    if (sy >= 0 && sy < rh && sx >= 0 && sx < rw) {
                        const size_t j = (size_t(sy) * rw + sx) * channels + (channels == 1 ? 0 : c);
                        u = torch_resize ? float(resized[j]) : pillow[j];
                    }
                    chw[(c * tile + y) * tile + x] = (u - 127.5f) / 127.5f;
                }
            }
        }
        if (!emit(i, chw)) return false;
    }
    return true;
}

// Reassemble local patches as one spatial grid before appending row delimiters.
inline bool pack(const Grid & g, const std::vector<float> & features, int d, const float * newline,
                 std::vector<float> & out) {
    if (!g.rows || d <= 0 || !newline || features.size() != size_t(g.count()) * tokens * d) return false;
    out.resize(size_t(g.packed()) * d);
    std::copy_n(features.data(), size_t(tokens) * d, out.data());
    size_t dst = size_t(tokens) * d;
    for (int y = g.trim_y; y < g.rows * side - g.trim_y; ++y) {
        for (int x = g.trim_x; x < g.cols * side - g.trim_x; ++x) {
            const int i = 1 + (y / side) * g.cols + x / side;
            const int k = i * tokens + (y % side) * side + x % side;
            std::copy_n(features.data() + size_t(k) * d, d, out.data() + dst);
            dst += d;
        }
        std::copy_n(newline, d, out.data() + dst);
        dst += d;
    }
    return dst == out.size();
}
} // namespace granite_anyres
