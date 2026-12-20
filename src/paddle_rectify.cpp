// Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Native RGB8 implementation of PaddleX 42321d9c page_rectify.py and
// crop_image_regions.py, with a bounded 4-point mask and sampler compatible
// with OpenCV 4.12 LINE_8 and INTER_LINEAR. See NOTICE.pp-doclayout-v4.
#include "paddle_rectify.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace paddle_document {
namespace {
constexpr double radians = 3.14159265358979323846 / 180.0;
constexpr int max_side = 32768;

bool bounded(int w, int h) {
    return w > 0 && h > 0 && w <= max_side && h <= max_side && int64_t(w) * h <= 64000000;
}

matrix3 mul(const matrix3 & a, const matrix3 & b) {
    matrix3 r{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 3; ++j) r[i] += a[(i / 3) * 3 + j] * b[3 * j + i % 3];
    return r;
}

matrix3 affine(double sx, double sy, double tx, double ty) {
    return { sx, 0, tx, 0, sy, ty, 0, 0, 1 };
}

bool inverse(const matrix3 & m, matrix3 & out) {
    for (int i = 0; i < 9; ++i) {
        const int a = (i % 3 + 1) % 3, b = (i % 3 + 2) % 3, c = (i / 3 + 1) % 3, d = (i / 3 + 2) % 3;
        out[i] = m[3 * a + c] * m[3 * b + d] - m[3 * a + d] * m[3 * b + c];
    }
    const double det = m[0] * out[0] + m[1] * out[3] + m[2] * out[6];
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
    for (double & v : out) v /= det;
    return true;
}

struct point {
    double x, y;
};
using polygon = std::array<point, 4>;

bool project(const matrix3 & m, point p, point & out) {
    const double z = m[6] * p.x + m[7] * p.y + m[8];
    if (!std::isfinite(z) || z <= 1e-10) return false;
    const double iz = 1.0 / z;
    out = { (m[0] * p.x + m[1] * p.y + m[2]) * iz, (m[3] * p.x + m[4] * p.y + m[5]) * iz };
    return std::isfinite(out.x) && std::isfinite(out.y) && std::abs(out.x) < 1e10 && std::abs(out.y) < 1e10;
}

struct bounds {
    double x0, y0, x1, y1;
};
bounds box(const polygon & points) {
    bounds r{ points[0].x, points[0].y, points[0].x, points[0].y };
    for (point p : points) {
        r.x0 = std::min(r.x0, p.x);
        r.y0 = std::min(r.y0, p.y);
        r.x1 = std::max(r.x1, p.x);
        r.y1 = std::max(r.y1, p.y);
    }
    return r;
}

double area(const polygon & points) {
    // Match contourArea's float32 input and double accumulation.
    double sum = 0;
    for (int i = 0; i < 4; ++i) {
        const point a = points[(i + 3) % 4], b = points[i];
        sum += double(float(a.x)) * float(b.y) - double(float(a.y)) * float(b.x);
    }
    return std::abs(sum) * 0.5;
}

// Draw the closed polygon boundary as 8-connected integer segments. Intersect
// the vertical bounds before the horizontal ones, truncating offsets towards
// zero. The same clipped endpoints set the slopes of the interior spans.
struct pixel {
    int x, y;
};
using path = std::array<pixel, 4>;
bool clip(pixel & a, pixel & b, int w, int h) {
    auto outside = [](int x, int y, int end) { return std::max(x, y) < 0 || std::min(x, y) >= end; };
    if (outside(a.x, b.x, w) || outside(a.y, b.y, h)) return false;
    auto cut = [](int & u, int & v, int u1, int v1, int end) {
        int uv = std::clamp(u, 0, end - 1);
        if (uv != u) {
            v += int(int64_t(uv - u) * (v1 - v) / (u1 - u));
            u = uv;
        }
    };
    cut(a.y, a.x, b.y, b.x, h);
    cut(b.y, b.x, a.y, a.x, h);
    if (outside(a.x, b.x, w)) return false;
    cut(a.x, a.y, b.x, b.y, w);
    cut(b.x, b.y, a.x, a.y, w);
    return true;
}

void boundary(std::vector<uint8_t> & mask, int w, pixel a, pixel b) {
    if (a.x > b.x) std::swap(a, b);
    int dx = b.x - a.x, dy = std::abs(b.y - a.y);
    const int major = std::max(dx, dy), minor = std::min(dx, dy);
    int sign = b.y >= a.y ? 1 : -1;
    for (int i = 0; i <= major; ++i) {
        // Nearest lattice point. Ties stay on the preceding scan line.
        const int j = major ? int((int64_t(2) * minor * i + major - 1) / (2 * major)) : 0;
        const int x = a.x + (dx >= dy ? i : j), y = a.y + sign * (dx >= dy ? j : i);
        mask[size_t(y) * w + x] = 1;
    }
}

std::vector<uint8_t> polygon_mask(int w, int h, const path & vertices) {
    constexpr int64_t unit = 65536;
    struct edge {
        int first, stop;
        pixel origin;
        int64_t slope;
    };
    std::array<edge, 4> sides{};
    int n = 0;
    std::vector<uint8_t> mask(size_t(w) * h, 0);
    for (int i = 0; i < 4; ++i) {
        pixel a = vertices[(i + 3) % 4], b = vertices[i];
        int y0 = a.y, y1 = b.y;
        if (clip(a, b, w, h)) boundary(mask, w, a, b);
        if (y0 == y1) continue;
        if (a.y == b.y) {
            a.y = y0;
            b.y = y1;
        }
        sides[n++] = { std::min(y0, y1), std::max(y0, y1), y0 < y1 ? a : b, (b.x - a.x) * unit / (b.y - a.y) };
    }
    for (int y = 0; y < h; ++y) {
        int count = 0;
        int64_t crossings[4];
        for (int i = 0; i < n; ++i) {
            const edge & e = sides[i];
            if (y >= e.first && y < e.stop) {
                const int64_t x = e.origin.x * unit + (y - e.origin.y) * e.slope;
                int j = count++;
                while (j > 0 && crossings[j - 1] > x) {
                    crossings[j] = crossings[j - 1];
                    --j;
                }
                crossings[j] = x;
            }
        }
        // Even-odd fill, including both endpoints of each span.
        for (int i = 0; i + 1 < count; i += 2) {
            int64_t lo = (std::max<int64_t>(0, crossings[i]) + unit - 1) / unit;
            int64_t hi = std::min<int64_t>(w - 1, crossings[i + 1] / unit);
            if (crossings[i + 1] >= 0 && lo <= hi)
                std::fill_n(mask.data() + size_t(y) * w + lo, hi - lo + 1, uint8_t(1));
        }
    }
    return mask;
}

// INTER_LINEAR uses a 32x32 fractional grid. All bilinear coefficients are
// exactly representable. Treat each out-of-image tap independently as white.
void sample(const uint8_t * rgb, int width, int height, double x, double y, uint8_t * dst) {
    if (!(x > -1 && y > -1 && x < width && y < height)) return;
    const int u = int(std::nearbyint(32 * x)), v = int(std::nearbyint(32 * y));
    const int x0 = (u + 32) / 32 - 1, y0 = (v + 32) / 32 - 1;
    const int fx = u - 32 * x0, fy = v - 32 * y0;
    auto tap = [&](int i, int j, int c) {
        return i >= 0 && j >= 0 && i < width && j < height ? rgb[(size_t(j) * width + i) * 3 + c] : 255;
    };
    for (int c = 0; c < 3; ++c) {
        const int top = (32 - fx) * tap(x0, y0, c) + fx * tap(x0 + 1, y0, c);
        const int bottom = (32 - fx) * tap(x0, y0 + 1, c) + fx * tap(x0 + 1, y0 + 1, c);
        dst[c] = uint8_t(((32 - fy) * top + fy * bottom + 512) / 1024);
    }
}

bool corners(rectified_crop & crop, const matrix3 & inv) {
    for (int i = 0; i < 4; ++i) {
        point p;
        if (!project(inv, { double((i == 1 || i == 2) ? crop.width - 1 : 0), double(i >= 2 ? crop.height - 1 : 0) }, p))
            return false;
        crop.crop_quad[2 * i] = float(p.x);
        crop.crop_quad[2 * i + 1] = float(p.y);
    }
    return true;
}

rectified_crop plain(const uint8_t * rgb, int width, int height, const polygon & points, int k) {
    bounds r = box(points);
    const int x0 = std::clamp(int(r.x0), 0, width), y0 = std::clamp(int(r.y0), 0, height);
    const int w = std::clamp(int(r.x1), 0, width) - x0, h = std::clamp(int(r.y1), 0, height) - y0;
    if (!bounded(w, h)) return {};
    path poly{};
    for (int i = 0; i < 4; ++i) poly[i] = { int(points[i].x) - x0, int(points[i].y) - y0 };
    const auto mask = polygon_mask(w, h, poly);
    rectified_crop out;
    out.width = w;
    out.height = h;
    matrix3 m = affine(1, 1, -x0, -y0);
    for (int t = 0; t < k; ++t) {
        m = mul({ 0, 1, 0, -1, 0, double(out.width - 1), 0, 0, 1 }, m);
        std::swap(out.width, out.height);
    }
    if (k) out.crop_matrix = m;
    matrix3 inv;
    if (!inverse(m, inv) || !corners(out, inv)) return {};
    out.rgb.resize(size_t(w) * h * 3, 255);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (!mask[size_t(y) * w + x]) continue;
            int u = x, v = y;
            if (k == 1) {
                u = y;
                v = w - 1 - x;
            }
            if (k == 2) {
                u = w - 1 - x;
                v = h - 1 - y;
            }
            if (k == 3) {
                u = h - 1 - y;
                v = x;
            }
            std::copy_n(rgb + 3 * (size_t(y + y0) * width + x + x0), 3,
                        out.rgb.data() + 3 * (size_t(v) * out.width + u));
        }
    return out;
}

rectified_crop warp_crop(const uint8_t * rgb, int w, int h, const polygon & points, const matrix3 & homography) {
    polygon warped{};
    for (int i = 0; i < 4; ++i)
        if (!project(homography, points[i], warped[i])) return {};
    const auto src = box(points), dst = box(warped);
    const double in_area = area(points), out_area = area(warped);
    if (!(in_area > 0 && out_area > 0)) return {};
    double scale = std::sqrt(in_area / out_area);
    // Preserve each block's area, capping growth on its short and long axes
    // independently of whether page orientation swapped them.
    const double a = std::max(1.0, src.x1 - src.x0), b = std::max(1.0, src.y1 - src.y0);
    const double c = (dst.x1 - dst.x0) * scale, d = (dst.y1 - dst.y0) * scale;
    double grow = std::max(std::max(c, d) / std::max(a, b), std::min(c, d) / std::min(a, b));
    if (grow > 4.0) scale *= 4.0 / grow;
    const double left = scale * dst.x0, top = scale * dst.y0;
    double ow = std::nearbyint(scale * dst.x1 - left), oh = std::nearbyint(scale * dst.y1 - top);
    if (ow < 2 || oh < 2) return plain(rgb, w, h, points, 0);
    if (!(ow <= max_side && oh <= max_side) || !bounded(int(ow), int(oh))) return {};
    rectified_crop out;
    out.width = int(ow);
    out.height = int(oh);
    const matrix3 m = mul(affine(scale, scale, -left, -top), homography);
    out.crop_matrix = m;
    matrix3 inv;
    if (!inverse(m, inv) || !corners(out, inv)) return {};
    path poly{};
    for (int i = 0; i < 4; ++i) {
        point p;
        if (!project(m, points[i], p)) return {};
        poly[i] = { int(std::nearbyint(p.x)), int(std::nearbyint(p.y)) };
    }
    const auto mask = polygon_mask(out.width, out.height, poly);
    out.rgb.resize(mask.size() * 3, 255);
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            const size_t pixel_index = size_t(y) * out.width + x;
            if (!mask[pixel_index]) continue;
            point p;
            if (project(inv, { double(x), double(y) }, p))
                sample(rgb, w, h, p.x, p.y, out.rgb.data() + pixel_index * 3);
        }
    return out;
}
} // namespace

correction plan_correction(int width, int height, const std::optional<std::array<float, 5>> & warp) {
    if (!bounded(width, height) || !warp ||
        !std::all_of(warp->begin(), warp->end(), [](float f) { return std::isfinite(f); }))
        return {};
    const double angle = (*warp)[0], confidence = (*warp)[1], shear = (*warp)[2];
    if (confidence < 0.9 || std::abs(angle) > 180.0) return {};
    double kx = (*warp)[3], ky = (*warp)[4], w = width, h = height;
    int turns = int(std::nearbyint(angle / 90.0));
    const double tilt = std::atan(std::max(std::abs(kx) * h / (2 * w), std::abs(ky) * w / (2 * h))) / radians;
    if (std::abs(angle - 90.0 * turns) < 2.0 && std::abs(shear) < 2.0 && tilt < 2.0)
        return { std::nullopt, (4 - turns) % 4 };
    if (std::max(std::abs(kx), std::abs(ky)) > 1.5) kx = ky = 0;
    const double half = (std::abs(kx) + std::abs(ky)) * 0.5;
    if (half > 0.85) {
        kx *= 0.85 / half;
        ky *= 0.85 / half;
    }
    if (kx == 0 && ky == 0 && angle == 0 && shear == 0) return {};
    const double s = std::sin(angle * radians), c = std::cos(angle * radians), t = std::tan(shear * radians);
    const double side = std::max(w, h);
    const matrix3 centre = affine(1, 1, -side * 0.5, -side * 0.5);
    const matrix3 keystone = { 1, 0, 0, 0, 1, 0, kx / side, ky / side, 1 };
    const matrix3 rotation = { c, -s, 0, s, c, 0, 0, 0, 1 };
    const matrix3 shear_x = { 1, t, 0, 0, 1, 0, 0, 0, 1 };
    const matrix3 square = affine(side / w, side / h, 0, 0);
    if (turns % 2 != 0) std::swap(w, h);
    matrix3 m = mul(affine(w / side, h / side, 0, 0), affine(1, 1, side * 0.5, side * 0.5));
    m = mul(m, mul(shear_x, mul(rotation, keystone)));
    return { mul(mul(m, centre), square), 0 };
}

rectified_crop rectify(const uint8_t * rgb, int width, int height, const std::array<float, 8> & quad,
                       const correction & plan) {
    if (!rgb || !bounded(width, height) || plan.rot90_k < 0 || plan.rot90_k > 3) return {};
    polygon points{};
    for (int i = 0; i < 4; ++i) {
        points[i] = { quad[2 * i], quad[2 * i + 1] };
        if (!(std::abs(points[i].x) <= 4.0 * width && std::abs(points[i].y) <= 4.0 * height)) return {};
    }
    if (!(area(points) > 0)) return {};
    try {
        return plan.homography ? warp_crop(rgb, width, height, points, *plan.homography)
                               : plain(rgb, width, height, points, plan.rot90_k);
    } catch (const std::bad_alloc &) {
        return {};
    }
}
} // namespace paddle_document
