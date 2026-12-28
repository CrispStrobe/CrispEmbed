// Port of Kraken 7.3's extract_polygons and of the Pillow and scikit-image
// calls below it. The rounding rules of those libraries are kept on purpose:
// the recognisers were trained on their output, and equal bytes make every
// difference in a reading attributable to the recogniser.
//
// Polygon filling and the bilinear warp follow Pillow (MIT-CMU licence,
// Copyright 1997-2011 Secret Labs AB, 1995-2011 Fredrik Lundh and
// contributors, 2010 Jeffrey 'Alex' Clark and contributors).
#include "kraken_line_image.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

namespace kraken_line_image {
namespace {

constexpr int64_t k_max_pixels = 64LL * 1024 * 1024;

struct vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct image {
    int w = 0;
    int h = 0;
    int c = 0;
    std::vector<uint8_t> px;

    image() = default;
    image(int width, int height, int channels)
        : w(width), h(height), c(channels), px((size_t)width * height * channels, 0) {}
    const uint8_t * at(int x, int y) const { return px.data() + ((size_t)y * w + x) * c; }
    uint8_t * at(int x, int y) { return px.data() + ((size_t)y * w + x) * c; }
};

bool size_ok(int64_t w, int64_t h) {
    return w > 0 && h > 0 && w <= k_max_pixels && h <= k_max_pixels / w;
}

// ---- Pillow: ImageDraw.polygon(fill) ----------------------------------------

struct edge {
    int x0, y0;
    int xmin, ymin, xmax, ymax;
    float dx;
};

int round_up(float f) {
    return (int)(f >= 0.0 ? std::floor((double)(f + 0.5F)) : -std::floor(std::fabs((double)f) + 0.5F));
}

int round_down(float f) {
    return (int)(f >= 0.0 ? std::ceil((double)(f - 0.5F)) : -std::ceil(std::fabs((double)f) - 0.5F));
}

float edge_x(const edge & e, int y) {
    return (y - e.y0) * e.dx + e.x0;
}

edge make_edge(point a, point b) {
    edge e;
    e.x0 = a.x;
    e.y0 = a.y;
    e.xmin = std::min(a.x, b.x);
    e.xmax = std::max(a.x, b.x);
    e.ymin = std::min(a.y, b.y);
    e.ymax = std::max(a.y, b.y);
    e.dx = a.y == b.y ? 0.0f : (float)(b.x - a.x) / (b.y - a.y);
    return e;
}

std::vector<uint8_t> polygon_mask(const std::vector<point> & xy, int w, int h) {
    std::vector<uint8_t> mask((size_t)w * h, 0);
    auto hline = [&](int x0, int y, int x1) {
        if (y < 0 || y >= h || x0 >= w || x1 < 0) return;
        x0 = std::max(x0, 0);
        x1 = std::min(x1, w - 1);
        if (x0 <= x1) std::memset(mask.data() + (size_t)y * w + x0, 1, (size_t)(x1 - x0 + 1));
    };

    std::vector<edge> edges;
    const size_t n = xy.size();
    for (size_t i = 0; i + 1 < n; ++i) {
        const point a = xy[i], b = xy[i + 1];
        if (a.y == b.y && i != 0 && a.y == xy[i - 1].y) {
            // Consecutive horizontal edges in one direction are merged.
            const int before = xy[i - 1].x;
            if (b.x > a.x && a.x > before) {
                edges.back().xmax = b.x;
                continue;
            }
            if (b.x < a.x && a.x < before) {
                edges.back().xmin = b.x;
                continue;
            }
        }
        edges.push_back(make_edge(a, b));
    }
    if (xy[n - 1].x != xy[0].x || xy[n - 1].y != xy[0].y) edges.push_back(make_edge(xy[n - 1], xy[0]));

    int ymin = h - 1, ymax = 0;
    std::vector<const edge *> table;
    for (const edge & e : edges) {
        ymin = std::min(ymin, e.ymin);
        ymax = std::max(ymax, e.ymax);
        if (e.ymin == e.ymax) {
            hline(e.xmin, e.ymin, e.xmax);
        } else {
            table.push_back(&e);
        }
    }
    ymin = std::max(ymin, 0);
    ymax = std::min(ymax, h);

    std::vector<float> xs;
    for (int y = ymin; y <= ymax; ++y) {
        xs.clear();
        for (size_t i = 0; i < table.size(); ++i) {
            const edge & cur = *table[i];
            if (y < cur.ymin || y > cur.ymax) continue;
            xs.push_back(edge_x(cur, y));
            if (y == cur.ymax && y < ymax) {
                xs.push_back(xs.back());
            } else if ((y == cur.ymin || y == cur.ymax) && cur.dx != 0) {
                // Close the gap where two slanted edges meet in a corner.
                float & x = xs.back();
                for (size_t k = 0; k < i; ++k) {
                    const edge & other = *table[k];
                    if ((y != other.ymin && y != other.ymax) || other.dx == 0) continue;
                    if (std::round(x) != std::round(edge_x(other, y))) continue;
                    const int next = y + (y == cur.ymax ? -1 : 1);
                    if (next < other.ymin || next > other.ymax) continue;
                    const float ax = edge_x(cur, next);
                    const float bx = edge_x(other, next);
                    if (x > ax + 1 && x > bx + 1) {
                        x = std::round(std::max(ax, bx)) + 1;
                    } else if (x < ax - 1 && x < bx - 1) {
                        x = std::round(std::min(ax, bx)) - 1;
                    }
                    break;
                }
            }
        }
        std::sort(xs.begin(), xs.end());
        for (size_t i = 1; i < xs.size(); i += 2) hline(round_up(xs[i - 1]), y, round_down(xs[i]));
    }
    return mask;
}

// ---- Pillow: bilinear sampling ----------------------------------------------

// Leaves the pixel untouched when the sample lies outside the source.
void sample_bilinear(const image & src, double xin, double yin, uint8_t * out) {
    if (!(xin >= 0.0 && xin < src.w && yin >= 0.0 && yin < src.h)) return;
    xin -= 0.5;
    yin -= 0.5;
    const int x = (int)std::floor(xin);
    const int y = (int)std::floor(yin);
    const double dx = xin - x;
    const double dy = yin - y;
    const int x0 = std::clamp(x, 0, src.w - 1);
    const int x1 = std::clamp(x + 1, 0, src.w - 1);
    const int y0 = std::clamp(y, 0, src.h - 1);
    const uint8_t * p00 = src.at(x0, y0);
    const uint8_t * p01 = src.at(x1, y0);
    const bool below = y + 1 < src.h;
    const uint8_t * p10 = below ? src.at(x0, y + 1) : p00;
    const uint8_t * p11 = below ? src.at(x1, y + 1) : p01;
    for (int c = 0; c < src.c; ++c) {
        const double top = p00[c] + (p01[c] - p00[c]) * dx;
        const double bottom = below ? p10[c] + (p11[c] - p10[c]) * dx : top;
        out[c] = (uint8_t)(top + (bottom - top) * dy);
    }
}

// Rectangle (x0,y0)-(x1,y1) of dst filled from a source quad given as NW, SW, SE, NE.
void warp_quad(image & dst, const image & src, point p0, point p1, const vec2 q[4]) {
    if (p1.x <= p0.x || p1.y <= p0.y) return;
    const double as = 1.0 / (p1.x - p0.x);
    const double at = 1.0 / (p1.y - p0.y);
    const vec2 nw = q[0], sw = q[1], se = q[2], ne = q[3];
    const double a0 = nw.x, a1 = (ne.x - nw.x) * as, a2 = (sw.x - nw.x) * at;
    const double a3 = (se.x - sw.x - ne.x + nw.x) * as * at;
    const double a4 = nw.y, a5 = (ne.y - nw.y) * as, a6 = (sw.y - nw.y) * at;
    const double a7 = (se.y - sw.y - ne.y + nw.y) * as * at;
    const int x0 = std::max(p0.x, 0), y0 = std::max(p0.y, 0);
    const int x1 = std::min(p1.x, dst.w), y1 = std::min(p1.y, dst.h);
    for (int y = y0; y < y1; ++y) {
        const double yin = y - y0 + 0.5;
        for (int x = x0; x < x1; ++x) {
            const double xin = x - x0 + 0.5;
            sample_bilinear(src, a0 + a1 * xin + a2 * yin + a3 * xin * yin, a4 + a5 * xin + a6 * yin + a7 * xin * yin,
                            dst.at(x, y));
        }
    }
}

// ---- scikit-image: approximate_polygon, subdivide_polygon -------------------

std::vector<vec2> approximate_polygon(const std::vector<vec2> & pts, double tolerance) {
    std::vector<uint8_t> keep(pts.size(), 0);
    keep.front() = keep.back() = 1;
    std::vector<std::pair<size_t, size_t>> stack{ { 0, pts.size() - 1 } };
    while (!stack.empty()) {
        const auto [start, end] = stack.back();
        stack.pop_back();
        const double r0 = pts[start].x, c0 = pts[start].y;
        const double r1 = pts[end].x, c1 = pts[end].y;
        const double dr = r1 - r0, dc = c1 - c0;
        const double angle = -std::atan2(dr, dc);
        const double sa = std::sin(angle), ca = std::cos(angle);
        const double dist = c0 * sa + r0 * ca;
        double best = -1.0;
        size_t best_i = start;
        for (size_t i = start + 1; i < end; ++i) {
            const double r = pts[i].x, c = pts[i].y;
            const double dr0 = r - r0, dc0 = c - c0, dr1 = r - r1, dc1 = c - c1;
            double d;
            if (dr0 * dr + dc0 * dc > 0 && -dr1 * dr - dc1 * dc > 0) {
                d = std::fabs(r * ca + c * sa - dist);
            } else {
                d = std::min(std::sqrt(dc0 * dc0 + dr0 * dr0), std::sqrt(dc1 * dc1 + dr1 * dr1));
            }
            if (d > best) {
                best = d;
                best_i = i;
            }
        }
        if (best > tolerance) {
            stack.push_back({ best_i, end });
            stack.push_back({ start, best_i });
            keep[best_i] = 1;
        }
    }
    std::vector<vec2> out;
    for (size_t i = 0; i < pts.size(); ++i)
        if (keep[i]) out.push_back(pts[i]);
    return out;
}

// One step of quadratic B-spline corner cutting, ends preserved.
std::vector<vec2> subdivide_polygon(std::vector<vec2> pts) {
    const bool circular = pts.front().x == pts.back().x && pts.front().y == pts.back().y;
    const vec2 first = pts.front(), last = pts.back();
    if (circular) pts.pop_back();
    const size_t n = pts.size();
    std::vector<vec2> out;
    out.reserve(2 * n + 2);
    if (!circular) out.push_back(first);
    for (size_t i = circular ? 0 : 1; i < n; ++i) {
        const vec2 a = pts[(i + n - 1) % n], b = pts[i];
        out.push_back({ 0.75 * a.x + 0.25 * b.x, 0.75 * a.y + 0.25 * b.y });
        out.push_back({ 0.25 * a.x + 0.75 * b.x, 0.25 * a.y + 0.75 * b.y });
    }
    out.push_back(circular ? out.front() : last);
    return out;
}

// ---- Kraken -----------------------------------------------------------------

struct bounds {
    int x0, y0, x1, y1; // inclusive
};

bounds bounding_box(const std::vector<vec2> & pts) {
    double x0 = pts[0].x, y0 = pts[0].y, x1 = x0, y1 = y0;
    for (const vec2 & p : pts) {
        x0 = std::min(x0, p.x);
        y0 = std::min(y0, p.y);
        x1 = std::max(x1, p.x);
        y1 = std::max(y1, p.y);
    }
    return { (int)x0, (int)y0, (int)x1, (int)y1 };
}

image masked_patch(const uint8_t * pixels, int width, int channels, const bounds & b, const std::vector<vec2> & poly) {
    image patch(b.x1 - b.x0 + 1, b.y1 - b.y0 + 1, channels);
    std::vector<point> local;
    local.reserve(poly.size());
    for (const vec2 & p : poly) local.push_back({ (int)(p.x - b.x0), (int)(p.y - b.y0) });
    const std::vector<uint8_t> mask = polygon_mask(local, patch.w, patch.h);
    for (int y = 0; y < patch.h; ++y) {
        const uint8_t * src = pixels + ((size_t)(b.y0 + y) * width + b.x0) * channels;
        const uint8_t * m = mask.data() + (size_t)y * patch.w;
        for (int x = 0; x < patch.w; ++x) {
            if (m[x]) std::memcpy(patch.at(x, y), src + (size_t)x * channels, (size_t)channels);
        }
    }
    return patch;
}

image rotate_level(const image & src, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    double minc = 0, minr = 0, maxc = 0, maxr = 0;
    const double xs[4] = { 0.0, 0.0, (double)src.w - 1, (double)src.w - 1 };
    const double ys[4] = { 0.0, (double)src.h - 1, (double)src.h - 1, 0.0 };
    for (int i = 0; i < 4; ++i) {
        const double u = c * xs[i] + s * ys[i];
        const double v = -s * xs[i] + c * ys[i];
        minc = std::min(minc, u);
        maxc = std::max(maxc, u);
        minr = std::min(minr, v);
        maxr = std::max(maxr, v);
    }
    // nearbyint rounds halves to even like numpy.around
    const double ow = std::nearbyint(maxc - minc + 1), oh = std::nearbyint(maxr - minr + 1);
    if (!size_ok((int64_t)ow, (int64_t)oh)) return {};
    image out((int)ow, (int)oh, src.c);
    const double tx = c * minc - s * minr, ty = s * minc + c * minr;
    for (int y = 0; y < out.h; ++y)
        for (int x = 0; x < out.w; ++x) {
            const double xin = x + 0.5, yin = y + 0.5;
            sample_bilinear(src, c * xin + -s * yin + tx, s * xin + c * yin + ty, out.at(x, y));
        }
    return out;
}

double norm(vec2 v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

vec2 trunc(vec2 v) {
    return { std::trunc(v.x), std::trunc(v.y) };
}

bool same(vec2 a, vec2 b) {
    return a.x == b.x && a.y == b.y;
}

// Source and target corners of the quads that straighten the line. Corners of
// the polyline are bevelled so that neighbouring quads share an edge.
void warping_envelope(const std::vector<vec2> & bl, vec2 start, int out_w, int out_h, std::vector<vec2> & src,
                      std::vector<point> & dst) {
    const size_t segs = bl.size() - 1;
    std::vector<vec2> dir(segs), normal(segs);
    std::vector<double> cum(bl.size(), 0.0);
    for (size_t i = 0; i < segs; ++i) {
        const vec2 d = { bl[i + 1].x - bl[i].x, bl[i + 1].y - bl[i].y };
        const double len = norm(d);
        dir[i] = { d.x / len, d.y / len };
        normal[i] = { -dir[i].y, dir[i].x };
        cum[i + 1] = cum[i] + len;
    }
    const double dy0 = -start.y, dy1 = out_h - start.y;
    auto along = [](vec2 p, double t, vec2 d) { return vec2{ p.x + t * d.x, p.y + t * d.y }; };

    const vec2 ini = { bl[0].x - dir[0].x * start.x, bl[0].y - dir[0].y * start.x };
    src = { trunc(along(ini, dy0, normal[0])), trunc(along(ini, dy1, normal[0])) };
    dst = { { 0, 0 }, { 0, out_h } };
    const double max_bevel = out_h / 3.0;
    const double step = max_bevel / 2;
    for (size_t k = 0; k + 1 < segs; ++k) {
        const vec2 pt = bl[k + 1];
        const vec2 prev = { bl[k].x - pt.x, bl[k].y - pt.y };
        const vec2 next = { bl[k + 2].x - pt.x, bl[k + 2].y - pt.y };
        const double fp = std::max(2.0, norm(prev) / max_bevel);
        const double fn = std::max(2.0, norm(next) / max_bevel);
        const vec2 bp = { prev.x / fp, prev.y / fp };
        const vec2 bn = { next.x / fn, next.y / fn };
        const double lp = norm(bp), ln = norm(bn);
        const double steps = std::max(1.0, std::nearbyint((lp + ln) / step));
        for (int i = 0; i <= (int)steps; ++i) {
            const double t = i / steps, a = (1 - t) * (1 - t), b = t * t;
            const vec2 tpt = { pt.x + a * bp.x + b * bn.x, pt.y + a * bp.y + b * bn.y };
            const double tx = start.x + cum[k + 1] - a * lp + b * ln;
            vec2 nv = { (1 - t) * normal[k].x + t * normal[k + 1].x, (1 - t) * normal[k].y + t * normal[k + 1].y };
            const double nl = norm(nv);
            nv = { nv.x / nl, nv.y / nl };
            const vec2 s0 = trunc(along(tpt, dy0, nv)), s1 = trunc(along(tpt, dy1, nv));
            const point t0 = { (int)tx, 0 };
            if (same(s0, src[src.size() - 2]) || same(s1, src.back()) || t0.x == dst[dst.size() - 2].x) continue;
            src.push_back(s0);
            src.push_back(s1);
            dst.push_back(t0);
            dst.push_back({ t0.x, out_h });
        }
    }
    const double rest = out_w - cum.back() - start.x;
    const vec2 end = { bl.back().x + dir.back().x * rest, bl.back().y + dir.back().y * rest };
    src.push_back(along(end, dy0, normal.back()));
    src.push_back(along(end, dy1, normal.back()));
    dst.push_back({ out_w, 0 });
    dst.push_back({ out_w, out_h });
}

image straighten(const uint8_t * pixels, int width, int channels, const std::vector<vec2> & bl,
                 std::vector<vec2> outline, const bounds & box) {
    if (outline.size() > 50) outline = approximate_polygon(outline, 2.0);
    outline = subdivide_polygon(std::move(outline));

    // Where the outline lands once the baseline is level: distance along the
    // nearest baseline segment, and signed distance from it.
    const size_t segs = bl.size() - 1;
    std::vector<double> cum(segs + 1, 0.0), len(segs);
    std::vector<vec2> dir(segs);
    for (size_t i = 0; i < segs; ++i) {
        const vec2 d = { bl[i + 1].x - bl[i].x, bl[i + 1].y - bl[i].y };
        len[i] = norm(d);
        dir[i] = { d.x / len[i], d.y / len[i] };
        cum[i + 1] = cum[i] + len[i];
    }
    double dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    for (size_t p = 0; p < outline.size(); ++p) {
        double best = 0, px = 0, py = 0;
        for (size_t k = 0; k < segs; ++k) {
            const vec2 d = { outline[p].x - bl[k].x, outline[p].y - bl[k].y };
            const double x = d.x * dir[k].x + d.y * dir[k].y;
            const double y = dir[k].x * d.y - dir[k].y * d.x;
            const double ox = std::max(0.0, std::max(-x, x - len[k]));
            const double dist = ox * ox + y * y;
            if (k == 0 || dist < best) {
                best = dist;
                px = cum[k] + x + bl[0].x;
                py = y + bl[0].y;
            }
        }
        dx0 = p ? std::min(dx0, px) : px;
        dx1 = p ? std::max(dx1, px) : px;
        dy0 = p ? std::min(dy0, py) : py;
        dy1 = p ? std::max(dy1, py) : py;
    }
    const double c0 = std::floor(dx0), r0 = std::floor(dy0);
    const double ow = std::floor(dx1) - c0 + 1, oh = std::floor(dy1) - r0 + 1;
    if (!size_ok((int64_t)ow, (int64_t)oh)) return {};

    const image patch = masked_patch(pixels, width, channels, box, outline);
    std::vector<vec2> local = bl;
    for (vec2 & p : local) p = { p.x - box.x0, p.y - box.y0 };
    std::vector<vec2> src;
    std::vector<point> dst;
    image out((int)ow, (int)oh, channels);
    warping_envelope(local, { bl[0].x - c0, bl[0].y - r0 }, out.w, out.h, src, dst);
    for (size_t i = 0; i + 3 < src.size(); i += 2) {
        const vec2 quad[4] = { src[i], src[i + 1], src[i + 3], src[i + 2] };
        warp_quad(out, patch, dst[i], dst[i + 3], quad);
    }
    return out;
}

} // namespace

std::vector<uint8_t> extract(const uint8_t * pixels, int width, int height, int channels,
                             const std::vector<point> & baseline, const std::vector<point> & boundary, int * out_width,
                             int * out_height) {
    if (out_width) *out_width = 0;
    if (out_height) *out_height = 0;
    if (!pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3) || boundary.size() < 3) return {};

    auto inside = [&](point p) {
        return vec2{ (double)std::clamp(p.x, 0, width - 1), (double)std::clamp(p.y, 0, height - 1) };
    };
    std::vector<vec2> bl, outline;
    double length = 0.0;
    for (const point & p : baseline) {
        const vec2 v = inside(p);
        if (!bl.empty() && same(bl.back(), v)) continue;
        if (!bl.empty()) length += norm({ v.x - bl.back().x, v.y - bl.back().y });
        bl.push_back(v);
    }
    if (bl.size() < 2 || length < 5.0) return {};
    for (const point & p : boundary) outline.push_back(inside(p));

    const bounds box = bounding_box(outline);
    if (!size_ok((int64_t)box.x1 - box.x0 + 1, (int64_t)box.y1 - box.y0 + 1)) return {};
    const image line = bl.size() == 2
                           ? rotate_level(masked_patch(pixels, width, channels, box, outline),
                                          std::atan2((bl[1].y - bl[0].y) / length, (bl[1].x - bl[0].x) / length))
                           : straighten(pixels, width, channels, bl, std::move(outline), box);

    // Image.getbbox: drop the all-black margin.
    int x0 = line.w, y0 = line.h, x1 = -1, y1 = -1;
    for (int y = 0; y < line.h; ++y)
        for (int x = 0; x < line.w; ++x) {
            const uint8_t * p = line.at(x, y);
            if (!(p[0] | (channels == 3 ? p[1] | p[2] : 0))) continue;
            x0 = std::min(x0, x);
            x1 = std::max(x1, x);
            y0 = std::min(y0, y);
            y1 = std::max(y1, y);
        }
    if (x1 < 0) return {};
    const int w = x1 - x0 + 1, h = y1 - y0 + 1;
    std::vector<uint8_t> out((size_t)w * h * channels);
    for (int y = 0; y < h; ++y)
        std::memcpy(out.data() + (size_t)y * w * channels, line.at(x0, y0 + y), (size_t)w * channels);
    if (out_width) *out_width = w;
    if (out_height) *out_height = h;
    return out;
}

} // namespace kraken_line_image
