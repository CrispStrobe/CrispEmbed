#include "kraken_blla.h"
#include "ocr_reading_order.h"

#include "core/cpu_ops.h"
#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "crispembed_diff.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

enum class LayerKind {
    Conv,
    GroupNorm,
    BiLstmX,
    BiLstmY,
};

struct BllaLayer {
    LayerKind kind = LayerKind::Conv;
    int index = 0;
    int in_ch = 0;
    int out_ch = 0;
    int kh = 1;
    int kw = 1;
    int sh = 1;
    int sw = 1;
    int num_groups = 1;
    int hidden_size = 0;
    bool relu = false;

    // Cached F32 weights (compact 1.26M model fits easily in RAM)
    std::vector<float> w;
    std::vector<float> b;

    // BiLSTM weights: PyTorch (i, f, g, o) gate order
    std::vector<float> fwd_w_ih, fwd_w_hh, fwd_b;
    std::vector<float> bwd_w_ih, bwd_w_hh, bwd_b;
};

struct Point2f {
    float x = 0.0f;
    float y = 0.0f;
};

struct RegionOut {
    std::string id;
    std::string type;
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float score = 0.0f;
    std::vector<Point2f> polygon;
};

struct LineOut {
    std::string id;
    std::string type;
    std::string region_id;
    int column = 0;
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float score = 0.0f;
    float mid_x = 0.0f, mid_y = 0.0f;
    std::vector<Point2f> baseline;
    std::vector<Point2f> boundary;
};

static std::vector<std::string> split_colon(const std::string & s) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= s.size()) {
        size_t pos = s.find(':', start);
        if (pos == std::string::npos) {
            parts.push_back(s.substr(start));
            break;
        }
        parts.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// ---------------------------------------------------------------------------
// Pillow 12.x Resample.c uint8 LANCZOS resize (22-bit fixed point, horizontal
// then vertical pass), used by kraken's ImageInputTransforms pil_fixed_resize
// (height 1800, width 0 -> width = int(w * height / h) with LANCZOS). Same
// routine as src/pylaia_ocr.cpp.
// ---------------------------------------------------------------------------
constexpr int kPrecisionBits = 22;
constexpr int kPrecisionScale = 1 << kPrecisionBits;

struct pillow_coeffs {
    int ksize = 0;
    std::vector<int> bounds; // 2 per output index
    std::vector<int> kk;     // ksize fixed-point ints per output index
};

inline double lanczos_sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= M_PI;
    return std::sin(x) / x;
}

inline double lanczos_filter(double x) {
    if (x < 0.0) x = -x;
    if (x < 3.0) return lanczos_sinc(x) * lanczos_sinc(x / 3.0);
    return 0.0;
}

pillow_coeffs pillow_precompute(int in_size, int out_size) {
    pillow_coeffs c;
    const double scale = (double)in_size / (double)out_size;
    double filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 3.0 * filterscale;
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
            const double w = lanczos_filter((x + xmin - center + 0.5) * ss);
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

std::vector<uint8_t> pillow_lanczos_resize_u8(const uint8_t * src, int w, int h, int dst_w, int dst_h) {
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

// Preprocess page image matching Kraken 7 ImageInputTransforms:
// PIL convert("RGB") (or "L" for a 1-channel model), pil_fixed_resize to the
// model input height keeping width = int(w * height / h) with Pillow LANCZOS,
// PILToTensor -> float32 / 255.0, tensor_invert(im) = im.max() - im, NCHW.
static void preprocess_blla(const uint8_t * px, int w, int h, int ch, int target_h, int target_c,
                            std::vector<float> & out, int & out_h, int & out_w) {
    out_h = target_h > 0 ? target_h : h;
    out_w = (h == out_h) ? w : std::max(1, (int)((int64_t)w * out_h / std::max(1, h)));
    const bool resize = (w != out_w || h != out_h);
    const size_t plane = (size_t)out_h * out_w;

    std::vector<uint8_t> planes((size_t)target_c * plane);
    if (target_c == 1) {
        std::vector<uint8_t> gray((size_t)w * h);
        if (ch == 1) {
            std::memcpy(gray.data(), px, gray.size());
        } else {
            for (size_t i = 0; i < (size_t)w * h; ++i) {
                const uint32_t r = px[i * (size_t)ch + 0];
                const uint32_t g = px[i * (size_t)ch + 1];
                const uint32_t b = px[i * (size_t)ch + 2];
                gray[i] = (uint8_t)((r * 19595u + g * 38470u + b * 7471u + 0x8000u) >> 16);
            }
        }
        if (resize) {
            planes = pillow_lanczos_resize_u8(gray.data(), w, h, out_w, out_h);
        } else {
            planes.swap(gray);
        }
    } else {
        std::vector<uint8_t> planar((size_t)target_c * w * h);
        for (size_t i = 0; i < (size_t)w * h; ++i) {
            for (int c = 0; c < target_c; ++c) {
                const int sc = (ch == 1) ? 0 : std::min(c, ch - 1);
                planar[(size_t)c * w * h + i] = px[i * (size_t)ch + sc];
            }
        }
        for (int c = 0; c < target_c; ++c) {
            if (resize) {
                std::vector<uint8_t> res =
                    pillow_lanczos_resize_u8(planar.data() + (size_t)c * w * h, w, h, out_w, out_h);
                std::memcpy(planes.data() + (size_t)c * plane, res.data(), plane);
            } else {
                std::memcpy(planes.data() + (size_t)c * plane, planar.data() + (size_t)c * w * h, plane);
            }
        }
    }

    out.assign((size_t)target_c * plane, 0.0f);
    float max_val = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = planes[i] / 255.0f;
        out[i] = v;
        if (v > max_val) max_val = v;
    }
    for (float & v : out) v = max_val - v;
}

static void apply_group_norm(std::vector<float> & x, int c, int h, int w, int num_groups, const std::vector<float> & wt,
                             const std::vector<float> & bias) {
    const int cpg = c / std::max(1, num_groups);
    const size_t plane = (size_t)h * w;
    const size_t group_elems = (size_t)cpg * plane;
    for (int g = 0; g < num_groups; ++g) {
        const int c0 = g * cpg;
        double sum = 0.0;
        for (int ci = 0; ci < cpg; ++ci) {
            const float * p = x.data() + (size_t)(c0 + ci) * plane;
            for (size_t i = 0; i < plane; ++i) sum += p[i];
        }
        const double mean = sum / double(group_elems);
        double var_sum = 0.0;
        for (int ci = 0; ci < cpg; ++ci) {
            const float * p = x.data() + (size_t)(c0 + ci) * plane;
            for (size_t i = 0; i < plane; ++i) {
                const double d = p[i] - mean;
                var_sum += d * d;
            }
        }
        const float inv_std = (float)(1.0 / std::sqrt(var_sum / double(group_elems) + 1e-5));
        const float mean_f = (float)mean;
        for (int ci = 0; ci < cpg; ++ci) {
            const int ch = c0 + ci;
            const float scale = wt[ch] * inv_std;
            const float shift = bias[ch] - mean_f * scale;
            float * p = x.data() + (size_t)ch * plane;
            for (size_t i = 0; i < plane; ++i) p[i] = p[i] * scale + shift;
        }
    }
}

// Run one unidirectional LSTM sequence of length T with precomputed input projections
// `x_proj` [T, 4*H] (already including bias) and recurrence matrix `w_hh` [4*H, H].
// Writes hidden states [T, H] into `out_h` (stride `out_stride` per step).
static void run_lstm_seq(const float * x_proj, int T, int H, const float * w_hh, bool reverse, float * out_h,
                         int out_stride) {
    std::vector<float> h_prev((size_t)H, 0.0f);
    std::vector<float> c_prev((size_t)H, 0.0f);
    std::vector<float> gates((size_t)4 * H);

    for (int step = 0; step < T; ++step) {
        const int t = reverse ? (T - 1 - step) : step;
        const float * xp = x_proj + (size_t)t * 4 * H;
        for (int r = 0; r < 4 * H; ++r) {
            const float * wr = w_hh + (size_t)r * H;
            float acc = xp[r];
            for (int k = 0; k < H; ++k) acc += wr[k] * h_prev[k];
            gates[r] = acc;
        }
        float * dst = out_h + (size_t)t * out_stride;
        for (int j = 0; j < H; ++j) {
            const float ig = sigmoid_f(gates[j]);
            const float fg = sigmoid_f(gates[H + j]);
            const float gg = std::tanh(gates[2 * H + j]);
            const float og = sigmoid_f(gates[3 * H + j]);
            const float c_new = fg * c_prev[j] + ig * gg;
            const float h_new = og * std::tanh(c_new);
            c_prev[j] = c_new;
            h_prev[j] = h_new;
            dst[j] = h_new;
        }
    }
}

// Separable 2D BiLSTM along either X (horizontal rows, transpose=false) or Y (vertical cols, transpose=true).
static void apply_bilstm_2d(const BllaLayer & layer, const std::vector<float> & in, int h, int w, int n_threads,
                            std::vector<float> & out) {
    const int I = layer.in_ch;
    const int H = layer.hidden_size;
    const int O = 2 * H;
    const bool vertical = (layer.kind == LayerKind::BiLstmY);
    const int n_seq = vertical ? w : h;
    const int T = vertical ? h : w;
    const size_t plane = (size_t)h * w;

    out.assign((size_t)O * plane, 0.0f);

    auto worker = [&](int s_begin, int s_end) {
        std::vector<float> seq_in((size_t)T * I);
        std::vector<float> fwd_proj((size_t)T * 4 * H);
        std::vector<float> bwd_proj((size_t)T * 4 * H);
        std::vector<float> seq_out((size_t)T * O);

        for (int s = s_begin; s < s_end; ++s) {
            // Gather sequence [T, I]
            for (int t = 0; t < T; ++t) {
                const int yy = vertical ? t : s;
                const int xx = vertical ? s : t;
                const size_t pos = (size_t)yy * w + xx;
                float * dst = seq_in.data() + (size_t)t * I;
                for (int c = 0; c < I; ++c) dst[c] = in[(size_t)c * plane + pos];
            }
            // Project inputs for all timesteps at once
            for (int t = 0; t < T; ++t) {
                const float * xt = seq_in.data() + (size_t)t * I;
                core_cpu::linear_cpu(xt, fwd_proj.data() + (size_t)t * 4 * H, I, 4 * H, layer.fwd_w_ih.data(),
                                     layer.fwd_b.data());
                core_cpu::linear_cpu(xt, bwd_proj.data() + (size_t)t * 4 * H, I, 4 * H, layer.bwd_w_ih.data(),
                                     layer.bwd_b.data());
            }
            run_lstm_seq(fwd_proj.data(), T, H, layer.fwd_w_hh.data(), false, seq_out.data(), O);
            run_lstm_seq(bwd_proj.data(), T, H, layer.bwd_w_hh.data(), true, seq_out.data() + H, O);

            // Scatter [T, O] back into CHW layout
            for (int t = 0; t < T; ++t) {
                const int yy = vertical ? t : s;
                const int xx = vertical ? s : t;
                const size_t pos = (size_t)yy * w + xx;
                const float * src = seq_out.data() + (size_t)t * O;
                for (int c = 0; c < O; ++c) out[(size_t)c * plane + pos] = src[c];
            }
        }
    };

    const int threads = std::max(1, std::min(n_threads, n_seq));
    if (threads <= 1) {
        worker(0, n_seq);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t)threads);
        for (int ti = 0; ti < threads; ++ti) {
            const int s0 = n_seq * ti / threads;
            const int s1 = n_seq * (ti + 1) / threads;
            pool.emplace_back(worker, s0, s1);
        }
        for (auto & th : pool) th.join();
    }
}

// ---------------------------------------------------------------------------
// Polyline simplification (Ramer-Douglas-Peucker) & convex hull
// ---------------------------------------------------------------------------

static float point_seg_dist(const Point2f & p, const Point2f & a, const Point2f & b) {
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float len2 = dx * dx + dy * dy;
    if (len2 <= 1e-12f) {
        const float px = p.x - a.x, py = p.y - a.y;
        return std::sqrt(px * px + py * py);
    }
    const float t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0f, 1.0f);
    const float px = p.x - (a.x + t * dx), py = p.y - (a.y + t * dy);
    return std::sqrt(px * px + py * py);
}

static void rdp_rec(const std::vector<Point2f> & pts, size_t i0, size_t i1, float eps, std::vector<uint8_t> & keep) {
    if (i1 <= i0 + 1) return;
    float best_d = -1.0f;
    size_t best_i = i0;
    for (size_t i = i0 + 1; i < i1; ++i) {
        const float d = point_seg_dist(pts[i], pts[i0], pts[i1]);
        if (d > best_d) {
            best_d = d;
            best_i = i;
        }
    }
    if (best_d > eps) {
        keep[best_i] = 1;
        rdp_rec(pts, i0, best_i, eps, keep);
        rdp_rec(pts, best_i, i1, eps, keep);
    }
}

static std::vector<Point2f> rdp_simplify(const std::vector<Point2f> & pts, float eps) {
    if (pts.size() <= 2) return pts;
    std::vector<uint8_t> keep(pts.size(), 0);
    keep.front() = 1;
    keep.back() = 1;
    rdp_rec(pts, 0, pts.size() - 1, eps, keep);
    std::vector<Point2f> out;
    for (size_t i = 0; i < pts.size(); ++i)
        if (keep[i]) out.push_back(pts[i]);
    return out;
}

static std::vector<Point2f> convex_hull(std::vector<Point2f> pts) {
    if (pts.size() <= 3) return pts;
    std::sort(pts.begin(), pts.end(),
              [](const Point2f & a, const Point2f & b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    auto cross = [](const Point2f & o, const Point2f & a, const Point2f & b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    std::vector<Point2f> h;
    h.reserve(pts.size() * 2);
    for (const auto & p : pts) {
        while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), p) <= 0.0f) h.pop_back();
        h.push_back(p);
    }
    const size_t lower_sz = h.size();
    for (int i = (int)pts.size() - 2; i >= 0; --i) {
        while (h.size() > lower_sz && cross(h[h.size() - 2], h.back(), pts[(size_t)i]) <= 0.0f) h.pop_back();
        h.push_back(pts[(size_t)i]);
    }
    if (!h.empty()) h.pop_back();
    return h;
}

static bool point_in_bbox(float x, float y, const RegionOut & r) {
    return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1;
}

// Connected components (8-connected) on a binary mask [h, w]
static int connected_components_8(const std::vector<uint8_t> & mask, int h, int w, std::vector<int> & labels) {
    labels.assign((size_t)h * w, 0);
    int next_label = 0;
    std::queue<int> q;
    static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int dy[8] = { -1, -1, -1, 0, 0, 1, 1, 1 };

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int idx = y * w + x;
            if (!mask[(size_t)idx] || labels[(size_t)idx] != 0) continue;
            ++next_label;
            labels[(size_t)idx] = next_label;
            q.push(idx);
            while (!q.empty()) {
                const int cur = q.front();
                q.pop();
                const int cy = cur / w, cx = cur % w;
                for (int d = 0; d < 8; ++d) {
                    const int ny = cy + dy[d], nx = cx + dx[d];
                    if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                    const int ni = ny * w + nx;
                    if (mask[(size_t)ni] && labels[(size_t)ni] == 0) {
                        labels[(size_t)ni] = next_label;
                        q.push(ni);
                    }
                }
            }
        }
    }
    return next_label;
}

// ---------------------------------------------------------------------------
// Reading order of Kraken 7.3 (polygonal_reading_order): lines of a region stay
// together, and side-by-side blocks follow the text direction unless another
// block lies across them.
// ---------------------------------------------------------------------------

using Extent = ocr_reading_order::extent;
using ocr_reading_order::order_extents;

static Extent extent_of(const std::vector<Point2f> & pts) {
    Extent e{ pts[0].x, pts[0].y, pts[0].x, pts[0].y };
    for (const auto & p : pts) {
        e.x0 = std::min(e.x0, p.x);
        e.y0 = std::min(e.y0, p.y);
        e.x1 = std::max(e.x1, p.x);
        e.y1 = std::max(e.y1, p.y);
    }
    return e;
}

static Point2f polyline_middle(const std::vector<Point2f> & pts) {
    auto len = [&](size_t i) { return std::hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y); };
    float rest = 0.0f;
    for (size_t i = 0; i + 1 < pts.size(); ++i) rest += len(i);
    rest *= 0.5f;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const float l = len(i);
        if (rest <= l && l > 0.0f) {
            const float t = rest / l;
            return { pts[i].x + t * (pts[i + 1].x - pts[i].x), pts[i].y + t * (pts[i + 1].y - pts[i].y) };
        }
        rest -= l;
    }
    return pts.back();
}

static bool point_in_polygon(const Point2f & p, const std::vector<Point2f> & poly) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const Point2f &a = poly[i], &b = poly[j];
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
    }
    return in;
}

static std::vector<size_t> region_reading_order(const std::vector<LineOut> & lines,
                                                const std::vector<RegionOut> & regions, bool rtl) {
    std::vector<std::vector<size_t>> members(regions.size());
    std::vector<std::vector<size_t>> blocks; // what each top-level extent stands for
    std::vector<Extent> extents;
    for (size_t i = 0; i < lines.size(); ++i) {
        const Point2f mid = polyline_middle(lines[i].baseline);
        size_t r = 0;
        while (r < regions.size() && !point_in_polygon(mid, regions[r].polygon)) ++r;
        if (r < regions.size()) {
            members[r].push_back(i);
        } else {
            blocks.push_back({ i });
            extents.push_back(extent_of(lines[i].baseline));
        }
    }
    for (size_t r = 0; r < regions.size(); ++r) {
        if (members[r].empty()) continue;
        std::vector<Extent> inner;
        for (size_t i : members[r]) inner.push_back(extent_of(lines[i].baseline));
        std::vector<size_t> block;
        for (size_t k : order_extents(inner, rtl)) block.push_back(members[r][k]);
        blocks.push_back(std::move(block));
        extents.push_back(extent_of(regions[r].polygon));
    }
    std::vector<size_t> out;
    for (size_t b : order_extents(extents, rtl)) out.insert(out.end(), blocks[b].begin(), blocks[b].end());
    return out;
}

static std::string vectorize_to_json(const float * heatmap, int channels, int hm_h, int hm_w, int orig_w, int orig_h,
                                     int start_sep_idx, int end_sep_idx, int baseline_idx, int region_idx,
                                     float baseline_thresh, float region_thresh, bool rtl) {
    const float sx = float(orig_w) / float(std::max(1, hm_w));
    const float sy = float(orig_h) / float(std::max(1, hm_h));
    const size_t plane = (size_t)hm_h * hm_w;

    // 1. Vectorize text regions
    std::vector<RegionOut> regions;
    if (region_idx >= 0 && region_idx < channels) {
        const float * reg_map = heatmap + (size_t)region_idx * plane;
        std::vector<uint8_t> rmask(plane, 0);
        for (size_t i = 0; i < plane; ++i) rmask[i] = reg_map[i] >= region_thresh ? 1 : 0;
        std::vector<int> rlabels;
        const int n_reg = connected_components_8(rmask, hm_h, hm_w, rlabels);

        struct CompAgg {
            int count = 0;
            double score_sum = 0.0;
            int min_x = 1e9, min_y = 1e9, max_x = -1, max_y = -1;
            std::vector<Point2f> boundary_pts;
        };
        std::vector<CompAgg> aggs((size_t)n_reg + 1);
        for (int y = 0; y < hm_h; ++y) {
            for (int x = 0; x < hm_w; ++x) {
                const int lbl = rlabels[(size_t)y * hm_w + x];
                if (lbl <= 0) continue;
                auto & a = aggs[(size_t)lbl];
                ++a.count;
                a.score_sum += reg_map[(size_t)y * hm_w + x];
                a.min_x = std::min(a.min_x, x);
                a.min_y = std::min(a.min_y, y);
                a.max_x = std::max(a.max_x, x);
                a.max_y = std::max(a.max_y, y);
                // Keep perimeter pixels for compact convex hull
                const bool edge =
                    (x == 0 || x == hm_w - 1 || y == 0 || y == hm_h - 1 || rlabels[(size_t)y * hm_w + (x - 1)] != lbl ||
                     rlabels[(size_t)y * hm_w + (x + 1)] != lbl || rlabels[(size_t)(y - 1) * hm_w + x] != lbl ||
                     rlabels[(size_t)(y + 1) * hm_w + x] != lbl);
                if (edge) a.boundary_pts.push_back({ (x + 0.5f) * sx, (y + 0.5f) * sy });
            }
        }
        const int min_reg_pixels = std::max(8, (hm_h * hm_w) / 2000);
        for (int lbl = 1; lbl <= n_reg; ++lbl) {
            auto & a = aggs[(size_t)lbl];
            if (a.count < min_reg_pixels) continue;
            RegionOut r;
            r.type = "text";
            r.x0 = a.min_x * sx;
            r.y0 = a.min_y * sy;
            r.x1 = (a.max_x + 1) * sx;
            r.y1 = (a.max_y + 1) * sy;
            r.score = (float)(a.score_sum / a.count);
            r.polygon = convex_hull(std::move(a.boundary_pts));
            if (r.polygon.size() < 3) {
                r.polygon = { { r.x0, r.y0 }, { r.x1, r.y0 }, { r.x1, r.y1 }, { r.x0, r.y1 } };
            }
            regions.push_back(std::move(r));
        }
        // Order regions left-to-right (by column x0), then top-to-bottom
        std::sort(regions.begin(), regions.end(), [&](const RegionOut & a, const RegionOut & b) {
            const float x_overlap = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
            const float min_w = std::max(1.0f, std::min(a.x1 - a.x0, b.x1 - b.x0));
            if (x_overlap > 0.35f * min_w) return a.y0 < b.y0;
            return a.x0 < b.x0;
        });
        for (size_t i = 0; i < regions.size(); ++i) regions[i].id = "r" + std::to_string(i);
    }

    // 2. Vectorize baselines (split using start/end separator heatmaps)
    std::vector<LineOut> lines;
    if (baseline_idx >= 0 && baseline_idx < channels) {
        const float * bl_map = heatmap + (size_t)baseline_idx * plane;
        const float * st_map =
            (start_sep_idx >= 0 && start_sep_idx < channels) ? heatmap + (size_t)start_sep_idx * plane : nullptr;
        const float * en_map =
            (end_sep_idx >= 0 && end_sep_idx < channels) ? heatmap + (size_t)end_sep_idx * plane : nullptr;

        std::vector<uint8_t> bmask(plane, 0);
        for (size_t i = 0; i < plane; ++i) {
            const float sep = std::max(st_map ? st_map[i] : 0.0f, en_map ? en_map[i] : 0.0f);
            if (bl_map[i] >= baseline_thresh && sep < 0.5f) bmask[i] = 1;
        }
        std::vector<int> blabels;
        const int n_bl = connected_components_8(bmask, hm_h, hm_w, blabels);

        struct LineComp {
            int count = 0;
            double score_sum = 0.0;
            int min_x = 1e9, max_x = -1, min_y = 1e9, max_y = -1;
            std::vector<std::pair<int, int>> pixels;
        };
        std::vector<LineComp> comps((size_t)n_bl + 1);
        for (int y = 0; y < hm_h; ++y) {
            for (int x = 0; x < hm_w; ++x) {
                const int lbl = blabels[(size_t)y * hm_w + x];
                if (lbl <= 0) continue;
                auto & c = comps[(size_t)lbl];
                ++c.count;
                c.score_sum += bl_map[(size_t)y * hm_w + x];
                c.min_x = std::min(c.min_x, x);
                c.max_x = std::max(c.max_x, x);
                c.min_y = std::min(c.min_y, y);
                c.max_y = std::max(c.max_y, y);
                c.pixels.push_back({ x, y });
            }
        }

        const int min_span_x = std::max(3, hm_w / 100);
        for (int lbl = 1; lbl <= n_bl; ++lbl) {
            const auto & c = comps[(size_t)lbl];
            if (c.count < 4 || (c.max_x - c.min_x + 1) < min_span_x) continue;

            // Compute probability-weighted vertical centroid y(x) for each x in [min_x, max_x]
            const int span_w = c.max_x - c.min_x + 1;
            std::vector<double> wy_sum((size_t)span_w, 0.0), w_sum((size_t)span_w, 0.0);
            for (const auto & p : c.pixels) {
                const float prob = bl_map[(size_t)p.second * hm_w + p.first];
                const size_t xi = (size_t)(p.first - c.min_x);
                wy_sum[xi] += double(prob) * (p.second + 0.5);
                w_sum[xi] += double(prob);
            }
            std::vector<Point2f> raw_poly;
            raw_poly.reserve((size_t)span_w);
            for (int xi = 0; xi < span_w; ++xi) {
                if (w_sum[(size_t)xi] <= 0.0) continue;
                const float px = (c.min_x + xi + 0.5f) * sx;
                const float py = float(wy_sum[(size_t)xi] / w_sum[(size_t)xi]) * sy;
                raw_poly.push_back({ std::clamp(px, 0.0f, float(orig_w)), std::clamp(py, 0.0f, float(orig_h)) });
            }
            if (raw_poly.size() < 2) continue;
            auto simp = rdp_simplify(raw_poly, std::max(1.5f, 0.5f * sy));

            LineOut ln;
            ln.type = "default";
            ln.score = (float)(c.score_sum / c.count);
            ln.baseline = std::move(simp);
            ln.mid_x = 0.5f * (ln.baseline.front().x + ln.baseline.back().x);
            double my = 0.0;
            for (const auto & pt : ln.baseline) my += pt.y;
            ln.mid_y = float(my / ln.baseline.size());

            // Match enclosing region (if any)
            for (const auto & r : regions) {
                if (point_in_bbox(ln.mid_x, ln.mid_y, r)) {
                    ln.region_id = r.id;
                    break;
                }
            }
            lines.push_back(std::move(ln));
        }

        // 3. Column clustering + column-aware reading order (left-to-right columns, top-to-bottom within column)
        // Two lines belong to the same column if their horizontal intervals overlap >= 40% of the narrower line.
        std::vector<int> col_of(lines.size(), -1);
        struct ColSpan {
            float x0 = 0.0f, x1 = 0.0f;
            int count = 0;
        };
        std::vector<ColSpan> cols;
        // Seed columns in order of horizontal start
        std::vector<size_t> x_order(lines.size());
        std::iota(x_order.begin(), x_order.end(), 0);
        std::sort(x_order.begin(), x_order.end(),
                  [&](size_t a, size_t b) { return lines[a].baseline.front().x < lines[b].baseline.front().x; });
        for (size_t idx : x_order) {
            const float lx0 = lines[idx].baseline.front().x;
            const float lx1 = lines[idx].baseline.back().x;
            const float lw = std::max(1.0f, lx1 - lx0);
            int best_col = -1;
            float best_overlap = 0.0f;
            for (size_t ci = 0; ci < cols.size(); ++ci) {
                const float ov = std::min(lx1, cols[ci].x1) - std::max(lx0, cols[ci].x0);
                const float denom = std::min(lw, std::max(1.0f, cols[ci].x1 - cols[ci].x0));
                if (ov > 0.35f * denom && ov > best_overlap) {
                    best_overlap = ov;
                    best_col = (int)ci;
                }
            }
            if (best_col < 0) {
                best_col = (int)cols.size();
                cols.push_back({ lx0, lx1, 1 });
            } else {
                auto & cs = cols[(size_t)best_col];
                cs.x0 = (cs.x0 * cs.count + lx0) / (cs.count + 1);
                cs.x1 = (cs.x1 * cs.count + lx1) / (cs.count + 1);
                ++cs.count;
            }
            col_of[idx] = best_col;
        }
        // Renumber columns left-to-right by mean x0
        std::vector<int> col_order(cols.size());
        std::iota(col_order.begin(), col_order.end(), 0);
        std::sort(col_order.begin(), col_order.end(),
                  [&](int a, int b) { return cols[(size_t)a].x0 < cols[(size_t)b].x0; });
        std::vector<int> col_rank(cols.size(), 0);
        for (size_t r = 0; r < col_order.size(); ++r) col_rank[(size_t)col_order[r]] = (int)r;
        for (size_t i = 0; i < lines.size(); ++i) lines[i].column = col_rank[(size_t)col_of[i]];

        // Sort lines in reading order: column ascending, then mid_y ascending
        std::sort(lines.begin(), lines.end(), [](const LineOut & a, const LineOut & b) {
            if (a.column != b.column) return a.column < b.column;
            return a.mid_y < b.mid_y;
        });

        // 4. Estimate interline spacing per column and synthesize bounding band polygons
        // Medieval script band proportions: ~75% ascender height above baseline, ~25% descender below.
        const float default_spacing = std::max(16.0f, float(orig_h) / 36.0f);
        for (size_t i = 0; i < lines.size(); ++i) {
            float above_gap = -1.0f, below_gap = -1.0f;
            if (i > 0 && lines[i - 1].column == lines[i].column) {
                above_gap = std::max(8.0f, lines[i].mid_y - lines[i - 1].mid_y);
            }
            if (i + 1 < lines.size() && lines[i + 1].column == lines[i].column) {
                below_gap = std::max(8.0f, lines[i + 1].mid_y - lines[i].mid_y);
            }
            float spacing = default_spacing;
            if (above_gap > 0.0f && below_gap > 0.0f) {
                spacing = std::min(above_gap, below_gap);
            } else if (above_gap > 0.0f) {
                spacing = above_gap;
            } else if (below_gap > 0.0f) {
                spacing = below_gap;
            }
            spacing = std::clamp(spacing, 12.0f, float(orig_h) * 0.15f);
            const float asc = 0.78f * spacing;
            const float desc = 0.28f * spacing;

            auto & ln = lines[i];
            ln.id = "l" + std::to_string(i);
            ln.boundary.clear();
            ln.boundary.reserve(ln.baseline.size() * 2);
            float bx0 = 1e9f, by0 = 1e9f, bx1 = 0.0f, by1 = 0.0f;
            for (const auto & pt : ln.baseline) {
                const float x = std::clamp(pt.x, 0.0f, float(orig_w));
                const float y = std::clamp(pt.y - asc, 0.0f, float(orig_h));
                ln.boundary.push_back({ x, y });
                bx0 = std::min(bx0, x);
                by0 = std::min(by0, y);
                bx1 = std::max(bx1, x);
                by1 = std::max(by1, y);
            }
            for (int k = (int)ln.baseline.size() - 1; k >= 0; --k) {
                const auto & pt = ln.baseline[(size_t)k];
                const float x = std::clamp(pt.x, 0.0f, float(orig_w));
                const float y = std::clamp(pt.y + desc, 0.0f, float(orig_h));
                ln.boundary.push_back({ x, y });
                bx0 = std::min(bx0, x);
                by0 = std::min(by0, y);
                bx1 = std::max(bx1, x);
                by1 = std::max(by1, y);
            }
            ln.x0 = bx0;
            ln.y0 = by0;
            ln.x1 = bx1;
            ln.y1 = by1;
        }

        // The column order above stays the default for left-to-right pages.
        if (rtl || core_env::on("CRISPEMBED_BLLA_KRAKEN_ORDER")) {
            std::vector<LineOut> ordered;
            ordered.reserve(lines.size());
            for (size_t i : region_reading_order(lines, regions, rtl)) ordered.push_back(std::move(lines[i]));
            lines = std::move(ordered);
            for (size_t i = 0; i < lines.size(); ++i) {
                lines[i].id = "l" + std::to_string(i);
                if (rtl) lines[i].column = (int)cols.size() - 1 - lines[i].column;
            }
        }
    }

    // 5. Serialize to JSON
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    auto write_pts = [&](const std::vector<Point2f> & pts) {
        os << "[";
        for (size_t i = 0; i < pts.size(); ++i) {
            if (i) os << ",";
            os << "[" << pts[i].x << "," << pts[i].y << "]";
        }
        os << "]";
    };
    os << "{\"width\":" << orig_w << ",\"height\":" << orig_h << ",\"heatmap_width\":" << hm_w
       << ",\"heatmap_height\":" << hm_h << ",\"regions\":[";
    for (size_t i = 0; i < regions.size(); ++i) {
        const auto & r = regions[i];
        if (i) os << ",";
        os << "{\"id\":\"" << r.id << "\",\"type\":\"" << r.type << "\",\"bbox\":[" << r.x0 << "," << r.y0 << ","
           << r.x1 << "," << r.y1 << "],\"polygon\":";
        write_pts(r.polygon);
        os.precision(4);
        os << ",\"score\":" << r.score << "}";
        os.precision(2);
    }
    os << "],\"lines\":[";
    for (size_t i = 0; i < lines.size(); ++i) {
        const auto & l = lines[i];
        if (i) os << ",";
        os << "{\"id\":\"" << l.id << "\",\"type\":\"" << l.type << "\",\"region_id\":\"" << l.region_id
           << "\",\"column\":" << l.column << ",\"baseline\":";
        write_pts(l.baseline);
        os << ",\"boundary\":";
        write_pts(l.boundary);
        os << ",\"bbox\":[" << l.x0 << "," << l.y0 << "," << l.x1 << "," << l.y1 << "]";
        os.precision(4);
        os << ",\"score\":" << l.score << "}";
        os.precision(2);
    }
    os << "]}";
    return os.str();
}

} // namespace

struct kraken_blla_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    int n_threads = 1;
    int input_height = 1800;
    int input_channels = 3;
    int num_classes = 4;
    int start_sep_idx = 0;
    int end_sep_idx = 1;
    int baseline_idx = 2;
    int region_idx = 3;
    bool rtl = false;
    std::vector<BllaLayer> layers;
    std::vector<std::string> layer_names;

    std::vector<float> last_heatmap;
    int last_hm_c = 0;
    int last_hm_h = 0;
    int last_hm_w = 0;
    std::string last_json;
    std::string last_error;
};

static bool load_layer_weights(kraken_blla_context * ctx, const std::vector<std::string> & specs) {
    const auto & m = ctx->wl.tensors;
    ctx->layers.clear();
    ctx->layers.reserve(specs.size());

    for (const std::string & spec : specs) {
        const auto parts = split_colon(spec);
        if (parts.size() < 4) {
            ctx->last_error = "malformed blla.layer_specs entry: " + spec;
            return false;
        }
        BllaLayer layer;
        layer.index = std::atoi(parts[1].c_str());
        const std::string p = "blla.l" + std::to_string(layer.index) + ".";

        if (parts[0] == "conv") {
            if (parts.size() < 9) {
                ctx->last_error = "malformed conv spec: " + spec;
                return false;
            }
            layer.kind = LayerKind::Conv;
            layer.in_ch = std::atoi(parts[2].c_str());
            layer.out_ch = std::atoi(parts[3].c_str());
            layer.kh = std::atoi(parts[4].c_str());
            layer.kw = std::atoi(parts[5].c_str());
            layer.sh = std::atoi(parts[6].c_str());
            layer.sw = std::atoi(parts[7].c_str());
            layer.relu = (parts[8] == "relu");
            ggml_tensor * tw = core_gguf::try_get(m, (p + "w").c_str());
            ggml_tensor * tb = core_gguf::try_get(m, (p + "b").c_str());
            if (!tw || !tb) {
                ctx->last_error = "missing conv tensors for " + p;
                return false;
            }
            layer.w = core_cpu::to_f32(tw);
            layer.b = core_cpu::to_f32(tb);
        } else if (parts[0] == "gn") {
            layer.kind = LayerKind::GroupNorm;
            layer.num_groups = std::atoi(parts[2].c_str());
            layer.in_ch = layer.out_ch = std::atoi(parts[3].c_str());
            ggml_tensor * tw = core_gguf::try_get(m, (p + "w").c_str());
            ggml_tensor * tb = core_gguf::try_get(m, (p + "b").c_str());
            if (!tw || !tb) {
                ctx->last_error = "missing GroupNorm tensors for " + p;
                return false;
            }
            layer.w = core_cpu::to_f32(tw);
            layer.b = core_cpu::to_f32(tb);
        } else if (parts[0] == "bilstm_x" || parts[0] == "bilstm_y") {
            layer.kind = (parts[0] == "bilstm_x") ? LayerKind::BiLstmX : LayerKind::BiLstmY;
            layer.in_ch = std::atoi(parts[2].c_str());
            layer.hidden_size = std::atoi(parts[3].c_str());
            layer.out_ch = 2 * layer.hidden_size;
            auto get_req = [&](const std::string & suffix, std::vector<float> & dst) -> bool {
                ggml_tensor * t = core_gguf::try_get(m, (p + suffix).c_str());
                if (!t) {
                    ctx->last_error = "missing BiLSTM tensor " + p + suffix;
                    return false;
                }
                dst = core_cpu::to_f32(t);
                return true;
            };
            if (!get_req("fwd.w_ih", layer.fwd_w_ih) || !get_req("fwd.w_hh", layer.fwd_w_hh) ||
                !get_req("fwd.b", layer.fwd_b) || !get_req("bwd.w_ih", layer.bwd_w_ih) ||
                !get_req("bwd.w_hh", layer.bwd_w_hh) || !get_req("bwd.b", layer.bwd_b))
                return false;
        } else {
            ctx->last_error = "unsupported BLLA layer kind: " + parts[0];
            return false;
        }
        ctx->layers.push_back(std::move(layer));
    }
    return !ctx->layers.empty();
}

extern "C" kraken_blla_context * kraken_blla_init(const char * model_path, int n_threads) {
    if (core_env::explicitly_off("CRISPEMBED_KRAKEN_BLLA")) {
        fprintf(stderr, "kraken_blla: disabled via CRISPEMBED_KRAKEN_BLLA=0\n");
        return nullptr;
    }
    auto * ctx = new kraken_blla_context();
    ctx->n_threads = std::max(1, n_threads);
    // Allow NULL model_path for vectorize-only unit-test contexts.
    if (!model_path || !*model_path) {
        return ctx;
    }
    ctx->backend = ggml_backend_cpu_init();
    if (!ctx->backend) {
        delete ctx;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(ctx->backend, ctx->n_threads);

    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        kraken_blla_free(ctx);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "kraken_blla") {
        fprintf(stderr, "kraken_blla: expected architecture 'kraken_blla', got '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        kraken_blla_free(ctx);
        return nullptr;
    }
    ctx->input_height = (int)core_gguf::kv_u32(meta, "blla.input_height", 1800);
    ctx->input_channels = (int)core_gguf::kv_u32(meta, "blla.input_channels", 3);
    ctx->num_classes = (int)core_gguf::kv_u32(meta, "blla.num_classes", 4);
    ctx->start_sep_idx = (int)core_gguf::kv_u32(meta, "blla.start_sep_idx", 0);
    ctx->end_sep_idx = (int)core_gguf::kv_u32(meta, "blla.end_sep_idx", 1);
    ctx->baseline_idx = (int)core_gguf::kv_u32(meta, "blla.baseline_idx", 2);
    ctx->region_idx = (int)core_gguf::kv_u32(meta, "blla.region_idx", 3);
    const auto specs = core_gguf::kv_str_array(meta, "blla.layer_specs");
    ctx->layer_names = core_gguf::kv_str_array(meta, "blla.layer_names");
    core_gguf::free_metadata(meta);

    if (specs.empty() || !core_gguf::load_weights(model_path, ctx->backend, "kraken_blla", ctx->wl) ||
        !load_layer_weights(ctx, specs)) {
        fprintf(stderr, "kraken_blla: failed to load model %s: %s\n", model_path, ctx->last_error.c_str());
        kraken_blla_free(ctx);
        return nullptr;
    }
    while (ctx->layer_names.size() < ctx->layers.size()) {
        ctx->layer_names.push_back("layer" + std::to_string(ctx->layer_names.size()));
    }
    return ctx;
}

extern "C" void kraken_blla_free(kraken_blla_context * ctx) {
    if (!ctx) return;
    core_gguf::free_weights(ctx->wl);
    if (ctx->backend) ggml_backend_free(ctx->backend);
    delete ctx;
}

static void blla_layer_forward(kraken_blla_context * ctx, const BllaLayer & layer, std::vector<float> & x, int & cur_c,
                               int & cur_h, int & cur_w, std::vector<float> & y) {
    if (layer.kind == LayerKind::Conv) {
        const int ph = layer.kh / 2;
        const int pw = layer.kw / 2;
        const int oh = (cur_h + 2 * ph - layer.kh) / layer.sh + 1;
        const int ow = (cur_w + 2 * pw - layer.kw) / layer.sw + 1;
        y.assign((size_t)layer.out_ch * oh * ow, 0.0f);
        if (ph == pw && layer.sh == layer.sw) {
            core_cpu::conv2d_cpu(x.data(), y.data(), layer.w.data(), layer.b.data(), cur_c, layer.out_ch, cur_h, cur_w,
                                 layer.kh, layer.kw, layer.sh, ph, 1);
        } else {
            // General fallback for asymmetric kernels/strides
            for (int oc = 0; oc < layer.out_ch; ++oc)
                for (int oy = 0; oy < oh; ++oy)
                    for (int ox = 0; ox < ow; ++ox) {
                        float sum = layer.b[(size_t)oc];
                        for (int ic = 0; ic < cur_c; ++ic)
                            for (int ky = 0; ky < layer.kh; ++ky)
                                for (int kx = 0; kx < layer.kw; ++kx) {
                                    const int iy = oy * layer.sh + ky - ph;
                                    const int ix = ox * layer.sw + kx - pw;
                                    if (iy >= 0 && iy < cur_h && ix >= 0 && ix < cur_w) {
                                        sum += x[(size_t)ic * cur_h * cur_w + (size_t)iy * cur_w + ix] *
                                               layer.w[((size_t)oc * cur_c + ic) * layer.kh * layer.kw +
                                                       (size_t)ky * layer.kw + kx];
                                    }
                                }
                        y[(size_t)oc * oh * ow + (size_t)oy * ow + ox] = sum;
                    }
        }
        if (layer.relu) {
            for (float & v : y) v = std::max(0.0f, v);
        }
        x.swap(y);
        cur_c = layer.out_ch;
        cur_h = oh;
        cur_w = ow;
    } else if (layer.kind == LayerKind::GroupNorm) {
        apply_group_norm(x, cur_c, cur_h, cur_w, layer.num_groups, layer.w, layer.b);
    } else {
        apply_bilstm_2d(layer, x, cur_h, cur_w, ctx->n_threads, y);
        x.swap(y);
        cur_c = layer.out_ch;
    }
}

extern "C" const char * kraken_blla_segment(kraken_blla_context * ctx, const uint8_t * pixels, int width, int height,
                                            int channels, float baseline_threshold, float region_threshold) {
    if (!ctx) return nullptr;
    ctx->last_error.clear();
    if (!pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) {
        ctx->last_error = "invalid image arguments";
        return nullptr;
    }
    if (ctx->layers.empty()) {
        ctx->last_error = "no BLLA model weights loaded";
        return nullptr;
    }

    int target_h = ctx->input_height;
    if (const char * h_env = std::getenv("CRISPEMBED_BLLA_MAX_HEIGHT")) {
        const int hv = std::atoi(h_env);
        if (hv > 0) target_h = hv;
    }

    core_cpu::conv2d_prefs_scope conv_prefs(/*mk=*/true, ctx->n_threads);

    std::vector<float> x;
    int cur_h = 0, cur_w = 0;
    preprocess_blla(pixels, width, height, channels, target_h, ctx->input_channels, x, cur_h, cur_w);
    int cur_c = ctx->input_channels;

    std::vector<float> y;
    for (const auto & layer : ctx->layers) {
        blla_layer_forward(ctx, layer, x, cur_c, cur_h, cur_w, y);
    }

    // Apply sigmoid to produce [C, cur_h, cur_w] probability heatmaps.
    // Since Kraken's F.interpolate(o, size=scal_im.shape) uses nearest-neighbor
    // interpolation before sigmoid, applying sigmoid at 1/4 resolution is
    // pointwise identical to sigmoid(nearest_upsample(o)).
    for (float & v : x) v = sigmoid_f(v);

    ctx->last_heatmap = std::move(x);
    ctx->last_hm_c = cur_c;
    ctx->last_hm_h = cur_h;
    ctx->last_hm_w = cur_w;

    const float bl_t = baseline_threshold > 0.0f ? baseline_threshold : 0.30f;
    const float rg_t = region_threshold > 0.0f ? region_threshold : 0.50f;
    ctx->last_json = vectorize_to_json(ctx->last_heatmap.data(), cur_c, cur_h, cur_w, width, height, ctx->start_sep_idx,
                                       ctx->end_sep_idx, ctx->baseline_idx, ctx->region_idx, bl_t, rg_t, ctx->rtl);
    return ctx->last_json.c_str();
}

// Stage-by-stage parity harness against a reference archive written by
// tools/dump_kraken_blla_reference.py (real kraken 7 TorchVGSL intermediates).
// Compares the preprocessed RGB canvas, every VGSL layer output (conv/GN/LSTM,
// final logits) with the 0.999 per-row cosine gate, and the class-map argmax.
extern "C" int kraken_blla_diff(kraken_blla_context * ctx, const char * ref_path, const uint8_t * pixels, int width,
                                int height, int channels) {
    if (!ctx || !ref_path || !pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4))
        return 1;
    if (ctx->layers.empty()) return 1;

    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;

    int failures = 0;
    // Row-cosine gate with the same dead-ReLU allowance as the Muharaf diff:
    // rows where both sides are below kDegenerateRowNorm carry no direction
    // (F16 weights can leave a ReLU output at ~0 on one side and exactly 0 on
    // the other) and are checked by absolute error instead.
    constexpr double kDegenerateRowNorm = 2e-3;
    constexpr float kDegenerateRowAbs = 2e-3f;
    auto check = [&](const std::string & name, const float * data, size_t n, int row_dim = -1) {
        if (!ref.has(name)) {
            fprintf(stderr, "kraken-blla-diff: reference is missing '%s'\n", name.c_str());
            failures++;
            return;
        }
        auto rv = ref.get_f32(name);
        if (rv.second != n) {
            fprintf(stderr, "kraken-blla-diff: %s size mismatch mine=%zu ref=%zu\n", name.c_str(), n, rv.second);
            failures++;
            return;
        }
        auto report = ref.compare(name, data, n, row_dim);
        bool pass = report.is_pass(0.999f);
        float cos_min = report.cos_min;
        if (!pass) {
            auto shape = ref.shape(name);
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
        printf("%-20s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", name.c_str(),
               cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };

    int target_h = ctx->input_height;
    if (const char * h_env = std::getenv("CRISPEMBED_BLLA_MAX_HEIGHT")) {
        const int hv = std::atoi(h_env);
        if (hv > 0) target_h = hv;
    }

    core_cpu::conv2d_prefs_scope conv_prefs(/*mk=*/true, ctx->n_threads);

    std::vector<float> x;
    int cur_h = 0, cur_w = 0;
    preprocess_blla(pixels, width, height, channels, target_h, ctx->input_channels, x, cur_h, cur_w);
    int cur_c = ctx->input_channels;
    check("input_canvas", x.data(), x.size());

    std::vector<float> y;
    for (size_t i = 0; i < ctx->layers.size(); ++i) {
        blla_layer_forward(ctx, ctx->layers[i], x, cur_c, cur_h, cur_w, y);
        const std::string name = i < ctx->layer_names.size() ? ctx->layer_names[i] : ("layer" + std::to_string(i));
        check(name, x.data(), x.size());
    }

    // Class-map argmax identity on the final pre-sigmoid logits [C, H, W].
    if (!ctx->layers.empty()) {
        const std::string last_name = ctx->layer_names.size() >= ctx->layers.size() && !ctx->layer_names.empty()
                                          ? ctx->layer_names[ctx->layers.size() - 1]
                                          : ("layer" + std::to_string(ctx->layers.size() - 1));
        auto ref_logits = ref.get_f32(last_name);
        if (ref_logits.first && ref_logits.second == x.size() && cur_c > 0) {
            const size_t plane = (size_t)cur_h * cur_w;
            size_t mismatches = 0;
            for (size_t pos = 0; pos < plane; ++pos) {
                int ma = 0, mb = 0;
                for (int k = 1; k < cur_c; ++k) {
                    if (x[(size_t)k * plane + pos] > x[(size_t)ma * plane + pos]) ma = k;
                    if (ref_logits.first[(size_t)k * plane + pos] > ref_logits.first[(size_t)mb * plane + pos]) mb = k;
                }
                if (ma != mb) ++mismatches;
            }
            const bool pass = mismatches == 0;
            printf("class_argmax         mismatches=%zu/%zu %s\n", mismatches, plane, pass ? "PASS" : "FAIL");
            if (!pass) failures++;
        } else {
            fprintf(stderr, "kraken-blla-diff: missing/size-mismatched logits reference '%s'\n", last_name.c_str());
            failures++;
        }
    }
    return failures;
}

extern "C" void kraken_blla_set_right_to_left(kraken_blla_context * ctx, int right_to_left) {
    if (ctx) ctx->rtl = right_to_left != 0;
}

extern "C" const float * kraken_blla_heatmap(const kraken_blla_context * ctx, int * out_c, int * out_h, int * out_w) {
    if (!ctx || ctx->last_heatmap.empty()) {
        if (out_c) *out_c = 0;
        if (out_h) *out_h = 0;
        if (out_w) *out_w = 0;
        return nullptr;
    }
    if (out_c) *out_c = ctx->last_hm_c;
    if (out_h) *out_h = ctx->last_hm_h;
    if (out_w) *out_w = ctx->last_hm_w;
    return ctx->last_heatmap.data();
}

extern "C" const char * kraken_blla_vectorize_heatmap(kraken_blla_context * ctx, const float * heatmap, int channels,
                                                      int hm_h, int hm_w, int orig_w, int orig_h,
                                                      float baseline_threshold, float region_threshold) {
    if (!ctx || !heatmap || channels <= 0 || hm_h <= 0 || hm_w <= 0 || orig_w <= 0 || orig_h <= 0) return nullptr;
    const float bl_t = baseline_threshold > 0.0f ? baseline_threshold : 0.30f;
    const float rg_t = region_threshold > 0.0f ? region_threshold : 0.50f;
    ctx->last_json = vectorize_to_json(heatmap, channels, hm_h, hm_w, orig_w, orig_h, ctx->start_sep_idx,
                                       ctx->end_sep_idx, ctx->baseline_idx, ctx->region_idx, bl_t, rg_t, ctx->rtl);
    return ctx->last_json.c_str();
}

extern "C" const char * kraken_blla_last_error(const kraken_blla_context * ctx) {
    return ctx ? ctx->last_error.c_str() : "null context";
}
