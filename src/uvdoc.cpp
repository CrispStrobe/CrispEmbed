// UVDoc / HeOCR flatten-uvdoc v1.0 runtime (page-level helper, MIT).
// Native ggml port of the heocr-flatten-uvdoc ONNX graph (UVDocnet num_filter=32,
// kernel_size=5, weights dequantized from int8 per output channel):
//   head 5x5 s2 x2 -> 32ch; layer1 3 residual blocks (32ch); layer2 downsample +
//   4 blocks (64ch); layer3 downsample + 6 blocks (128ch); six dilated 3x3
//   bridge branches (1, 2, 5, 8-3-2, 12-7-4, 18-12-6) concatenated to 768ch ->
//   1x1 to 128 -> reflect-pad 2 -> 5x5 to 32 -> PRelu -> reflect-pad 2 ->
//   5x5 to 2 -> grid [2,45,31].
// Preprocessing mirrors heocr.ocr.flatsheet (Pillow RGB bilinear resize to
// 488x712, /255); post-processing mirrors Flattener: pixel grid, bend angle,
// AROUND edge extrapolation and the MESH bicubic flatten.

#include "uvdoc.h"

#include "crispembed_diff.h"

#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int kInW = 488;
constexpr int kInH = 712;
constexpr int kGridRows = 45;
constexpr int kGridCols = 31;
constexpr int kAroundRows = 4;
constexpr int kAroundCols = 3;
constexpr int kEdgeSteps = 4;
constexpr float kBentDeg = 7.5f;

constexpr int kPrecisionBits = 22;
constexpr int kPrecisionScale = 1 << kPrecisionBits;

struct pillow_coeffs {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int> kk;
};

inline double pillow_filter(double x) {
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
            const double arg = (x + xmin - center + 0.5) * ss;
            const double w = pillow_filter(arg);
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

std::vector<uint8_t> pillow_resize_bilinear(const uint8_t * src, int w, int h, int dst_w, int dst_h) {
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

const float * to_f32(const ggml_tensor * t, std::vector<float> & buf) {
    const int64_t n = ggml_nelements(t);
    buf.resize((size_t)n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, (size_t)n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t)n);
        ggml_backend_tensor_get(t, tmp.data(), 0, (size_t)n * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < n; i++) buf[(size_t)i] = ggml_fp16_to_fp32(tmp[(size_t)i]);
    } else {
        const size_t raw_sz = ggml_nbytes(t);
        std::vector<uint8_t> raw(raw_sz);
        ggml_backend_tensor_get(t, raw.data(), 0, raw_sz);
        const auto * traits = ggml_get_type_traits(t->type);
        if (traits && traits->to_float)
            traits->to_float(raw.data(), buf.data(), n);
        else
            memset(buf.data(), 0, (size_t)n * sizeof(float));
    }
    return buf.data();
}

inline int py_round(double x) {
    return (int)std::nearbyint(x);
}

// 68b... UVDoc topology helpers ------------------------------------------------
struct conv_spec {
    std::string prefix;
    int k;
    int ic;
    int oc;
};

std::vector<conv_spec> topo_convs() {
    std::vector<conv_spec> v;
    v.push_back({ "head.0", 5, 3, 32 });
    v.push_back({ "head.1", 5, 32, 32 });
    for (int b = 0; b < 3; b++) {
        std::string p = "layer1." + std::to_string(b) + ".";
        v.push_back({ p + "conv1", 5, 32, 32 });
        v.push_back({ p + "conv2", 5, 32, 32 });
    }
    v.push_back({ "layer2.downsample", 5, 32, 64 });
    for (int b = 0; b < 4; b++) {
        std::string p = "layer2." + std::to_string(b) + ".";
        v.push_back({ p + "conv1", 5, b == 0 ? 32 : 64, 64 });
        v.push_back({ p + "conv2", 5, 64, 64 });
    }
    v.push_back({ "layer3.downsample", 5, 64, 128 });
    for (int b = 0; b < 6; b++) {
        std::string p = "layer3." + std::to_string(b) + ".";
        v.push_back({ p + "conv1", 5, b == 0 ? 64 : 128, 128 });
        v.push_back({ p + "conv2", 5, 128, 128 });
    }
    const char * bridges[][4] = {
        { "bridge.1.0", nullptr, nullptr, nullptr },           { "bridge.2.0", nullptr, nullptr, nullptr },
        { "bridge.3.0", nullptr, nullptr, nullptr },           { "bridge.4.0", "bridge.4.1", "bridge.4.2", nullptr },
        { "bridge.5.0", "bridge.5.1", "bridge.5.2", nullptr }, { "bridge.6.0", "bridge.6.1", "bridge.6.2", nullptr },
    };
    for (const auto & row : bridges)
        for (int j = 0; j < 3; j++)
            if (row[j]) v.push_back({ row[j], 3, 128, 128 });
    v.push_back({ "bridge_concat", 1, 768, 128 });
    v.push_back({ "out.0", 5, 128, 32 });
    v.push_back({ "out.3", 5, 32, 2 });
    return v;
}

// Resample helpers for flattening -------------------------------------------
inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float cubic_weight(float x) {
    x = std::fabs(x);
    const float a = -0.5f;
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

inline float sample_bicubic(const uint8_t * plane, int w, int h, float sx, float sy) {
    const int ix = (int)std::floor(sx);
    const int iy = (int)std::floor(sy);
    float out = 0.0f;
    for (int j = -1; j <= 2; j++) {
        const float wy = cubic_weight(sy - (float)(iy + j));
        const int yy = std::min(std::max(iy + j, 0), h - 1);
        for (int i = -1; i <= 2; i++) {
            const float wx = cubic_weight(sx - (float)(ix + i));
            const int xx = std::min(std::max(ix + i, 0), w - 1);
            out += (float)plane[(size_t)yy * w + xx] * wx * wy;
        }
    }
    return clampf(out, 0.0f, 255.0f);
}

} // namespace

struct uvdoc_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;

    ggml_tensor * input = nullptr;
    ggml_tensor * t_grid = nullptr;

    struct weight {
        ggml_tensor * w = nullptr;
        ggml_tensor * b = nullptr;
        int k = 0, ic = 0, oc = 0;
    };
    std::unordered_map<std::string, weight> weights;
    float prelu_slope = 0.0f;

    float bent_deg = kBentDeg;

    std::vector<float> last_input;       // NCHW [3,712,488]
    std::vector<float> last_grid_raw;    // [2,45,31] channel-major
    std::vector<float> last_grid_xy;     // [rows,cols,2] in [-1,1]
    std::vector<float> last_grid_pixels; // [rows,cols,2] source pixels
    int last_width = 0;
    int last_height = 0;
    int last_channels = 0;
    uvdoc_timing last_timing = {};
};

namespace {

ggml_tensor * req(uvdoc_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "uvdoc");
}

ggml_tensor * conv_layer(uvdoc_context * c, ggml_context * g, ggml_tensor * x, const std::string & prefix, int stride,
                         int dil, int pad, bool relu, const std::string & stage) {
    auto it = c->weights.find(prefix);
    if (it == c->weights.end()) return nullptr;
    const uvdoc_context::weight & w = it->second;
    ggml_tensor * y = ggml_conv_2d(g, w.w, x, stride, stride, pad, pad, dil, dil);
    y = ggml_add(g, y, ggml_reshape_4d(g, w.b, 1, 1, w.oc, 1));
    if (relu) y = ggml_relu(g, y);
    if (!stage.empty()) {
        ggml_set_name(y, ("uvdoc." + stage).c_str());
        ggml_set_output(y);
    }
    return y;
}

ggml_tensor * pad_reflect_2d(ggml_context * g, ggml_tensor * x, int pw, int ph) {
    const int W = (int)x->ne[0], H = (int)x->ne[1], C = (int)x->ne[2];
    auto col = [&](int j) {
        return ggml_cont(g, ggml_view_3d(g, x, 1, H, C, x->nb[1], x->nb[2], (size_t)j * x->nb[0]));
    };
    if (pw > 0) {
        ggml_tensor * y = nullptr;
        for (int k = pw; k >= 1; k--) y = y ? ggml_concat(g, y, col(k), 0) : col(k);
        y = y ? ggml_concat(g, y, x, 0) : x;
        for (int k = 0; k < pw; k++) y = ggml_concat(g, y, col(W - 2 - k), 0);
        x = ggml_cont(g, y);
    }
    if (ph > 0) {
        const int W2 = (int)x->ne[0];
        auto row = [&](int i) {
            return ggml_cont(g, ggml_view_3d(g, x, W2, 1, C, x->nb[1], x->nb[2], (size_t)i * x->nb[1]));
        };
        ggml_tensor * y = nullptr;
        for (int k = ph; k >= 1; k--) y = y ? ggml_concat(g, y, row(k), 1) : row(k);
        y = y ? ggml_concat(g, y, x, 1) : x;
        for (int k = 0; k < ph; k++) y = ggml_concat(g, y, row(H - 2 - k), 1);
        x = ggml_cont(g, y);
    }
    return x;
}

bool build_graph(uvdoc_context * c) {
    ggml_init_params ip = { 256ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;
    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, kInW, kInH, 3, 1);
    ggml_set_name(c->input, "uvdoc.input_image");
    ggml_set_input(c->input);

    auto C = [&](ggml_tensor * x, const std::string & prefix, int stride, int dil, int pad, bool relu,
                 const std::string & stage) { return conv_layer(c, g, x, prefix, stride, dil, pad, relu, stage); };

    ggml_tensor * x = c->input;
    x = C(x, "head.0", 2, 1, 2, true, "head.0");
    x = C(x, "head.1", 2, 1, 2, true, "head.1");
    if (!x) return false;
    for (int b = 0; b < 3; b++) {
        const std::string p = "layer1." + std::to_string(b) + ".";
        const int d = b == 0 ? 1 : 3;
        const int pad = b == 0 ? 2 : 6;
        ggml_tensor * c1 = C(x, p + "conv1", 1, d, pad, true, "layer1." + std::to_string(b) + ".conv1");
        if (!c1) return false;
        ggml_tensor * c2 = C(c1, p + "conv2", 1, d, pad, false, "layer1." + std::to_string(b) + ".conv2");
        if (!c2) return false;
        ggml_tensor * out = ggml_relu(g, ggml_add(g, c2, x));
        ggml_set_name(out, ("uvdoc.layer1." + std::to_string(b) + ".out").c_str());
        ggml_set_output(out);
        x = out;
    }
    {
        ggml_tensor * ds = C(x, "layer2.downsample", 2, 1, 2, false, "layer2.downsample");
        if (!ds) return false;
        for (int b = 0; b < 4; b++) {
            const std::string p = "layer2." + std::to_string(b) + ".";
            const int d = b == 0 ? 1 : 3;
            const int pad = b == 0 ? 2 : 6;
            const int stride = b == 0 ? 2 : 1;
            ggml_tensor * c1 = C(x, p + "conv1", stride, d, pad, true, "layer2." + std::to_string(b) + ".conv1");
            if (!c1) return false;
            ggml_tensor * c2 = C(c1, p + "conv2", 1, d, pad, false, "layer2." + std::to_string(b) + ".conv2");
            if (!c2) return false;
            ggml_tensor * skip = b == 0 ? ds : x;
            ggml_tensor * out = ggml_relu(g, ggml_add(g, c2, skip));
            ggml_set_name(out, ("uvdoc.layer2." + std::to_string(b) + ".out").c_str());
            ggml_set_output(out);
            x = out;
        }
    }
    {
        ggml_tensor * ds = C(x, "layer3.downsample", 2, 1, 2, false, "layer3.downsample");
        if (!ds) return false;
        for (int b = 0; b < 6; b++) {
            const std::string p = "layer3." + std::to_string(b) + ".";
            const int d = b == 0 ? 1 : 3;
            const int pad = b == 0 ? 2 : 6;
            const int stride = b == 0 ? 2 : 1;
            ggml_tensor * c1 = C(x, p + "conv1", stride, d, pad, true, "layer3." + std::to_string(b) + ".conv1");
            if (!c1) return false;
            ggml_tensor * c2 = C(c1, p + "conv2", 1, d, pad, false, "layer3." + std::to_string(b) + ".conv2");
            if (!c2) return false;
            ggml_tensor * skip = b == 0 ? ds : x;
            ggml_tensor * out = ggml_relu(g, ggml_add(g, c2, skip));
            ggml_set_name(out, ("uvdoc.layer3." + std::to_string(b) + ".out").c_str());
            ggml_set_output(out);
            x = out;
        }
    }
    ggml_tensor * l3 = x;
    auto bridge = [&](int k, int j, int dil) -> ggml_tensor * {
        const std::string p = "bridge." + std::to_string(k) + "." + std::to_string(j);
        return C(l3, p, 1, dil, dil, true, p);
    };
    ggml_tensor * b1 = bridge(1, 0, 1);
    ggml_tensor * b2 = bridge(2, 0, 2);
    ggml_tensor * b3 = bridge(3, 0, 5);
    ggml_tensor * b4a = bridge(4, 0, 8);
    if (!b4a) return false;
    ggml_tensor * b4b = C(b4a, "bridge.4.1", 1, 3, 3, true, "bridge.4.1");
    if (!b4b) return false;
    ggml_tensor * b4 = C(b4b, "bridge.4.2", 1, 2, 2, true, "bridge.4.2");
    ggml_tensor * b5a = bridge(5, 0, 12);
    if (!b5a) return false;
    ggml_tensor * b5b = C(b5a, "bridge.5.1", 1, 7, 7, true, "bridge.5.1");
    if (!b5b) return false;
    ggml_tensor * b5 = C(b5b, "bridge.5.2", 1, 4, 4, true, "bridge.5.2");
    ggml_tensor * b6a = bridge(6, 0, 18);
    if (!b6a) return false;
    ggml_tensor * b6b = C(b6a, "bridge.6.1", 1, 12, 12, true, "bridge.6.1");
    if (!b6b) return false;
    ggml_tensor * b6 = C(b6b, "bridge.6.2", 1, 6, 6, true, "bridge.6.2");
    if (!b1 || !b2 || !b3 || !b4 || !b5 || !b6) return false;
    ggml_tensor * cat = ggml_concat(g, b1, b2, 2);
    cat = ggml_concat(g, cat, b3, 2);
    cat = ggml_concat(g, cat, b4, 2);
    cat = ggml_concat(g, cat, b5, 2);
    cat = ggml_concat(g, cat, b6, 2);
    cat = ggml_cont(g, cat);
    x = C(cat, "bridge_concat", 1, 1, 0, true, "bridge_concat");
    if (!x) return false;
    x = pad_reflect_2d(g, x, 2, 2);
    x = C(x, "out.0", 1, 1, 0, false, "out.0");
    if (!x) return false;
    // PRelu with a single scalar slope: relu(x) + slope * (x - relu(x)).
    {
        ggml_tensor * pos = ggml_relu(g, x);
        ggml_tensor * neg = ggml_sub(g, x, pos);
        ggml_tensor * y = ggml_add(g, pos, ggml_scale(g, neg, c->prelu_slope));
        ggml_set_name(y, "uvdoc.out.0.prelu");
        ggml_set_output(y);
        x = y;
    }
    x = pad_reflect_2d(g, x, 2, 2);
    x = C(x, "out.3", 1, 1, 0, false, "grid");
    if (!x) return false;
    c->t_grid = x;
    c->graph = ggml_new_graph_custom(g, 8192, false);
    ggml_build_forward_expand(c->graph, c->t_grid);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    return true;
}

bool prep_input(uvdoc_context * c, const uint8_t * pixels, int w, int h, int ch, std::vector<uint8_t> & rgb_resized) {
    // PIL convert("RGB"): replicate grey, drop alpha.
    const size_t n = (size_t)w * h;
    std::vector<uint8_t> planes[3];
    for (int k = 0; k < 3; k++) planes[k].resize(n);
    for (size_t i = 0; i < n; i++) {
        const uint8_t * px = pixels + i * (size_t)ch;
        if (ch == 1) {
            planes[0][i] = planes[1][i] = planes[2][i] = px[0];
        } else {
            planes[0][i] = px[0];
            planes[1][i] = px[1];
            planes[2][i] = px[2];
        }
    }
    rgb_resized.assign((size_t)3 * kInW * kInH, 0);
    for (int k = 0; k < 3; k++) {
        std::vector<uint8_t> r = pillow_resize_bilinear(planes[k].data(), w, h, kInW, kInH);
        memcpy(rgb_resized.data() + (size_t)k * kInW * kInH, r.data(), r.size());
    }
    c->last_input.assign((size_t)3 * kInW * kInH, 0.0f);
    for (size_t i = 0; i < c->last_input.size(); i++) c->last_input[i] = (float)rgb_resized[i] / 255.0f;
    return true;
}

bool run_grid(uvdoc_context * c, const uint8_t * pixels, int w, int h, int ch) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> rgb;
    if (!prep_input(c, pixels, w, h, ch, rgb)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(c->input, c->last_input.data(), 0, c->last_input.size() * sizeof(float));
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    c->last_grid_raw.assign((size_t)2 * kGridRows * kGridCols, 0.0f);
    ggml_backend_tensor_get(c->t_grid, c->last_grid_raw.data(), 0, c->last_grid_raw.size() * sizeof(float));
    c->last_grid_xy.assign((size_t)kGridRows * kGridCols * 2, 0.0f);
    c->last_grid_pixels.assign((size_t)kGridRows * kGridCols * 2, 0.0f);
    for (int r = 0; r < kGridRows; r++) {
        for (int cc = 0; cc < kGridCols; cc++) {
            const float gx = c->last_grid_raw[(size_t)r * kGridCols + cc];
            const float gy = c->last_grid_raw[(size_t)kGridRows * kGridCols + (size_t)r * kGridCols + cc];
            const size_t idx = ((size_t)r * kGridCols + cc) * 2;
            c->last_grid_xy[idx] = gx;
            c->last_grid_xy[idx + 1] = gy;
            c->last_grid_pixels[idx] = (gx + 1.0f) * 0.5f * (float)(w - 1);
            c->last_grid_pixels[idx + 1] = (gy + 1.0f) * 0.5f * (float)(h - 1);
        }
    }
    c->last_width = w;
    c->last_height = h;
    c->last_channels = ch;
    const auto t2 = std::chrono::steady_clock::now();
    c->last_timing.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    c->last_timing.graph_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    c->last_timing.post_ms = 0.0;
    c->last_timing.total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    return true;
}

double percentile_linear(std::vector<double> & v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double h = (double)(v.size() - 1) * q / 100.0;
    const size_t lo = (size_t)std::floor(h);
    const size_t hi = (size_t)std::ceil(h);
    const double frac = h - (double)lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double bend_deg_impl(const float * grid_xy, int rows, int cols) {
    // step = diff(grid, axis=1); angles in degrees; three-step groups mean;
    // 3/97 percentile spread.
    const int nsteps = cols - 1;
    const int ngroups = nsteps / 3;
    if (ngroups <= 0) return 0.0;
    std::vector<double> angles;
    angles.reserve((size_t)rows * ngroups);
    const double rad2deg = 57.29577951308232;
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < ngroups; g++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) {
                const int c = g * 3 + k;
                const float dx = grid_xy[((size_t)r * cols + c + 1) * 2] - grid_xy[((size_t)r * cols + c) * 2];
                const float dy = grid_xy[((size_t)r * cols + c + 1) * 2 + 1] - grid_xy[((size_t)r * cols + c) * 2 + 1];
                sum += std::atan2((double)dy, (double)dx) * rad2deg;
            }
            angles.push_back(sum / 3.0);
        }
    }
    const double lo = percentile_linear(angles, 3.0);
    const double hi = percentile_linear(angles, 97.0);
    return hi - lo;
}

std::vector<float> around_impl(const float * grid_xy, int rows, int cols, int ar, int ac, int edge, int * out_rows,
                               int * out_cols) {
    const int R = rows + 2 * ar;
    const int C = cols + 2 * ac;
    std::vector<float> out((size_t)R * C * 2, 0.0f);
    // First extrapolate rows (axis 0).
    std::vector<float> tmp((size_t)R * cols * 2, 0.0f);
    for (int c = 0; c < cols; c++) {
        const float bx = (grid_xy[(size_t)c * 2] - grid_xy[((size_t)edge * cols + c) * 2]) / edge;
        const float by = (grid_xy[(size_t)c * 2 + 1] - grid_xy[((size_t)edge * cols + c) * 2 + 1]) / edge;
        const float ax =
            (grid_xy[((size_t)(rows - 1) * cols + c) * 2] - grid_xy[((size_t)(rows - 1 - edge) * cols + c) * 2]) / edge;
        const float ay = (grid_xy[((size_t)(rows - 1) * cols + c) * 2 + 1] -
                          grid_xy[((size_t)(rows - 1 - edge) * cols + c) * 2 + 1]) /
                         edge;
        for (int k = ar; k >= 1; k--) {
            const int rr = ar - k;
            tmp[((size_t)rr * cols + c) * 2] = grid_xy[(size_t)c * 2] + (float)k * bx;
            tmp[((size_t)rr * cols + c) * 2 + 1] = grid_xy[(size_t)c * 2 + 1] + (float)k * by;
        }
        for (int r = 0; r < rows; r++) {
            tmp[((size_t)(ar + r) * cols + c) * 2] = grid_xy[((size_t)r * cols + c) * 2];
            tmp[((size_t)(ar + r) * cols + c) * 2 + 1] = grid_xy[((size_t)r * cols + c) * 2 + 1];
        }
        for (int k = 1; k <= ar; k++) {
            const int rr = ar + rows + k - 1;
            tmp[((size_t)rr * cols + c) * 2] = grid_xy[((size_t)(rows - 1) * cols + c) * 2] + (float)k * ax;
            tmp[((size_t)rr * cols + c) * 2 + 1] = grid_xy[((size_t)(rows - 1) * cols + c) * 2 + 1] + (float)k * ay;
        }
    }
    // Then extrapolate columns (axis 1).
    for (int r = 0; r < R; r++) {
        const float bx = (tmp[((size_t)r * cols) * 2] - tmp[((size_t)r * cols + edge) * 2]) / edge;
        const float by = (tmp[((size_t)r * cols) * 2 + 1] - tmp[((size_t)r * cols + edge) * 2 + 1]) / edge;
        const float ax =
            (tmp[((size_t)r * cols + cols - 1) * 2] - tmp[((size_t)r * cols + cols - 1 - edge) * 2]) / edge;
        const float ay =
            (tmp[((size_t)r * cols + cols - 1) * 2 + 1] - tmp[((size_t)r * cols + cols - 1 - edge) * 2 + 1]) / edge;
        for (int k = ac; k >= 1; k--) {
            const int cc = ac - k;
            out[((size_t)r * C + cc) * 2] = tmp[((size_t)r * cols) * 2] + (float)k * bx;
            out[((size_t)r * C + cc) * 2 + 1] = tmp[((size_t)r * cols) * 2 + 1] + (float)k * by;
        }
        for (int c = 0; c < cols; c++) {
            out[((size_t)r * C + ac + c) * 2] = tmp[((size_t)r * cols + c) * 2];
            out[((size_t)r * C + ac + c) * 2 + 1] = tmp[((size_t)r * cols + c) * 2 + 1];
        }
        for (int k = 1; k <= ac; k++) {
            const int cc = ac + cols + k - 1;
            out[((size_t)r * C + cc) * 2] = tmp[((size_t)r * cols + cols - 1) * 2] + (float)k * ax;
            out[((size_t)r * C + cc) * 2 + 1] = tmp[((size_t)r * cols + cols - 1) * 2 + 1] + (float)k * ay;
        }
    }
    *out_rows = R;
    *out_cols = C;
    return out;
}

} // namespace

extern "C" uvdoc_context * uvdoc_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new uvdoc_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        uvdoc_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "uvdoc") {
        fprintf(stderr, "uvdoc: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        uvdoc_free(c);
        return nullptr;
    }
    if (core_gguf::kv_u32(meta, "uvdoc.format_version", 0) != 1 ||
        (int)core_gguf::kv_u32(meta, "uvdoc.input_width", kInW) != kInW ||
        (int)core_gguf::kv_u32(meta, "uvdoc.input_height", kInH) != kInH ||
        (int)core_gguf::kv_u32(meta, "uvdoc.grid_rows", kGridRows) != kGridRows ||
        (int)core_gguf::kv_u32(meta, "uvdoc.grid_cols", kGridCols) != kGridCols) {
        fprintf(stderr, "uvdoc: inconsistent metadata\n");
        core_gguf::free_metadata(meta);
        uvdoc_free(c);
        return nullptr;
    }
    c->bent_deg = core_gguf::kv_f32(meta, "uvdoc.bent_deg", kBentDeg);
    core_gguf::free_metadata(meta);
    if (!core_gguf::load_weights(model_path, c->backend, "uvdoc", c->wl)) {
        uvdoc_free(c);
        return nullptr;
    }
    const std::vector<conv_spec> convs = topo_convs();
    const int n_tensors = (int)convs.size() * 2 + 1;
    ggml_init_params wp = { (size_t)ggml_tensor_overhead() * (size_t)(n_tensors + 4) + 4096, nullptr, true };
    c->wctx = ggml_init(wp);
    if (!c->wctx) {
        uvdoc_free(c);
        return nullptr;
    }
    struct pending {
        ggml_tensor * dst;
        const ggml_tensor * src;
    };
    std::vector<pending> pend;
    pending prelu_pend = {};
    for (const auto & cs : convs) {
        const std::string wname = std::string(cs.prefix) + ".weight";
        const std::string bname = std::string(cs.prefix) + ".bias";
        ggml_tensor * sw = req(c, wname);
        ggml_tensor * sb = req(c, bname);
        if (!sw || !sb) {
            uvdoc_free(c);
            return nullptr;
        }
        const int64_t elems = (int64_t)cs.k * cs.k * cs.ic * cs.oc;
        if (ggml_nelements(sw) != elems || ggml_nelements(sb) != cs.oc) {
            fprintf(stderr, "uvdoc: tensor %s has unexpected element count\n", wname.c_str());
            uvdoc_free(c);
            return nullptr;
        }
        uvdoc_context::weight w;
        w.k = cs.k;
        w.ic = cs.ic;
        w.oc = cs.oc;
        w.w = ggml_new_tensor_4d(c->wctx, GGML_TYPE_F32, cs.k, cs.k, cs.ic, cs.oc);
        w.b = ggml_new_tensor_1d(c->wctx, GGML_TYPE_F32, cs.oc);
        c->weights[cs.prefix] = w;
        pend.push_back({ w.w, sw });
        pend.push_back({ w.b, sb });
    }
    {
        ggml_tensor * sp = req(c, "out.prelu");
        if (!sp || ggml_nelements(sp) != 1) {
            fprintf(stderr, "uvdoc: missing out.prelu\n");
            uvdoc_free(c);
            return nullptr;
        }
        std::vector<float> buf;
        to_f32(sp, buf);
        c->prelu_slope = buf[0];
    }
    c->wbuf = ggml_backend_alloc_ctx_tensors(c->wctx, c->backend);
    if (!c->wbuf) {
        uvdoc_free(c);
        return nullptr;
    }
    for (const auto & p : pend) {
        std::vector<float> buf;
        const float * data = to_f32(p.src, buf);
        ggml_backend_tensor_set(p.dst, data, 0, (size_t)ggml_nelements(p.dst) * sizeof(float));
    }
    (void)prelu_pend;
    if (!build_graph(c)) {
        uvdoc_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void uvdoc_free(uvdoc_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    if (c->wbuf) ggml_backend_buffer_free(c->wbuf);
    if (c->wctx) ggml_free(c->wctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" void uvdoc_free_image(void * pixels) {
    free(pixels);
}

extern "C" int uvdoc_grid(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                          float * out_xy, int capacity, int * out_rows, int * out_cols) {
    if (!ctx || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || !out_xy) return -1;
    const int rows = kGridRows, cols = kGridCols;
    if (capacity < rows * cols * 2) return -1;
    if (!run_grid(ctx, pixels, width, height, channels)) return -1;
    memcpy(out_xy, ctx->last_grid_xy.data(), ctx->last_grid_xy.size() * sizeof(float));
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    return 0;
}

extern "C" int uvdoc_grid_pixels(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                 float * out_xy, int capacity, int * out_rows, int * out_cols) {
    if (!ctx || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || !out_xy) return -1;
    const int rows = kGridRows, cols = kGridCols;
    if (capacity < rows * cols * 2) return -1;
    if (!run_grid(ctx, pixels, width, height, channels)) return -1;
    memcpy(out_xy, ctx->last_grid_pixels.data(), ctx->last_grid_pixels.size() * sizeof(float));
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    return 0;
}

extern "C" int uvdoc_bend_deg(const float * grid_xy, int rows, int cols, float * out_deg) {
    if (!grid_xy || rows < 2 || cols < 4 || !out_deg) return -1;
    *out_deg = (float)bend_deg_impl(grid_xy, rows, cols);
    return 0;
}

extern "C" int uvdoc_around_grid(const float * grid_xy, int rows, int cols, int around_rows, int around_cols, int edge,
                                 float * out_xy, int * out_rows, int * out_cols) {
    if (!grid_xy || !out_xy || rows <= edge || cols <= edge || around_rows < 0 || around_cols < 0 || edge <= 0)
        return -1;
    int r = 0, cc = 0;
    std::vector<float> out = around_impl(grid_xy, rows, cols, around_rows, around_cols, edge, &r, &cc);
    memcpy(out_xy, out.data(), out.size() * sizeof(float));
    if (out_rows) *out_rows = r;
    if (out_cols) *out_cols = cc;
    return 0;
}

extern "C" int uvdoc_flatten(uvdoc_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                             uint8_t ** out_pixels, int * out_w, int * out_h, int * out_ch, float * out_bend_deg) {
    if (!ctx || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || !out_pixels || !out_w ||
        !out_h || !out_ch)
        return -1;
    *out_pixels = nullptr;
    *out_w = *out_h = 0;
    if (!run_grid(ctx, pixels, width, height, channels)) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    const double bend = bend_deg_impl(ctx->last_grid_pixels.data(), kGridRows, kGridCols);
    if (out_bend_deg) *out_bend_deg = (float)bend;
    if ((float)bend < ctx->bent_deg) return 0;
    int rows_a = 0, cols_a = 0;
    std::vector<float> agrid = around_impl(ctx->last_grid_pixels.data(), kGridRows, kGridCols, kAroundRows, kAroundCols,
                                           kEdgeSteps, &rows_a, &cols_a);
    const int ch = channels == 1 ? 1 : 3;
    // Output size (upstream: round of the image size expanded by the AROUND share).
    const int ow = py_round((double)width * (1.0 + 2.0 * kAroundCols / (double)(kGridCols - 1)));
    const int oh = py_round((double)height * (1.0 + 2.0 * kAroundRows / (double)(kGridRows - 1)));
    std::vector<int> across((size_t)cols_a), down((size_t)rows_a);
    for (int k = 0; k < cols_a; k++) across[(size_t)k] = py_round((double)k * ow / (double)(cols_a - 1));
    for (int k = 0; k < rows_a; k++) down[(size_t)k] = py_round((double)k * oh / (double)(rows_a - 1));
    // Source planes in the output mode (L or RGB).
    std::vector<uint8_t> src_planes((size_t)ch * width * height);
    if (ch == 1) {
        if (channels == 1) {
            memcpy(src_planes.data(), pixels, (size_t)width * height);
        } else {
            for (size_t i = 0; i < (size_t)width * height; i++) {
                const uint8_t * px = pixels + i * (size_t)channels;
                src_planes[i] =
                    (uint8_t)(((int32_t)px[0] * 19595 + (int32_t)px[1] * 38470 + (int32_t)px[2] * 7471 + 0x8000) >> 16);
            }
        }
    } else {
        for (size_t i = 0; i < (size_t)width * height; i++) {
            const uint8_t * px = pixels + i * (size_t)channels;
            src_planes[i] = px[0];
            src_planes[(size_t)width * height + i] = px[1];
            src_planes[2 * (size_t)width * height + i] = px[2];
        }
    }
    // Fill colour: upstream paper = max of a 32x32 greyscale thumbnail.
    std::vector<uint8_t> gray_thumb;
    if (ch == 1) {
        gray_thumb = pillow_resize_bilinear(src_planes.data(), width, height, 32, 32);
    } else {
        std::vector<uint8_t> g((size_t)width * height);
        for (size_t i = 0; i < g.size(); i++) {
            g[i] = (uint8_t)(((int32_t)src_planes[i] * 19595 + (int32_t)src_planes[(size_t)width * height + i] * 38470 +
                              (int32_t)src_planes[2 * (size_t)width * height + i] * 7471 + 0x8000) >>
                             16);
        }
        gray_thumb = pillow_resize_bilinear(g.data(), width, height, 32, 32);
    }
    uint8_t paper = 0;
    for (uint8_t v : gray_thumb) paper = std::max(paper, v);
    std::vector<uint8_t> out((size_t)ow * oh * ch);
    for (size_t i = 0; i < (size_t)ow * oh; i++)
        for (int k = 0; k < ch; k++) out[i * (size_t)ch + k] = paper;
    // MESH transform: each quad maps the output rectangle bilinearly to its
    // source quadrilateral; sample with a Catmull-Rom bicubic filter.
    for (int i = 0; i < rows_a - 1; i++) {
        const int y0 = down[(size_t)i], y1 = down[(size_t)i + 1];
        for (int j = 0; j < cols_a - 1; j++) {
            const int x0 = across[(size_t)j], x1 = across[(size_t)j + 1];
            if (x1 <= x0 || y1 <= y0) continue;
            const float * tl = &agrid[((size_t)i * cols_a + j) * 2];
            const float * bl = &agrid[((size_t)(i + 1) * cols_a + j) * 2];
            const float * br = &agrid[((size_t)(i + 1) * cols_a + j + 1) * 2];
            const float * tr = &agrid[((size_t)i * cols_a + j + 1) * 2];
            for (int y = y0; y < y1; y++) {
                const double v = ((double)y + 0.5 - (double)y0) / (double)(y1 - y0);
                for (int x = x0; x < x1; x++) {
                    const double u = ((double)x + 0.5 - (double)x0) / (double)(x1 - x0);
                    const double sx =
                        (1 - u) * (1 - v) * tl[0] + (1 - u) * v * bl[0] + u * v * br[0] + u * (1 - v) * tr[0];
                    const double sy =
                        (1 - u) * (1 - v) * tl[1] + (1 - u) * v * bl[1] + u * v * br[1] + u * (1 - v) * tr[1];
                    // Pillow's transform coordinates address pixel corners: the
                    // sample position at continuous (sx, sy) is centred at the
                    // source pixel grid shifted by half a pixel.
                    for (int k = 0; k < ch; k++) {
                        const float s = sample_bicubic(src_planes.data() + (size_t)k * width * height, width, height,
                                                       (float)sx - 0.5f, (float)sy - 0.5f);
                        out[((size_t)y * ow + x) * (size_t)ch + k] = (uint8_t)clampf(std::round(s), 0.0f, 255.0f);
                    }
                }
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    ctx->last_timing.post_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctx->last_timing.total_ms = ctx->last_timing.preprocess_ms + ctx->last_timing.graph_ms + ctx->last_timing.post_ms;
    uint8_t * buf = (uint8_t *)malloc(out.size());
    if (!buf) return -1;
    memcpy(buf, out.data(), out.size());
    *out_pixels = buf;
    *out_w = ow;
    *out_h = oh;
    *out_ch = ch;
    return 1;
}

extern "C" int uvdoc_input_width(const uvdoc_context *) {
    return kInW;
}
extern "C" int uvdoc_input_height(const uvdoc_context *) {
    return kInH;
}
extern "C" int uvdoc_grid_rows(const uvdoc_context *) {
    return kGridRows;
}
extern "C" int uvdoc_grid_cols(const uvdoc_context *) {
    return kGridCols;
}
extern "C" float uvdoc_bent_threshold(const uvdoc_context * c) {
    return c ? c->bent_deg : kBentDeg;
}

extern "C" const float * uvdoc_last_grid(const uvdoc_context * c, int * count) {
    if (count) *count = (int)c->last_grid_raw.size();
    return c->last_grid_raw.data();
}
extern "C" const float * uvdoc_last_input(const uvdoc_context * c, int * count) {
    if (count) *count = (int)c->last_input.size();
    return c->last_input.data();
}
extern "C" const float * uvdoc_last_grid_pixels(const uvdoc_context * c, int * count) {
    if (count) *count = (int)c->last_grid_pixels.size();
    return c->last_grid_pixels.data();
}
extern "C" bool uvdoc_last_timing(const uvdoc_context * c, uvdoc_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}

extern "C" int uvdoc_diff(uvdoc_context * c, const char * ref_path) {
    if (!c || !ref_path || c->last_grid_raw.empty()) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    constexpr double kDegenerateRowNorm = 5e-2;
    constexpr float kDegenerateRowAbs = 2e-2f;
    auto check = [&](const std::string & name, const float * data, size_t n) {
        if (!ref.has(name)) {
            fprintf(stderr, "uvdoc-diff: reference is missing '%s'\n", name.c_str());
            failures++;
            return;
        }
        auto report = ref.compare(name, data, n, -1);
        bool pass = report.is_pass(0.999f);
        float cos_min = report.cos_min;
        if (!pass) {
            // Dead-ReLU rows (both norms near zero) have no meaningful cosine;
            // judge them by absolute error at F16 scale instead of a noise cos.
            auto rv = ref.get_f32(name);
            auto shape = ref.shape(name);
            const size_t D = shape.empty() ? 1 : (size_t)shape.front();
            const size_t rows = D ? n / D : 0;
            if (rv.first && D > 1 && rows > 0 && n == rv.second) {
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
                    if (std::max(rn, mn) <= kDegenerateRowNorm || row_abs <= 2e-3f) {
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
        printf("%-22s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", name.c_str(),
               cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };
    check("input_image", c->last_input.data(), c->last_input.size());
    std::vector<float> raw;
    auto graph_stage = [&](const std::string & key) {
        ggml_tensor * t = ggml_graph_get_tensor(c->graph, ("uvdoc." + key).c_str());
        if (!t || t->type != GGML_TYPE_F32) {
            fprintf(stderr, "uvdoc-diff: missing/non-F32 graph tensor 'uvdoc.%s'\n", key.c_str());
            failures++;
            return;
        }
        raw.resize((size_t)ggml_nelements(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size() * sizeof(float));
        check(key, raw.data(), raw.size());
    };
    graph_stage("head.0");
    graph_stage("head.1");
    for (int b = 0; b < 3; b++) {
        const std::string p = "layer1." + std::to_string(b) + ".";
        graph_stage(p + "conv1");
        graph_stage(p + "conv2");
        graph_stage(p + "out");
    }
    graph_stage("layer2.downsample");
    for (int b = 0; b < 4; b++) {
        const std::string p = "layer2." + std::to_string(b) + ".";
        graph_stage(p + "conv1");
        graph_stage(p + "conv2");
        graph_stage(p + "out");
    }
    graph_stage("layer3.downsample");
    for (int b = 0; b < 6; b++) {
        const std::string p = "layer3." + std::to_string(b) + ".";
        graph_stage(p + "conv1");
        graph_stage(p + "conv2");
        graph_stage(p + "out");
    }
    const char * bridges[][4] = {
        { "bridge.1.0", nullptr, nullptr, nullptr },           { "bridge.2.0", nullptr, nullptr, nullptr },
        { "bridge.3.0", nullptr, nullptr, nullptr },           { "bridge.4.0", "bridge.4.1", "bridge.4.2", nullptr },
        { "bridge.5.0", "bridge.5.1", "bridge.5.2", nullptr }, { "bridge.6.0", "bridge.6.1", "bridge.6.2", nullptr },
    };
    for (const auto & row : bridges)
        for (int j = 0; j < 3; j++)
            if (row[j]) graph_stage(row[j]);
    graph_stage("bridge_concat");
    graph_stage("out.0");
    graph_stage("out.0.prelu");
    graph_stage("grid");
    // Pixel grid (channel-major [2, rows, cols] layout matches the archive tensor).
    {
        std::vector<float> gpix((size_t)2 * kGridRows * kGridCols);
        for (int r = 0; r < kGridRows; r++) {
            for (int cc = 0; cc < kGridCols; cc++) {
                const float gx = c->last_grid_raw[(size_t)r * kGridCols + cc];
                const float gy = c->last_grid_raw[(size_t)kGridRows * kGridCols + (size_t)r * kGridCols + cc];
                gpix[(size_t)r * kGridCols + cc] = (gx + 1.0f) * 0.5f * (float)(c->last_width - 1);
                gpix[(size_t)kGridRows * kGridCols + (size_t)r * kGridCols + cc] =
                    (gy + 1.0f) * 0.5f * (float)(c->last_height - 1);
            }
        }
        check("grid_pixels", gpix.data(), gpix.size());
    }
    const std::string bend_s = ref.meta("uvdoc.bend_deg");
    if (!bend_s.empty()) {
        const double expected = atof(bend_s.c_str());
        const float mine = (float)bend_deg_impl(c->last_grid_pixels.data(), kGridRows, kGridCols);
        const bool ok = std::fabs((double)mine - expected) <= 0.05;
        printf("bend_deg                 mine=%.6f ref=%.6f %s\n", mine, expected, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }
    const std::string iw = ref.meta("uvdoc.image_width");
    const std::string ih = ref.meta("uvdoc.image_height");
    if (!iw.empty() && !ih.empty()) {
        const bool ok = atoi(iw.c_str()) == c->last_width && atoi(ih.c_str()) == c->last_height;
        printf("image_size               mine=%dx%d ref=%sx%s %s\n", c->last_width, c->last_height, iw.c_str(),
               ih.c_str(), ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }
    return failures;
}
