// HeOCR scan-table detector v1.3 runtime (page-level helper, Apache-2.0).
// Native ggml port of HeOCR/heocr-scan-table-detector v1.3:
//   page box head: 9 convs 3x3 (1->16,16->24,24->32,32->48 stride 2; 48->64,
//     64->64 d2, 64->80 d3, 80->80 d4; 80->64 1x1) + ReLU; center head 1x1
//     64->1 -> center_logits [32,24]; distance head 1x1 64->4 -> Sigmoid
//     -> box_ltrb [4,32,24];
//   link head: 68 -> 240 ReLU -> 1 on pair_features (heocr.pdf.scanlinks).
// Preprocessing, decoding (sigmoid, 3x3 peak, score >= 0.25, stable sort,
// letterbox back-projection, min size 5%/3%, NMS 0.45, at most 12) and the
// link threshold/veto mirror upstream heocr.pdf.scantables / scanlinks 0.4.31.
// Weights are dequantized from the int8 ONNX quantization to F32 at load and
// parked on the backend; the runtime computes the float (dequantized-weight)
// graph, matching the default reference archive.

#include "heocr_table_det.h"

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
#include <vector>

namespace {

constexpr int kPageW = 384;
constexpr int kPageH = 512;
constexpr int kStride = 16;
constexpr int kGridH = kPageH / kStride;
constexpr int kGridW = kPageW / kStride;
constexpr int kLinkDim = 68;
constexpr int kLinkHidden = 240;
constexpr int kMaxTables = 12;
constexpr int kPageConvCount = 9;
constexpr int kPageChannels[kPageConvCount] = { 16, 24, 32, 48, 64, 64, 80, 80, 64 };
constexpr int kPageKernel[kPageConvCount] = { 3, 3, 3, 3, 3, 3, 3, 3, 1 };
constexpr int kPageStride[kPageConvCount] = { 2, 2, 2, 2, 1, 1, 1, 1, 1 };
constexpr int kPageDilate[kPageConvCount] = { 1, 1, 1, 1, 1, 2, 3, 4, 1 };
constexpr int kPagePad[kPageConvCount] = { 1, 1, 1, 1, 1, 2, 3, 4, 0 };

constexpr int kPrecisionBits = 22;
constexpr int kPrecisionScale = 1 << kPrecisionBits;

// ---------------------------------------------------------------------------
// Pillow 12.x uint8 bilinear resize (22-bit fixed-point coefficients, clip8)
// and PIL luma conversion: mirrors heocr.pdf.scantables.page_tensor.
// ---------------------------------------------------------------------------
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

std::vector<uint8_t> to_gray_luma(const uint8_t * pixels, int w, int h, int ch) {
    std::vector<uint8_t> gray((size_t)w * h);
    const size_t n = (size_t)w * h;
    if (ch == 1) {
        memcpy(gray.data(), pixels, n);
        return gray;
    }
    const int c = ch;
    for (size_t i = 0; i < n; i++) {
        const uint8_t * px = pixels + i * (size_t)c;
        if (ch >= 3) {
            const int32_t v = (int32_t)px[0] * 19595 + (int32_t)px[1] * 38470 + (int32_t)px[2] * 7471 + 0x8000;
            gray[i] = (uint8_t)(v >> 16);
        } else {
            gray[i] = px[0];
        }
    }
    return gray;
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

// Python round(): round half to even.
inline int py_round(double x) {
    return (int)std::nearbyint(x);
}

bool parse_box_json(const std::string & s, std::vector<heocr_table_box> & out) {
    out.clear();
    size_t i = 0;
    auto skip = [&](const char * chars) {
        while (i < s.size() && strchr(chars, s[i])) i++;
    };
    auto number = [&](double & v) -> bool {
        skip(" \t\r\n,");
        if (i >= s.size()) return false;
        char * end = nullptr;
        v = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        i = (size_t)(end - s.c_str());
        return true;
    };
    skip(" \t\r\n");
    if (i >= s.size() || s[i] != '[') return false;
    i++;
    for (;;) {
        skip(" \t\r\n,");
        if (i >= s.size()) return false;
        if (s[i] == ']') {
            i++;
            break;
        }
        if (s[i] != '[') return false;
        i++;
        double vals[5];
        for (int k = 0; k < 5; k++) {
            skip(" \t\r\n,");
            if (k == 1) {
                if (i >= s.size() || s[i] != '[') return false;
                i++;
            }
            if (!number(vals[k])) return false;
        }
        skip(" \t\r\n");
        if (i >= s.size() || s[i] != ']') return false;
        i++;
        heocr_table_box b;
        b.score = (float)vals[0];
        b.x0 = (float)vals[1];
        b.y0 = (float)vals[2];
        b.x1 = (float)vals[3];
        b.y1 = (float)vals[4];
        out.push_back(b);
    }
    return true;
}

bool parse_float_list(const std::string & s, std::vector<float> & out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '[') {
            i++;
            continue;
        }
        if (s[i] == ']' || s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r' || s[i] == ',') {
            i++;
            continue;
        }
        char * end = nullptr;
        double v = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        out.push_back((float)v);
        i = (size_t)(end - s.c_str());
    }
    return true;
}

} // namespace

struct heocr_table_det_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;

    ggml_tensor * input = nullptr;
    ggml_tensor * t_center = nullptr;
    ggml_tensor * t_distances = nullptr;
    ggml_tensor * t_box_ltrb = nullptr;

    ggml_tensor * page_w[kPageConvCount] = {};
    ggml_tensor * page_b[kPageConvCount] = {};
    ggml_tensor * centers_w = nullptr;
    ggml_tensor * centers_b = nullptr;
    ggml_tensor * distances_w = nullptr;
    ggml_tensor * distances_b = nullptr;

    std::vector<float> link_w1; // [240][68]
    std::vector<float> link_b1; // [240]
    std::vector<float> link_w2; // [240]
    std::vector<float> link_b2; // [1]

    float score_threshold = 0.25f;
    float nms_iou = 0.45f;
    float min_width = 0.05f;
    float min_height = 0.03f;
    float link_cut = 4.401722192764282f;
    float link_veto = -12.0f;

    std::vector<float> last_page_ink;
    std::vector<float> last_center;
    std::vector<float> last_ltrb;
    std::vector<heocr_table_box> last_boxes;
    std::vector<float> last_link_logits;
    std::vector<float> last_pair_features;
    heocr_table_det_timing last_timing = {};
};

namespace {

ggml_tensor * req(heocr_table_det_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "heocr_table_det");
}

// Park a dequantized F32 weight tensor on the backend (name kept for clarity).
bool add_resident(ggml_tensor * dst, const ggml_tensor * src) {
    std::vector<float> buf;
    const float * data = to_f32(src, buf);
    ggml_backend_tensor_set(dst, data, 0, (size_t)ggml_nelements(dst) * sizeof(float));
    return true;
}

bool build_graph(heocr_table_det_context * c) {
    ggml_init_params ip = { 64ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;
    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, kPageW, kPageH, 1, 1);
    ggml_set_name(c->input, "heocr_table_det.input_page_ink");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;
    auto stage = [&](ggml_tensor * t, const std::string & name) {
        ggml_set_name(t, name.c_str());
        ggml_set_output(t);
        return t;
    };
    for (int i = 0; i < kPageConvCount; i++) {
        const int s = kPageStride[i], d = kPageDilate[i], p = kPagePad[i];
        ggml_tensor * y = ggml_conv_2d(g, c->page_w[i], x, s, s, p, p, d, d);
        ggml_tensor * b = c->page_b[i];
        y = ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
        x = stage(ggml_relu(g, y), "heocr_table_det.page." + std::to_string(i));
    }
    // center head 1x1 64 -> 1
    {
        ggml_tensor * y = ggml_conv_2d(g, c->centers_w, x, 1, 1, 0, 0, 1, 1);
        y = ggml_add(g, y, ggml_reshape_4d(g, c->centers_b, 1, 1, c->centers_b->ne[0], 1));
        c->t_center = stage(y, "heocr_table_det.center_logits");
    }
    // distance head 1x1 64 -> 4 + sigmoid
    {
        ggml_tensor * y = ggml_conv_2d(g, c->distances_w, x, 1, 1, 0, 0, 1, 1);
        y = ggml_add(g, y, ggml_reshape_4d(g, c->distances_b, 1, 1, c->distances_b->ne[0], 1));
        c->t_distances = stage(y, "heocr_table_det.distances");
        c->t_box_ltrb = stage(ggml_sigmoid(g, y), "heocr_table_det.box_ltrb");
    }
    c->graph = ggml_new_graph_custom(g, 4096, false);
    ggml_build_forward_expand(c->graph, c->t_center);
    ggml_build_forward_expand(c->graph, c->t_box_ltrb);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    return true;
}

bool run_page(heocr_table_det_context * c, const uint8_t * gray, int width, int height) {
    const auto t0 = std::chrono::steady_clock::now();
    // Upstream page_tensor(): grey ink on a white 384x512 letterbox canvas.
    const double scale = std::min((double)kPageW / (double)width, (double)kPageH / (double)height);
    const int nw = std::max(1, py_round((double)width * scale));
    const int nh = std::max(1, py_round((double)height * scale));
    const int off_x = (kPageW - nw) / 2;
    const int off_y = (kPageH - nh) / 2;
    std::vector<uint8_t> resized = pillow_resize_bilinear(gray, width, height, nw, nh);
    std::vector<float> ink((size_t)kPageW * kPageH, 0.0f);
    for (int y = 0; y < nh; y++) {
        const uint8_t * row = resized.data() + (size_t)y * nw;
        float * dst = ink.data() + (size_t)(y + off_y) * kPageW + off_x;
        for (int x = 0; x < nw; x++) dst[x] = (255.0f - (float)row[x]) / 255.0f;
    }
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(c->input, ink.data(), 0, ink.size() * sizeof(float));
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    c->last_center.assign((size_t)kGridH * kGridW, 0.0f);
    c->last_ltrb.assign((size_t)4 * kGridH * kGridW, 0.0f);
    ggml_backend_tensor_get(c->t_center, c->last_center.data(), 0, c->last_center.size() * sizeof(float));
    ggml_backend_tensor_get(c->t_box_ltrb, c->last_ltrb.data(), 0, c->last_ltrb.size() * sizeof(float));
    c->last_page_ink = std::move(ink);
    const auto t2 = std::chrono::steady_clock::now();

    // Decode (heocr.pdf.scantables.detect).
    const int rows = kGridH, cols = kGridW;
    std::vector<float> scores((size_t)rows * cols);
    for (size_t i = 0; i < scores.size(); i++) {
        float v = c->last_center[i];
        if (v < -40.0f) v = -40.0f;
        if (v > 40.0f) v = 40.0f;
        scores[i] = 1.0f / (1.0f + std::exp(-v));
    }
    std::vector<std::pair<int, int>> cand;
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            const float s = scores[(size_t)y * cols + x];
            float m = -1.0f;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    const int yy = y + dy, xx = x + dx;
                    const float v =
                        (yy >= 0 && yy < rows && xx >= 0 && xx < cols) ? scores[(size_t)yy * cols + xx] : -1.0f;
                    if (v > m) m = v;
                }
            }
            if (s >= m && s >= c->score_threshold) cand.emplace_back(y, x);
        }
    }
    // hasattr: stable descending sort by score.
    std::stable_sort(cand.begin(), cand.end(), [&](const std::pair<int, int> & a, const std::pair<int, int> & b) {
        return scores[(size_t)a.first * cols + a.second] > scores[(size_t)b.first * cols + b.second];
    });
    if (cand.size() > 128) cand.resize(128);
    c->last_boxes.clear();
    auto iou = [](const heocr_table_box & a, const heocr_table_box & b) {
        const double ix = std::max(0.0, std::min((double)a.x1, (double)b.x1) - std::max((double)a.x0, (double)b.x0));
        const double iy = std::max(0.0, std::min((double)a.y1, (double)b.y1) - std::max((double)a.y0, (double)b.y0));
        const double in = ix * iy;
        const double un =
            ((double)a.x1 - a.x0) * ((double)a.y1 - a.y0) + ((double)b.x1 - b.x0) * ((double)b.y1 - b.y0) - in;
        return un > 0.0 ? (float)(in / un) : 0.0f;
    };
    const double sx = (double)width / (double)nw;
    const double sy = (double)height / (double)nh;
    for (const auto & yx : cand) {
        const int y = yx.first, x = yx.second;
        const double cx = ((double)x + 0.5) / (double)cols;
        const double cy = ((double)y + 0.5) / (double)rows;
        const float * d = c->last_ltrb.data();
        const float left = d[(size_t)y * cols + x];
        const float top = d[(size_t)(rows * cols) + (size_t)y * cols + x];
        const float right = d[(size_t)(2 * rows * cols) + (size_t)y * cols + x];
        const float bottom = d[(size_t)(3 * rows * cols) + (size_t)y * cols + x];
        double bx0 = (cx - left) * kPageW, by0 = (cy - top) * kPageH;
        double bx1 = (cx + right) * kPageW, by1 = (cy + bottom) * kPageH;
        double x0 = (bx0 - off_x) * sx, y0 = (by0 - off_y) * sy;
        double x1 = (bx1 - off_x) * sx, y1 = (by1 - off_y) * sy;
        x0 = std::min(std::max(x0, 0.0), (double)width);
        y0 = std::min(std::max(y0, 0.0), (double)height);
        x1 = std::min(std::max(x1, 0.0), (double)width);
        y1 = std::min(std::max(y1, 0.0), (double)height);
        if (x1 - x0 < c->min_width * width || y1 - y0 < c->min_height * height) continue;
        heocr_table_box box;
        box.score = scores[(size_t)y * cols + x];
        box.x0 = (float)x0;
        box.y0 = (float)y0;
        box.x1 = (float)x1;
        box.y1 = (float)y1;
        bool keep = true;
        for (const auto & other : c->last_boxes) {
            if (iou(box, other) > c->nms_iou) {
                keep = false;
                break;
            }
        }
        if (!keep) continue;
        c->last_boxes.push_back(box);
        if ((int)c->last_boxes.size() == kMaxTables) break;
    }
    const auto t3 = std::chrono::steady_clock::now();
    c->last_timing.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    c->last_timing.graph_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    c->last_timing.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    c->last_timing.total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    return true;
}

bool run_link(heocr_table_det_context * c, const float * features, int pairs, std::vector<float> & out) {
    if (pairs < 0) return false;
    out.assign((size_t)pairs, 0.0f);
    c->last_pair_features.assign(features, features + (size_t)pairs * kLinkDim);
    for (int p = 0; p < pairs; p++) {
        const float * x = features + (size_t)p * kLinkDim;
        float sum = c->link_b2.empty() ? 0.0f : c->link_b2[0];
        for (int o = 0; o < kLinkHidden; o++) {
            const float * wrow = c->link_w1.data() + (size_t)o * kLinkDim;
            float v = c->link_b1[(size_t)o];
            for (int i = 0; i < kLinkDim; i++) v += wrow[i] * x[i];
            if (v < 0.0f) v = 0.0f;
            sum += c->link_w2[(size_t)o] * v;
        }
        out[(size_t)p] = sum;
    }
    c->last_link_logits = out;
    return true;
}

bool copy_stage(heocr_table_det_context * c, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(c->graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "heocr-table-det-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

} // namespace

extern "C" float heocr_table_det_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

extern "C" float heocr_table_det_iou(const heocr_table_box * a, const heocr_table_box * b) {
    if (!a || !b) return 0.0f;
    const double ix = std::max(0.0, std::min((double)a->x1, (double)b->x1) - std::max((double)a->x0, (double)b->x0));
    const double iy = std::max(0.0, std::min((double)a->y1, (double)b->y1) - std::max((double)a->y0, (double)b->y0));
    const double in = ix * iy;
    const double un =
        ((double)a->x1 - a->x0) * ((double)a->y1 - a->y0) + ((double)b->x1 - b->x0) * ((double)b->y1 - b->y0) - in;
    return un > 0.0 ? (float)(in / un) : 0.0f;
}

extern "C" heocr_table_det_context * heocr_table_det_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new heocr_table_det_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        heocr_table_det_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "heocr_table_det") {
        fprintf(stderr, "heocr_table_det: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        heocr_table_det_free(c);
        return nullptr;
    }
    if (core_gguf::kv_u32(meta, "heocr_table_det.format_version", 0) != 1) {
        fprintf(stderr, "heocr_table_det: unsupported format_version\n");
        core_gguf::free_metadata(meta);
        heocr_table_det_free(c);
        return nullptr;
    }
    if ((int)core_gguf::kv_u32(meta, "heocr_table_det.page_width", kPageW) != kPageW ||
        (int)core_gguf::kv_u32(meta, "heocr_table_det.page_height", kPageH) != kPageH ||
        (int)core_gguf::kv_u32(meta, "heocr_table_det.grid_rows", kGridH) != kGridH ||
        (int)core_gguf::kv_u32(meta, "heocr_table_det.grid_cols", kGridW) != kGridW ||
        (int)core_gguf::kv_u32(meta, "heocr_table_det.link_dim", kLinkDim) != kLinkDim ||
        (int)core_gguf::kv_u32(meta, "heocr_table_det.link_hidden", kLinkHidden) != kLinkHidden) {
        fprintf(stderr, "heocr_table_det: inconsistent geometry metadata\n");
        core_gguf::free_metadata(meta);
        heocr_table_det_free(c);
        return nullptr;
    }
    c->score_threshold = core_gguf::kv_f32(meta, "heocr_table_det.score_threshold", 0.25f);
    c->nms_iou = core_gguf::kv_f32(meta, "heocr_table_det.nms_iou", 0.45f);
    c->min_width = core_gguf::kv_f32(meta, "heocr_table_det.min_box_width", 0.05f);
    c->min_height = core_gguf::kv_f32(meta, "heocr_table_det.min_box_height", 0.03f);
    c->link_cut = core_gguf::kv_f32(meta, "heocr_table_det.link_logit_cut", 4.401722192764282f);
    c->link_veto = core_gguf::kv_f32(meta, "heocr_table_det.link_veto", -12.0f);
    core_gguf::free_metadata(meta);
    if (!core_gguf::load_weights(model_path, c->backend, "heocr_table_det", c->wl)) {
        heocr_table_det_free(c);
        return nullptr;
    }

    // Resident F32 weights on the backend: dequantize every model tensor once.
    const int n_weight_tensors = kPageConvCount * 2 + 4;
    ggml_init_params wp = { (size_t)ggml_tensor_overhead() * (size_t)(n_weight_tensors + 4) + 4096, nullptr, true };
    c->wctx = ggml_init(wp);
    if (!c->wctx) {
        heocr_table_det_free(c);
        return nullptr;
    }
    struct pending {
        ggml_tensor * dst;
        const ggml_tensor * src;
    };
    std::vector<pending> pend;
    for (int i = 0; i < kPageConvCount; i++) {
        const std::string p = "page." + std::to_string(i) + ".";
        ggml_tensor * sw = req(c, p + "weight");
        ggml_tensor * sb = req(c, p + "bias");
        if (!sw || !sb) {
            heocr_table_det_free(c);
            return nullptr;
        }
        const int k = kPageKernel[i], oc = kPageChannels[i];
        const int ic = (i == 0) ? 1 : kPageChannels[i - 1];
        if (ggml_nelements(sw) != (int64_t)oc * ic * k * k || ggml_nelements(sb) != oc) {
            fprintf(stderr, "heocr_table_det: tensor %s has unexpected element count\n", p.c_str());
            heocr_table_det_free(c);
            return nullptr;
        }
        ggml_tensor * dw = ggml_new_tensor_4d(c->wctx, GGML_TYPE_F32, k, k, ic, oc);
        ggml_tensor * db = ggml_new_tensor_1d(c->wctx, GGML_TYPE_F32, oc);
        c->page_w[i] = dw;
        c->page_b[i] = db;
        pend.push_back({ dw, sw });
        pend.push_back({ db, sb });
    }
    auto add_head = [&](const char * prefix, int oc, ggml_tensor *& w, ggml_tensor *& b) -> bool {
        ggml_tensor * sw = req(c, std::string(prefix) + ".weight");
        ggml_tensor * sb = req(c, std::string(prefix) + ".bias");
        if (!sw || !sb) return false;
        if (ggml_nelements(sw) != (int64_t)oc * 64 || ggml_nelements(sb) != oc) return false;
        w = ggml_new_tensor_4d(c->wctx, GGML_TYPE_F32, 1, 1, 64, oc);
        b = ggml_new_tensor_1d(c->wctx, GGML_TYPE_F32, oc);
        pend.push_back({ w, sw });
        pend.push_back({ b, sb });
        return true;
    };
    if (!add_head("centers", 1, c->centers_w, c->centers_b) ||
        !add_head("distances", 4, c->distances_w, c->distances_b)) {
        fprintf(stderr, "heocr_table_det: missing or malformed head tensors\n");
        heocr_table_det_free(c);
        return nullptr;
    }
    c->wbuf = ggml_backend_alloc_ctx_tensors(c->wctx, c->backend);
    if (!c->wbuf) {
        heocr_table_det_free(c);
        return nullptr;
    }
    for (const auto & p : pend) add_resident(p.dst, p.src);

    // Link head weights to host float vectors.
    ggml_tensor * w1 = req(c, "link.w1");
    ggml_tensor * b1 = req(c, "link.b1");
    ggml_tensor * w2 = req(c, "link.w2");
    ggml_tensor * b2 = req(c, "link.b2");
    if (!w1 || !b1 || !w2 || !b2) {
        heocr_table_det_free(c);
        return nullptr;
    }
    std::vector<float> tmp;
    if (ggml_nelements(w1) != kLinkHidden * kLinkDim || ggml_nelements(b1) != kLinkHidden ||
        ggml_nelements(w2) != kLinkHidden || ggml_nelements(b2) != 1) {
        fprintf(stderr, "heocr_table_det: malformed link head tensors\n");
        heocr_table_det_free(c);
        return nullptr;
    }
    to_f32(w1, tmp);
    c->link_w1 = tmp;
    to_f32(b1, tmp);
    c->link_b1 = tmp;
    to_f32(w2, tmp);
    c->link_w2 = tmp;
    to_f32(b2, tmp);
    c->link_b2 = tmp;

    if (!build_graph(c)) {
        heocr_table_det_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void heocr_table_det_free(heocr_table_det_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    if (c->wbuf) ggml_backend_buffer_free(c->wbuf);
    if (c->wctx) ggml_free(c->wctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" int heocr_table_det_detect_gray(heocr_table_det_context * ctx, const uint8_t * gray, int width, int height,
                                           heocr_table_box * out_boxes, int capacity) {
    if (!ctx || !gray || width <= 0 || height <= 0 || capacity < 0) return -1;
    if (!run_page(ctx, gray, width, height)) return -1;
    const int n = (int)ctx->last_boxes.size();
    if (out_boxes) {
        const int m = std::min(n, capacity);
        for (int i = 0; i < m; i++) out_boxes[i] = ctx->last_boxes[(size_t)i];
    }
    return n;
}

extern "C" int heocr_table_det_detect(heocr_table_det_context * ctx, const uint8_t * pixels, int width, int height,
                                      int channels, heocr_table_box * out_boxes, int capacity) {
    if (!ctx || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || capacity < 0) return -1;
    std::vector<uint8_t> gray = to_gray_luma(pixels, width, height, channels);
    return heocr_table_det_detect_gray(ctx, gray.data(), width, height, out_boxes, capacity);
}

extern "C" int heocr_table_det_continuation(heocr_table_det_context * ctx, const float * pair_features, int pairs,
                                            float * out_logits) {
    if (!ctx || !pair_features || pairs <= 0 || !out_logits) return -1;
    std::vector<float> out;
    if (!run_link(ctx, pair_features, pairs, out)) return -1;
    for (int i = 0; i < pairs; i++) out_logits[i] = out[(size_t)i];
    return 0;
}

extern "C" int heocr_table_det_page_width(const heocr_table_det_context *) {
    return kPageW;
}
extern "C" int heocr_table_det_page_height(const heocr_table_det_context *) {
    return kPageH;
}
extern "C" int heocr_table_det_link_dim(const heocr_table_det_context *) {
    return kLinkDim;
}
extern "C" float heocr_table_det_score_threshold(const heocr_table_det_context * c) {
    return c ? c->score_threshold : 0.25f;
}
extern "C" float heocr_table_det_link_threshold(const heocr_table_det_context * c) {
    return c ? c->link_cut : 4.401722192764282f;
}
extern "C" float heocr_table_det_link_veto(const heocr_table_det_context * c) {
    return c ? c->link_veto : -12.0f;
}

extern "C" const float * heocr_table_det_last_page_ink(const heocr_table_det_context * c, int * count) {
    if (count) *count = (int)c->last_page_ink.size();
    return c->last_page_ink.data();
}
extern "C" const float * heocr_table_det_last_center_logits(const heocr_table_det_context * c, int * count) {
    if (count) *count = (int)c->last_center.size();
    return c->last_center.data();
}
extern "C" const float * heocr_table_det_last_box_ltrb(const heocr_table_det_context * c, int * count) {
    if (count) *count = (int)c->last_ltrb.size();
    return c->last_ltrb.data();
}
extern "C" bool heocr_table_det_last_timing(const heocr_table_det_context * c, heocr_table_det_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}

extern "C" int heocr_table_det_diff(heocr_table_det_context * c, const char * ref_path) {
    if (!c || !ref_path || c->last_page_ink.empty()) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    constexpr double kDegenerateRowNorm = 2e-3;
    constexpr float kDegenerateRowAbs = 2e-3f;
    auto check = [&](const std::string & name, const float * data, size_t n) {
        if (!ref.has(name)) {
            fprintf(stderr, "heocr-table-det-diff: reference is missing '%s'\n", name.c_str());
            failures++;
            return;
        }
        auto report = ref.compare(name, data, n, -1);
        bool pass = report.is_pass(0.999f);
        float cos_min = report.cos_min;
        if (!pass) {
            auto rv = ref.get_f32(name);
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
        printf("%-24s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", name.c_str(),
               cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };

    check("input_page_ink", c->last_page_ink.data(), c->last_page_ink.size());
    std::vector<float> raw;
    auto graph_stage = [&](const std::string & key) {
        if (!copy_stage(c, key, raw)) {
            failures++;
            return;
        }
        check(key.substr(std::string("heocr_table_det.").size()), raw.data(), raw.size());
    };
    for (int i = 0; i < kPageConvCount; i++) graph_stage("heocr_table_det.page." + std::to_string(i));
    graph_stage("heocr_table_det.center_logits");
    graph_stage("heocr_table_det.distances");
    graph_stage("heocr_table_det.box_ltrb");
    // Link head: use the pair_features tensor stored in the archive.
    {
        auto pf = ref.get_f32("pair_features");
        if (pf.first && pf.second) {
            const int pairs = (int)(pf.second / (size_t)kLinkDim);
            check("link_input", pf.first, pf.second);
            std::vector<float> hidden((size_t)pairs * kLinkHidden), affine((size_t)pairs * kLinkHidden),
                bias((size_t)pairs * kLinkHidden), project((size_t)pairs), logits((size_t)pairs);
            for (int p = 0; p < pairs; p++) {
                const float * x = pf.first + (size_t)p * kLinkDim;
                for (int o = 0; o < kLinkHidden; o++) {
                    const float * wrow = c->link_w1.data() + (size_t)o * kLinkDim;
                    float v = 0.0f;
                    for (int i = 0; i < kLinkDim; i++) v += wrow[i] * x[i];
                    affine[(size_t)p * kLinkHidden + o] = v;
                    bias[(size_t)p * kLinkHidden + o] = v + c->link_b1[(size_t)o];
                }
                float proj = 0.0f;
                for (int o = 0; o < kLinkHidden; o++) {
                    float h = bias[(size_t)p * kLinkHidden + o];
                    if (h < 0.0f) h = 0.0f;
                    hidden[(size_t)p * kLinkHidden + o] = h;
                    proj += c->link_w2[(size_t)o] * h;
                }
                project[(size_t)p] = proj;
                logits[(size_t)p] = proj + c->link_b2[0];
            }
            check("link_affine", affine.data(), affine.size());
            check("link_bias", bias.data(), bias.size());
            check("link_hidden", hidden.data(), hidden.size());
            check("link_project", project.data(), project.size());
            check("continuation_logit", logits.data(), logits.size());
            c->last_link_logits = logits;
        } else {
            fprintf(stderr, "heocr-table-det-diff: reference has no pair_features\n");
            failures++;
        }
    }
    // Decoded boxes against the archive metadata.
    const std::string boxes_json = ref.meta("heocr_table_det.boxes");
    if (!boxes_json.empty()) {
        std::vector<heocr_table_box> expected;
        if (!parse_box_json(boxes_json, expected)) {
            fprintf(stderr, "heocr-table-det-diff: cannot parse reference boxes metadata\n");
            failures++;
        } else {
            bool ok = expected.size() == c->last_boxes.size();
            float worst = 0.0f;
            if (ok) {
                for (size_t i = 0; i < expected.size(); i++) {
                    const auto & a = c->last_boxes[i];
                    const auto & b = expected[i];
                    worst = std::max(worst, std::fabs(a.score - b.score));
                    worst = std::max(worst, std::fabs(a.x0 - b.x0));
                    worst = std::max(worst, std::fabs(a.y0 - b.y0));
                    worst = std::max(worst, std::fabs(a.x1 - b.x1));
                    worst = std::max(worst, std::fabs(a.y1 - b.y1));
                }
                ok = worst <= 0.5f;
            }
            printf("boxes_vs_ref             count=%zu ref=%zu max_abs=%.4g %s\n", c->last_boxes.size(),
                   expected.size(), worst, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }
    }
    const std::string logits_json = ref.meta("heocr_table_det.link_logits");
    if (!logits_json.empty()) {
        std::vector<float> expected;
        if (parse_float_list(logits_json, expected) && expected.size() == c->last_link_logits.size()) {
            float worst = 0.0f;
            for (size_t i = 0; i < expected.size(); i++)
                worst = std::max(worst, std::fabs(c->last_link_logits[i] - expected[i]));
            const bool ok = worst <= 1e-3f;
            printf("link_logits_vs_ref       n=%zu max_abs=%.4g %s\n", expected.size(), worst, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        } else {
            fprintf(stderr, "heocr-table-det-diff: link_logits metadata malformed\n");
            failures++;
        }
    }
    return failures;
}
