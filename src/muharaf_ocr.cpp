// Muharaf Arabic handwriting line recognizer (sdkv2/muharaf-arabic-ocr, MIT).
//
// Native ggml port of the published CNNTransformerCTC backbone
// (submission_code/torch_models.py):
//   conv frontend (1->64 -> pool, 64->128 -> pool, 128->256, 256->256; 3x3
//   pad 1, folded eval BatchNorm, exact GELU)
//   -> HeightAttentionPool (Conv1x1 256->64 + GELU + Conv1x1 64->1, softmax
//      over height, weighted sum) -> [T, 256]
//   -> Linear projection 256->256 -> sinusoidal positional encoding
//   -> 4 pre-norm Transformer encoder layers (256d, 8 heads, head_dim 32,
//      FFN 1024, exact GELU) -> final LayerNorm -> 166-class CTC head.
//
// Preprocessing mirrors upstream preprocess_image with
// ImageConfig(target_height=96, grayscale=True, normalize=True): PIL L
// conversion, aspect-preserving Pillow BILINEAR resize to height 96 (no
// resize when the source is already 96 px high), pixels / 255.0, no width
// padding, no color inversion.  Decoding mirrors upstream recognise_line /
// greedy_ctc_decode exactly (class 0 blank, skip repeats, alphabet[id-1]); the
// network emits logical order so there is no bidi reordering.

#include "muharaf_ocr.h"

#include "crispembed_diff.h"

#include "core/env_gate.h"
#include "core/env_value.h"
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
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Pillow 12.x Resample.c uint8 bilinear resize (horizontal then vertical pass,
// 22-bit fixed-point coefficients, clip8 semantics), used by upstream
// resize_to_height(image, 96) = image.resize((width, 96), Image.BILINEAR).
// Identical routine to src/heocr_ocr.cpp (Pillow uint8 resize path).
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

} // namespace

struct muharaf_ocr_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * pos_input = nullptr;
    ggml_tensor * logits = nullptr;

    int line_height = 96;
    int width_stride = 4;
    int max_width = 4096;
    int num_classes = 0;
    int hidden = 256;
    int ffn = 1024;
    int num_layers = 4;
    int num_heads = 8;
    int head_dim = 32;
    int pool_hidden = 64;
    int positional_max_len = 8192;
    float layer_norm_eps = 1e-5f;
    std::string version;
    std::vector<std::string> alphabet; // size num_classes - 1
    std::vector<std::string> chars;    // size num_classes, chars[0] = ""
    int canvas_width = 0;

    std::vector<float> input_host;
    std::vector<float> pos_host;
    std::string result;
    std::vector<float> last_confidences;
    std::vector<float> last_logits;
    int last_steps = 0;
    float last_confidence = 0.0f;
    double last_score = 0.0;
    muharaf_lm_decoder * lm = nullptr;
    muharaf_ocr_timing last_timing = {};

    std::vector<uint8_t> last_gray;
    int last_gray_w = 0;
    int last_gray_h = 0;
};

namespace {

ggml_tensor * req(muharaf_ocr_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "muharaf");
}

ggml_tensor * bias2d(ggml_context * g, ggml_tensor * b) {
    return ggml_reshape_2d(g, b, b->ne[0], 1);
}

ggml_tensor * layer_norm(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    ggml_tensor * y = ggml_norm(g, x, eps);
    y = ggml_mul(g, y, bias2d(g, w));
    y = ggml_add(g, y, bias2d(g, b));
    return y;
}

ggml_tensor * linear(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(g, ggml_mul_mat(g, w, x), bias2d(g, b));
}

// Target preprocessing width for a source of size (w, h), mirroring
// ocr_helpers.resize_to_height: no resize when h == line_height, otherwise
// max(1, round(w * line_height / h)) with Python round (nearest-even).
int target_width(const muharaf_ocr_context * c, int w, int h) {
    if (w < 1 || h < 1) return -1;
    if (h == c->line_height) return w;
    const double scale = (double)c->line_height / (double)h;
    const long r = (long)std::nearbyint((double)w * scale);
    return (int)std::max(1L, r);
}

// Sinusoidal positional encoding matching SinusoidalPositionalEncoding
// (max_len, d_model, float32) in submission_code/torch_models.py.
void fill_positions(muharaf_ocr_context * c, int T) {
    const int C = c->hidden;
    c->pos_host.assign((size_t)T * C, 0.0f);
    static std::vector<float> div_terms; // d_model / 2 independent of T
    if ((int)div_terms.size() != C / 2) {
        div_terms.assign((size_t)C / 2, 0.0f);
        const double factor = -std::log(10000.0) / (double)C;
        for (int k = 0; k < C / 2; k++) {
            div_terms[(size_t)k] = (float)std::exp((double)((float)(2 * k) * (float)factor));
        }
    }
    for (int t = 0; t < T; t++) {
        const float pos = (float)t;
        float * row = c->pos_host.data() + (size_t)t * C;
        for (int k = 0; k < C / 2; k++) {
            const float angle = pos * div_terms[(size_t)k];
            row[2 * k] = std::sin(angle);
            row[2 * k + 1] = std::cos(angle);
        }
    }
}

bool build_graph(muharaf_ocr_context * c, int canvas_width) {
    if (c->canvas_width != 0) {
        c->canvas_width = 0;
        c->input = nullptr;
        c->pos_input = nullptr;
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
    if (T <= 0 || T > c->positional_max_len) return false;
    ggml_init_params ip = { 512ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;

    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, canvas_width, c->line_height, 1, 1);
    ggml_set_name(c->input, "muharaf.input");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;

    auto conv = [&](ggml_tensor * in, const std::string & wn, const std::string & bn, int pad = 1) {
        ggml_tensor * w = req(c, wn);
        ggml_tensor * y = ggml_conv_2d(g, w, in, 1, 1, pad, pad, 1, 1);
        ggml_tensor * b = req(c, bn);
        y = ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
        return y;
    };
    auto gelu = [&](ggml_tensor * t) { return ggml_gelu_erf(g, t); };
    auto stage = [&](ggml_tensor * t, const std::string & name) {
        ggml_set_name(t, name.c_str());
        ggml_set_output(t);
        return t;
    };
    auto pool2 = [&](ggml_tensor * in) { return ggml_pool_2d(g, in, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0.0f, 0.0f); };

    // CNN frontend (folded BN in conv weights/biases).
    x = stage(gelu(conv(x, "stem.0.weight", "stem.0.bias")), "muharaf.stem0");
    x = stage(pool2(x), "muharaf.stem0_pool");
    x = stage(gelu(conv(x, "stem.1.weight", "stem.1.bias")), "muharaf.stem1");
    x = stage(pool2(x), "muharaf.stem1_pool");
    x = stage(gelu(conv(x, "stem.2.weight", "stem.2.bias")), "muharaf.stem2");
    x = stage(gelu(conv(x, "stem.3.weight", "stem.3.bias")), "muharaf.stem3");

    const int feat_w = (int)x->ne[0];
    const int feat_h = (int)x->ne[1];
    const int feat_c = (int)x->ne[2];
    if (feat_w != T || feat_c != c->hidden) {
        fprintf(stderr, "muharaf: feature map mismatch (%d x %d x %d, expected T=%d C=%d)\n", feat_w, feat_h, feat_c, T,
                c->hidden);
        return false;
    }

    // HeightAttentionPool: score = Conv1x1(256->64) + GELU + Conv1x1(64->1).
    ggml_tensor * s = conv(x, "height_attention.score.0.weight", "height_attention.score.0.bias", 0);
    s = gelu(s);
    ggml_tensor * score = conv(s, "height_attention.score.2.weight", "height_attention.score.2.bias", 0);
    score = stage(score, "muharaf.ha_score"); // [W, H, 1], flat = numpy (H, W)

    // softmax over the height axis (ne1): permute to [H, W, 1] so ne0 = H.
    ggml_tensor * sp = ggml_cont(g, ggml_permute(g, score, 1, 0, 2, 3));
    ggml_tensor * wp = ggml_soft_max(g, sp);                            // [H, W, 1]
    ggml_tensor * w_hw = ggml_cont(g, ggml_permute(g, wp, 1, 0, 2, 3)); // [W, H, 1]
    w_hw = stage(w_hw, "muharaf.ha_weights");
    ggml_tensor * w_rep = ggml_repeat(g, w_hw, x);
    ggml_tensor * prod = ggml_mul(g, x, w_rep); // [W, H, C]
    // Sum over H: permute to [H, W, C], sum_rows over ne0=H -> [1, W, C].
    ggml_tensor * p_hwc = ggml_cont(g, ggml_permute(g, prod, 1, 0, 2, 3));
    ggml_tensor * summed = ggml_sum_rows(g, p_hwc);                     // [1, W, C]
    ggml_tensor * pooled2 = ggml_reshape_2d(g, summed, feat_w, feat_c); // [W, C]
    pooled2 = ggml_cont(g, ggml_transpose(g, pooled2));                 // [C, W]
    pooled2 = stage(pooled2, "muharaf.pooled");                         // [C, T]

    x = stage(linear(g, pooled2, req(c, "projection.weight"), req(c, "projection.bias")), "muharaf.proj");

    c->pos_input = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->hidden, T);
    ggml_set_name(c->pos_input, "muharaf.pos");
    ggml_set_input(c->pos_input);
    x = stage(ggml_add(g, x, c->pos_input), "muharaf.pos_add");

    const int qkv_dim = 3 * c->hidden;
    const float qk_scale = (float)(1.0 / std::sqrt((double)c->head_dim));
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string p = "enc.blk." + std::to_string(layer) + ".";
        const std::string ln = "muharaf.l" + std::to_string(layer) + "_";
        ggml_tensor * xn = stage(
            layer_norm(g, x, req(c, p + "norm1.weight"), req(c, p + "norm1.bias"), c->layer_norm_eps), ln + "norm1");
        ggml_tensor * qkv =
            stage(linear(g, xn, req(c, p + "attn.qkv.weight"), req(c, p + "attn.qkv.bias")), ln + "qkv");
        if (qkv->ne[0] != qkv_dim) {
            fprintf(stderr, "muharaf: qkv width %lld != %d\n", (long long)qkv->ne[0], qkv_dim);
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
            ggml_tensor * scores = ggml_mul_mat(g, kh, qh); // [T_k, T_q]
            ggml_tensor * probs = ggml_soft_max(g, scores);
            ggml_tensor * vt = ggml_cont(g, ggml_transpose(g, vh)); // [T_k, head_dim]
            ggml_tensor * out_h = ggml_mul_mat(g, probs, vt);       // [T_q, head_dim]
            out_h = ggml_cont(g, ggml_transpose(g, out_h));         // [head_dim, T]
            ctx = h == 0 ? out_h : ggml_concat(g, ctx, out_h, 0);
        }
        ggml_tensor * attn = linear(g, ctx, req(c, p + "attn.out.weight"), req(c, p + "attn.out.bias"));
        x = stage(ggml_add(g, x, attn), ln + "attn_resid");

        ggml_tensor * xn2 = stage(
            layer_norm(g, x, req(c, p + "norm2.weight"), req(c, p + "norm2.bias"), c->layer_norm_eps), ln + "norm2");
        ggml_tensor * ff = linear(g, xn2, req(c, p + "ffn.up.weight"), req(c, p + "ffn.up.bias"));
        ff = stage(gelu(ff), ln + "ffn_gelu");
        ggml_tensor * ffn_out =
            stage(linear(g, ff, req(c, p + "ffn.down.weight"), req(c, p + "ffn.down.bias")), ln + "ffn_linear");
        x = stage(ggml_add(g, x, ffn_out), ln + "out");
    }

    x = stage(layer_norm(g, x, req(c, "enc.norm.weight"), req(c, "enc.norm.bias"), c->layer_norm_eps),
              "muharaf.final_norm");
    c->logits = linear(g, x, req(c, "head.weight"), req(c, "head.bias"));
    ggml_set_name(c->logits, "muharaf.logits");
    ggml_set_output(c->logits);

    c->graph = ggml_new_graph_custom(g, 131072, false);
    ggml_build_forward_expand(c->graph, c->logits);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    c->canvas_width = canvas_width;
    return true;
}

// Prepare the [line_height, width] float canvas (gray / 255) at target width.
std::vector<float> preprocess_canvas(const muharaf_ocr_context * c, const uint8_t * gray, int w, int h, int width) {
    std::vector<uint8_t> scaled;
    if (w == width && h == c->line_height) {
        scaled.assign(gray, gray + (size_t)w * h);
    } else {
        scaled = pillow_bilinear_resize_u8(gray, w, h, width, c->line_height);
    }
    std::vector<float> host((size_t)width * c->line_height);
    for (size_t i = 0; i < host.size(); i++) host[i] = (float)scaled[i] / 255.0f;
    return host;
}

bool run_graph(muharaf_ocr_context * c, const std::vector<float> & host, int width, std::vector<float> & logits_out) {
    if (width != c->canvas_width && !build_graph(c, width)) return false;
    const int T = width / c->width_stride;
    fill_positions(c, T);
    ggml_backend_tensor_set(c->input, host.data(), 0, host.size() * sizeof(float));
    ggml_backend_tensor_set(c->pos_input, c->pos_host.data(), 0, c->pos_host.size() * sizeof(float));
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    logits_out.assign((size_t)T * c->num_classes, 0.0f);
    ggml_backend_tensor_get(c->logits, logits_out.data(), 0, logits_out.size() * sizeof(float));
    return true;
}

// Greedy CTC decode matching upstream greedy_ctc_decode + Charset.decode.
void decode_logits(muharaf_ocr_context * c, int T) {
    const int C = c->num_classes;
    int L = c->last_steps;
    if (L < 0) L = 0;
    if (L > T) L = T;
    c->last_score = 0.0;
    if (c->lm) {
        std::vector<const char *> alpha;
        alpha.reserve(c->alphabet.size());
        for (const auto & ch : c->alphabet) alpha.push_back(ch.c_str());
        double score = 0.0;
        int len = 0;
        const char * decoded = muharaf_lm_decoder_decode(c->lm, c->last_logits.data(), L, C, alpha.data(),
                                                         (int)alpha.size(), &score, &len);
        if (decoded) {
            c->result.assign(decoded, (size_t)len);
            c->last_score = score;
            c->last_confidence = 0.0f;
            c->last_confidences.clear();
            return;
        }
        fprintf(stderr, "muharaf: beam+LM decode failed, falling back to greedy CTC\n");
    }
    std::string text;
    std::vector<float> confidences;
    int previous = 0;
    for (int t = 0; t < L; ++t) {
        const float * lp = c->last_logits.data() + (size_t)t * C;
        int best = 0;
        float mx = lp[0];
        for (int k = 1; k < C; ++k) {
            if (lp[k] > mx) {
                mx = lp[k];
                best = k;
            }
        }
        double sum = 0.0;
        for (int k = 0; k < C; ++k) sum += std::exp((double)lp[k] - (double)mx);
        const float peak = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
        if (best != 0 && best != previous) {
            if ((size_t)(best - 1) < c->alphabet.size()) text += c->alphabet[(size_t)(best - 1)];
            confidences.push_back(peak);
        } else if (best != 0 && !confidences.empty()) {
            confidences.back() = std::max(confidences.back(), peak);
        }
        previous = best;
    }
    c->result = text;
    c->last_confidence = 0.0f;
    if (!confidences.empty()) {
        double sum = 0.0;
        for (float v : confidences) sum += v;
        c->last_confidence = (float)(sum / confidences.size());
    }
    c->last_confidences = std::move(confidences);
}

bool recognize_gray_internal(muharaf_ocr_context * c, const uint8_t * gray, int w, int h, int * out_len) {
    if (!c || !gray || w <= 0 || h <= 0) return false;
    const auto total_start = std::chrono::steady_clock::now();
    c->last_gray.assign(gray, gray + (size_t)w * h);
    c->last_gray_w = w;
    c->last_gray_h = h;
    const int width = target_width(c, w, h);
    if (width <= 0 || width < c->width_stride) {
        fprintf(stderr, "muharaf: input too narrow after resize (%d px)\n", width);
        return false;
    }
    if (width > c->max_width) {
        fprintf(stderr, "muharaf: resized width %d exceeds max_width %d\n", width, c->max_width);
        return false;
    }
    std::vector<float> host = preprocess_canvas(c, gray, w, h, width);
    const auto pre_end = std::chrono::steady_clock::now();
    const int T = width / c->width_stride;
    c->input_host = host;
    c->last_steps = T;
    const auto graph_start = pre_end;
    if (!run_graph(c, host, width, c->last_logits)) return false;
    const auto graph_end = std::chrono::steady_clock::now();
    decode_logits(c, T);
    const auto total_end = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    c->last_timing.preprocess_ms = ms(total_start, pre_end);
    c->last_timing.graph_ms = ms(graph_start, graph_end);
    c->last_timing.decode_ms = ms(graph_end, total_end);
    c->last_timing.total_ms = ms(total_start, total_end);
    if (core_env::on("CRISPEMBED_MUHARAF_BENCH")) {
        fprintf(stderr, "[muharaf-bench] preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms width=%d steps=%d\n",
                c->last_timing.preprocess_ms, c->last_timing.graph_ms, c->last_timing.decode_ms,
                c->last_timing.total_ms, width, T);
    }
    if (out_len) *out_len = (int)c->result.size();
    return true;
}

} // namespace

static bool copy_muharaf_graph_tensor(ggml_cgraph * graph, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "muharaf-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

extern "C" int muharaf_ocr_diff(muharaf_ocr_context * c, const char * ref_path) {
    if (!c || !c->graph || !ref_path || c->last_gray.empty()) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    // Row-cosine gate.  The shared harness scores a row as cos=0 when one side
    // is ~zero and the other is not; a dead-ReLU conv row (both norms below
    // kDegenerateRowNorm) has no meaningful direction, so rows where both
    // sides are that small are checked by absolute error instead.
    constexpr double kDegenerateRowNorm = 2e-3;
    constexpr float kDegenerateRowAbs = 2e-3f;
    auto check = [&](const std::string & ref_name, const float * data, size_t n) {
        if (!ref.has(ref_name)) {
            fprintf(stderr, "muharaf-diff: reference is missing '%s'\n", ref_name.c_str());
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

    const int width = target_width(c, c->last_gray_w, c->last_gray_h);
    if (width <= 0 || width > c->max_width) return failures + 1;
    const std::string ref_width = ref.meta("muharaf.input_width");
    if (!ref_width.empty() && atoi(ref_width.c_str()) != width) {
        printf("input_width         mine=%d ref=%s FAIL\n", width, ref_width.c_str());
        failures++;
    }
    std::vector<float> host = preprocess_canvas(c, c->last_gray.data(), c->last_gray_w, c->last_gray_h, width);
    std::vector<float> logits;
    if (!run_graph(c, host, width, logits)) {
        fprintf(stderr, "muharaf-diff: graph run failed\n");
        return failures + 1;
    }
    if (ref.has("input_image")) {
        check("input_image", host.data(), host.size());
    } else {
        fprintf(stderr, "muharaf-diff: reference is missing 'input_image'\n");
        failures++;
    }

    std::vector<float> raw;
    auto graph_stage = [&](const std::string & key) {
        if (!copy_muharaf_graph_tensor(c->graph, "muharaf." + key, raw)) {
            failures++;
            return;
        }
        check(key, raw.data(), raw.size());
    };
    for (const char * key : { "stem0", "stem0_pool", "stem1", "stem1_pool", "stem2", "stem3", "ha_score", "ha_weights",
                              "pooled", "proj", "pos_add" }) {
        graph_stage(key);
    }
    for (int layer = 0; layer < c->num_layers; layer++) {
        const std::string ln = "l" + std::to_string(layer) + "_";
        for (const char * suffix : { "norm1", "qkv", "attn_resid", "norm2", "ffn_gelu", "ffn_linear", "out" }) {
            graph_stage(ln + suffix);
        }
    }
    graph_stage("final_norm");
    graph_stage("logits");

    const std::string expected = ref.meta("muharaf.decoded");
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
            for (size_t t = 0; t < steps && t * (size_t)c->num_classes < c->last_logits.size(); ++t) {
                const float * a = c->last_logits.data() + t * (size_t)c->num_classes;
                const float * b = ref_logits.first + t * (size_t)c->num_classes;
                int am = 0, bm = 0;
                for (int k = 1; k < c->num_classes; ++k) {
                    if (a[k] > a[am]) am = k;
                    if (b[k] > b[bm]) bm = k;
                }
                if (am != bm) mismatches++;
            }
            printf("logits_argmax       mismatches=%zu/%zu %s\n", mismatches, steps, mismatches == 0 ? "PASS" : "FAIL");
            if (mismatches != 0) failures++;
        }
    }
    return failures;
}

extern "C" muharaf_ocr_context * muharaf_ocr_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new muharaf_ocr_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        muharaf_ocr_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "muharaf") {
        fprintf(stderr, "muharaf: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        muharaf_ocr_free(c);
        return nullptr;
    }
    c->version = core_gguf::kv_str(meta, "muharaf.version", "unknown");
    c->line_height = (int)core_gguf::kv_u32(meta, "muharaf.line_height", 96);
    c->width_stride = (int)core_gguf::kv_u32(meta, "muharaf.width_stride", 4);
    c->max_width = (int)core_gguf::kv_u32(meta, "muharaf.max_width", 4096);
    c->num_classes = (int)core_gguf::kv_u32(meta, "muharaf.num_classes", 0);
    c->hidden = (int)core_gguf::kv_u32(meta, "muharaf.hidden_size", 256);
    c->ffn = (int)core_gguf::kv_u32(meta, "muharaf.ffn_size", 1024);
    c->num_layers = (int)core_gguf::kv_u32(meta, "muharaf.num_layers", 4);
    c->num_heads = (int)core_gguf::kv_u32(meta, "muharaf.num_heads", 8);
    c->head_dim = (int)core_gguf::kv_u32(meta, "muharaf.head_dim", 32);
    c->pool_hidden = (int)core_gguf::kv_u32(meta, "muharaf.pool_hidden", 64);
    c->positional_max_len = (int)core_gguf::kv_u32(meta, "muharaf.positional_max_len", 8192);
    const uint32_t eps_x = core_gguf::kv_u32(meta, "muharaf.layer_norm_eps_x1e9", 1000000000u);
    c->layer_norm_eps = (float)eps_x / 1e9f;
    const uint32_t blank_id = core_gguf::kv_u32(meta, "muharaf.blank_id", 0);
    if (core_gguf::kv_u32(meta, "muharaf.format_version", 0) != 1 || blank_id != 0) {
        fprintf(stderr, "muharaf: unsupported format_version or blank_id\n");
        core_gguf::free_metadata(meta);
        muharaf_ocr_free(c);
        return nullptr;
    }
    c->alphabet = core_gguf::kv_str_array(meta, "muharaf.alphabet");
    core_gguf::free_metadata(meta);
    if (c->line_height != 96 || c->width_stride != 4 || c->num_classes <= 0 || c->max_width <= 0 ||
        c->alphabet.size() + 1 != (size_t)c->num_classes || c->num_heads <= 0 || c->hidden <= 0 ||
        c->hidden % c->num_heads != 0 || c->hidden / c->num_heads != c->head_dim || c->num_layers <= 0 ||
        c->pool_hidden <= 0 || c->line_height % 4 != 0) {
        fprintf(stderr,
                "muharaf: inconsistent GGUF metadata (line_height=%d classes=%d alphabet=%zu heads=%d hidden=%d)\n",
                c->line_height, c->num_classes, c->alphabet.size(), c->num_heads, c->hidden);
        muharaf_ocr_free(c);
        return nullptr;
    }
    c->chars.assign((size_t)c->num_classes, std::string());
    for (size_t i = 0; i < c->alphabet.size(); i++) c->chars[i + 1] = c->alphabet[i];
    if (!core_gguf::load_weights(model_path, c->backend, "muharaf", c->wl)) {
        muharaf_ocr_free(c);
        return nullptr;
    }
    if (const char * lm_path = core_env::value("CRISPEMBED_MUHARAF_LM")) {
        // CRISPEMBED_MUHARAF_LM: optional path to upstream char_lm.json that enables the opt-in calibrated CTC beam + 5-gram LM decoder (default-off greedy CTC).
        if (!muharaf_ocr_set_lm(c, lm_path)) {
            fprintf(stderr, "muharaf: CRISPEMBED_MUHARAF_LM load failed: %s\n", lm_path);
            muharaf_ocr_free(c);
            return nullptr;
        }
    }
    return c;
}

extern "C" void muharaf_ocr_free(muharaf_ocr_context * c) {
    if (!c) return;
    if (c->lm) muharaf_lm_decoder_free(c->lm);
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" int muharaf_ocr_set_lm(muharaf_ocr_context * c, const char * char_lm_json_path) {
    if (!c) return 0;
    if (!char_lm_json_path || !*char_lm_json_path) {
        muharaf_ocr_clear_lm(c);
        return 1;
    }
    muharaf_lm_decoder * dec = muharaf_lm_decoder_init(char_lm_json_path, nullptr);
    if (!dec) return 0;
    for (const auto & ch : c->alphabet) {
        if (!muharaf_lm_decoder_has_char(dec, ch.c_str())) {
            fprintf(stderr, "muharaf: char LM vocabulary is missing alphabet character '%s'\n", ch.c_str());
            muharaf_lm_decoder_free(dec);
            return 0;
        }
    }
    if (c->lm) muharaf_lm_decoder_free(c->lm);
    c->lm = dec;
    return 1;
}

extern "C" void muharaf_ocr_clear_lm(muharaf_ocr_context * c) {
    if (!c || !c->lm) return;
    muharaf_lm_decoder_free(c->lm);
    c->lm = nullptr;
}

extern "C" int muharaf_ocr_set_lm_config(muharaf_ocr_context * c, const muharaf_lm_config * config) {
    if (!c || !c->lm || !config) return 0;
    muharaf_lm_decoder_set_config(c->lm, config);
    return 1;
}

extern "C" bool muharaf_ocr_lm_enabled(const muharaf_ocr_context * c) {
    return c && c->lm != nullptr;
}

extern "C" double muharaf_ocr_last_score(const muharaf_ocr_context * c) {
    return c ? c->last_score : 0.0;
}

extern "C" const char * muharaf_ocr_recognize_gray(muharaf_ocr_context * c, const uint8_t * gray, int width, int height,
                                                   int * out_len) {
    if (!c || !gray) return nullptr;
    if (!recognize_gray_internal(c, gray, width, height, out_len)) return nullptr;
    return c->result.c_str();
}

extern "C" const char * muharaf_ocr_recognize(muharaf_ocr_context * c, const uint8_t * pixels, int width, int height,
                                              int channels, int * out_len) {
    if (!c || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4) return nullptr;
    if (channels == 1) return muharaf_ocr_recognize_gray(c, pixels, width, height, out_len);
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
    return muharaf_ocr_recognize_gray(c, gray.data(), width, height, out_len);
}

extern "C" int muharaf_ocr_line_height(const muharaf_ocr_context * c) {
    return c ? c->line_height : 0;
}
extern "C" int muharaf_ocr_max_width(const muharaf_ocr_context * c) {
    return c ? c->max_width : 0;
}
extern "C" int muharaf_ocr_num_classes(const muharaf_ocr_context * c) {
    return c ? c->num_classes : 0;
}
extern "C" float muharaf_ocr_last_confidence(const muharaf_ocr_context * c) {
    return c ? c->last_confidence : 0.0f;
}
extern "C" const float * muharaf_ocr_last_confidences(const muharaf_ocr_context * c, int * count) {
    if (count) *count = c ? (int)c->last_confidences.size() : 0;
    return c && !c->last_confidences.empty() ? c->last_confidences.data() : nullptr;
}
extern "C" const float * muharaf_ocr_last_logits(const muharaf_ocr_context * c, int * time_steps, int * classes) {
    if (time_steps) *time_steps = c ? c->last_steps : 0;
    if (classes) *classes = c ? c->num_classes : 0;
    return c && !c->last_logits.empty() ? c->last_logits.data() : nullptr;
}
extern "C" bool muharaf_ocr_last_timing(const muharaf_ocr_context * c, muharaf_ocr_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}
