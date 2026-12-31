// PyLaia HOME-Alcar medieval Latin line OCR recognizer (Teklia/pylaia-home-alcar,
// MIT).
//
// Graph mirror of PyLaia's LaiaCRNN (model archive kwargs verified against
// jpuigcerver/PyLaia commit b95fcbb):
//   conv0: Conv2d(1->12, 3x3, pad 1) + BatchNorm (folded) + LeakyReLU(0.01) + MaxPool(2x2)
//   conv1: Conv2d(12->24, 3x3, pad 1) + BatchNorm (folded) + LeakyReLU(0.01) + MaxPool(2x2)
//   conv2: Conv2d(24->48, 3x3, pad 1) + BatchNorm (folded) + LeakyReLU(0.01) (no pool)
//   conv3: Conv2d(48->48, 3x3, pad 1) + BatchNorm (folded) + LeakyReLU(0.01) + MaxPool(2x2)
//   height 128 -> 64 -> 32 -> 32 -> 16, width W -> floor(W/2) -> floor(W/4) -> same -> floor(W/8)
//   sequencer (ImagePoolingSequencer "none-16", columnwise): frames [W/8, 48*16]
//   with feature index c*16 + h (channel-major, height-inner)
//   three stacked bidirectional LSTMs (256 units/direction, PyTorch gate order
//   i, f, g, o; inputs 768, 512, 512) -> concat(fwd, rev) [W/8, 512]
//   linear 512 -> 130 logits (class 0 = <ctc> blank).
//
// Preprocessing mirrors upstream dataset decoding: PIL convert("L"), invert
// (255 - gray), Pillow-LANCZOS resize to height 128 when needed, float /255.
// Greedy CTC decoding mirrors laia.decoders.CTCGreedyDecoder.

#include "pylaia_ocr.h"

#include "crispembed_diff.h"

#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Pillow 12.x Resample.c uint8 LANCZOS resize (22-bit fixed point, horizontal
// then vertical pass), used for crops that are not already line_height tall.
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

// Upstream resize to fixed height: upsample width = w * line_height // h
// (integer floor, ToImageTensor.resize_transform); downscale uses Pillow
// thumbnail's aspect width round(w * line_height / h).
std::vector<uint8_t> resize_to_height(const uint8_t * gray, int w, int h, int line_height) {
    if (h == line_height) return std::vector<uint8_t>(gray, gray + (size_t)w * h);
    int new_w;
    if (line_height > h) {
        new_w = w * line_height / h;
    } else {
        new_w = (int)std::llround((double)w * (double)line_height / (double)h);
    }
    if (new_w < 1) new_w = 1;
    return pillow_lanczos_resize_u8(gray, w, h, new_w, line_height);
}

// Pillow Image.convert("L") luma for RGB/RGBA input.
std::vector<uint8_t> pil_luma_rgb(const uint8_t * pixels, int width, int height, int channels) {
    std::vector<uint8_t> gray((size_t)width * height);
    for (size_t i = 0; i < (size_t)width * height; ++i) {
        const uint32_t r = pixels[i * (size_t)channels + 0];
        const uint32_t g = pixels[i * (size_t)channels + 1];
        const uint32_t b = pixels[i * (size_t)channels + 2];
        gray[i] = (uint8_t)((r * 19595u + g * 38470u + b * 7471u + 0x8000u) >> 16);
    }
    return gray;
}

bool is_py_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = 0;
        int extra = 0;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            extra = 1;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            extra = 3;
        } else {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        if (i + (size_t)extra >= s.size() + (extra ? 1 : 0)) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        bool ok = true;
        for (int k = 1; k <= extra; ++k) {
            const unsigned char cc = (unsigned char)s[i + (size_t)k];
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        out.push_back(cp);
        i += (size_t)extra + 1;
    }
    return out;
}

void utf8_append(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

std::string py_strip(const std::string & s) {
    const std::vector<uint32_t> cps = utf8_decode(s);
    size_t a = 0, b = cps.size();
    while (a < b && is_py_space(cps[a])) ++a;
    while (b > a && is_py_space(cps[b - 1])) --b;
    std::string out;
    for (size_t i = a; i < b; ++i) utf8_append(out, cps[i]);
    return out;
}

} // namespace

struct pylaia_ocr_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * logits = nullptr;

    int line_height = 128;
    int height_feat = 16;
    int width_stride = 8;
    int max_width = 4096;
    int num_classes = 0;
    int blank_index = 0;
    int space_index = 0;
    int rnn_layers = 3;
    int rnn_units = 256;
    int conv_channels[4] = { 12, 24, 48, 48 };
    int conv_pools[4] = { 2, 2, 0, 2 };
    std::string version;
    std::vector<std::string> alphabet; // ids 1..num_classes-1
    int canvas_width = 0;
    int time_steps = 0;

    std::vector<float> input_host;
    std::vector<float> last_logits;
    std::vector<float> last_confidences;
    std::string result;
    float last_confidence = 0.0f;
    pylaia_ocr_timing last_timing = {};
};

namespace {

ggml_tensor * req(pylaia_ocr_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "pylaia");
}

ggml_tensor * bias2d(ggml_context * g, ggml_tensor * b, int64_t cols) {
    return ggml_reshape_2d(g, b, cols, 1);
}

ggml_tensor * stage(ggml_tensor * t, const std::string & name) {
    ggml_set_name(t, name.c_str());
    ggml_set_output(t);
    return t;
}

// One direction of a PyTorch nn.LSTM layer: gates order i, f, g, o.  Outputs
// h_t into column t of Y ([hidden, T]) so the reverse direction stays aligned
// with the forward direction and the bidirectional concat is concat(fwd, rev).
// The recurrence is unrolled over T timesteps; initial h_0 = c_0 = 0 is folded
// into step 0 (W_hh * 0 == 0 exactly), matching PyTorch.
bool lstm_direction(ggml_context * g, ggml_tensor * seq, int T, int in_dim, int hidden, ggml_tensor * wih,
                    ggml_tensor * whh, ggml_tensor * bih, ggml_tensor * bhh, bool reverse, ggml_tensor * Y,
                    std::vector<ggml_tensor *> & cpys) {
    ggml_tensor * h = nullptr;
    ggml_tensor * cell = nullptr;
    for (int step = 0; step < T; ++step) {
        const int t = reverse ? T - 1 - step : step;
        ggml_tensor * xt = ggml_view_1d(g, seq, in_dim, (size_t)t * (size_t)in_dim * sizeof(float));
        ggml_tensor * gates = ggml_add(g, ggml_mul_mat(g, wih, xt), bih);
        if (step == 0) {
            gates = ggml_add(g, gates, bhh);
        } else {
            gates = ggml_add(g, gates, ggml_add(g, ggml_mul_mat(g, whh, h), bhh));
        }
        ggml_tensor * gi = ggml_sigmoid(g, ggml_cont(g, ggml_view_1d(g, gates, hidden, 0)));
        ggml_tensor * gf =
            ggml_sigmoid(g, ggml_cont(g, ggml_view_1d(g, gates, hidden, (size_t)hidden * sizeof(float))));
        ggml_tensor * gg =
            ggml_tanh(g, ggml_cont(g, ggml_view_1d(g, gates, hidden, (size_t)2 * hidden * sizeof(float))));
        ggml_tensor * go =
            ggml_sigmoid(g, ggml_cont(g, ggml_view_1d(g, gates, hidden, (size_t)3 * hidden * sizeof(float))));
        if (step == 0) {
            cell = ggml_mul(g, gi, gg);
        } else {
            cell = ggml_add(g, ggml_mul(g, gf, cell), ggml_mul(g, gi, gg));
        }
        h = ggml_mul(g, go, ggml_tanh(g, cell));
        ggml_tensor * dst = ggml_view_2d(g, Y, hidden, 1, Y->nb[1], (size_t)t * Y->nb[1]);
        cpys.push_back(ggml_cpy(g, h, dst));
    }
    return true;
}

bool build_graph(pylaia_ocr_context * c, int canvas_width) {
    if (c->canvas_width != 0) {
        c->canvas_width = 0;
        c->input = nullptr;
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
    if (T <= 0) return false;
    const int hidden = c->rnn_units;
    const int in0 = c->conv_channels[3] * c->height_feat;
    ggml_init_params ip = { 256ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;

    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, canvas_width, c->line_height, 1, 1);
    ggml_set_name(c->input, "pylaia.input");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;

    for (int b = 0; b < 4; ++b) {
        const std::string p = "conv." + std::to_string(b);
        ggml_tensor * w = req(c, p + ".weight");
        ggml_tensor * bias = req(c, p + ".bias");
        // 3x3, stride 1, zero padding 1 (ConvBlock: (k-1)//2 * dilation)
        x = ggml_conv_2d(g, w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(g, x, ggml_reshape_4d(g, bias, 1, 1, bias->ne[0], 1));
        x = ggml_leaky_relu(g, x, 0.01f, false);
        if (c->conv_pools[b] >= 2) {
            x = stage(x, "pylaia.conv" + std::to_string(b) + "_act");
            const int k = c->conv_pools[b];
            x = ggml_pool_2d(g, x, GGML_OP_POOL_MAX, k, k, k, k, 0, 0);
        }
        x = stage(x, "pylaia.conv" + std::to_string(b));
    }
    if ((int)x->ne[1] != c->height_feat || (int)x->ne[2] != c->conv_channels[3] || (int)x->ne[0] != T) {
        fprintf(stderr, "pylaia: conv output shape [%lld,%lld,%lld] unexpected (want [%d,%d,%d])\n",
                (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], T, c->height_feat, c->conv_channels[3]);
        return false;
    }
    // [T, 16, 48, 1] -> contiguous [16, 48, T] -> frames [768, T] with feature
    // index c*16 + h (columnwise ImagePoolingSequencer). ggml_permute's
    // argument order: result dim[axis_i] = old dim[i].
    x = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
    x = ggml_reshape_2d(g, x, (int64_t)c->height_feat * c->conv_channels[3], T);
    x = stage(x, "pylaia.seq");

    std::vector<ggml_tensor *> cpys;
    int in_dim = in0;
    for (int layer = 0; layer < c->rnn_layers; ++layer) {
        const std::string p = "rnn.blk." + std::to_string(layer) + ".";
        ggml_tensor * y_fwd = ggml_new_tensor_2d(g, GGML_TYPE_F32, hidden, T);
        ggml_tensor * y_rev = ggml_new_tensor_2d(g, GGML_TYPE_F32, hidden, T);
        lstm_direction(g, x, T, in_dim, hidden, req(c, p + "weight_ih"), req(c, p + "weight_hh"), req(c, p + "bias_ih"),
                       req(c, p + "bias_hh"), false, y_fwd, cpys);
        lstm_direction(g, x, T, in_dim, hidden, req(c, p + "weight_ih_reverse"), req(c, p + "weight_hh_reverse"),
                       req(c, p + "bias_ih_reverse"), req(c, p + "bias_hh_reverse"), true, y_rev, cpys);
        const std::string lp = "pylaia.rnn_l" + std::to_string(layer);
        y_fwd = stage(y_fwd, lp + "_fwd");
        y_rev = stage(y_rev, lp + "_rev");
        x = stage(ggml_concat(g, y_fwd, y_rev, 0), lp);
        in_dim = 2 * hidden;
    }
    ggml_tensor * logits =
        ggml_add(g, ggml_mul_mat(g, req(c, "linear.weight"), x), bias2d(g, req(c, "linear.bias"), c->num_classes));
    if ((int)logits->ne[0] != c->num_classes || (int)logits->ne[1] != T) {
        fprintf(stderr, "pylaia: logits shape [%lld,%lld] unexpected\n", (long long)logits->ne[0],
                (long long)logits->ne[1]);
        return false;
    }
    c->logits = stage(logits, "pylaia.logits");

    const size_t nodes = std::max<size_t>(32768, (size_t)T * (size_t)c->rnn_layers * 90 + 8192);
    c->graph = ggml_new_graph_custom(g, nodes, false);
    for (ggml_tensor * cpy : cpys) ggml_build_forward_expand(c->graph, cpy);
    ggml_build_forward_expand(c->graph, c->logits);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    c->canvas_width = canvas_width;
    c->time_steps = T;
    return true;
}

void decode_logits(pylaia_ocr_context * c, int T) {
    const int C = c->num_classes;
    int L = T;
    if (L < 0) L = 0;
    std::string text;
    std::vector<float> confidences;
    int previous = -1;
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
        if (best != previous && best != c->blank_index) {
            if ((size_t)(best - 1) < c->alphabet.size()) {
                const std::string & sym = c->alphabet[(size_t)(best - 1)];
                if (best == c->space_index)
                    text += ' ';
                else
                    text += sym;
            }
            confidences.push_back(peak);
        }
        previous = best;
    }
    c->result = py_strip(text);
    c->last_confidence = 0.0f;
    if (!confidences.empty()) {
        double sum = 0.0;
        for (float v : confidences) sum += v;
        c->last_confidence = (float)(sum / confidences.size());
    }
    c->last_confidences = std::move(confidences);
}

bool recognize_gray_internal(pylaia_ocr_context * c, const uint8_t * gray, int w, int h, int * out_len) {
    if (!c || !gray || w <= 0 || h <= 0) return false;
    const auto total_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> resized = resize_to_height(gray, w, h, c->line_height);
    const int new_w = (int)resized.size() / c->line_height;
    if (new_w > c->max_width) {
        fprintf(stderr, "pylaia: line width %d exceeds max_width %d\n", new_w, c->max_width);
        return false;
    }
    if (new_w < c->width_stride) {
        fprintf(stderr, "pylaia: line width %d is too small\n", new_w);
        return false;
    }
    const auto preprocess_end = std::chrono::steady_clock::now();
    if (new_w != c->canvas_width && !build_graph(c, new_w)) return false;
    const int T = new_w / c->width_stride;
    if (T != c->time_steps) return false;
    c->input_host.assign((size_t)new_w * c->line_height, 0.0f);
    for (int y = 0; y < c->line_height; ++y) {
        const uint8_t * row = resized.data() + (size_t)y * new_w;
        float * dst = c->input_host.data() + (size_t)y * new_w;
        for (int x = 0; x < new_w; ++x) {
            // PIL ImageOps.invert (255 - gray) then torchvision ToTensor (/255).
            dst[x] = (float)(255 - (int)row[x]) / 255.0f;
        }
    }
    ggml_backend_tensor_set(c->input, c->input_host.data(), 0, c->input_host.size() * sizeof(float));
    const auto graph_start = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(c->backend, c->graph) != GGML_STATUS_SUCCESS) return false;
    const auto graph_end = std::chrono::steady_clock::now();
    c->last_logits.assign((size_t)T * c->num_classes, 0.0f);
    ggml_backend_tensor_get(c->logits, c->last_logits.data(), 0, c->last_logits.size() * sizeof(float));
    decode_logits(c, T);
    const auto total_end = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    c->last_timing.preprocess_ms = ms(total_start, preprocess_end);
    c->last_timing.graph_ms = ms(graph_start, graph_end);
    c->last_timing.decode_ms = ms(graph_end, total_end);
    c->last_timing.total_ms = ms(total_start, total_end);
    if (core_env::on("CRISPEMBED_PYLAIA_BENCH")) {
        fprintf(stderr, "[pylaia-bench] preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms width=%d steps=%d\n",
                c->last_timing.preprocess_ms, c->last_timing.graph_ms, c->last_timing.decode_ms,
                c->last_timing.total_ms, new_w, T);
    }
    if (out_len) *out_len = (int)c->result.size();
    return true;
}

} // namespace

static bool copy_pylaia_graph_tensor(ggml_cgraph * graph, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "pylaia-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

extern "C" int pylaia_ocr_diff(pylaia_ocr_context * c, const char * ref_path) {
    if (!c || !c->graph || !ref_path) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    auto check = [&](const std::string & ref_name, const float * data, size_t n) {
        if (!ref.has(ref_name)) {
            fprintf(stderr, "pylaia-diff: reference is missing '%s'\n", ref_name.c_str());
            failures++;
            return;
        }
        auto report = ref.compare(ref_name, data, n);
        const bool pass = report.is_pass(0.999f);
        printf("%-16s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", ref_name.c_str(),
               report.cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };
    if (!ref.has("input_image")) {
        fprintf(stderr, "pylaia-diff: reference is missing 'input_image'\n");
        failures++;
    } else {
        auto report = ref.compare("input_image", c->input_host.data(), c->input_host.size());
        const bool pass = report.is_pass(0.999f);
        printf("%-16s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", "input_image",
               report.cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }
    std::vector<float> raw;
    for (int b = 0; b < 4; ++b) {
        const int n_suffix = c->conv_pools[b] >= 2 ? 2 : 1;
        for (int s = 0; s < n_suffix; ++s) {
            const std::string ref_name = "conv" + std::to_string(b) + (s == 0 && n_suffix == 2 ? "_act" : "");
            if (!copy_pylaia_graph_tensor(c->graph, "pylaia." + ref_name, raw)) {
                failures++;
                continue;
            }
            check(ref_name, raw.data(), raw.size());
        }
    }
    if (!copy_pylaia_graph_tensor(c->graph, "pylaia.seq", raw)) {
        failures++;
    } else {
        check("seq", raw.data(), raw.size());
    }
    for (int layer = 0; layer < c->rnn_layers; ++layer) {
        const std::string ref_base = "rnn_l" + std::to_string(layer);
        for (const char * suffix : { "_fwd", "_rev", "" }) {
            const std::string ref_name = ref_base + suffix;
            if (!copy_pylaia_graph_tensor(c->graph, "pylaia." + ref_name, raw)) {
                failures++;
                continue;
            }
            check(ref_name, raw.data(), raw.size());
        }
    }
    if (!copy_pylaia_graph_tensor(c->graph, "pylaia.logits", raw)) {
        failures++;
    } else {
        check("logits", raw.data(), raw.size());
    }
    const std::string expected = ref.meta("pylaia.decoded");
    if (!expected.empty()) {
        const bool match = expected == c->result;
        printf("decoded_vs_ref   mine=%s ref=%s %s\n", c->result.c_str(), expected.c_str(), match ? "PASS" : "FAIL");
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
            printf("logits_argmax    mismatches=%zu/%zu %s\n", mismatches, steps, mismatches == 0 ? "PASS" : "FAIL");
            if (mismatches != 0) failures++;
        }
    }
    return failures;
}

extern "C" pylaia_ocr_context * pylaia_ocr_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new pylaia_ocr_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        pylaia_ocr_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "pylaia") {
        fprintf(stderr, "pylaia: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        pylaia_ocr_free(c);
        return nullptr;
    }
    c->version = core_gguf::kv_str(meta, "pylaia.version", "unknown");
    c->line_height = (int)core_gguf::kv_u32(meta, "pylaia.line_height", 128);
    c->height_feat = (int)core_gguf::kv_u32(meta, "pylaia.height_after_conv", 16);
    c->width_stride = (int)core_gguf::kv_u32(meta, "pylaia.width_stride", 8);
    c->max_width = (int)core_gguf::kv_u32(meta, "pylaia.max_width", 4096);
    c->num_classes = (int)core_gguf::kv_u32(meta, "pylaia.num_classes", 0);
    c->blank_index = (int)core_gguf::kv_u32(meta, "pylaia.blank_index", 0);
    c->space_index = (int)core_gguf::kv_u32(meta, "pylaia.space_index", 0);
    c->rnn_layers = (int)core_gguf::kv_u32(meta, "pylaia.rnn_layers", 3);
    c->rnn_units = (int)core_gguf::kv_u32(meta, "pylaia.rnn_units", 256);
    const std::vector<int> channels = core_gguf::kv_i32_array(meta, "pylaia.conv_channels");
    const std::vector<int> pools = core_gguf::kv_i32_array(meta, "pylaia.conv_pools");
    if (core_gguf::kv_u32(meta, "pylaia.format_version", 0) != 1 || channels.size() != 4 || pools.size() != 4) {
        fprintf(stderr, "pylaia: unsupported format_version or conv metadata\n");
        core_gguf::free_metadata(meta);
        pylaia_ocr_free(c);
        return nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        c->conv_channels[i] = channels[(size_t)i];
        c->conv_pools[i] = pools[(size_t)i];
    }
    c->alphabet = core_gguf::kv_str_array(meta, "pylaia.alphabet");
    core_gguf::free_metadata(meta);
    if (c->line_height <= 0 || c->num_classes <= 0 || c->alphabet.size() + 1 != (size_t)c->num_classes ||
        c->rnn_layers <= 0 || c->rnn_units <= 0 || c->blank_index != 0 || c->space_index <= 0 ||
        c->space_index >= c->num_classes || c->alphabet[(size_t)(c->space_index - 1)] != "<space>") {
        fprintf(stderr,
                "pylaia: inconsistent GGUF metadata (line_height=%d classes=%d alphabet=%zu layers=%d units=%d "
                "space=%d)\n",
                c->line_height, c->num_classes, c->alphabet.size(), c->rnn_layers, c->rnn_units, c->space_index);
        pylaia_ocr_free(c);
        return nullptr;
    }
    if (!core_gguf::load_weights(model_path, c->backend, "pylaia", c->wl)) {
        pylaia_ocr_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void pylaia_ocr_free(pylaia_ocr_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" const char * pylaia_ocr_recognize_gray(pylaia_ocr_context * c, const uint8_t * gray, int width, int height,
                                                  int * out_len) {
    if (!c || !gray) return nullptr;
    if (!recognize_gray_internal(c, gray, width, height, out_len)) return nullptr;
    return c->result.c_str();
}

extern "C" const char * pylaia_ocr_recognize(pylaia_ocr_context * c, const uint8_t * pixels, int width, int height,
                                             int channels, int * out_len) {
    if (!c || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4) return nullptr;
    if (channels == 1) return pylaia_ocr_recognize_gray(c, pixels, width, height, out_len);
    std::vector<uint8_t> gray;
    if (channels == 3 || channels == 4) {
        gray = pil_luma_rgb(pixels, width, height, channels);
    } else {
        gray.assign(pixels, pixels + (size_t)width * height);
    }
    return pylaia_ocr_recognize_gray(c, gray.data(), width, height, out_len);
}

extern "C" int pylaia_ocr_line_height(const pylaia_ocr_context * c) {
    return c ? c->line_height : 0;
}
extern "C" int pylaia_ocr_max_width(const pylaia_ocr_context * c) {
    return c ? c->max_width : 0;
}
extern "C" int pylaia_ocr_num_classes(const pylaia_ocr_context * c) {
    return c ? c->num_classes : 0;
}
extern "C" float pylaia_ocr_last_confidence(const pylaia_ocr_context * c) {
    return c ? c->last_confidence : 0.0f;
}
extern "C" const float * pylaia_ocr_last_confidences(const pylaia_ocr_context * c, int * count) {
    if (count) *count = c ? (int)c->last_confidences.size() : 0;
    return c && !c->last_confidences.empty() ? c->last_confidences.data() : nullptr;
}
extern "C" const float * pylaia_ocr_last_logits(const pylaia_ocr_context * c, int * time_steps, int * classes) {
    if (time_steps) *time_steps = c ? c->time_steps : 0;
    if (classes) *classes = c ? c->num_classes : 0;
    return c && !c->last_logits.empty() ? c->last_logits.data() : nullptr;
}
extern "C" bool pylaia_ocr_last_timing(const pylaia_ocr_context * c, pylaia_ocr_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}
