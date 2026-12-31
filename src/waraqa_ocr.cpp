// Waraqa v1 Arabic line OCR recognizer (ieasybooks-org/waraqa, Apache-2.0).
//
// Graph mirror of models/v1.onnx:
//   conv stem (stem.0..stem.5 with eval-mode BN folded into stem.4)
//   -> permute/reshape to timesteps -> projection -> depthwise 9-tap
//   positional conv -> 6 transformer encoder layers (384d, 6 heads, exact GELU)
//   -> final LayerNorm -> 224-class head.  The ONNX LogSoftmax is applied
//   analytically during greedy CTC decoding.
//
// Input is one cropped line.  Preprocessing mirrors upstream
// waraqa.ocr.scale_to_height with OpenCV-compatible uint8 resize routines:
// INTER_CUBIC (OpenCV generic fixed-point cubic, A=-0.75) when h < line_height
// and INTER_AREA (area decimation / generic area weights) when h >= line_height.
// Unlike upstream's page helper (line_crops/normalize_contrast) this recognizer
// expects the caller's line crop; parity fixtures feed the same scaled crop to
// both ONNX and this runtime.

#include "waraqa_ocr.h"

#include "crispembed_diff.h"

#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "cv_compat.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// OpenCV 4.12-compatible uint8 resizing (imgproc/src/resize.cpp, Apache-2.0)
// ---------------------------------------------------------------------------
constexpr int kResizeCoefBits = 11;
constexpr int kResizeCoefScale = 1 << kResizeCoefBits;

inline int cv_round(float v) {
    return (int)std::nearbyint(v);
}

inline uint8_t saturate_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

inline uint8_t saturate_u8_float(float v) {
    return saturate_u8(cv_round(v));
}

inline int16_t saturate_short_float(float v) {
    const int r = cv_round(v);
    return (int16_t)(r < SHRT_MIN ? SHRT_MIN : r > SHRT_MAX ? SHRT_MAX : r);
}

inline void interpolate_cubic(float x, float * coeffs) {
    const float A = -0.75f;
    coeffs[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    coeffs[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    coeffs[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

inline int resize_clip(int x, int a, int b) {
    return x >= a ? (x < b ? x : b - 1) : a;
}

// cv2.resize(src, (dst_w, dst_h), INTER_CUBIC) for single-channel uint8.
std::vector<uint8_t> resize_cubic_u8(const uint8_t * src, int width, int height, int dst_w, int dst_h) {
    if (dst_w == width && dst_h == height) return std::vector<uint8_t>(src, src + (size_t)width * height);
    const double scale_x = (double)width / dst_w;
    const double scale_y = (double)height / dst_h;
    constexpr int ksize = 4, ksize2 = 2;
    int xmin = 0, xmax = dst_w;
    std::vector<int> xofs((size_t)dst_w), yofs((size_t)dst_h);
    std::vector<int16_t> ialpha((size_t)dst_w * ksize), ibeta((size_t)dst_h * ksize);
    float cbuf[4];
    for (int dx = 0; dx < dst_w; ++dx) {
        float fx = (float)((dx + 0.5) * scale_x - 0.5);
        int sx = (int)std::floor(fx);
        fx -= sx;
        if (sx < ksize2 - 1) xmin = dx + 1;
        if (sx + ksize2 >= width) xmax = std::min(xmax, dx);
        xofs[(size_t)dx] = sx;
        interpolate_cubic(fx, cbuf);
        for (int k = 0; k < ksize; ++k)
            ialpha[(size_t)dx * ksize + k] = saturate_short_float(cbuf[k] * kResizeCoefScale);
    }
    for (int dy = 0; dy < dst_h; ++dy) {
        float fy = (float)((dy + 0.5) * scale_y - 0.5);
        int sy = (int)std::floor(fy);
        fy -= sy;
        yofs[(size_t)dy] = sy;
        interpolate_cubic(fy, cbuf);
        for (int k = 0; k < ksize; ++k)
            ibeta[(size_t)dy * ksize + k] = saturate_short_float(cbuf[k] * kResizeCoefScale);
    }
    const int bufstep = (dst_w + 15) & ~15;
    std::vector<int> rows((size_t)ksize * bufstep);
    std::vector<uint8_t> dst((size_t)dst_w * dst_h);
    for (int dy = 0; dy < dst_h; ++dy) {
        const int sy0 = yofs[(size_t)dy];
        for (int k = 0; k < ksize; ++k) {
            const int sy = resize_clip(sy0 - ksize2 + 1 + k, 0, height);
            const uint8_t * S = src + (size_t)sy * width;
            int * D = rows.data() + (size_t)k * bufstep;
            for (int dx = 0; dx < dst_w; ++dx) {
                const int16_t * a = ialpha.data() + (size_t)dx * ksize;
                if (dx >= xmin && dx < xmax) {
                    const int sx = xofs[(size_t)dx];
                    D[dx] = S[sx - 1] * a[0] + S[sx] * a[1] + S[sx + 1] * a[2] + S[sx + 2] * a[3];
                } else {
                    int sx = xofs[(size_t)dx] - 1;
                    int v = 0;
                    for (int j = 0; j < ksize; ++j) {
                        int sxj = sx + j;
                        while (sxj < 0) sxj += 1;
                        while (sxj >= width) sxj -= 1;
                        v += S[sxj] * a[j];
                    }
                    D[dx] = v;
                }
            }
        }
        const int16_t * b = ibeta.data() + (size_t)dy * ksize;
        uint8_t * out = dst.data() + (size_t)dy * dst_w;
        for (int dx = 0; dx < dst_w; ++dx) {
            const int sum = rows[(size_t)dx] * b[0] + rows[(size_t)bufstep + dx] * b[1] +
                            rows[(size_t)2 * bufstep + dx] * b[2] + rows[(size_t)3 * bufstep + dx] * b[3];
            const int val = (sum + (1 << (kResizeCoefBits * 2 - 1))) >> (kResizeCoefBits * 2);
            out[dx] = saturate_u8(val);
        }
    }
    return dst;
}

// cv2.resize(src, (dst_w, dst_h), INTER_AREA) for single-channel uint8,
// including OpenCV's integer-ratio fast decimation path.
std::vector<uint8_t> resize_area_u8(const uint8_t * src, int width, int height, int dst_w, int dst_h) {
    if (dst_w == width && dst_h == height) return std::vector<uint8_t>(src, src + (size_t)width * height);
    const double inv_scale_x = (double)dst_w / width;
    const double inv_scale_y = (double)dst_h / height;
    const double scale_x = 1.0 / inv_scale_x;
    const double scale_y = 1.0 / inv_scale_y;
    if (scale_x >= 1.0 && scale_y >= 1.0) {
        const int iscale_x = (int)std::nearbyint(scale_x);
        const int iscale_y = (int)std::nearbyint(scale_y);
        const bool is_area_fast =
            std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON;
        if (is_area_fast && iscale_x >= 1 && iscale_y >= 1) {
            const int area = iscale_x * iscale_y;
            const float scale = 1.f / (float)area;
            std::vector<uint8_t> dst((size_t)dst_w * dst_h);
            for (int dy = 0; dy < dst_h; ++dy) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sum = 0;
                    for (int sy = 0; sy < iscale_y; ++sy) {
                        const uint8_t * S = src + (size_t)(dy * iscale_y + sy) * width + dx * iscale_x;
                        for (int sx = 0; sx < iscale_x; ++sx) sum += S[sx];
                    }
                    dst[(size_t)dy * dst_w + dx] = saturate_u8_float((float)sum * scale);
                }
            }
            return dst;
        }
        return cv_compat::resize_area_u8(src, width, height, 1, dst_w, dst_h);
    }
    // Degenerate tiny-width fallback: OpenCV routes INTER_AREA with an
    // upscaling axis to the generic bilinear path with area-mode sampling.
    constexpr int ksize = 2;
    constexpr int ONE = kResizeCoefScale;
    int xmin = 0, xmax = dst_w;
    std::vector<int> xofs((size_t)dst_w), yofs((size_t)dst_h);
    std::vector<int16_t> ialpha((size_t)dst_w * ksize), ibeta((size_t)dst_h * ksize);
    float cbuf[2];
    for (int dx = 0; dx < dst_w; ++dx) {
        int sx = (int)std::floor(dx * scale_x);
        float fx = (float)((dx + 1) - (sx + 1) * inv_scale_x);
        fx = fx <= 0.f ? 0.f : fx - (float)std::floor(fx);
        if (sx < ksize / 2 - 1) {
            xmin = dx + 1;
            if (sx < 0) fx = 0.f, sx = 0;
        }
        if (sx + ksize / 2 >= width) {
            xmax = std::min(xmax, dx);
            if (sx >= width - 1) fx = 0.f, sx = width - 1;
        }
        xofs[(size_t)dx] = sx;
        cbuf[0] = 1.f - fx;
        cbuf[1] = fx;
        for (int k = 0; k < ksize; ++k)
            ialpha[(size_t)dx * ksize + k] = saturate_short_float(cbuf[k] * kResizeCoefScale);
    }
    for (int dy = 0; dy < dst_h; ++dy) {
        int sy = (int)std::floor(dy * scale_y);
        float fy = (float)((dy + 1) - (sy + 1) * inv_scale_y);
        fy = fy <= 0.f ? 0.f : fy - (float)std::floor(fy);
        yofs[(size_t)dy] = sy;
        cbuf[0] = 1.f - fy;
        cbuf[1] = fy;
        for (int k = 0; k < ksize; ++k)
            ibeta[(size_t)dy * ksize + k] = saturate_short_float(cbuf[k] * kResizeCoefScale);
    }
    const int bufstep = (dst_w + 15) & ~15;
    std::vector<int> rows((size_t)ksize * bufstep);
    std::vector<uint8_t> dst((size_t)dst_w * dst_h);
    for (int dy = 0; dy < dst_h; ++dy) {
        const int sy0 = yofs[(size_t)dy];
        for (int k = 0; k < ksize; ++k) {
            const int sy = resize_clip(sy0 - 1 + 1 + k, 0, height);
            const uint8_t * S = src + (size_t)sy * width;
            int * D = rows.data() + (size_t)k * bufstep;
            for (int dx = 0; dx < dst_w; ++dx) {
                const int16_t * a = ialpha.data() + (size_t)dx * ksize;
                const int sx = xofs[(size_t)dx];
                if (dx < xmax)
                    D[dx] = S[sx] * a[0] + S[sx + 1] * a[1];
                else
                    D[dx] = S[sx] * ONE;
            }
        }
        const int16_t * b = ibeta.data() + (size_t)dy * ksize;
        uint8_t * out = dst.data() + (size_t)dy * dst_w;
        for (int dx = 0; dx < dst_w; ++dx) {
            const int s0 = rows[(size_t)dx] >> 4, s1 = rows[(size_t)bufstep + dx] >> 4;
            const int val = (((b[0] * s0) >> 16) + ((b[1] * s1) >> 16) + 2) >> 2;
            out[dx] = saturate_u8(val);
        }
    }
    return dst;
}

std::vector<uint8_t> scale_to_height(const uint8_t * gray, int w, int h, int line_height, int max_width) {
    const int natural = (int)std::nearbyint((double)w * line_height / (double)h);
    const int new_w = std::max(8, std::min(max_width, natural));
    if (h < line_height) return resize_cubic_u8(gray, w, h, new_w, line_height);
    return resize_area_u8(gray, w, h, new_w, line_height);
}

// ---------------------------------------------------------------------------
// UTF-8 and upstream BiDi (waraqa/bidi.py logical_from_visual first candidate)
// ---------------------------------------------------------------------------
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

enum bidi_class_kind { BC_L, BC_EN, BC_AN, BC_R, BC_AL, BC_NSM, BC_ON };

bidi_class_kind bidi_class(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return BC_L;
    if (cp >= '0' && cp <= '9') return BC_EN;
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9)) return BC_AN;
    if (cp == 0xFD3E || cp == 0xFD3F) return BC_ON; // ornate parentheses are ON
    if ((cp >= 0x0621 && cp <= 0x063F) || (cp >= 0x0641 && cp <= 0x064A) || (cp >= 0x066E && cp <= 0x06D5) ||
        (cp >= 0xFB50 && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF) || cp == 0x0671)
        return BC_AL;
    if ((cp >= 0x0610 && cp <= 0x061A) || (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670 ||
        (cp >= 0x06D6 && cp <= 0x06ED))
        return BC_NSM;
    return BC_ON;
}

bool has_rtl(const std::vector<uint32_t> & cps) {
    bool saw_l = false;
    bool saw_an = false, saw_ar_punct = false;
    for (uint32_t cp : cps) {
        const bidi_class_kind b = bidi_class(cp);
        if (b == BC_AL || b == BC_R) return true;
        if (b == BC_L) saw_l = true;
        if (b == BC_AN) saw_an = true;
        if (cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x00AB || cp == 0x00BB) saw_ar_punct = true;
    }
    if (saw_l) return false;
    return saw_an || saw_ar_punct;
}

uint32_t mirror_cp(uint32_t cp) {
    switch (cp) {
    case '(':
        return ')';
    case ')':
        return '(';
    case '[':
        return ']';
    case ']':
        return '[';
    case '{':
        return '}';
    case '}':
        return '{';
    case '<':
        return '>';
    case '>':
        return '<';
    case 0x00AB:
        return 0x00BB;
    case 0x00BB:
        return 0x00AB;
    case 0x2039:
        return 0x203A;
    case 0x203A:
        return 0x2039;
    default:
        return cp;
    }
}

int open_brackets(const std::vector<uint32_t> & cps, int start, int last) {
    int n = 0;
    for (int i = start; i <= last; ++i) {
        const uint32_t cp = cps[(size_t)i];
        if (cp == '(' || cp == '[' || cp == '{')
            ++n;
        else if (cp == ')' || cp == ']' || cp == '}')
            --n;
    }
    return n;
}

std::string logical_from_visual_str(const std::string & visual) {
    const std::vector<uint32_t> cps = utf8_decode(visual);
    if (!has_rtl(cps)) return visual;
    enum kind { K_LTR, K_RTL, K_DIGIT, K_NEUTRAL };
    auto kind_of = [](uint32_t cp) {
        const bidi_class_kind b = bidi_class(cp);
        if (b == BC_L) return K_LTR;
        if (b == BC_R || b == BC_AL) return K_RTL;
        if (b == BC_EN || b == BC_AN) return K_DIGIT;
        return K_NEUTRAL;
    };
    const int n = (int)cps.size();
    std::vector<kind> kinds((size_t)n);
    for (int i = 0; i < n; ++i) kinds[(size_t)i] = kind_of(cps[(size_t)i]);
    std::vector<std::vector<uint32_t>> tokens;
    int i = 0;
    const bool digits_join = true;
    while (i < n) {
        const kind k = kinds[(size_t)i];
        const bool starts_ltr = k == K_LTR || (digits_join && k == K_DIGIT);
        if (starts_ltr) {
            // Upstream _islands carries ONE kind per token (either all ltr or
            // all digit), so a switch between Latin and digits ends the token.
            const kind token_kind = (k == K_LTR) ? K_LTR : K_DIGIT;
            int j = i, last = i;
            auto is_kind = [&](int idx) {
                const kind kk = kinds[(size_t)idx];
                if (token_kind == K_LTR) return kk == K_LTR;
                return kk == K_DIGIT;
            };
            while (j < n && kinds[(size_t)j] != K_RTL &&
                   !((kinds[(size_t)j] == K_LTR || kinds[(size_t)j] == K_DIGIT) && !is_kind(j))) {
                if (is_kind(j)) last = j;
                ++j;
            }
            while (last + 1 < n) {
                const uint32_t cp = cps[(size_t)last + 1];
                if ((cp == ')' || cp == ']' || cp == '}') && open_brackets(cps, i, last) > 0)
                    ++last;
                else
                    break;
            }
            tokens.emplace_back(cps.begin() + i, cps.begin() + last + 1);
            i = last + 1;
        } else {
            tokens.push_back({ mirror_cp(cps[(size_t)i]) });
            ++i;
        }
    }
    std::string out;
    for (auto it = tokens.rbegin(); it != tokens.rend(); ++it)
        for (uint32_t cp : *it) utf8_append(out, cp);
    return out;
}

bool is_py_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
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

struct waraqa_ocr_context {
    core_gguf::WeightLoad wl;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * logits = nullptr;

    int line_height = 64;
    int max_width = 2048;
    int num_classes = 0;
    int hidden = 384;
    int ffn = 1536;
    int num_layers = 6;
    int num_heads = 6;
    int head_dim = 64;
    int proj_in = 1024;
    int stem_c[4] = { 32, 64, 96, 128 };
    std::string version;
    std::vector<std::string> alphabet; // size num_classes - 1
    int canvas_width = 0;

    std::vector<float> input_host;
    std::vector<float> mask_host;
    std::string result;
    std::string visual;
    std::vector<float> last_confidences;
    std::vector<float> last_logits;
    int last_steps = 0;
    float last_confidence = 0.0f;
    waraqa_ocr_timing last_timing = {};
};

namespace {

ggml_tensor * req(waraqa_ocr_context * c, const std::string & name) {
    return core_gguf::require(c->wl.tensors, name.c_str(), "waraqa");
}

ggml_tensor * bias2d(ggml_context * g, ggml_tensor * b) {
    return ggml_reshape_2d(g, b, b->ne[0], 1);
}

ggml_tensor * layer_norm(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = ggml_norm(g, x, 1e-5f);
    y = ggml_mul(g, y, bias2d(g, w));
    y = ggml_add(g, y, bias2d(g, b));
    return y;
}

ggml_tensor * linear(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(g, ggml_mul_mat(g, w, x), bias2d(g, b));
}

bool build_graph(waraqa_ocr_context * c, int canvas_width) {
    if (c->canvas_width != 0) {
        c->canvas_width = 0;
        c->input = nullptr;
        c->mask = nullptr;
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
    const int T = canvas_width / 4;
    const int feat_h = c->line_height / 8;
    ggml_init_params ip = { 128ull * 1024u * 1024u, nullptr, true };
    c->graph_ctx = ggml_init(ip);
    if (!c->graph_ctx) return false;
    ggml_context * g = c->graph_ctx;

    c->input = ggml_new_tensor_4d(g, GGML_TYPE_F32, canvas_width, c->line_height, 1, 1);
    ggml_set_name(c->input, "waraqa.input");
    ggml_set_input(c->input);
    ggml_tensor * x = c->input;

    auto conv = [&](ggml_tensor * in, const char * wname, const char * bname, int sw, int sh) {
        ggml_tensor * w = req(c, wname);
        ggml_tensor * y = ggml_conv_2d(g, w, in, sw, sh, 1, 1, 1, 1);
        if (bname) {
            ggml_tensor * b = req(c, bname);
            y = ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
        }
        return y;
    };
    auto gelu = [&](ggml_tensor * t) { return ggml_gelu_erf(g, t); };
    // Named, output-marked stage tensors for the crispembed-diff harness
    // (tools/dump_waraqa_reference.py); ggml_set_output keeps their buffers
    // alive until the graph returns.
    auto stage = [&](ggml_tensor * t, const std::string & name) {
        ggml_set_name(t, name.c_str());
        ggml_set_output(t);
        return t;
    };
    std::string lp = "waraqa.l";

    x = stage(gelu(conv(x, "stem.0.weight", "stem.0.bias", 2, 2)), "waraqa.stem0");
    x = stage(gelu(conv(x, "stem.1.weight", "stem.1.bias", 1, 1)), "waraqa.stem1");
    x = stage(gelu(conv(x, "stem.2.weight", "stem.2.bias", 2, 2)), "waraqa.stem2");
    {
        ggml_tensor * t = gelu(conv(x, "stem.3.a.weight", "stem.3.a.bias", 1, 1));
        t = conv(t, "stem.3.b.weight", "stem.3.b.bias", 1, 1);
        x = stage(gelu(ggml_add(g, x, t)), "waraqa.stem3");
    }
    x = stage(gelu(conv(x, "stem.4.weight", "stem.4.bias", 1, 2)), "waraqa.stem4");
    {
        ggml_tensor * t = gelu(conv(x, "stem.5.a.weight", "stem.5.a.bias", 1, 1));
        t = conv(t, "stem.5.b.weight", "stem.5.b.bias", 1, 1);
        x = stage(gelu(ggml_add(g, x, t)), "waraqa.stem5");
    }

    // [T, feat_h, c3, 1] -> [feat_h, c3, T] -> [feat_h * c3, T]
    x = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
    x = ggml_reshape_2d(g, x, (int64_t)feat_h * c->stem_c[3], T);
    x = stage(linear(g, x, req(c, "proj.weight"), req(c, "proj.bias")), "waraqa.proj");

    // Depthwise positional convolution, kernel 9, pad 4, zero padding.
    {
        ggml_tensor * padded = ggml_pad_ext(g, x, 0, 0, 4, 4, 0, 0, 0, 0);
        ggml_tensor * acc = nullptr;
        for (int k = 0; k < 9; ++k) {
            ggml_tensor * wk = req(c, "pos.weight." + std::to_string(k));
            ggml_tensor * window = ggml_view_2d(g, padded, c->hidden, T, padded->nb[1], (size_t)k * padded->nb[1]);
            ggml_tensor * term = ggml_mul(g, window, bias2d(g, wk));
            acc = k == 0 ? term : ggml_add(g, acc, term);
        }
        acc = ggml_add(g, acc, bias2d(g, req(c, "pos.bias")));
        x = stage(ggml_add(g, x, acc), "waraqa.pos_add");
    }

    c->mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, T, 1);
    ggml_set_name(c->mask, "waraqa.mask");
    ggml_set_input(c->mask);

    const int qkv_dim = 3 * c->hidden;
    for (int layer = 0; layer < c->num_layers; ++layer) {
        const std::string p = "enc.blk." + std::to_string(layer) + ".";
        const std::string ln = lp + std::to_string(layer) + ".";
        ggml_tensor * xn = stage(layer_norm(g, x, req(c, p + "norm1.weight"), req(c, p + "norm1.bias")), ln + "norm1");
        ggml_tensor * qkv =
            stage(linear(g, xn, req(c, p + "attn.qkv.weight"), req(c, p + "attn.qkv.bias")), ln + "qkv");
        if (qkv->ne[0] != qkv_dim) {
            fprintf(stderr, "waraqa: qkv width %lld != %d\n", (long long)qkv->ne[0], qkv_dim);
            return false;
        }
        const float qk_scale = (float)(1.0 / std::sqrt(std::sqrt((double)c->head_dim)));
        ggml_tensor * ctx = nullptr;
        for (int h = 0; h < c->num_heads; ++h) {
            const int64_t off = (int64_t)h * c->head_dim;
            ggml_tensor * qh = ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)off * qkv->nb[0]));
            ggml_tensor * kh =
                ggml_cont(g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(c->hidden + off) * qkv->nb[0]));
            ggml_tensor * vh = ggml_cont(
                g, ggml_view_2d(g, qkv, c->head_dim, T, qkv->nb[1], (size_t)(2 * c->hidden + off) * qkv->nb[0]));
            qh = ggml_scale(g, qh, qk_scale);
            kh = ggml_scale(g, kh, qk_scale);
            ggml_tensor * scores = ggml_mul_mat(g, kh, qh); // [T_k, T_q]
            ggml_tensor * mask_rep = ggml_repeat(g, c->mask, scores);
            scores = ggml_add(g, scores, mask_rep);
            ggml_tensor * probs = ggml_soft_max(g, scores);
            ggml_tensor * vt = ggml_cont(g, ggml_transpose(g, vh)); // [T_k, head_dim]
            ggml_tensor * out_h = ggml_mul_mat(g, probs, vt);       // [T_q, head_dim]
            out_h = ggml_cont(g, ggml_transpose(g, out_h));         // [head_dim, T]
            ctx = h == 0 ? out_h : ggml_concat(g, ctx, out_h, 0);
        }
        ggml_tensor * attn = linear(g, ctx, req(c, p + "attn.out.weight"), req(c, p + "attn.out.bias"));
        x = stage(ggml_add(g, x, attn), ln + "attn_resid");

        ggml_tensor * xn2 = stage(layer_norm(g, x, req(c, p + "norm2.weight"), req(c, p + "norm2.bias")), ln + "norm2");
        ggml_tensor * ff = linear(g, xn2, req(c, p + "ffn.up.weight"), req(c, p + "ffn.up.bias"));
        ff = stage(gelu(ff), ln + "ffn_gelu");
        ggml_tensor * ffn_out =
            stage(linear(g, ff, req(c, p + "ffn.down.weight"), req(c, p + "ffn.down.bias")), ln + "ffn_linear");
        x = stage(ggml_add(g, x, ffn_out), ln + "out");
    }

    x = stage(layer_norm(g, x, req(c, "enc.norm.weight"), req(c, "enc.norm.bias")), "waraqa.final_norm");
    c->logits = linear(g, x, req(c, "head.weight"), req(c, "head.bias"));
    ggml_set_name(c->logits, "waraqa.logits");
    ggml_set_output(c->logits);

    c->graph = ggml_new_graph_custom(g, 65536, false);
    ggml_build_forward_expand(c->graph, c->logits);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->alloc || !ggml_gallocr_alloc_graph(c->alloc, c->graph)) return false;
    c->canvas_width = canvas_width;
    return true;
}

void decode_logits(waraqa_ocr_context * c, int T) {
    const int C = c->num_classes;
    int L = c->last_steps;
    if (L < 0) L = 0;
    if (L > T) L = T;
    std::string visual;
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
            if ((size_t)(best - 1) < c->alphabet.size()) visual += c->alphabet[(size_t)(best - 1)];
            confidences.push_back(peak);
        } else if (best != 0 && !confidences.empty()) {
            confidences.back() = std::max(confidences.back(), peak);
        }
        previous = best;
    }
    visual = py_strip(visual);
    c->visual = visual;
    c->result = py_strip(logical_from_visual_str(visual));
    c->last_confidence = 0.0f;
    if (!confidences.empty()) {
        double sum = 0.0;
        for (float v : confidences) sum += v;
        c->last_confidence = (float)(sum / confidences.size());
    }
    c->last_confidences = std::move(confidences);
}

bool recognize_gray_internal(waraqa_ocr_context * c, const uint8_t * gray, int w, int h, int * out_len) {
    if (!c || !gray || w <= 0 || h <= 0) return false;
    const auto total_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> resized = scale_to_height(gray, w, h, c->line_height, c->max_width);
    const int new_w = (int)resized.size() / c->line_height;
    const int canvas = ((new_w + 16 + 3) / 4) * 4;
    const auto preprocess_end = std::chrono::steady_clock::now();
    if (canvas != c->canvas_width && !build_graph(c, canvas)) return false;
    const int T = canvas / 4;
    c->input_host.assign((size_t)canvas * c->line_height, 0.0f);
    for (int y = 0; y < c->line_height; ++y) {
        const uint8_t * row = resized.data() + (size_t)y * new_w;
        float * dst = c->input_host.data() + (size_t)y * canvas;
        for (int x = 0; x < new_w; ++x) dst[x] = 1.0f - (float)row[x] / 255.0f;
    }
    int L = (new_w + 3) / 4;
    if (L > T) L = T;
    c->mask_host.assign((size_t)T, 0.0f);
    for (int k = 0; k < T; ++k) c->mask_host[(size_t)k] = k < L ? 0.0f : -INFINITY;
    c->last_steps = L;
    ggml_backend_tensor_set(c->input, c->input_host.data(), 0, c->input_host.size() * sizeof(float));
    ggml_backend_tensor_set(c->mask, c->mask_host.data(), 0, c->mask_host.size() * sizeof(float));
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
    if (core_env::on("CRISPEMBED_WARAQA_BENCH")) {
        fprintf(stderr, "[waraqa-bench] preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms canvas=%d steps=%d\n",
                c->last_timing.preprocess_ms, c->last_timing.graph_ms, c->last_timing.decode_ms,
                c->last_timing.total_ms, canvas, L);
    }
    if (out_len) *out_len = (int)c->result.size();
    return true;
}

} // namespace

static bool copy_waraqa_graph_tensor(ggml_cgraph * graph, const std::string & name, std::vector<float> & out) {
    ggml_tensor * t = ggml_graph_get_tensor(graph, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "waraqa-diff: missing/non-F32 graph tensor '%s'\n", name.c_str());
        return false;
    }
    out.resize((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return true;
}

extern "C" int waraqa_ocr_diff(waraqa_ocr_context * c, const char * ref_path) {
    if (!c || !c->graph || !ref_path) return 1;
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    auto check = [&](const std::string & ref_name, const std::string & graph_name, const float * data, size_t n,
                     int row_dim = -1) {
        if (!ref.has(ref_name)) {
            fprintf(stderr, "waraqa-diff: reference is missing '%s'\n", ref_name.c_str());
            failures++;
            return;
        }
        auto report = ref.compare(ref_name, data, n, row_dim);
        const bool pass = report.is_pass(0.999f);
        printf("%-20s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", ref_name.c_str(),
               report.cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };
    if (!ref.has("input_image")) {
        fprintf(stderr, "waraqa-diff: reference is missing 'input_image'\n");
        failures++;
    } else {
        const int row_dim = -1;
        auto report = ref.compare("input_image", c->input_host.data(), c->input_host.size(), row_dim);
        const bool pass = report.is_pass(0.999f);
        printf("%-20s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", "input_image",
               report.cos_min, report.cos_global, report.max_abs, report.rms, report.mine_norm, report.ref_norm,
               pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    }
    std::vector<float> raw;
    static const char * stem_names[] = { "stem0", "stem1", "stem2", "stem3", "stem4", "stem5", "proj", "pos_add" };
    for (const char * name : stem_names) {
        if (!copy_waraqa_graph_tensor(c->graph, std::string("waraqa.") + name, raw)) {
            failures++;
            continue;
        }
        check(name, std::string("waraqa.") + name, raw.data(), raw.size());
    }
    for (int layer = 0; layer < c->num_layers; ++layer) {
        const std::string ln = "l" + std::to_string(layer) + "_";
        static const char * suffixes[] = { "norm1", "qkv", "attn_resid", "norm2", "ffn_gelu", "ffn_linear", "out" };
        for (const char * suffix : suffixes) {
            const std::string ref_name = ln + suffix;
            if (!copy_waraqa_graph_tensor(c->graph, std::string("waraqa.l") + std::to_string(layer) + "." + suffix,
                                          raw)) {
                failures++;
                continue;
            }
            check(ref_name, std::string("waraqa.l") + std::to_string(layer) + "." + suffix, raw.data(), raw.size());
        }
    }
    if (!copy_waraqa_graph_tensor(c->graph, "waraqa.final_norm", raw)) {
        failures++;
    } else {
        check("final_norm", "waraqa.final_norm", raw.data(), raw.size());
    }
    if (!copy_waraqa_graph_tensor(c->graph, "waraqa.logits", raw)) {
        failures++;
    } else {
        check("logits", "waraqa.logits", raw.data(), raw.size());
    }
    const std::string expected = ref.meta("waraqa.decoded");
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

extern "C" waraqa_ocr_context * waraqa_ocr_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * c = new waraqa_ocr_context();
    c->backend = ggml_backend_cpu_init();
    if (!c->backend) {
        delete c;
        return nullptr;
    }
    ggml_backend_cpu_set_n_threads(c->backend, std::max(1, n_threads));
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) {
        waraqa_ocr_free(c);
        return nullptr;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    if (arch != "waraqa") {
        fprintf(stderr, "waraqa: unexpected architecture '%s'\n", arch.c_str());
        core_gguf::free_metadata(meta);
        waraqa_ocr_free(c);
        return nullptr;
    }
    c->version = core_gguf::kv_str(meta, "waraqa.version", "unknown");
    c->line_height = (int)core_gguf::kv_u32(meta, "waraqa.line_height", 64);
    c->max_width = (int)core_gguf::kv_u32(meta, "waraqa.max_width", 2048);
    c->num_classes = (int)core_gguf::kv_u32(meta, "waraqa.num_classes", 0);
    c->hidden = (int)core_gguf::kv_u32(meta, "waraqa.hidden_size", 384);
    c->proj_in = (int)core_gguf::kv_u32(meta, "waraqa.proj_in", 1024);
    c->ffn = (int)core_gguf::kv_u32(meta, "waraqa.ffn_size", 1536);
    c->num_layers = (int)core_gguf::kv_u32(meta, "waraqa.num_layers", 6);
    c->num_heads = (int)core_gguf::kv_u32(meta, "waraqa.num_heads", 6);
    if (core_gguf::kv_u32(meta, "waraqa.format_version", 0) != 1) {
        fprintf(stderr, "waraqa: unsupported format_version\n");
        core_gguf::free_metadata(meta);
        waraqa_ocr_free(c);
        return nullptr;
    }
    const uint32_t nstem = core_gguf::kv_u32(meta, "waraqa.stem_channels", 4);
    if (nstem != 4) {
        fprintf(stderr, "waraqa: expected 4 stem channel stages, got %u\n", nstem);
        core_gguf::free_metadata(meta);
        waraqa_ocr_free(c);
        return nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        char key[64];
        snprintf(key, sizeof(key), "waraqa.stem.c%d", i);
        c->stem_c[i] = (int)core_gguf::kv_u32(meta, key, 0);
        if (c->stem_c[i] <= 0) {
            fprintf(stderr, "waraqa: missing positive %s\n", key);
            core_gguf::free_metadata(meta);
            waraqa_ocr_free(c);
            return nullptr;
        }
    }
    c->alphabet = core_gguf::kv_str_array(meta, "waraqa.alphabet");
    core_gguf::free_metadata(meta);
    if (c->line_height <= 0 || c->line_height % 8 != 0 || c->num_classes <= 0 ||
        c->alphabet.size() + 1 != (size_t)c->num_classes || c->num_heads <= 0 || c->hidden % c->num_heads != 0) {
        fprintf(stderr,
                "waraqa: inconsistent GGUF metadata (line_height=%d classes=%d alphabet=%zu heads=%d hidden=%d)\n",
                c->line_height, c->num_classes, c->alphabet.size(), c->num_heads, c->hidden);
        waraqa_ocr_free(c);
        return nullptr;
    }
    c->head_dim = c->hidden / c->num_heads;
    if (c->line_height / 8 * c->stem_c[3] != c->proj_in) {
        fprintf(stderr, "waraqa: proj_in mismatch (feature %d * c3 %d != %d)\n", c->line_height / 8, c->stem_c[3],
                c->proj_in);
        waraqa_ocr_free(c);
        return nullptr;
    }
    if (!core_gguf::load_weights(model_path, c->backend, "waraqa", c->wl)) {
        waraqa_ocr_free(c);
        return nullptr;
    }
    return c;
}

extern "C" void waraqa_ocr_free(waraqa_ocr_context * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->graph_ctx) ggml_free(c->graph_ctx);
    core_gguf::free_weights(c->wl);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

extern "C" const char * waraqa_ocr_recognize_gray(waraqa_ocr_context * c, const uint8_t * gray, int width, int height,
                                                  int * out_len) {
    if (!c || !gray) return nullptr;
    if (!recognize_gray_internal(c, gray, width, height, out_len)) return nullptr;
    return c->result.c_str();
}

extern "C" const char * waraqa_ocr_recognize(waraqa_ocr_context * c, const uint8_t * pixels, int width, int height,
                                             int channels, int * out_len) {
    if (!c || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4) return nullptr;
    if (channels == 1) return waraqa_ocr_recognize_gray(c, pixels, width, height, out_len);
    std::vector<uint8_t> gray;
    if (channels == 3 || channels == 4) {
        // Pack RGB triples and use the cv2 RGB2GRAY fixed-point luma.
        std::vector<uint8_t> rgb((size_t)width * height * 3);
        for (size_t i = 0; i < (size_t)width * height; ++i)
            for (int k = 0; k < 3; ++k) rgb[i * 3 + (size_t)k] = pixels[i * (size_t)channels + (size_t)k];
        gray = cv_compat::rgb_to_gray_u8(rgb.data(), width, height);
    } else {
        gray.assign(pixels, pixels + (size_t)width * height * channels);
    }
    return waraqa_ocr_recognize_gray(c, gray.data(), width, height, out_len);
}

extern "C" int waraqa_ocr_line_height(const waraqa_ocr_context * c) {
    return c ? c->line_height : 0;
}
extern "C" int waraqa_ocr_max_width(const waraqa_ocr_context * c) {
    return c ? c->max_width : 0;
}
extern "C" int waraqa_ocr_num_classes(const waraqa_ocr_context * c) {
    return c ? c->num_classes : 0;
}
extern "C" float waraqa_ocr_last_confidence(const waraqa_ocr_context * c) {
    return c ? c->last_confidence : 0.0f;
}
extern "C" const char * waraqa_ocr_last_visual(const waraqa_ocr_context * c) {
    return c ? c->visual.c_str() : nullptr;
}
extern "C" const float * waraqa_ocr_last_confidences(const waraqa_ocr_context * c, int * count) {
    if (count) *count = c ? (int)c->last_confidences.size() : 0;
    return c && !c->last_confidences.empty() ? c->last_confidences.data() : nullptr;
}
extern "C" const float * waraqa_ocr_last_logits(const waraqa_ocr_context * c, int * time_steps, int * classes) {
    if (time_steps) *time_steps = c ? c->last_steps : 0;
    if (classes) *classes = c ? c->num_classes : 0;
    return c && !c->last_logits.empty() ? c->last_logits.data() : nullptr;
}
extern "C" bool waraqa_ocr_last_timing(const waraqa_ocr_context * c, waraqa_ocr_timing * timing) {
    if (!c || !timing) return false;
    *timing = c->last_timing;
    return true;
}
extern "C" const char * waraqa_ocr_logical_from_visual(const char * visual) {
    static thread_local std::string buffer;
    buffer = visual ? logical_from_visual_str(py_strip(visual)) : std::string();
    return buffer.c_str();
}
