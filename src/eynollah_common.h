#pragma once
// Shared by eynollah_ocr.cpp and eynollah_seg.cpp: a CPU graph that is built once per
// context, on images stored as [channels, width, height, batch].
//
// With the channels of a pixel side by side, a 1x1 convolution is one matrix product. A
// 3x3 convolution uses Winograd's F(4x4, 3x3): 36 matrix products on transformed 6x6
// blocks take a quarter of the multiplications. The transformed kernels need four times
// the memory, so small images keep the direct path. CRISPEMBED_EYNOLLAH_WINOGRAD=0 uses
// the direct path everywhere.
#include "core/env_gate.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace eynollah {

namespace ops {

// The rows [from, to) of n that this thread handles.
inline void share(int64_t n, int ith, int nth, int64_t & from, int64_t & to) {
    from = n * ith / nth;
    to = n * (ith + 1) / nth;
}

inline float * at(const ggml_tensor * t, int64_t x, int64_t y, int64_t b) {
    return (float *)((char *)t->data + x * t->nb[1] + y * t->nb[2] + b * t->nb[3]);
}

// dst [C, tiles, 36] = B^T d B for each 6x6 block of src [C, W, H, N], zero padded by one.
inline void winograd_in(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * src = dst->src[0];
    const int64_t C = src->ne[0], W = src->ne[1], H = src->ne[2], tw = (W + 3) / 4, th = (H + 3) / 4;
    const int64_t tiles = dst->ne[1];
    const std::vector<float> zero((size_t)C, 0.0f);
    std::vector<float> tmp((size_t)C * 36);
    const auto line = [C](const float * const d[6], float * const o[6]) {
        const float *a = d[0], *b = d[1], *c = d[2], *e = d[3], *f = d[4], *g = d[5];
        float *p = o[0], *q = o[1], *r = o[2], *s = o[3], *t = o[4], *u = o[5];
        for (int64_t i = 0; i < C; ++i) {
            const float x0 = f[i] - 4 * c[i], x1 = e[i] - 4 * b[i], x2 = f[i] - c[i], x3 = 2 * (e[i] - b[i]);
            p[i] = 4 * a[i] - 5 * c[i] + f[i];
            q[i] = x0 + x1;
            r[i] = x0 - x1;
            s[i] = x2 + x3;
            t[i] = x2 - x3;
            u[i] = 4 * b[i] - 5 * e[i] + g[i];
        }
    };
    int64_t from, to;
    share(th * src->ne[3], ith, nth, from, to);
    for (int64_t row = from; row < to; ++row)
        for (int64_t tx = 0; tx < tw; ++tx) {
            const int64_t b = row / th, y0 = row % th * 4 - 1, x0 = tx * 4 - 1, t = row * tw + tx;
            for (int r = 0; r < 6; ++r) {
                const float * d[6];
                float * o[6];
                for (int k = 0; k < 6; ++k) {
                    const int64_t x = x0 + k, y = y0 + r;
                    d[k] = x < 0 || y < 0 || x >= W || y >= H ? zero.data() : at(src, x, y, b);
                    o[k] = &tmp[(size_t)((r * 6 + k) * C)];
                }
                line(d, o);
            }
            for (int k = 0; k < 6; ++k) {
                const float * d[6];
                float * o[6];
                for (int r = 0; r < 6; ++r) {
                    d[r] = &tmp[(size_t)((r * 6 + k) * C)];
                    o[r] = (float *)dst->data + ((r * 6 + k) * tiles + t) * C;
                }
                line(d, o);
            }
        }
}

// dst [C, W, H, N] = A^T m A for each block of src [C, tiles, 36], cropped to W x H.
inline void winograd_out(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * src = dst->src[0];
    const int64_t C = dst->ne[0], W = dst->ne[1], H = dst->ne[2], tw = (W + 3) / 4, th = (H + 3) / 4;
    const int64_t tiles = src->ne[1];
    std::vector<float> tmp((size_t)C * 24), spare((size_t)C);
    const auto line = [C](const float * const d[6], float * const o[4]) {
        const float *a = d[0], *b = d[1], *c = d[2], *e = d[3], *f = d[4], *g = d[5];
        float *p = o[0], *q = o[1], *r = o[2], *s = o[3];
        for (int64_t i = 0; i < C; ++i) {
            const float x0 = b[i] + c[i], x1 = b[i] - c[i], x2 = e[i] + f[i], x3 = e[i] - f[i];
            p[i] = a[i] + x0 + x2;
            q[i] = x1 + 2 * x3;
            r[i] = x0 + 4 * x2;
            s[i] = x1 + 8 * x3 + g[i];
        }
    };
    int64_t from, to;
    share(th * dst->ne[3], ith, nth, from, to);
    for (int64_t row = from; row < to; ++row)
        for (int64_t tx = 0; tx < tw; ++tx) {
            const int64_t b = row / th, y0 = row % th * 4, t = row * tw + tx;
            for (int r = 0; r < 6; ++r) {
                const float * d[6];
                float * o[4];
                for (int k = 0; k < 6; ++k) d[k] = (const float *)src->data + ((r * 6 + k) * tiles + t) * C;
                for (int k = 0; k < 4; ++k) o[k] = &tmp[(size_t)((r * 4 + k) * C)];
                line(d, o);
            }
            for (int k = 0; k < 4; ++k) {
                const int64_t x = tx * 4 + k;
                if (x >= W) break;
                const float * d[6];
                float * o[4];
                for (int r = 0; r < 6; ++r) d[r] = &tmp[(size_t)((r * 4 + k) * C)];
                for (int r = 0; r < 4; ++r) o[r] = y0 + r < H ? at(dst, x, y0 + r, b) : spare.data();
                line(d, o);
            }
        }
}

struct Pool {
    int kw, kh, sw, sh;
};

inline void max_pool(ggml_tensor * dst, int ith, int nth, void * user) {
    const ggml_tensor * src = dst->src[0];
    const Pool & p = *(const Pool *)user;
    const int64_t C = dst->ne[0], W = dst->ne[1], H = dst->ne[2];
    int64_t from, to;
    share(H * dst->ne[3], ith, nth, from, to);
    for (int64_t row = from; row < to; ++row)
        for (int64_t x = 0; x < W; ++x) {
            float * o = at(dst, x, row % H, row / H);
            for (int j = 0; j < p.kh; ++j)
                for (int i = 0; i < p.kw; ++i) {
                    const float * s = at(src, x * p.sw + i, row % H * p.sh + j, row / H);
                    if (i + j == 0)
                        std::memcpy(o, s, (size_t)C * sizeof(float));
                    else
                        for (int64_t c = 0; c < C; ++c) o[c] = s[c] > o[c] ? s[c] : o[c];
                }
        }
}

// Bilinear doubling with half-pixel centres; the border repeats.
inline void upsample2(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * src = dst->src[0];
    const int64_t C = dst->ne[0], W = dst->ne[1], H = dst->ne[2], sw = src->ne[1], sh = src->ne[2];
    const auto near = [](int64_t v, int64_t n, int64_t & a, int64_t & b) { // weights 3/4 and 1/4
        a = v / 2;
        b = std::clamp(v % 2 ? a + 1 : a - 1, (int64_t)0, n - 1);
    };
    int64_t from, to;
    share(H * dst->ne[3], ith, nth, from, to);
    for (int64_t row = from; row < to; ++row) {
        int64_t y0, y1;
        near(row % H, sh, y0, y1);
        for (int64_t x = 0; x < W; ++x) {
            int64_t x0, x1;
            near(x, sw, x0, x1);
            const float *p = at(src, x0, y0, row / H), *q = at(src, x1, y0, row / H);
            const float *r = at(src, x0, y1, row / H), *s = at(src, x1, y1, row / H);
            float * o = at(dst, x, row % H, row / H);
            for (int64_t c = 0; c < C; ++c) o[c] = 0.5625f * p[c] + 0.1875f * (q[c] + r[c]) + 0.0625f * s[c];
        }
    }
}

} // namespace ops

struct Model {
    struct Weight {
        std::vector<int64_t> ne;
        std::vector<float> data;
    };
    ggml_backend_t backend = nullptr;
    std::map<std::string, Weight> file; // until finish()
    std::string error;
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> uploads;
    ggml_context * g = nullptr; // the graph's tensors
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    bool winograd = !core_env::explicitly_off("CRISPEMBED_EYNOLLAH_WINOGRAD");

    Model() = default;
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;
    ~Model() {
        if (alloc) ggml_gallocr_free(alloc);
        if (g) ggml_free(g);
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (backend) ggml_backend_free(backend);
    }

    // Reads all weights as F32: the CPU matrix product is much faster on F32 kernels.
    bool load(const char * path, int n_threads, const char * tag, size_t nodes) {
        backend = core_cpu_backend::init();
        if (!backend) return false;
        core_cpu_backend::set_n_threads(backend, std::max(1, n_threads));
        core_gguf::WeightLoad wl;
        if (!core_gguf::load_weights(path, backend, tag, wl)) return false;
        for (const auto & [name, t] : wl.tensors) {
            Weight & w = file[name];
            const size_t n = (size_t)ggml_nelements(t);
            w.ne.assign(t->ne, t->ne + GGML_MAX_DIMS);
            w.data.resize(n);
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(n);
                ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(half.data(), w.data.data(), (int64_t)n);
            } else if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, w.data.data(), 0, n * sizeof(float));
            } else {
                error = name + " is neither F32 nor F16";
            }
        }
        core_gguf::free_weights(wl);
        weight_ctx = ggml_init({ ggml_tensor_overhead() * (file.size() + 8), nullptr, true });
        g = ggml_init({ ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true });
        if (g) graph = ggml_new_graph_custom(g, nodes, false);
        return error.empty() && weight_ctx && graph;
    }

    // Takes a weight out of the file and checks its shape, so a damaged file fails at load.
    bool take(const std::string & name, std::vector<int64_t> ne, std::vector<float> & out) {
        const auto it = file.find(name);
        ne.resize(GGML_MAX_DIMS, 1);
        if (it == file.end() || it->second.ne != ne) {
            if (error.empty()) error = (it == file.end() ? "missing tensor: " : "unexpected shape: ") + name;
            return false;
        }
        out = std::move(it->second.data);
        file.erase(it);
        return true;
    }

    ggml_tensor * add_weight(std::vector<int64_t> ne, std::vector<float> data) {
        ne.resize(GGML_MAX_DIMS, 1);
        ggml_tensor * t = ggml_new_tensor(weight_ctx, GGML_TYPE_F32, GGML_MAX_DIMS, ne.data());
        uploads.emplace_back(t, std::move(data));
        return t;
    }

    ggml_tensor * weight(const std::string & name, std::vector<int64_t> ne) {
        std::vector<float> data;
        return take(name, ne, data) ? add_weight(std::move(ne), std::move(data)) : nullptr;
    }

    // x [in, ...] -> [out, ...]
    ggml_tensor * dense(const std::string & name, ggml_tensor * x, int64_t out) {
        if (!x) return nullptr;
        ggml_tensor * w = weight(name + ".weight", { x->ne[0], out });
        ggml_tensor * b = weight(name + ".bias", { out });
        return w && b ? ggml_add(g, ggml_mul_mat(g, w, x), b) : nullptr;
    }

    ggml_tensor * custom(ggml_tensor * x, std::array<int64_t, 4> ne, ggml_custom_op_t fun, void * user = nullptr) {
        return ggml_custom_4d(g, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], &x, 1, fun, GGML_N_TASKS_MAX, user);
    }

    ggml_tensor * max_pool(ggml_tensor * x, const ops::Pool & p) {
        static constexpr ops::Pool kinds[] = { { 2, 1, 2, 1 }, { 2, 2, 2, 2 }, { 3, 3, 2, 2 } };
        for (const ops::Pool & k : kinds)
            if (k.kw == p.kw && k.kh == p.kh && k.sw == p.sw && k.sh == p.sh)
                return custom(x, { x->ne[0], (x->ne[1] - p.kw) / p.sw + 1, (x->ne[2] - p.kh) / p.sh + 1, x->ne[3] },
                              ops::max_pool, (void *)&k);
        return nullptr;
    }

    ggml_tensor * upsample2(ggml_tensor * x) {
        return custom(x, { x->ne[0], x->ne[1] * 2, x->ne[2] * 2, x->ne[3] }, ops::upsample2);
    }

    // y = conv(x) + bias. The file stores kernels as [kw, kh, in, out].
    ggml_tensor * conv(const std::string & name, ggml_tensor * x, int64_t out, int kw, int kh, int stride, int pad) {
        if (!x) return nullptr;
        const int64_t in = x->ne[0], W = x->ne[1], H = x->ne[2], N = x->ne[3];
        std::vector<float> k;
        ggml_tensor * bias = weight(name + ".bias", { out });
        if (!bias || !take(name + ".weight", { kw, kh, in, out }, k)) return nullptr;
        ggml_tensor * y;
        if (kw == 1 && kh == 1 && pad == 0) {
            if (stride > 1) {
                x = ggml_view_4d(g, x, in, (W + stride - 1) / stride, (H + stride - 1) / stride, N,
                                 (size_t)stride * x->nb[1], (size_t)stride * x->nb[2], x->nb[3], 0);
                x = ggml_cont(g, x);
            }
            y = ggml_mul_mat(g, add_weight({ in, out }, std::move(k)), x);
        } else if (winograd && kw == 3 && kh == 3 && stride == 1 && pad == 1 && W * H >= 1024) {
            static const float G[6][3] = { { 1 / 4.f, 0, 0 },
                                           { -1 / 6.f, -1 / 6.f, -1 / 6.f },
                                           { -1 / 6.f, 1 / 6.f, -1 / 6.f },
                                           { 1 / 24.f, 1 / 12.f, 1 / 6.f },
                                           { 1 / 24.f, -1 / 12.f, 1 / 6.f },
                                           { 0, 0, 1 } };
            std::vector<float> t((size_t)(in * out * 36));
            for (int64_t o = 0; o < out; ++o)
                for (int64_t i = 0; i < in; ++i) {
                    const float * s = &k[(size_t)((o * in + i) * 9)];
                    for (int r = 0; r < 6; ++r)
                        for (int c = 0; c < 6; ++c) {
                            double v = 0;
                            for (int a = 0; a < 3; ++a)
                                for (int b = 0; b < 3; ++b) v += (double)G[r][a] * s[a * 3 + b] * G[c][b];
                            t[(size_t)(((r * 6 + c) * out + o) * in + i)] = (float)v;
                        }
                }
            const int64_t tiles = (W + 3) / 4 * ((H + 3) / 4) * N;
            y = custom(x, { in, tiles, 36, 1 }, ops::winograd_in);
            y = ggml_mul_mat(g, add_weight({ in, out, 36 }, std::move(t)), y);
            y = custom(y, { out, W, H, N }, ops::winograd_out);
        } else {
            y = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
            y = ggml_conv_2d_direct(g, add_weight({ kw, kh, in, out }, std::move(k)), y, stride, stride, pad, pad, 1,
                                    1);
            y = ggml_cont(g, ggml_permute(g, y, 1, 2, 0, 3));
        }
        return ggml_add(g, y, bias);
    }

    bool finish(ggml_tensor * out) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        weight_buf = ggml_backend_alloc_ctx_tensors(weight_ctx, backend);
        if (!weight_buf) return false;
        for (auto & [t, data] : uploads) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
        uploads.clear();
        file.clear();
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return alloc && ggml_gallocr_alloc_graph(alloc, graph);
    }

    bool compute() { return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS; }
};

// OpenCV INTER_NEAREST source index for each destination index.
inline std::vector<int> nearest_index(int src, int dst) {
    const double step = 1.0 / ((double)dst / src);
    std::vector<int> out((size_t)dst);
    for (int i = 0; i < dst; ++i) out[(size_t)i] = std::min((int)std::floor(i * step), src - 1);
    return out;
}

inline uint8_t gray_of(const uint8_t * p, int channels) {
    // OpenCV's fixed-point BT.601 weights.
    return channels < 3 ? p[0] : (uint8_t)((p[0] * 4899 + p[1] * 9617 + p[2] * 1868 + 8192) >> 14);
}

} // namespace eynollah
