// SPDX-License-Identifier: Apache-2.0
#include "pp_doclayout_v4_internal.h"
#include "core/env_gate.h"
#include "core/sha256.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace pp_doclayout_v4 {
namespace {
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
thread_local const Trace * observer = nullptr;
struct Scope {
    const Trace * previous = observer;
    explicit Scope(const Trace & fn) { observer = &fn; }
    ~Scope() { observer = previous; }
};
} // namespace

void trace(const std::string & name, const Tensor & t) {
    if (observer && *observer) (*observer)(name, t.data.data(), t.n, t.c);
}

Weights::Weights(const char * path) {
    // Bind metadata, key mapping and all payloads to the reviewed conversion.
    // Parse the same bytes we hashed, including when a file is being replaced.
    constexpr size_t bytes = 137692864;
    if (!path || !*path) throw std::invalid_argument("missing PP-DocLayoutV4 path");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != std::streamoff(bytes))
        throw std::runtime_error("expected PP-DocLayoutV4 native F32 GGUF (--runtime)");
    std::vector<uint8_t> buf(bytes);
    if (!input.seekg(0).read(reinterpret_cast<char *>(buf.data()), bytes))
        throw std::runtime_error("incomplete PP-DocLayoutV4 GGUF");
    core_sha256::sha256_state hash;
    core_sha256::sha256_update(hash, buf.data(), bytes);
    if (core_sha256::sha256_finish(hash) != "b71687e9f7a8581855e06a306c2748cf310f7e8a0e6ef8e77087c96c139ac841")
        throw std::runtime_error("PP-DocLayoutV4 runtime GGUF SHA-256 mismatch");
    ggml_context * raw = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_buffer(buf.data(), bytes, { true, &raw }),
                                                          gguf_free);
    Context ctx(raw, ggml_free);
    if (!g || !ctx) throw std::runtime_error("invalid PP-DocLayoutV4 GGUF");
    auto names = gguf_find_key(g.get(), "pp_doclayout_v4.names");
    if (names < 0 || gguf_get_arr_n(g.get(), names) != 889 || gguf_get_n_tensors(g.get()) != 889)
        throw std::runtime_error("invalid PP-DocLayoutV4 tensor inventory");
    for (int i = 0; i < 889; ++i) {
        const auto * tensor = ggml_get_tensor(ctx.get(), gguf_get_tensor_name(g.get(), i));
        if (!tensor || tensor->type != GGML_TYPE_F32) throw std::runtime_error("missing F32 tensor");
        auto & entry = entries[gguf_get_arr_str(g.get(), names, i)];
        for (int j = GGML_MAX_DIMS - 1; j >= 0; --j) entry.shape.push_back(int(tensor->ne[j]));
        const size_t offset = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), i);
        entry.data.resize(ggml_nelements(tensor));
        std::memcpy(entry.data.data(), buf.data() + offset, ggml_nbytes(tensor));
    }
}

const float * Weights::get(const std::string & key, std::initializer_list<int> shape) const {
    auto it = entries.find(key);
    if (it == entries.end()) throw std::runtime_error("missing PP-DocLayoutV4 tensor " + key);
    const auto & dims = it->second.shape;
    // GGML pads rank on the left of the original row-major shape.
    if (shape.size() > dims.size() || !std::equal(shape.begin(), shape.end(), dims.end() - shape.size()) ||
        !std::all_of(dims.begin(), dims.end() - shape.size(), [](int n) { return n == 1; }))
        throw std::runtime_error("wrong PP-DocLayoutV4 tensor shape for " + key);
    return it->second.data.data();
}

// Keep the F32 reference path independent of optional BLAS libraries. ggml's
// CPU matrix kernel operates directly on contiguous rows and weights.
void matmul(const float * a, const float * b, float * out, int m, int n, int k) {
    const size_t bytes = 4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false);
    Context ctx(ggml_init({ bytes, nullptr, true }), ggml_free);
    if (!ctx) throw std::bad_alloc();
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, m);
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    x->data = const_cast<float *>(a);
    w->data = const_cast<float *>(b);
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    y->data = out;
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, int64_t(m) * n * k > 8000000 ? 3 : 1, nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("PP-DocLayoutV4 matrix product failed");
}

Tensor linear(const Tensor & x, const Weights & w, const std::string & prefix, int out, bool bias) {
    Tensor y(x.n, out);
    matmul(x.data.data(), w.get(prefix + ".weight", { out, x.c }), y.data.data(), x.n, out, x.c);
    if (bias) {
        const float * b = w.get(prefix + ".bias", { out });
        for (int i = 0; i < x.n; ++i)
            for (int c = 0; c < out; ++c) y[i][c] += b[c];
    }
    return y;
}

void layer_norm(Tensor & x, const Weights & w, const std::string & prefix, float eps) {
    const float * weight = w.get(prefix + ".weight", { x.c });
    const float * bias = w.get(prefix + ".bias", { x.c });
    for (int i = 0; i < x.n; ++i) {
        float * row = x[i];
        double sum = 0, variance = 0;
        for (int j = 0; j < x.c; ++j) sum += row[j];
        const float mean = float(sum / x.c);
        for (int j = 0; j < x.c; ++j) {
            float delta = row[j] - mean;
            variance += delta * delta;
        }
        const float scale = 1.f / std::sqrt(float(variance / x.c) + eps);
        for (int j = 0; j < x.c; ++j) row[j] = (row[j] - mean) * scale * weight[j] + bias[j];
    }
}

void softmax(float * p, int n) {
    const float top = *std::max_element(p, p + n);
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += (p[i] = std::exp(p[i] - top));
    if (!(sum > 0) || !std::isfinite(sum)) throw std::runtime_error("invalid PP-DocLayoutV4 logits");
    for (int i = 0; i < n; ++i) p[i] /= float(sum);
}

Model::Model(const char * path) {
    if (!core_env::on("CRISPEMBED_PP_DOCLAYOUT_V4"))
        throw std::runtime_error("enable CRISPEMBED_PP_DOCLAYOUT_V4 for native layout");
    ggml_cpu_init();
    weights = std::make_shared<Weights>(path);
}

page_output Model::forward(const uint8_t * rgb, int width, int height, Trace fn) const {
    if (!rgb || width < 1 || height < 1 || int64_t(width) * height > 100000000)
        throw std::invalid_argument("invalid PP-DocLayoutV4 RGB8 image");
    Scope scope(fn);
    return decode(*weights, encode(*weights, rgb, width, height));
}
} // namespace pp_doclayout_v4
