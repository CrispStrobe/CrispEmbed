#pragma once
// Shared by eynollah_ocr.cpp and eynollah_seg.cpp: weights expanded to F32 and a
// graph that is built once per context.
#include "core/env_gate.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace eynollah {

struct Model {
    ggml_backend_t backend = nullptr;
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    core_gguf::tensor_map tensors;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t alloc = nullptr;

    ~Model() {
        if (alloc) ggml_gallocr_free(alloc);
        if (graph_ctx) ggml_free(graph_ctx);
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (backend) ggml_backend_free(backend);
    }

    // The CPU matrix product is much faster on F32 kernels, so F16 files are expanded here.
    bool load(const char * path, int n_threads, const char * tag) {
        backend = core_cpu_backend::init();
        if (!backend) return false;
        core_cpu_backend::set_n_threads(backend, std::max(1, n_threads));
        core_gguf::WeightLoad file;
        if (!core_gguf::load_weights(path, backend, tag, file)) return false;
        weight_ctx = ggml_init({ ggml_tensor_overhead() * (file.tensors.size() + 1), nullptr, true });
        bool ok = weight_ctx != nullptr;
        for (const auto & [name, t] : file.tensors) {
            if (!ok) break;
            ok = t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16;
            if (!ok) fprintf(stderr, "%s: %s is neither F32 nor F16\n", tag, name.c_str());
            ggml_tensor * copy = ggml_new_tensor(weight_ctx, GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
            ggml_set_name(copy, name.c_str());
            tensors[name] = copy;
        }
        if (ok) weight_buf = ggml_backend_alloc_ctx_tensors(weight_ctx, backend);
        ok = ok && weight_buf;
        std::vector<ggml_fp16_t> half;
        std::vector<float> full;
        for (const auto & [name, t] : file.tensors) {
            if (!ok) break;
            const size_t n = (size_t)ggml_nelements(t);
            full.resize(n);
            if (t->type == GGML_TYPE_F16) {
                half.resize(n);
                ggml_backend_tensor_get(t, half.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(half.data(), full.data(), (int64_t)n);
            } else {
                ggml_backend_tensor_get(t, full.data(), 0, n * sizeof(float));
            }
            ggml_backend_tensor_set(tensors[name], full.data(), 0, n * sizeof(float));
        }
        core_gguf::free_weights(file);
        return ok;
    }

    // Looks a weight up and checks its shape, so a damaged file fails at load.
    ggml_tensor * get(const std::string & name, std::vector<int64_t> ne, std::string & error) const {
        ggml_tensor * t = core_gguf::try_get(tensors, name.c_str());
        ne.resize(GGML_MAX_DIMS, 1);
        if (!t || !std::equal(ne.begin(), ne.end(), t->ne)) {
            if (error.empty()) error = (t ? "unexpected shape: " : "missing tensor: ") + name;
            return nullptr;
        }
        return t;
    }

    bool begin(size_t nodes) {
        graph_ctx =
            ggml_init({ ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true });
        if (graph_ctx) graph = ggml_new_graph_custom(graph_ctx, nodes, false);
        return graph != nullptr;
    }

    bool finish(ggml_tensor * out) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return alloc && ggml_gallocr_alloc_graph(alloc, graph);
    }

    bool compute() { return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS; }
};

// y = conv(x) + bias on [W, H, C, N].
inline ggml_tensor * conv(ggml_context * g, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int stride, int pad) {
    ggml_tensor * y = ggml_conv_2d_direct(g, w, x, stride, stride, pad, pad, 1, 1);
    return ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
}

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
