// Standalone CPU graph and differential runner for fffoivos Greek OCR v0.11 x1.
#include "core/gguf_loader.h"
#include "core/nfc.h"
#include "crispembed_diff.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using T = ggml_tensor *;
using std::string;

struct CompactGraph {
    ggml_context * g;
    ggml_context * weights;
    std::vector<std::pair<string, T>> taps;

    T tap(const string & name, T x) {
        ggml_set_output(x);
        taps.emplace_back(name, x);
        return x;
    }

    T get(const string & name) {
        auto w = ggml_get_tensor(weights, name.c_str());
        if (!w) throw std::runtime_error("Missing tensor " + name);
        return w;
    }

    T linear(const string & name, T x) {
        return ggml_add(g, ggml_mul_mat(g, get(name + ".weight"), x), get(name + ".bias"));
    }

    T norm(const string & name, T x) {
        auto y = ggml_mul(g, ggml_norm(g, x, 1e-5f), get(name + ".weight"));
        return ggml_add(g, y, get(name + ".bias"));
    }

    T positions = nullptr;
    T mask = nullptr;

    T transpose(T x) { return ggml_cont(g, ggml_transpose(g, x)); }

    // Treat depthwise channels as parallel batches. F32 patches avoid
    // rounding away fine spatial detail in the first two stages.
    T conv(string name, T x, bool depthwise = false) {
        const int sw = name.find("stem.") == 0 ? 2 : 1;
        const int sh = depthwise ? 1 : 2;
        const int k = depthwise ? 7 : 3;
        const int ic = depthwise ? 1 : x->ne[2];
        name += depthwise ? ".dwconv" : ".conv";
        T kernel = get(name + ".weight"), bias = get(name + ".bias");
        int oc = bias->ne[0];
        // crispembed-quantize stores 4D kernels as [K*K*IC,OC].
        if (kernel->type != GGML_TYPE_F32 || ggml_nelements(kernel) != k * k * ic * oc)
            throw std::runtime_error("Expected protected F32 kernel: " + name);
        kernel = ggml_reshape_4d(g, kernel, k, k, ic, oc);
        if (depthwise) x = ggml_reshape_4d(g, x, x->ne[0], x->ne[1], 1, oc);
        T patches = ggml_im2col(g, kernel, x, sw, sh, k / 2, k / 2, 1, 1, true, GGML_TYPE_F32);
        const int64_t w = patches->ne[1], h = patches->ne[2];
        T y;
        if (depthwise) {
            patches = ggml_reshape_3d(g, patches, k * k, h * w, oc);
            y = ggml_mul_mat(g, ggml_reshape_3d(g, kernel, k * k, 1, oc), patches);
        } else {
            patches = ggml_reshape_2d(g, patches, k * k * ic, h * w);
            y = transpose(ggml_mul_mat(g, ggml_reshape_2d(g, kernel, k * k * ic, oc), patches));
        }
        y = ggml_reshape_3d(g, y, w, h, oc);
        y = ggml_add(g, y, ggml_reshape_3d(g, bias, 1, 1, oc));
        return depthwise ? y : tap(name.substr(0, name.size() - 5), ggml_gelu_erf(g, y));
    }

    T channels_last(T x) { return transpose(ggml_reshape_2d(g, x, x->ne[0] * x->ne[1], x->ne[2])); }

    T mlp(const string & p, T x) { return linear(p + ".fc2", ggml_gelu_erf(g, linear(p + ".fc1", x))); }

    T attention(const string & p, T x) {
        const int64_t n = x->ne[1];
        T qkv = ggml_add(g, ggml_mul_mat(g, get(p + ".in_proj_weight"), x), get(p + ".in_proj_bias"));
        auto heads = [&](int i) {
            T y = ggml_cont(g, ggml_view_2d(g, qkv, 256, n, qkv->nb[1], i * 256 * qkv->nb[0]));
            return ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, y, 32, 8, n), 0, 2, 1, 3));
        };
        T scores = ggml_scale(g, ggml_mul_mat(g, heads(1), heads(0)), 1.0f / std::sqrt(32.0f));
        T probs = ggml_soft_max(g, ggml_add(g, scores, mask));
        T y = ggml_mul_mat(g, transpose(heads(2)), probs);
        y = ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3));
        return linear(p + ".out_proj", ggml_reshape_2d(g, y, 256, n));
    }

    T build(T x) {
        tap("input", x);
        x = conv("stem.1", conv("stem.0", x));
        for (int stage = 1; stage <= 2; ++stage) {
            for (int i = 0; i < 3 * stage; ++i) {
                string p = "stage" + std::to_string(stage) + "." + std::to_string(i);
                T y = channels_last(conv(p, x, true));
                y = transpose(mlp(p, norm(p + ".norm", y)));
                x = tap(p, ggml_add(g, x, ggml_reshape(g, y, x)));
            }
            x = conv("down" + std::to_string(stage), x);
        }
        const int64_t t = x->ne[0];
        positions = ggml_new_tensor_2d(g, GGML_TYPE_F32, 256, 3 * t);
        mask = ggml_new_tensor_1d(g, GGML_TYPE_F32, 3 * t);
        ggml_set_input(positions);
        ggml_set_input(mask);
        x = ggml_add(g, channels_last(x), positions);
        for (int i = 0; i < 3; ++i) {
            string p = "stage3." + std::to_string(i);
            x = ggml_add(g, x, attention(p + ".attn", norm(p + ".norm1", x)));
            x = tap(p, ggml_add(g, x, mlp(p, norm(p + ".norm2", x))));
        }
        // Three rows, width t, feature dimension 256.
        auto row = [&](int i) { return ggml_view_2d(g, x, 256, t, x->nb[1], i * t * x->nb[1]); };
        x = ggml_scale(g, ggml_add(g, ggml_add(g, row(0), row(1)), row(2)), 1.0f / 3);
        x = tap("norm", norm("norm", x));
        x = tap("head", linear("head", x));
        return tap("log_probs", ggml_log(g, ggml_soft_max(g, x)));
    }

    void fill_positions(int valid) {
        const int t = positions->ne[1] / 3;
        for (int i = 0; i < 3 * t; ++i) {
            static_cast<float *>(mask->data)[i] = i % t < valid ? 0.0f : -INFINITY;
            float * dst = static_cast<float *>(positions->data) + i * 256;
            for (int axis = 0; axis < 2; ++axis) {
                for (int j = 0; j < 64; ++j) {
                    const float angle = (axis ? i % t : i / t) * std::exp(-std::log(10000.0f) * j / 64);
                    dst[axis * 128 + j] = std::sin(angle);
                    dst[axis * 128 + 64 + j] = std::cos(angle);
                }
            }
        }
    }
};

int main(int argc, char ** argv) try {
    if (argc != 4 || (string(argv[2]) != "--gray" && string(argv[2]) != "--ref")) {
        fprintf(stderr, "usage: greek-compact model.gguf (--gray line.gray | --ref line.gguf)\n");
        return 2;
    }
    const bool compare = string(argv[2]) == "--ref";
    crispembed_diff::Ref ref;
    std::vector<float> data;
    if (compare) {
        if (!ref.load(argv[3])) return 2;
        auto raw = ref.get_f32("input");
        if (!raw.first || raw.second % 48) return 2;
        data.assign(raw.first, raw.first + raw.second);
    } else {
        std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
        const int64_t size = file.tellg();
        if (size < 48 || size > 48 * 2048 || size % 48) return 2;
        std::vector<uint8_t> pixels(size);
        if (!file.seekg(0).read((char *)pixels.data(), size)) return 2;
        const int w = size / 48;
        data.assign((w + 128) * 48, 1.0f);
        for (int i = 0; i < size; ++i) data[i + i / w * 128] = pixels[i] / 127.5f - 1;
    }
    if (data.size() <= 128 * 48 || data.size() > 2176 * 48) return 2;
    const int width = data.size() / 48, valid = (width - 128 + 3) / 4;
    ggml_context * w = nullptr;
    auto meta =
        std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_from_file(argv[1], { false, &w }), gguf_free);
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    Context weights(w, ggml_free);
    if (!meta || !w || core_gguf::kv_str(meta.get(), "general.architecture", "") != "greek_compact") return 2;
    auto labels = core_gguf::kv_str_array(meta.get(), "greek_compact.atoms");
    if (labels.size() != 277) return 2;
    Context g(ggml_init({ 4u << 20, nullptr, true }), ggml_free);
    CompactGraph encoder{ g.get(), w, {} };
    auto input = ggml_new_tensor_3d(g.get(), GGML_TYPE_F32, width, 48, 1);
    ggml_set_input(input);
    auto logits = encoder.build(input);
    auto graph = ggml_new_graph(g.get());
    ggml_build_forward_expand(graph, logits);
    auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    auto alloc = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) return 2;
    std::copy(data.begin(), data.end(), static_cast<float *>(input->data));
    encoder.fill_positions(valid);
    if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS) return 2;
    bool pass = true;
    if (compare) {
        for (auto & pair : encoder.taps) {
            T x = pair.second;
            const float * values = static_cast<float *>(x->data);
            std::vector<float> nhwc;
            if (x->ne[2] > 1) {
                // Compare full channel vectors at each pixel with the NHWC dump.
                const int64_t n = x->ne[0] * x->ne[1];
                nhwc.resize(ggml_nelements(x));
                for (int64_t j = 0; j < n; ++j)
                    for (int64_t c = 0; c < x->ne[2]; ++c) nhwc[j * x->ne[2] + c] = values[c * n + j];
                values = nhwc.data();
            }
            if (ref.get_f32(pair.first).second != size_t(ggml_nelements(x))) return 2;
            auto r = ref.compare(pair.first.c_str(), values, ggml_nelements(x), -1);
            fprintf(stderr, "%s min=%.7f global=%.7f abs_max=%.7g %s\n", pair.first.c_str(), r.cos_min, r.cos_global,
                    r.max_abs, r.is_pass() ? "PASS" : "FAIL");
            pass &= r.is_pass();
        }
    }
    auto decode = [&](const float * scores) {
        string result;
        int previous = 0;
        for (int t = 0; t < valid; ++t) {
            auto row = scores + t * 278;
            int idx = std::max_element(row, row + 278) - row;
            if (!std::isfinite(row[idx])) throw std::runtime_error("Invalid CTC scores");
            if (idx && idx != previous) result += labels.at(idx - 1);
            previous = idx;
        }
        return core_nfc::normalize(result);
    };
    string text = decode(static_cast<float *>(logits->data));
    puts(text.c_str());
    if (compare) {
        auto expected = ref.get_f32("log_probs");
        if (!expected.first || expected.second != size_t(ggml_nelements(logits))) return 2;
        if (decode(expected.first) != text) return 1;
    }
    return pass ? 0 : 1;
} catch (const std::exception & e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
