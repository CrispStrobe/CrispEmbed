// PG-OCR Greek v1, single-line GGML parity runner. Input is a resized
// grayscale line of height 80, width divisible by four. See historical_ocr.md.
#include "core/gguf_loader.h"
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

struct PgGraph {
    ggml_context * g;
    ggml_context * weights;
    std::vector<std::pair<string, T>> taps;

    T tap(const string & name, T x) {
        ggml_set_output(x);
        taps.emplace_back("pgocr." + name, x);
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

    T conv(const string & name, T x, int sw, int sh) {
        auto w = get(name + ".weight");
        auto b = get(name + ".bias");
        int pad = w->ne[0] == 3 ? 1 : 0;
        if (w->type != GGML_TYPE_F16) w = ggml_cast(g, w, GGML_TYPE_F16);
        auto y = ggml_conv_2d(g, w, x, sw, sh, pad, pad, 1, 1);
        return ggml_add(g, y, ggml_reshape_3d(g, b, 1, 1, b->ne[0]));
    }

    T transpose(T x) { return ggml_cont(g, ggml_transpose(g, x)); }

    T depthwise(const string & name, T x) {
        auto w = get(name + ".weight");
        const int64_t k = w->ne[0], t = x->ne[1];
        if (w->type != GGML_TYPE_F16) w = ggml_cast(g, w, GGML_TYPE_F16);
        w = ggml_reshape_4d(g, w, k, 1, 1, 384);
        auto y = ggml_reshape_3d(g, transpose(x), t, 1, 384);
        y = ggml_conv_2d_dw(g, w, y, 1, 1, k / 2, 0, 1, 1);
        return ggml_add(g, transpose(ggml_reshape_2d(g, y, t, 384)), get(name + ".bias"));
    }

    T slice(T x, int i) {
        return ggml_cont(g, ggml_view_2d(g, x, 384, x->ne[1], x->nb[1], 384 * i * x->nb[0]));
    }

    T attention(const string & p, T x) {
        auto qkv = linear(p + "qkv", x);
        const int64_t t = x->ne[1];
        auto heads = [&](int i) {
            auto a = ggml_reshape_3d(g, slice(qkv, i), 64, 6, t);
            return ggml_cont(g, ggml_permute(g, a, 0, 2, 1, 3));
        };
        auto scores = ggml_mul_mat(g, heads(1), heads(0));
        auto probs = ggml_soft_max(g, ggml_scale(g, scores, 0.125f));
        auto y = ggml_mul_mat(g, transpose(heads(2)), probs);
        y = ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3));
        return linear(p + "proj", ggml_reshape_2d(g, y, 384, t));
    }

    T build(T x) {
        tap("input", x);
        for (int i = 0; i < 4; ++i) {
            string p = "cnn." + std::to_string(i) + ".";
            const int sw = i < 2 ? 2 : 1;
            auto y = ggml_gelu_erf(g, conv(p + "0", x, sw, 2));
            y = ggml_gelu_erf(g, conv(p + "1", y, 1, 1));
            x = tap("cnn" + std::to_string(i), ggml_add(g, y, conv(p + "2", x, sw, 2)));
        }
        x = tap("cnn", ggml_gelu_erf(g, conv("collapse", x, 1, 5)));
        x = transpose(ggml_reshape_2d(g, x, x->ne[0], 384));
        auto pos = linear("pos.proj", ggml_gelu_erf(g, depthwise("pos.dw", x)));
        x = tap("position", ggml_add(g, x, pos));
        for (int i = 0; i < 6; ++i) {
            string p = "blk." + std::to_string(i) + ".";
            x = ggml_add(g, x, attention(p, norm(p + "norm1", x)));
            if (!i) tap("attention", x);
            auto y = ggml_gelu_erf(g, linear(p + "fc1", norm(p + "norm2", x)));
            x = ggml_add(g, x, linear(p + "fc2", y));
            if (!i) tap("ffn", x);
            auto gate = linear(p + "gate", norm(p + "norm3", x));
            y = ggml_mul(g, slice(gate, 0), ggml_sigmoid(g, slice(gate, 1)));
            y = ggml_silu(g, norm(p + "norm4", depthwise(p + "dw", y)));
            x = tap("block" + std::to_string(i), ggml_add(g, x, linear(p + "out", y)));
        }
        return tap("logits", linear("head", norm("norm", x)));
    }
};

int main(int argc, char ** argv) try {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: pgocr model.gguf line.gray [reference.gguf]\n");
        return 2;
    }
    std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
    const int64_t size = file.tellg();
    if (size < 80 * 16 || size > 80 * 2048 || size % 320) return 2;
    std::vector<uint8_t> pixels(size);
    if (!file.seekg(0).read((char *)pixels.data(), size)) return 2;
    ggml_context * w = nullptr;
    auto meta = std::unique_ptr<gguf_context, decltype(&gguf_free)>(
        gguf_init_from_file(argv[1], { false, &w }), gguf_free);
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    Context weights(w, ggml_free);
    if (!meta || !w || core_gguf::kv_str(meta.get(), "general.architecture", "") != "pgocr") return 2;
    auto labels = core_gguf::kv_str_array(meta.get(), "tokenizer.ggml.tokens");
    if (labels.size() != 483) return 2;
    Context g(ggml_init({ 4u << 20, nullptr, true }), ggml_free);
    PgGraph pg{ g.get(), w, {} };
    auto input = ggml_new_tensor_3d(g.get(), GGML_TYPE_F32, size / 80, 80, 1);
    ggml_set_input(input);
    auto logits = pg.build(input);
    auto graph = ggml_new_graph(g.get());
    ggml_build_forward_expand(graph, logits);
    auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    auto alloc = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) return 2;
    for (int64_t i = 0; i < size; ++i) ((float *)input->data)[i] = pixels[i] / 127.5f - 1;
    if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS) return 2;
    bool pass = true;
    if (argc == 4) {
        crispembed_diff::Ref ref;
        if (!ref.load(argv[3])) return 2;
        for (auto & pair : pg.taps) {
            auto x = pair.second;
            auto r = ref.compare(pair.first.c_str(), (float *)x->data, ggml_nelements(x), -1);
            fprintf(stderr, "%s min=%.7f global=%.7f %s\n", pair.first.c_str(), r.cos_min, r.cos_global,
                    r.is_pass() ? "PASS" : "FAIL");
            pass &= r.is_pass();
        }
    }
    int prev = 0;
    for (int64_t t = 0; t < logits->ne[1]; ++t) {
        auto row = (float *)logits->data + t * 484;
        int idx = std::max_element(row, row + 484) - row;
        if (!std::isfinite(row[idx])) return 2;
        if (idx && idx != prev) printf("%s", labels.at(idx - 1).c_str());
        prev = idx;
    }
    puts("");
    return pass ? 0 : 1;
} catch (const std::exception & e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
