// CPU line recognizer and differential runner for fffoivos Greek OCR v0.11 x1.
#include "core/gguf_loader.h"
#include "core/nfc.h"
#include "greek_compact.h"
#ifdef GREEK_COMPACT_DIFF
#include "crispembed_diff.h"
#endif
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
#ifdef GREEK_COMPACT_DIFF
        ggml_set_output(x);
        taps.emplace_back(name, x);
#else
        (void)name;
#endif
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

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
struct greek_compact_ocr_context {
    Context weights{ nullptr, ggml_free };
    std::vector<string> labels;
    string result;
    int threads = 1;

    // Check geometry before GGML operators can assert on an incompatible file.
    void check() const {
        auto check_tensor = [&](const string & name, int rows, int cols, bool exact) {
            auto t = ggml_get_tensor(weights.get(), name.c_str());
            if (!t || t->ne[0] != rows || t->ne[1] != cols || t->ne[2] != 1 || t->ne[3] != 1 ||
                !(t->type == GGML_TYPE_F32 || (!exact && t->type == GGML_TYPE_Q8_0))) {
                throw std::runtime_error("Invalid compact tensor " + name);
            }
        };
        auto layer = [&](const string & name, int in, int out, bool exact = false) {
            check_tensor(name + ".weight", in, out, exact);
            check_tensor(name + ".bias", out, 1, true);
        };
        auto norm = [&](const string & name, int dim) {
            check_tensor(name + ".weight", dim, 1, true);
            check_tensor(name + ".bias", dim, 1, true);
        };
        auto conv = [&](const string & name, int k, int in, int out) {
            auto t = ggml_get_tensor(weights.get(), (name + ".weight").c_str());
            if (!t || t->type != GGML_TYPE_F32 ||
                !((t->ne[0] == k && t->ne[1] == k && t->ne[2] == in && t->ne[3] == out) ||
                  (t->ne[0] == k * k * in && t->ne[1] == out && t->ne[2] == 1 && t->ne[3] == 1)))
                throw std::runtime_error("Invalid compact kernel " + name);
            check_tensor(name + ".bias", out, 1, true);
        };
        conv("stem.0.conv", 3, 1, 48);
        conv("stem.1.conv", 3, 48, 64);
        conv("down1.conv", 3, 64, 128);
        conv("down2.conv", 3, 128, 256);
        for (int stage = 1; stage <= 3; ++stage) {
            const int dim = 32 << stage;
            for (int i = 0; i < (stage == 2 ? 6 : 3); ++i) {
                const string p = "stage" + std::to_string(stage) + "." + std::to_string(i);
                if (stage == 3) {
                    norm(p + ".norm1", dim);
                    norm(p + ".norm2", dim);
                    check_tensor(p + ".attn.in_proj_weight", dim, 3 * dim, false);
                    check_tensor(p + ".attn.in_proj_bias", 3 * dim, 1, true);
                    layer(p + ".attn.out_proj", dim, dim);
                } else {
                    conv(p + ".dwconv", 7, 1, dim);
                    norm(p + ".norm", dim);
                }
                layer(p + ".fc1", dim, 4 * dim);
                layer(p + ".fc2", 4 * dim, dim);
            }
        }
        norm("norm", 256);
        layer("head", 256, 278, true);
    }
};

greek_compact_ocr_context * greek_compact_ocr_init(const char * path, int threads) try {
    if (!path || !*path) return nullptr;
    auto ctx = std::make_unique<greek_compact_ocr_context>();
    ggml_context * weights = nullptr;
    auto meta =
        std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_from_file(path, { false, &weights }), gguf_free);
    ctx->weights.reset(weights);
    if (!meta || !weights || core_gguf::kv_str(meta.get(), "general.architecture", "") != "greek_compact")
        return nullptr;
    ctx->labels = core_gguf::kv_str_array(meta.get(), "greek_compact.atoms");
    if (ctx->labels.size() != 277) return nullptr;
    ctx->threads = std::clamp(threads, 1, 8);
    ctx->check();
    return ctx.release();
} catch (...) {
    return nullptr;
}

void greek_compact_ocr_free(greek_compact_ocr_context * ctx) {
    delete ctx;
}

static std::vector<float> prepare(const uint8_t * pixels, int width, int height, int channels) {
    if (!pixels || width < 1 || height < 1 || width > 32768 || height > 32768 ||
        (channels != 1 && channels != 3 && channels != 4))
        throw std::invalid_argument("Invalid compact image");
    const int w = std::max(1, (width * 48 + height / 2) / height);
    if (w > 2048) throw std::invalid_argument("Split long lines before compact OCR");
    std::vector<float> data((w + 128) * 48, 1.f);
    auto sample = [&](int x, int y) {
        const auto * p = pixels + (size_t(y) * width + x) * channels;
        if (channels == 1) return float(*p);
        const float gray = (299 * p[0] + 587 * p[1] + 114 * p[2]) / 1000.f;
        return channels == 4 ? 255.f + (gray - 255.f) * (p[3] / 255.f) : gray;
    };
    for (int i = 0; i < 48; ++i) {
        const float y = std::clamp((i + .5f) * height / 48 - .5f, 0.f, float(height - 1));
        const int iy = int(y), yy = std::min(iy + 1, height - 1);
        for (int j = 0; j < w; ++j) {
            const float x = std::clamp((j + .5f) * width / w - .5f, 0.f, float(width - 1));
            const int ix = int(x), xx = std::min(ix + 1, width - 1);
            auto mix = [&](int row) { return sample(ix, row) * (1 - (x - ix)) + sample(xx, row) * (x - ix); };
            data[i * (w + 128) + j] = (mix(iy) * (1 - (y - iy)) + mix(yy) * (y - iy)) / 127.5f - 1;
        }
    }
    return data;
}

static int infer(greek_compact_ocr_context & ctx, const std::vector<float> & data
#ifdef GREEK_COMPACT_DIFF
                 ,
                 crispembed_diff::Ref * reference = nullptr
#endif
) {
    auto w = ctx.weights.get();
    const auto & labels = ctx.labels;
    const int width = data.size() / 48, valid = (width - 128 + 3) / 4;
    Context g(ggml_init({ 4u << 20, nullptr, true }), ggml_free);
    CompactGraph encoder{ g.get(), w, {} };
    auto input = ggml_new_tensor_3d(g.get(), GGML_TYPE_F32, width, 48, 1);
    ggml_set_input(input);
    auto logits = encoder.build(input);
    auto graph = ggml_new_graph(g.get());
    ggml_build_forward_expand(graph, logits);
    auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_cpu_set_n_threads(cpu.get(), ctx.threads);
    auto alloc = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) return 2;
    std::copy(data.begin(), data.end(), static_cast<float *>(input->data));
    encoder.fill_positions(valid);
    if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS) return 2;
    bool pass = true;
#ifdef GREEK_COMPACT_DIFF
    if (reference) {
        auto & ref = *reference;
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
#endif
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
    ctx.result = text;
#ifdef GREEK_COMPACT_DIFF
    if (reference) {
        auto & ref = *reference;
        auto expected = ref.get_f32("log_probs");
        if (!expected.first || expected.second != size_t(ggml_nelements(logits))) return 2;
        if (decode(expected.first) != text) return 1;
    }
#endif
    return pass ? 0 : 1;
}

const char * greek_compact_ocr_recognize_raw_with_confidence(greek_compact_ocr_context * ctx, const uint8_t * pixels,
                                                             int width, int height, int channels, int * out_len,
                                                             float * confidence) try {
    if (out_len) *out_len = 0;
    if (confidence) *confidence = -1.f;
    if (!ctx || infer(*ctx, prepare(pixels, width, height, channels))) return nullptr;
    if (out_len) *out_len = static_cast<int>(ctx->result.size());
    return ctx->result.c_str();
} catch (...) {
    return nullptr;
}

#ifdef GREEK_COMPACT_DIFF
int main(int argc, char ** argv) try {
    if (argc != 4) return 2;
    std::unique_ptr<greek_compact_ocr_context, decltype(&greek_compact_ocr_free)> ctx(
        greek_compact_ocr_init(argv[1], 1), greek_compact_ocr_free);
    if (!ctx) return 2;
    if (string(argv[2]) == "--ref") {
        crispembed_diff::Ref ref;
        if (!ref.load(argv[3])) return 2;
        auto raw = ref.get_f32("input");
        if (!raw.first || raw.second % 48 || raw.second <= 128 * 48 || raw.second > 2176 * 48) return 2;
        int status = infer(*ctx, std::vector<float>(raw.first, raw.first + raw.second), &ref);
        puts(ctx->result.c_str());
        return status;
    }
    if (string(argv[2]) != "--gray") return 2;
    std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
    const int64_t size = file.tellg();
    if (size < 48 || size > 48 * 2048 || size % 48) return 2;
    std::vector<uint8_t> pixels(size);
    if (!file.seekg(0).read((char *)pixels.data(), size)) return 2;
    const auto * text =
        greek_compact_ocr_recognize_raw_with_confidence(ctx.get(), pixels.data(), size / 48, 48, 1, nullptr, nullptr);
    if (!text) return 2;
    puts(text);
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
#endif
