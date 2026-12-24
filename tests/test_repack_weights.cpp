// Hermetic: core/repack_weights.h — a GGUF loaded with its matrices in the layout
// of the fast CPU kernels multiplies like the same file loaded the plain way.

#include "core/clean_exit.h"
#include "core/repack_weights.h"
#include "core/temp_file.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #x);                                                     \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

static std::vector<float> values(size_t n, unsigned seed) {
    std::vector<float> v(n);
    for (auto & x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (float)((int)(seed >> 16) % 2001 - 1000) / 1000.0f;
    }
    return v;
}

static void write_file(const std::string & path, ggml_type type) {
    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, false });
    gguf_context * file = gguf_init_empty();
    const auto add = [&](const char * name, ggml_type t, int64_t columns, int64_t rows, unsigned seed) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, t, columns, rows);
        const auto v = values(columns * rows, seed);
        if (t == GGML_TYPE_F32)
            memcpy(w->data, v.data(), ggml_nbytes(w));
        else
            ggml_quantize_chunk(t, v.data(), w->data, 0, rows, columns, nullptr);
        ggml_set_name(w, name);
        gguf_add_tensor(file, w);
    };
    add("token_embd.weight", type, 256, 40, 1);
    add("enc.0.attn.q.weight", type, 256, 64, 2);
    add("enc.0.ln1.weight", GGML_TYPE_F32, 256, 1, 3);
    add("enc.0.ffn.fc1.weight", type, 256, 128, 4);
    add("enc.0.odd.weight", type, 256, 7, 5); // no kernel takes seven rows
    CHECK(gguf_write_to_file(file, path.c_str(), false));
    gguf_free(file);
    ggml_free(ctx);
}

static std::vector<float> multiply(ggml_backend_t cpu, ggml_tensor * w, const std::vector<float> & x, int64_t rows,
                                   int64_t batch) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], rows, batch);
    ggml_tensor * y = ggml_mul_mat(ctx, w, in);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
    CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

static int run() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    const auto wanted = [](const char * name) { return strncmp(name, "enc.", 4) == 0; };
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_F32 }) {
        const std::string path = core_tmp::make_private(".gguf");
        write_file(path, type);
        core_gguf::WeightLoad plain, fast;
        core_repack::weights packed;
        CHECK(core_gguf::load_weights(path.c_str(), cpu, "test", plain));
        CHECK(core_repack::load(path.c_str(), cpu, "test", wanted, fast, packed));
        CHECK(fast.tensors.size() == 5 && plain.tensors.size() == 5);
        CHECK(type != GGML_TYPE_F32 || packed.tensors == 0);
        CHECK(packed.tensors <= 3); // never the table or the vector
        printf("%s: %zu matrices rearranged (%s)\n", ggml_type_name(type), packed.tensors, packed.kinds.c_str());
        for (const char * name : { "enc.0.attn.q.weight", "enc.0.ffn.fc1.weight", "enc.0.odd.weight" }) {
            for (int64_t rows : { 1, 4, 13 }) {
                for (int64_t batch : { 1, 3 }) {
                    if (batch > 1 && packed.flat_input_only) continue;
                    const auto x = values(256 * rows * batch, 9);
                    const auto a = multiply(cpu, plain.tensors[name], x, rows, batch);
                    const auto b = multiply(cpu, fast.tensors[name], x, rows, batch);
                    double difference = 0, size = 0;
                    for (size_t i = 0; i < a.size(); i++) {
                        difference += (a[i] - b[i]) * (double)(a[i] - b[i]);
                        size += a[i] * (double)a[i];
                    }
                    // The kernels round the activations in their own way, nothing more.
                    const double error = std::sqrt(difference / size);
                    CHECK(error < 0.02);
                    if (!(error < 0.02))
                        fprintf(stderr, "  %s %s, %d rows, %d matrices: %g\n", ggml_type_name(type), name, (int)rows,
                                (int)batch, error);
                }
            }
        }
        packed.clear();
        core_gguf::free_weights(plain);
        core_gguf::free_weights(fast);

        // A file that ends early is refused and leaves nothing behind.
        if (FILE * f = fopen(path.c_str(), "rb")) {
            std::vector<char> bytes(1 << 20);
            const size_t n = fread(bytes.data(), 1, bytes.size(), f);
            fclose(f);
            f = fopen(path.c_str(), "wb");
            CHECK(f && fwrite(bytes.data(), 1, n - 3000, f) == n - 3000);
            fclose(f);
        }
        core_gguf::WeightLoad cut;
        CHECK(!core_repack::load(path.c_str(), cpu, "test", wanted, cut, packed));
        CHECK(!cut.ctx && packed.buffers.empty());
        std::remove(path.c_str());
    }
    ggml_backend_free(cpu);
    printf(failures ? "%d checks failed\n" : "all checks passed\n", failures);
    return failures != 0;
}

int main() {
    core_util::clean_exit(run());
}
