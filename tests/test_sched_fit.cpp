// test_sched_fit — core/sched_fit.h on the CPU backend: a graph whose compute
// buffer cannot exist (terabytes) is reported as not fitting and fails to
// allocate with false instead of crashing, and the same scheduler then still
// allocates and computes a normal graph.
#include "core/sched_fit.h"
#include "core/clean_exit.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdio>
#include <vector>

static int g_pass = 0, g_total = 0;
static void expect(bool ok, const char * what) {
    ++g_total;
    if (ok)
        ++g_pass;
    else
        std::fprintf(stderr, "FAIL: %s\n", what);
}

struct graph_ctx {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * in = nullptr;
    ggml_tensor * out = nullptr;
    ~graph_ctx() {
        if (ctx) ggml_free(ctx);
    }
};

static void build(graph_ctx & g, int64_t rows, int64_t cols) {
    ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(p);
    g.in = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, cols, rows);
    ggml_set_input(g.in);
    g.out = ggml_scale(g.ctx, g.in, 2.0f);
    ggml_set_output(g.out);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, true);

    {
        graph_ctx huge;
        build(huge, int64_t(1) << 20, int64_t(1) << 20); // 4 TiB in, 4 TiB out
        const auto fit = core_sched::check(sched, huge.gf);
        expect(!fit.ok, "a 4 TiB graph does not fit");
        expect(fit.need > fit.avail && fit.avail > 0, "need and free memory are reported");
        ggml_backend_sched_reset(sched);
        expect(!core_sched::alloc_graph(sched, huge.gf, "test_sched_fit"), "allocating it returns false");
    }

    {
        graph_ctx small;
        build(small, 4, 8);
        expect(core_sched::check(sched, small.gf).ok, "a small graph fits");
        ggml_backend_sched_reset(sched);
        const bool ok = core_sched::alloc_graph(sched, small.gf, "test_sched_fit");
        expect(ok, "the scheduler still allocates a small graph");
        if (ok) {
            std::vector<float> x(32), y(32);
            for (int i = 0; i < 32; ++i) x[size_t(i)] = float(i);
            ggml_backend_tensor_set(small.in, x.data(), 0, x.size() * sizeof(float));
            expect(ggml_backend_sched_graph_compute(sched, small.gf) == GGML_STATUS_SUCCESS, "it computes");
            ggml_backend_tensor_get(small.out, y.data(), 0, y.size() * sizeof(float));
            bool same = true;
            for (int i = 0; i < 32; ++i) same = same && y[size_t(i)] == 2.0f * float(i);
            expect(same, "with the right result");
        }
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    std::printf("%d/%d checks passed\n", g_pass, g_total);
    core_util::clean_exit(g_pass == g_total ? 0 : 1);
}
