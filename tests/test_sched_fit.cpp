// test_sched_fit — core/sched_fit.h on the CPU backend: a graph whose compute
// buffer cannot exist (2^62 bytes, beyond any 64-bit address space, so even an
// overcommitting Linux kernel refuses it) is reported as not fitting and fails
// to allocate with false instead of crashing, and the same scheduler then still
// allocates and computes a normal graph. Also core/vlm_fit.h: the image
// budget a VLM page is limited to when the GPU's free memory is short.
#include "core/sched_fit.h"
#include "core/vlm_fit.h"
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
        // 4 EiB in and out. 4 TiB was not enough: Linux with overcommit hands out
        // that much address space, so the allocation succeeded.
        build(huge, int64_t(1) << 30, int64_t(1) << 30);
        const auto fit = core_sched::check(sched, huge.gf);
        expect(!fit.ok, "a 4 EiB graph does not fit");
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

    // The page that crashed Qwen3-VL-2B on a 4 GB card: 1920x2976 at patch 16,
    // merge 2 (5580 image tokens), 4096 new tokens requested.
    {
        core_vlm_fit::cost c;
        c.pixels_per_patch = 16.0 * 16.0;
        c.pixels_per_token = 32.0 * 32.0;
        c.encoder_per_patch = core_vlm_fit::encoder_bytes_per_patch(1024, 4096);
        c.decoder_per_token = core_vlm_fit::decoder_bytes_per_token(28, 8 * 128, 2, 2048, 6144);
        c.kv_per_token = 2.0 * 28 * 8 * 128 * 2;
        c.fixed_tokens = 64 + 4096;
        const long long page = 1920LL * 2976, min_px = 65536;
        const double need = core_vlm_fit::estimate(c, (double)page);
        expect(need > 2e9 && need < 5e9, "the page is estimated at a few GB");
        expect(core_vlm_fit::fit_pixels(c, page, min_px, 0) == page, "an unknown budget leaves the page alone");
        expect(core_vlm_fit::fit_pixels(c, page, min_px, size_t(16e9)) == page, "a page that fits is unchanged");
        const size_t budget = size_t(1.5e9);
        const long long fitted = core_vlm_fit::fit_pixels(c, page, min_px, budget);
        expect(fitted < page && fitted >= min_px, "a short budget lowers the page within [min, max]");
        expect(core_vlm_fit::estimate(c, (double)fitted) <= core_vlm_fit::kHeadroom * budget,
               "the lowered page fits the budget with headroom");
        expect(core_vlm_fit::estimate(c, fitted * 1.02) > core_vlm_fit::kHeadroom * budget,
               "and is close to the largest page that does");
        expect(core_vlm_fit::fit_pixels(c, page, min_px, size_t(1e6)) == min_px,
               "a budget below even min_pixels gives min_pixels");
        expect(core_vlm_fit::retry_pixels(page, min_px) == (long long)(0.6 * page), "a retry uses 60% of the pixels");
        expect(core_vlm_fit::retry_pixels(80000, min_px) == 0, "no retry below min_pixels");
        expect(core_vlm_fit::device_budget(cpu) == 0, "the CPU backend is not fitted");
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    std::printf("%d/%d checks passed\n", g_pass, g_total);
    core_util::clean_exit(g_pass == g_total ? 0 : 1);
}
