// SPDX-License-Identifier: MIT
//
// A failed compute-buffer allocation must surface as a return value, never as
// a write through a NULL buffer (ggml fork fix/sched-alloc-failure).
//
// The CPU buffer type is wrapped in one that refuses allocations above a
// limit, the way a full GPU does. Then:
//
//   1. gallocr: a reserve that fails leaves the graph's assignments recorded
//      but no buffer; ggml_gallocr_alloc_graph on that graph must return
//      false (it used to place the tensors in the missing buffer).
//   2. sched: ggml_backend_sched_alloc_graph of a graph that does not fit
//      returns false, and ggml_backend_sched_graph_compute reports
//      GGML_STATUS_ALLOC_FAILED (the scheduler used to ignore the failed
//      re-reserve and then allocate from the missing buffer).
//   3. after either failure, a graph that fits allocates and computes
//      correctly with the same allocator / scheduler.
//
// No model, no GPU, no network.
#include "core/clean_exit.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char * label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        core_util::clean_exit(1);
    }
}

// The CPU buffer type with an allocation limit.
constexpr size_t kLimit = 256 * 1024;
ggml_backend_buffer_type_t g_cpu_buft = nullptr;

const char * limited_name(ggml_backend_buffer_type_t) {
    return "CPU_LIMITED";
}
ggml_backend_buffer_t limited_alloc(ggml_backend_buffer_type_t, size_t size) {
    if (size > kLimit) return nullptr; // "out of device memory"
    return ggml_backend_buft_alloc_buffer(g_cpu_buft, size);
}
size_t limited_alignment(ggml_backend_buffer_type_t) {
    return ggml_backend_buft_get_alignment(g_cpu_buft);
}
bool limited_is_host(ggml_backend_buffer_type_t) {
    return true;
}

ggml_backend_buffer_type limited_buft = {
    /* .iface   = */ {
        /* .get_name         = */ limited_name,
        /* .alloc_buffer     = */ limited_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ limited_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ limited_is_host,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

// out = 2 * in + 1, n floats, in a no_alloc context.
struct small_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * in = nullptr;
    ggml_tensor * out = nullptr;
    explicit small_graph(int64_t n) {
        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(p);
        in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_input(in);
        out = ggml_scale_bias(ctx, in, 2.0f, 1.0f);
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }
    ~small_graph() { ggml_free(ctx); }
};

bool output_is_correct(const small_graph & g, int64_t n) {
    std::vector<float> got(n);
    ggml_backend_tensor_get(g.out, got.data(), 0, n * sizeof(float));
    for (int64_t i = 0; i < n; i++) {
        if (std::fabs(got[i] - (2.0f * (float)i + 1.0f)) > 1e-4f) return false;
    }
    return true;
}

void set_input(const small_graph & g, int64_t n) {
    std::vector<float> x(n);
    for (int64_t i = 0; i < n; i++) x[i] = (float)i;
    ggml_backend_tensor_set(g.in, x.data(), 0, n * sizeof(float));
}

} // namespace

static int crispembed_test_main(int, char **) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    check(cpu != nullptr, "CPU backend");
    g_cpu_buft = ggml_backend_get_default_buffer_type(cpu);
    const int64_t n_fit = 1024;        // 4 KiB per tensor
    const int64_t n_big = 1024 * 1024; // 4 MiB per tensor, above the limit

    // 1. gallocr alone.
    {
        ggml_gallocr_t galloc = ggml_gallocr_new(&limited_buft);
        small_graph big(n_big);
        check(!ggml_gallocr_reserve(galloc, big.gf), "1: reserve above the limit fails");
        check(!ggml_gallocr_alloc_graph(galloc, big.gf), "1: alloc_graph after a failed reserve fails");
        check(big.out->data == nullptr, "1: no tensor was placed in a missing buffer");

        small_graph fit(n_fit);
        check(ggml_gallocr_alloc_graph(galloc, fit.gf), "1: a graph that fits allocates afterwards");
        set_input(fit, n_fit);
        check(ggml_backend_graph_compute(cpu, fit.gf) == GGML_STATUS_SUCCESS, "1: and computes");
        check(output_is_correct(fit, n_fit), "1: with the right result");
        ggml_gallocr_free(galloc);
    }

    // 2./3. scheduler.
    {
        ggml_backend_buffer_type_t bufts[] = { &limited_buft };
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, bufts, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);
        check(sched != nullptr, "2: scheduler");

        small_graph fit(n_fit);
        check(ggml_backend_sched_alloc_graph(sched, fit.gf), "2: a graph that fits allocates");
        set_input(fit, n_fit);
        check(ggml_backend_sched_graph_compute(sched, fit.gf) == GGML_STATUS_SUCCESS, "2: and computes");
        check(output_is_correct(fit, n_fit), "2: with the right result");

        // Same node count, larger tensors: the allocator must re-reserve, and
        // that reservation cannot be satisfied.
        small_graph big(n_big);
        ggml_backend_sched_reset(sched);
        check(!ggml_backend_sched_alloc_graph(sched, big.gf), "2: alloc_graph above the limit returns false");
        check(big.out->data == nullptr, "2: no tensor was placed in a missing buffer");
        ggml_backend_sched_reset(sched);
        check(ggml_backend_sched_graph_compute(sched, big.gf) == GGML_STATUS_ALLOC_FAILED,
              "2: graph_compute reports GGML_STATUS_ALLOC_FAILED");
        ggml_backend_sched_reset(sched);
        check(!ggml_backend_sched_reserve(sched, big.gf), "2: reserve above the limit returns false");

        // 3. recovery.
        small_graph again(n_fit);
        ggml_backend_sched_reset(sched);
        check(ggml_backend_sched_alloc_graph(sched, again.gf), "3: a graph that fits allocates after the failure");
        set_input(again, n_fit);
        check(ggml_backend_sched_graph_compute(sched, again.gf) == GGML_STATUS_SUCCESS, "3: and computes");
        check(output_is_correct(again, n_fit), "3: with the right result");
        ggml_backend_sched_free(sched);
    }

    ggml_backend_free(cpu);
    std::printf("sched alloc failure: %d checks passed\n", checks);
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
