// sched_fit.h — size a ggml_backend_sched graph before allocating it, and
// turn a failed compute-buffer allocation into an error instead of a crash.
//
// With more than one backend in a scheduler, a compute buffer that cannot be
// allocated (a 25 GB GLM-OCR vision graph on a 4 GB GPU) makes the scheduler's
// internal re-reserve fail, leaves that buffer NULL, and the following
// ggml_gallocr_alloc_graph places tensors into the NULL buffer: the process
// dies with no message. Reserving first fails cleanly and leaves the
// allocator ready for a smaller graph.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdio>
#include <vector>

namespace core_sched {

struct fit_result {
    bool ok = true;
    size_t need = 0;  // bytes the graph needs on the backend that does not fit
    size_t avail = 0; // bytes that backend's device reports free
    const char * backend = nullptr;
};

// Measures the graph's compute buffer per backend (nothing is allocated) and
// compares it with each device's free memory. Devices that report no free
// memory are skipped (unknown, not zero). The measurement releases the
// scheduler's compute buffers, so the next graph on this scheduler must be
// allocated with alloc_graph() below, never the plain ggml call.
inline fit_result check(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    fit_result r;
    const int n = ggml_backend_sched_get_n_backends(sched);
    std::vector<size_t> sizes((size_t)n, 0);
    ggml_backend_sched_reserve_size(sched, gf, sizes.data());
    for (int i = 0; i < n; ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        ggml_backend_dev_t dev = b ? ggml_backend_get_device(b) : nullptr;
        if (!dev) continue;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        if (free_b == 0) continue;
        if (sizes[(size_t)i] > free_b) {
            r.ok = false;
            r.need = sizes[(size_t)i];
            r.avail = free_b;
            r.backend = ggml_backend_name(b);
            break;
        }
    }
    ggml_backend_sched_reset(sched);
    return r;
}

// Allocation failures seen on this thread. An engine compares the count
// before and after a page to tell "out of device memory" (retry smaller,
// core/vlm_fit.h) from other failures.
inline int & failures() {
    static thread_local int n = 0;
    return n;
}
inline void note_failure() {
    ++failures();
}

// Reserves the graph's compute buffers; false (with a message) when a device
// cannot hold them. Clears tensor-backend pins, so re-pin before allocating.
inline bool reserve(ggml_backend_sched_t sched, ggml_cgraph * gf, const char * what) {
    if (!ggml_backend_sched_reserve(sched, gf)) {
        std::fprintf(stderr, "%s: could not allocate the compute buffer\n", what);
        note_failure();
        return false;
    }
    return true;
}

// ggml_backend_sched_alloc_graph that returns false (with a message) when the
// compute buffer cannot be allocated, instead of crashing. For graphs that
// pin tensors to a backend, call reserve(), re-pin, then allocate.
inline bool alloc_graph(ggml_backend_sched_t sched, ggml_cgraph * gf, const char * what) {
    return reserve(sched, gf, what) && ggml_backend_sched_alloc_graph(sched, gf);
}

} // namespace core_sched
