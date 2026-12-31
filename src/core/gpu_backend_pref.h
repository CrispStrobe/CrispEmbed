#pragma once
// gpu_backend_pref.h — process-global GPU backend preference
//
// Issue #214: `--gpu-backend vulkan` was ignored because every backend
// called `ggml_backend_init_best()` which unconditionally picks CUDA
// over Vulkan when both are compiled in. This header provides:
//
//   crispasr_set_gpu_backend_pref("vulkan")  — set once at startup
//   crispasr_init_gpu_backend()              — drop-in replacement for
//                                              ggml_backend_init_best()
//
// The preference is matched against ggml backend registry names
// (case-insensitive). Common values: "cuda", "vulkan", "metal", "cpu".
// Empty or null = auto (same as ggml_backend_init_best).

#include "ggml-backend.h"
#include "ggml-cpu.h"                    // ggml_backend_cpu_init() for the `--gpu-backend cpu` short-circuit
#include "metal_pipeline_cache_policy.h" // T18 cap on the ggml-metal MTLBinaryArchive open cost

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include "env_gate.h"
#include "ggml_cpu_backend.h"

namespace crispasr_gpu_pref {

// The preference is a simple global — set once at process start,
// read many times. Thread-safe via the string copy in get().
inline std::string & pref_storage() {
    static std::string s;
    return s;
}

inline std::mutex & pref_mutex() {
    static std::mutex m;
    return m;
}

} // namespace crispasr_gpu_pref

// Set the GPU backend preference. Call once at startup, before any
// backend init_from_file. Empty string = auto.
inline void crispasr_set_gpu_backend_pref(const char * name) {
    std::lock_guard<std::mutex> lock(crispasr_gpu_pref::pref_mutex());
    crispasr_gpu_pref::pref_storage() = name ? name : "";
}

inline std::string crispasr_get_gpu_backend_pref() {
    std::lock_guard<std::mutex> lock(crispasr_gpu_pref::pref_mutex());
    return crispasr_gpu_pref::pref_storage();
}

// Case-insensitive prefix check: does `haystack` start with `needle`?
inline bool ci_starts_with(const char * haystack, const char * needle) {
    for (; *needle; ++haystack, ++needle) {
        if (!*haystack) return false;
        if (tolower((unsigned char)*haystack) != tolower((unsigned char)*needle)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// GPU device ranking.
//
// A Vulkan build on a laptop with an Intel iGPU and an NVIDIA dGPU enumerates
// "Vulkan0" = the iGPU and "Vulkan1" = the dGPU (RTX A1000 + Iris Xe, 14 Dec
// 2026). The old preference loop took the first device whose name matched
// "vulkan", so every engine ran on the iGPU. Candidates are now ranked:
// discrete GPU (GGML_BACKEND_DEVICE_TYPE_GPU) before integrated (IGPU), then
// most total device memory, then enumeration order. The Vulkan backend reports
// shared-memory (UMA) devices as IGPU, so a large shared heap cannot outrank a
// discrete card.
//
// CRISPEMBED_GPU_DEVICE overrides the ranking: a device name such as "Vulkan1"
// or "CUDA0" (case-insensitive), or a zero-based index into the registered
// GPU/iGPU devices in ggml enumeration order. An override that matches nothing
// prints a warning and falls back to the ranking.
namespace crispasr_gpu_pref {

inline bool is_gpu_type(ggml_backend_dev_t dev) {
    const enum ggml_backend_dev_type dt = ggml_backend_dev_type(dev);
    return dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

inline bool ci_equal(const char * a, const char * b) {
    if (!a || !b) return false;
    for (; *a && *b; ++a, ++b)
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
    return *a == *b;
}

// Does the device belong to the preference? Matches the device name ("Vulkan1")
// or its registry name ("Vulkan"); "metal" is already aliased to "mtl".
inline bool matches_pref(ggml_backend_dev_t dev, const std::string & pref) {
    if (pref.empty()) return true;
    const char * name = ggml_backend_dev_name(dev);
    if (name && ci_starts_with(name, pref.c_str())) return true;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
    return reg_name && ci_starts_with(reg_name, pref.c_str());
}

inline size_t total_memory(ggml_backend_dev_t dev) {
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    return total_mem;
}

// Explicit CRISPEMBED_GPU_DEVICE choice, or nullptr.
inline ggml_backend_dev_t override_device() {
    const char * want = std::getenv("CRISPEMBED_GPU_DEVICE");
    if (!want || !want[0]) return nullptr;
    char * end = nullptr;
    const long index = std::strtol(want, &end, 10);
    const bool numeric = end && *end == '\0';
    long seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!is_gpu_type(dev)) continue;
        if (numeric ? seen == index : ci_equal(ggml_backend_dev_name(dev), want)) return dev;
        ++seen;
    }
    static std::once_flag warned;
    std::call_once(warned, [want] {
        fprintf(stderr, "crispembed: CRISPEMBED_GPU_DEVICE='%s' matches no GPU device; using the default ranking\n",
                want);
    });
    return nullptr;
}

// Best GPU/iGPU device for the preference (empty = any kind), or nullptr.
inline ggml_backend_dev_t best_device(const std::string & pref) {
    if (ggml_backend_dev_t dev = override_device(); dev && matches_pref(dev, pref)) return dev;
    // Memory is only queried to break a tie between devices of the same class:
    // on CUDA the query creates a context on that device.
    ggml_backend_dev_t best = nullptr;
    int best_class = -1;
    size_t best_mem = 0;
    bool best_mem_known = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!is_gpu_type(dev) || !matches_pref(dev, pref)) continue;
        const int cls = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? 1 : 0;
        if (cls < best_class) continue;
        if (cls == best_class) {
            if (!best_mem_known) {
                best_mem = total_memory(best);
                best_mem_known = true;
            }
            const size_t mem = total_memory(dev);
            if (mem <= best_mem) continue;
            best_mem = mem;
        } else {
            best_mem_known = false;
        }
        best = dev;
        best_class = cls;
    }
    return best;
}

inline void log_choice(ggml_backend_dev_t dev) {
    static std::once_flag logged;
    std::call_once(logged, [dev] {
        fprintf(stderr, "crispembed: GPU device %s (%s, %s, %zu MiB)\n", ggml_backend_dev_name(dev),
                ggml_backend_dev_description(dev),
                ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? "discrete" : "integrated",
                total_memory(dev) >> 20);
    });
}

// Preference with the "metal" -> "mtl" alias applied; "" when the preference
// is unset. Returns false when the preference is "cpu".
inline bool gpu_pref_for_ranking(std::string & pref) {
    pref = crispasr_get_gpu_backend_pref();
    if (!pref.empty() && pref.size() <= 3 && ci_starts_with("cpu", pref.c_str())) return false;
    if (pref.size() >= 3 && ci_starts_with("metal", pref.c_str())) pref = "mtl";
    return true;
}

} // namespace crispasr_gpu_pref

// Drop-in replacement for ggml_backend_init_best().
// Picks the best-ranked GPU/iGPU device (see the ranking note above) among the
// devices matching the gpu_backend preference ("vulkan" matches "Vulkan0",
// "Vulkan1", …), or among all GPU devices when no preference is set. Falls
// back to ggml_backend_init_best() when nothing matches or init fails.
inline ggml_backend_t crispasr_init_gpu_backend() {
    std::string pref = crispasr_get_gpu_backend_pref();

    // G4 (extends T18): bound the ggml-metal MTLBinaryArchive open cost for
    // EVERY lane that reaches a GPU device through this helper — OCR, VLM, SR,
    // NER, denoise — not just the embed CLI. The archive open costs ~1 ms/MB
    // (683 MB observed = ~680 ms of fixed init) and a one-shot CLI never
    // writes an entry back (clean_exit skips the serialising destructor).
    // Same guard as the embed path: skipped when the preference is "cpu",
    // because then no GPU device is created and the diagnostic would fire
    // spuriously. apply() is idempotent, so the embed path's own earlier call
    // is unaffected. CRISPEMBED_METAL_PIPELINE_CACHE_MAX_MB=0 restores the
    // pre-T18 behaviour for every lane at once.
    {
        const bool pref_is_cpu = !pref.empty() && pref.size() <= 3 && ci_starts_with("cpu", pref.c_str());
        if (!pref_is_cpu) core_metal_cache::apply();
    }

    // T18: `--gpu-backend cpu` used to fall THROUGH to the GPU. The loops below
    // only ever consider GPU/iGPU devices, so "cpu" matched nothing, printed the
    // "no matching GPU device found" warning and handed back
    // ggml_backend_init_best() — i.e. Metal. On an M1 that silently cost ~680 ms
    // of Metal device init on a flag whose whole purpose was to avoid it (found
    // and reported by T14, which had to add its own engine-local DS2_FORCE_CPU=1
    // because this flag did not work).
    // CRISPEMBED_GPU_PREF_CPU_LEGACY=1 restores the old fall-through for A/B.
    if (!pref.empty() && ci_starts_with("cpu", pref.c_str()) && pref.size() <= 3) {
        const char * legacy = std::getenv("CRISPEMBED_GPU_PREF_CPU_LEGACY");
        if (!(legacy && legacy[0] && legacy[0] != '0')) {
            // ggml_backend_cpu_init(), NOT ggml_backend_dev_by_type(...CPU):
            // the registry lookup enumerates every registered device, which
            // constructs the Metal device as a side effect (measured: it still
            // ran ggml_metal_device_init and cost ~29 ms). The direct
            // constructor touches no registry, so nothing GPU is created.
            ggml_backend_t cpu = ggml_backend_cpu_init();
            if (cpu) {
                fprintf(stderr, "%s: --gpu-backend cpu — using the CPU backend, no GPU device initialised\n", __func__);
                return cpu;
            }
        }
    }

    // ggml names the Apple backend "MTL" (registry) / "MTL0" (device), so the
    // natural `--gpu-backend metal` would never prefix-match. Alias it.
    if (pref.size() >= 3 && ci_starts_with("metal", pref.c_str())) pref = "mtl";

    if (ggml_backend_dev_t dev = crispasr_gpu_pref::best_device(pref)) {
        ggml_backend_t result = ggml_backend_dev_init(dev, nullptr);
        if (result) {
            crispasr_gpu_pref::log_choice(dev);
            return result;
        }
        fprintf(stderr, "%s: GPU device '%s' failed to init, trying fallback\n", __func__, ggml_backend_dev_name(dev));
    } else if (!pref.empty()) {
        fprintf(stderr,
                "%s: WARNING: --gpu-backend '%s' requested but no matching "
                "GPU device found, falling back to auto\n",
                __func__, pref.c_str());
    }

    return ggml_backend_init_best();
}

// Sibling CrispASR engines pass their thread budget here. An automatic
// fallback may own a different CPU backend from the caller's CPU instance.
inline ggml_backend_t crispasr_init_gpu_backend(int n_threads) {
    auto backend = crispasr_init_gpu_backend();
    if (n_threads > 0 && core_cpu_backend::is_cpu(backend)) core_cpu_backend::set_n_threads(backend, n_threads);
    return backend;
}

// Is a discrete GPU (not an integrated one) of this kind the device that
// crispasr_init_gpu_backend() would select? `prefix` matches the device name
// ("CUDA", "Vulkan"). Engines use it for per-kind GPU defaults that were only
// measured on discrete cards, so an iGPU never inherits them. Respects the
// gpu_backend preference and CRISPEMBED_GPU_DEVICE; returns false under
// `--gpu-backend cpu`. Enumerating devices does not create a backend.
inline bool crispasr_discrete_gpu_selected(const char * prefix) {
    std::string pref;
    if (!crispasr_gpu_pref::gpu_pref_for_ranking(pref)) return false;
    ggml_backend_dev_t dev = crispasr_gpu_pref::best_device(pref);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) return false;
    const char * name = ggml_backend_dev_name(dev);
    return name && ci_starts_with(name, prefix);
}

// Per-backend-kind defaults (CUDA audit 2026-11-01): is a GPU device of this
// kind registered? `prefix` matches the ggml device name case-insensitively,
// e.g. "CUDA" -> "CUDA0", "MTL" -> "MTL0". Enumerating devices does not create
// a backend. Engines use it to pick a GPU default only where an A/B on that
// kind cleared the precision bar and was faster; --gpu-backend cpu still wins
// because crispasr_init_gpu_backend() honours it.
inline bool crispasr_gpu_device_kind_present(const char * prefix) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dt = ggml_backend_dev_type(dev);
        if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        const char * n = ggml_backend_dev_name(dev);
        if (n && ci_starts_with(n, prefix)) return true;
    }
    return false;
}

// Per-kind GPU default shared by the engines whose CPU-vs-GPU A/B passed on
// both CUDA and a discrete Vulkan GPU: the selected device is a CUDA device or
// a discrete Vulkan GPU. Integrated Vulkan GPUs and Metal keep the CPU default.
inline bool crispasr_discrete_gpu_present() {
    return crispasr_gpu_device_kind_present("CUDA") || crispasr_discrete_gpu_selected("Vulkan");
}

// ---------------------------------------------------------------------------
// Optional process-shared GPU backend (opt-in: CRISPEMBED_SHARED_GPU_BACKEND=1)
//
// Each engine calling crispasr_init_gpu_backend() gets its own
// ggml_backend_dev_init, so N GPU engines in one process pay N Metal inits.
// That init is largely blocking wait rather than compute and degrades badly
// under contention (an EasyOCR stage measured load=36 s then 87 s on two
// consecutive runs of the same command while the process used 4 s of CPU).
//
// MEASURED STATUS 2026-08-02: this currently buys nothing, because after the
// detector loaders moved to the CPU backend no OCR lane initialises Metal more
// than once (tesseract 0, EasyOCR 1, PP-OCRv6 1 -- DBNet is CPU by default
// since Metal conv is slower for it). It is kept, working and gated off,
// because the duplication returns the moment two GPU-resident engines run in
// one process -- a VLM stage beside a recognizer, the detector graph being
// promoted, or batch/server use where several engines are resident at once.
//
// HAZARD if you enable it: a ggml_backend_t is a device+queue handle. Paths
// that recognize lines in parallel (CRISPEMBED_TESSERACT_WORKERS) would drive
// one handle from several threads, which ggml does not promise is safe. Only
// engines whose free path also goes through crispasr_free_gpu_backend() may use
// this, or the first engine to shut down frees the backend out from under its
// peers.
inline bool crispasr_shared_gpu_backend_enabled() {
    static const bool on = core_env::on("CRISPEMBED_SHARED_GPU_BACKEND");
    return on;
}

inline ggml_backend_t & crispasr_shared_gpu_backend_slot() {
    static ggml_backend_t shared = nullptr;
    return shared;
}

// Shared backend when enabled, otherwise a fresh one exactly as
// crispasr_init_gpu_backend() would return.
inline ggml_backend_t crispasr_init_gpu_backend_shared() {
    if (!crispasr_shared_gpu_backend_enabled()) return crispasr_init_gpu_backend();
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    ggml_backend_t & slot = crispasr_shared_gpu_backend_slot();
    if (!slot) slot = crispasr_init_gpu_backend();
    return slot;
}

// Free a backend from either helper. The shared instance is deliberately never
// freed -- it outlives every engine and process teardown reclaims it.
inline void crispasr_free_gpu_backend(ggml_backend_t backend) {
    if (!backend) return;
    if (backend == crispasr_shared_gpu_backend_slot()) return;
    ggml_backend_free(backend);
}
