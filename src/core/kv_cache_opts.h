// kv_cache_opts.h — VLM decoder KV-cache knobs, ported from CrispASR's
// core/attention.h so both projects spell them the same way.
//
//   CRISPEMBED_KV_QUANT=f16|q8_0|q4_0   cache dtype (default f16, the
//                                        reference precision). Per engine:
//                                        CRISPEMBED_KV_QUANT_<ENGINE> wins.
//   CRISPEMBED_KV_ON_CPU=1               keep the cache in host RAM; the
//                                        scheduler copies the slice each step.
//
// A quantised cache is written with ggml_cpy / ggml_set_rows into contiguous
// rows (kv_dim is a multiple of the 32-element block). Attention reads it
// directly where the backend's flash attention takes the type, and through an
// F32 cast, which every backend implements, elsewhere. F16 keeps the existing
// path bit-for-bit.
#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace core_kv {

inline ggml_type parse_type(const char * s, const char * engine, const char * env_name, ggml_type fallback) {
    if (!s || !*s) return fallback;
    std::string v(s);
    for (auto & ch : v) ch = (char)std::tolower((unsigned char)ch);
    if (v == "f16") return GGML_TYPE_F16;
    if (v == "f32") return GGML_TYPE_F32;
    if (v == "q8_0") return GGML_TYPE_Q8_0;
    if (v == "q4_0") return GGML_TYPE_Q4_0;
    std::fprintf(stderr, "%s: %s='%s' is not a supported KV cache type (f16, f32, q8_0, q4_0); %s\n", engine, env_name,
                 s, fallback == GGML_TYPE_COUNT ? "ignoring it" : ggml_type_name(fallback));
    return fallback;
}

// CRISPEMBED_KV_QUANT_<ENGINE_TAG> (e.g. QWEN2VL) overrides CRISPEMBED_KV_QUANT.
// `api` (GGML_TYPE_COUNT = unset) is a value set through the C API and wins
// over both.
inline ggml_type cache_type(const char * engine, const char * engine_tag, ggml_type fallback,
                            ggml_type api = GGML_TYPE_COUNT) {
    if (api != GGML_TYPE_COUNT) return api;
    ggml_type t = parse_type(std::getenv("CRISPEMBED_KV_QUANT"), engine, "CRISPEMBED_KV_QUANT", fallback);
    if (engine_tag) {
        const std::string name = std::string("CRISPEMBED_KV_QUANT_") + engine_tag;
        t = parse_type(std::getenv(name.c_str()), engine, name.c_str(), t);
    }
    return t;
}

// The backend that holds the cache: `gpu` unless CRISPEMBED_KV_ON_CPU=1 (or
// `api` > 0) and a CPU backend exists.
inline ggml_backend_t cache_backend(ggml_backend_t gpu, ggml_backend_t cpu, const char * engine, int api = -1) {
    bool on_cpu = false;
    if (api >= 0) {
        on_cpu = api > 0;
    } else if (const char * s = std::getenv("CRISPEMBED_KV_ON_CPU")) {
        on_cpu = *s && std::strcmp(s, "0") != 0;
    }
    if (!on_cpu) return gpu;
    if (!cpu) {
        std::fprintf(stderr, "%s: CRISPEMBED_KV_ON_CPU requested but no CPU backend is available; keeping it on %s\n",
                     engine, gpu ? ggml_backend_name(gpu) : "the GPU");
        return gpu;
    }
    return cpu;
}

// Read a cache view for attention: quantised rows are dequantised to F32,
// F16/F32 views are returned unchanged.
inline ggml_tensor * read_view(ggml_context * g, ggml_tensor * view) {
    return ggml_is_quantized(view->type) ? ggml_cast(g, view, GGML_TYPE_F32) : view;
}

// Whether a flash_attn_ext node that reads a quantised cache directly can run
// on `gpu` and, for a cache in host memory, on `cpu`. When it can, the kernel
// dequantises only the rows it reads; read_view() instead casts the layer's
// whole max_seq cache to F32 on every decode step, which on a 4 GB Vulkan GPU
// made a q8_0 step about 20 times slower than an F16 one.
inline bool attention_reads_quantized(const ggml_tensor * fa, ggml_backend_t gpu, ggml_backend_t cpu) {
    if (gpu && !ggml_backend_supports_op(gpu, fa)) return false;
    if (cpu && !ggml_backend_supports_op(cpu, fa)) return false;
    return true;
}

} // namespace core_kv
