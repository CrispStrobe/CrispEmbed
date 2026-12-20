// lightonocr.cpp — LightOnOCR-2-1B inference engine.
//
// Pixtral ViT (24L, 2D RoPE) + Qwen3 decoder (28L, QK norm, GQA).
// Single GGUF, CPU-only via ggml_backend_sched.

#include "lightonocr.h"
#include "lightonocr3_profile.h"
#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
#include "lightonocr_test.h"
#endif
#include "core/sched_fit.h"
#include "core/kv_cache_opts.h"
#include "core/vlm_fit.h"
#include "core/bpe.h"
#include "core/gguf_loader.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "core/env_gate.h"
#include "core/generation_bounds.h"
#include "core/gpu_backend_pref.h"

// stbi_load/stbi_image_free are provided with C linkage by image_preprocess.cpp's
// STB_IMAGE_IMPLEMENTATION. Forward-declare them here (matching ocr_orchestrator.cpp)
// instead of including stb_image.h — `#define STB_IMAGE_STATIC` + include declared
// them static-without-definition in this TU → undefined-internal link error.
extern "C" {
unsigned char * stbi_load(const char * filename, int * x, int * y, int * channels_in_file, int desired_channels);
void stbi_image_free(void * retval_from_stbi_load);
}

#include <algorithm>
#include <chrono>

// Env var helpers for gating debug prints and feature paths
static bool env_flag(const char * name) {
    const char * v = std::getenv(name);
    return v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y');
}
#define LOCR_DEBUG env_flag("CRISPEMBED_LIGHTONOCR_DEBUG")
#define LOCR_NO_KV env_flag("CRISPEMBED_LIGHTONOCR_NO_KV")

// Flash attention: enabled by default, disable with CRISPEMBED_LIGHTONOCR_NO_FLASH=1
static bool use_flash_attn() {
    static int cached = -1;
    if (cached < 0) {
        const char * v = std::getenv("CRISPEMBED_LIGHTONOCR_NO_FLASH");
        cached = (v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y')) ? 0 : 1;
    }
    return cached != 0;
}
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace lightonocr {

// ---------------------------------------------------------------------------
// Model structs
// ---------------------------------------------------------------------------

struct vis_layer {
    ggml_tensor *q_w, *k_w, *v_w, *o_w;  // 1024×1024 each
    ggml_tensor * attn_norm_w;           // RMSNorm
    ggml_tensor *gate_w, *up_w, *down_w; // SiLU FFN
    ggml_tensor * ffn_norm_w;            // RMSNorm
};

struct lm_layer {
    ggml_tensor *q_w, *k_w, *v_w, *o_w;  // Q: 2048×1024, KV: 1024×1024
    ggml_tensor *q_norm_w, *k_norm_w;    // QK norm (head_dim)
    ggml_tensor * attn_norm_w;           // RMSNorm
    ggml_tensor *gate_w, *up_w, *down_w; // SwiGLU FFN
    ggml_tensor * ffn_norm_w;            // RMSNorm
};

struct model {
    // Vision hparams
    int vis_layers, vis_dim, vis_heads, vis_head_dim, vis_inter;
    int patch_size, image_size;
    float vis_rope_theta;

    // LM hparams
    int lm_layers, lm_dim, lm_heads, lm_kv_heads, lm_head_dim, lm_inter;
    int vocab_size;
    float lm_rms_eps, lm_rope_theta;
    bool use_qk_norm;

    // General
    int spatial_merge_size;
    int image_token_id, eos_token_id, pad_token_id;
    bool profile3 = false;
    int max_positions = 16384;
    int actual_vocab_size = 0;
    std::vector<int> stop_ids, special_ids;
    std::vector<int32_t> prompt_prefix, prompt_suffix, grounding_prefix, grounding_suffix;

    // Vision weights
    ggml_tensor * patch_conv_w; // [1024, 3, 14, 14]
    ggml_tensor * ln_pre_w;     // [1024]
    std::vector<vis_layer> vis;

    // Projection
    ggml_tensor * proj_merger_w;  // [1024, 4096]
    ggml_tensor * proj_linear1_w; // [1024, 1024]
    ggml_tensor * proj_linear2_w; // [1024, 1024]
    ggml_tensor * proj_norm_w;    // [1024]

    // LM decoder
    ggml_tensor * embed_tokens; // [vocab, dim]
    ggml_tensor * lm_norm_w;    // [dim]
    std::vector<lm_layer> lm;
};

struct kv_cache_state {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * k = nullptr; // (head_dim, max_seq, n_kv_heads, n_layers), selected cache type
    ggml_tensor * v = nullptr; // same shape
    int max_seq = 0;
    int n_past = 0;
    bool allocated = false;
};

struct context {
    model m;
    ggml_backend_t backend = nullptr;
    // CPU fallback backend when `backend` is a GPU (the sched requires its
    // last backend to be CPU); nullptr when `backend` is already CPU.
    ggml_backend_t backend_cpu = nullptr;
    core_gguf::WeightLoad wl;
    ggml_backend_sched_t sched = nullptr;
    // Decode-step graph cache (LOCR_DECODE_CACHE=1): dedicated gallocr reserved
    // once for the max decode graph, computed sched-free — see run_decoder_prefill.
    ggml_gallocr_t decode_galloc = nullptr;
    std::vector<char> compute_meta;
    int n_threads = 1;
    int max_tokens = 2048;
    bool bench = false;
    std::string last_text;
    bool recognition_failed = false;
    // Last recognition stopped early: the token request did not fit the
    // context, or the repetition guard ended a loop (core/generation_bounds.h).
    bool last_truncated = false;

    // Persistent KV cache (internvl2 pattern)
    kv_cache_state kvc;

    // Tokenizer
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;

    // Per-token confidence
    std::vector<float> char_confidences;
#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
    lightonocr_test_callback observer = nullptr;
    void * observer_data = nullptr;
    std::vector<int32_t> forced_tokens, observed_ids, applied_ids;
#endif
};

#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
static void test_emit(context & ctx, const char * name, const std::vector<float> & values) {
    if (ctx.observer) ctx.observer(name, values.data(), values.size(), ctx.observer_data);
}
static void test_mark(context & ctx, ggml_context * g, ggml_cgraph * gf, ggml_tensor * value,
                      const std::string & name) {
    if (!ctx.observer) return;
    auto * copy = ggml_dup(g, value);
    ggml_set_name(copy, name.c_str());
    ggml_set_output(copy);
    ggml_build_forward_expand(gf, copy);
}
static void test_read(context & ctx, ggml_cgraph * gf, const std::string & name) {
    if (!ctx.observer) return;
    auto * t = ggml_graph_get_tensor(gf, name.c_str());
    if (!t) return;
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
    test_emit(ctx, name.c_str(), values);
}
static int test_choice(context & ctx, int best, int step, const std::vector<float> & logits) {
    test_emit(ctx, ("logits_step" + std::to_string(step)).c_str(), logits);
    ctx.observed_ids.push_back(best);
    const int selected = step < int(ctx.forced_tokens.size()) ? ctx.forced_tokens[step] : best;
    ctx.applied_ids.push_back(selected);
    return selected;
}
#else
#define test_emit(...) ((void)0)
#define test_mark(...) ((void)0)
#define test_read(...) ((void)0)
#define test_choice(ctx, best, step, logits) (best)
#endif

// ggml_backend_cpu_set_n_threads asserts a CPU backend, so under
// CRISPEMBED_LIGHTONOCR_GPU=1 the thread count applies to the sched's CPU
// fallback instead of the main backend.
static void locr_set_threads(context & ctx) {
    if (ggml_backend_is_cpu(ctx.backend)) ggml_backend_cpu_set_n_threads(ctx.backend, ctx.n_threads);
    if (ctx.backend_cpu) ggml_backend_cpu_set_n_threads(ctx.backend_cpu, ctx.n_threads);
}

// ---------------------------------------------------------------------------
// KV cache management
// ---------------------------------------------------------------------------

static bool alloc_kv_cache(context & ctx, int max_seq) {
    auto & m = ctx.m;
    int hd = m.lm_head_dim;
    int nkv = m.lm_kv_heads;
    int nl = m.lm_layers;

    size_t ctx_size = 2 * ggml_tensor_overhead() + 256;
    ggml_init_params ip{ ctx_size, nullptr, true };
    ctx.kvc.ctx = ggml_init(ip);

    const ggml_type cache_type =
        lightonocr3::kv_f32_enabled(m.profile3, ggml_backend_is_cpu(ctx.backend)) ? GGML_TYPE_F32 : GGML_TYPE_F16;
    ctx.kvc.k = ggml_new_tensor_4d(ctx.kvc.ctx, cache_type, hd, max_seq, nkv, nl);
    ctx.kvc.v = ggml_new_tensor_4d(ctx.kvc.ctx, cache_type, hd, max_seq, nkv, nl);
    ggml_set_name(ctx.kvc.k, "kv_k");
    ggml_set_name(ctx.kvc.v, "kv_v");

    // CRISPEMBED_KV_ON_CPU=1 keeps the cache in host RAM (core/kv_cache_opts.h).
    ctx.kvc.buf =
        ggml_backend_alloc_ctx_tensors(ctx.kvc.ctx, core_kv::cache_backend(ctx.backend, ctx.backend_cpu, "lightonocr"));
    if (!ctx.kvc.buf) {
        fprintf(stderr, "lightonocr: KV cache alloc failed (max_seq=%d)\n", max_seq);
        core_sched::note_failure();
        ggml_free(ctx.kvc.ctx);
        ctx.kvc.ctx = nullptr;
        return false;
    }
    ggml_backend_buffer_clear(ctx.kvc.buf, 0);

    ctx.kvc.max_seq = max_seq;
    ctx.kvc.n_past = 0;
    ctx.kvc.allocated = true;

    size_t kv_bytes = ggml_backend_buffer_get_size(ctx.kvc.buf);
    fprintf(stderr, "lightonocr: KV cache: %d layers, max_seq=%d, %.1f MB (%s)\n", nl, max_seq,
            (float)kv_bytes / 1024 / 1024, ggml_type_name(ctx.kvc.k->type));
    return true;
}

static void free_kv_cache(context & ctx) {
    if (ctx.kvc.buf) {
        ggml_backend_buffer_free(ctx.kvc.buf);
        ctx.kvc.buf = nullptr;
    }
    if (ctx.kvc.ctx) {
        ggml_free(ctx.kvc.ctx);
        ctx.kvc.ctx = nullptr;
    }
    ctx.kvc.allocated = false;
    ctx.kvc.n_past = 0;
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

bool load(context & ctx, const char * gguf_path, int n_threads) {
    ctx.n_threads = n_threads;

    // Pass 1: metadata
    gguf_context * gctx = core_gguf::open_metadata(gguf_path);
    if (!gctx) return false;

    auto & m = ctx.m;
    m.vis_layers = core_gguf::kv_u32(gctx, "lightonocr.vision.num_hidden_layers", 24);
    m.vis_dim = core_gguf::kv_u32(gctx, "lightonocr.vision.hidden_size", 1024);
    m.vis_heads = core_gguf::kv_u32(gctx, "lightonocr.vision.num_attention_heads", 16);
    m.vis_head_dim = core_gguf::kv_u32(gctx, "lightonocr.vision.head_dim", 64);
    m.vis_inter = core_gguf::kv_u32(gctx, "lightonocr.vision.intermediate_size", 4096);
    m.patch_size = core_gguf::kv_u32(gctx, "lightonocr.vision.patch_size", 14);
    m.image_size = core_gguf::kv_u32(gctx, "lightonocr.vision.image_size", 1540);
    m.vis_rope_theta = core_gguf::kv_f32(gctx, "lightonocr.vision.rope_theta", 10000.0f);

    m.lm_layers = core_gguf::kv_u32(gctx, "lightonocr.text.num_hidden_layers", 28);
    m.lm_dim = core_gguf::kv_u32(gctx, "lightonocr.text.hidden_size", 1024);
    m.lm_heads = core_gguf::kv_u32(gctx, "lightonocr.text.num_attention_heads", 16);
    m.lm_kv_heads = core_gguf::kv_u32(gctx, "lightonocr.text.num_key_value_heads", 8);
    m.lm_head_dim = core_gguf::kv_u32(gctx, "lightonocr.text.head_dim", 128);
    m.lm_inter = core_gguf::kv_u32(gctx, "lightonocr.text.intermediate_size", 3072);
    m.vocab_size = core_gguf::kv_u32(gctx, "lightonocr.text.vocab_size", 151936);
    m.lm_rms_eps = core_gguf::kv_f32(gctx, "lightonocr.text.rms_norm_eps", 1e-6f);
    m.lm_rope_theta = core_gguf::kv_f32(gctx, "lightonocr.text.rope_theta", 1000000.0f);
    m.use_qk_norm = core_gguf::kv_bool(gctx, "lightonocr.text.use_qk_norm", true);

    m.spatial_merge_size = core_gguf::kv_u32(gctx, "lightonocr.spatial_merge_size", 2);
    m.image_token_id = core_gguf::kv_u32(gctx, "lightonocr.image_token_id", 151655);
    m.eos_token_id = core_gguf::kv_u32(gctx, "lightonocr.eos_token_id", 151645);
    m.pad_token_id = core_gguf::kv_u32(gctx, "lightonocr.pad_token_id", 151643);

    const std::string profile = core_gguf::kv_str(gctx, "lightonocr.profile", "");
    m.profile3 = profile == "lightonocr3-1b";
    if ((!profile.empty() && !m.profile3) || (m.profile3 && !core_env::on("CRISPEMBED_LIGHTONOCR3"))) {
        fprintf(stderr,
                "lightonocr: unsupported/disabled profile '%s'; LightOnOCR-3-1B requires CRISPEMBED_LIGHTONOCR3=1\n",
                profile.c_str());
        core_gguf::free_metadata(gctx);
        return false;
    }
    if (m.profile3) {
        auto ids = [&](const char * key) {
            auto values = core_gguf::kv_i32_array(gctx, key);
            return std::vector<int32_t>(values.begin(), values.end());
        };
        m.prompt_prefix = ids("lightonocr.prompt.transcription.prefix");
        m.prompt_suffix = ids("lightonocr.prompt.transcription.suffix");
        m.grounding_prefix = ids("lightonocr.prompt.grounding.prefix");
        m.grounding_suffix = ids("lightonocr.prompt.grounding.suffix");
        m.stop_ids = core_gguf::kv_i32_array(gctx, "lightonocr.stop_token_ids");
        m.special_ids = core_gguf::kv_i32_array(gctx, "lightonocr.special_token_ids");
        m.max_positions = core_gguf::kv_u32(gctx, "lightonocr.text.max_position_embeddings", 0);
        m.actual_vocab_size = core_gguf::kv_u32(gctx, "lightonocr.tokenizer.actual_vocab_size", 0);
        if (core_gguf::kv_u32(gctx, "lightonocr.profile_version", 0) != 1 ||
            core_gguf::kv_str(gctx, "lightonocr.processor.resize", "") != "torch-bicubic-u8-antialias" ||
            core_gguf::kv_u32(gctx, "lightonocr.processor.patch_grid", 0) != 14 || m.patch_size != 14 ||
            m.spatial_merge_size != 2 || m.image_size != 1540 || m.max_positions != 16384 || m.vis_layers != 24 ||
            m.vis_dim != 1024 || m.vis_heads != 16 || m.vis_head_dim != 64 || m.vis_inter != 4096 ||
            m.lm_layers != 28 || m.lm_dim != 1024 || m.lm_heads != 16 || m.lm_kv_heads != 8 || m.lm_head_dim != 128 ||
            m.lm_inter != 3072 || m.vocab_size != 151936 || m.actual_vocab_size != 151669 || !m.use_qk_norm ||
            m.lm_rms_eps != 1e-6f || m.vis_rope_theta != 10000.0f || m.lm_rope_theta != 1000000.0f ||
            m.image_token_id != 151655 || m.eos_token_id != 151645 || m.pad_token_id != 151643 ||
            !lightonocr3::token_contract_matches(core_gguf::kv_str(gctx, "lightonocr.source.model", ""),
                                                 core_gguf::kv_str(gctx, "lightonocr.source.revision", ""),
                                                 m.prompt_prefix, m.prompt_suffix, m.grounding_prefix,
                                                 m.grounding_suffix, m.stop_ids, m.special_ids)) {
            fprintf(stderr, "lightonocr: incomplete or unsupported LightOnOCR-3-1B contract\n");
            core_gguf::free_metadata(gctx);
            return false;
        }
    }

    // Read tokenizer vocab
    ctx.vocab = core_gguf::kv_str_array(gctx, "tokenizer.ggml.tokens");
    for (int i = 0; i < (int)ctx.vocab.size(); i++) ctx.token_to_id[ctx.vocab[i]] = i;

    core_gguf::free_metadata(gctx);
    if (m.profile3 && ctx.vocab.size() != size_t(m.vocab_size)) {
        fprintf(stderr, "lightonocr: LightOnOCR-3-1B requires a complete tokenizer vocabulary\n");
        return false;
    }

    fprintf(stderr, "lightonocr: vis=%dL/%dd, lm=%dL/%dd, vocab=%d\n", m.vis_layers, m.vis_dim, m.lm_layers, m.lm_dim,
            m.vocab_size);

    // Pass 2: weights.
    //
    // R4 (residency backlog): the compute default is CPU — unchanged, and
    // deliberately so until a measured A/B says otherwise. What was missing is
    // any way to ASK the question: this was the only VLM engine with a
    // hardcoded ggml_backend_cpu_init() and no env escape, so GPU-vs-CPU could
    // not be measured without a code change. CRISPEMBED_LIGHTONOCR_GPU=1 opts
    // into the process GPU backend (crispasr_init_gpu_backend honours
    // --gpu-backend); CRISPEMBED_LIGHTONOCR_FORCE_CPU=1 overrides it, matching
    // the *_FORCE_CPU convention of every sibling engine.
    const bool locr_force_cpu = core_env::on("CRISPEMBED_LIGHTONOCR_FORCE_CPU");
    // CUDA audit 2026-11-01: tri-state. =1 forces GPU on any kind, =0 keeps CPU,
    // unset = ON when a CUDA device is present (Kaggle T4, 1B q4_k, fox, 128
    // tokens: decoded text byte-identical to the CPU arm, 1.7 s vs 17.3 s) and
    // OFF on Metal, where it decoded identically but measured slower
    // (18.6 s vs 6.4 s, tests/results/gpu-audit/metal-m1/vlm/).
    // Also ON when the selected device is a discrete Vulkan GPU (15 Dec 2026,
    // RTX A1000 via Vulkan, 1B q4_k, 5 benchmark pages, 1024 tokens: same
    // per-page CER as the CPU arm, 4 of 5 pages byte-identical, median 19.0
    // vs 211.6 s/page). Integrated Vulkan GPUs keep the CPU default.
    const bool locr_use_gpu =
        !locr_force_cpu &&
        (core_env::on("CRISPEMBED_LIGHTONOCR_GPU") ||
         (!core_env::explicitly_off("CRISPEMBED_LIGHTONOCR_GPU") && crispasr_discrete_gpu_present()));
    ctx.backend = locr_use_gpu ? crispasr_init_gpu_backend() : ggml_backend_cpu_init();
    if (!ctx.backend) ctx.backend = ggml_backend_cpu_init(); // GPU init failed -> CPU
    if (!core_gguf::load_weights(gguf_path, ctx.backend, "lightonocr", ctx.wl)) {
        fprintf(stderr, "lightonocr: failed to load weights\n");
        ggml_backend_free(ctx.backend);
        return false;
    }

    auto get = [&](const char * name) -> ggml_tensor * { return core_gguf::try_get(ctx.wl.tensors, name); };

    // Vision
    m.patch_conv_w = get("vis.patch_conv.weight");
    m.ln_pre_w = get("vis.ln_pre.weight");
    m.vis.resize(m.vis_layers);
    for (int i = 0; i < m.vis_layers; i++) {
        char pfx[32];
        snprintf(pfx, sizeof(pfx), "vis.blk.%d.", i);
        auto k = [&](const char * s) { return get((std::string(pfx) + s).c_str()); };
        auto & L = m.vis[i];
        L.q_w = k("attn.q_proj.weight");
        L.k_w = k("attn.k_proj.weight");
        L.v_w = k("attn.v_proj.weight");
        L.o_w = k("attn.o_proj.weight");
        L.attn_norm_w = k("attn_norm.weight");
        L.gate_w = k("ffn.gate_proj.weight");
        L.up_w = k("ffn.up_proj.weight");
        L.down_w = k("ffn.down_proj.weight");
        L.ffn_norm_w = k("ffn_norm.weight");
    }

    // Projection
    m.proj_merger_w = get("proj.patch_merger.merging_layer.weight");
    m.proj_linear1_w = get("proj.linear_1.weight");
    m.proj_linear2_w = get("proj.linear_2.weight");
    m.proj_norm_w = get("proj.norm.weight");

    // LM decoder
    m.embed_tokens = get("lm.embed.weight");
    m.lm_norm_w = get("lm.norm.weight");
    m.lm.resize(m.lm_layers);
    for (int i = 0; i < m.lm_layers; i++) {
        char pfx[32];
        snprintf(pfx, sizeof(pfx), "lm.blk.%d.", i);
        auto k = [&](const char * s) { return get((std::string(pfx) + s).c_str()); };
        auto & L = m.lm[i];
        L.q_w = k("attn.q_proj.weight");
        L.k_w = k("attn.k_proj.weight");
        L.v_w = k("attn.v_proj.weight");
        L.o_w = k("attn.o_proj.weight");
        L.q_norm_w = k("attn.q_norm.weight");
        L.k_norm_w = k("attn.k_norm.weight");
        L.attn_norm_w = k("attn_norm.weight");
        L.gate_w = k("ffn.gate_proj.weight");
        L.up_w = k("ffn.up_proj.weight");
        L.down_w = k("ffn.down_proj.weight");
        L.ffn_norm_w = k("ffn_norm.weight");
    }

    if (!m.patch_conv_w || !m.embed_tokens) {
        fprintf(stderr, "lightonocr: missing critical tensors\n");
        return false;
    }

    // Scheduler. ggml_backend_sched_new asserts the LAST backend is CPU, so a
    // GPU main backend gets a CPU fallback appended (got_ocr pattern).
    ctx.compute_meta.resize(ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false));
    ctx.backend_cpu = ggml_backend_is_cpu(ctx.backend) ? nullptr : ggml_backend_cpu_init();
    {
        ggml_backend_t backends[2] = { ctx.backend, ctx.backend_cpu };
        const int n_backends = ctx.backend_cpu ? 2 : 1;
        ctx.sched = ggml_backend_sched_new(backends, nullptr, n_backends, 16384, false, false);
    }

    ctx.bench = core_env::on("CRISPEMBED_LIGHTONOCR_BENCH");

    return true;
}

void free_(context & ctx) {
    free_kv_cache(ctx);
    if (ctx.decode_galloc) ggml_gallocr_free(ctx.decode_galloc);
    if (ctx.sched) ggml_backend_sched_free(ctx.sched);
    core_gguf::free_weights(ctx.wl);
    if (ctx.backend_cpu) ggml_backend_free(ctx.backend_cpu);
    if (ctx.backend) ggml_backend_free(ctx.backend);
}

// ---------------------------------------------------------------------------
// Image preprocessing (simplified — resize + normalize + patchify)
// ---------------------------------------------------------------------------

static std::vector<float> preprocess_image(const uint8_t * rgb, int w, int h, int patch_size, int max_size,
                                           int * out_ph, int * out_pw) {
    // Allow runtime override of effective max_size for CPU-friendly inference
    int eff_max = max_size;
    const char * mp = getenv("CRISPEMBED_LIGHTONOCR_MAX_PIXELS");
    if (!mp) mp = getenv("CRISPEMBED_MAX_PIXELS");
    if (mp) {
        int max_px = atoi(mp);
        // Derive max_side from max_pixels assuming square aspect
        int max_side = (int)std::sqrt((float)max_px);
        eff_max = std::min(eff_max, max_side);
    }
    // Resize to fit max_size while preserving aspect ratio, then pad to patch grid
    float scale = std::min((float)eff_max / w, (float)eff_max / h);
    if (scale > 1.0f) scale = 1.0f; // don't upscale
    int rw = (int)(w * scale);
    int rh = (int)(h * scale);
    // Round up to patch grid
    // Pixtral: ceiling division for patch count (matches _num_image_tokens)
    // num_tokens = (dim - 1) // patch_size + 1
    // Then resize image to num_tokens * patch_size
    int pw = (rw - 1) / patch_size + 1;
    int ph = (rh - 1) / patch_size + 1;
    // Ensure even for spatial merge (merge_size=2)
    if (pw % 2 != 0) pw++;
    if (ph % 2 != 0) ph++;
    int tw = pw * patch_size;
    int th = ph * patch_size;

    // Bilinear resize to (tw, th) + normalize (ImageNet mean/std).
    // The image must fill the entire target grid — Pixtral processor does
    // img.resize((tw, th), BILINEAR) which stretches the input to fit.
    const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    const float std_[3] = { 0.26862954f, 0.26130258f, 0.27577711f };

    std::vector<float> pixels(3 * th * tw, 0.0f);
    for (int y = 0; y < th; y++) {
        float sy = (float)y * (h - 1) / std::max(th - 1, 1);
        int y0 = std::min((int)sy, h - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float fy = sy - y0;
        for (int x = 0; x < tw; x++) {
            float sx = (float)x * (w - 1) / std::max(tw - 1, 1);
            int x0 = std::min((int)sx, w - 1);
            int x1 = std::min(x0 + 1, w - 1);
            float fx = sx - x0;
            for (int c = 0; c < 3; c++) {
                // Bilinear interpolation
                float v00 = rgb[(y0 * w + x0) * 3 + c] / 255.0f;
                float v01 = rgb[(y0 * w + x1) * 3 + c] / 255.0f;
                float v10 = rgb[(y1 * w + x0) * 3 + c] / 255.0f;
                float v11 = rgb[(y1 * w + x1) * 3 + c] / 255.0f;
                float val = (1 - fy) * ((1 - fx) * v00 + fx * v01) + fy * ((1 - fx) * v10 + fx * v11);
                pixels[c * th * tw + y * tw + x] = (val - mean[c]) / std_[c];
            }
        }
    }

    *out_ph = ph;
    *out_pw = pw;
    return pixels;
}

// ---------------------------------------------------------------------------
// 2D RoPE: compute cos/sin for Pixtral's interleaved h/w frequencies
// ---------------------------------------------------------------------------

static void compute_2d_rope(int ph, int pw, int head_dim, float theta, std::vector<float> & cos_out,
                            std::vector<float> & sin_out) {
    int T = ph * pw;
    int half = head_dim / 2;    // rotate-half pair stride
    int quarter = head_dim / 4; // # of h freqs = # of w freqs
    cos_out.resize(head_dim * T);
    sin_out.resize(head_dim * T);

    // Pixtral 2D RoPE (transformers PixtralRotaryEmbedding): build the dim/2
    // base frequencies, then height uses freqs[::2] and width uses freqs[1::2].
    // The per-patch angle vector is [h_angles(dim/4) | w_angles(dim/4)] and the
    // attention applies it with rotate_half — i.e. cos/sin must repeat the
    // angle vector across the two halves: idx j and j+half share the same angle.
    //   freqs[k] = 1 / theta^(2k/dim),  h_freq[j] = freqs[2j], w_freq[j] = freqs[2j+1]
    std::vector<float> freqs(half);
    for (int k = 0; k < half; k++) freqs[k] = 1.0f / powf(theta, (float)(2 * k) / head_dim);

    for (int y = 0; y < ph; y++) {
        for (int x = 0; x < pw; x++) {
            int t = y * pw + x;
            float * cr = cos_out.data() + (size_t)t * head_dim;
            float * sr = sin_out.data() + (size_t)t * head_dim;
            for (int j = 0; j < quarter; j++) {
                float ah = y * freqs[2 * j];     // height, freqs[::2]
                float aw = x * freqs[2 * j + 1]; // width,  freqs[1::2]
                // first half: [h_angles | w_angles]; second half repeats it
                cr[j] = cr[j + half] = cosf(ah);
                sr[j] = sr[j + half] = sinf(ah);
                cr[quarter + j] = cr[quarter + j + half] = cosf(aw);
                sr[quarter + j] = sr[quarter + j + half] = sinf(aw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Vision encoder: Pixtral ViT with 2D RoPE
// ---------------------------------------------------------------------------

// Apply patch_conv via ggml matmul (im2col + BLAS-backed mul_mat).
// Conv2d 14×14 stride 14 with no overlap = extract each patch as flat vector,
// then matmul with weight. Env: CRISPEMBED_LIGHTONOCR_SCALAR_PATCH=1 for fallback.
static std::vector<float> apply_patch_conv(context & ctx, const std::vector<float> & pixels, int th, int tw, int ph,
                                           int pw) {
    const auto & m = ctx.m;
    int D = m.vis_dim;    // 1024
    int P = m.patch_size; // 14
    int T = ph * pw;
    int patch_len = 3 * P * P; // 588

    // im2col: extract non-overlapping patches → [T, patch_len] F32
    std::vector<float> im2col(T * patch_len, 0.0f);
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            int t = py * pw + px;
            for (int c = 0; c < 3; c++) {
                for (int ky = 0; ky < P; ky++) {
                    int iy = py * P + ky;
                    if (iy >= th) continue;
                    for (int kx = 0; kx < P; kx++) {
                        int ix = px * P + kx;
                        if (ix >= tw) continue;
                        im2col[t * patch_len + c * P * P + ky * P + kx] = pixels[c * th * tw + iy * tw + ix];
                    }
                }
            }
        }
    }

    // Scalar fallback gated by env var
    static const bool scalar_patch = core_env::on("CRISPEMBED_LIGHTONOCR_SCALAR_PATCH");
    if (scalar_patch) {
        // weight: [D, patch_len] — dot product per output element
        std::vector<float> w(D * patch_len);
        ggml_backend_tensor_get(m.patch_conv_w, w.data(), 0, w.size() * sizeof(float));
        std::vector<float> result(T * D);
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++) {
                float s = 0;
                for (int k = 0; k < patch_len; k++) s += im2col[t * patch_len + k] * w[d * patch_len + k];
                result[t * D + d] = s;
            }
        return result;
    }

    // ggml graph: matmul weight × im2col → [D, T]
    // patch_conv_w is stored as [P, P, 3, D] in ggml, which flattened is [patch_len, D]
    // For ggml_mul_mat(A, B) = A^T × B, we need A=[patch_len, D], B=[patch_len, T]
    // Result: [D, T]
    size_t buf_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ggml_init_params ip{ buf_sz, nullptr, true };
    ggml_context * g = ggml_init(ip);

    // Reshape weight: [P, P, 3, D] → [patch_len, D] (same data, just metadata)
    ggml_tensor * w = ggml_reshape_2d(g, m.patch_conv_w, patch_len, D);

    ggml_tensor * inp = ggml_new_tensor_2d(g, GGML_TYPE_F32, patch_len, T);
    ggml_set_name(inp, "im2col");
    ggml_set_input(inp);

    ggml_tensor * out = ggml_mul_mat(g, w, inp); // [D, T]
    ggml_set_name(out, "patch_out");
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, gf, "lightonocr")) {
        fprintf(stderr, "lightonocr: patch_conv graph alloc failed, falling back to scalar\n");
        ggml_free(g);
        // Scalar fallback
        std::vector<float> wf(D * patch_len);
        ggml_backend_tensor_get(m.patch_conv_w, wf.data(), 0, wf.size() * sizeof(float));
        std::vector<float> result(T * D);
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++) {
                float s = 0;
                for (int k = 0; k < patch_len; k++) s += im2col[t * patch_len + k] * wf[d * patch_len + k];
                result[t * D + d] = s;
            }
        return result;
    }

    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "im2col"), im2col.data(), 0, T * patch_len * sizeof(float));

    locr_set_threads(ctx);
    ggml_backend_sched_graph_compute(ctx.sched, gf);

    std::vector<float> result(T * D);
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, "patch_out"), result.data(), 0, T * D * sizeof(float));
    ggml_free(g);
    return result;
}

// Build vision encoder ggml graph (24 transformer layers)
static bool run_vision_encoder(context & ctx, const std::vector<float> & patch_embeds,
                               const std::vector<float> & rope_cos, const std::vector<float> & rope_sin, int n_patches,
                               std::vector<float> & out) {
    auto & m = ctx.m;
    const int D = m.vis_dim;
    const int NH = m.vis_heads;
    const int HD = m.vis_head_dim;
    const float attn_scale = 1.0f / sqrtf((float)HD);
    const float vision_rms_eps = lightonocr3::vision_rms_epsilon(m.profile3);

    ggml_init_params ip{ ctx.compute_meta.size(), ctx.compute_meta.data(), true };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // Inputs
    ggml_tensor * x = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, n_patches);
    ggml_set_name(x, "vis_input");
    ggml_set_input(x);

    // cos/sin for 2D RoPE, broadcast over heads: (HD, 1, n_patches)
    ggml_tensor * cos_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, HD, 1, n_patches);
    ggml_tensor * sin_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, HD, 1, n_patches);
    ggml_set_name(cos_in, "cos_in");
    ggml_set_input(cos_in);
    ggml_set_name(sin_in, "sin_in");
    ggml_set_input(sin_in);

    // ln_pre (RMSNorm before transformer blocks)
    if (m.ln_pre_w) {
        x = ggml_rms_norm(g, x, vision_rms_eps);
        x = ggml_mul(g, x, m.ln_pre_w);
    }

    test_mark(ctx, g, gf, x, "vis_ln_pre");
    bool debug = LOCR_DEBUG;
    std::vector<ggml_tensor *> dbg_outputs; // side outputs to expand into graph

    // Debug: mark ln_pre output for readback
    if (debug && m.ln_pre_w) {
        ggml_tensor * ln_pre_dbg = ggml_cont(g, x);
        ggml_set_name(ln_pre_dbg, "dbg_ln_pre");
        ggml_set_output(ln_pre_dbg);
        dbg_outputs.push_back(ln_pre_dbg);
    }

    // RoPE helper (rotate-half) — broadcasts cos/sin (HD, 1, T) over NH heads
    auto apply_rope = [&](ggml_tensor * t) -> ggml_tensor * {
        int half = HD / 2;
        ggml_tensor * h1 = ggml_view_3d(g, t, half, NH, n_patches, t->nb[1], t->nb[2], 0);
        ggml_tensor * h2 = ggml_view_3d(g, t, half, NH, n_patches, t->nb[1], t->nb[2], (size_t)half * t->nb[0]);
        ggml_tensor * h2_neg = ggml_scale(g, ggml_cont(g, h2), -1.0f);
        ggml_tensor * rot = ggml_concat(g, h2_neg, ggml_cont(g, h1), 0);
        return ggml_add(g, ggml_mul(g, t, cos_in), ggml_mul(g, rot, sin_in));
    };

    // Transformer layers
    for (int il = 0; il < m.vis_layers; il++) {
        auto & L = m.vis[il];
        ggml_tensor * residual = x;

        // Pre-attn RMSNorm
        ggml_tensor * y = ggml_rms_norm(g, x, vision_rms_eps);
        y = ggml_mul(g, y, L.attn_norm_w);

        // Separate Q/K/V projections
        ggml_tensor * Q = ggml_mul_mat(g, L.q_w, y);
        ggml_tensor * K = ggml_mul_mat(g, L.k_w, y);
        ggml_tensor * V = ggml_mul_mat(g, L.v_w, y);

        Q = ggml_reshape_3d(g, Q, HD, NH, n_patches);
        K = ggml_reshape_3d(g, K, HD, NH, n_patches);
        V = ggml_reshape_3d(g, V, HD, NH, n_patches);
        Q = ggml_cont(g, Q);
        K = ggml_cont(g, K);

        // Apply 2D RoPE
        Q = apply_rope(Q);
        K = apply_rope(K);

        // Debug: mark Q/K after RoPE and V for readback (before permute)
        if (debug && il == 0) {
            char nm[32];
            ggml_tensor * q_dbg = ggml_cont(g, ggml_reshape_2d(g, Q, D, n_patches));
            snprintf(nm, sizeof(nm), "dbg_q_rope_%d", il);
            ggml_set_name(q_dbg, nm);
            ggml_set_output(q_dbg);
            dbg_outputs.push_back(q_dbg);

            ggml_tensor * k_dbg = ggml_cont(g, ggml_reshape_2d(g, K, D, n_patches));
            snprintf(nm, sizeof(nm), "dbg_k_rope_%d", il);
            ggml_set_name(k_dbg, nm);
            ggml_set_output(k_dbg);
            dbg_outputs.push_back(k_dbg);
        }

        Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3)); // (HD, T, NH)
        K = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3));
        V = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

        ggml_tensor * attn;
        if (use_flash_attn()) {
            attn = ggml_flash_attn_ext(g, Q, K, V, nullptr, attn_scale, 0.0f, 0.0f);
        } else {
            ggml_tensor * scores = ggml_mul_mat(g, K, Q);
            scores = ggml_soft_max_ext(g, scores, nullptr, attn_scale, 0.0f);
            ggml_tensor * V_perm = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3));
            attn = ggml_mul_mat(g, V_perm, scores);
            attn = ggml_cont(g, ggml_permute(g, attn, 0, 2, 1, 3));
        }
        attn = ggml_reshape_2d(g, attn, D, n_patches);

        // Output projection
        attn = ggml_mul_mat(g, L.o_w, attn);

        x = ggml_add(g, residual, attn);

        // Pre-FFN RMSNorm
        residual = x;
        y = ggml_rms_norm(g, x, vision_rms_eps);
        y = ggml_mul(g, y, L.ffn_norm_w);

        // SiLU FFN (SwiGLU): gate * silu(up) → down
        ggml_tensor * gate = ggml_silu(g, ggml_mul_mat(g, L.gate_w, y));
        ggml_tensor * up = ggml_mul_mat(g, L.up_w, y);
        ggml_tensor * ffn = ggml_mul(g, gate, up);
        ffn = ggml_mul_mat(g, L.down_w, ffn);

        x = ggml_add(g, residual, ffn);

        // Debug: skip remaining layers after first 1 for fast parity testing
        test_mark(ctx, g, gf, x, "vis_layer_" + std::to_string(il));
        if (debug && il == 0) {
            fprintf(stderr, "lightonocr: DEBUG — stopping vision encoder at layer %d\n", il);
            break;
        }
    }

    ggml_set_name(x, "vis_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    for (auto * dbg_t : dbg_outputs) ggml_build_forward_expand(gf, dbg_t);

    // Allocate and compute
    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, gf, "lightonocr")) {
        fprintf(stderr, "lightonocr: vision graph alloc failed\n");
        ggml_free(g);
        return false;
    }

    // Set inputs
    ggml_tensor * t_in = ggml_graph_get_tensor(gf, "vis_input");
    ggml_backend_tensor_set(t_in, patch_embeds.data(), 0, D * n_patches * sizeof(float));
    ggml_tensor * t_cos = ggml_graph_get_tensor(gf, "cos_in");
    ggml_backend_tensor_set(t_cos, rope_cos.data(), 0, HD * n_patches * sizeof(float));
    ggml_tensor * t_sin = ggml_graph_get_tensor(gf, "sin_in");
    ggml_backend_tensor_set(t_sin, rope_sin.data(), 0, HD * n_patches * sizeof(float));

    locr_set_threads(ctx);
    if (ggml_backend_sched_graph_compute(ctx.sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "lightonocr: vision graph compute failed\n");
        ggml_free(g);
        return false;
    }

    // Read output
    ggml_tensor * t_out = ggml_graph_get_tensor(gf, "vis_out");
    out.resize(D * n_patches);
    ggml_backend_tensor_get(t_out, out.data(), 0, out.size() * sizeof(float));

    test_read(ctx, gf, "vis_ln_pre");
    for (int il = 0; il < m.vis_layers; ++il) test_read(ctx, gf, "vis_layer_" + std::to_string(il));

    // Debug: read named debug tensors for parity comparison
    if (LOCR_DEBUG) {
        auto dump_dbg = [&](const char * name) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, name);
            if (!t) return;
            size_t nel = ggml_nelements(t);
            std::vector<float> d(nel);
            ggml_backend_tensor_get(t, d.data(), 0, nel * sizeof(float));
            int n = std::min((int)nel, 10);
            fprintf(stderr, "lightonocr: %s[0,:%d] =", name, n);
            for (int i = 0; i < n; i++) fprintf(stderr, " %.6f", d[i]);
            fprintf(stderr, "\n");
        };
        dump_dbg("dbg_ln_pre");
        dump_dbg("dbg_q_rope_0");
        dump_dbg("dbg_k_rope_0");
    }

    ggml_free(g);
    return true;
}

// ---------------------------------------------------------------------------
// Projection: spatial merge (2×2) + MLP + RMSNorm
// ---------------------------------------------------------------------------

static bool run_projection(context & ctx, const std::vector<float> & vis_out, int ph, int pw,
                           std::vector<float> & proj_out) {
    auto & m = ctx.m;
    int D = m.vis_dim;
    int merge = m.spatial_merge_size; // 2
    int mh = ph / merge;
    int mw = pw / merge;
    int n_merged = mh * mw;

    // Mistral3 projector applies norm(image_features) BEFORE the patch merger
    // (forward: norm → patch_merger → linear_1 → gelu → linear_2). The norm is
    // an RMSNorm over the D-dim vision features, per patch. Do it on CPU here,
    // before the 2×2 spatial merge, and drop the (wrong) trailing norm below.
    std::vector<float> vis_normed(vis_out.size());
    {
        std::vector<float> nw(D);
        ggml_backend_tensor_get(m.proj_norm_w, nw.data(), 0, D * sizeof(float));
        const float eps = ctx.m.lm_rms_eps; // text_config.rms_norm_eps
        int n_patches = ph * pw;
        for (int p = 0; p < n_patches; p++) {
            const float * src = vis_out.data() + (size_t)p * D;
            float * dst = vis_normed.data() + (size_t)p * D;
            double ss = 0.0;
            for (int i = 0; i < D; i++) ss += (double)src[i] * src[i];
            float scale = 1.0f / std::sqrt((float)(ss / D) + eps);
            for (int i = 0; i < D; i++) dst[i] = src[i] * scale * nw[i];
        }
    }

    test_emit(ctx, "proj_norm", vis_normed);

    // Spatial merge on CPU: group 2×2 patches → concat features.
    // Mistral3PatchMerger uses F.unfold, which orders the merge_dim vector
    // CHANNEL-major: [c0·(k00,k01,k10,k11), c1·(...), ...] — i.e. for each of
    // the D channels, the merge*merge kernel positions. (NOT patch-major.)
    int msq = merge * merge;
    int merge_dim = D * msq; // 4096
    std::vector<float> merged(merge_dim * n_merged, 0.0f);
    for (int my = 0; my < mh; my++) {
        for (int mx = 0; mx < mw; mx++) {
            int out_idx = my * mw + mx;
            float * dst = merged.data() + (size_t)out_idx * merge_dim;
            for (int dy = 0; dy < merge; dy++) {
                for (int dx = 0; dx < merge; dx++) {
                    int src_idx = (my * merge + dy) * pw + (mx * merge + dx);
                    int kpos = dy * merge + dx;
                    const float * src = vis_normed.data() + (size_t)src_idx * D;
                    for (int c = 0; c < D; c++) dst[c * msq + kpos] = src[c];
                }
            }
        }
    }

    // Build projection graph: merger → linear1 → GELU → linear2 → RMSNorm
    ggml_init_params ip{ ctx.compute_meta.size(), ctx.compute_meta.data(), true };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, 256, false);

    ggml_tensor * x = ggml_new_tensor_2d(g, GGML_TYPE_F32, merge_dim, n_merged);
    ggml_set_name(x, "merge_in");
    ggml_set_input(x);

    // patch_merger: (merge_dim → D)
    x = ggml_mul_mat(g, m.proj_merger_w, x);
    // linear1: (D → D)
    x = ggml_mul_mat(g, m.proj_linear1_w, x);
    x = ggml_gelu_erf(g, x);
    // linear2: (D → D). (The projector norm is applied to the vision features
    // BEFORE the merge above, matching Mistral3MultiModalProjector — not here.)
    x = ggml_mul_mat(g, m.proj_linear2_w, x);

    ggml_set_name(x, "proj_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    ggml_backend_sched_reset(ctx.sched);
    if (!ggml_backend_sched_alloc_graph(ctx.sched, gf)) {
        ggml_free(g);
        return false;
    }

    ggml_tensor * t_in = ggml_graph_get_tensor(gf, "merge_in");
    ggml_backend_tensor_set(t_in, merged.data(), 0, merged.size() * sizeof(float));

    locr_set_threads(ctx);
    if (ggml_backend_sched_graph_compute(ctx.sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(g);
        return false;
    }

    ggml_tensor * t_out = ggml_graph_get_tensor(gf, "proj_out");
    proj_out.resize(D * n_merged);
    ggml_backend_tensor_get(t_out, proj_out.data(), 0, proj_out.size() * sizeof(float));

    ggml_free(g);
    return true;
}

// ---------------------------------------------------------------------------
// Qwen3 decoder: prefill + KV-cached single-token decode
// ---------------------------------------------------------------------------

// Build prefill graph for the full input sequence (text + image tokens).
// Returns logits for the last token + K/V cache tensors.
static bool run_decoder_prefill(context & ctx, const std::vector<float> & image_embeds, int n_image_tokens,
                                int max_new_tokens, std::string & out_text) {
    const bool bench = ctx.bench;
    auto t_prefill_start = std::chrono::steady_clock::now();
    auto & m = ctx.m;
    const int D = m.lm_dim;
    const int V = m.vocab_size;
    const int n_layers = m.lm_layers;
    const int n_heads = m.lm_heads;
    const int n_kv_heads = m.lm_kv_heads;
    const int head_dim = m.lm_head_dim;
    const int kv_dim = head_dim * n_kv_heads;
    const float rms_eps = m.lm_rms_eps;
    const float rope_theta = m.lm_rope_theta;
    const int eos_id = m.eos_token_id;

    // Build prompt sequence: [text_before_image | image_tokens | text_after_image]
    // Chat template: <|im_start|>user\n[image]OCR this document.<|im_end|>\n<|im_start|>assistant\n
    // For simplicity, use a minimal prompt: just image tokens bracketed by
    // special tokens that tell the model to start generating.
    //
    // Token IDs for Qwen3 chat template:
    //   <|im_start|> = 151644, user = ? , <|im_end|> = 151645, assistant = ?
    // We'll embed a few framing tokens + image + assistant prefix.

    // Build the full prompt embedding: text tokens with image features spliced in.
    // Chat template for LightOnOCR:
    //   <|im_start|>user\n<image>OCR this document.<|im_end|>\n<|im_start|>assistant\n
    // We construct: [prefix_tokens] + [image_features] + [suffix_tokens]
    // where prefix = <|im_start|>user\n  and suffix = OCR this.<|im_end|>\n<|im_start|>assistant\n

    // Qwen3 chat template token IDs (verified with AutoTokenizer):
    //   <|im_start|>user\n  [IMAGE]  OCR this document.<|im_end|>\n<|im_start|>assistant\n
    // Prefix: before image. Suffix: after image + assistant trigger.
    std::vector<int32_t> prefix_ids = { 151644, 872, 198 }; // <|im_start|> user \n
    std::vector<int32_t> suffix_ids = {
        93495,  419,   2197, 13, // OCR this document.
        151645, 198,             // <|im_end|> \n
        151644, 77091, 198       // <|im_start|> assistant \n
    };
    if (!m.profile3 && core_env::on("CRISPEMBED_LIGHTONOCR2_HF_PARITY")) {
        // Opt-in exact match of the pinned Transformers README processor
        // template (system + image-only user turn). Default legacy behavior is
        // left untouched.
        prefix_ids = { 151644, 8948, 151645, 198, 151644, 872, 198 };
        suffix_ids = { 151645, 198, 151644, 77091, 198 };
    }

    if (m.profile3) {
        const bool grounding = core_env::on("CRISPEMBED_LIGHTONOCR3_GROUNDING");
        prefix_ids = grounding ? m.grounding_prefix : m.prompt_prefix;
        suffix_ids = grounding ? m.grounding_suffix : m.prompt_suffix;
    }
    // The reference generation_config stops on <|im_end|> and <|endoftext|>.
    const auto is_stop = [&](int id) {
        return m.profile3 ? std::find(m.stop_ids.begin(), m.stop_ids.end(), id) != m.stop_ids.end()
                          : id == eos_id || id == 151643;
    };
#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
    ctx.observed_ids.clear();
    ctx.applied_ids.clear();
#endif
    int n_prefix = (int)prefix_ids.size();
    int n_suffix = (int)suffix_ids.size();
    int n_prompt = n_prefix + n_image_tokens + n_suffix;
    if (m.profile3 && (max_new_tokens <= 0 || n_prompt > m.max_positions - max_new_tokens)) {
        fprintf(stderr, "lightonocr: candidate prompt/generation exceeds its 16384-position contract\n");
        return false;
    }
    ctx.last_truncated = false;
    max_new_tokens =
        core_decode::clamp_new_tokens(max_new_tokens, m.max_positions, n_prompt, "lightonocr", &ctx.last_truncated);
    if (max_new_tokens <= 0) return false;
#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
    if (!ctx.forced_tokens.empty() &&
        (ctx.forced_tokens.size() != size_t(max_new_tokens) ||
         std::any_of(ctx.forced_tokens.begin(), ctx.forced_tokens.end(), [&](int id) { return id < 0 || id >= V; })))
        return false;
    std::vector<float> prompt_ids(prefix_ids.begin(), prefix_ids.end());
    prompt_ids.insert(prompt_ids.end(), n_image_tokens, float(m.image_token_id));
    prompt_ids.insert(prompt_ids.end(), suffix_ids.begin(), suffix_ids.end());
    test_emit(ctx, "prompt_ids", prompt_ids);
#endif

    // Embed tokens via direct weight read — avoids ggml graph overhead per call.
    // embed_tokens is stored as [D, vocab] in ggml (row-major: row i = token i).
    // For quantized weights, dequantize the needed rows on the fly.
    auto embed_tokens_cpu = [&](const std::vector<int32_t> & ids) -> std::vector<float> {
        int n = (int)ids.size();
        std::vector<float> result(D * n);
        const size_t row_size = ggml_row_size(m.embed_tokens->type, D);
        for (int i = 0; i < n; i++) {
            int id = ids[i];
            if (m.embed_tokens->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(m.embed_tokens, result.data() + i * D, (size_t)id * row_size,
                                        D * sizeof(float));
            } else {
                // Quantized: read raw row, dequantize
                std::vector<uint8_t> raw(row_size);
                ggml_backend_tensor_get(m.embed_tokens, raw.data(), (size_t)id * row_size, row_size);
                const auto * traits = ggml_get_type_traits(m.embed_tokens->type);
                traits->to_float(raw.data(), result.data() + i * D, D);
            }
        }
        return result;
    };

    auto prefix_emb = embed_tokens_cpu(prefix_ids);
    auto suffix_emb = embed_tokens_cpu(suffix_ids);

    // Build combined embedding: [prefix_emb | image_embeds | suffix_emb]
    std::vector<float> full_emb(D * n_prompt);
    memcpy(full_emb.data(), prefix_emb.data(), D * n_prefix * sizeof(float));
    memcpy(full_emb.data() + D * n_prefix, image_embeds.data(), D * n_image_tokens * sizeof(float));
    memcpy(full_emb.data() + D * (n_prefix + n_image_tokens), suffix_emb.data(), D * n_suffix * sizeof(float));

    test_emit(ctx, "decoder_embed", full_emb);
    fprintf(stderr, "lightonocr: prompt = %d prefix + %d image + %d suffix = %d total\n", n_prefix, n_image_tokens,
            n_suffix, n_prompt);

    // Allocate persistent KV cache for exactly the positions the loop below can
    // reach. This used ctx.max_tokens (never set, so always 2048) while the
    // loop ran to max_new_tokens: a 4096-token request overran the cache at
    // ~2064 tokens and ggml aborted the process.
    int max_seq = n_prompt + max_new_tokens + 16;
    free_kv_cache(ctx);
    if (!alloc_kv_cache(ctx, max_seq)) {
        fprintf(stderr, "lightonocr: KV cache alloc failed\n");
        return false;
    }

    // Prefill: build decoder graph for n_prompt tokens
    ggml_init_params ip{ ctx.compute_meta.size(), ctx.compute_meta.data(), true };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // Input: pre-embedded sequence (D, n_prompt)
    ggml_tensor * x = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, n_prompt);
    ggml_set_name(x, "lm_input");
    ggml_set_input(x);

    // Causal mask: F16 for flash_attn, F32 for manual attention
    ggml_type mask_type = use_flash_attn() ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * mask = ggml_new_tensor_2d(g, mask_type, n_prompt, n_prompt);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);

    // Position IDs: [0, 1, 2, ..., n_prompt-1]
    ggml_tensor * pos_ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_prompt);
    ggml_set_name(pos_ids, "pos_ids");
    ggml_set_input(pos_ids);

    auto rmsnorm = [&rms_eps](ggml_context * gc, ggml_tensor * t, ggml_tensor * w) -> ggml_tensor * {
        return ggml_mul(gc, ggml_rms_norm(gc, t, rms_eps), w);
    };

    // Decoder layers
    for (int il = 0; il < n_layers; il++) {
        auto & L = m.lm[il];
        ggml_tensor * residual = x;

        // Pre-attn RMSNorm
        ggml_tensor * normed = rmsnorm(g, x, L.attn_norm_w);

        // Q/K/V (no bias)
        ggml_tensor * Q = ggml_mul_mat(g, L.q_w, normed);
        ggml_tensor * K = ggml_mul_mat(g, L.k_w, normed);
        ggml_tensor * V = ggml_mul_mat(g, L.v_w, normed);

        // Reshape: Q (head_dim, n_heads, T), K/V (head_dim, n_kv, T)
        Q = ggml_reshape_3d(g, Q, head_dim, n_heads, n_prompt);
        K = ggml_reshape_3d(g, K, head_dim, n_kv_heads, n_prompt);
        V = ggml_reshape_3d(g, V, head_dim, n_kv_heads, n_prompt);

        // QK norm (Qwen3): RMSNorm per head on the head_dim axis
        // Applied AFTER reshape but BEFORE RoPE (matching HF Qwen3Attention)
        if (m.use_qk_norm && L.q_norm_w && L.k_norm_w) {
            // Flatten heads×tokens for RMSNorm, then reshape back
            Q = ggml_cont(g, ggml_reshape_2d(g, Q, head_dim, n_heads * n_prompt));
            Q = ggml_rms_norm(g, Q, rms_eps);
            Q = ggml_mul(g, Q, L.q_norm_w);
            Q = ggml_cont(g, ggml_reshape_3d(g, Q, head_dim, n_heads, n_prompt));

            K = ggml_cont(g, ggml_reshape_2d(g, K, head_dim, n_kv_heads * n_prompt));
            K = ggml_rms_norm(g, K, rms_eps);
            K = ggml_mul(g, K, L.k_norm_w);
            K = ggml_cont(g, ggml_reshape_3d(g, K, head_dim, n_kv_heads, n_prompt));
        }

        // RoPE (standard 1D, not mRoPE)
        Q = ggml_rope_ext(g, Q, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        K = ggml_rope_ext(g, K, pos_ids, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);

        // Write post-RoPE K/V into persistent cache via ggml_cpy.
        // K/V are (head_dim, n_kv_heads, n_prompt) F32 → cache is (head_dim, max_seq, n_kv_heads, n_layers) in the selected cache type.
        // We permute to (head_dim, n_prompt, n_kv_heads) then cpy into a view at layer il, offset 0.
        {
            ggml_tensor * K_perm = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3)); // (hd, T, nkv)
            ggml_tensor * V_perm = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

            ggml_tensor * k_view = ggml_view_4d(g, ctx.kvc.k, head_dim, n_prompt, n_kv_heads, 1, ctx.kvc.k->nb[1],
                                                ctx.kvc.k->nb[2], ctx.kvc.k->nb[3], (size_t)il * ctx.kvc.k->nb[3]);
            ggml_tensor * v_view = ggml_view_4d(g, ctx.kvc.v, head_dim, n_prompt, n_kv_heads, 1, ctx.kvc.v->nb[1],
                                                ctx.kvc.v->nb[2], ctx.kvc.v->nb[3], (size_t)il * ctx.kvc.v->nb[3]);

            ggml_build_forward_expand(gf, ggml_cpy(g, K_perm, k_view));
            ggml_build_forward_expand(gf, ggml_cpy(g, V_perm, v_view));
        }

        float scale = 1.0f / sqrtf((float)head_dim);
        Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3)); // (hd, T, nh)
        K = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3)); // (hd, T, nkv)
        V = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

        ggml_tensor * attn;
        if (use_flash_attn()) {
            // flash_attn_ext handles GQA natively (broadcast rk2 = nh/nkv)
            attn = ggml_flash_attn_ext(g, Q, K, V, mask, scale, 0.0f, 0.0f);
        } else {
            // Manual attention needs matching head counts — expand K/V
            if (n_kv_heads < n_heads) {
                int repeat = n_heads / n_kv_heads;
                K = ggml_reshape_4d(g, K, head_dim, n_prompt, 1, n_kv_heads);
                K = ggml_repeat(g, K, ggml_new_tensor_4d(g, K->type, head_dim, n_prompt, repeat, n_kv_heads));
                K = ggml_reshape_3d(g, K, head_dim, n_prompt, n_heads);
                V = ggml_reshape_4d(g, V, head_dim, n_prompt, 1, n_kv_heads);
                V = ggml_repeat(g, V, ggml_new_tensor_4d(g, V->type, head_dim, n_prompt, repeat, n_kv_heads));
                V = ggml_reshape_3d(g, V, head_dim, n_prompt, n_heads);
            }
            ggml_tensor * scores = ggml_mul_mat(g, K, Q);
            scores = ggml_soft_max_ext(g, scores, mask, scale, 0.0f);
            ggml_tensor * V_perm = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3));
            attn = ggml_mul_mat(g, V_perm, scores);
            attn = ggml_cont(g, ggml_permute(g, attn, 0, 2, 1, 3));
        }
        int q_total = n_heads * head_dim;
        attn = ggml_reshape_2d(g, attn, q_total, n_prompt);

        // Output projection: (D, q_total) @ (q_total, T) → (D, T)
        attn = ggml_mul_mat(g, L.o_w, attn);

        x = ggml_add(g, residual, attn);

        // FFN: SwiGLU
        residual = x;
        normed = rmsnorm(g, x, L.ffn_norm_w);

        ggml_tensor * gate = ggml_silu(g, ggml_mul_mat(g, L.gate_w, normed));
        ggml_tensor * up = ggml_mul_mat(g, L.up_w, normed);
        ggml_tensor * ffn = ggml_mul(g, gate, up);
        ffn = ggml_mul_mat(g, L.down_w, ffn);

        x = ggml_add(g, residual, ffn);
        test_mark(ctx, g, gf, x, "llm_layer_" + std::to_string(il));
    }

    // Final RMSNorm
    x = rmsnorm(g, x, m.lm_norm_w);
    test_mark(ctx, g, gf, x, "llm_final_norm");

    // LM head: tied weights (embed_tokens transposed)
    // Only decode last token to save memory
    ggml_tensor * last_x = ggml_view_2d(g, x, D, 1, x->nb[1], (size_t)(n_prompt - 1) * x->nb[1]);
    last_x = ggml_cont(g, last_x);
    ggml_tensor * last_logits = ggml_mul_mat(g, m.embed_tokens, last_x);
    last_logits = ggml_reshape_1d(g, last_logits, V);
    ggml_set_name(last_logits, "last_logits");
    ggml_set_output(last_logits);
    ggml_build_forward_expand(gf, last_logits);

    // K/V outputs are named k_out_N/v_out_N — extracted after compute via ggml_graph_get_tensor

    // Allocate and compute
    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, gf, "lightonocr")) {
        fprintf(stderr, "lightonocr: decoder prefill alloc failed\n");
        ggml_backend_sched_reset(ctx.sched);
        ggml_free(g);
        return false;
    }

    // Set inputs
    ggml_tensor * t_in = ggml_graph_get_tensor(gf, "lm_input");
    ggml_backend_tensor_set(t_in, full_emb.data(), 0, D * n_prompt * sizeof(float));

    // Build causal mask (-inf above diagonal)
    ggml_tensor * t_mask = ggml_graph_get_tensor(gf, "causal_mask");
    if (use_flash_attn()) {
        std::vector<ggml_fp16_t> mask_data(n_prompt * n_prompt);
        for (int i = 0; i < n_prompt; i++)
            for (int j = 0; j < n_prompt; j++)
                mask_data[i * n_prompt + j] = ggml_fp32_to_fp16((j <= i) ? 0.0f : -INFINITY);
        ggml_backend_tensor_set(t_mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    } else {
        std::vector<float> mask_data(n_prompt * n_prompt);
        for (int i = 0; i < n_prompt; i++)
            for (int j = 0; j < n_prompt; j++) mask_data[i * n_prompt + j] = (j <= i) ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(t_mask, mask_data.data(), 0, mask_data.size() * sizeof(float));
    }

    // Position IDs: [0, 1, 2, ..., n_prompt-1]
    std::vector<int32_t> pos_data(n_prompt);
    for (int i = 0; i < n_prompt; i++) pos_data[i] = i;
    ggml_tensor * t_pos = ggml_graph_get_tensor(gf, "pos_ids");
    ggml_backend_tensor_set(t_pos, pos_data.data(), 0, n_prompt * sizeof(int32_t));

    locr_set_threads(ctx);
    if (ggml_backend_sched_graph_compute(ctx.sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "lightonocr: decoder prefill compute failed\n");
        ggml_backend_sched_reset(ctx.sched);
        ggml_free(g);
        return false;
    }

    // Read last logits
    std::vector<float> logits_data(V);
    ggml_tensor * t_logits = ggml_graph_get_tensor(gf, "last_logits");
    ggml_backend_tensor_get(t_logits, logits_data.data(), 0, V * sizeof(float));

    for (int il = 0; il < m.lm_layers; ++il) test_read(ctx, gf, "llm_layer_" + std::to_string(il));
    test_read(ctx, gf, "llm_final_norm");

    // KV cache was written directly into persistent tensors by ggml_cpy
    ggml_free(g);
    ctx.kvc.n_past = n_prompt;
    bool kv_ok = ctx.kvc.allocated && !LOCR_NO_KV;
    fprintf(stderr, "lightonocr: KV cache: %s (%s, %d tokens cached)\n", kv_ok ? "OK" : "DISABLED",
            ggml_type_name(ctx.kvc.k->type), n_prompt);

    ctx.char_confidences.clear();
    std::vector<int32_t> generated;
    int best = 0;
    float best_score = -INFINITY;
    for (int v = 0; v < V; v++)
        if (logits_data[v] > best_score) {
            best_score = logits_data[v];
            best = v;
        }
    best = test_choice(ctx, best, 0, logits_data);
    generated.push_back(best);
    core_decode::repetition_guard repeat_guard;
    repeat_guard.push(best);
    {
        float se = 0;
        for (int v = 0; v < V; v++) se += expf(logits_data[v] - best_score);
        ctx.char_confidences.push_back(1.0f / se);
    }

    if (bench) {
        auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_prefill_start)
                .count();
        fprintf(stderr, "[lightonocr-bench] prefill: %lldms\n", (long long)ms);
    }
    fprintf(stderr, "lightonocr: prefill done, first token=%d (score=%.2f)\n", best, best_score);
    fprintf(stderr, "lightonocr: logits[0..4] = [%.3f, %.3f, %.3f, %.3f, %.3f]\n", logits_data[0], logits_data[1],
            logits_data[2], logits_data[3], logits_data[4]);
    fprintf(stderr, "lightonocr: logits[eos=%d] = %.3f\n", eos_id, logits_data[eos_id]);

    if (is_stop(best)) {
#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
        test_emit(ctx, "generated_ids", std::vector<float>(ctx.observed_ids.begin(), ctx.observed_ids.end()));
#endif
        out_text = "";
        return true;
    }

    // KV-cached decode: persistent cache, graph rebuilt per step with ggml_view
    long long decode_total_ms = 0;
    int decode_steps = 0;
    int kv_repeat = n_heads / n_kv_heads;

    // Build the single-token decode graph for a given n_past. Factored out of the
    // loop so LOCR_DECODE_CACHE=1 can reserve a dedicated gallocr once at the max
    // KV length (np = max_seq-1) and reuse the no-realloc fast path every step,
    // computing sched-free. Structure is n_past-invariant (constant node count);
    // only tensor shapes grow with Lk. Output-identical.
    auto build_step_graph = [&](int np) -> std::pair<ggml_context *, ggml_cgraph *> {
        int Lk = np + 1; // total KV length after this step
        ggml_init_params ip2{ ctx.compute_meta.size(), ctx.compute_meta.data(), true };
        ggml_context * g2 = ggml_init(ip2);
        ggml_cgraph * gf2 = ggml_new_graph_custom(g2, 16384, false);

        ggml_tensor * x2 = ggml_new_tensor_2d(g2, GGML_TYPE_F32, D, 1);
        ggml_set_name(x2, "tok_emb");
        ggml_set_input(x2);
        ggml_tensor * pos2 = ggml_new_tensor_1d(g2, GGML_TYPE_I32, 1);
        ggml_set_name(pos2, "pos_ids");
        ggml_set_input(pos2);

        ggml_tensor * cur = x2;
        for (int il = 0; il < n_layers; il++) {
            auto & L = m.lm[il];
            ggml_tensor * res = cur;
            ggml_tensor * normed = rmsnorm(g2, cur, L.attn_norm_w);

            ggml_tensor * Q = ggml_mul_mat(g2, L.q_w, normed);
            ggml_tensor * K_new = ggml_mul_mat(g2, L.k_w, normed);
            ggml_tensor * V_new = ggml_mul_mat(g2, L.v_w, normed);

            Q = ggml_reshape_3d(g2, Q, head_dim, n_heads, 1);
            K_new = ggml_reshape_3d(g2, K_new, head_dim, n_kv_heads, 1);
            V_new = ggml_reshape_3d(g2, V_new, head_dim, n_kv_heads, 1);

            // QK norm
            if (m.use_qk_norm && L.q_norm_w && L.k_norm_w) {
                Q = ggml_cont(g2, ggml_reshape_2d(g2, Q, head_dim, n_heads));
                Q = ggml_rms_norm(g2, Q, rms_eps);
                Q = ggml_mul(g2, Q, L.q_norm_w);
                Q = ggml_cont(g2, ggml_reshape_3d(g2, Q, head_dim, n_heads, 1));
                K_new = ggml_cont(g2, ggml_reshape_2d(g2, K_new, head_dim, n_kv_heads));
                K_new = ggml_rms_norm(g2, K_new, rms_eps);
                K_new = ggml_mul(g2, K_new, L.k_norm_w);
                K_new = ggml_cont(g2, ggml_reshape_3d(g2, K_new, head_dim, n_kv_heads, 1));
            }

            // RoPE
            Q = ggml_rope_ext(g2, Q, pos2, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f,
                              0.0f, 0.0f);
            K_new = ggml_rope_ext(g2, K_new, pos2, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f,
                                  1.0f, 0.0f, 0.0f);

            // Write new K/V into persistent cache at np
            ggml_tensor * K_new_perm = ggml_cont(g2, ggml_permute(g2, K_new, 0, 2, 1, 3)); // (hd, 1, nkv)
            ggml_tensor * V_new_perm = ggml_cont(g2, ggml_permute(g2, V_new, 0, 2, 1, 3));

            ggml_tensor * k_dst =
                ggml_view_4d(g2, ctx.kvc.k, head_dim, 1, n_kv_heads, 1, ctx.kvc.k->nb[1], ctx.kvc.k->nb[2],
                             ctx.kvc.k->nb[3], (size_t)il * ctx.kvc.k->nb[3] + (size_t)np * ctx.kvc.k->nb[1]);
            ggml_tensor * v_dst =
                ggml_view_4d(g2, ctx.kvc.v, head_dim, 1, n_kv_heads, 1, ctx.kvc.v->nb[1], ctx.kvc.v->nb[2],
                             ctx.kvc.v->nb[3], (size_t)il * ctx.kvc.v->nb[3] + (size_t)np * ctx.kvc.v->nb[1]);

            ggml_build_forward_expand(gf2, ggml_cpy(g2, K_new_perm, k_dst));
            ggml_build_forward_expand(gf2, ggml_cpy(g2, V_new_perm, v_dst));

            // Read full KV history [0..Lk) from cache
            ggml_tensor * Kfull = ggml_cont(g2, ggml_view_3d(g2, ctx.kvc.k, head_dim, Lk, n_kv_heads, ctx.kvc.k->nb[1],
                                                             ctx.kvc.k->nb[2], (size_t)il * ctx.kvc.k->nb[3]));
            ggml_tensor * Vfull = ggml_cont(g2, ggml_view_3d(g2, ctx.kvc.v, head_dim, Lk, n_kv_heads, ctx.kvc.v->nb[1],
                                                             ctx.kvc.v->nb[2], (size_t)il * ctx.kvc.v->nb[3]));

            // Kfull/Vfull are (hd, Lk, nkv). Q is (hd, nh, 1).
            float sc = 1.0f / sqrtf((float)head_dim);
            Q = ggml_cont(g2, ggml_permute(g2, Q, 0, 2, 1, 3));

            ggml_tensor * attn;
            if (use_flash_attn()) {
                // flash_attn_ext handles GQA natively (broadcast rk2 = nh/nkv)
                attn = ggml_flash_attn_ext(g2, Q, Kfull, Vfull, nullptr, sc, 0.0f, 0.0f);
            } else {
                // Manual attention needs expanded heads
                if (kv_repeat > 1) {
                    Kfull = ggml_reshape_4d(g2, Kfull, head_dim, Lk, 1, n_kv_heads);
                    Kfull = ggml_repeat(g2, Kfull,
                                        ggml_new_tensor_4d(g2, Kfull->type, head_dim, Lk, kv_repeat, n_kv_heads));
                    Kfull = ggml_reshape_3d(g2, Kfull, head_dim, Lk, n_heads);
                    Vfull = ggml_reshape_4d(g2, Vfull, head_dim, Lk, 1, n_kv_heads);
                    Vfull = ggml_repeat(g2, Vfull,
                                        ggml_new_tensor_4d(g2, Vfull->type, head_dim, Lk, kv_repeat, n_kv_heads));
                    Vfull = ggml_reshape_3d(g2, Vfull, head_dim, Lk, n_heads);
                }
                Kfull = ggml_cont(g2, ggml_permute(g2, Kfull, 0, 2, 1, 3));
                Vfull = ggml_cont(g2, ggml_permute(g2, Vfull, 0, 2, 1, 3));
                ggml_tensor * scores = ggml_mul_mat(g2, Kfull, Q);
                scores = ggml_soft_max_ext(g2, scores, nullptr, sc, 0.0f);
                ggml_tensor * Vp = ggml_cont(g2, ggml_permute(g2, Vfull, 1, 0, 2, 3));
                attn = ggml_mul_mat(g2, Vp, scores);
                attn = ggml_cont(g2, ggml_permute(g2, attn, 0, 2, 1, 3));
            }
            attn = ggml_reshape_2d(g2, attn, n_heads * head_dim, 1);
            attn = ggml_mul_mat(g2, L.o_w, attn);
            cur = ggml_add(g2, res, attn);

            // FFN
            res = cur;
            normed = rmsnorm(g2, cur, L.ffn_norm_w);
            ggml_tensor * gate = ggml_silu(g2, ggml_mul_mat(g2, L.gate_w, normed));
            ggml_tensor * up = ggml_mul_mat(g2, L.up_w, normed);
            cur = ggml_add(g2, res, ggml_mul_mat(g2, L.down_w, ggml_mul(g2, gate, up)));
        }

        cur = rmsnorm(g2, cur, m.lm_norm_w);
        ggml_tensor * ll = ggml_reshape_1d(g2, ggml_mul_mat(g2, m.embed_tokens, cur), V);
        ggml_set_name(ll, "last_logits");
        ggml_set_output(ll);
        ggml_build_forward_expand(gf2, ll);
        return { g2, gf2 };
    };

    static const bool locr_cache = core_env::on("LOCR_DECODE_CACHE");
    if (locr_cache && !ctx.decode_galloc) {
        ctx.decode_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx.backend));
        auto [rg, rgf] = build_step_graph(ctx.kvc.max_seq - 1);
        bool reserved = ggml_gallocr_reserve(ctx.decode_galloc, rgf);
        ggml_free(rg);
        if (!reserved) {
            fprintf(stderr, "lightonocr: decode gallocr reserve failed; using sched\n");
            ggml_gallocr_free(ctx.decode_galloc);
            ctx.decode_galloc = nullptr;
        } else {
            fprintf(stderr, "lightonocr: decode-step graph cache active (reserved at max_seq=%d)\n", ctx.kvc.max_seq);
        }
    }

    for (int step = 1; step < max_new_tokens && !is_stop(best) && !repeat_guard.stopped(); step++) {
        if (!kv_ok) {
            ctx.last_truncated = true;
            break;
        }

        auto t_step_start = std::chrono::steady_clock::now();
        int n_past = ctx.kvc.n_past;

        // Embed new token
        auto tok_emb = embed_tokens_cpu({ (int32_t)best });

        // Build single-token decode graph with persistent KV cache (shared with
        // the LOCR_DECODE_CACHE reserve above).
        auto [g2, gf2] = build_step_graph(n_past);

        if (ctx.decode_galloc) {
            // Cached path: reserved gallocr (no per-step realloc) + sched-free.
            if (!ggml_gallocr_alloc_graph(ctx.decode_galloc, gf2)) {
                ggml_free(g2);
                return false;
            }
        } else {
            ggml_backend_sched_reset(ctx.sched);
            if (!ggml_backend_sched_alloc_graph(ctx.sched, gf2)) {
                ggml_backend_sched_reset(ctx.sched);
                ggml_free(g2);
                return false;
            }
        }

        // Set inputs
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf2, "tok_emb"), tok_emb.data(), 0, D * sizeof(float));
        int32_t pos_val = n_past;
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf2, "pos_ids"), &pos_val, 0, sizeof(int32_t));

        locr_set_threads(ctx);
        ggml_status st = ctx.decode_galloc ? ggml_backend_graph_compute(ctx.backend, gf2)
                                           : ggml_backend_sched_graph_compute(ctx.sched, gf2);
        if (st != GGML_STATUS_SUCCESS) {
            if (!ctx.decode_galloc) ggml_backend_sched_reset(ctx.sched);
            ggml_free(g2);
            return false;
        }

        ggml_backend_tensor_get(ggml_graph_get_tensor(gf2, "last_logits"), logits_data.data(), 0, V * sizeof(float));

        ctx.kvc.n_past++;
        ggml_free(g2);

        best = 0;
        best_score = -INFINITY;
        for (int v = 0; v < V; v++)
            if (logits_data[v] > best_score) {
                best_score = logits_data[v];
                best = v;
            }
        best = test_choice(ctx, best, step, logits_data);
        if (is_stop(best)) break;
        generated.push_back(best);
        if (repeat_guard.push(best)) {
            core_decode::report_repetition_stop("lightonocr", repeat_guard, (int)generated.size());
            ctx.last_truncated = true;
        }
        {
            float se = 0;
            for (int v = 0; v < V; v++) se += expf(logits_data[v] - best_score);
            ctx.char_confidences.push_back(1.0f / se);
        }
        auto t_step_end = std::chrono::steady_clock::now();
        double step_ms = std::chrono::duration<double, std::milli>(t_step_end - t_step_start).count();
        if (bench) {
            long long step_ms_ll = (long long)step_ms;
            decode_total_ms += step_ms_ll;
            decode_steps++;
            fprintf(stderr, "[lightonocr-bench] decode_step[%d]: %lldms\n", step, step_ms_ll);
        } else {
            fprintf(stderr, "  gen[%d] tok=%d (%.0fms)%s\n", step, best, step_ms, kv_ok ? " cached" : "");
        }
    }

    if (bench) {
        fprintf(stderr, "[lightonocr-bench] decode_total: %lldms (%d steps)\n", decode_total_ms, decode_steps);
    }

    // Decode generated token IDs to text via the shared GPT-2 byte-level
    // decoder (inverse of byte_encoder(): "Ġ" -> space, "Ċ" -> newline, and
    // all other bytes — the old code only stripped a single leading "Ġ").
    out_text = "";
    for (int id : generated) {
        if (is_stop(id)) break;
        if (m.profile3 && (id >= m.actual_vocab_size ||
                           std::find(m.special_ids.begin(), m.special_ids.end(), id) != m.special_ids.end()))
            continue;
        if (id >= 0 && id < (int)ctx.vocab.size()) core_bpe::unicode_to_bytes(ctx.vocab[id], out_text);
    }

#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
    test_emit(ctx, "generated_ids", std::vector<float>(ctx.observed_ids.begin(), ctx.observed_ids.end()));
#endif
    return true;
}

// ---------------------------------------------------------------------------
// Full inference: vision → projection → decoder (greedy)
// ---------------------------------------------------------------------------

std::string recognize_raw(context & ctx, const uint8_t * pixels, int width, int height, int channels, int max_tokens) {
    ctx.recognition_failed = true;
    ctx.last_truncated = false;
    ctx.char_confidences.clear();
    if (!pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) return "";
    const bool bench = ctx.bench;
    auto t_total = std::chrono::steady_clock::now();
    // Convert to RGB
    std::vector<uint8_t> rgb;
    const uint8_t * rgb_data = pixels;
    if (channels == 1) {
        rgb.resize(width * height * 3);
        for (int i = 0; i < width * height; i++) rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = pixels[i];
        rgb_data = rgb.data();
    } else if (channels == 4) {
        rgb.resize(width * height * 3);
        for (int i = 0; i < width * height; i++) {
            rgb[i * 3 + 0] = pixels[i * 4 + 0];
            rgb[i * 3 + 1] = pixels[i * 4 + 1];
            rgb[i * 3 + 2] = pixels[i * 4 + 2];
        }
        rgb_data = rgb.data();
    }

    int ph = 0, pw = 0;
    std::vector<float> img;
    if (ctx.m.profile3) {
        // A max-pixel override would change the pinned processor and is rejected
        // for this bounded qualification lane rather than silently approximated.
        const char * max_pixels_override = std::getenv("CRISPEMBED_MAX_PIXELS");
        if (max_pixels_override && *max_pixels_override) {
            fprintf(stderr, "lightonocr: unset CRISPEMBED_MAX_PIXELS for the pinned LightOnOCR-3 profile\n");
            return "";
        }
        try {
            img = lightonocr3::preprocess(rgb_data, height, width, ph, pw);
        } catch (const std::exception & e) {
            fprintf(stderr, "lightonocr: %s\n", e.what());
            return "";
        }
    } else if (core_env::on("CRISPEMBED_LIGHTONOCR2_HF_PARITY")) {
        // Opt-in pinned Pixtral/LightOnOCR-2 processor geometry and torchvision
        // uint8 antialiased bicubic resize: floor downscale, ceil to 14, no
        // forced even patch count (unfold drops the unmatched edge patch).
        try {
            img = lightonocr3::preprocess(rgb_data, height, width, ph, pw);
        } catch (const std::exception & e) {
            fprintf(stderr, "lightonocr: %s\n", e.what());
            return "";
        }
    } else {
        // Fit the longest side to the GPU's free memory (core/vlm_fit.h).
        int max_side = (int)ctx.m.image_size;
        {
            const auto & m = ctx.m;
            const double ps = (double)m.patch_size, ms = (double)m.spatial_merge_size;
            const int kv_dim = (int)(m.lm_head_dim * m.lm_kv_heads);
            core_vlm_fit::cost c;
            c.pixels_per_patch = ps * ps;
            c.pixels_per_token = ps * ps * ms * ms;
            c.encoder_per_patch = core_vlm_fit::encoder_bytes_per_patch((int)m.vis_dim, (int)m.vis_inter);
            c.decoder_per_token =
                core_vlm_fit::decoder_bytes_per_token((int)m.lm_layers, kv_dim, 2, (int)m.lm_dim, (int)m.lm_inter);
            c.kv_per_token = 2.0 * m.lm_layers * kv_dim * 2;
            c.fixed_tokens = 32.0 + (max_tokens > 0 ? max_tokens : 2048);
            const double scale = std::min(1.0, (double)max_side / std::max(width, height));
            const long long page_px = (long long)(scale * width * scale * height);
            size_t reusable = ctx.sched ? ggml_backend_sched_get_buffer_size(ctx.sched, ctx.backend) : 0;
            if (ctx.kvc.buf) reusable += ggml_backend_buffer_get_size(ctx.kvc.buf);
            const long long fitted =
                core_vlm_fit::fit_and_report("lightonocr", c, page_px, (long long)(ps * ps * ms * ms * 16),
                                             core_vlm_fit::device_budget(ctx.backend, reusable));
            if (fitted < page_px) max_side = std::max(28, (int)(max_side * std::sqrt((double)fitted / page_px)));
        }
        img = preprocess_image(rgb_data, width, height, ctx.m.patch_size, max_side, &ph, &pw);
    }
    test_emit(ctx, "pixel_values", img);
    int n_patches = ph * pw;
    fprintf(stderr, "lightonocr: image %dx%d → %dx%d patches (%d total)\n", width, height, pw, ph, n_patches);

    // Step 1: patch conv on CPU
    int th = ph * ctx.m.patch_size;
    int tw = pw * ctx.m.patch_size;
    auto patch_embeds = apply_patch_conv(ctx, img, th, tw, ph, pw);
    fprintf(stderr, "lightonocr: patch_conv done (%d patches × %d dim)\n", n_patches, ctx.m.vis_dim);
    // Debug: print first patch values for parity check
    fprintf(stderr, "lightonocr: patch[0,:5] = [%.8f, %.8f, %.8f, %.8f, %.8f]\n", patch_embeds[0], patch_embeds[1],
            patch_embeds[2], patch_embeds[3], patch_embeds[4]);
    // (patch[7] debug removed — was used for image resize parity debugging)

    test_emit(ctx, "patch_conv", patch_embeds);

    // Step 2: 2D RoPE
    std::vector<float> rope_cos, rope_sin;
    compute_2d_rope(ph, pw, ctx.m.vis_head_dim, ctx.m.vis_rope_theta, rope_cos, rope_sin);
    if (LOCR_DEBUG) {
        fprintf(stderr, "lightonocr: rope_cos[0,:5] = [%.6f, %.6f, %.6f, %.6f, %.6f]\n", rope_cos[0], rope_cos[1],
                rope_cos[2], rope_cos[3], rope_cos[4]);
        fprintf(stderr, "lightonocr: rope_sin[0,:5] = [%.6f, %.6f, %.6f, %.6f, %.6f]\n", rope_sin[0], rope_sin[1],
                rope_sin[2], rope_sin[3], rope_sin[4]);
    }

    // Step 3: vision encoder
    auto t_vis = std::chrono::steady_clock::now();
    std::vector<float> vis_out;
    if (!run_vision_encoder(ctx, patch_embeds, rope_cos, rope_sin, n_patches, vis_out)) {
        return "";
    }
    if (bench) {
        auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_vis).count();
        fprintf(stderr, "[lightonocr-bench] vision_encoder: %lldms\n", (long long)ms);
    }
    fprintf(stderr, "lightonocr: vision encoder done\n");
    if (LOCR_DEBUG) {
        fprintf(stderr, "lightonocr: vis_out[0,:5] = [%.6f, %.6f, %.6f, %.6f, %.6f]\n", vis_out[0], vis_out[1],
                vis_out[2], vis_out[3], vis_out[4]);
    }

    // Step 4: projection (spatial merge + MLP)
    auto t_proj = std::chrono::steady_clock::now();
    std::vector<float> proj_out;
    if (!run_projection(ctx, vis_out, ph, pw, proj_out)) {
        return "";
    }
    test_emit(ctx, "proj_out", proj_out);
    int n_image_tokens = (ph / ctx.m.spatial_merge_size) * (pw / ctx.m.spatial_merge_size);
    if (bench) {
        auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_proj).count();
        fprintf(stderr, "[lightonocr-bench] projection: %lldms\n", (long long)ms);
    }
    fprintf(stderr, "lightonocr: projection done → %d image tokens\n", n_image_tokens);

    if (const char * dp = getenv("CRISPEMBED_LIGHTON_DUMP")) {
        auto wr = [&](const char * suf, const std::vector<float> & v) {
            std::string p = std::string(dp) + suf;
            FILE * f = fopen(p.c_str(), "wb");
            if (f) {
                fwrite(v.data(), sizeof(float), v.size(), f);
                fclose(f);
            }
            fprintf(stderr, "lighton dump %s: %zu floats\n", suf, v.size());
        };
        wr("_vis.bin", vis_out);
        wr("_proj.bin", proj_out);
    }

    // Step 5: Qwen3 decoder — greedy generation from image tokens
    std::string gen_text;
    if (!run_decoder_prefill(ctx, proj_out, n_image_tokens, max_tokens, gen_text)) {
        fprintf(stderr, "lightonocr: decoder failed\n");
        ctx.char_confidences.clear();
        return "";
    }
    if (bench) {
        auto total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_total).count();
        fprintf(stderr, "[lightonocr-bench] total: %lldms\n", (long long)total_ms);
    }
    fprintf(stderr, "lightonocr: generated: %s\n", gen_text.c_str());

    ctx.recognition_failed = false;
    return gen_text;
}

std::string recognize_file(context & ctx, const char * image_path, int max_tokens) {
    int w, h, ch;
    unsigned char * data = image_path ? stbi_load(image_path, &w, &h, &ch, 3) : nullptr;
    if (!data) {
        fprintf(stderr, "lightonocr: cannot load %s\n", image_path ? image_path : "(null image path)");
        ctx.recognition_failed = true;
        ctx.last_truncated = false;
        ctx.char_confidences.clear();
        return "";
    }
    auto result = recognize_raw(ctx, data, w, h, 3, max_tokens);
    stbi_image_free(data);
    return result;
}

} // namespace lightonocr

// ── C ABI ──

struct lightonocr_context {
    lightonocr::context ctx;
    int max_tokens = 2048;
};

extern "C" lightonocr_context * lightonocr_init(const char * model_path, int n_threads) {
    auto * c = new lightonocr_context;
    if (!lightonocr::load(c->ctx, model_path, n_threads)) {
        delete c;
        return nullptr;
    }
    return c;
}

extern "C" void lightonocr_free(lightonocr_context * c) {
    if (!c) return;
    lightonocr::free_(c->ctx);
    delete c;
}

extern "C" void lightonocr_set_max_tokens(lightonocr_context * c, int max_tokens) {
    if (c) c->max_tokens = max_tokens;
}

extern "C" int lightonocr_get_max_tokens(const lightonocr_context * c) {
    return c ? c->max_tokens : 0;
}

// 1 when the last recognition stopped before EOS because the token request
// did not fit the context or the repetition guard ended a loop.
extern "C" int lightonocr_last_truncated(const lightonocr_context * c) {
    return c && c->ctx.last_truncated ? 1 : 0;
}

extern "C" const char * lightonocr_recognize_raw(lightonocr_context * c, const uint8_t * pixels, int width, int height,
                                                 int channels, int * out_len) {
    if (out_len) *out_len = 0;
    if (!c) return nullptr;
    c->ctx.last_text = lightonocr::recognize_raw(c->ctx, pixels, width, height, channels, c->max_tokens);
    if (c->ctx.recognition_failed) return nullptr;
    if (out_len) *out_len = (int)c->ctx.last_text.size();
    return c->ctx.last_text.c_str();
}

extern "C" const char * lightonocr_recognize_file(lightonocr_context * c, const char * image_path, int * out_len) {
    if (out_len) *out_len = 0;
    if (!c) return nullptr;
    c->ctx.last_text = lightonocr::recognize_file(c->ctx, image_path, c->max_tokens);
    if (c->ctx.recognition_failed) return nullptr;
    if (out_len) *out_len = (int)c->ctx.last_text.size();
    return c->ctx.last_text.c_str();
}

extern "C" const float * lightonocr_confidences(const lightonocr_context * c, int * n) {
    if (!c || c->ctx.char_confidences.empty()) {
        if (n) *n = 0;
        return nullptr;
    }
    if (n) *n = (int)c->ctx.char_confidences.size();
    return c->ctx.char_confidences.data();
}

extern "C" float lightonocr_mean_confidence(const lightonocr_context * c) {
    if (!c || c->ctx.char_confidences.empty()) return 0.0f;
    double s = 0;
    for (float v : c->ctx.char_confidences) s += v;
    return (float)(s / c->ctx.char_confidences.size());
}

#ifdef CRISPEMBED_LIGHTONOCR3_TESTING
void lightonocr_test_set_observer(lightonocr_context * ctx, lightonocr_test_callback callback, void * data) {
    ctx->ctx.observer = callback;
    ctx->ctx.observer_data = data;
}
void lightonocr_test_force_tokens(lightonocr_context * ctx, const int32_t * tokens, size_t count) {
    ctx->ctx.forced_tokens.clear();
    if (count) ctx->ctx.forced_tokens.assign(tokens, tokens + count);
}
bool lightonocr_test_is_profile3(const lightonocr_context * ctx) {
    return ctx->ctx.m.profile3;
}
const int32_t * lightonocr_test_generated_ids(const lightonocr_context * ctx, size_t * count, bool argmax) {
    const auto & ids = argmax ? ctx->ctx.observed_ids : ctx->ctx.applied_ids;
    *count = ids.size();
    return ids.data();
}
#endif
