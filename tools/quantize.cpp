// quantize.cpp — GGUF tensor re-quantization tool for CrispEmbed.
//
// Adapted from CrispASR/examples/crispasr-quantize/main.cpp.
// Takes any GGUF model and re-quantizes all eligible tensors to the
// target type, preserving metadata and non-quantizable tensors
// (norms, positional embeddings, biases, small tables).
//
// Usage:
//   crispembed-quantize input.gguf output.gguf q4_k
//   crispembed-quantize input.gguf output.gguf q8_0

#include "ggml.h"
#include "gguf.h"

#include "../src/core/imatrix_alias.h"
#include "../src/core/lighton4b_imatrix.h"
#include "../src/core/lighton4b_imatrix_q4km.h"
#include "../src/core/gguf_file_type.h"
#include "../src/core/json.h"
#include "../src/core/sha256.h"
#include "../src/core/env_gate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

static const std::map<std::string, enum ggml_ftype> FTYPE_MAP = {
    { "f16", GGML_FTYPE_MOSTLY_F16 },       { "q4_0", GGML_FTYPE_MOSTLY_Q4_0 }, { "q4_1", GGML_FTYPE_MOSTLY_Q4_1 },
    { "q5_0", GGML_FTYPE_MOSTLY_Q5_0 },     { "q5_1", GGML_FTYPE_MOSTLY_Q5_1 }, { "q8_0", GGML_FTYPE_MOSTLY_Q8_0 },
    { "q2_k", GGML_FTYPE_MOSTLY_Q2_K },     { "q3_k", GGML_FTYPE_MOSTLY_Q3_K }, { "q4_k", GGML_FTYPE_MOSTLY_Q4_K },
    { "q5_k", GGML_FTYPE_MOSTLY_Q5_K },     { "q6_k", GGML_FTYPE_MOSTLY_Q6_K }, { "iq4_nl", GGML_FTYPE_MOSTLY_IQ4_NL },
    { "iq4_xs", GGML_FTYPE_MOSTLY_IQ4_XS },
};

// When set, LLM decoder weight matrices (prefix "l.") are kept at F16 instead of
// being quantized. Small decoders (e.g. GOT-OCR2's 0.5B Qwen2) are catastrophically
// sensitive to q8_0/k-quant weights — llm_layer_0 cos drops to ~0.936 (vs 0.9999 at
// F16) and the OCR output degenerates. Enable with --decoder-f16. See issue #25.
// general.file_type label. Default: the historical internal ggml_ftype value, so
// default output stays byte-identical to existing hash-pinned files (MI-GAN512 /
// Moebius Q4_K, ...). The standardized GGUF/llama.cpp labels (Q4_K 12->14, Q5_K
// 13->16, Q6_K 14->18, IQ4_NL 19->25, IQ4_XS 22->30; F16/Q8_0 unchanged) are an
// opt-in: --standard-file-type or CRISPEMBED_QUANTIZE_STANDARD_FTYPE=1.
static bool g_standard_file_type_header = false;
static bool g_legacy_file_type_header = false; // Explicit legacy request (the default).
static std::map<std::string, std::string> g_metadata_strings;
static bool g_decoder_f16 = false;
static bool g_decoder_attn_q8 = false;
static bool g_ppocrv6_q8_head = false;
static bool g_lighton_q4km_style = false;
// Opt-in row-parallel quantization thread count (--threads N / -j N or
// CRISPEMBED_QUANTIZE_THREADS=N|auto). Default 1 keeps existing pipelines unchanged;
// N > 1 partitions rows across threads and produces byte-identical output.
static int g_n_threads = 1;

static int parse_quantize_threads(const char * spec, bool allow_off_spellings) {
    if (!spec || !*spec) return -1;
    if (allow_off_spellings && core_env::spells_off(spec)) return 1;
    if (std::strcmp(spec, "auto") == 0 || std::strcmp(spec, "AUTO") == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        return (int)std::max(1u, std::min(hw == 0 ? 1u : hw, 256u));
    }
    char * end = nullptr;
    const long val = std::strtol(spec, &end, 10);
    if (!end || *end != '\0') return -1;
    if (val == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        return (int)std::max(1u, std::min(hw == 0 ? 1u : hw, 256u));
    }
    if (val < 1 || val > 256) return -1;
    return (int)val;
}

static void f16_to_f32_parallel(const ggml_fp16_t * src, float * dst, int64_t n) {
    const int n_threads = std::max(1, g_n_threads);
    if (n_threads <= 1 || n < 262144) {
        for (int64_t j = 0; j < n; j++) dst[j] = ggml_fp16_to_fp32(src[j]);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int64_t j0 = (n * t) / n_threads;
        const int64_t j1 = (n * (t + 1)) / n_threads;
        workers.emplace_back([src, dst, j0, j1]() {
            for (int64_t j = j0; j < j1; ++j) dst[j] = ggml_fp16_to_fp32(src[j]);
        });
    }
    for (auto & w : workers) w.join();
}

static size_t quantize_chunk_parallel(enum ggml_type type, const float * src, void * dst, int64_t nrows,
                                      int64_t n_per_row, const float * imatrix) {
    if (nrows <= 0 || n_per_row <= 0) return 0;
    const int n_threads = std::max(1, g_n_threads);
    const int64_t blck = ggml_blck_size(type);
    if (n_threads <= 1 || nrows < (int64_t)n_threads * 2 || nrows * n_per_row < 65536 ||
        (blck > 1 && (n_per_row % blck) != 0)) {
        return ggml_quantize_chunk(type, src, dst, 0, nrows, n_per_row, imatrix);
    }
    // Initialize any type-specific lookup tables once on the main thread before spawning workers.
    ggml_quantize_init(type);
    std::vector<std::thread> workers;
    std::vector<size_t> written((size_t)n_threads, 0);
    workers.reserve((size_t)n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int64_t r0 = (nrows * t) / n_threads;
        const int64_t r1 = (nrows * (t + 1)) / n_threads;
        workers.emplace_back([type, src, dst, n_per_row, imatrix, &written, t, r0, r1]() {
            if (r1 > r0) {
                written[(size_t)t] = ggml_quantize_chunk(type, src, dst, r0 * n_per_row, r1 - r0, n_per_row, imatrix);
            }
        });
    }
    for (auto & w : workers) w.join();
    size_t total = 0;
    for (size_t s : written) total += s;
    return total;
}

struct TensorTypeOverride {
    std::string pattern;
    ggml_type type;
};
static std::vector<TensorTypeOverride> g_tensor_types;

static bool byt5_decoder_ffn(const std::string & name) {
    if (name.rfind("dec.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == 4 || dot == std::string::npos ||
        !std::all_of(name.begin() + 4, name.begin() + dot, [](char c) { return c >= '0' && c <= '9'; })) return false;
    const auto role = name.compare(dot, std::string::npos, ".mlp.dense.wi_0.weight") == 0 ||
                      name.compare(dot, std::string::npos, ".mlp.dense.wi_1.weight") == 0 ||
                      name.compare(dot, std::string::npos, ".mlp.dense.wo.weight") == 0;
    return role;
}

// Named qwen2vl_ocr Q4_K-class policies (docs/qwen2vl-q4k-recipes.md), opt-in with
// CRISPEMBED_QUANTIZE_QWEN2VL_POLICY=<name> and the base type q8_0. The rules are
// placed before any --tensor-type rule (so explicit rules still win) and equal the
// measured recipes "r9" (TeleOCR) and "r2" (MinerU) in tools/qwen2vl_quant_recipes.json
// (tests/test_qwen2vl_quant_policy.py keeps the two in step).
struct Qwen2vlPolicy {
    const char * name;
    const char * model; // "teleocr" (general.architecture) or "mineru" (qwen2vl.model_family)
    std::vector<std::pair<const char *, ggml_type>> rules;
};
static const std::vector<Qwen2vlPolicy> & qwen2vl_policies() {
    static const std::vector<Qwen2vlPolicy> policies = {
        { "teleocr_q4k_v1",
          "teleocr",
          { { "v.*", GGML_TYPE_F16 },
            { "v.blk.*.attn_*", GGML_TYPE_Q6_K },
            { "v.blk.*.ffn_gate.weight", GGML_TYPE_Q4_K },
            { "v.blk.*.ffn_up.weight", GGML_TYPE_Q4_K },
            { "l.embed_tokens.weight", GGML_TYPE_Q4_K },
            { "l.blk.*.attn_q.weight", GGML_TYPE_Q4_K },
            { "l.blk.*.attn_k.weight", GGML_TYPE_Q4_K } } },
        { "mineru_q4k_v1",
          "mineru",
          { { "v.*", GGML_TYPE_Q4_K },
            { "l.blk.*.*", GGML_TYPE_IQ4_NL },
            { "l.blk.*.ffn_down.weight", GGML_TYPE_Q4_K },
            { "l.embed_tokens.weight", GGML_TYPE_IQ4_NL } } },
    };
    return policies;
}
static const Qwen2vlPolicy * g_qwen2vl_policy = nullptr;

// Named InternVL2-1B policies (docs/internvl2-quantized.md), opt-in with
// CRISPEMBED_QUANTIZE_INTERNVL2_POLICY=<name>, a general.architecture
// "internvl2" source and the policy's base type. Rules go before any
// --tensor-type override and equal tools/internvl2_quant_recipes.json
// (tests/test_internvl2_quant_policy.py):
//   internvl2_q8_lmhead_v1  Q8_0 decoder; vision/projector F16 and F16 lm_head.
//                         Recommended strict Q8 policy: F16 lm_head removes the
//                         simple_form greedy near-tie on CPU/CUDA/Vulkan.
//   internvl2_q8_v1       earlier Q8_0 decoder with Q8_0 LM head; vision/projector
//                         F16 (kept for comparison; strict full flips token 34)
//   internvl2_compact_v1  Q4_K requested base; 896-wide decoder rows make
//                         Q4_K unusable, so the measured compact mix keeps
//                         vision/projector F16, Q8_0 attention/embeddings/head,
//                         Q6_K ffn_down and Q8_0 ffn_gate/up.
struct Internvl2Policy {
    const char * name;
    ggml_ftype base;
    std::vector<std::pair<const char *, ggml_type>> rules;
};
static const std::vector<Internvl2Policy> & internvl2_policies() {
    static const std::vector<Internvl2Policy> policies = {
        { "internvl2_q8_lmhead_v1",
          GGML_FTYPE_MOSTLY_Q8_0,
          { { "v.*", GGML_TYPE_F16 }, { "l.lm_head.weight", GGML_TYPE_F16 } } },
        { "internvl2_q8_v1", GGML_FTYPE_MOSTLY_Q8_0, { { "v.*", GGML_TYPE_F16 } } },
        { "internvl2_compact_v1",
          GGML_FTYPE_MOSTLY_Q4_K,
          { { "v.*", GGML_TYPE_F16 },
            { "l.embed_tokens.weight", GGML_TYPE_Q8_0 },
            { "l.lm_head.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.attn_q.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.attn_k.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.attn_v.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.attn_o.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.ffn_down.weight", GGML_TYPE_Q6_K },
            { "l.blk.*.ffn_gate.weight", GGML_TYPE_Q8_0 },
            { "l.blk.*.ffn_up.weight", GGML_TYPE_Q8_0 } } },
    };
    return policies;
}
static const Internvl2Policy * g_internvl2_policy = nullptr;

// Named MiniCPM-OCR-1.0 Q4_K-class policies (docs/minicpm-ocr-q4k.md), opt-in with
// CRISPEMBED_QUANTIZE_MINICPM_POLICY=<name>, the q8_0 base type and a minicpm_ocr
// source (the F16 GGUF, which keeps the 4-D patch embedding F16). Rules go before
// any --tensor-type rule and equal the measured recipes in
// tools/minicpm_quant_recipes.json (tests/test_minicpm_quant_policy.py):
//   minicpm_q4k_v1    = "mix2": decoder/merger/embedding Q4_K, vision FFN IQ4_NL,
//                       vision attention Q8_0, ViT merger 4-bit (970.8 MiB, cos 0.9671)
//   minicpm_q4k_min_v1 = "mix1": mix2 with vision attention IQ4_NL too
//                       (902.4 MiB, cos 0.9489; the smallest measured recipe above 0.94)
struct MinicpmPolicy {
    const char * name;
    std::vector<std::pair<const char *, ggml_type>> rules;
};
static const std::vector<MinicpmPolicy> & minicpm_policies() {
    static const std::vector<MinicpmPolicy> policies = {
        { "minicpm_q4k_v1",
          { { "l.layers.*", GGML_TYPE_Q4_K },
            { "m.*", GGML_TYPE_Q4_K },
            { "l.embed_tokens.weight", GGML_TYPE_Q4_K },
            { "v.blk.*.mlp.*", GGML_TYPE_IQ4_NL },
            { "v.vmerge.*", GGML_TYPE_IQ4_NL },
            { "v.vmerge.linear_1.weight", GGML_TYPE_Q4_K } } },
        { "minicpm_q4k_min_v1",
          { { "l.layers.*", GGML_TYPE_Q4_K },
            { "m.*", GGML_TYPE_Q4_K },
            { "l.embed_tokens.weight", GGML_TYPE_Q4_K },
            { "v.blk.*", GGML_TYPE_IQ4_NL },
            { "v.vmerge.*", GGML_TYPE_IQ4_NL },
            { "v.vmerge.linear_1.weight", GGML_TYPE_Q4_K } } },
    };
    return policies;
}
static const MinicpmPolicy * g_minicpm_policy = nullptr;

// Named Unlimited-OCR-2 quantizer policy (docs/unlimited-ocr2-q4k-recipes.md), opt-in
// with CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY=<name>, the published F16 source
// (general.architecture unlimited_ocr, unlimited_ocr.variant 2) and the policy's base
// type. Rules go before any --tensor-type rule, like the qwen2vl policies, and equal
// the measured recipe in tools/unlimited_ocr2_quant_recipes.json
// (tests/test_unlimited_ocr2_quant_policy.py keeps the two in step).
struct UnlimitedOcr2Policy {
    const char * name;
    ggml_ftype base;
    std::vector<std::pair<const char *, ggml_type>> rules;
};
static const std::vector<UnlimitedOcr2Policy> & unlimited_ocr2_policies() {
    static const std::vector<UnlimitedOcr2Policy> policies = {
        // = recipe "q4kne": the smallest measured recipe above the bar on CPU and CUDA.
        { "unlimited_ocr2_q4k_v1",
          GGML_FTYPE_MOSTLY_Q4_K,
          { { "c.pos_embed", GGML_TYPE_F16 },
            { "l.blk.*.ffn_down_exps.weight", GGML_TYPE_IQ4_NL },
            { "l.blk.0.ffn_down.weight", GGML_TYPE_IQ4_NL },
            { "l.embed_tokens.weight", GGML_TYPE_Q4_K } } },
        // = recipe "q4kns": shared experts Q8_0, more margin and box-stripped text equal to F16 on all cases.
        { "unlimited_ocr2_q4k_shared8_v1",
          GGML_FTYPE_MOSTLY_Q4_K,
          { { "c.pos_embed", GGML_TYPE_F16 },
            { "l.blk.*.ffn_down_exps.weight", GGML_TYPE_IQ4_NL },
            { "l.blk.0.ffn_down.weight", GGML_TYPE_IQ4_NL },
            { "l.blk.*.shared_exp.*", GGML_TYPE_Q8_0 } } },
        // = recipe "q8sh16_vall16": Q8_0 decoder/attention/head with shared experts and
        // all vision/projector matrices F16; clears the Q8_0 bar on CPU and CUDA T4 on
        // the current runtime with box-stripped text equal to F16 on all four cases.
        { "unlimited_ocr2_q8_shared16_vision16_v1",
          GGML_FTYPE_MOSTLY_Q8_0,
          { { "c.pos_embed", GGML_TYPE_F16 },
            { "l.blk.*.shared_exp.*", GGML_TYPE_F16 },
            { "v.*", GGML_TYPE_F16 },
            { "c.*", GGML_TYPE_F16 } } },
    };
    return policies;
}
static const UnlimitedOcr2Policy * g_unlimited_ocr2_policy = nullptr;
// Named Josev (josev2b_systemone packed GGUF) mixed Q4_K policies
// (docs/josev2b-q4k-sweep.md), opt-in with CRISPEMBED_QUANTIZE_JOSEV_POLICY=<name>
// and the base type q4_k. They equal the measured sweep recipes in
// tools/josev2b_q4k_recipes.json (tests/test_josev_quant_policy.py): every
// non-projection tensor (embedding, norms, head) stays F32, projections are
// Q8_0 unless lowered to Q4_K. The policy also selects the mixed-v2 packed
// profile and the standard file-type label the Josev runtime admits.
struct JosevPolicy {
    const char * name;
    const char * recipe; // tools/josev2b_q4k_recipes.json
    std::vector<std::pair<const char *, ggml_type>> rules;
};
static const std::vector<JosevPolicy> & josev_policies() {
    static const std::vector<JosevPolicy> policies = {
        { "josev_q4k_mlp_v1",
          "mlp-q4",
          { { "*", GGML_TYPE_F32 },
            { "l.layers.*.self_attn.?_proj.weight", GGML_TYPE_Q8_0 },
            { "l.layers.*.linear_attn.in_proj_qkv.weight", GGML_TYPE_Q8_0 },
            { "l.layers.*.linear_attn.in_proj_z.weight", GGML_TYPE_Q8_0 },
            { "l.layers.*.linear_attn.out_proj.weight", GGML_TYPE_Q8_0 },
            { "l.layers.*.mlp.gate_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.mlp.up_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.mlp.down_proj.weight", GGML_TYPE_Q4_K } } },
        { "josev_q4k_down8_v1",
          "all-q4-down-q8",
          { { "*", GGML_TYPE_F32 },
            { "l.layers.*.self_attn.?_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.linear_attn.in_proj_qkv.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.linear_attn.in_proj_z.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.linear_attn.out_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.mlp.gate_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.mlp.up_proj.weight", GGML_TYPE_Q4_K },
            { "l.layers.*.mlp.down_proj.weight", GGML_TYPE_Q8_0 } } },
    };
    return policies;
}
static const JosevPolicy * g_josev_policy = nullptr;

// Portable glob matching for GGUF tensor names (* and ?), including Windows.
static bool tensor_name_matches(const std::string & pattern, const std::string & name) {
    size_t p = 0, n = 0, star = std::string::npos, retry = 0;
    while (n < name.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || (pattern[p] != '*' && pattern[p] == name[n]))) {
            ++p;
            ++n;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            retry = n;
        } else if (star != std::string::npos) {
            p = star + 1;
            n = ++retry;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

// A literal F16 request may preserve a floating patch kernel's four axes.
// Wildcards and block-quant requests retain the existing protected-conv policy.
// This narrow exception does not alter norms/biases/LoRA/host-only kernels.
static bool exact_f16_patch_cast(const ggml_tensor * tensor, const std::string & name) {
    if (!tensor || tensor->type != GGML_TYPE_F32 || ggml_n_dims(tensor) != 4 ||
        name.find("patch_embed") == std::string::npos || name.size() < 7 ||
        name.compare(name.size() - 7, 7, ".weight") != 0)
        return false;
    for (const char * protected_name : { "norm", "bias", "lora.", "downsample", "downsampling", "dwconv", "enc.bb",
                                         "enc.proj", "enc.embed.patch", ".ds.conv", ".dw.", "positional", "merger" })
        if (name.find(protected_name) != std::string::npos) return false;
    bool selected = false;
    for (const auto & rule : g_tensor_types)
        if (tensor_name_matches(rule.pattern, name)) selected = rule.pattern == name && rule.type == GGML_TYPE_F16;
    return selected;
}

// Per-tensor importance vectors loaded from a CrispEmbed imatrix file
// (see src/imatrix.cpp). Keyed by weight name; value length == n_per_row.
// importance[c] = sum_of_squares[c] / count. Passed to ggml_quantize_chunk,
// which uses it to minimise activation-weighted error for k-quants / IQ-quants.
static std::map<std::string, std::vector<float>> g_imatrix;
static bool g_imatrix_requested = false;
static bool g_lighton_imatrix = false;

// BERT-family runtimes pre-merge the per-layer attn q/k/v weights into one F32
// tensor at load time, so the imatrix collector records that matmul's input
// statistics under the merged name — there is no per-weight entry for
// attn.{q,k,v}.weight. The name contract and the q/k/v -> merged alias live
// in src/core/imatrix_alias.h, shared with the runtime's naming site in
// src/crispembed.cpp and guarded by tests/test_imatrix_alias.cpp.
using core_imatrix::qkv_merged_alias;

// How to resolve importance for an attn q/k/v weight that has BOTH a direct
// entry and a merged-QKV alias entry (`CRISPEMBED_QUANT_IMATRIX_QKV`):
//
//   direct (default) — the shipped behaviour: a direct entry wins.
//   merged           — the alias wins; the direct entry is ignored.
//   sum              — element-wise sum of both vectors.
//
// It matters for DeBERTa-v2 (mxbai-rerank-*): disentangled attention applies
// L.q_w / L.k_w a SECOND time, to the relative-position embeddings, under the
// weights' own GGUF names. The collector therefore files a direct
// blk.N.attn_{q,k}.weight entry whose input statistics come from the shared
// rel-position tensor, not the token stream, and that entry shadows the
// correct merged-alias vector. See tests/results/mxbai-qk-imatrix/SUMMARY.md.
enum class qkv_imatrix_mode { direct, merged, sum };

static qkv_imatrix_mode g_qkv_mode = qkv_imatrix_mode::direct;

// TeleOCR's converter stores a precision recipe. Re-quantization must replace
// that recipe, since inheriting "f16" would mislabel a mixed Q4/Q8 output.
// Record requested policies rather than promising every tensor has one type:
// built-in guards, overrides and row-width fallbacks still apply. The final
// type census below describes the tensors actually written.
static std::string teleocr_quantization_recipe(ggml_type requested_type) {
    const auto boolean = [](bool value) { return value ? "true" : "false"; };
    const char * mode = g_qkv_mode == qkv_imatrix_mode::merged ? "merged"
                        : g_qkv_mode == qkv_imatrix_mode::sum  ? "sum"
                                                               : "direct";
    std::string result = "{\"schema_version\":1,\"tool\":\"crispembed-quantize\",\"requested_type\":\"";
    result += ggml_type_name(requested_type);
    result += "\",\"decoder_f16\":";
    result += boolean(g_decoder_f16);
    result += ",\"decoder_attn_q8\":";
    result += boolean(g_decoder_attn_q8);
    result += ",\"ppocrv6_q8_head\":";
    result += boolean(g_ppocrv6_q8_head);
    result += ",\"imatrix_requested\":";
    result += boolean(g_imatrix_requested);
    result += ",\"imatrix_vectors_loaded\":" + std::to_string(g_imatrix.size());
    result += ",\"imatrix_qkv_mode\":\"" + std::string(mode) + "\",\"tensor_overrides\":[";
    for (size_t i = 0; i < g_tensor_types.size(); ++i) {
        if (i) result += ',';
        result += "{\"pattern\":\"" + core_json::json_escape(g_tensor_types[i].pattern) + "\",\"type\":\"";
        result += ggml_type_name(g_tensor_types[i].type);
        result += "\"}";
    }
    result += "],\"override_order\":\"last_match_wins\",\"built_in_guards\":true}";
    return result;
}

static void init_qkv_imatrix_mode() {
    const char * e = std::getenv("CRISPEMBED_QUANT_IMATRIX_QKV");
    if (!e || !*e) return;
    if (strcmp(e, "merged") == 0) {
        g_qkv_mode = qkv_imatrix_mode::merged;
    } else if (strcmp(e, "sum") == 0) {
        g_qkv_mode = qkv_imatrix_mode::sum;
    } else if (strcmp(e, "direct") != 0) {
        fprintf(stderr, "imatrix: unknown CRISPEMBED_QUANT_IMATRIX_QKV='%s' (direct|merged|sum), using direct\n", e);
        return;
    }
    fprintf(stderr, "imatrix: attn q/k/v importance mode = %s\n", e);
}

static bool load_imatrix(const std::string & path) {
    struct ggml_context * ctx = nullptr;
    struct gguf_init_params p = { /*no_alloc*/ false, /*ctx*/ &ctx };
    struct gguf_context * g = gguf_init_from_file(path.c_str(), p);
    if (!g) {
        fprintf(stderr, "imatrix: failed to open '%s'\n", path.c_str());
        return false;
    }
    const auto adapted = gguf_find_key(g, "crispembed.imatrix.profile");
    if (adapted >= 0) {
        gguf_free(g);
        ggml_free(ctx);
        g_lighton_imatrix = lighton4b_imatrix::load(path, g_imatrix);
        if (!g_lighton_imatrix) fprintf(stderr, "adapted LightOn4B imatrix domain/coverage rejected\n");
        return g_lighton_imatrix;
    }
    const int64_t nt = gguf_get_n_tensors(g);
    int loaded = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char * name = gguf_get_tensor_name(g, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (!t || t->type != GGML_TYPE_F32) continue;
        const int64_t ne0 = t->ne[0];
        const float * d = (const float *)t->data;
        std::string ck = std::string("count.") + name;
        int64_t kid = gguf_find_key(g, ck.c_str());
        uint64_t count = (kid >= 0) ? gguf_get_val_u64(g, kid) : 0;
        if (count == 0) continue;
        std::vector<float> imp((size_t)ne0);
        const double inv = 1.0 / (double)count;
        for (int64_t c = 0; c < ne0; c++) imp[c] = (float)((double)d[c] * inv);
        g_imatrix[name] = std::move(imp);
        loaded++;
    }
    gguf_free(g);
    ggml_free(ctx);
    fprintf(stderr, "imatrix: loaded importance vectors for %d tensors from '%s'\n", loaded, path.c_str());
    return loaded > 0;
}

// MI-GAN (fixed256 inpainting) family policy "migan-pointwise-v1".
// Only the separable blocks' 1x1 pointwise kernels (*.conv2.weight, [1,1,IC,OC],
// ~97% of the parameters) change type; they are stored flattened as [IC,OC] so
// the block row runs along the contracted input channels. fromRGB/toRGB
// (first/last convs), every depthwise/up/down filter, biases, noise and
// insertion masks stay F32. Q4_K needs IC%256: IC=128 layers fall back to Q8_0.
// The container records the policy and the exact source F32 GGUF SHA, which
// src/migan.cpp requires (CRISPEMBED_MIGAN_QUANT=1) before loading.
static bool quantize_migan(const std::string & fname_inp, const std::string & fname_out, ggml_type qtype,
                           ggml_ftype ftype) {
    if (qtype != GGML_TYPE_F16 && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_Q4_K) {
        fprintf(stderr, "MI-GAN policy supports only f16, q8_0 and q4_k\n");
        return false;
    }
    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = { /*no_alloc*/ false, /*ctx*/ &meta_ctx };
    gguf_context * in = gguf_init_from_file(fname_inp.c_str(), params);
    if (!in || !meta_ctx) {
        fprintf(stderr, "Failed to load MI-GAN model from '%s'\n", fname_inp.c_str());
        return false;
    }
    if (gguf_get_val_u32(in, gguf_find_key(in, "general.file_type")) != 0) {
        fprintf(stderr, "MI-GAN quantization requires the F32 source container\n");
        gguf_free(in);
        ggml_free(meta_ctx);
        return false;
    }
    const std::string source_sha = core_sha256::file(fname_inp);
    const int n = gguf_get_n_tensors(in);
    size_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += ggml_nbytes(ggml_get_tensor(meta_ctx, gguf_get_tensor_name(in, i))) + 1024;
    ggml_context * out_ctx = ggml_init({ bytes + size_t(n + 8) * ggml_tensor_overhead(), nullptr, false });
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    gguf_set_val_u32(out, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(out, "general.file_type", qtype == GGML_TYPE_Q4_K ? 15u : (uint32_t)ftype);
    gguf_set_val_str(out, "migan.quantization.policy", "migan-pointwise-v1");
    gguf_set_val_str(out, "migan.quantization.source_gguf_sha256", source_sha.c_str());
    if (const char * keep = getenv("CRISPEMBED_QUANTIZE_MIGAN_Q8"))
        gguf_set_val_str(out, "migan.quantization.q8_0_prefixes", keep);
    std::map<std::string, int> counts;
    std::vector<float> dequant;
    for (int i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(in, i);
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        const std::string sname(name);
        const bool pointwise = sname.size() > 13 && sname.compare(sname.size() - 13, 13, ".conv2.weight") == 0 &&
                               src->type == GGML_TYPE_F32 && src->ne[0] == 1 && src->ne[1] == 1;
        ggml_type type = GGML_TYPE_F32;
        if (pointwise) {
            type = qtype;
            // Optional sensitive-layer exceptions for sub-Q8 targets:
            // CRISPEMBED_QUANTIZE_MIGAN_Q8=prefix[,prefix...] keeps matching
            // pointwise kernels at Q8_0 (recorded in the container metadata).
            if (const char * keep = getenv("CRISPEMBED_QUANTIZE_MIGAN_Q8")) {
                std::string list(keep);
                for (size_t at = 0; at <= list.size();) {
                    const size_t end = std::min(list.find(',', at), list.size());
                    const std::string prefix = list.substr(at, end - at);
                    if (!prefix.empty() && sname.rfind(prefix, 0) == 0 && ggml_blck_size(qtype) > 32)
                        type = GGML_TYPE_Q8_0;
                    at = end + 1;
                }
            }
            if (src->ne[2] % ggml_blck_size(type) != 0) type = GGML_TYPE_Q8_0;
            if (src->ne[2] % ggml_blck_size(type) != 0) type = GGML_TYPE_F16;
        }
        ggml_tensor * dst = nullptr;
        if (type == GGML_TYPE_F32) {
            dst = ggml_dup_tensor(out_ctx, src);
            memcpy(dst->data, src->data, ggml_nbytes(src));
        } else {
            const int64_t ic = src->ne[2], oc = src->ne[3];
            dst = ggml_new_tensor_2d(out_ctx, type, ic, oc);
            const float * values = (const float *)src->data; // OIHW 1x1: contiguous [OC][IC]
            if (type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(values, (ggml_fp16_t *)dst->data, ic * oc);
            } else {
                ggml_quantize_chunk(type, values, dst->data, 0, oc, ic, nullptr);
            }
        }
        ggml_set_name(dst, name);
        gguf_add_tensor(out, dst);
        counts[ggml_type_name(type)]++;
        printf("[%3d/%3d] %-48s %s -> %s\n", i + 1, n, name, ggml_type_name(src->type), ggml_type_name(type));
    }
    const bool ok = gguf_write_to_file(out, fname_out.c_str(), false);
    printf("MI-GAN policy migan-pointwise-v1 (source %s):", source_sha.c_str());
    for (const auto & c : counts) printf(" %s=%d", c.first.c_str(), c.second);
    printf("\n");
    gguf_free(out);
    ggml_free(out_ctx);
    gguf_free(in);
    ggml_free(meta_ctx);
    if (!ok) fprintf(stderr, "failed to write '%s'\n", fname_out.c_str());
    return ok;
}

// Natural-row storage record for the inpaint-v1 policy below: the stored type
// and row width (stored ne[0]) of a flattened 2D layout; rows 0 keeps the shape.
struct InpaintPlan {
    ggml_type type = GGML_TYPE_F32;
    int64_t rows = 0;
};

// K-quant fallback when a natural row is not 256-aligned.
static ggml_type kquant_fallback(ggml_type type) {
    switch (type) {
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
        return GGML_TYPE_Q4_0;
    case GGML_TYPE_Q5_K:
        return GGML_TYPE_Q5_0;
    case GGML_TYPE_Q6_K:
        return GGML_TYPE_Q8_0;
    default:
        return GGML_TYPE_Q8_0;
    }
}

// Issue-71 inpainting families (general.architecture "migan", "moebius",
// "pixelhacker", "sdxl_vae"), policy "inpaint-v1". Loader: src/inpaint_weights.cpp
// (CRISPEMBED_INPAINT_QUANT=1). Every tensor is either F32 in its original
// shape or a 2D natural-row matrix: [IC*KH*KW, OC] for a conv (a pure reshape
// of the contiguous OIHW bytes, one output channel per row, exactly the
// im2col/mul_mat layout) or [IN, OUT] for a linear. Natural rows let the
// gated CRISPEMBED_INPAINT_QUANT_MATMUL path consume the stored matrix
// directly; by default the loader dequantizes to F32 at load.
//   * F32-pinned: vectors (bias/norm/BN/scalars), depthwise and other
//     one-input-channel-per-group kernels (direct F32 consumers), fixed
//     buffers (MI-GAN noise/filter constants), embeddings and relative
//     position tables read as floats, and the first/last pixel/latent convs.
//   * Everything else: the requested type, falling back along the K-quant
//     chain (Q4_K->Q4_0, Q5_K->Q5_0, Q6_K->Q8_0) when the natural row is not
//     256-aligned, then to F16 when it is not 32-aligned.
// The family path runs before the generic name guards: those would, e.g.,
// copy PixelHacker's "downsamplers" 3x3 kernels after a header flatten.
static bool inpaint_family(const std::string & arch) {
    return arch == "migan" || arch == "moebius" || arch == "pixelhacker" || arch == "sdxl_vae";
}

static bool inpaint_pinned_f32(const std::string & arch, const std::string & name, const ggml_tensor * t) {
    const bool vector = t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
    const bool one_input_channel = ggml_n_dims(t) == 4 && t->ne[2] == 1;
    // Names of 64+ bytes are stored as "t.<sha256>" (inpaint_weight_names), so
    // Moebius' rel_pos_emb tables [N,M,dk,1] (ne[0]==1, ne[1]==dk) are pinned by
    // shape too: no convolution in these models has KW==1 with KH>1.
    const bool relative_table = ggml_n_dims(t) == 4 && t->ne[0] == 1 && t->ne[1] > 1;
    auto has = [&](const char * part) { return name.find(part) != std::string::npos; };
    if (vector || one_input_channel || relative_table || has("rel_pos_emb") || has("embedding_layer") ||
        has("noise_const") || has("filter_const") || has("noise_strength"))
        return true;
    if (arch == "migan") return has(".fromrgb.") || has(".torgb.");
    if (arch == "sdxl_vae")
        return has("encoder.conv_in.") || has("encoder.conv_out.") || has("decoder.conv_in.") ||
               has("decoder.conv_out.") || has("quant_conv.");
    return name.rfind("diff_model.conv_in.", 0) == 0 || name.rfind("diff_model.conv_out.", 0) == 0;
}

// Opt-in CRISPEMBED_QUANTIZE_INPAINT_MIX=1 ("q4_k-mix", default off): for a
// sub-Q8 Moebius request every attention-block tensor (original name contains
// ".attentions.") is stored at Q8_0, and an SDXL VAE request is promoted to
// Q8_0 as a whole (quantize_model). This is the built-in form of the recipe
// qualified in run 41328479130 (docs/inpainting-precision.md), which passed
// the 630 attention tensors as explicit --tensor-type overrides. Names of 64+
// bytes are stored as "t.<sha256[:56]>" (crispembed.tensor_name_encoding
// sha256-56-v1); in the Moebius denoiser every such name is an attention-block
// tensor (540 of the 630), so a hashed name is selected as well. --tensor-type
// overrides still apply afterwards.
static bool inpaint_mix_requested() {
    return core_env::on("CRISPEMBED_QUANTIZE_INPAINT_MIX");
}

static bool inpaint_sub_q8(ggml_type requested) {
    return requested != GGML_TYPE_F16 && requested != GGML_TYPE_Q8_0 && requested != GGML_TYPE_Q6_K;
}

static bool inpaint_mix_attention(const std::string & name, bool hashed_names) {
    return name.find(".attentions.") != std::string::npos || (hashed_names && name.rfind("t.", 0) == 0);
}

static InpaintPlan inpaint_tensor_plan(const std::string & arch, const std::string & name, const ggml_tensor * t,
                                       ggml_type requested, bool mix = false, bool hashed_names = false) {
    InpaintPlan plan;
    if (inpaint_pinned_f32(arch, name, t)) return plan;
    ggml_type type = requested;
    if (mix && arch == "moebius" && inpaint_sub_q8(requested) && inpaint_mix_attention(name, hashed_names))
        type = GGML_TYPE_Q8_0;
    // MI-GAN512 hosted sweep (run 41294631042): all-Q4_K fell to cosine 0.79
    // on the full-mask fixture; Q4_K encoder with Q8_0 synthesis kept every
    // fixture >= 0.977 vs the original (hi-res-Q8 0.845, low-res-Q8 0.923,
    // encoder-Q8 0.789). So sub-Q8 requests keep MI-GAN synthesis at Q8_0.
    const bool sub_q8 = inpaint_sub_q8(requested);
    if (arch == "migan" && sub_q8 && name.rfind("synthesis.", 0) == 0) type = GGML_TYPE_Q8_0;
    for (const auto & rule : g_tensor_types)
        if (tensor_name_matches(rule.pattern, name)) type = rule.type;
    if (type == GGML_TYPE_F32) return plan;
    const int64_t row = ggml_n_dims(t) == 4 ? t->ne[0] * t->ne[1] * t->ne[2] : t->ne[0];
    if (ggml_n_dims(t) > 4 || ggml_n_dims(t) == 3) return plan;
    if (row % ggml_blck_size(type) != 0) type = kquant_fallback(type);
    if (row % ggml_blck_size(type) != 0) type = GGML_TYPE_F16;
    plan.type = type;
    plan.rows = row;
    return plan;
}

static bool quantize_model(const std::string & fname_inp, const std::string & fname_out, ggml_ftype ftype) {
    ggml_type qtype = GGML_TYPE_F32;

    switch (ftype) {
    case GGML_FTYPE_MOSTLY_F16:
        qtype = GGML_TYPE_F16;
        break;
    case GGML_FTYPE_MOSTLY_Q4_0:
        qtype = GGML_TYPE_Q4_0;
        break;
    case GGML_FTYPE_MOSTLY_Q4_1:
        qtype = GGML_TYPE_Q4_1;
        break;
    case GGML_FTYPE_MOSTLY_Q5_0:
        qtype = GGML_TYPE_Q5_0;
        break;
    case GGML_FTYPE_MOSTLY_Q5_1:
        qtype = GGML_TYPE_Q5_1;
        break;
    case GGML_FTYPE_MOSTLY_Q8_0:
        qtype = GGML_TYPE_Q8_0;
        break;
    case GGML_FTYPE_MOSTLY_Q2_K:
        qtype = GGML_TYPE_Q2_K;
        break;
    case GGML_FTYPE_MOSTLY_Q3_K:
        qtype = GGML_TYPE_Q3_K;
        break;
    case GGML_FTYPE_MOSTLY_Q4_K:
        qtype = GGML_TYPE_Q4_K;
        break;
    case GGML_FTYPE_MOSTLY_Q5_K:
        qtype = GGML_TYPE_Q5_K;
        break;
    case GGML_FTYPE_MOSTLY_Q6_K:
        qtype = GGML_TYPE_Q6_K;
        break;
    case GGML_FTYPE_MOSTLY_IQ4_NL:
        qtype = GGML_TYPE_IQ4_NL;
        break;
    case GGML_FTYPE_MOSTLY_IQ4_XS:
        qtype = GGML_TYPE_IQ4_XS;
        break;
    default:
        fprintf(stderr, "unsupported quantization type %d\n", ftype);
        return false;
    }

    {
        // Family policies that need a whole-file layout of their own.
        gguf_init_params probe_params = { /*no_alloc*/ true, /*ctx*/ nullptr };
        gguf_context * probe = gguf_init_from_file(fname_inp.c_str(), probe_params);
        const int64_t arch = probe ? gguf_find_key(probe, "general.architecture") : -1;
        const std::string arch_name = arch >= 0 ? std::string(gguf_get_val_str(probe, arch)) : std::string();
        const int64_t size_key = probe ? gguf_find_key(probe, "migan.image_size") : -1;
        const uint32_t migan_size = size_key >= 0 ? gguf_get_val_u32(probe, size_key) : 0;
        if (probe) gguf_free(probe);
        // MI-GAN has two policies. migan-pointwise-v1 (CRISPEMBED_MIGAN_QUANT,
        // docs/migan-metal.md) stays the fixed256 default; fixed512 uses
        // inpaint-v1 (CRISPEMBED_INPAINT_QUANT, docs/inpainting-precision.md),
        // the policy its variants were qualified with.
        // CRISPEMBED_QUANTIZE_MIGAN_POLICY=migan-pointwise-v1|inpaint-v1 selects explicitly.
        if (arch_name == "migan") {
            const char * policy = getenv("CRISPEMBED_QUANTIZE_MIGAN_POLICY");
            const std::string chosen = policy && *policy   ? policy
                                       : migan_size == 512 ? "inpaint-v1"
                                                           : "migan-pointwise-v1";
            if (chosen != "inpaint-v1" && chosen != "migan-pointwise-v1") {
                fprintf(stderr, "CRISPEMBED_QUANTIZE_MIGAN_POLICY must be migan-pointwise-v1 or inpaint-v1\n");
                return false;
            }
            if (chosen == "migan-pointwise-v1") return quantize_migan(fname_inp, fname_out, qtype, ftype);
        }
        // The SDXL VAE half of the opt-in Moebius mix recipe is plain Q8_0.
        if (arch_name == "sdxl_vae" && inpaint_mix_requested() && inpaint_sub_q8(qtype)) {
            fprintf(stderr, "inpaint-v1 mix (CRISPEMBED_QUANTIZE_INPAINT_MIX): SDXL VAE quantized as q8_0\n");
            return quantize_model(fname_inp, fname_out, GGML_FTYPE_MOSTLY_Q8_0);
        }
    }

    printf("Loading model from '%s'\n", fname_inp.c_str());

    // Load with no_alloc=true so we can read tensor data from file directly
    struct ggml_context * ctx_in_ggml = nullptr;
    struct gguf_init_params params = { /*no_alloc*/ true, /*ctx*/ &ctx_in_ggml };
    struct gguf_context * ctx_in = gguf_init_from_file(fname_inp.c_str(), params);
    if (!ctx_in || !ctx_in_ggml) {
        fprintf(stderr, "Failed to load model from '%s'\n", fname_inp.c_str());
        return false;
    }

    if (g_lighton_imatrix && !lighton4b_imatrix::target(ctx_in, ctx_in_ggml)) {
        fprintf(stderr, "adapted imatrix target tensor domain/coverage rejected\n");
        gguf_free(ctx_in);
        ggml_free(ctx_in_ggml);
        return false;
    }
    if (g_lighton_q4km_style &&
        (!g_lighton_imatrix || qtype != GGML_TYPE_Q4_K || !lighton4b_imatrix_q4km::manifest_valid() ||
         core_sha256::file(fname_inp) != lighton4b_imatrix_q4km::source_sha)) {
        fprintf(stderr, "closed LightOn4B Q4KM-style original source/profile rejected\n");
        gguf_free(ctx_in);
        ggml_free(ctx_in_ggml);
        return false;
    }

    // Build output GGUF with same metadata
    struct gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    if (g_lighton_imatrix) {
        gguf_set_val_str(ctx_out, "crispembed.quantization.imatrix_source_sha256", lighton4b_imatrix::source_sha);
        gguf_set_val_str(ctx_out, "crispembed.quantization.imatrix_profile", lighton4b_imatrix::profile);
        gguf_set_val_u32(ctx_out, "crispembed.quantization.imatrix_expected_entries", 248);
    }
    if (g_lighton_q4km_style) {
        gguf_set_val_str(ctx_out, "qwen35_ocr.mixed_quant_recipe", lighton4b_imatrix_q4km::recipe);
        gguf_set_val_str(ctx_out, "qwen35_ocr.q6_names_sha256", lighton4b_imatrix_q4km::names_sha);
        gguf_set_val_str(ctx_out, "qwen35_ocr.quant_source_f16_sha256", lighton4b_imatrix_q4km::source_sha);
        gguf_set_val_str(ctx_out, "qwen35_ocr.quant_coordinate_profile", "hf-grouped-v1");
        gguf_set_val_u32(ctx_out, "qwen35_ocr.q6_tensor_count", 33);
        // Reserve before writing offsets, then fill the actual value after quantization.
        gguf_set_val_u32(ctx_out, "crispembed.quantization.imatrix_applied_entries", 0);
    }

    gguf_set_val_u32(ctx_out, "general.quantization_version", GGML_QNT_VERSION);
    const bool standard_header = g_standard_file_type_header || core_env::on("CRISPEMBED_QUANTIZE_STANDARD_FTYPE");
    if (standard_header && g_legacy_file_type_header) {
        fprintf(stderr, "--legacy-file-type-header conflicts with the standard file-type opt-in\n");
        gguf_free(ctx_out);
        gguf_free(ctx_in);
        ggml_free(ctx_in_ggml);
        return false;
    }
    // This closed216-Q4/33-Q6 schedule uses the standard mixed type bucket.
    // Its custom recipe/coordinate tag remains mandatory; never an upstream-byte alias.
    const auto file_type = g_lighton_q4km_style ? uint32_t(15)
                           : standard_header    ? core_gguf_file_type::standard(ftype)
                                                : uint32_t(ftype);
    if (file_type == core_gguf_file_type::unknown) {
        fprintf(stderr, "no standard GGUF file type for this method\n");
        gguf_free(ctx_out);
        gguf_free(ctx_in);
        ggml_free(ctx_in_ggml);
        return false;
    }
    gguf_set_val_u32(ctx_out, "general.file_type", file_type);
    if (standard_header)
        fprintf(stderr, "GGUF general.file_type=%u (standard header, opt-in); tensor encoding unchanged\n", file_type);
    // Profile stamps may change string lengths. Apply before computing/writing
    // the output header, so GGUF recomputes offsets instead of patching bytes.
    for (const auto & item : g_metadata_strings) {
        const auto key = gguf_find_key(ctx_in, item.first.c_str());
        if (key < 0 || gguf_get_kv_type(ctx_in, key) != GGUF_TYPE_STRING) {
            fprintf(stderr, "--metadata-string requires an existing string key: %s\n", item.first.c_str());
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_str(ctx_out, item.first.c_str(), item.second.c_str());
    }

    const int n_tensors = gguf_get_n_tensors(ctx_in);
    if (g_josev_policy) {
        const int ak = gguf_find_key(ctx_in, "general.architecture");
        if (ak < 0 || std::string(gguf_get_val_str(ctx_in, ak)) != "josev2b_systemone" ||
            ftype != GGML_FTYPE_MOSTLY_Q4_K) {
            fprintf(stderr,
                    "CRISPEMBED_QUANTIZE_JOSEV_POLICY=%s needs a josev2b_systemone source and the q4_k base type\n",
                    g_josev_policy->name);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
    }
    if (g_qwen2vl_policy) {
        // Before the pattern check: a policy measured on one model never applies to another.
        const int ak = gguf_find_key(ctx_in, "general.architecture");
        const int fk = gguf_find_key(ctx_in, "qwen2vl.model_family");
        const bool teleocr = ak >= 0 && std::string(gguf_get_val_str(ctx_in, ak)) == "teleocr";
        const bool mineru = fk >= 0 && std::string(gguf_get_val_str(ctx_in, fk)) == "mineru2.5-pro-2604";
        const bool fits = std::string(g_qwen2vl_policy->model) == "teleocr" ? teleocr : mineru;
        if (!fits || ftype != GGML_FTYPE_MOSTLY_Q8_0) {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_QWEN2VL_POLICY=%s needs a %s source and the q8_0 base type\n",
                    g_qwen2vl_policy->name, g_qwen2vl_policy->model);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_str(ctx_out, "qwen2vl.quantization.policy", g_qwen2vl_policy->name);
    }
    if (g_internvl2_policy) {
        // A policy measured on InternVL2-1B never applies to another model or base type.
        const int ak = gguf_find_key(ctx_in, "general.architecture");
        if (ak < 0 || std::string(gguf_get_val_str(ctx_in, ak)) != "internvl2" || ftype != g_internvl2_policy->base) {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_INTERNVL2_POLICY=%s needs an internvl2 source and the %s base type\n",
                    g_internvl2_policy->name, g_internvl2_policy->base == GGML_FTYPE_MOSTLY_Q8_0 ? "q8_0" : "q4_k");
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_str(ctx_out, "internvl2.quantization.policy", g_internvl2_policy->name);
    }
    if (g_minicpm_policy) {
        // A policy measured on MiniCPM-OCR-1.0 never applies to another model or base type.
        const int ak = gguf_find_key(ctx_in, "general.architecture");
        if (ak < 0 || std::string(gguf_get_val_str(ctx_in, ak)) != "minicpm_ocr" || ftype != GGML_FTYPE_MOSTLY_Q8_0) {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_MINICPM_POLICY=%s needs a minicpm_ocr source and the q8_0 base type\n",
                    g_minicpm_policy->name);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_str(ctx_out, "minicpm_ocr.quantization.policy", g_minicpm_policy->name);
    }
    if (g_unlimited_ocr2_policy) {
        const int ak = gguf_find_key(ctx_in, "general.architecture");
        const int vk = gguf_find_key(ctx_in, "unlimited_ocr.variant");
        const bool fits = ak >= 0 && std::string(gguf_get_val_str(ctx_in, ak)) == "unlimited_ocr" && vk >= 0 &&
                          gguf_get_kv_type(ctx_in, vk) == GGUF_TYPE_UINT32 && gguf_get_val_u32(ctx_in, vk) == 2;
        if (!fits || ftype != g_unlimited_ocr2_policy->base) {
            fprintf(stderr,
                    "CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY=%s needs an Unlimited-OCR-2 source and its base type\n",
                    g_unlimited_ocr2_policy->name);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_str(ctx_out, "unlimited_ocr.quantization.policy", g_unlimited_ocr2_policy->name);
    }
    // Reject misspelled patterns before opening/truncating the output file.
    for (const auto & rule : g_tensor_types) {
        bool found = false;
        for (int i = 0; i < n_tensors; ++i) {
            if (tensor_name_matches(rule.pattern, gguf_get_tensor_name(ctx_in, i))) found = true;
        }
        if (!found) {
            fprintf(stderr, "Tensor override matches no tensor: %s\n", rule.pattern.c_str());
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
    }
    const int arch_key = gguf_find_key(ctx_in, "general.architecture");
    const bool is_gemma_decision = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "gemma_decision";
    const bool is_byt5 = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "byt5";
    const bool is_ppocrv6 = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "ppocrv6";
    const bool is_tesseract_lstm = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "tesseract_lstm";
    const bool is_muharaf = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "muharaf";
    const bool is_internvl2 = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "internvl2";
    const bool is_teleocr = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "teleocr";
    const bool is_oxr = arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, arch_key)) == "oxr";
    // OXR large-tensor policy (opt-in, default unchanged): CRISPEMBED_QUANTIZE_OXR_LARGE
    //   q8_0  embed_tokens, lm_head, vte and the 65532x4608 visual head -> Q8_0
    //   mix   visual head -> Q4_K, the other three -> Q8_0
    // (after fusor-rs/oxr-wasm, MIT: its default bundle keeps the visual head
    // 4-bit and every other large matrix 7-bit). The loader accepts these
    // tensors quantized only when this key is present.
    std::string oxr_large;
    if (is_oxr) {
        if (const char * v = getenv("CRISPEMBED_QUANTIZE_OXR_LARGE")) oxr_large = v;
        if (!oxr_large.empty() && oxr_large != "q8_0" && oxr_large != "mix") {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_OXR_LARGE must be q8_0 or mix\n");
            gguf_free(ctx_out);
            return false;
        }
        if (!oxr_large.empty()) gguf_set_val_str(ctx_out, "oxr.quantize.large", oxr_large.c_str());
    }
    std::set<std::string> dfine_convs; // flattened D-FINE conv kernels (pre-scan)
    const int layout_arch_key = gguf_find_key(ctx_in, "layout.arch");
    const bool is_dfine_layout =
        layout_arch_key >= 0 && std::string(gguf_get_val_str(ctx_in, layout_arch_key)) == "dfine";
    const std::string inpaint_arch = arch_key >= 0 ? std::string(gguf_get_val_str(ctx_in, arch_key)) : std::string();
    const bool is_inpaint = inpaint_family(inpaint_arch);
    std::map<std::string, InpaintPlan> inpaint_plans;
    if (is_inpaint) {
        if (qtype == GGML_TYPE_F32) {
            fprintf(stderr, "inpaint-v1: requested type must be F16 or a quantized type\n");
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        const bool mix = inpaint_mix_requested() && inpaint_sub_q8(qtype);
        if (mix && inpaint_arch != "moebius") {
            fprintf(stderr,
                    "CRISPEMBED_QUANTIZE_INPAINT_MIX: only the Moebius denoiser and the SDXL VAE have a "
                    "qualified mix recipe (got %s)\n",
                    inpaint_arch.c_str());
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_in_ggml);
            return false;
        }
        const int encoding_key = gguf_find_key(ctx_in, "crispembed.tensor_name_encoding");
        const bool hashed_names = encoding_key >= 0 && gguf_get_kv_type(ctx_in, encoding_key) == GGUF_TYPE_STRING &&
                                  std::string(gguf_get_val_str(ctx_in, encoding_key)) == "sha256-56-v1";
        int mix_selected = 0;
        for (int i = 0; i < n_tensors; i++) {
            const char * name = gguf_get_tensor_name(ctx_in, i);
            const ggml_tensor * t = ggml_get_tensor(ctx_in_ggml, name);
            if (t->type != GGML_TYPE_F32) {
                fprintf(stderr, "inpaint-v1: quantize from the F32 conversion (tensor %s is %s)\n", name,
                        ggml_type_name(t->type));
                gguf_free(ctx_out);
                gguf_free(ctx_in);
                ggml_free(ctx_in_ggml);
                return false;
            }
            inpaint_plans[name] = inpaint_tensor_plan(inpaint_arch, name, t, qtype, mix, hashed_names);
            if (mix && inpaint_mix_attention(name, hashed_names)) ++mix_selected;
        }
        if (mix)
            fprintf(stderr, "inpaint-v1 mix (CRISPEMBED_QUANTIZE_INPAINT_MIX): %d attention-block tensors at q8_0\n",
                    mix_selected);
        gguf_set_val_str(ctx_out, "inpaint.quantization.policy", "inpaint-v1");
        gguf_set_val_str(ctx_out, "inpaint.quantization.requested_type", ggml_type_name(qtype));
        fprintf(stderr,
                "%s inpaint-v1 policy: vectors, depthwise/one-channel kernels, buffers, embeddings and "
                "first/last convs F32; other kernels natural-row [IC*KH*KW,OC] / [IN,OUT] storage\n",
                inpaint_arch.c_str());
    }
    const int family_key = gguf_find_key(ctx_in, "qwen2vl.model_family");
    const bool is_mineru25 =
        family_key >= 0 && std::string(gguf_get_val_str(ctx_in, family_key)) == "mineru2.5-pro-2604";
    if (is_teleocr) {
        // ggml_ftype and the GGUF general.file_type enumeration differ for
        // K/IQ quants (see ggml/docs/gguf.md). This tool uses one requested
        // matrix type, so select the corresponding uniform/S GGUF variant;
        // explicit exceptions are retained in the recipe and exact census.
        uint32_t container_type = (uint32_t)ftype;
        switch (qtype) {
        case GGML_TYPE_Q4_K:
            container_type = 14;
            break;
        case GGML_TYPE_Q5_K:
            container_type = 16;
            break;
        case GGML_TYPE_Q6_K:
            container_type = 18;
            break;
        case GGML_TYPE_IQ4_NL:
            container_type = 25;
            break;
        case GGML_TYPE_IQ4_XS:
            container_type = 30;
            break;
        default:
            break; // F16, legacy quants, Q2_K and Q3_K already agree.
        }
        gguf_set_val_u32(ctx_out, "general.file_type", container_type);
        const std::string recipe = teleocr_quantization_recipe(qtype);
        gguf_set_val_str(ctx_out, "teleocr.precision_recipe", recipe.c_str());
        gguf_set_val_u32(ctx_out, "teleocr.quantization.tensor_count", (uint32_t)n_tensors);
        gguf_set_val_u32(ctx_out, "teleocr.quantization.converted_tensor_count", 0);
        gguf_set_val_u32(ctx_out, "teleocr.quantization.copied_tensor_count", 0);
        gguf_set_val_u32(ctx_out, "teleocr.quantization.imatrix_applied_count", 0);
        // Fixed-size fields are reserved before writing the metadata
        // placeholder, then populated from final tensor types. Array index is
        // the ggml_type enum value, not a preferred/advertised precision.
        const std::vector<uint32_t> counts(GGML_TYPE_COUNT, 0);
        gguf_set_arr_data(ctx_out, "teleocr.quantization.tensor_type_counts", GGUF_TYPE_UINT32, counts.data(),
                          counts.size());
    }
    const bool ppocr_q8_late = is_ppocrv6 && ftype == GGML_FTYPE_MOSTLY_Q8_0 && g_ppocrv6_q8_head;
    // Sub-Q8 on an InternVL2-family decoder is checkpoint-dependent: WARN, do
    // not refuse. Measured on h2ovl-mississippi-2b (2560d, 32H/8KV, head_dim 80)
    // against a Python-blueprint reference, 7 real stages, same binary:
    //
    //   precision              llm_layer_0   llm_layer_2   verdict
    //   f16                    0.999972      0.999972      transcribes
    //   q8_0                   0.998033      0.995498      transcribes
    //   q4_k (attn held Q8_0)  0.922039      0.543576      still wrong
    //   q4_k                   0.594995     -0.268615      anti-correlated
    //   q6_k                   -- fails to load at all --
    //
    // Not a shape problem: every ne[0] involved (2560, 6912) is 256-divisible,
    // so Q4_K applies cleanly and still wrecks that decoder.
    //
    // But it does NOT generalise, and an earlier version of this guard that
    // refused for the whole arch was wrong: internvl2-1b ships q4_k in the
    // registry and OCRs correctly, and h2ovl-800m is recorded verified at q4_k.
    // One measured checkpoint does not license blocking two working ones, so
    // this warns and points at the gate that actually decides — the decoded
    // output. Attention is still held at Q8_0 below, which recovers about half
    // and costs little.
    if (is_internvl2 && ftype != GGML_FTYPE_MOSTLY_Q8_0 && ftype != GGML_FTYPE_MOSTLY_F16 &&
        ftype != GGML_FTYPE_ALL_F32) {
        fprintf(stderr, "Warning: internvl2 below Q8_0 is checkpoint-dependent. h2ovl-mississippi-2b's\n"
                        "         decoder diverges badly here (llm_layer_0 cos 0.594995, anti-correlated\n"
                        "         by layer 2) while internvl2-1b and h2ovl-800m are fine. Verify the\n"
                        "         DECODED OUTPUT before shipping this file.\n");
    }

    if (is_ppocrv6) {
        fprintf(stderr, "PP-OCRv6 precision policy: biases/SE/depthwise/early-head tensors stay F16/F32; CTC logits "
                        "head is Q8_0 minimum\n");
    }

    // CNN/face model detection: scan tensor names for known prefixes
    {
        bool is_cnn_model = false;
        for (int i = 0; i < n_tensors; i++) {
            const char * name = gguf_get_tensor_name(ctx_in, i);
            std::string sn(name);
            if (sn.rfind("cnn.", 0) == 0 || sn.rfind("scrfd.", 0) == 0 || sn.rfind("arcface.", 0) == 0 ||
                sn.rfind("sface.", 0) == 0) {
                is_cnn_model = true;
                break;
            }
        }
        if (is_cnn_model) {
            fprintf(stderr, "Warning: CNN/face model detected — conv2d tensors will be kept at original precision\n");
        }
    }

    // Pre-scan: flatten 4D conv weights to 2D [OC, IC*KH*KW] in the tensor
    // metadata so the output header has correct shapes. The explicitly selected
    // floating patch exception keeps its original axes. Data is transposed
    // during the per-tensor write loop below.
    std::vector<bool> patch_f16(n_tensors, false);
    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx_in_ggml, name);
        patch_f16[i] = !is_inpaint && !is_ppocrv6 && !is_tesseract_lstm && exact_f16_patch_cast(t, name);
        // OXR's loader validates its 4D patch-embedding shape and reshapes it
        // itself, so its conv kernel keeps the source metadata.
        if (is_inpaint) {
            const InpaintPlan & plan = inpaint_plans.at(name);
            if (plan.rows > 0) {
                const int64_t count = ggml_nelements(t);
                t->ne[0] = plan.rows;
                t->ne[1] = count / plan.rows;
                t->ne[2] = 1;
                t->ne[3] = 1;
                t->nb[0] = sizeof(float);
                t->nb[1] = plan.rows * sizeof(float);
                t->nb[2] = t->nb[1] * t->ne[1];
                t->nb[3] = t->nb[2];
            }
        } else if (ggml_n_dims(t) == 4 && t->type == GGML_TYPE_F32 && !patch_f16[i] && !is_oxr && !is_muharaf) {
            // OXR D-FINE layout: record the original conv shape so the loader
            // can restore it after dequantizing (src/layout_detect.cpp).
            if (is_dfine_layout) {
                dfine_convs.insert(name);
                const int32_t shape4[4] = { (int32_t)t->ne[0], (int32_t)t->ne[1], (int32_t)t->ne[2],
                                            (int32_t)t->ne[3] };
                gguf_set_arr_data(ctx_out, (std::string("layout.qshape.") + name).c_str(), GGUF_TYPE_INT32, shape4, 4);
            }
            // Flatten [KW, KH, IC, OC] → [IC*KH*KW, OC]
            int64_t flat_cols = t->ne[0] * t->ne[1] * t->ne[2];
            int64_t OC = t->ne[3];
            t->ne[0] = flat_cols;
            t->ne[1] = OC;
            t->ne[2] = 1;
            t->ne[3] = 1;
            t->nb[0] = sizeof(float);
            t->nb[1] = flat_cols * sizeof(float);
            t->nb[2] = t->nb[1] * OC;
            t->nb[3] = t->nb[2];
        }
        gguf_add_tensor(ctx_out, t);
    }

    // Write output file
    printf("Writing quantized model to '%s'\n", fname_out.c_str());
    FILE * fout = fopen(fname_out.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "Failed to open '%s' for writing\n", fname_out.c_str());
        gguf_free(ctx_in);
        gguf_free(ctx_out);
        ggml_free(ctx_in_ggml);
        return false;
    }

    // Write metadata placeholder (will be overwritten at the end)
    const size_t meta_size = gguf_get_meta_size(ctx_out);
    std::vector<uint8_t> meta_data(meta_size, 0);
    fwrite(meta_data.data(), 1, meta_size, fout);

    // Open input file for data reading
    FILE * fin = fopen(fname_inp.c_str(), "rb");
    const size_t data_offset_in = gguf_get_data_offset(ctx_in);

    std::vector<float> f32_data;
    std::vector<uint8_t> q_data;

    int n_quantized = 0, n_kept = 0, n_imatrix = 0;
    size_t total_orig = 0, total_new = 0;

    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx_in_ggml, name);

        enum ggml_type type = t->type;
        size_t size = ggml_nbytes(t);
        size_t offset = data_offset_in + gguf_get_tensor_offset(ctx_in, i);

        printf("[%3d/%3d] %-45s - %6s, ", i + 1, n_tensors, name, ggml_type_name(type));

        if (is_inpaint) {
            // Self-contained inpaint-v1 write: F32 source verified above.
            const InpaintPlan & plan = inpaint_plans.at(name);
            const int64_t nelements = ggml_nelements(t);
            f32_data.resize(nelements);
#ifdef _WIN32
            _fseeki64(fin, (int64_t)offset, SEEK_SET);
#else
            fseeko(fin, (off_t)offset, SEEK_SET);
#endif
            if (fread(f32_data.data(), sizeof(float), nelements, fin) != (size_t)nelements) {
                fprintf(stderr, "failed to read f32 data\n");
                fclose(fin);
                fclose(fout);
                return false;
            }
            size_t written = size;
            if (plan.type == GGML_TYPE_F32) {
                fwrite(f32_data.data(), sizeof(float), nelements, fout);
                n_kept++;
                printf("(inpaint-v1 F32) copy %.1f MB\n", size / 1048576.0);
            } else {
                q_data.resize(ggml_row_size(plan.type, plan.rows) * (nelements / plan.rows));
                written = quantize_chunk_parallel(plan.type, f32_data.data(), q_data.data(), nelements / plan.rows,
                                                  plan.rows, nullptr);
                fwrite(q_data.data(), 1, written, fout);
                gguf_set_tensor_type(ctx_out, name, plan.type);
                n_quantized++;
                printf("(inpaint-v1 %s rows=%lld) %.1f MB -> %.1f MB\n", ggml_type_name(plan.type),
                       (long long)plan.rows, size / 1048576.0, written / 1048576.0);
            }
            const size_t pad = GGML_PAD(written, GGUF_DEFAULT_ALIGNMENT) - written;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);
            total_orig += size;
            total_new += written;
            continue;
        }

        // Decide whether to quantize this tensor:
        // - Must be F32 or F16 source
        // - Must be 2D (weight matrices)
        // - Must contain "weight" or ".w" in name
        // - Must NOT contain "norm" in name
        // - Token/position/type embeddings: only Q8_0/F16, skip aggressive quants
        std::string sname(name);

        if (patch_f16[i]) {
            // The pre-scan deliberately retained all four original axes.
            // Cast only this explicit safe patch request; stream fixed chunks
            // rather than materializing a whole convolution weight twice.
#ifdef _WIN32
            _fseeki64(fin, (int64_t)offset, SEEK_SET);
#else
            fseeko(fin, (off_t)offset, SEEK_SET);
#endif
            std::array<float, 16384> input;
            std::array<ggml_fp16_t, 16384> output;
            const size_t elements = size_t(ggml_nelements(t));
            size_t remaining = elements;
            while (remaining) {
                const size_t count = remaining < input.size() ? remaining : input.size();
                if (fread(input.data(), sizeof(float), count, fin) != count) {
                    fprintf(stderr, "failed to read explicit F16 patch tensor\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                for (size_t j = 0; j < count; ++j) {
                    output[j] = ggml_fp32_to_fp16(input[j]);
                    if (!std::isfinite(input[j]) || !std::isfinite(ggml_fp16_to_fp32(output[j]))) {
                        fprintf(stderr, "explicit F16 patch tensor is nonfinite or overflows F16\n");
                        fclose(fin);
                        fclose(fout);
                        return false;
                    }
                }
                if (fwrite(output.data(), sizeof(ggml_fp16_t), count, fout) != count) {
                    fprintf(stderr, "failed to write explicit F16 patch tensor\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                remaining -= count;
            }
            const size_t bytes = elements * sizeof(ggml_fp16_t);
            gguf_set_tensor_type(ctx_out, name, GGML_TYPE_F16);
            for (size_t j = bytes; j < GGML_PAD(bytes, GGUF_DEFAULT_ALIGNMENT); ++j) fputc(0, fout);
            total_orig += size;
            total_new += bytes;
            ++n_kept;
            printf("explicit F16 patch cast, original 4D axes retained\n");
            continue;
        }

        // Guard 1: default patch policy copies as-is (conv2d kernels); the
        // exact-name floating 4D exception has already returned above.
        // patch_embed, downsample, merger — used in host-side computation,
        // must stay F32 (ggml_backend_tensor_get reads as float).
        // SMT ConvNext: dwconv/downsampling are conv2d kernels; smt.positional_1d
        // is a baked sinusoidal PE consumed by ggml_add. All must stay F32
        // (quantizing a conv kernel or an add-operand PE breaks the graph).
        // TrOMR: the ResNetV2 backbone (enc.bb.*, incl. stem.conv/conv1/2/3) and the
        // HybridEmbed projector (enc.proj) are conv2d kernels flattened to 2D above;
        // quantizing them makes the in-engine reshape-to-4D produce an ne[0] that is
        // not a multiple of the block size → ggml_dup abort. Keep them as-is.
        // Transcoda ConvNeXt-V2 conv2d kernels (short-named by the converter): the
        // stem patch conv (enc.embed.patch), the downsample convs (enc.st*.ds.conv)
        // and the depthwise convs (enc.st*.l*.dw) are reshaped to 4D in-engine, so
        // quantizing them yields an ne[0] not %32 → ggml_dup/cast abort. The
        // pointwise convs (pw1/pw2) are matmuls in-engine and quantize fine.
        const bool ppocr_keep =
            is_ppocrv6 &&
            // PP-OCRv6 is a compact CNN/CTC graph: quantization error compounds
            // through every block and changes greedy CTC ties. Keep both the
            // detector and recognizer paths in F16; the policy-q4 container then
            // quantizes only non-critical metadata/auxiliary tensors and remains
            // a quality-preserving deployment variant.
            (!ppocr_q8_late || (sname.find("rec.head.encoder.") == std::string::npos &&
                                sname.find("rec.head.head.") == std::string::npos)) &&
            (sname.rfind("det.", 0) == 0 || sname.rfind("rec.", 0) == 0 || sname.find(".bias") != std::string::npos ||
             sname.find("normalization") != std::string::npos ||
             sname.find("squeeze_excitation") != std::string::npos ||
             sname.find("token_squeeze") != std::string::npos || sname.find("token_conv") != std::string::npos ||
             sname.find(".se1.") != std::string::npos || sname.find(".se2.") != std::string::npos ||
             sname.find(".dw.") != std::string::npos || sname.find("det.bb.stem") != std::string::npos ||
             sname.find("det.neck.") != std::string::npos ||
             (sname.find("head.") != std::string::npos && sname.find("head.fc2.weight") == std::string::npos));
        // Tesseract's output projection is the CTC decision boundary. Keeping
        // it at F32 avoids changing near-tied character logits even when the
        // recurrent matrices are quantized. The output bias is already kept
        // by the generic bias rule below.
        // Tesseract's native int-mode uses the separately preserved source
        // int8 matrices. Keep every float matrix lossless in the container so
        // the F32 path and the bias/activation reference do not acquire a
        // second, unrelated ggml quantization error.
        const bool tesseract_keep =
            is_tesseract_lstm && (sname == "output.weight" || sname.find(".weight") != std::string::npos);
        if (ppocr_keep || tesseract_keep || (is_muharaf && ggml_n_dims(t) == 4) ||
            sname.find("patch_embed") != std::string::npos || sname.find("downsample") != std::string::npos ||
            sname.find("downsampling") != std::string::npos || sname.find("dwconv") != std::string::npos ||
            sname.find("enc.bb") != std::string::npos || sname.find("enc.proj") != std::string::npos ||
            sname.find("enc.embed.patch") != std::string::npos || sname.find(".ds.conv") != std::string::npos ||
            sname.find(".dw.") != std::string::npos || sname.find("positional") != std::string::npos ||
            sname.find("merger") != std::string::npos) {
            size_t off = data_offset_in + gguf_get_tensor_offset(ctx_in, i);
#ifdef _WIN32
            _fseeki64(fin, (int64_t)off, SEEK_SET);
#else
            fseeko(fin, (off_t)off, SEEK_SET);
#endif
            // TrOMR (`enc.bb.*`) backbone conv *weights* are cast to F16 in-engine
            // (tromr_ocr.cpp prep_conv) regardless of storage precision, so an F16
            // GGUF is LOSSLESS to the computation and ~halves the kept-conv bytes.
            // Gated on the TrOMR-only `enc.bb` prefix, so no other model is affected.
            bool conv_to_f16 = (type == GGML_TYPE_F32) && sname.find("enc.bb") != std::string::npos &&
                               sname.find("conv") != std::string::npos && sname.find(".weight") != std::string::npos;
            if (conv_to_f16) {
                const int64_t n = ggml_nelements(t);
                std::vector<float> f32buf(n);
                if (fread(f32buf.data(), sizeof(float), n, fin) != (size_t)n) {
                    fprintf(stderr, "failed to read conv tensor for F16 conversion\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                std::vector<ggml_fp16_t> f16buf(n);
                for (int64_t j = 0; j < n; j++) f16buf[j] = ggml_fp32_to_fp16(f32buf[j]);
                const size_t sz16 = (size_t)n * sizeof(ggml_fp16_t);
                fwrite(f16buf.data(), 1, sz16, fout);
                gguf_set_tensor_type(ctx_out, name, GGML_TYPE_F16);
                size_t pad16 = GGML_PAD(sz16, GGUF_DEFAULT_ALIGNMENT) - sz16;
                for (size_t j = 0; j < pad16; j++) fputc(0, fout);
                printf("note: %s — F16 (backbone conv, engine casts to F16)\n", name);
                total_orig += ggml_nbytes(t);
                total_new += sz16;
                n_kept++;
                continue;
            }
            printf("note: %s — copying as-is (host-side computation)\n", name);
            size_t sz = ggml_nbytes(t);
            std::vector<uint8_t> raw(sz);
            if (fread(raw.data(), 1, sz, fin) != sz) {
                fprintf(stderr, "failed to read raw data for patch_embed tensor\n");
                fclose(fin);
                fclose(fout);
                return false;
            }
            fwrite(raw.data(), 1, sz, fout);
            size_t pad = GGML_PAD(sz, GGUF_DEFAULT_ALIGNMENT) - sz;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);
            total_orig += sz;
            total_new += sz;
            n_kept++;
            continue;
        }

        // Guard 2: LoRA adapter tensors — keep at source precision (F16/F32)
        // LoRA A/B matrices are low-rank (rank=32 typical) and quantizing
        // them destroys the decomposition quality. They're small anyway.
        if (sname.find("lora.") != std::string::npos) {
            printf("note: LoRA tensor — keeping as %s\n", ggml_type_name(type));
            size_t sz = ggml_nbytes(t);
            size_t off = data_offset_in + gguf_get_tensor_offset(ctx_in, i);
#ifdef _WIN32
            _fseeki64(fin, (int64_t)off, SEEK_SET);
#else
            fseeko(fin, (off_t)off, SEEK_SET);
#endif
            std::vector<uint8_t> raw(sz);
            if (fread(raw.data(), 1, sz, fin) != sz) {
                fprintf(stderr, "failed to read LoRA tensor data\n");
                fclose(fin);
                fclose(fout);
                return false;
            }
            fwrite(raw.data(), 1, sz, fout);
            size_t pad = GGML_PAD(sz, GGUF_DEFAULT_ALIGNMENT) - sz;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);
            total_orig += sz;
            total_new += sz;
            n_kept++;
            continue;
        }

        // Guard 3: 5D+ tensors — copy as-is (no known use case)
        // 4D tensors were pre-flattened to 2D above, so ggml_n_dims <= 3 here.
        // 3D tensors (MoE expert weights) are quantized via the standard path.
        if (ggml_n_dims(t) >= 5) {
            int ndims = ggml_n_dims(t);
            printf("note: skipping %d-D tensor — copying as-is\n", ndims);
            size_t sz = ggml_nbytes(t);
            size_t off = data_offset_in + gguf_get_tensor_offset(ctx_in, i);
#ifdef _WIN32
            _fseeki64(fin, (int64_t)off, SEEK_SET);
#else
            fseeko(fin, (off_t)off, SEEK_SET);
#endif
            std::vector<uint8_t> raw(sz);
            if (fread(raw.data(), 1, sz, fin) != sz) {
                fprintf(stderr, "failed to read raw data for %d-D tensor\n", ndims);
                fclose(fin);
                fclose(fout);
                return false;
            }
            fwrite(raw.data(), 1, sz, fout);
            size_t pad = GGML_PAD(sz, GGUF_DEFAULT_ALIGNMENT) - sz;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);
            total_orig += sz;
            total_new += sz;
            n_kept++;
            continue;
        }

        bool is_embd = sname.find("embd") != std::string::npos || sname.find("embed") != std::string::npos ||
                       sname.find("token_types") != std::string::npos;
        // Skip tiny embedding tables (token_types has only 2 rows)
        // — quantizing these breaks Ollama's binary ops (f32 + q8_0)
        bool is_tiny_embd = (t->ne[1] <= 4) && (sname.find("token_types") != std::string::npos ||
                                                sname.find("type_embd") != std::string::npos);
        // Position/class embeddings, LayerScale, and NAFNet beta/gamma
        // used in ggml_add/ggml_mul — must stay F32 (binary ops don't
        // support F32 + Q8_0/F16 operands, and these are tiny scale factors)
        bool is_add_operand = sname.find("position_embedding") != std::string::npos ||
                              sname.find("class_embedding") != std::string::npos ||
                              sname.find(".ls1") != std::string::npos || sname.find(".ls2") != std::string::npos ||
                              sname.find(".beta") != std::string::npos || sname.find(".gamma") != std::string::npos;
        if (is_add_operand) {
            is_tiny_embd = true; // force copy-as-is
        }
        if (is_gemma_decision &&
            (sname.rfind("head.", 0) == 0 || sname == "temperatures" || sname == "enc.embedding_projection.weight")) {
            is_tiny_embd = true;
        }
        // SentenceTransformer Dense / Matryoshka projection heads (dense.0/dense.1):
        // the decoder_embed loader reads these as F32, so quantizing them makes the
        // output GGUF fail to load ("tensor read out of bounds"). Keep at original
        // precision. Verified on embeddinggemma-300m: only dense.* differed from the
        // working reference q8_0 (F32 there, Q8_0 here → unloadable), and re-quantizing
        // with this guard loads + embeds cleanly.
        // ByT5's named decoder FFN weights feed ggml_mul_mat; they are not
        // SentenceTransformer projection heads read as raw F32 arrays.
        if ((sname.rfind("dense.", 0) == 0 || sname.find(".dense.") != std::string::npos) &&
            !(is_byt5 && byt5_decoder_ffn(sname))) {
            is_tiny_embd = true; // force copy-as-is (keep F32)
        }
        if (is_byt5 && (sname == "enc.0.attention.rel_bias.weight" || sname == "dec.0.sattn.rel_bias.weight")) {
            is_tiny_embd = true;
        }
        // Audio mel filterbank / window: host-read constants for the log-mel front
        // end, NOT graph matmul weights. Quantizing them injects error into every
        // spectrogram (and a raw host read used to crash — now dequant-safe). Tiny
        // (~100 KB), so keep F32.
        if (sname.find("mel_filters") != std::string::npos || sname.find("mel_window") != std::string::npos) {
            is_tiny_embd = true; // force copy-as-is (keep F32)
        }
        // Source may be F32/F16 OR already quantized (we dequantize it to F32
        // first — see the read block below). Re-quantizing from q8_0 lets us skip
        // the huge f32 base for large models: q8_0 is ~lossless (cos ~0.9998) so
        // q8→f32→q4 ≈ f32→q4, and the q8_0 is a fraction of the f32 download.
        bool src_ok = (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || ggml_is_quantized(type));
        bool quantize =
            (ggml_is_quantized(qtype) || qtype == GGML_TYPE_F16) && src_ok && (ggml_n_dims(t) >= 2) && !is_tiny_embd;
        // OXR: only the attention/MLP matrices may change type; the loader
        // (src/oxr_ocr.cpp validate_tensors) requires every other tensor
        // (embeddings, lm_head, visual vocabulary/head, patch/position tables)
        // to stay F32.
        if (is_oxr && quantize) {
            const bool vision_matrix =
                sname.rfind("vit.encoder.layers.", 0) == 0 &&
                (sname.find(".self_attn.") != std::string::npos || sname.find(".mlp.fc") != std::string::npos);
            const bool llm_matrix =
                sname.rfind("llm.model.layers.", 0) == 0 && (sname.find("_proj.weight") != std::string::npos);
            const bool large = sname == "llm.model.embed_tokens.weight" || sname == "llm.lm_head.weight" ||
                               sname == "vte.weight" || sname == "visual_tokenizer.head.0.weight";
            if (!vision_matrix && !llm_matrix && !(large && !oxr_large.empty())) quantize = false;
        }
        const int64_t ncols = t->ne[0];
        ggml_type qtype_used = qtype;

        // Embedding tables: use Q8_0 for aggressive quants to preserve quality
        // while still compressing (embedding tables are huge, ~50% of model)
        if (quantize && is_embd && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16) {
            qtype_used = GGML_TYPE_Q8_0;
        }

        // Vision encoder weights: keep at Q8_0 minimum for OCR quality. The
        // vision encoder directly determines text recognition accuracy, so
        // aggressive quantization (Q4_K, Q3_K, Q2_K) degrades it. Covers
        // "v.*" (SAM ViT / merger), "qe.*" (the DeepSeek-OCR Qwen2 vision
        // encoder), and "vis.*" (granite_vision SigLIP, smoldocling) — the
        // latter does NOT start with "v." so it was being aggressively
        // quantized. Worse, SigLIP's D=1152 is not 256-divisible, so a Q4_K
        // target fell back to Q4_0 (legacy 4-bit) on the vision weights; Q8_0
        // has block size 32 (1152 % 32 == 0) so it applies cleanly here.
        // Also keep the multimodal projector ("proj.*") at Q8_0: it is a tiny
        // 2-layer bridge from vision features into the LLM embedding space, and
        // quantizing it to Q4_K measurably hurt parity (HF-blueprint projector
        // cos 0.929 at Q4_K vs ~0.95 at Q8_0) for negligible size.
        bool is_vision_weight = sname.rfind("v.", 0) == 0 || sname.rfind("c.", 0) == 0 || sname.rfind("qe.", 0) == 0 ||
                                sname.rfind("vis.", 0) == 0 || sname.rfind("proj.", 0) == 0 ||
                                (is_oxr && sname.rfind("vit.", 0) == 0);
        if (quantize && is_vision_weight && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16 &&
            qtype != GGML_TYPE_Q6_K && qtype != GGML_TYPE_Q5_K) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(vision→Q8_0) ");
        }

        // InternVL2/H2OVL decoder attention: Q4_K destroys it. Measured on
        // h2ovl-mississippi-2b (2560d, 32H/8KV, head_dim 80) against a
        // Python-blueprint reference, same binary, same 7 real stages:
        //
        //   stage         f16        q8_0       q4_k
        //   llm_layer_0   0.999972   0.998033   0.594995
        //   llm_layer_2   0.999972   0.995498  -0.268615   <- anti-correlated
        //
        // That is not quantization drift, and it is not a shape problem: every
        // ne[0] here (2560, 6912) is 256-divisible, so Q4_K applies cleanly and
        // still wrecks the decoder. The error is already 14x larger than Q8_0 at
        // layer 0 (max_abs 0.0559 vs 0.0041) and compounds to 0.95 by layer 3.
        // Attention is the sensitive part -- it is what mixes the spliced image
        // tokens into the text stream -- so hold q/k/v/o at Q8_0 and let the FFN
        // take the requested type.
        bool is_internvl2_attn =
            is_internvl2 && sname.rfind("l.blk.", 0) == 0 &&
            (sname.find(".attn_q.") != std::string::npos || sname.find(".attn_k.") != std::string::npos ||
             sname.find(".attn_v.") != std::string::npos || sname.find(".attn_o.") != std::string::npos);
        if (quantize && is_internvl2_attn && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16 &&
            qtype != GGML_TYPE_Q6_K && qtype != GGML_TYPE_Q5_K) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(internvl2-attn→Q8_0) ");
        }

        // InternVL2/H2OVL vision tower: keep F16, do not drop it to Q8_0.
        // Bisected the whole encoder against the blueprint reference (the
        // reference carried vis_layer_0..23 and vis_pixel_unshuffle all along;
        // nothing read them until now). At f16 every stage passes -- vis_layer_*
        // 1.000000..0.999902, vis_pixel_unshuffle 0.999691, vis_proj_output
        // 0.999974 -- so the port is exact and there is no code defect. With the
        // tower at Q8_0 the same stages decay monotonically to 0.90 by layer 11
        // and 0.64 by layer 12, because 24 residual blocks compound the
        // per-weight error. The projector then reads 0.998630 on Metal and
        // 0.912992 on CPU.
        //
        // The generic is_vision_weight rule below already refuses to go below
        // Q8_0; for this arch Q8_0 is itself the ceiling on vision parity, and
        // the tower is small next to the decoder, so buy the accuracy.
        // Scoped to the Q8_0 target on purpose. Q8_0 is the quality tier, where
        // +285 MB on a 2.2 GB file buys full vision parity. Q4_K is the size
        // tier: applying this there took internvl2-1b -- the edge/WASM model --
        // from 758 MB to 1135 MB, so the "quantize" step INFLATED it 1.5x,
        // defeating the only reason that artifact exists. Same shape of mistake
        // as the sub-Q8 refusal: a rule measured on one model, applied across a
        // family whose members have different goals.
        bool is_internvl2_vision = is_internvl2 && ftype == GGML_FTYPE_MOSTLY_Q8_0 &&
                                   (sname.rfind("v.", 0) == 0 || sname.rfind("proj.", 0) == 0);
        if (const char * off = getenv("CRISPEMBED_QUANTIZE_NO_VISION_F16")) {
            if (atoi(off)) is_internvl2_vision = false;
        }
        if (quantize && is_internvl2_vision && qtype != GGML_TYPE_F16 && qtype != GGML_TYPE_F32) {
            qtype_used = GGML_TYPE_F16;
            printf("(internvl2-vision→F16) ");
        }

        // MinerU2.5-Pro vision tower (v.*, incl. merger): same policy, same scope.
        // At Q8_0 the CPU stage diff spikes rather than decaying smoothly (formula
        // case worst-row cosine 0.93 at vis_layer_18, 0.49 at vis_layer_30, 0.99
        // again at 31; merger 0.95). A same-weight probe localised it: Q8_0 weights
        // with float32 activations stay >= 0.999 against the original model, so
        // the loss comes from the quantized-activation matmul meeting the vision
        // tower's outlier channels, not from the stored weights. F16 vision stays
        // >= 0.99999999 at every stage. Q8_0 target only; the Q4 size tier keeps
        // the generic Q8_0 floor. CRISPEMBED_QUANTIZE_NO_VISION_F16=1 opts out.
        bool is_mineru25_vision = is_mineru25 && ftype == GGML_FTYPE_MOSTLY_Q8_0 && sname.rfind("v.", 0) == 0;
        if (const char * off = getenv("CRISPEMBED_QUANTIZE_NO_VISION_F16")) {
            if (atoi(off)) is_mineru25_vision = false;
        }
        if (quantize && is_mineru25_vision && qtype != GGML_TYPE_F16 && qtype != GGML_TYPE_F32) {
            qtype_used = GGML_TYPE_F16;
            printf("(mineru25-vision→F16) ");
        }

        // OXR-1.0 SigLIP2 tower (vit.*): same policy. At Q8_0 (vision Q8_0) the
        // hosted five-case lane decoded 4/5 exactly but the German page diverged
        // at token 68 (41273999602), the MinerU-style CPU activation-quant spike.
        bool is_oxr_vision = is_oxr && ftype == GGML_FTYPE_MOSTLY_Q8_0 && sname.rfind("vit.", 0) == 0;
        if (const char * off = getenv("CRISPEMBED_QUANTIZE_NO_VISION_F16")) {
            if (atoi(off)) is_oxr_vision = false;
        }
        // Opt-in CRISPEMBED_QUANTIZE_OXR_VISION=f16: the SigLIP2 tower F16 for any
        // target type (e.g. Q4_K language layers over an F16 vision tower).
        if (is_oxr && sname.rfind("vit.", 0) == 0) {
            if (const char * v = getenv("CRISPEMBED_QUANTIZE_OXR_VISION")) {
                if (std::string(v) == "f16") is_oxr_vision = true;
            }
        }
        if (quantize && is_oxr_vision && qtype != GGML_TYPE_F16 && qtype != GGML_TYPE_F32) {
            qtype_used = GGML_TYPE_F16;
            printf("(oxr-vision→F16) ");
        }

        // MoE router / gating weights (DeepSeek-V2: "*.mlp_gate.weight", also
        // the generic "ffn_gate_inp"): these pick which experts run, so even
        // small quant error flips the top-k selection and corrupts the output.
        // Keep them at Q8_0 minimum (they are tiny: n_experts × hidden).
        bool is_moe_router =
            sname.find("mlp_gate.weight") != std::string::npos || sname.find("ffn_gate_inp") != std::string::npos;
        if (quantize && is_moe_router && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(moe-router→Q8_0) ");
        }

        // LM head / output projection: produces the token logits over a large
        // vocabulary, so Q4_K error here directly perturbs the softmax and flips
        // borderline greedy picks (measured: Unlimited-OCR decoder logits cos vs
        // HF was only 0.926 with a Q4_K lm_head, dropping from ~0.979 at the last
        // hidden state). Keep it at Q8_0 minimum — cheap relative to the experts
        // (~+90 MB on a 2 GB model). Matches "lm_head.weight" (this model) and
        // the generic llama.cpp "output.weight" (but NOT "output_norm.weight").
        // SMT OMR LM head is a squeezed 1×1 Conv1d named "decoder.out_layer.weight"
        // (not lm_head/output) — its logits drive a near-tie AR bekern decode that
        // Q4_K flips into repetition, so include it in the head guard.
        bool is_lm_head = sname.find("lm_head.weight") != std::string::npos || sname == "output.weight" ||
                          sname.find(".output.weight") != std::string::npos || sname == "decoder.out_layer.weight";
        if (quantize && is_lm_head && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16 && qtype != GGML_TYPE_Q6_K &&
            qtype != GGML_TYPE_Q5_K) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(lm-head→Q8_0) ");
        }

        // Decoder embedding attention A/B policy. Some bidirectional
        // retrieval encoders compound 4-bit attention error across layers;
        // keeping only q/k/v/o at Q8_0 is substantially cheaper than
        // --decoder-f16 and lets the per-stage diff decide if the extra bytes
        // are warranted for a checkpoint.
        const bool is_decoder_attn =
            sname.rfind("dec.", 0) == 0 &&
            (sname.find(".attn.q.weight") != std::string::npos || sname.find(".attn.k.weight") != std::string::npos ||
             sname.find(".attn.v.weight") != std::string::npos || sname.find(".attn.o.weight") != std::string::npos);
        if (quantize && g_decoder_attn_q8 && is_decoder_attn && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(decoder-attn→Q8_0) ");
        }

        // PP-OCRv6 CTC fc2 is the direct per-timestep logit projection.  It is
        // the OCR equivalent of an LM head: Q4_K error can flip adjacent
        // character ties and then CTC collapse turns that into visible text
        // errors.  Q8_0 is still a substantial reduction and is the minimum
        // precision accepted for the shipped aggressive quantizations.
        const bool is_ppocr_logits = is_ppocrv6 && sname.find("head.fc2.weight") != std::string::npos;
        if (quantize && is_ppocr_logits && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16 &&
            qtype != GGML_TYPE_Q6_K && qtype != GGML_TYPE_Q5_K) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(ppocrv6-ctc-head→Q8_0) ");
        }

        // SMT OMR ConvNext encoder (encoder.encoder.stages.*.pwconv{1,2}) is the
        // "reading" half — its output directly determines the transcription, and
        // Q4_K drops enc_output cos to ~0.95 and derails the decode. Keep the
        // encoder matmul weights at Q8_0 minimum (the ConvNext pointwise convs;
        // dwconv/downsample are already copied as-is by Guard 1 above).
        bool is_smt_encoder = sname.rfind("encoder.encoder.stages.", 0) == 0 &&
                              sname.find("pwconv") != std::string::npos && sname.find(".weight") != std::string::npos;
        if (quantize && is_smt_encoder && qtype != GGML_TYPE_Q8_0 && qtype != GGML_TYPE_F16 &&
            qtype != GGML_TYPE_Q6_K && qtype != GGML_TYPE_Q5_K) {
            qtype_used = GGML_TYPE_Q8_0;
            printf("(smt-enc→Q8_0) ");
        }

        // LLM decoder weights (prefix "l.": attn_*, ffn_*, embed_tokens): keep at
        // F16 when --decoder-f16 is set. This is OPTIONAL and not needed for
        // correctness — the 0.5B Qwen2 decoder quantizes cleanly to q8_0/q4_k
        // (llm_layer_0 cos ≥ 0.99996 vs f32, identical OCR). The earlier "cos
        // 0.936 → garbage" that motivated this flag was a per-row diff-harness
        // artifact, not real sensitivity (see #25). Flag kept for diagnostics.
        if (quantize && g_decoder_f16 && sname.rfind("l.", 0) == 0 && qtype_used != GGML_TYPE_F16 &&
            qtype_used != GGML_TYPE_F32) {
            qtype_used = GGML_TYPE_F16;
            printf("(decoder→F16) ");
        }

        // OXR large-tensor policy (see oxr_large above): applied before explicit
        // overrides, so no generic embedding/vision rule changes these four
        // tensors' types, but an explicit --tensor-type rule can still protect
        // e.g. llm.lm_head.weight at F16 in a mixed recipe.
        if (quantize && is_oxr && !oxr_large.empty() &&
            (sname == "llm.model.embed_tokens.weight" || sname == "llm.lm_head.weight" || sname == "vte.weight" ||
             sname == "visual_tokenizer.head.0.weight")) {
            qtype_used =
                oxr_large == "mix" && sname == "visual_tokenizer.head.0.weight" ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
            printf("(oxr-large→%s) ", ggml_type_name(qtype_used));
        }

        // Explicit precision overrides apply to eligible matrix weights after
        // automatic policies. Norm/bias/conv guards above remain in force.
        // With overlapping patterns the last matching rule wins.
        const bool is_shortconv_kernel =
            sname.find(".shortconv.conv.") != std::string::npos || sname.find(".conv.conv.") != std::string::npos;
        if (quantize && !is_shortconv_kernel) {
            for (const auto & rule : g_tensor_types) {
                if (tensor_name_matches(rule.pattern, sname)) qtype_used = rule.type;
            }
        }
        if (g_lighton_q4km_style) {
            qtype_used = lighton4b_imatrix_q4km::type(sname);
            quantize = qtype_used != GGML_TYPE_F32;
        }
        int64_t qk = ggml_blck_size(qtype_used);

        // Fallback chain for K-quants: if row width isn't 256-aligned,
        // fall back to a legacy quant with block size 32.
        if (quantize && ncols % qk != 0) {
            ggml_type fallback = GGML_TYPE_COUNT;
            switch (qtype_used) {
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                fallback = GGML_TYPE_Q4_0;
                break;
            case GGML_TYPE_Q5_K:
                fallback = GGML_TYPE_Q5_0;
                break;
            case GGML_TYPE_Q6_K:
                fallback = GGML_TYPE_Q8_0;
                break;
            // IQ4_XS uses 256-wide super-blocks; fall back to IQ4_NL (32-wide,
            // same 4-bit non-linear codebook) when the row isn't 256-aligned.
            case GGML_TYPE_IQ4_XS:
                fallback = GGML_TYPE_IQ4_NL;
                break;
            case GGML_TYPE_IQ4_NL:
                fallback = GGML_TYPE_Q4_0;
                break;
            default:
                break;
            }
            if (fallback != GGML_TYPE_COUNT && ncols % ggml_blck_size(fallback) == 0) {
                qtype_used = fallback;
                qk = ggml_blck_size(qtype_used);
                printf("(fallback %s) ", ggml_type_name(qtype_used));
            } else {
                printf("skip (ncols %lld not div by %lld)\n", (long long)ncols, (long long)qk);
                quantize = false;
            }
        }

        // OXR D-FINE conv policy (opt-in CRISPEMBED_QUANTIZE_DFINE_CONV):
        //   keep = conv kernels stay F32 (only linear layers quantized), f16 = F16.
        if (quantize && dfine_convs.count(sname)) {
            if (const char * v = getenv("CRISPEMBED_QUANTIZE_DFINE_CONV")) {
                if (std::string(v) == "keep")
                    quantize = false;
                else if (std::string(v) == "f16")
                    qtype_used = GGML_TYPE_F16;
            }
        }

        // Source already at the target type (e.g. a q8_0 embedding kept at q8_0):
        // copy the raw bytes as-is, no dequant/requant roundtrip.
        if (quantize && type == qtype_used) {
            quantize = false;
        }

#ifdef _WIN32
        _fseeki64(fin, (int64_t)offset, SEEK_SET);
#else
        fseeko(fin, (off_t)offset, SEEK_SET);
#endif

        if (g_lighton_imatrix && sname.rfind("v.", 0) == 0) quantize = false;
        if (g_lighton_imatrix && lighton4b_imatrix::expected().count(sname) && !quantize) {
            fprintf(stderr, "adapted imatrix target was skipped: %s\n", name);
            fclose(fin);
            fclose(fout);
            gguf_free(ctx_in);
            gguf_free(ctx_out);
            ggml_free(ctx_in_ggml);
            return false;
        }
        if (quantize) {
            printf("quantizing to %s... ", ggml_type_name(qtype_used));

            const int64_t nelements = ggml_nelements(t);
            f32_data.resize(nelements);

            if (type == GGML_TYPE_F32) {
                if (fread(f32_data.data(), sizeof(float), nelements, fin) != (size_t)nelements) {
                    fprintf(stderr, "failed to read f32 data\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
            } else if (type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> f16_data(nelements);
                if (fread(f16_data.data(), sizeof(ggml_fp16_t), nelements, fin) != (size_t)nelements) {
                    fprintf(stderr, "failed to read f16 data\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                f16_to_f32_parallel(f16_data.data(), f32_data.data(), nelements);
            } else {
                // Quantized source: read the raw quantized bytes and dequantize to
                // F32 via the type's traits, then re-quantize to the target below.
                const size_t src_bytes = ggml_nbytes(t);
                std::vector<uint8_t> qbuf(src_bytes);
                if (fread(qbuf.data(), 1, src_bytes, fin) != src_bytes) {
                    fprintf(stderr, "failed to read quantized source data\n");
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                const ggml_type_traits * tr = ggml_get_type_traits(type);
                if (!tr || !tr->to_float) {
                    fprintf(stderr, "no dequantizer for source type %s\n", ggml_type_name(type));
                    fclose(fin);
                    fclose(fout);
                    return false;
                }
                tr->to_float(qbuf.data(), f32_data.data(), nelements);
            }

            const size_t max_q_size = ggml_row_size(qtype_used, t->ne[0]) * (nelements / t->ne[0]);
            q_data.resize(max_q_size);

            // Importance matrix (if loaded and shape-matched): steers k-quant/IQ
            // precision toward the columns the calibration data actually exercised.
            const float * imatrix = nullptr;
            std::vector<float> imatrix_sum; // storage for the `sum` mode; must outlive the call below
            if (!g_imatrix.empty()) {
                auto it = g_imatrix.find(sname);
                // BERT-family attn q/k/v statistics live under the runtime's
                // merged-QKV name (same input width). Usually there is no
                // direct entry at all and the alias is the only source; when
                // both exist, g_qkv_mode decides.
                const std::string alias = qkv_merged_alias(sname);
                auto ait = alias.empty() ? g_imatrix.end() : g_imatrix.find(alias);
                const bool both = it != g_imatrix.end() && ait != g_imatrix.end();
                if (it == g_imatrix.end()) {
                    it = ait;
                } else if (both && g_qkv_mode == qkv_imatrix_mode::merged) {
                    it = ait;
                }
                if (it != g_imatrix.end()) {
                    if ((int64_t)it->second.size() == t->ne[0]) {
                        imatrix = it->second.data();
                        if (both && g_qkv_mode == qkv_imatrix_mode::sum && ait->second.size() == it->second.size()) {
                            // Both vectors are per-input-column mean squared
                            // activations over the same column axis, so an
                            // element-wise sum keeps every column exercised by
                            // either provenance visible to the quantizer.
                            imatrix_sum = it->second;
                            for (size_t c = 0; c < imatrix_sum.size(); c++) imatrix_sum[c] += ait->second[c];
                            imatrix = imatrix_sum.data();
                        }
                        n_imatrix++;
                        printf("(imatrix) ");
                    } else {
                        printf("(imatrix shape %zu!=%lld, skipped) ", it->second.size(), (long long)t->ne[0]);
                    }
                }
            }

            if (g_lighton_imatrix && lighton4b_imatrix::expected().count(sname) && !imatrix) {
                fprintf(stderr, "adapted imatrix vector was not applied: %s\n", name);
                fclose(fin);
                fclose(fout);
                gguf_free(ctx_in);
                gguf_free(ctx_out);
                ggml_free(ctx_in_ggml);
                return false;
            }
            size_t q_size = quantize_chunk_parallel(qtype_used, f32_data.data(), q_data.data(), nelements / t->ne[0],
                                                    t->ne[0], imatrix);

            fwrite(q_data.data(), 1, q_size, fout);
            gguf_set_tensor_type(ctx_out, name, qtype_used);

            // Alignment padding
            size_t pad = GGML_PAD(q_size, GGUF_DEFAULT_ALIGNMENT) - q_size;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);

            total_new += q_size;
            n_quantized++;
            printf("%.1f MB -> %.1f MB\n", size / 1048576.0, q_size / 1048576.0);
        } else {
            // Copy tensor as-is
            std::vector<uint8_t> raw_data(size);
            if (fread(raw_data.data(), 1, size, fin) != size) {
                fprintf(stderr, "failed to read raw data\n");
                fclose(fin);
                fclose(fout);
                return false;
            }
            fwrite(raw_data.data(), 1, size, fout);

            size_t pad = GGML_PAD(size, GGUF_DEFAULT_ALIGNMENT) - size;
            for (size_t j = 0; j < pad; j++) fputc(0, fout);

            total_new += size;
            n_kept++;
            printf("copy %.1f MB\n", size / 1048576.0);
        }
        total_orig += size;
    }

    if (is_teleocr) {
        std::vector<uint32_t> counts(GGML_TYPE_COUNT, 0);
        for (int i = 0; i < n_tensors; ++i) ++counts[(size_t)gguf_get_tensor_type(ctx_out, i)];
        gguf_set_val_u32(ctx_out, "teleocr.quantization.converted_tensor_count", (uint32_t)n_quantized);
        gguf_set_val_u32(ctx_out, "teleocr.quantization.copied_tensor_count", (uint32_t)n_kept);
        gguf_set_val_u32(ctx_out, "teleocr.quantization.imatrix_applied_count", (uint32_t)n_imatrix);
        gguf_set_arr_data(ctx_out, "teleocr.quantization.tensor_type_counts", GGUF_TYPE_UINT32, counts.data(),
                          counts.size());
    }

    if (g_lighton_imatrix && n_imatrix != 248) {
        fprintf(stderr, "adapted imatrix applied coverage differs from248\n");
        fclose(fin);
        fclose(fout);
        gguf_free(ctx_in);
        gguf_free(ctx_out);
        ggml_free(ctx_in_ggml);
        return false;
    }
    if (g_lighton_q4km_style) {
        int counts[3] = { 0, 0, 0 };
        bool exact = n_tensors == 723;
        for (int i = 0; i < n_tensors; ++i) {
            const auto actual = gguf_get_tensor_type(ctx_out, i);
            exact = exact && actual == lighton4b_imatrix_q4km::type(gguf_get_tensor_name(ctx_out, i));
            if (actual == GGML_TYPE_F32)
                ++counts[0];
            else if (actual == GGML_TYPE_Q4_K)
                ++counts[1];
            else if (actual == GGML_TYPE_Q6_K)
                ++counts[2];
        }
        if (!exact || counts[0] != 474 || counts[1] != 216 || counts[2] != 33) {
            fprintf(stderr, "closed LightOn4B Q4KM-style named type schedule rejected\n");
            fclose(fin);
            fclose(fout);
            gguf_free(ctx_in);
            gguf_free(ctx_out);
            ggml_free(ctx_in_ggml);
            return false;
        }
        gguf_set_val_u32(ctx_out, "crispembed.quantization.imatrix_applied_entries", uint32_t(n_imatrix));
    }
    // Rewrite metadata header now that tensor types/offsets are final
    rewind(fout);
    gguf_get_meta_data(ctx_out, meta_data.data());
    fwrite(meta_data.data(), 1, meta_size, fout);

    fclose(fin);
    fclose(fout);
    gguf_free(ctx_in);
    gguf_free(ctx_out);
    ggml_free(ctx_in_ggml);

    printf("\n%d quantized, %d kept", n_quantized, n_kept);
    if (!g_imatrix.empty()) printf(", %d with imatrix", n_imatrix);
    printf("\n");
    printf("%.0f MB -> %.0f MB (%.1fx compression)\n", total_orig / 1048576.0, total_new / 1048576.0,
           (double)total_orig / (total_new > 0 ? (double)total_new : 1.0));

    return true;
}

int main(int argc, char ** argv) {
    // Header/statistics-only preflight: never enter any weight quantization path.
    if (argc == 4 && std::string(argv[1]) == "--check-lighton4b-imatrix") {
        std::map<std::string, std::vector<float>> means;
        if (!lighton4b_imatrix::load(argv[2], means)) return 1;
        ggml_context * ctx = nullptr;
        gguf_init_params p{ true, &ctx };
        auto * g = gguf_init_from_file(argv[3], p);
        const bool ok = lighton4b_imatrix::target(g, ctx);
        if (g) gguf_free(g);
        if (ctx) ggml_free(ctx);
        if (!ok) return 1;
        printf("%s\n", lighton4b_imatrix::audit(means).c_str());
        return 0;
    }

    // Collect positional args, allowing policy flags anywhere.
    std::vector<std::string> pos;
    std::string imatrix_path;
    bool threads_from_cli = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--legacy-file-type-header")
            g_legacy_file_type_header = true;
        else if (a == "--standard-file-type")
            g_standard_file_type_header = true;
        else if (a == "--decoder-f16")
            g_decoder_f16 = true;
        else if (a == "--decoder-attn-q8")
            g_decoder_attn_q8 = true;
        else if (a == "--ppocrv6-q8-head")
            g_ppocrv6_q8_head = true;
        else if (a == "--lighton4b-imatrix-q4km-style")
            g_lighton_q4km_style = true;
        else if (a == "--threads" || a == "-j") {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s requires a thread count (1..256, 0, or auto)\n", a.c_str());
                return 1;
            }
            const int parsed = parse_quantize_threads(argv[++i], false);
            if (parsed < 1) {
                fprintf(stderr, "Invalid thread count '%s' (expected 1..256, 0, or auto)\n", argv[i]);
                return 1;
            }
            g_n_threads = parsed;
            threads_from_cli = true;
        } else if (a == "--metadata-string") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--metadata-string requires KEY=VALUE\n");
                return 1;
            }
            const std::string spec = argv[++i];
            const auto equals = spec.find('=');
            if (equals == std::string::npos || equals == 0 || equals > 256 || equals + 1 == spec.size() ||
                spec.size() - equals - 1 > 4096 ||
                !g_metadata_strings.emplace(spec.substr(0, equals), spec.substr(equals + 1)).second) {
                fprintf(stderr, "Invalid or duplicate --metadata-string KEY=VALUE\n");
                return 1;
            }
        } else if (a == "--tensor-type") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--tensor-type requires GLOB=TYPE\n");
                return 1;
            }
            const std::string spec = argv[++i];
            const size_t equals = spec.rfind('=');
            const std::map<std::string, ggml_type> types = { { "f32", GGML_TYPE_F32 },
                                                             { "f16", GGML_TYPE_F16 },
                                                             { "q8_0", GGML_TYPE_Q8_0 },
                                                             { "q6_k", GGML_TYPE_Q6_K },
                                                             { "q5_k", GGML_TYPE_Q5_K },
                                                             // 4/5-bit targets for mixed recipes that start
                                                             // from a Q8_0 or F16 base (docs/qwen2vl-q4k-recipes.md).
                                                             // K-quants keep the 256-column fallback chain below.
                                                             { "q4_k", GGML_TYPE_Q4_K },
                                                             { "q5_0", GGML_TYPE_Q5_0 },
                                                             { "q4_0", GGML_TYPE_Q4_0 },
                                                             { "iq4_nl", GGML_TYPE_IQ4_NL } };
            const auto type = types.find(equals == std::string::npos ? "" : spec.substr(equals + 1));
            if (equals == std::string::npos || equals == 0 || type == types.end()) {
                fprintf(stderr, "Invalid tensor override '%s': use GLOB=f32|f16|q8_0|q6_k|q5_k|q5_0|q4_k|q4_0|iq4_nl\n",
                        spec.c_str());
                return 1;
            }
            g_tensor_types.push_back({ spec.substr(0, equals), type->second });
        } else if (a == "--imatrix") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--imatrix requires a file path\n");
                return 1;
            }
            imatrix_path = argv[++i];
            g_imatrix_requested = true;
        } else
            pos.push_back(a);
    }
    if (!threads_from_cli) {
        if (const char * env_t = getenv("CRISPEMBED_QUANTIZE_THREADS"); env_t && *env_t) {
            const int parsed = parse_quantize_threads(env_t, true);
            if (parsed < 1) {
                fprintf(stderr, "Invalid CRISPEMBED_QUANTIZE_THREADS '%s' (expected 1..256, 0/off, or auto)\n", env_t);
                return 1;
            }
            g_n_threads = parsed;
        }
    }
    if (pos.size() != 3) {
        fprintf(stderr,
                "usage: %s <input.gguf> <output.gguf> <type> [--threads N] [--decoder-f16] [--decoder-attn-q8] "
                "[--ppocrv6-q8-head] [--imatrix <file>] [--tensor-type GLOB=TYPE]... [--metadata-string KEY=VALUE]... "
                "[--standard-file-type | --legacy-file-type-header]\n\n",
                argv[0]);
        fprintf(stderr, "  --threads N, -j N     row-parallel quantization threads (1..256, 0 or auto; default 1;\n"
                        "                        also CRISPEMBED_QUANTIZE_THREADS); output is byte-identical\n");
        fprintf(stderr, "  --standard-file-type  write the standardized GGUF general.file_type label (opt-in;\n"
                        "                        also CRISPEMBED_QUANTIZE_STANDARD_FTYPE=1); tensor bytes unchanged\n");
        fprintf(stderr, "  --legacy-file-type-header  explicit internal-enum header (the default)\n");
        fprintf(stderr,
                "  --metadata-string KEY=VALUE  replace an existing string profile key; tensor policy unchanged\n"
                "  --lighton4b-imatrix-q4km-style  closed native-HF216Q4/33Q6 schedule; original source/adapted stats "
                "required\n");
        fprintf(stderr, "  --imatrix <f> use a CrispEmbed importance matrix (from a calibration run\n");
        fprintf(stderr, "                with CRISPEMBED_IMATRIX_OUT set) to improve k-quant/IQ accuracy\n");
        fprintf(stderr, "  --tensor-type GLOB=TYPE  override eligible matrix precision\n"
                        "                          (f32/f16/q8_0/q6_k/q5_k/q5_0/q4_k/q4_0/iq4_nl)\n");
        fprintf(stderr,
                "                          * and ? match tensor names; last match wins; norm/conv guards remain\n");
        fprintf(stderr, "                         exact-name =f16 on safe F32 4D patch weights preserves all axes\n");
        fprintf(stderr, "  --decoder-f16  keep LLM decoder weights (prefix 'l.') at F16\n");
        fprintf(stderr, "                 (optional; NOT required for correctness — small decoders\n");
        fprintf(stderr, "                  like GOT-OCR2's 0.5B quantize cleanly to q4_k/q8_0.\n");
        fprintf(stderr, "                  Retained for diagnostic/comparison use; see #25)\n\n");
        fprintf(stderr, "  --decoder-attn-q8  keep decoder-embedding q/k/v/o weights at Q8_0\n");
        fprintf(stderr, "                       (measured A/B policy for attention-sensitive retrieval models)\n\n");
        fprintf(stderr, "  --ppocrv6-q8-head  for PP-OCRv6 Q8_0, keep the CNN/backbone F32 and\n");
        fprintf(stderr, "                     quantize only the final SVTR/CTC head\n\n");
        fprintf(stderr, "Supported types:\n");
        for (auto & [name, _] : FTYPE_MAP) {
            fprintf(stderr, "  %s\n", name.c_str());
        }
        return 1;
    }

    const std::string fname_inp = pos[0];
    const std::string fname_out = pos[1];
    const char * type_str = pos[2].c_str();

    auto it = FTYPE_MAP.find(type_str);
    if (it == FTYPE_MAP.end()) {
        fprintf(stderr, "Unknown quantization type: %s\n", type_str);
        return 1;
    }

    if (const char * name = getenv("CRISPEMBED_QUANTIZE_QWEN2VL_POLICY"); name && *name) {
        for (const auto & p : qwen2vl_policies()) {
            if (std::string(p.name) == name) g_qwen2vl_policy = &p;
        }
        if (!g_qwen2vl_policy) {
            fprintf(stderr, "unknown CRISPEMBED_QUANTIZE_QWEN2VL_POLICY '%s' (teleocr_q4k_v1|mineru_q4k_v1)\n", name);
            return 1;
        }
        std::vector<TensorTypeOverride> rules;
        for (const auto & r : g_qwen2vl_policy->rules) rules.push_back({ r.first, r.second });
        g_tensor_types.insert(g_tensor_types.begin(), rules.begin(), rules.end());
        fprintf(stderr, "qwen2vl quantization policy %s (%zu rules)\n", g_qwen2vl_policy->name, rules.size());
    }
    if (const char * name = getenv("CRISPEMBED_QUANTIZE_INTERNVL2_POLICY"); name && *name) {
        for (const auto & p : internvl2_policies()) {
            if (std::string(p.name) == name) g_internvl2_policy = &p;
        }
        if (!g_internvl2_policy || g_qwen2vl_policy || g_minicpm_policy || g_unlimited_ocr2_policy || g_josev_policy) {
            fprintf(stderr,
                    "unknown or conflicting CRISPEMBED_QUANTIZE_INTERNVL2_POLICY '%s' "
                    "(internvl2_q8_lmhead_v1|internvl2_q8_v1|internvl2_compact_v1)\n",
                    name);
            return 1;
        }
        std::vector<TensorTypeOverride> rules;
        for (const auto & r : g_internvl2_policy->rules) rules.push_back({ r.first, r.second });
        g_tensor_types.insert(g_tensor_types.begin(), rules.begin(), rules.end());
        fprintf(stderr, "internvl2 quantization policy %s (%zu rules)\n", g_internvl2_policy->name, rules.size());
    }
    if (const char * name = getenv("CRISPEMBED_QUANTIZE_MINICPM_POLICY"); name && *name) {
        for (const auto & p : minicpm_policies()) {
            if (std::string(p.name) == name) g_minicpm_policy = &p;
        }
        if (!g_minicpm_policy || g_qwen2vl_policy) {
            fprintf(
                stderr,
                "unknown or conflicting CRISPEMBED_QUANTIZE_MINICPM_POLICY '%s' (minicpm_q4k_v1|minicpm_q4k_min_v1)\n",
                name);
            return 1;
        }
        std::vector<TensorTypeOverride> rules;
        for (const auto & r : g_minicpm_policy->rules) rules.push_back({ r.first, r.second });
        g_tensor_types.insert(g_tensor_types.begin(), rules.begin(), rules.end());
        fprintf(stderr, "minicpm quantization policy %s (%zu rules)\n", g_minicpm_policy->name, rules.size());
    }
    if (const char * name = getenv("CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY"); name && *name) {
        for (const auto & p : unlimited_ocr2_policies()) {
            if (std::string(p.name) == name) g_unlimited_ocr2_policy = &p;
        }
        if (!g_unlimited_ocr2_policy) {
            fprintf(stderr,
                    "unknown CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY '%s' "
                    "(unlimited_ocr2_q4k_v1|unlimited_ocr2_q4k_shared8_v1|"
                    "unlimited_ocr2_q8_shared16_vision16_v1)\n",
                    name);
            return 1;
        }
        std::vector<TensorTypeOverride> rules;
        for (const auto & r : g_unlimited_ocr2_policy->rules) rules.push_back({ r.first, r.second });
        g_tensor_types.insert(g_tensor_types.begin(), rules.begin(), rules.end());
        fprintf(stderr, "unlimited-ocr2 quantization policy %s (%zu rules)\n", g_unlimited_ocr2_policy->name,
                rules.size());
    }
    if (const char * name = getenv("CRISPEMBED_QUANTIZE_JOSEV_POLICY"); name && *name) {
        for (const auto & p : josev_policies()) {
            if (std::string(p.name) == name) g_josev_policy = &p;
        }
        if (!g_josev_policy) {
            fprintf(stderr, "unknown CRISPEMBED_QUANTIZE_JOSEV_POLICY '%s' (josev_q4k_down8_v1|josev_q4k_mlp_v1)\n",
                    name);
            return 1;
        }
        std::vector<TensorTypeOverride> rules;
        for (const auto & r : g_josev_policy->rules) rules.push_back({ r.first, r.second });
        g_tensor_types.insert(g_tensor_types.begin(), rules.begin(), rules.end());
        const auto format = g_metadata_strings.emplace("josev2b.packed.format", "crispembed-josev-packed-mixed-v2");
        if (format.first->second != "crispembed-josev-packed-mixed-v2") {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_JOSEV_POLICY requires the mixed-v2 packed format\n");
            return 1;
        }
        if (g_legacy_file_type_header) {
            fprintf(stderr, "CRISPEMBED_QUANTIZE_JOSEV_POLICY needs the standard file-type header\n");
            return 1;
        }
        g_standard_file_type_header = true;
        fprintf(stderr, "josev quantization policy %s (%zu rules)\n", g_josev_policy->name, rules.size());
    }
    if (!imatrix_path.empty()) {
        if (!load_imatrix(imatrix_path)) {
            fprintf(stderr, "requested imatrix contains no usable vectors\n");
            return 1;
        }
        init_qkv_imatrix_mode();
    }
    if (g_lighton_q4km_style) {
        if (!g_lighton_imatrix || it->second != GGML_FTYPE_MOSTLY_Q4_K || g_legacy_file_type_header || g_decoder_f16 ||
            g_decoder_attn_q8 || g_ppocrv6_q8_head || !g_tensor_types.empty() || !g_metadata_strings.empty()) {
            fprintf(stderr, "closed LightOn4B Q4KM-style requires adapted imatrix and unmodified q4_k policy\n");
            return 1;
        }
        g_standard_file_type_header = true;
    }

    // Adapted-profile output is published only after exact248 applied coverage.
    const std::string target = g_lighton_imatrix ? fname_out + ".partial" : fname_out;
    if (g_lighton_imatrix && (std::filesystem::exists(fname_out) || std::filesystem::exists(target) ||
                              std::filesystem::is_symlink(fname_out) || std::filesystem::is_symlink(target))) {
        fprintf(stderr, "adapted imatrix output/partial already exists\n");
        return 1;
    }
    if (!quantize_model(fname_inp, target, it->second)) {
        if (g_lighton_imatrix) std::remove(target.c_str());
        fprintf(stderr, "Failed to quantize model\n");
        return 1;
    }
    if (g_lighton_imatrix && std::rename(target.c_str(), fname_out.c_str()) != 0) {
        fprintf(stderr, "failed to publish validated adapted-profile output\n");
        return 1;
    }

    return 0;
}
