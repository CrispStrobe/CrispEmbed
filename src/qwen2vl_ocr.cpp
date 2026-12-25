// qwen2vl_ocr.cpp — Qwen2.5-VL OCR inference engine.
//
// Architecture (Qwen2.5-VL-3B-Instruct):
//
// Vision encoder:
//   patches → Conv3D (flattened matmul) → + 2D RoPE pos embed
//   32 × pre-RMSNorm ViT block:
//     RMSNorm → fused QKV + RoPE → attention (windowed or full) → residual
//     RMSNorm → SwiGLU FFN (gate + up + down) → residual
//   LayerNorm → spatial merge (4:1) → FC1 → GELU → FC2 → (n_merged, 2048)
//
// LLM decoder:
//   embed_tokens → splice image_embeds at image_token positions
//   36 × pre-RMSNorm Qwen2 block:
//     RMSNorm → Q/K/V + bias (GQA 16/2) + mRoPE → attention → residual
//     RMSNorm → SwiGLU FFN → residual
//   RMSNorm → lm_head → logits → greedy decode
//
// Per-layer diff comparison via crispembed_diff.h when ctx.diff_ref_path is
// set.
//
// TeleOCR-specific support portions are adaptations of the Apache-2.0
// TeleOCR model (Copyright 2025 The Qwen Team and The HuggingFace Inc. team)
// and teleocr-rs (Rija Z. / rzafiamy). See NOTICE.teleocr and
// models/licenses/apache-2.0/LICENSE. Existing Qwen engine code retains its
// project MIT license.

#include "qwen2vl_ocr.h"
#include "core/sched_fit.h"
#include "core/vlm_fit.h"
#include "core/kv_cache_opts.h"
#include "core/bpe.h"
#include "core/gguf_loader.h"
#include "crispembed_diff.h"
#include "image_preprocess.h"
#include "mineru_graph_ops.h"
#include "mineru_model_profile.h"
#include "tokenizer.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "core/gpu_backend_pref.h"
#include "core/generation_bounds.h"
#include "core/no_repeat_ngram.h"
#include "core/paddle_sequence.h"
#include "core/qwen2vl_decode_policy.h"
#include "gguf.h"
#include "core/env_gate.h"
#include "core/license_gate.h"
#include "core/quant_f32_matmul.h"
#include "imatrix.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <memory>
#include <string>
#include <vector>
#include <unordered_set>
#include "core/env_value.h"

namespace qwen2vl_ocr {

namespace {

bool teleocr_tensor_type_supported(ggml_type type, const int64_t * dimensions) {
    // The v1 converter flattens every matrix and retains all norm/bias
    // vectors in F32. CPU elementwise operations do not accept a compressed
    // weight vector as the second operand of an F32 activation.
    if (dimensions[2] != 1 || dimensions[3] != 1) return false;
    if (dimensions[1] == 1) return type == GGML_TYPE_F32;
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
           (ggml_is_quantized(type) && ggml_get_type_traits(type)->to_float != nullptr);
}

ggml_tensor * model_matmul_impl(context & ctx, ggml_context * g, ggml_tensor * weights, ggml_tensor * input);

ggml_tensor * model_matmul(context & ctx, ggml_context * g, ggml_tensor * weights, ggml_tensor * input) {
    // Metal batch matmuls whose reduction length is not a multiple of 32 run
    // ggml-metal's bounds-checked mul_mm variant (~4x slower for TeleOCR's
    // 3420-wide vision FFN). Opt-in split: the aligned prefix through the fast
    // kernel plus the short tail, summed in F32 (changes summation order).
    const int64_t k = weights->ne[0];
    if (ctx.metal_split_k && ggml_blck_size(weights->type) == 1 && k % 32 != 0 && k > 64 && weights->ne[2] == 1 &&
        weights->ne[3] == 1 && input->ne[1] > 8 && input->ne[2] == 1 && input->ne[3] == 1 &&
        input->type == GGML_TYPE_F32) {
        if (!ggml_is_contiguous(input)) input = ggml_cont(g, input);
        const int64_t k0 = k / 32 * 32;
        ggml_tensor * w0 = ggml_view_2d(g, weights, k0, weights->ne[1], weights->nb[1], 0);
        ggml_tensor * w1 =
            ggml_view_2d(g, weights, k - k0, weights->ne[1], weights->nb[1], size_t(k0) * ggml_element_size(weights));
        ggml_tensor * x0 = ggml_view_2d(g, input, k0, input->ne[1], input->nb[1], 0);
        ggml_tensor * x1 =
            ggml_view_2d(g, input, k - k0, input->ne[1], input->nb[1], size_t(k0) * ggml_element_size(input));
        return ggml_add(g, model_matmul_impl(ctx, g, w0, x0), model_matmul_impl(ctx, g, w1, x1));
    }
    return model_matmul_impl(ctx, g, weights, input);
}

ggml_tensor * model_matmul_impl(context & ctx, ggml_context * g, ggml_tensor * weights, ggml_tensor * input) {
    if (ctx.is_teleocr && ggml_backend_is_cpu(ctx.backend) && weights->type != GGML_TYPE_F32) {
        if (ggml_is_quantized(weights->type)) {
            return core_cpu::quant_f32_matmul(g, weights, ggml_cont(g, input));
        }
        // CPU ggml's ordinary F16 matmul rounds the activations to F16 as
        // well. TeleOCR uses float32 activations with compressed weights.
        // A graph-local cast preserves those values and releases scratch
        // after the consumer; it does not duplicate the complete model.
        weights = ggml_cast(g, weights, GGML_TYPE_F32);
    }
    ggml_tensor * result = ggml_mul_mat(g, weights, input);
    if (ctx.metal_f32_matmul) {
        // Bundled ggml-metal: PREC_F32 plus this op_params[1] marker selects
        // F32 activations against F32-dequantized weights (simdgroup_float8x8
        // kernel_mul_mm_*_hp for batches, F32 mul_mv for decode) instead of
        // the PREC_F32 int8 activation pre-quantization / mul_mv_ext route.
        // Must equal GGML_METAL_MUL_MAT_PREC_F32_HP in ggml-metal-ops.h.
        constexpr int32_t kMetalMulMatPrecF32Hp = 0x48500001;
        ggml_prec_set_acc(result, GGML_PREC_F32);
        result->op_params[1] = kMetalMulMatPrecF32Hp;
    } else if (ctx.is_teleocr) {
        ggml_prec_set_acc(result, GGML_PREC_F32);
    }
    return result;
}

bool observing(const context & ctx) {
#ifdef CRISPEMBED_TELEOCR_TESTING
    return !ctx.diff_ref_path.empty() || ctx.observer != nullptr;
#else
    return !ctx.diff_ref_path.empty();
#endif
}

// Raw F32 stage dump for CPU/GPU device A/B (see context::stage_dump_dir).
constexpr int kStageDumpDecodeSteps = 32;

int stage_dump_target_call() {
    static const int call = [] {
        const char * e = getenv("CRISPEMBED_QWEN2VL_STAGE_DUMP_CALL");
        return e && *e ? std::max(0, atoi(e)) : 0;
    }();
    return call;
}
void stage_dump(const context & ctx, const std::string & name, const float * data, size_t count) {
    // Only the first recognition of a context is dumped; warm repeats would
    // only duplicate it (and repeat-to-repeat drift is checked through IDs).
    if (ctx.stage_dump_dir.empty() || !data || ctx.stage_dump_call != stage_dump_target_call()) return;
    const std::string path = ctx.stage_dump_dir + "/c0_" + name + ".f32";
    if (FILE * f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(data, sizeof(float), count, f);
        std::fclose(f);
    }
}

void stage_dump_tensor(const context & ctx, ggml_cgraph * graph, const char * tensor_name, const std::string & name) {
    if (ctx.stage_dump_dir.empty() || ctx.stage_dump_call != stage_dump_target_call()) return;
    ggml_tensor * tensor = ggml_graph_get_tensor(graph, tensor_name);
    if (!tensor || tensor->type != GGML_TYPE_F32) return;
    std::vector<float> values((size_t)ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
    stage_dump(ctx, name, values.data(), values.size());
}

void set_attention_prec(const context & ctx, ggml_tensor * attention) {
    if (!ctx.metal_native_fa) ggml_prec_set_acc(attention, GGML_PREC_F32);
}

bool backend_is_metal(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
    // ggml-metal registers as "MTL" (GGML_METAL_NAME); accept the older
    // "Metal" spelling too.
    return name && (std::strcmp(name, "MTL") == 0 || std::strcmp(name, "Metal") == 0);
}

static std::string first_unsupported_weight(ggml_backend_t backend, const char * path) {
    if (!path) return {};
    ggml_context * tensors = nullptr;
    gguf_context * meta = gguf_init_from_file(path, { true, &tensors });
    if (!meta || !tensors) {
        if (tensors) ggml_free(tensors);
        if (meta) gguf_free(meta);
        return {}; // The weight loader reports invalid or missing model files.
    }

    std::string name;
    for (auto * tensor = ggml_get_first_tensor(tensors); tensor; tensor = ggml_get_next_tensor(tensors, tensor)) {
        if (!ggml_backend_supports_op(backend, tensor)) {
            name = ggml_get_name(tensor);
            break;
        }
    }
    ggml_free(tensors);
    gguf_free(meta);
    return name;
}

#ifdef CRISPEMBED_TELEOCR_TESTING
void observe(context & ctx, const char * name, const float * data, size_t count, int64_t row_width) {
    if (ctx.observer) ctx.observer(ctx.observer_data, name, data, count, row_width);
}

void observe_tensor(context & ctx, ggml_cgraph * graph, const char * tensor_name, const char * name = nullptr) {
    if (!ctx.observer) return;
    ggml_tensor * tensor = ggml_graph_get_tensor(graph, tensor_name);
    if (!tensor || tensor->type != GGML_TYPE_F32) return;
    std::vector<float> values((size_t)ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
    observe(ctx, name ? name : tensor_name, values.data(), values.size(), tensor->ne[0]);
}
#endif

using qwen_clock = std::chrono::steady_clock;

bool qwen_dbg() {
    return core_env::on("QWEN_DBG");
}

long long qwen_ms_since(qwen_clock::time_point t0) {
    return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(qwen_clock::now() - t0).count();
}

// ── Hparams loading ──────────────────────────────────────────────────

// PaddleOCR-VL parity gates: default ON for GGUFs with the qualified
// upstream-1.5 runtime profile (=0 forces the legacy path), default OFF
// (=1 opts in) for every other GGUF.
bool paddle_gate(const context & ctx, const char * name) {
    return ctx.paddle_upstream_profile ? !core_env::explicitly_off(name) : core_env::on(name);
}

bool load_hparams(context & ctx, const char * path) {
    gguf_context * g = core_gguf::open_metadata(path);
    if (!g) return false;

    ctx.is_teleocr = core_gguf::kv_str(g, "general.architecture", "") == "teleocr";
    ctx.paddle_upstream_profile = core_gguf::kv_str(g, "paddleocr_vl.runtime_profile", "") == "upstream-1.5";
    if (ctx.is_teleocr &&
        (!core_env::on("CRISPEMBED_TELEOCR") || core_gguf::kv_u32(g, "teleocr.gguf_version", 0) != 1)) {
        fprintf(stderr, "TeleOCR requires CRISPEMBED_TELEOCR=1 and a CrispEmbed TeleOCR GGUF v1; "
                        "convert the checkpoint with convert-teleocr-to-gguf.py.\n");
        core_gguf::free_metadata(g);
        return false;
    }
    // License gate (same pattern as LFM2-VL). TeleOCR's vision tower derives from
    // Qwen2.5-VL-3B-Instruct (tests/results/licenses/qwen-vision-lineage.json),
    // which is under the Qwen RESEARCH LICENSE: non-commercial use only.
    if (ctx.is_teleocr &&
        !core_license::require_load("qwen-research", "TeleOCR (vision tower derived from Qwen2.5-VL-3B-Instruct)",
                                    "Qwen RESEARCH LICENSE AGREEMENT, non-commercial use only; see "
                                    "https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE")) {
        core_gguf::free_metadata(g);
        return false;
    }
    if (ctx.is_teleocr) {
        auto array_type = [&](const char * key, gguf_type type, size_t count) {
            const int index = gguf_find_key(g, key);
            return index >= 0 && gguf_get_kv_type(g, index) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, index) == type &&
                   gguf_get_arr_n(g, index) == count;
        };
        bool types_ok = array_type("qwen2vl.vision.fullatt_block_indexes", GGUF_TYPE_UINT32, 4) &&
                        array_type("qwen2vl.vision.image_mean", GGUF_TYPE_FLOAT32, 3) &&
                        array_type("qwen2vl.vision.image_std", GGUF_TYPE_FLOAT32, 3) &&
                        array_type("qwen2vl.rope_sections", GGUF_TYPE_UINT32, 3);
        for (int64_t i = 0; i < gguf_get_n_kv(g); ++i) {
            const std::string key = gguf_get_key(g, i);
            if (key.compare(0, 8, "qwen3vl.") == 0) types_ok = false;
        }
        const int norm_eps = gguf_find_key(g, "qwen2vl.vision.layer_norm_eps");
        if (norm_eps >= 0 && gguf_get_kv_type(g, norm_eps) != GGUF_TYPE_FLOAT32) types_ok = false;
        if (!types_ok) {
            fprintf(stderr, "TeleOCR: malformed metadata array or conflicting architecture prefix\n");
            core_gguf::free_metadata(g);
            return false;
        }
        // Check tensor headers before allocating weights or building a graph.
        // A correctly shaped F16/quantized norm or bias would otherwise reach
        // an unsupported elementwise operation and abort in the CPU backend.
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const ggml_type type = gguf_get_tensor_type(g, i);
            if (!teleocr_tensor_type_supported(type, gguf_get_tensor_ne(g, i))) {
                fprintf(stderr, "TeleOCR: incompatible tensor type or rank: %s (%s)\n", gguf_get_tensor_name(g, i),
                        ggml_type_name(type));
                core_gguf::free_metadata(g);
                return false;
            }
        }
    }
    const std::string family = core_gguf::kv_str(g, "qwen2vl.model_family", "");
    ctx.is_mineru25_pro = mineru25_profile::supports_family(family);
    std::string model_name = core_gguf::kv_str(g, "general.name", "");
    std::transform(model_name.begin(), model_name.end(), model_name.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    if ((family.find("mineru") != std::string::npos || model_name.find("mineru") != std::string::npos) &&
        !ctx.is_mineru25_pro) {
        fprintf(
            stderr,
            "qwen2vl_ocr: MinerU requires an explicit mineru2.5-pro-2604 or mineru2.5-pro-2605 conversion profile\n");
        core_gguf::free_metadata(g);
        return false;
    }
    if (family == mineru25_profile::family_2605 &&
        (!core_env::on(mineru25_profile::gate_2605) ||
         !mineru25_profile::valid_2605_source(core_gguf::kv_str(g, "qwen2vl.source.repository", ""),
                                              core_gguf::kv_str(g, "qwen2vl.source.revision", ""),
                                              core_gguf::kv_str(g, "qwen2vl.source.expected_revision", "")))) {
        fprintf(stderr, "qwen2vl_ocr: MinerU 2605 requires CRISPEMBED_MINERU25_PRO_2605=1 and exact source metadata\n");
        core_gguf::free_metadata(g);
        return false;
    }
    if (ctx.is_mineru25_pro && (!core_env::on(mineru25_profile::gate) ||
                                core_gguf::kv_str(g, "qwen2vl.mineru.processor", "") != "qwen2vl-fast")) {
        fprintf(stderr, "qwen2vl_ocr: MinerU requires CRISPEMBED_MINERU25_PRO=1 and qwen2vl-fast metadata\n");
        core_gguf::free_metadata(g);
        return false;
    }

    auto u32 = [&](const char * k, uint32_t d) { return core_gguf::kv_u32(g, k, d); };
    auto f32v = [&](const char * k, float d) { return core_gguf::kv_f32(g, k, d); };
    auto boolv = [&](int i, bool d) {
        if (i < 0) return d;
        switch (gguf_get_kv_type(g, i)) {
        case GGUF_TYPE_BOOL:
            return gguf_get_val_bool(g, i);
        case GGUF_TYPE_UINT32:
            return gguf_get_val_u32(g, i) != 0;
        case GGUF_TYPE_INT32:
            return gguf_get_val_i32(g, i) != 0;
        default:
            return d;
        }
    };

    auto & vhp = ctx.m.vhp;
    auto & lhp = ctx.m.lhp;

    // Vision
    vhp.depth = u32("qwen2vl.vision.depth", vhp.depth);
    vhp.hidden_size = u32("qwen2vl.vision.hidden_size", vhp.hidden_size);
    vhp.intermediate_size = u32("qwen2vl.vision.intermediate_size", vhp.intermediate_size);
    vhp.num_heads = u32("qwen2vl.vision.num_heads", vhp.num_heads);
    vhp.in_channels = u32("qwen2vl.vision.in_channels", vhp.in_channels);
    vhp.spatial_patch_size = u32("qwen2vl.vision.spatial_patch_size", vhp.spatial_patch_size);
    vhp.spatial_merge_size = u32("qwen2vl.vision.spatial_merge_size", vhp.spatial_merge_size);
    vhp.temporal_patch_size = u32("qwen2vl.vision.temporal_patch_size", vhp.temporal_patch_size);
    vhp.out_hidden_size = u32("qwen2vl.vision.out_hidden_size", vhp.out_hidden_size);
    vhp.window_size = u32("qwen2vl.vision.window_size", vhp.window_size);
    vhp.min_pixels = u32("qwen2vl.vision.min_pixels", vhp.min_pixels);
    vhp.max_pixels = u32("qwen2vl.vision.max_pixels", vhp.max_pixels);

    // PaddleOCR-VL: position embeddings + layer norm eps
    int pos_embed_idx = gguf_find_key(g, "qwen2vl.vision.has_position_embed");
    vhp.has_position_embed = boolv(pos_embed_idx, vhp.has_position_embed);
    {
        int i = gguf_find_key(g, "qwen2vl.vision.layer_norm_eps");
        if (i >= 0) vhp.layer_norm_eps = gguf_get_val_f32(g, i);
    }

    // Fullatt block indexes
    int idx = gguf_find_key(g, "qwen2vl.vision.fullatt_block_indexes");
    if (idx >= 0) {
        int n = gguf_get_arr_n(g, idx);
        vhp.fullatt_block_indexes.resize(n);
        for (int i = 0; i < n; i++) {
            vhp.fullatt_block_indexes[i] = (int)((const uint32_t *)gguf_get_arr_data(g, idx))[i];
        }
    }

    // Image preprocessor arrays
    idx = gguf_find_key(g, "qwen2vl.vision.image_mean");
    if (idx >= 0 && gguf_get_arr_n(g, idx) >= 3) {
        auto * data = (const float *)gguf_get_arr_data(g, idx);
        for (int i = 0; i < 3; i++) vhp.image_mean[i] = data[i];
    }
    idx = gguf_find_key(g, "qwen2vl.vision.image_std");
    if (idx >= 0 && gguf_get_arr_n(g, idx) >= 3) {
        auto * data = (const float *)gguf_get_arr_data(g, idx);
        for (int i = 0; i < 3; i++) vhp.image_std[i] = data[i];
    }

    // LLM — CrispEmbed keys, then llama.cpp keys as fallback
    lhp.vocab_size = u32("qwen2vl.vocab_size", lhp.vocab_size);
    lhp.hidden_size = u32("qwen2vl.hidden_size", u32("qwen2vl.embedding_length", lhp.hidden_size));
    lhp.intermediate_size = u32("qwen2vl.intermediate_size", u32("qwen2vl.feed_forward_length", lhp.intermediate_size));
    lhp.num_hidden_layers = u32("qwen2vl.num_hidden_layers", u32("qwen2vl.block_count", lhp.num_hidden_layers));
    lhp.num_attention_heads =
        u32("qwen2vl.num_attention_heads", u32("qwen2vl.attention.head_count", lhp.num_attention_heads));
    lhp.num_key_value_heads =
        u32("qwen2vl.num_key_value_heads", u32("qwen2vl.attention.head_count_kv", lhp.num_key_value_heads));
    lhp.head_dim = u32("qwen2vl.attention.head_dim", u32("qwen2vl.attention.key_length", lhp.head_dim));
    lhp.max_position_embeddings =
        u32("qwen2vl.max_position_embeddings", u32("qwen2vl.context_length", lhp.max_position_embeddings));
    lhp.rms_norm_eps = f32v("qwen2vl.rms_norm_eps", f32v("qwen2vl.attention.layer_norm_rms_epsilon", lhp.rms_norm_eps));
    lhp.rope_theta = f32v("qwen2vl.rope_theta", f32v("qwen2vl.rope.freq_base", lhp.rope_theta));
    lhp.image_token_id = u32("qwen2vl.image_token_id", lhp.image_token_id);
    lhp.video_token_id = u32("qwen2vl.video_token_id", lhp.video_token_id);
    lhp.vision_start_token_id = u32("qwen2vl.vision_start_token_id", lhp.vision_start_token_id);
    lhp.vision_end_token_id = u32("qwen2vl.vision_end_token_id", lhp.vision_end_token_id);

    // mRoPE sections (try qwen3vl prefix first, then qwen2vl)
    idx = gguf_find_key(g, "qwen3vl.rope_sections");
    if (idx < 0) idx = gguf_find_key(g, "qwen2vl.rope_sections");
    if (idx >= 0) {
        int n = std::min(4, (int)gguf_get_arr_n(g, idx));
        auto * data = (const uint32_t *)gguf_get_arr_data(g, idx);
        for (int i = 0; i < n; i++) lhp.rope_sections[i] = (int)data[i];
    }

    // Qwen3-VL: interleaved mRoPE + QK norms
    int interleaved_idx = gguf_find_key(g, "qwen3vl.mrope_interleaved");
    lhp.mrope_interleaved = boolv(interleaved_idx, lhp.mrope_interleaved);
    int qknorm_idx = gguf_find_key(g, "qwen3vl.has_qk_norm");
    if (qknorm_idx < 0) qknorm_idx = gguf_find_key(g, "qwen2vl.has_qk_norm");
    lhp.has_qk_norm = boolv(qknorm_idx, lhp.has_qk_norm);

    // Qwen3-VL: deepstack visual indexes
    idx = gguf_find_key(g, "qwen3vl.vision.deepstack_indexes");
    if (idx >= 0) {
        int n = (int)gguf_get_arr_n(g, idx);
        auto * data = (const int32_t *)gguf_get_arr_data(g, idx);
        vhp.deepstack_indexes.resize(n);
        for (int i = 0; i < n; i++) vhp.deepstack_indexes[i] = data[i];
    }

    // Also try qwen3vl prefix for all config keys
    auto u32_3 = [&](const char * k, uint32_t d) {
        std::string qwen3_key = std::string("qwen3vl") + (strchr(k, '.') ? strchr(k, '.') : "");
        int i = gguf_find_key(g, qwen3_key.c_str());
        return i >= 0 ? (uint32_t)gguf_get_val_u32(g, i) : d;
    };
    // Re-read with qwen3vl prefix (overrides qwen2vl if present)
    vhp.depth = u32_3("qwen3vl.vision.depth", vhp.depth);
    vhp.hidden_size = u32_3("qwen3vl.vision.hidden_size", vhp.hidden_size);
    vhp.num_heads = u32_3("qwen3vl.vision.num_heads", vhp.num_heads);
    vhp.spatial_patch_size = u32_3("qwen3vl.vision.patch_size", vhp.spatial_patch_size);
    vhp.spatial_merge_size = u32_3("qwen3vl.vision.spatial_merge_size", vhp.spatial_merge_size);
    vhp.temporal_patch_size = u32_3("qwen3vl.vision.temporal_patch_size", vhp.temporal_patch_size);
    vhp.out_hidden_size = u32_3("qwen3vl.vision.out_hidden_size", vhp.out_hidden_size);
    lhp.vocab_size = u32_3("qwen3vl.vocab_size", lhp.vocab_size);
    lhp.hidden_size = u32_3("qwen3vl.hidden_size", lhp.hidden_size);
    lhp.intermediate_size = u32_3("qwen3vl.intermediate_size", lhp.intermediate_size);
    lhp.num_hidden_layers = u32_3("qwen3vl.num_hidden_layers", lhp.num_hidden_layers);
    lhp.num_attention_heads = u32_3("qwen3vl.num_attention_heads", lhp.num_attention_heads);
    lhp.num_key_value_heads = u32_3("qwen3vl.num_key_value_heads", lhp.num_key_value_heads);
    lhp.head_dim = u32_3("qwen3vl.attention.head_dim", u32_3("qwen3vl.attention.key_length", lhp.head_dim));
    lhp.image_token_id = u32_3("qwen3vl.image_token_id", lhp.image_token_id);
    // Qwen3-VL GGUFs carry ONLY qwen3vl.* keys, so every qwen2vl.* read above
    // falls back to the header defaults, which are Qwen2-VL's. These were not
    // re-read here and so silently kept the wrong values: CLIP mean/std
    // instead of 0.5/0.5 (every input pixel mis-normalised; stage diff vs
    // transformers: input max_abs 1.15, all vision rows off, text misread on
    // large display text), min/max_pixels 3136/12845056 instead of
    // 65536/16777216 (different resize for small and very large images).
    vhp.intermediate_size = u32_3("qwen3vl.vision.intermediate_size", vhp.intermediate_size);
    vhp.in_channels = u32_3("qwen3vl.vision.in_channels", vhp.in_channels);
    vhp.min_pixels = u32_3("qwen3vl.vision.min_pixels", vhp.min_pixels);
    vhp.max_pixels = u32_3("qwen3vl.vision.max_pixels", vhp.max_pixels);
    for (const char * key : { "qwen3vl.vision.image_mean", "qwen3vl.vision.image_std" }) {
        const int ai = gguf_find_key(g, key);
        if (ai >= 0 && gguf_get_arr_n(g, ai) >= 3) {
            const auto * data = (const float *)gguf_get_arr_data(g, ai);
            float * dst = std::strstr(key, "mean") ? vhp.image_mean : vhp.image_std;
            for (int i = 0; i < 3; i++) dst[i] = data[i];
        }
    }

    auto f32_3 = [&](const char * k, float d) {
        int i = gguf_find_key(g, k);
        return i >= 0 ? gguf_get_val_f32(g, i) : d;
    };
    lhp.rope_theta = f32_3("qwen3vl.rope_theta", lhp.rope_theta);
    lhp.rms_norm_eps = f32_3("qwen3vl.rms_norm_eps", lhp.rms_norm_eps);

    // Tie embeddings
    int tie_idx = gguf_find_key(g, "qwen3vl.tie_word_embeddings");
    if (tie_idx < 0) tie_idx = gguf_find_key(g, "qwen2vl.tie_word_embeddings");
    lhp.tie_word_embeddings = boolv(tie_idx, lhp.tie_word_embeddings);

    if (ctx.is_teleocr) {
        // Admit the published TeleOCR profile before allocating tensor buffers.
        // The explicit format marker also distinguishes teleocr-rs GGUFs,
        // whose tensor namespace and metadata are different.
        const bool valid = vhp.depth == 32 && vhp.hidden_size == 1280 && vhp.intermediate_size == 3420 &&
                           vhp.num_heads == 16 && vhp.in_channels == 3 && vhp.spatial_patch_size == 14 &&
                           vhp.temporal_patch_size == 2 && vhp.spatial_merge_size == 2 && vhp.out_hidden_size == 1024 &&
                           vhp.window_size == 112 && vhp.fullatt_block_indexes == std::vector<int>({ 7, 15, 23, 31 }) &&
                           vhp.deepstack_indexes.empty() && !vhp.has_position_embed && lhp.hidden_size == 1024 &&
                           lhp.intermediate_size == 3072 && lhp.num_hidden_layers == 28 &&
                           lhp.num_attention_heads == 16 && lhp.num_key_value_heads == 8 && lhp.head_dim == 128 &&
                           lhp.vocab_size == 151936 && lhp.has_qk_norm && !lhp.mrope_interleaved &&
                           lhp.tie_word_embeddings && lhp.rope_sections[0] == 16 && lhp.rope_sections[1] == 24 &&
                           lhp.rope_sections[2] == 24 && lhp.rope_sections[3] == 0 && lhp.image_token_id == 151655 &&
                           lhp.vision_start_token_id == 151652 && lhp.vision_end_token_id == 151653 &&
                           lhp.max_position_embeddings == 128000 && std::isfinite(lhp.rms_norm_eps) &&
                           lhp.rms_norm_eps == 1e-6f && std::isfinite(lhp.rope_theta) && lhp.rope_theta == 1000000.0f &&
                           vhp.min_pixels >= 784 && vhp.min_pixels <= vhp.max_pixels && vhp.max_pixels <= 12845056;
        bool normalization_ok = true;
        for (int c = 0; c < 3; ++c) {
            normalization_ok &=
                std::isfinite(vhp.image_mean[c]) && std::isfinite(vhp.image_std[c]) && vhp.image_std[c] > 0.0f;
        }
        ctx.repetition_penalty = f32v("teleocr.repetition_penalty", 1.05f);
        if (!valid || !normalization_ok || !std::isfinite(ctx.repetition_penalty) || ctx.repetition_penalty <= 0.0f) {
            fprintf(stderr, "TeleOCR: unsupported or inconsistent model metadata\n");
            core_gguf::free_metadata(g);
            return false;
        }
        ctx.no_repeat_ngram = 0;
        ctx.eos_token_id = 151645;
    }
    if (ctx.is_mineru25_pro) {
        // Fail before allocating a backend or loading weights if a renamed
        // generic Qwen file is supplied. This lane supports one pinned model.
        const bool valid =
            vhp.depth == 32 && vhp.hidden_size == 1280 && vhp.intermediate_size == 5120 && vhp.num_heads == 16 &&
            vhp.in_channels == 3 && vhp.spatial_patch_size == 14 && vhp.spatial_merge_size == 2 &&
            vhp.temporal_patch_size == 2 && vhp.out_hidden_size == 896 && !vhp.has_position_embed &&
            vhp.deepstack_indexes.empty() && vhp.window_size == 0 && vhp.min_pixels == 50176 &&
            vhp.max_pixels == 1605632 && lhp.hidden_size == 896 && lhp.intermediate_size == 4864 &&
            lhp.num_hidden_layers == 24 && lhp.num_attention_heads == 14 && lhp.num_key_value_heads == 2 &&
            (lhp.head_dim == 0 || lhp.head_dim == 64) && lhp.vocab_size == 151936 &&
            lhp.max_position_embeddings == mineru25_profile::context_length && lhp.rope_sections[0] == 8 &&
            lhp.rope_sections[1] == 12 && lhp.rope_sections[2] == 12 && lhp.rope_sections[3] == 0 &&
            !lhp.mrope_interleaved && !lhp.has_qk_norm && lhp.tie_word_embeddings && lhp.image_token_id == 151655 &&
            lhp.vision_start_token_id == 151652 && lhp.vision_end_token_id == 151653 && lhp.rope_theta == 1000000.0f &&
            lhp.rms_norm_eps == 1e-6f;
        bool pixels_valid = true;
        for (int i = 0; i < 3; ++i)
            pixels_valid = pixels_valid && vhp.image_mean[i] == image_preproc::kCLIPMean[i] &&
                           vhp.image_std[i] == image_preproc::kCLIPStd[i];
        if (!valid || !pixels_valid) {
            fprintf(stderr, "qwen2vl_ocr: unsupported MinerU architecture/preprocessor metadata\n");
            core_gguf::free_metadata(g);
            return false;
        }
        ctx.no_repeat_ngram = mineru25_profile::no_repeat_ngram;
        ctx.eos_token_id = 151645;
    }

    // License gate for Qwen2.5-VL-3B derivatives (qwen2vl-3b, nanonets-ocr-s,
    // uni-mumer-qwen2.5-vl-3b; tests/results/licenses/registry-qwen-audit.json).
    // Only the 3B pairs the Qwen2.5-VL windowed vision tower with a 2048-wide,
    // 36-layer decoder (7B is 3584 wide, Qwen3-VL-2B has 28 layers and DeepStack);
    // it is released under the Qwen RESEARCH LICENSE: non-commercial use only.
    const bool qwen25vl_3b = !ctx.is_teleocr && !ctx.is_mineru25_pro && vhp.window_size > 0 &&
                             !vhp.fullatt_block_indexes.empty() && vhp.deepstack_indexes.empty() &&
                             lhp.hidden_size == 2048 && lhp.num_hidden_layers == 36;
    if (qwen25vl_3b &&
        !core_license::require_load("qwen-research", "qwen2vl_ocr: this Qwen2.5-VL-3B-Instruct derivative",
                                    "Qwen RESEARCH LICENSE AGREEMENT, non-commercial use only; see "
                                    "https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE")) {
        core_gguf::free_metadata(g);
        return false;
    }

    core_gguf::free_metadata(g);
    return true;
}

// ── Tensor loading ───────────────────────────────────────────────────

bool load_tensors(context & ctx, const char * path) {
    core_gguf::WeightLoad wl;
    const bool map_weights = ctx.paddle_upstream_profile && core_env::on("CRISPEMBED_PADDLEOCR_VL_MMAP");
    if (!core_gguf::load_weights(path, ctx.backend, "qwen2vl_ocr", wl, map_weights)) {
        return false;
    }
    if (map_weights && ctx.verbosity >= 1)
        fprintf(stderr, "qwen2vl_ocr: Paddle weight storage: %s\n", wl.used_mmap ? "mapped" : "copied");
    ctx.model_ctx = wl.ctx;
    ctx.model_buf = wl.buf;

    auto & m = ctx.m;
    auto get = [&](const std::string & name) -> ggml_tensor * {
        auto it = wl.tensors.find(name);
        return it != wl.tensors.end() ? it->second : nullptr;
    };
    // Try first name, fall back to alternative (for llama.cpp GGUF compat)
    auto get2 = [&](const std::string & a, const std::string & b) -> ggml_tensor * {
        auto * t = get(a);
        return t ? t : get(b);
    };

    // Vision encoder (CrispEmbed names; mmproj names as fallback)
    m.patch_embed_w = get2("v.patch_embed.weight", "v.patch_embd.weight");
    m.patch_embed_b = get("v.patch_embed.bias");

    // Some converters store patch_embed as a 4D conv weight (out, in*T, H, W)
    // rather than the flattened 2D (flat_in, out) that ggml_mul_mat needs.
    // The data is in C (numpy row-major) order: out varies slowest, W fastest.
    // Flattening dims [1..] into ne[0] and keeping ne[0] as ne[1] gives the
    // correct interpretation because ggml_mul_mat(W, x) treats W as (K, M)
    // where W[k,m] = data[m*K + k], matching the (out, flat_in) C-order layout.
    if (m.patch_embed_w && ggml_n_dims(m.patch_embed_w) > 2) {
        int ndims = ggml_n_dims(m.patch_embed_w);
        int64_t out_ch = m.patch_embed_w->ne[0];
        int64_t flat_in = 1;
        for (int d = 1; d < ndims; d++) flat_in *= m.patch_embed_w->ne[d];
        m.patch_embed_w->ne[0] = flat_in;
        m.patch_embed_w->ne[1] = out_ch;
        m.patch_embed_w->ne[2] = 1;
        m.patch_embed_w->ne[3] = 1;
        m.patch_embed_w->nb[1] = flat_in * ggml_type_size(m.patch_embed_w->type);
        m.patch_embed_w->nb[2] = m.patch_embed_w->nb[1] * out_ch;
        m.patch_embed_w->nb[3] = m.patch_embed_w->nb[2];
        int P = (int)m.vhp.spatial_patch_size;
        if (P > 0) {
            if (flat_in == (int64_t)(3 * 1 * P * P))
                m.vhp.temporal_patch_size = 1;
            else if (flat_in == (int64_t)(3 * 2 * P * P))
                m.vhp.temporal_patch_size = 2;
        }
        if (ctx.verbosity >= 1)
            fprintf(stderr, "  patch_embed: flattened 4D→2D (flat_in=%lld, out=%lld, T=%u)\n", (long long)flat_in,
                    (long long)out_ch, m.vhp.temporal_patch_size);
    }

    // Learned position embeddings (PaddleOCR-VL or Qwen3-VL)
    m.position_embed_w = get("v.position_embed.weight");
    if (!m.position_embed_w) m.position_embed_w = get("v.pos_embed.weight");
    if (!m.position_embed_w) m.position_embed_w = get("v.pos_embed"); // no .weight suffix
    m.packing_pos_embed_w = get("v.packing_pos_embed.weight");
    m.post_layernorm_w = get("v.post_layernorm.weight");
    m.post_layernorm_b = get("v.post_layernorm.bias");
    if (m.position_embed_w) {
        m.vhp.has_position_embed = true;
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  vision: has learned position embeddings\n");
        }
    }
    ctx.paddle_interp_pos = false;
    ctx.paddle_exact_ops = m.packing_pos_embed_w && paddle_gate(ctx, "CRISPEMBED_PADDLEOCR_VL_EXACT_OPS");
    if (m.packing_pos_embed_w && m.position_embed_w &&
        !core_env::explicitly_off("CRISPEMBED_PADDLEOCR_VL_INTERP_POS")) {
        const int64_t rows = m.position_embed_w->ne[1];
        const int64_t side = (int64_t)std::llround(std::sqrt((double)rows));
        if (side * side == rows && m.position_embed_w->ne[0] == (int64_t)m.vhp.hidden_size) {
            ctx.paddle_interp_pos = true;
            if (ctx.verbosity >= 1)
                fprintf(stderr, "  vision: PaddleOCR-VL interpolated %lldx%lld position embedding\n", (long long)side,
                        (long long)side);
        } else {
            fprintf(stderr, "qwen2vl_ocr: CRISPEMBED_PADDLEOCR_VL_INTERP_POS ignored: position table is not square\n");
        }
    }

    m.vis_blocks.resize(m.vhp.depth);
    for (uint32_t i = 0; i < m.vhp.depth; i++) {
        auto & blk = m.vis_blocks[i];
        std::string p = "v.blk." + std::to_string(i) + ".";
        // Norms: CrispEmbed "norm1" vs llama.cpp mmproj "ln1"
        blk.norm1_w = get2(p + "norm1.weight", p + "ln1.weight");
        blk.norm1_b = get2(p + "norm1.bias", p + "ln1.bias");
        blk.norm2_w = get2(p + "norm2.weight", p + "ln2.weight");
        blk.norm2_b = get2(p + "norm2.bias", p + "ln2.bias");
        // Attention: fused QKV (underscore or dot notation) or separate Q/K/V
        blk.qkv_w = get2(p + "attn_qkv.weight", p + "attn.qkv.weight");
        blk.qkv_b = get2(p + "attn_qkv.bias", p + "attn.qkv.bias");
        blk.q_w = get2(p + "attn_q.weight", p + "attn.q.weight");
        blk.q_b = get2(p + "attn_q.bias", p + "attn.q.bias");
        blk.k_w = get2(p + "attn_k.weight", p + "attn.k.weight");
        blk.k_b = get2(p + "attn_k.bias", p + "attn.k.bias");
        blk.v_w = get2(p + "attn_v.weight", p + "attn.v.weight");
        blk.v_b = get2(p + "attn_v.bias", p + "attn.v.bias");
        blk.proj_w = get(p + "attn_proj.weight");
        if (!blk.proj_w) blk.proj_w = get2(p + "attn_out.weight", p + "attn.proj.weight");
        blk.proj_b = get(p + "attn_proj.bias");
        if (!blk.proj_b) blk.proj_b = get2(p + "attn_out.bias", p + "attn.proj.bias");
        // SwiGLU FFN (Qwen2.5-VL) — underscore or dot notation
        blk.ffn_gate_w = get2(p + "ffn_gate.weight", p + "ffn.gate.weight");
        blk.ffn_gate_b = get2(p + "ffn_gate.bias", p + "ffn.gate.bias");
        blk.ffn_up_w = get2(p + "ffn_up.weight", p + "ffn.up.weight");
        blk.ffn_up_b = get2(p + "ffn_up.bias", p + "ffn.up.bias");
        blk.ffn_down_w = get2(p + "ffn_down.weight", p + "ffn.down.weight");
        blk.ffn_down_b = get2(p + "ffn_down.bias", p + "ffn.down.bias");
        // GELU fc1/fc2 FFN (Qwen2-VL / Qwen3-VL) — underscore or dot notation
        blk.ffn_fc1_w = get2(p + "ffn_fc1.weight", p + "ffn.fc1.weight");
        blk.ffn_fc1_b = get2(p + "ffn_fc1.bias", p + "ffn.fc1.bias");
        blk.ffn_fc2_w = get2(p + "ffn_fc2.weight", p + "ffn.fc2.weight");
        blk.ffn_fc2_b = get2(p + "ffn_fc2.bias", p + "ffn.fc2.bias");
        // mmproj or dot-notation ffn_up/ffn_down used for GELU — map to fc1/fc2.
        // llama.cpp's qwen2vl mmproj INVERTS the ffn_up/ffn_down naming vs the
        // fc1/fc2 projection direction (ffn_down.bias=[intermediate]=fc1,
        // ffn_up.bias=[hidden]=fc2), so map by the actual output dim (bias/weight
        // size): fc1 = hidden→intermediate (larger output), fc2 the reverse.
        if (!blk.ffn_fc1_w && !blk.ffn_gate_w && blk.ffn_up_w) {
            int64_t up_out = blk.ffn_up_b ? blk.ffn_up_b->ne[0] : blk.ffn_up_w->ne[1];
            int64_t dn_out = blk.ffn_down_b ? blk.ffn_down_b->ne[0] : blk.ffn_down_w->ne[1];
            bool up_is_fc1 = (up_out >= dn_out); // fc1 has the larger (intermediate) output
            blk.ffn_fc1_w = up_is_fc1 ? blk.ffn_up_w : blk.ffn_down_w;
            blk.ffn_fc1_b = up_is_fc1 ? blk.ffn_up_b : blk.ffn_down_b;
            blk.ffn_fc2_w = up_is_fc1 ? blk.ffn_down_w : blk.ffn_up_w;
            blk.ffn_fc2_b = up_is_fc1 ? blk.ffn_down_b : blk.ffn_up_b;
        }
    }

    // Auto-detect Qwen2-VL vs Qwen2.5-VL from loaded weights:
    // Qwen2-VL has norm bias + fc1/fc2; Qwen2.5-VL has no norm bias +
    // gate/up/down
    if (m.vhp.depth > 0 && m.vis_blocks[0].norm1_b != nullptr) {
        m.vhp.is_qwen2_vl = true;
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  vision variant: Qwen2-VL (LayerNorm, GELU fc1/fc2)\n");
        }
    } else {
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  vision variant: Qwen2.5-VL (RMSNorm, SwiGLU)\n");
        }
    }

    // Merger post-norm: CrispEmbed "v.merger.norm" vs llama.cpp mmproj "v.post_ln".
    m.merger.norm_w = get2("v.merger.norm.weight", "v.post_ln.weight");
    m.merger.norm_b = get2("v.merger.norm.bias", "v.post_ln.bias");
    m.merger.fc1_w = get2("v.merger.fc1.weight", "mm.0.weight");
    if (!m.merger.fc1_w) m.merger.fc1_w = get("v.merger.linear_fc1.weight");
    m.merger.fc1_b = get2("v.merger.fc1.bias", "mm.0.bias");
    if (!m.merger.fc1_b) m.merger.fc1_b = get("v.merger.linear_fc1.bias");
    m.merger.fc2_w = get2("v.merger.fc2.weight", "mm.2.weight");
    if (!m.merger.fc2_w) m.merger.fc2_w = get("v.merger.linear_fc2.weight");
    m.merger.fc2_b = get2("v.merger.fc2.bias", "mm.2.bias");
    if (!m.merger.fc2_b) m.merger.fc2_b = get("v.merger.linear_fc2.bias");

    // Qwen3-VL: deepstack mergers
    if (!m.vhp.deepstack_indexes.empty()) {
        int n_ds = (int)m.vhp.deepstack_indexes.size();
        m.deepstack_mergers.resize(n_ds);
        for (int ds = 0; ds < n_ds; ds++) {
            auto & dm = m.deepstack_mergers[ds];
            std::string dp = "v.deepstack." + std::to_string(ds) + ".";
            std::string dp2 = "v.deepstack_merger_list." + std::to_string(ds) + ".";
            dm.norm_w = get2(dp + "norm.weight", dp2 + "norm.weight");
            dm.norm_b = get2(dp + "norm.bias", dp2 + "norm.bias");
            dm.fc1_w = get2(dp + "fc1.weight", dp2 + "linear_fc1.weight");
            dm.fc1_b = get2(dp + "fc1.bias", dp2 + "linear_fc1.bias");
            dm.fc2_w = get2(dp + "fc2.weight", dp2 + "linear_fc2.weight");
            dm.fc2_b = get2(dp + "fc2.bias", dp2 + "linear_fc2.bias");
        }
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  deepstack: %d mergers at layers [", n_ds);
            for (int i = 0; i < n_ds; i++) fprintf(stderr, "%s%d", i ? "," : "", m.vhp.deepstack_indexes[i]);
            fprintf(stderr, "]\n");
        }
    }

    // LLM decoder (CrispEmbed "l.blk.*" or llama.cpp "blk.*")
    m.embed_tokens = get2("l.embed_tokens.weight", "token_embd.weight");
    if (!m.embed_tokens) m.embed_tokens = get("llm.embed.weight");

    m.llm_layers.resize(m.lhp.num_hidden_layers);
    for (uint32_t i = 0; i < m.lhp.num_hidden_layers; i++) {
        auto & ly = m.llm_layers[i];
        std::string p1 = "l.blk." + std::to_string(i) + "."; // CrispEmbed
        std::string p2 = "blk." + std::to_string(i) + ".";   // llama.cpp
        ly.attn_norm_w = get2(p1 + "attn_norm.weight", p2 + "attn_norm.weight");
        ly.ffn_norm_w = get2(p1 + "ffn_norm.weight", p2 + "ffn_norm.weight");
        ly.q_w = get2(p1 + "attn_q.weight", p2 + "attn_q.weight");
        ly.q_b = get2(p1 + "attn_q.bias", p2 + "attn_q.bias");
        ly.k_w = get2(p1 + "attn_k.weight", p2 + "attn_k.weight");
        ly.k_b = get2(p1 + "attn_k.bias", p2 + "attn_k.bias");
        ly.v_w = get2(p1 + "attn_v.weight", p2 + "attn_v.weight");
        ly.v_b = get2(p1 + "attn_v.bias", p2 + "attn_v.bias");
        ly.o_w = get2(p1 + "attn_o.weight", p2 + "attn_output.weight");
        ly.o_b = get2(p1 + "attn_o.bias", p2 + "attn_output.bias");
        ly.ffn_gate_w = get2(p1 + "ffn_gate.weight", p2 + "ffn_gate.weight");
        ly.ffn_up_w = get2(p1 + "ffn_up.weight", p2 + "ffn_up.weight");
        ly.ffn_down_w = get2(p1 + "ffn_down.weight", p2 + "ffn_down.weight");

        // Qwen3-VL: QK norms (try both naming conventions)
        std::string p3 = "llm.blk." + std::to_string(i) + ".";
        ly.q_norm_w = get(p1 + "attn_q_norm.weight");
        if (!ly.q_norm_w) ly.q_norm_w = get(p3 + "attn.q_norm.weight");
        ly.k_norm_w = get(p1 + "attn_k_norm.weight");
        if (!ly.k_norm_w) ly.k_norm_w = get(p3 + "attn.k_norm.weight");

        // Also try qwen3vl naming for Q/K/V/O if CrispEmbed/llama.cpp names not
        // found
        if (!ly.q_w) ly.q_w = get(p3 + "attn.q.weight");
        if (!ly.k_w) ly.k_w = get(p3 + "attn.k.weight");
        if (!ly.v_w) ly.v_w = get(p3 + "attn.v.weight");
        if (!ly.o_w) ly.o_w = get(p3 + "attn.o.weight");
        if (!ly.o_b) ly.o_b = get(p3 + "attn.o.bias");
        if (!ly.attn_norm_w) ly.attn_norm_w = get(p3 + "norm1.weight");
        if (!ly.ffn_norm_w) ly.ffn_norm_w = get(p3 + "norm2.weight");
        if (!ly.ffn_gate_w) ly.ffn_gate_w = get(p3 + "ffn.gate.weight");
        if (!ly.ffn_up_w) ly.ffn_up_w = get(p3 + "ffn.up.weight");
        if (!ly.ffn_down_w) ly.ffn_down_w = get(p3 + "ffn.down.weight");
    }

    m.output_norm_w = get2("l.output_norm.weight", "output_norm.weight");
    if (!m.output_norm_w) m.output_norm_w = get("llm.norm.weight");
    m.lm_head_w = get2("l.lm_head.weight", "output.weight");
    if (!m.lm_head_w) m.lm_head_w = get("llm.lm_head.weight");
    if (!m.lm_head_w) m.lm_head_w = get("llm.embed.weight"); // tied
    // llama.cpp-native tied models (e.g. Qwen2-VL-2B): no output.weight, tie to
    // the token embedding.
    if (!m.lm_head_w) m.lm_head_w = m.embed_tokens;

    // Some GGUF converters store every 2-D weight in PyTorch (out, in) row-major
    // order instead of ggml's (in, out) convention. ggml_mul_mat(W, x) requires
    // W->ne[0] == x->ne[0] (the contraction dim), so a weight with ne[0]=out
    // would fail the ggml_can_mul_mat assertion. Swapping ne[0]<->ne[1] and
    // recalculating nb fixes this: the byte offset of element [k,m] is
    // (k + m*ne[0])*nb[0], which equals the C-order offset (m*old_ne[0]+k)*nb[0]
    // — same value. For quantised dtypes, ggml quantises along ne[0] and PyTorch
    // quantises along dim=-1 (in-features), so after the swap the Q-blocks are
    // also correctly aligned. Square tensors (ne[0]==ne[1]) are no-ops.
    // GELU fc1/fc2 can alias up/down in older FireRed files. Swapping the
    // same tensor twice leaves its output dimension on the contraction axis.
    std::unordered_set<ggml_tensor *> fixed_ne;
    auto fix_ne = [&fixed_ne](ggml_tensor * t) {
        if (!t || ggml_n_dims(t) != 2 || t->ne[0] == t->ne[1]) return;
        if (!fixed_ne.insert(t).second) return;
        std::swap(t->ne[0], t->ne[1]);
        t->nb[1] = t->nb[0] * (t->ne[0] / ggml_blck_size(t->type));
        t->nb[2] = t->nb[1] * t->ne[1];
        t->nb[3] = t->nb[2];
    };

    // Vision blocks: detect by qkv_w.ne[0]. Correct (CrispEmbed): ne[0]=H.
    // Wrong order: ne[0]=3*H (fused QKV stored out-first).
    const int64_t H = (int64_t)m.vhp.hidden_size;
    if (!ctx.is_teleocr && H > 0 && m.vhp.depth > 0 && m.vis_blocks[0].qkv_w && m.vis_blocks[0].qkv_w->ne[0] != H) {
        if (ctx.verbosity >= 1) fprintf(stderr, "  vision: fixing transposed weights (PyTorch→ggml)\n");
        for (uint32_t i = 0; i < m.vhp.depth; i++) {
            auto & blk = m.vis_blocks[i];
            fix_ne(blk.qkv_w);
            fix_ne(blk.q_w);
            fix_ne(blk.k_w);
            fix_ne(blk.v_w);
            fix_ne(blk.proj_w);
            fix_ne(blk.ffn_gate_w);
            fix_ne(blk.ffn_up_w);
            fix_ne(blk.ffn_down_w);
            fix_ne(blk.ffn_fc1_w);
            fix_ne(blk.ffn_fc2_w);
        }
        // patch_embed_w already re-shaped 4D→2D with correct (flat_in, out) order.
        if (m.position_embed_w && m.position_embed_w->ne[0] != H && m.position_embed_w->ne[1] == H)
            fix_ne(m.position_embed_w);
        fix_ne(m.merger.fc1_w);
        fix_ne(m.merger.fc2_w);
        for (auto & dm : m.deepstack_mergers) {
            fix_ne(dm.fc1_w);
            fix_ne(dm.fc2_w);
        }
    }

    // LLM layers: detect by ffn_gate_w.ne[0]. Correct: ne[0]=D. Wrong: ne[0]=inter.
    const int64_t D = (int64_t)m.lhp.hidden_size;
    if (!ctx.is_teleocr && D > 0 && m.lhp.num_hidden_layers > 0 && m.llm_layers[0].ffn_gate_w &&
        m.llm_layers[0].ffn_gate_w->ne[0] != D) {
        if (ctx.verbosity >= 1) fprintf(stderr, "  llm: fixing transposed weights (PyTorch→ggml)\n");
        for (uint32_t i = 0; i < m.lhp.num_hidden_layers; i++) {
            auto & ly = m.llm_layers[i];
            fix_ne(ly.q_w);
            fix_ne(ly.k_w);
            fix_ne(ly.v_w);
            fix_ne(ly.o_w);
            fix_ne(ly.ffn_gate_w);
            fix_ne(ly.ffn_up_w);
            fix_ne(ly.ffn_down_w);
        }
        fix_ne(m.embed_tokens);
        if (m.lm_head_w && m.lm_head_w != m.embed_tokens) fix_ne(m.lm_head_w);
    }

    // Derive per-head dim from the q_proj output width when the GGUF omits an
    // explicit head_dim/key_length key. After fix_ne, q_w is (in=hidden, out) so
    // ne[1] is the total query width = num_attention_heads * head_dim. ERNIE-4.5
    // (PaddleOCR-VL) has head_dim=128 while hidden/heads=64 — assuming the latter
    // reshapes the wrong element count and crashes (SIGSEGV in Release, a reshape
    // assert in a debug build).
    if (m.lhp.head_dim == 0 && m.lhp.num_hidden_layers > 0 && m.llm_layers[0].q_w && m.lhp.num_attention_heads > 0) {
        m.lhp.head_dim = (uint32_t)(m.llm_layers[0].q_w->ne[1] / (int64_t)m.lhp.num_attention_heads);
    }
    if (m.lhp.head_dim == 0) m.lhp.head_dim = m.lhp.hidden_size / m.lhp.num_attention_heads;

    if (ctx.is_mineru25_pro) {
        // Vectors (norms/biases) must stay float; weight matrices may also be
        // crispembed-quantize outputs, which only ever feed mul_mat/get_rows.
        auto shape = [](const ggml_tensor * t, int64_t x, int64_t y = 1) {
            const bool type_ok =
                t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || (y > 1 && ggml_is_quantized(t->type)));
            return type_ok && t->ne[0] == x && t->ne[1] == y && t->ne[2] == 1 && t->ne[3] == 1;
        };
        bool valid = m.vhp.is_qwen2_vl && !m.patch_embed_b && !m.position_embed_w &&
                     shape(m.patch_embed_w, 1176, 1280) && shape(m.embed_tokens, 896, 151936) &&
                     shape(m.output_norm_w, 896) && m.lm_head_w == m.embed_tokens && m.lhp.head_dim == 64 &&
                     shape(m.merger.norm_w, 1280) && shape(m.merger.norm_b, 1280) &&
                     shape(m.merger.fc1_w, 5120, 5120) && shape(m.merger.fc1_b, 5120) &&
                     shape(m.merger.fc2_w, 5120, 896) && shape(m.merger.fc2_b, 896);
        for (const auto & b : m.vis_blocks) {
            valid = valid && shape(b.norm1_w, 1280) && shape(b.norm1_b, 1280) && shape(b.norm2_w, 1280) &&
                    shape(b.norm2_b, 1280) && shape(b.qkv_w, 1280, 3840) && shape(b.qkv_b, 3840) &&
                    shape(b.proj_w, 1280, 1280) && shape(b.proj_b, 1280) && shape(b.ffn_fc1_w, 1280, 5120) &&
                    shape(b.ffn_fc1_b, 5120) && shape(b.ffn_fc2_w, 5120, 1280) && shape(b.ffn_fc2_b, 1280) &&
                    !b.ffn_gate_w;
        }
        for (const auto & l : m.llm_layers) {
            valid = valid && shape(l.attn_norm_w, 896) && shape(l.ffn_norm_w, 896) && shape(l.q_w, 896, 896) &&
                    shape(l.q_b, 896) && shape(l.k_w, 896, 128) && shape(l.k_b, 128) && shape(l.v_w, 896, 128) &&
                    shape(l.v_b, 128) && shape(l.o_w, 896, 896) && !l.o_b && shape(l.ffn_gate_w, 896, 4864) &&
                    shape(l.ffn_up_w, 896, 4864) && shape(l.ffn_down_w, 4864, 896) && !l.q_norm_w && !l.k_norm_w;
        }
        if (!valid) {
            fprintf(stderr, "qwen2vl_ocr: missing or incompatible MinerU tensors\n");
            return false;
        }
    }

    return true;
}

bool validate_teleocr_tensors(const context & ctx) {
    const auto & m = ctx.m;
    auto shape = [](const ggml_tensor * t, int64_t n0, int64_t n1 = 1) {
        return t && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) &&
               teleocr_tensor_type_supported(t->type, t->ne);
    };
    bool valid = shape(m.patch_embed_w, 1176, 1280) && !m.patch_embed_b && !m.position_embed_w &&
                 !m.packing_pos_embed_w && !m.post_layernorm_w && !m.vhp.is_qwen2_vl && shape(m.merger.norm_w, 1280) &&
                 !m.merger.norm_b && shape(m.merger.fc1_w, 5120, 5120) && shape(m.merger.fc1_b, 5120) &&
                 shape(m.merger.fc2_w, 5120, 1024) && shape(m.merger.fc2_b, 1024) &&
                 shape(m.embed_tokens, 1024, 151936) && shape(m.output_norm_w, 1024) &&
                 shape(m.lm_head_w, 1024, 151936);
    for (const auto & b : m.vis_blocks) {
        valid &= shape(b.norm1_w, 1280) && !b.norm1_b && shape(b.norm2_w, 1280) && !b.norm2_b &&
                 shape(b.qkv_w, 1280, 3840) && shape(b.qkv_b, 3840) && shape(b.proj_w, 1280, 1280) &&
                 shape(b.proj_b, 1280) && shape(b.ffn_gate_w, 1280, 3420) && shape(b.ffn_gate_b, 3420) &&
                 shape(b.ffn_up_w, 1280, 3420) && shape(b.ffn_up_b, 3420) && shape(b.ffn_down_w, 3420, 1280) &&
                 shape(b.ffn_down_b, 1280);
    }
    for (const auto & l : m.llm_layers) {
        valid &= shape(l.attn_norm_w, 1024) && shape(l.ffn_norm_w, 1024) && shape(l.q_w, 1024, 2048) &&
                 shape(l.k_w, 1024, 1024) && shape(l.v_w, 1024, 1024) && shape(l.o_w, 2048, 1024) && !l.q_b && !l.k_b &&
                 !l.v_b && !l.o_b && shape(l.q_norm_w, 128) && shape(l.k_norm_w, 128) &&
                 shape(l.ffn_gate_w, 1024, 3072) && shape(l.ffn_up_w, 1024, 3072) && shape(l.ffn_down_w, 3072, 1024);
    }
    if (!valid) fprintf(stderr, "TeleOCR: missing tensor or incompatible tensor shape\n");
    return valid;
}

// ── 2D RoPE computation (host-side) ──────────────────────────────────

struct host_rope {
    std::vector<float> cos_buf; // (n_patches, head_dim)
    std::vector<float> sin_buf; // (n_patches, head_dim)
};

void compute_vision_rope(host_rope & out, const int32_t * grid_thw, int n_patches, int head_dim, int spatial_merge = 1,
                         bool merge_order = false, float theta = 10000.0f) {
    out.cos_buf.resize((size_t)n_patches * head_dim);
    out.sin_buf.resize((size_t)n_patches * head_dim);

    // VisionRotaryEmbedding is built with dim = head_dim/2 (see blueprint:
    // self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)). Its inv_freq
    // is 1/theta^(arange(0,dim,2)/dim) → exponent 2j/(head_dim/2), NOT
    // 2j/head_dim.
    const int quart = head_dim / 4;
    const float rot_dim = (float)(head_dim / 2);
    std::vector<float> inv_freq(quart);
    for (int j = 0; j < quart; j++) {
        inv_freq[j] = 1.0f / std::pow(theta, (float)(2 * j) / rot_dim);
    }

    int t = grid_thw[0], h = grid_thw[1], w = grid_thw[2];
    int tok = 0;
    auto fill_one = [&](int row, int col) {
        float * cr = out.cos_buf.data() + (size_t)tok * head_dim;
        float * sr = out.sin_buf.data() + (size_t)tok * head_dim;
        for (int j = 0; j < quart; j++) {
            float vr = (float)row * inv_freq[j];
            float vc = (float)col * inv_freq[j];
            cr[j] = std::cos(vr);
            sr[j] = std::sin(vr);
            cr[j + quart] = std::cos(vc);
            sr[j + quart] = std::sin(vc);
            cr[j + 2 * quart] = std::cos(vr);
            sr[j + 2 * quart] = std::sin(vr);
            cr[j + 3 * quart] = std::cos(vc);
            sr[j + 3 * quart] = std::sin(vc);
        }
        tok++;
    };

    for (int f = 0; f < t; f++) {
        if (merge_order && spatial_merge > 1) {
            for (int mh = 0; mh < h / spatial_merge; mh++) {
                for (int mw = 0; mw < w / spatial_merge; mw++) {
                    for (int ir = 0; ir < spatial_merge; ir++) {
                        for (int ic = 0; ic < spatial_merge; ic++) {
                            fill_one(mh * spatial_merge + ir, mw * spatial_merge + ic);
                        }
                    }
                }
            }
        } else {
            for (int row = 0; row < h; row++) {
                for (int col = 0; col < w; col++) {
                    fill_one(row, col);
                }
            }
        }
    }
}

// ── Vision encoder graph ─────────────────────────────────────────────

// Qwen2.5-VL alternates windowed and full attention in the ViT: only the
// blocks in fullatt_block_indexes attend globally; the rest attend within
// square windows of window_size pixels (= window_size/patch_size patches per
// side). Qwen2-VL and PaddleOCR-VL are full-attention (is_qwen2_vl); Qwen3-VL
// dropped window attention (deepstack). Gate purely on architecture so a
// missing gguf field can't silently disable it for a real Qwen2.5-VL model.
bool vision_uses_window(const vision_hparams & vhp) {
    if (core_env::on("QWEN2VL_OCR_NO_WINDOW")) return false;
    return !vhp.is_qwen2_vl && vhp.deepstack_indexes.empty() && !vhp.fullatt_block_indexes.empty() &&
           vhp.window_size > 0;
}

// Per-patch window id (raster grid). Two patches attend to each other in a
// windowed block iff they share a window id. Patches are stored in merge-block
// order, so patch p belongs to merged unit p/merge² whose raster (row,col) is
// (u/llm_w, u%llm_w); the window is that unit's (row,col) divided by the window
// size measured in merged units. Frames never share a window.
void compute_window_ids(const int32_t * grid_thw, int merge, int patch_size, int window_size,
                        std::vector<int32_t> & win_id) {
    const int t = grid_thw[0], gh = grid_thw[1], gw = grid_thw[2];
    const int llm_w = gw / merge;
    // window_size is in pixels; convert to merged units.
    const int win_merged = std::max(1, window_size / patch_size / merge);
    const int nww = (llm_w + win_merged - 1) / win_merged;
    const int units_per_frame = (gh / merge) * (gw / merge);
    win_id.resize((size_t)t * gh * gw);
    int p = 0;
    for (int f = 0; f < t; f++) {
        for (int u = 0; u < units_per_frame; u++) {
            const int r = u / llm_w, c = u % llm_w;
            const int wid = f * 1000000 + (r / win_merged) * nww + (c / win_merged);
            for (int k = 0; k < merge * merge; k++) win_id[p++] = wid;
        }
    }
}

// TeleOCR preserves the reference's window ordering, then batches windows
// with equal lengths. Attention work and scratch are proportional to N*64,
// rather than allocating an N*N mask for every local-attention block.
struct teleocr_window_plan {
    std::vector<int32_t> patches;
    std::vector<int32_t> units;
    std::map<int, std::vector<int32_t>> groups;
    std::vector<int32_t> restore;
};

teleocr_window_plan make_teleocr_window_plan(const int32_t * grid, const vision_hparams & vhp) {
    teleocr_window_plan plan;
    const int merge = (int)vhp.spatial_merge_size;
    const int unit = merge * merge;
    const int h = grid[1] / merge, w = grid[2] / merge;
    const int win = std::max(1, (int)vhp.window_size / (int)vhp.spatial_patch_size / merge);
    for (int y = 0; y < h; y += win) {
        for (int x = 0; x < w; x += win) {
            const int start = (int)plan.patches.size();
            for (int yy = y; yy < std::min(h, y + win); ++yy) {
                for (int xx = x; xx < std::min(w, x + win); ++xx) {
                    const int u = yy * w + xx;
                    plan.units.push_back(u);
                    for (int k = 0; k < unit; ++k) plan.patches.push_back(u * unit + k);
                }
            }
            const int length = (int)plan.patches.size() - start;
            auto & group = plan.groups[length];
            for (int p = start; p < start + length; ++p) group.push_back(p);
        }
    }
    plan.restore.resize(plan.patches.size());
    int grouped = 0;
    for (const auto & group : plan.groups) {
        for (int index : group.second) plan.restore[index] = grouped++;
    }
    return plan;
}

// Windowed vision blocks run window by window with flash attention, on patches
// reordered into window order as the reference does. The dense path builds an
// (N, N) mask and an (N, N, heads) score matrix for every windowed block, several
// GB on a full page. Single images only; CRISPEMBED_QWEN2VL_WINDOW_MASK=1 keeps
// the dense masked path for A/B comparisons.
bool vision_windows_by_plan(const context & ctx, const int32_t * grid_thw) {
    if (ctx.is_teleocr) return true;
    return vision_uses_window(ctx.m.vhp) && grid_thw[0] == 1 && !core_env::on("CRISPEMBED_QWEN2VL_WINDOW_MASK");
}

struct vision_graph_result {
    ggml_cgraph * gf = nullptr;
    ggml_context * owner = nullptr;
    ggml_tensor * output = nullptr;
    int h_patches = 0;
    int w_patches = 0;
};

vision_graph_result build_vision_graph(context & ctx, int n_patches, const int32_t * grid_thw, int batch) {
    const auto & vhp = ctx.m.vhp;
    const int H = (int)vhp.hidden_size;
    const int n_heads = (int)vhp.num_heads;
    const int head_dim = H / n_heads;
    const int merge = (int)vhp.spatial_merge_size;
    const int merge_unit = merge * merge;
    const int merger_in_dim = H * merge_unit;
    const int patch_flat_dim =
        (int)vhp.in_channels * (int)vhp.temporal_patch_size * (int)vhp.spatial_patch_size * (int)vhp.spatial_patch_size;

    const int h_patches = grid_thw[1];
    const int w_patches = grid_thw[2];
    const int n_merged = (h_patches / merge) * (w_patches / merge);

    ggml_init_params ip{
        ctx.compute_meta.size(),
        ctx.compute_meta.data(),
        /*no_alloc=*/true,
    };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // ── Inputs ──
    ggml_tensor * pixel_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, patch_flat_dim, n_patches);
    ggml_set_name(pixel_in, "pixel_in");
    ggml_set_input(pixel_in);

    // RoPE cos/sin: (head_dim, 1, n_patches) — broadcasts over n_heads
    ggml_tensor * cos_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, head_dim, 1, n_patches);
    ggml_tensor * sin_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, head_dim, 1, n_patches);
    ggml_set_name(cos_in, "cos_in");
    ggml_set_input(cos_in);
    ggml_set_name(sin_in, "sin_in");
    ggml_set_input(sin_in);

    // Windowed attention (Qwen2.5-VL): a (n_patches, n_patches) additive mask
    // (0 within a window, -inf across windows), applied on non-fullatt blocks.
    const bool use_window = ctx.is_teleocr || vision_uses_window(vhp);
    const bool by_plan = vision_windows_by_plan(ctx, grid_thw);
    // TeleOCR keeps its qualified flash path; other windowed models use F32
    // attention per window unless CRISPEMBED_QWEN2VL_WINDOW_FLASH=1.
    const bool window_flash = ctx.is_teleocr || core_env::on("CRISPEMBED_QWEN2VL_WINDOW_FLASH");
    std::unordered_set<int> fullatt(vhp.fullatt_block_indexes.begin(), vhp.fullatt_block_indexes.end());
    ggml_tensor * window_mask = nullptr;
    teleocr_window_plan window_plan;
    std::map<int, ggml_tensor *> window_groups;
    ggml_tensor * window_restore = nullptr;
    if (by_plan) {
        window_plan = make_teleocr_window_plan(grid_thw, vhp);
        for (const auto & group : window_plan.groups) {
            ggml_tensor * indices = ggml_new_tensor_1d(g, GGML_TYPE_I32, (int64_t)group.second.size());
            const std::string name = "teleocr_window_" + std::to_string(group.first);
            ggml_set_name(indices, name.c_str());
            ggml_set_input(indices);
            window_groups.emplace(group.first, indices);
        }
        window_restore = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_patches);
        ggml_set_name(window_restore, "teleocr_window_restore");
        ggml_set_input(window_restore);
    } else if (use_window) {
        window_mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, n_patches, n_patches);
        ggml_set_name(window_mask, "window_mask");
        ggml_set_input(window_mask);
    }

    // ── Patch embedding ──
    // Use model tensor directly — no reshape (already ne=(patch_flat_dim, H))
    ggml_tensor * x = model_matmul(ctx, g, ctx.m.patch_embed_w, pixel_in);
    if (ctx.m.patch_embed_b) {
        x = ggml_add(g, x, ctx.m.patch_embed_b);
    }

    // PaddleOCR-VL legacy path: packing position embeddings (direct lookup).
    // The upstream path (paddle_interp_pos) feeds pos_embed_in below.
    if (ctx.m.packing_pos_embed_w && !ctx.paddle_interp_pos) {
        ggml_tensor * pos_ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_patches);
        ggml_set_name(pos_ids, "packing_pos_ids");
        ggml_set_input(pos_ids);
        ggml_tensor * pos_emb = ggml_get_rows(g, ctx.m.packing_pos_embed_w, pos_ids);
        x = ggml_add(g, x, pos_emb);
    }

    // Qwen3-VL: add bilinear-interpolated position embeddings (pre-computed on
    // CPU)
    if (ctx.m.position_embed_w && (!ctx.m.packing_pos_embed_w || ctx.paddle_interp_pos)) {
        ggml_tensor * pos_embed_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, H, n_patches);
        ggml_set_name(pos_embed_in, "pos_embed_in");
        ggml_set_input(pos_embed_in);
        x = ggml_add(g, x, pos_embed_in);
    }

    ggml_set_name(x, "patch_embed_out");
    if (observing(ctx)) ggml_set_output(x);
    if (by_plan) {
        ggml_tensor * order = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_patches);
        ggml_set_name(order, "teleocr_patch_order");
        ggml_set_input(order);
        x = ggml_get_rows(g, x, order);
    }

    // ── RMSNorm helper ──
    auto rmsnorm = [&](ggml_tensor * t, ggml_tensor * w) -> ggml_tensor * {
        ggml_tensor * y = ggml_rms_norm(g, t, 1e-6f);
        return ggml_mul(g, y, w);
    };

    // ── Rotate-half RoPE (matches bidirlm_vision.cpp) ──
    // Standard neghalf: result = x * cos + rotate_half(x) * sin
    // where rotate_half(x) = [-x[half:], x[:half]]
    auto apply_rope = [&](ggml_tensor * t) -> ggml_tensor * {
        // t: (head_dim, n_heads, n_patches), contiguous
        // cos_in/sin_in: (head_dim, n_patches)
        int half = head_dim / 2;
        ggml_tensor * h1 = ggml_view_3d(g, t, half, n_heads, n_patches, t->nb[1], t->nb[2], 0);
        ggml_tensor * h2 = ggml_view_3d(g, t, half, n_heads, n_patches, t->nb[1], t->nb[2], (size_t)half * t->nb[0]);
        ggml_tensor * h2_neg = ggml_scale(g, ggml_cont(g, h2), -1.0f);
        ggml_tensor * rot = ggml_concat(g, h2_neg, ggml_cont(g, h1), 0);
        return ggml_add(g, ggml_mul(g, t, cos_in), ggml_mul(g, rot, sin_in));
    };

    // ── Norm helper (variant-aware) ──
    const bool is_qwen2 = vhp.is_qwen2_vl;
    auto vnorm = [&](ggml_tensor * t, ggml_tensor * w, ggml_tensor * b) -> ggml_tensor * {
        if (b) {
            // LayerNorm (Qwen2-VL)
            ggml_tensor * y = ggml_norm(g, t, 1e-6f);
            y = ggml_mul(g, y, w);
            return ggml_add(g, y, b);
        } else {
            // RMSNorm (Qwen2.5-VL)
            return rmsnorm(t, w);
        }
    };

    // ── ViT blocks ──
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);
    auto mark_fine_tensor = [&](ggml_tensor * t, const char * layer, const char * suffix) {
        if (!ctx.fine_stage_observer || !t) return;
        char fine_name[96];
        std::snprintf(fine_name, sizeof(fine_name), "%s.%s", layer, suffix);
        ggml_set_name(t, fine_name);
        ggml_set_output(t);
    };

    for (uint32_t il = 0; il < vhp.depth; il++) {
        const auto & blk = ctx.m.vis_blocks[il];
        ggml_tensor * residual = x;

        // Pre-attn norm (LayerNorm or RMSNorm)
        ggml_tensor * y = vnorm(x, blk.norm1_w, blk.norm1_b);
        char vis_layer_name[64];
        std::snprintf(vis_layer_name, sizeof(vis_layer_name), "vis_layer_%u", il);
        mark_fine_tensor(y, vis_layer_name, "norm1");

        // QKV: fused (CrispEmbed/Qwen2.5-VL) or separate (llama.cpp mmproj)
        ggml_tensor *Q, *K, *V;
        if (blk.qkv_w) {
            ggml_tensor * qkv = model_matmul(ctx, g, blk.qkv_w, y);
            if (blk.qkv_b) qkv = ggml_add(g, qkv, blk.qkv_b);
            mark_fine_tensor(qkv, vis_layer_name, "qkv");
            qkv = ggml_reshape_4d(g, qkv, head_dim, n_heads, 3, n_patches);
            Q = ggml_view_3d(g, qkv, head_dim, n_heads, n_patches, qkv->nb[1], qkv->nb[3], 0 * qkv->nb[2]);
            K = ggml_view_3d(g, qkv, head_dim, n_heads, n_patches, qkv->nb[1], qkv->nb[3], 1 * qkv->nb[2]);
            V = ggml_view_3d(g, qkv, head_dim, n_heads, n_patches, qkv->nb[1], qkv->nb[3], 2 * qkv->nb[2]);
        } else {
            // Separate Q/K/V (llama.cpp mmproj)
            Q = model_matmul(ctx, g, blk.q_w, y);
            if (blk.q_b) Q = ggml_add(g, Q, blk.q_b);
            K = model_matmul(ctx, g, blk.k_w, y);
            if (blk.k_b) K = ggml_add(g, K, blk.k_b);
            V = model_matmul(ctx, g, blk.v_w, y);
            if (blk.v_b) V = ggml_add(g, V, blk.v_b);
            Q = ggml_reshape_3d(g, Q, head_dim, n_heads, n_patches);
            K = ggml_reshape_3d(g, K, head_dim, n_heads, n_patches);
            V = ggml_reshape_3d(g, V, head_dim, n_heads, n_patches);
        }
        Q = ggml_cont(g, Q);
        K = ggml_cont(g, K);
        V = ggml_cont(g, V);

        // Apply 2D RoPE
        Q = apply_rope(Q);
        K = apply_rope(K);

        // Permute to (head_dim, n_patches, n_heads) for attention
        // A batch of independent images with an identical patch grid.
        // Flattening is safe for pointwise and projection operators only.
        // Flash attention must see an explicit, disjoint fourth axis.
        if (batch > 1) {
            Q = ggml_reshape_4d(g, Q, head_dim, n_heads, n_patches / batch, batch);
            K = ggml_reshape_4d(g, K, head_dim, n_heads, n_patches / batch, batch);
            V = ggml_reshape_4d(g, V, head_dim, n_heads, n_patches / batch, batch);
        }
        Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3));
        K = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3));
        V = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

        // Attention. Q/K/V are (head_dim, n_patches, n_heads).
        ggml_tensor * attn_out;
        if (by_plan && !fullatt.count((int)il)) {
            auto gather_windows = [&](ggml_tensor * t, ggml_tensor * ids, int length) {
                t = ggml_cont(g, ggml_permute(g, t, 0, 2, 1, 3)); // hd, heads, patches
                t = ggml_reshape_2d(g, t, H, n_patches);
                t = ggml_get_rows(g, t, ids);
                t = ggml_reshape_4d(g, t, head_dim, n_heads, length, ids->ne[0] / length);
                return ggml_cont(g, ggml_permute(g, t, 0, 2, 1, 3)); // hd, len, heads, windows
            };
            ggml_tensor * joined = nullptr;
            for (const auto & group : window_groups) {
                ggml_tensor * qw = gather_windows(Q, group.second, group.first);
                ggml_tensor * kw = gather_windows(K, group.second, group.first);
                ggml_tensor * vw = gather_windows(V, group.second, group.first);
                ggml_tensor * a;
                if (window_flash) {
                    a = ggml_flash_attn_ext(g, qw, kw, vw, nullptr, attn_scale, 0.0f, 0.0f);
                    set_attention_prec(ctx, a);
                    // Flash attention returns hd, heads, len, windows.
                } else {
                    // Explicit F32 attention per window: the scores are only
                    // len x len per window and head (about 80 MB at 20k
                    // patches), and flash's reduced K/V precision moved a
                    // Qwen2.5-VL page's merger output to cosine 0.993.
                    ggml_tensor * kq = ggml_mul_mat(g, kw, qw); // len_k, len_q, heads, windows
                    ggml_prec_set_acc(kq, GGML_PREC_F32);
                    kq = ggml_soft_max_ext(g, kq, nullptr, attn_scale, 0.0f);
                    ggml_tensor * vt = ggml_cont(g, ggml_permute(g, vw, 1, 0, 2, 3)); // len, hd, heads, windows
                    a = ggml_mul_mat(g, vt, kq);                                      // hd, len_q, heads, windows
                    ggml_prec_set_acc(a, GGML_PREC_F32);
                    a = ggml_cont(g, ggml_permute(g, a, 0, 2, 1, 3)); // hd, heads, len, windows
                }
                a = ggml_reshape_2d(g, a, H, group.second->ne[0]);
                joined = joined ? ggml_concat(g, joined, a, 1) : a;
            }
            attn_out = ggml_get_rows(g, joined, window_restore);
        } else if (use_window && !fullatt.count((int)il)) {
            // Windowed block: manual masked attention. flash_attn_ext's mask layout
            // is finicky (F16, padded); soft_max_ext takes a plain F32 mask that
            // broadcasts over heads, which is what we need for the block-diagonal
            // window mask.
            ggml_tensor * scores = model_matmul(ctx, g, K, Q); // (n_kv, n_q, n_heads)
            scores = ggml_soft_max_ext(g, scores, window_mask, attn_scale, 0.0f);
            ggml_tensor * Vt = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3));
            attn_out = model_matmul(ctx, g, Vt, scores); // (head_dim, n_q, n_heads)
            attn_out = ggml_cont(g, ggml_permute(g, attn_out, 0, 2, 1, 3));
            attn_out = ggml_reshape_2d(g, attn_out, H, n_patches);
        } else {
            // Full-attention block: fused flash attention (no mask).
            attn_out = ggml_flash_attn_ext(g, Q, K, V, nullptr, attn_scale, 0.0f, 0.0f);
            set_attention_prec(ctx, attn_out);
            attn_out = ggml_reshape_2d(g, attn_out, H, n_patches);
        }

        attn_out = model_matmul(ctx, g, blk.proj_w, attn_out);
        if (blk.proj_b) attn_out = ggml_add(g, attn_out, blk.proj_b);
        mark_fine_tensor(attn_out, vis_layer_name, "attn");

        x = ggml_add(g, residual, attn_out);
        mark_fine_tensor(x, vis_layer_name, "post_attn");

        // Pre-FFN norm (LayerNorm or RMSNorm)
        residual = x;
        y = vnorm(x, blk.norm2_w, blk.norm2_b);
        mark_fine_tensor(y, vis_layer_name, "norm2");

        // FFN: variant-aware
        ggml_tensor * ffn;
        if (is_qwen2 && blk.ffn_fc1_w) {
            // Qwen2-VL VisionMlp: ACT2FN[config.hidden_act]:
            //   quick_gelu = x*sigmoid(1.702*x) (Qwen2-VL default)
            //   gelu_pytorch_tanh = GELU(tanh approximation) (PaddleOCR-VL)
            ffn = model_matmul(ctx, g, blk.ffn_fc1_w, y);
            if (blk.ffn_fc1_b) ffn = ggml_add(g, ffn, blk.ffn_fc1_b);
            if (vhp.has_position_embed) {
                // PaddleOCR-VL: gelu_pytorch_tanh
                if (ctx.paddle_exact_ops) {
                    // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) in F32.
                    ggml_tensor * cube = ggml_mul(g, ggml_sqr(g, ffn), ffn);
                    ggml_tensor * inner =
                        ggml_scale(g, ggml_add(g, ffn, ggml_scale(g, cube, 0.044715f)), 0.7978845608028654f);
                    ffn = ggml_mul(g, ffn, ggml_scale_bias(g, ggml_tanh(g, inner), 0.5f, 0.5f));
                } else {
                    ffn = ggml_gelu(g, ffn);
                }
            } else if (ctx.is_mineru25_pro && !core_env::explicitly_off("CRISPEMBED_MINERU25_PRO_EXACT_GELU")) {
                // The CPU ggml_gelu_quick rounds input and output through an
                // fp16 table (GGML_GELU_QUICK_FP16); HF evaluates it in F32.
                // Default for MinerU after a four-case A/B (decode exact both
                // ways, stage error ~100x lower); =0 restores the table path.
                ffn = mineru_graph_ops::quick_gelu_f32(g, ffn);
            } else {
                ffn = ggml_gelu_quick(g, ffn);
            }
            ffn = model_matmul(ctx, g, blk.ffn_fc2_w, ffn);
            if (blk.ffn_fc2_b) ffn = ggml_add(g, ffn, blk.ffn_fc2_b);
        } else {
            // Qwen2.5-VL: SwiGLU gate * silu(up) → down
            ggml_tensor * gate = model_matmul(ctx, g, blk.ffn_gate_w, y);
            if (blk.ffn_gate_b) gate = ggml_add(g, gate, blk.ffn_gate_b);
            gate = ggml_silu(g, gate);
            ggml_tensor * up = model_matmul(ctx, g, blk.ffn_up_w, y);
            if (blk.ffn_up_b) up = ggml_add(g, up, blk.ffn_up_b);
            ffn = ggml_mul(g, gate, up);
            ffn = model_matmul(ctx, g, blk.ffn_down_w, ffn);
            if (blk.ffn_down_b) ffn = ggml_add(g, ffn, blk.ffn_down_b);
        }

        mark_fine_tensor(ffn, vis_layer_name, "mlp");
        x = ggml_add(g, residual, ffn);

        ggml_set_name(x, vis_layer_name);
        if (observing(ctx)) ggml_set_output(x);

        // Qwen3-VL: mark deepstack layers as outputs for extraction
        for (int dsi = 0; dsi < (int)vhp.deepstack_indexes.size(); dsi++) {
            if ((int)il == vhp.deepstack_indexes[dsi]) {
                ggml_set_output(x);
                break;
            }
        }
    }

    // ── Post-layernorm (PaddleOCR-VL: applied after last encoder layer) ──
    if (ctx.m.post_layernorm_w) {
        ggml_tensor * pln = ggml_norm(g, x, vhp.layer_norm_eps);
        pln = ggml_mul(g, pln, ctx.m.post_layernorm_w);
        if (ctx.m.post_layernorm_b) {
            pln = ggml_add(g, pln, ctx.m.post_layernorm_b);
        }
        x = pln;
        ggml_set_name(x, "post_layernorm_out");
        if (observing(ctx)) ggml_set_output(x);
    }

    // ── Merger (LayerNorm → spatial merge on CPU → FC1 → GELU → FC2) ──
    // The spatial merge permutation (2×2 patch grouping) is hard to express
    // in ggml's 4D tensor ops, so we:
    //   1. Compute LayerNorm in-graph
    //   2. Mark as output, compute graph
    //   3. Do spatial rearrangement on CPU
    //   4. Build a second graph for FC1→GELU→FC2
    {
        ggml_tensor * normed = x;
        if (ctx.m.merger.norm_w) {
            if (ctx.m.merger.norm_b) {
                // LayerNorm (has bias)
                normed = ggml_norm(g, x, ctx.paddle_exact_ops ? 1e-5f : 1e-6f);
                normed = ggml_mul(g, normed, ctx.m.merger.norm_w);
                normed = ggml_add(g, normed, ctx.m.merger.norm_b);
            } else {
                // RMSNorm (no bias) — Qwen2.5-VL uses this
                normed = ggml_rms_norm(g, x, 1e-6f);
                normed = ggml_mul(g, normed, ctx.m.merger.norm_w);
            }
        }

        ggml_set_name(normed, "vis_pre_merger");
        ggml_set_output(normed);
        ggml_build_forward_expand(gf, normed);
    }

    vision_graph_result out;
    out.gf = gf;
    out.owner = g;
    out.output = x;
    out.h_patches = h_patches;
    out.w_patches = w_patches;
    return out;
}

} // anonymous namespace

// ── Public API ───────────────────────────────────────────────────────

bool preprocess_teleocr(const uint8_t * pixels, int height, int width, int channels, const image_preproc::config & cfg,
                        image_preproc::result & out) {
    out = {};
    if (!pixels || height <= 0 || width <= 0 || (channels != 1 && channels != 3 && channels != 4) ||
        cfg.patch_size != 14 || cfg.temporal_patch_size != 2 || cfg.merge_size != 2 || cfg.min_pixels < 784 ||
        cfg.max_pixels < cfg.min_pixels || cfg.max_pixels > 12845056 ||
        (double)std::max(height, width) / std::min(height, width) > 200.0 ||
        (uint64_t)height * width > (uint64_t)std::numeric_limits<int>::max() / 4)
        return false;
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(cfg.mean[c]) || !std::isfinite(cfg.std[c]) || cfg.std[c] <= 0.0f) return false;

    constexpr int factor = 28;
    auto half_even = [](double x) {
        const double low = std::floor(x), fraction = x - low;
        return (int)(low + (fraction > 0.5 || (fraction == 0.5 && (int64_t)low % 2)));
    };
    int rh = std::max(factor, half_even((double)height / factor) * factor);
    int rw = std::max(factor, half_even((double)width / factor) * factor);
    if ((int64_t)rh * rw > cfg.max_pixels) {
        const double scale = std::sqrt((double)height * width / cfg.max_pixels);
        rh = std::max(factor, (int)std::floor(height / scale / factor) * factor);
        rw = std::max(factor, (int)std::floor(width / scale / factor) * factor);
    } else if ((int64_t)rh * rw < cfg.min_pixels) {
        const double scale = std::sqrt((double)cfg.min_pixels / ((double)height * width));
        rh = std::max(factor, (int)std::ceil(height * scale / factor) * factor);
        rw = std::max(factor, (int)std::ceil(width * scale / factor) * factor);
    }
    if ((int64_t)rh * rw > 12845056 || rh <= 0 || rw <= 0) return false;

    std::vector<uint8_t> rgb;
    const uint8_t * source = pixels;
    if (channels != 3) {
        rgb.resize((size_t)height * width * 3);
        for (size_t i = 0; i < (size_t)height * width; ++i) {
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = pixels[i * channels + (channels == 1 ? 0 : c)];
        }
        source = rgb.data();
    }
    std::vector<float> resized((size_t)rh * rw * 3);
    // Pillow 13 chooses the vertical pass first when its positive height
    // reduction is more than twice its width reduction. The intermediate
    // is uint8, so reversing the passes changes pixels through clipping and
    // rounding. Transposing lets the existing fixed-point Pillow kernel
    // perform that order without changing preprocessing for other models.
    const bool vertical_first = height > rh && (int64_t)height - rh > ((int64_t)width - rw) * 2;
    if (vertical_first) {
        std::vector<uint8_t> transposed((size_t)height * width * 3);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    transposed[((size_t)x * height + y) * 3 + c] = source[((size_t)y * width + x) * 3 + c];
        image_preproc::resize_bicubic_pil_u8_hwc(transposed.data(), width, height, resized.data(), rw, rh, 3);
    } else {
        image_preproc::resize_bicubic_pil_u8_hwc(source, height, width, resized.data(), rh, rw, 3);
    }

    // The slow HF processor rescales in float64 and then casts to float32,
    // before subtracting/dividing float32 channel statistics.
    float normalized[3][256];
    for (int c = 0; c < 3; ++c)
        for (int value = 0; value < 256; ++value) {
            const float scaled = (float)((double)value / 255.0);
            normalized[c][value] = (scaled - cfg.mean[c]) / cfg.std[c];
        }
    out.resized_h = rh;
    out.resized_w = rw;
    out.grid_thw[0] = 1;
    out.grid_thw[1] = rh / 14;
    out.grid_thw[2] = rw / 14;
    out.n_patches = out.grid_thw[1] * out.grid_thw[2];
    out.row_dim = 3 * 2 * 14 * 14;
    out.patches.resize((size_t)out.n_patches * out.row_dim);
    size_t index = 0;
    for (int by = 0; by < rh; by += factor)
        for (int bx = 0; bx < rw; bx += factor)
            for (int my = 0; my < 2; ++my)
                for (int mx = 0; mx < 2; ++mx)
                    for (int c = 0; c < 3; ++c)
                        for (int t = 0; t < 2; ++t)
                            for (int py = 0; py < 14; ++py)
                                for (int px = 0; px < 14; ++px) {
                                    const int y = by + my * 14 + py, x = bx + mx * 14 + px;
                                    const size_t pixel =
                                        (vertical_first ? (size_t)x * rh + y : (size_t)y * rw + x) * 3 + c;
                                    out.patches[index++] = normalized[c][(int)resized[pixel]];
                                }
    return true;
}

bool preprocess_paddleocr_vl(const uint8_t * pixels, int height, int width, int channels,
                             const image_preproc::config & cfg, image_preproc::result & out) {
    out = {};
    if (!pixels || height <= 0 || width <= 0 || (channels != 1 && channels != 3 && channels != 4) ||
        cfg.patch_size != 14 || cfg.temporal_patch_size != 1 || cfg.merge_size != 2 || cfg.min_pixels < 0 ||
        cfg.max_pixels < cfg.min_pixels || cfg.max_pixels > 12845056 ||
        (uint64_t)height * width > (uint64_t)std::numeric_limits<int>::max() / 4)
        return false;
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(cfg.mean[c]) || !std::isfinite(cfg.std[c]) || cfg.std[c] <= 0.0f) return false;

    // image_processing_paddleocr_vl.smart_resize, including its proportional
    // small-side branch. Python round() is half-to-even; no factor clamps.
    constexpr int factor = 28;
    auto half_even = [](double x) {
        const double low = std::floor(x), fraction = x - low;
        return (int64_t)(low + (fraction > 0.5 || (fraction == 0.5 && (int64_t)low % 2)));
    };
    int64_t h = height, w = width;
    if (h < factor) {
        w = half_even((double)(w * factor) / (double)h);
        h = factor;
    }
    if (w < factor) {
        h = half_even((double)(h * factor) / (double)w);
        w = factor;
    }
    if (h <= 0 || w <= 0 || (double)std::max(h, w) / (double)std::min(h, w) > 200.0) return false;
    int64_t rh = half_even((double)h / factor) * factor;
    int64_t rw = half_even((double)w / factor) * factor;
    if (rh * rw > cfg.max_pixels) {
        const double beta = std::sqrt((double)(h * w) / cfg.max_pixels);
        rh = (int64_t)std::floor((double)h / beta / factor) * factor;
        rw = (int64_t)std::floor((double)w / beta / factor) * factor;
    } else if (rh * rw < cfg.min_pixels) {
        const double beta = std::sqrt((double)cfg.min_pixels / (double)(h * w));
        rh = (int64_t)std::ceil((double)h * beta / factor) * factor;
        rw = (int64_t)std::ceil((double)w * beta / factor) * factor;
    }
    if (rh <= 0 || rw <= 0 || rh * rw > 12845056) return false;

    std::vector<uint8_t> rgb;
    const uint8_t * source = pixels;
    if (channels != 3) {
        rgb.resize((size_t)height * width * 3);
        for (size_t i = 0; i < (size_t)height * width; ++i) {
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = pixels[i * channels + (channels == 1 ? 0 : c)];
        }
        source = rgb.data();
    }
    // transformers.image_transforms.resize -> PIL bicubic on uint8 (same
    // vertical-first rule as preprocess_teleocr).
    std::vector<float> resized((size_t)rh * rw * 3);
    const bool vertical_first = height > rh && (int64_t)height - rh > ((int64_t)width - rw) * 2;
    if (vertical_first) {
        std::vector<uint8_t> transposed((size_t)height * width * 3);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    transposed[((size_t)x * height + y) * 3 + c] = source[((size_t)y * width + x) * 3 + c];
        image_preproc::resize_bicubic_pil_u8_hwc(transposed.data(), width, height, resized.data(), (int)rw, (int)rh, 3);
    } else {
        image_preproc::resize_bicubic_pil_u8_hwc(source, height, width, resized.data(), (int)rh, (int)rw, 3);
    }
    // BaseImageProcessor.rescale: float64 multiply then float32 cast; then
    // float32 normalize.
    float normalized[3][256];
    for (int c = 0; c < 3; ++c)
        for (int value = 0; value < 256; ++value) {
            const float scaled = (float)((double)value / 255.0);
            normalized[c][value] = (scaled - cfg.mean[c]) / cfg.std[c];
        }
    out.resized_h = (int)rh;
    out.resized_w = (int)rw;
    out.grid_thw[0] = 1;
    out.grid_thw[1] = (int)rh / 14;
    out.grid_thw[2] = (int)rw / 14;
    out.n_patches = out.grid_thw[1] * out.grid_thw[2];
    out.row_dim = 3 * 14 * 14;
    out.patches.resize((size_t)out.n_patches * out.row_dim);
    size_t index = 0;
    for (int gy = 0; gy < out.grid_thw[1]; ++gy)
        for (int gx = 0; gx < out.grid_thw[2]; ++gx)
            for (int c = 0; c < 3; ++c)
                for (int py = 0; py < 14; ++py)
                    for (int px = 0; px < 14; ++px) {
                        const int y = gy * 14 + py, x = gx * 14 + px;
                        const size_t pixel = (vertical_first ? (size_t)x * rh + y : (size_t)y * rw + x) * 3 + c;
                        out.patches[index++] = normalized[c][(int)resized[pixel]];
                    }
    return true;
}

bool load(context & ctx, const char * gguf_path, int n_threads, int verbosity, const char * mmproj_path) {
    if (!gguf_path) return false;
    ctx.n_threads = n_threads;
    ctx.verbosity = verbosity;

    if (verbosity >= 1) {
        fprintf(stderr, "qwen2vl_ocr: loading %s\n", gguf_path);
    }

    if (!load_hparams(ctx, gguf_path)) {
        fprintf(stderr, "qwen2vl_ocr: failed to load hparams\n");
        return false;
    }
    if (ctx.is_teleocr && mmproj_path) {
        fprintf(stderr, "TeleOCR: split mmproj files are not supported by this format\n");
        return false;
    }
    if (ctx.is_teleocr) ctx.n_threads = n_threads = std::max(1, n_threads);
    if (ctx.is_mineru25_pro && mmproj_path) {
        fprintf(stderr, "qwen2vl_ocr: MinerU requires the converter's single-file GGUF\n");
        return false;
    }

    if (verbosity >= 1) {
        const auto & vhp = ctx.m.vhp;
        const auto & lhp = ctx.m.lhp;
        fprintf(stderr, "  vision: %u layers, %ud, %u heads, patch=%u, merge=%u\n", vhp.depth, vhp.hidden_size,
                vhp.num_heads, vhp.spatial_patch_size, vhp.spatial_merge_size);
        fprintf(stderr, "  llm: %u layers, %ud, %u/%u heads, inter=%u\n", lhp.num_hidden_layers, lhp.hidden_size,
                lhp.num_attention_heads, lhp.num_key_value_heads, lhp.intermediate_size);
    }

    if (const char * dump = getenv("CRISPEMBED_QWEN2VL_STAGE_DUMP")) ctx.stage_dump_dir = dump;

    // Existing Qwen profiles prefer GPU when available. TeleOCR uses the GPU by
    // default only on ggml-Metal, where all six frozen cases were token-exact
    // for F16/Q8_0/Q4_K_M with final-state cosine equal to the CPU arithmetic
    // (tests/results/teleocr/metal-m1). Other GPU backends remain opt-in with
    // CRISPEMBED_TELEOCR_GPU=1; CRISPEMBED_TELEOCR_GPU=0 or
    // QWEN2VL_OCR_FORCE_CPU=1 force the CPU path everywhere.
    bool force_cpu = (getenv("QWEN2VL_OCR_FORCE_CPU") && atoi(getenv("QWEN2VL_OCR_FORCE_CPU")));
    if (ctx.is_teleocr && core_env::explicitly_off("CRISPEMBED_TELEOCR_GPU")) force_cpu = true;
    ctx.backend = force_cpu ? ggml_backend_cpu_init() : crispasr_init_gpu_backend();
    if (ctx.is_teleocr && ctx.backend && !ggml_backend_is_cpu(ctx.backend) && !backend_is_metal(ctx.backend) &&
        !core_env::on("CRISPEMBED_TELEOCR_GPU")) {
        ggml_backend_free(ctx.backend);
        ctx.backend = ggml_backend_cpu_init();
    }
    if (ctx.is_teleocr && ctx.backend && !ggml_backend_is_cpu(ctx.backend) && !backend_is_metal(ctx.backend))
        fprintf(stderr, "TeleOCR: experimental non-Metal GPU path requested; its numerical and decoded-output "
                        "parity have not been qualified.\n");
    if (!ctx.backend) ctx.backend = ggml_backend_cpu_init();
    // Some CPU rasterizers advertise discrete Vulkan devices and pass the
    // buffer-size checks below. Keep this policy separate from hardware routing.
    if (ctx.backend && !core_env::explicitly_off("CRISPEMBED_QWEN2VL_SKIP_SOFTWARE_VULKAN") &&
        std::strncmp(ggml_backend_name(ctx.backend), "Vulkan", 6) == 0) {
        const auto device = ggml_backend_get_device(ctx.backend);
        const char * description = device ? ggml_backend_dev_description(device) : nullptr;
        if (description && *description && paddle_software_device(description)) {
            fprintf(stderr, "qwen2vl_ocr: software Vulkan device '%s'; loading on CPU\n", description);
            ggml_backend_free(ctx.backend);
            ctx.backend = ggml_backend_cpu_init();
        }
    }
    // Vulkan can allocate a buffer larger than a shader can address. Once a
    // weight is resident there the scheduler cannot move it to CPU itself.
    if (ctx.backend && std::strncmp(ggml_backend_name(ctx.backend), "Vulkan", 6) == 0) {
        auto unsupported = first_unsupported_weight(ctx.backend, gguf_path);
        if (unsupported.empty()) unsupported = first_unsupported_weight(ctx.backend, mmproj_path);
        if (!unsupported.empty()) {
            fprintf(stderr, "qwen2vl_ocr: %s cannot use model tensor '%s'; loading on CPU\n",
                    ggml_backend_name(ctx.backend), unsupported.c_str());
            ggml_backend_free(ctx.backend);
            ctx.backend = ggml_backend_cpu_init();
        }
    }
    if (ggml_backend_is_cpu(ctx.backend)) ggml_backend_cpu_set_n_threads(ctx.backend, n_threads);
    ctx.backend_cpu = ggml_backend_is_cpu(ctx.backend) ? nullptr : ggml_backend_cpu_init();
    ctx.metal_native_fa = backend_is_metal(ctx.backend) && !core_env::explicitly_off("CRISPEMBED_QWEN2VL_METAL_FA");
    // F32-activation Metal kernels (see model_matmul). TeleOCR's reference
    // arithmetic is F32 activations with compressed weights. MinerU on Metal
    // was 8/8 token-exact both ways; ggml-metal's default half tiles dropped a
    // German prompt row to cosine 0.880 against the CPU F32 reference, the F32
    // tiles keep it at 0.9996 (tests/results/mineru25/metal-m1). =0 restores
    // ggml-metal's default kernels for either profile.
    ctx.metal_split_k = backend_is_metal(ctx.backend) && core_env::on("CRISPEMBED_QWEN2VL_METAL_SPLIT_K");
    ctx.metal_f32_matmul =
        backend_is_metal(ctx.backend) &&
        ((ctx.is_teleocr && !core_env::explicitly_off("CRISPEMBED_TELEOCR_METAL_F32_MATMUL")) ||
         (ctx.is_mineru25_pro && !core_env::explicitly_off("CRISPEMBED_MINERU25_PRO_METAL_F32_MATMUL")));
    if (ctx.backend_cpu) ggml_backend_cpu_set_n_threads(ctx.backend_cpu, n_threads);

    // Compute-meta scratch: 32 layers × ~30 ops + merger.
    constexpr int kGraphCapacity = 32768;
    ctx.compute_meta.resize(ggml_tensor_overhead() * kGraphCapacity +
                            ggml_graph_overhead_custom(kGraphCapacity, false));

    // Create scheduler
    std::vector<ggml_backend_t> backends;
    backends.push_back(ctx.backend);
    if (ctx.backend_cpu && ctx.backend_cpu != ctx.backend) {
        backends.push_back(ctx.backend_cpu);
    }
    ctx.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), kGraphCapacity, false, false);
    // Calibration only: no-op unless CRISPEMBED_IMATRIX_OUT is set (docs/qwen2vl-q4k-recipes.md).
    crispembed_imatrix_install(ctx.sched);

    if (!load_tensors(ctx, gguf_path)) {
        fprintf(stderr, "qwen2vl_ocr: failed to load tensors\n");
        free_(ctx);
        return false;
    }
    if (ctx.is_teleocr && !validate_teleocr_tensors(ctx)) {
        free_(ctx);
        return false;
    }

    // ── Load vision encoder from separate mmproj GGUF (llama.cpp split) ──
    if (mmproj_path) {
        gguf_context * mg = core_gguf::open_metadata(mmproj_path);
        if (mg) {
            auto mu = [&](const char * k, uint32_t d) { return core_gguf::kv_u32(mg, k, d); };
            ctx.m.vhp.depth = mu("clip.vision.block_count", ctx.m.vhp.depth);
            ctx.m.vhp.hidden_size = mu("clip.vision.embedding_length", ctx.m.vhp.hidden_size);
            ctx.m.vhp.intermediate_size = mu("clip.vision.feed_forward_length", ctx.m.vhp.intermediate_size);
            ctx.m.vhp.num_heads = mu("clip.vision.attention.head_count", ctx.m.vhp.num_heads);
            ctx.m.vhp.spatial_patch_size = mu("clip.vision.patch_size", ctx.m.vhp.spatial_patch_size);
            // Read image mean/std
            int mi = gguf_find_key(mg, "clip.vision.image_mean");
            if (mi >= 0 && gguf_get_arr_n(mg, mi) >= 3) {
                auto * d = (const float *)gguf_get_arr_data(mg, mi);
                for (int i = 0; i < 3; i++) ctx.m.vhp.image_mean[i] = d[i];
            }
            int si = gguf_find_key(mg, "clip.vision.image_std");
            if (si >= 0 && gguf_get_arr_n(mg, si) >= 3) {
                auto * d = (const float *)gguf_get_arr_data(mg, si);
                for (int i = 0; i < 3; i++) ctx.m.vhp.image_std[i] = d[i];
            }
            core_gguf::free_metadata(mg);
            if (verbosity >= 1) {
                fprintf(stderr, "  mmproj: %u layers, %ud, %u heads, patch=%u\n", ctx.m.vhp.depth,
                        ctx.m.vhp.hidden_size, ctx.m.vhp.num_heads, ctx.m.vhp.spatial_patch_size);
            }
        }

        core_gguf::WeightLoad vwl;
        if (!core_gguf::load_weights(mmproj_path, ctx.backend, "qwen2vl_mmproj", vwl)) {
            fprintf(stderr, "qwen2vl_ocr: failed to load mmproj tensors\n");
            return false;
        }

        auto vget = [&](const std::string & nm) -> ggml_tensor * {
            auto it = vwl.tensors.find(nm);
            return it != vwl.tensors.end() ? it->second : nullptr;
        };
        auto vget2 = [&](const std::string & a, const std::string & b) -> ggml_tensor * {
            auto * t = vget(a);
            return t ? t : vget(b);
        };

        // Patch embed (may be 4D — flatten if needed)
        ctx.m.patch_embed_w = vget2("v.patch_embd.weight", "v.patch_embed.weight");
        // 4D patch embed (14,14,3,1280) needs to be treated as 2D for mul_mat.
        // ggml will handle this if ne[0]*ne[1]*ne[2] matches the flat dim.
        // The tensor data is already flat in memory — just fix the shape metadata.
        if (ctx.m.patch_embed_w && ggml_n_dims(ctx.m.patch_embed_w) > 2) {
            int64_t flat = 1;
            for (int d = 0; d < ggml_n_dims(ctx.m.patch_embed_w) - 1; d++) {
                flat *= ctx.m.patch_embed_w->ne[d];
            }
            int64_t out_ch = ctx.m.patch_embed_w->ne[ggml_n_dims(ctx.m.patch_embed_w) - 1];
            // Reshape in-place: (flat, out_ch)
            ctx.m.patch_embed_w->ne[0] = flat;
            ctx.m.patch_embed_w->ne[1] = out_ch;
            ctx.m.patch_embed_w->ne[2] = 1;
            ctx.m.patch_embed_w->ne[3] = 1;
            ctx.m.patch_embed_w->nb[1] = flat * ggml_type_size(ctx.m.patch_embed_w->type);
            ctx.m.patch_embed_w->nb[2] = ctx.m.patch_embed_w->nb[1] * out_ch;
            ctx.m.patch_embed_w->nb[3] = ctx.m.patch_embed_w->nb[2];
            // Detect temporal_patch_size from flat dim:
            // Qwen2-VL: 14*14*3 = 588 (T=1, Conv2D)
            // Qwen2.5-VL: 14*14*3*2 = 1176 (T=2, Conv3D)
            int P = (int)ctx.m.vhp.spatial_patch_size;
            int C = 3;
            int expected_t1 = P * P * C;
            if ((int)flat == expected_t1) {
                ctx.m.vhp.temporal_patch_size = 1;
            }
            if (verbosity >= 1) {
                fprintf(stderr, "  mmproj: flattened patch_embed %lldx%lld (T=%u)\n", (long long)flat,
                        (long long)out_ch, ctx.m.vhp.temporal_patch_size);
            }
        }

        // Vision blocks
        ctx.m.vis_blocks.resize(ctx.m.vhp.depth);
        for (uint32_t i = 0; i < ctx.m.vhp.depth; i++) {
            auto & blk = ctx.m.vis_blocks[i];
            std::string p = "v.blk." + std::to_string(i) + ".";
            blk.norm1_w = vget(p + "ln1.weight");
            blk.norm1_b = vget(p + "ln1.bias");
            blk.norm2_w = vget(p + "ln2.weight");
            blk.norm2_b = vget(p + "ln2.bias");
            blk.qkv_w = vget(p + "attn_qkv.weight");
            blk.qkv_b = vget(p + "attn_qkv.bias");
            blk.proj_w = vget(p + "attn_out.weight");
            blk.proj_b = vget(p + "attn_out.bias");
            // mmproj uses ffn_up/ffn_down (GELU, not SwiGLU)
            blk.ffn_fc1_w = vget(p + "ffn_up.weight");
            blk.ffn_fc1_b = vget(p + "ffn_up.bias");
            blk.ffn_fc2_w = vget(p + "ffn_down.weight");
            blk.ffn_fc2_b = vget(p + "ffn_down.bias");
            // Also try explicit attn_q/k/v (some mmproj variants)
            if (!blk.qkv_w) {
                // Fuse separate Q/K/V into qkv_w if all present
                // (our graph expects fused QKV — the parallel agent's code)
                // For now just store as-is; the graph handles both
                blk.qkv_w = vget(p + "attn_q.weight"); // will be null if separate
            }
        }
        // Detect Qwen2-VL from norm bias presence
        if (ctx.m.vhp.depth > 0 && ctx.m.vis_blocks[0].norm1_b) {
            ctx.m.vhp.is_qwen2_vl = true;
        }

        // Merger: mm.0 + mm.2
        ctx.m.merger.fc1_w = vget("mm.0.weight");
        ctx.m.merger.fc1_b = vget("mm.0.bias");
        ctx.m.merger.fc2_w = vget("mm.2.weight");
        ctx.m.merger.fc2_b = vget("mm.2.bias");

        // Keep mmproj buffer alive
        ctx.mmproj_ctx = vwl.ctx;
        ctx.mmproj_buf = vwl.buf;

        fprintf(stderr, "  mmproj: loaded %zu vision tensors (%s)\n", vwl.tensors.size(),
                ctx.m.vhp.is_qwen2_vl ? "Qwen2-VL" : "Qwen2.5-VL");
    }

    ctx.bench = core_env::on("CRISPEMBED_QWEN2VL_BENCH");

    if (core_vlm_fit::mem_report_on()) {
        fprintf(stderr, "[qwen2vl_ocr mem] weights: model %.1f MiB (%s), mmproj %.1f MiB\n",
                ctx.model_buf ? ggml_backend_buffer_get_size(ctx.model_buf) / 1048576.0 : 0.0,
                ctx.model_buf ? ggml_backend_buffer_name(ctx.model_buf) : "-",
                ctx.mmproj_buf ? ggml_backend_buffer_get_size(ctx.mmproj_buf) / 1048576.0 : 0.0);
        core_vlm_fit::mem_report("qwen2vl_ocr", "after load", ctx.sched, ctx.backend);
    }

    if (verbosity >= 1) {
        fprintf(stderr, "qwen2vl_ocr: loaded successfully\n");
    }

    return true;
}

static void free_kv_cache(context & ctx);

void release_kv_cache(context & ctx) {
    free_kv_cache(ctx);
}

// Rebuilds the scheduler, which frees its compute buffers (ggml has no call to
// shrink them). CRISPEMBED_VLM_RELEASE_COMPUTE=0 keeps them.
void release_compute_buffers(context & ctx) {
    if (!ctx.sched || core_env::explicitly_off("CRISPEMBED_VLM_RELEASE_COMPUTE")) return;
    std::vector<ggml_backend_t> backends{ ctx.backend };
    if (ctx.backend_cpu && ctx.backend_cpu != ctx.backend) backends.push_back(ctx.backend_cpu);
    ggml_backend_sched_free(ctx.sched);
    ctx.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 32768, false, false);
    crispembed_imatrix_install(ctx.sched);
}

static void free_cache_storage(context::kv_cache & cache) {
    if (cache.buf) ggml_backend_buffer_free(cache.buf);
    if (cache.ctx) ggml_free(cache.ctx);
    cache = {};
}

paddle_sequence::~paddle_sequence() {
    free_cache_storage(kv);
}

static void free_kv_cache(context & ctx) {
    free_cache_storage(ctx.kvc);
}

static bool alloc_kv_cache(context & ctx, int max_seq) {
    free_kv_cache(ctx);

    const auto & lhp = ctx.m.lhp;
    const int n_layers = (int)lhp.num_hidden_layers;
    const int n_kv_heads = (int)lhp.num_key_value_heads;
    const int head_dim = (int)lhp.head_dim;
    const int kv_dim = head_dim * n_kv_heads;

    ggml_init_params ip{ 2 * ggml_tensor_overhead() + 256, nullptr, true };
    ctx.kvc.ctx = ggml_init(ip);
    if (!ctx.kvc.ctx) return false;

    // Match the existing prefill side-output layout:
    // k_out/v_out are (head_dim * kv_heads, tokens) per layer.
    // TeleOCR and MinerU keep the recurrent state in F32 even with F16 stored
    // weights: rounding every K/V to F16 would invalidate their F32 reference
    // arms and let decoder drift accumulate beyond the checked prefill.
    // Others default to F16 and follow CRISPEMBED_KV_QUANT[_QWEN2VL] /
    // qwen2vl_ocr_set_kv_type() (core/kv_cache_opts.h).
    const ggml_type cache_type = (ctx.is_teleocr || ctx.is_mineru25_pro)
                                     ? GGML_TYPE_F32
                                     : core_kv::cache_type("qwen2vl_ocr", "QWEN2VL", GGML_TYPE_F16, ctx.kv_type_api);
    ctx.kvc.k = ggml_new_tensor_3d(ctx.kvc.ctx, cache_type, kv_dim, max_seq, n_layers);
    ctx.kvc.v = ggml_new_tensor_3d(ctx.kvc.ctx, cache_type, kv_dim, max_seq, n_layers);
    ggml_set_name(ctx.kvc.k, "qwen_kv_k");
    ggml_set_name(ctx.kvc.v, "qwen_kv_v");

    ggml_backend_t kv_backend = core_kv::cache_backend(ctx.backend, ctx.backend_cpu, "qwen2vl_ocr", ctx.kv_on_cpu_api);
    ctx.kvc.buf = ggml_backend_alloc_ctx_tensors(ctx.kvc.ctx, kv_backend);
    if (!ctx.kvc.buf) {
        fprintf(stderr, "qwen2vl_ocr: KV cache allocation failed (max_seq=%d)\n", max_seq);
        core_sched::note_failure();
        free_kv_cache(ctx);
        return false;
    }
    ggml_backend_buffer_clear(ctx.kvc.buf, 0);
    ctx.kvc.max_seq = max_seq;
    ctx.kvc.allocated = true;

    if (ctx.verbosity >= 1) {
        size_t bytes = ggml_backend_buffer_get_size(ctx.kvc.buf);
        fprintf(stderr, "  backend KV cache: %d layers, max_seq=%d, %.1f MB (%s on %s)\n", n_layers, max_seq,
                (float)bytes / (1024.0f * 1024.0f), ggml_type_name(cache_type), ggml_backend_name(kv_backend));
    }
    return true;
}

void free_(context & ctx) {
    // One-shot hosts exit through core_util::clean_exit (no atexit handlers):
    // write imatrix statistics here. No-op unless CRISPEMBED_IMATRIX_OUT is set.
    crispembed_imatrix_flush();
    free_kv_cache(ctx);
    if (ctx.sched) {
        ggml_backend_sched_free(ctx.sched);
        ctx.sched = nullptr;
    }
    core_gguf::release_weight_buffer(ctx.mmproj_buf);
    if (ctx.mmproj_ctx) {
        ggml_free(ctx.mmproj_ctx);
        ctx.mmproj_ctx = nullptr;
    }
    core_gguf::release_weight_buffer(ctx.model_buf);
    if (ctx.model_ctx) {
        ggml_free(ctx.model_ctx);
        ctx.model_ctx = nullptr;
    }
    if (ctx.backend_cpu) {
        ggml_backend_free(ctx.backend_cpu);
        ctx.backend_cpu = nullptr;
    }
    if (ctx.backend) {
        ggml_backend_free(ctx.backend);
        ctx.backend = nullptr;
    }
}

enum class paddle_stage { vision, merger, prefill, decode };
struct paddle_graph_placement {
    bool projections = false, attention = false, kv = false;

    void add_to(paddle_phase_counts & counts) const {
        ++counts.shared;
        counts.projections += projections;
        counts.attention += attention;
        counts.kv += kv;
    }
};

// Inspect the scheduler after synchronous compute and before the next
// reset. The selected device, owning a weight buffer, or placing just one
// of the projections is insufficient evidence of packed execution.
static paddle_graph_placement observe_paddle_graph(const context & ctx, ggml_cgraph * gf, paddle_stage stage,
                                                   int columns, int batch, context::kv_cache ** caches = nullptr) {
    const bool decode = stage == paddle_stage::decode, prefill = stage == paddle_stage::prefill;
    const int layers = decode || prefill ? int(ctx.m.lhp.num_hidden_layers) : int(ctx.m.vhp.depth);
    int projections = 0, heads = 0, attention = 0;
    bool projected_here = true, attended_here = true, written_here = caches != nullptr;
    // alloc_kv_cache allocates from this backend's default buffer type.
    // The CPU buffer type does not expose a device pointer.
    const auto cache_type = caches ? ggml_backend_get_default_buffer_type(ctx.backend) : nullptr;
    uint32_t writes[kPaddleBatchLimit][2] = {};
    uint32_t reads[kPaddleBatchLimit] = {};
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * op = ggml_graph_node(gf, i);
        auto local = [&] { return ggml_backend_sched_get_tensor_backend(ctx.sched, op) == ctx.backend; };
        if (op->op == GGML_OP_MUL_MAT) {
            // Prefill selects the last token of each lane for the vocabulary
            // projection. All earlier projections cover the full packed grid.
            const bool head = prefill && op->ne[1] == batch;
            heads += head;
            ++projections;
            projected_here &= local() && (head || op->ne[1] == columns) && op->ne[2] == 1 && op->ne[3] == 1;
        } else if (op->op == GGML_OP_FLASH_ATTN_EXT) {
            ++attention;
            attended_here &= local();
            for (int j = 0; j < 3; ++j) attended_here &= op->src[j]->ne[3] == (decode ? 1 : batch);
            if (decode) {
                // A decoder attention must read the K/V pair of a single
                // lane at the same layer, directly from that lane's cache.
                const auto *k = op->src[1], *v = op->src[2];
                for (int lane = 0; lane < batch; ++lane) {
                    const auto & cache = *caches[lane];
                    if (k->view_src != cache.k || v->view_src != cache.v) continue;
                    const size_t layer = k->view_offs / cache.k->nb[2];
                    if (layer < 32 && k->view_offs == layer * cache.k->nb[2] &&
                        v->view_offs == layer * cache.v->nb[2] && k->ne[1] == v->ne[1] && op->src[3] &&
                        op->src[3]->ne[0] == k->ne[1])
                        reads[lane] |= uint32_t(1) << layer;
                    break;
                }
            }
        } else if (caches && op->op == (decode ? GGML_OP_SET_ROWS : GGML_OP_CPY) && op->view_src) {
            // Both writes are in-place views. Identify their actual backing
            // tensors and layer offsets, not just the number of copy nodes.
            auto * root = op->view_src;
            for (int lane = 0; lane < batch; ++lane) {
                const auto & cache = *caches[lane];
                if (root != cache.k && root != cache.v) continue;
                const size_t layer = op->view_offs / root->nb[2];
                written_here &= local() && op->buffer == root->buffer && root->buffer &&
                                ggml_backend_buffer_get_type(root->buffer) == cache_type;
                if (layer < 32 && op->view_offs % root->nb[2] == 0)
                    writes[lane][root == cache.v] |= uint32_t(1) << layer;
                break;
            }
        }
    }
    int expected = 7 * layers + 1; // Q,K,V,O, gate/up/down, then the LM head
    if (stage == paddle_stage::vision) {
        expected = 1; // patch embedding
        for (const auto & block : ctx.m.vis_blocks) expected += (block.qkv_w ? 1 : 3) + 1 + (block.ffn_fc1_w ? 2 : 3);
    } else if (stage == paddle_stage::merger) {
        expected = 2;
    }
    if (caches) {
        const uint32_t all_layers = UINT32_MAX >> (32 - layers); // supported range 1..32
        for (int lane = 0; lane < batch; ++lane) {
            if (decode) attended_here &= reads[lane] == all_layers;
            written_here &= writes[lane][0] == all_layers && writes[lane][1] == all_layers;
            for (int j = 0; j < lane; ++j) written_here &= caches[lane]->buf != caches[j]->buf;
        }
    }
    // The opt-in Metal split-K path can emit two local matmuls per projection.
    projected_here &= (projections == expected || (ctx.metal_split_k && projections > expected));
    if (prefill) projected_here &= heads == 1;
    return { projected_here, attended_here && attention > 0 && attention == layers * (decode ? batch : 1),
             written_here };
}

static bool encode_vision_impl(context & ctx, const float * patches, int n_patches, const int32_t * grid_thw,
                               vision_result & out, int batch, paddle_phase_counts * placement = nullptr) {
    if (ctx.is_teleocr &&
        (!patches || !grid_thw || grid_thw[0] != 1 || grid_thw[1] <= 0 || grid_thw[2] <= 0 || grid_thw[1] % 2 ||
         grid_thw[2] % 2 || (int64_t)grid_thw[1] * grid_thw[2] != n_patches || !core_env::on("CRISPEMBED_TELEOCR")))
        return false;
    if (ctx.is_mineru25_pro && (!core_env::on(mineru25_profile::gate) || !patches || !grid_thw || grid_thw[0] != 1 ||
                                grid_thw[1] <= 0 || grid_thw[2] <= 0 || grid_thw[1] % 2 || grid_thw[2] % 2 ||
                                n_patches <= 0 || n_patches > 16384 || int64_t(grid_thw[1]) * grid_thw[2] != n_patches))
        return false;
    if (ctx.stage_observer)
        ctx.stage_observer(ctx.stage_observer_user, "input_patches", patches,
                           size_t(n_patches) * ctx.m.vhp.in_channels * ctx.m.vhp.temporal_patch_size *
                               ctx.m.vhp.spatial_patch_size * ctx.m.vhp.spatial_patch_size);
    const bool bench = ctx.bench;
    auto t_vis_start = std::chrono::steady_clock::now();
    const bool dbg_t = qwen2vl_ocr::qwen_dbg();
    auto t_stage = qwen2vl_ocr::qwen_clock::now();
    auto stage_ms = [&](const char * name) {
        if (!dbg_t) return;
        auto now = qwen2vl_ocr::qwen_clock::now();
        fprintf(stderr, "  [time] vision.%s %lldms\n", name,
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - t_stage).count());
        t_stage = now;
    };

    // Debug: verify weight tensor is loaded correctly
    if (ctx.verbosity >= 2 && ctx.m.patch_embed_w) {
        float w5[5];
        ggml_backend_tensor_get(ctx.m.patch_embed_w, w5, 0, 5 * sizeof(float));
        fprintf(stderr,
                "  patch_embed_w ne=[%lld,%lld] buffer=%p data=%p first5=[%.6f, "
                "%.6f, %.6f, %.6f, %.6f]\n",
                (long long)ctx.m.patch_embed_w->ne[0], (long long)ctx.m.patch_embed_w->ne[1],
                (void *)ctx.m.patch_embed_w->buffer, ctx.m.patch_embed_w->data, w5[0], w5[1], w5[2], w5[3], w5[4]);
    }

    // Compute 2D RoPE tables.
    //
    // The image preprocessor (image_preprocess.cpp) always emits patches in
    // merge-block-permuted order — (h//m, w//m, m, m) — for every Qwen2VL-family
    // model, and the CPU spatial merge below groups consecutive merge² patches on
    // that assumption. HF's VisionTransformer.rot_pos_emb applies the *same*
    // permutation to the rotary position ids, so the rope table must be built in
    // merge-block order too, otherwise each patch is rotated with a neighbour's
    // position and the spatial structure is scrambled (garbled features → the LLM
    // hallucinates over them). This is unconditional: it keyed off is_qwen2_vl
    // (→ raster for Qwen2.5-VL, hallucinated OCR), then briefly off
    // deepstack_indexes.empty() (→ raster for Qwen3-VL, which is is_qwen2_vl=true
    // *and* has deepstack — that regressed Qwen3-VL to garbage). The preprocessor
    // order is identical for every family member, so the answer is always
    // merge-block; the merger grouping below matches.
    const int head_dim = (int)ctx.m.vhp.hidden_size / (int)ctx.m.vhp.num_heads;
    const bool rope_merge_order = !ctx.vision_raster_layout;
    host_rope rope;
    compute_vision_rope(rope, grid_thw, n_patches, head_dim, (int)ctx.m.vhp.spatial_merge_size, rope_merge_order);
    teleocr_window_plan window_plan;
    const bool by_plan = vision_windows_by_plan(ctx, grid_thw);
    if (by_plan) {
        window_plan = make_teleocr_window_plan(grid_thw, ctx.m.vhp);
        host_rope reordered;
        reordered.cos_buf.resize(rope.cos_buf.size());
        reordered.sin_buf.resize(rope.sin_buf.size());
        for (int p = 0; p < n_patches; ++p) {
            const size_t source = (size_t)window_plan.patches[p] * head_dim;
            const size_t dest = (size_t)p * head_dim;
            std::copy_n(rope.cos_buf.data() + source, head_dim, reordered.cos_buf.data() + dest);
            std::copy_n(rope.sin_buf.data() + source, head_dim, reordered.sin_buf.data() + dest);
        }
        rope = std::move(reordered);
    }
    stage_ms("rope");

    // Build graph
    auto gr = build_vision_graph(ctx, n_patches, grid_thw, batch);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_owner(gr.owner, ggml_free);
    if (!gr.gf) return false;
    stage_ms("graph_build");

    // Allocate via scheduler (handles model weights + compute buffers)
    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, gr.gf, "qwen2vl_ocr")) {
        fprintf(stderr, "qwen2vl_ocr: graph allocation failed\n");
        return false;
    }
    stage_ms("graph_alloc");

    // Set input tensors
    const int patch_flat_dim = (int)ctx.m.vhp.in_channels * (int)ctx.m.vhp.temporal_patch_size *
                               (int)ctx.m.vhp.spatial_patch_size * (int)ctx.m.vhp.spatial_patch_size;

    auto set_in = [&](const char * name, const void * data, size_t bytes) -> bool {
        ggml_tensor * t = ggml_graph_get_tensor(gr.gf, name);
        if (!t) {
            fprintf(stderr, "qwen2vl_ocr: input tensor '%s' not found\n", name);
            return false;
        }
        ggml_backend_tensor_set(t, data, 0, bytes);
        return true;
    };

    if (!set_in("pixel_in", patches, (size_t)n_patches * patch_flat_dim * sizeof(float))) return false;
    if (!set_in("cos_in", rope.cos_buf.data(), rope.cos_buf.size() * sizeof(float))) return false;
    if (!set_in("sin_in", rope.sin_buf.data(), rope.sin_buf.size() * sizeof(float))) return false;

    if (by_plan) {
        if (!set_in("teleocr_patch_order", window_plan.patches.data(), window_plan.patches.size() * sizeof(int32_t)) ||
            !set_in("teleocr_window_restore", window_plan.restore.data(), window_plan.restore.size() * sizeof(int32_t)))
            return false;
        for (const auto & group : window_plan.groups) {
            const std::string name = "teleocr_window_" + std::to_string(group.first);
            if (!set_in(name.c_str(), group.second.data(), group.second.size() * sizeof(int32_t))) return false;
        }
    }

    // Qwen2.5-VL windowed attention mask (0 within a window, -inf across).
    if (!by_plan && vision_uses_window(ctx.m.vhp)) {
        std::vector<int32_t> win_id;
        compute_window_ids(grid_thw, (int)ctx.m.vhp.spatial_merge_size, (int)ctx.m.vhp.spatial_patch_size,
                           (int)ctx.m.vhp.window_size, win_id);
        std::vector<float> mask((size_t)n_patches * n_patches);
        const float ninf = -INFINITY;
        for (int q = 0; q < n_patches; q++) {
            float * row = mask.data() + (size_t)q * n_patches;
            for (int k = 0; k < n_patches; k++) row[k] = (win_id[q] == win_id[k]) ? 0.0f : ninf;
        }
        if (!set_in("window_mask", mask.data(), mask.size() * sizeof(float))) return false;
        if (ctx.verbosity >= 1) {
            std::unordered_set<int32_t> uniq(win_id.begin(), win_id.end());
            fprintf(stderr, "  windowed attention: %zu windows, full-attn blocks=%zu\n", uniq.size(),
                    ctx.m.vhp.fullatt_block_indexes.size());
        }
    }

    // PaddleOCR-VL: packing position IDs (sequential 0..n_patches-1)
    if (ctx.m.packing_pos_embed_w && !ctx.paddle_interp_pos) {
        std::vector<int32_t> pos_ids(n_patches);
        for (int i = 0; i < n_patches; i++) pos_ids[i] = i % (n_patches / batch);
        if (!set_in("packing_pos_ids", pos_ids.data(), (size_t)n_patches * sizeof(int32_t))) return false;
    }

    // PaddleOCR-VL original (opt-in): torch F.interpolate(bilinear,
    // align_corners=False, no antialias) of the side x side table to the raster
    // (grid_h, grid_w) patch grid, repeated over t. CPU float32 index/lambda
    // arithmetic mirrors ATen's upsample_bilinear2d.
    if (ctx.paddle_interp_pos) {
        const int H = (int)ctx.m.vhp.hidden_size;
        const int num_pos = (int)ctx.m.position_embed_w->ne[1];
        const int side = (int)std::llround(std::sqrt((double)num_pos));
        if (ctx.position_embed_cache.size() != (size_t)num_pos * H) {
            ctx.position_embed_cache.assign((size_t)num_pos * H, 0.0f);
            if (ctx.m.position_embed_w->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(ctx.m.position_embed_w, ctx.position_embed_cache.data(), 0,
                                        ctx.position_embed_cache.size() * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(ctx.m.position_embed_w));
                ggml_backend_tensor_get(ctx.m.position_embed_w, qbuf.data(), 0, qbuf.size());
                const auto * tt = ggml_get_type_traits(ctx.m.position_embed_w->type);
                if (!tt || !tt->to_float) {
                    fprintf(stderr, "qwen2vl_ocr: cannot dequant position_embed type %d\n",
                            (int)ctx.m.position_embed_w->type);
                    return false;
                }
                tt->to_float(qbuf.data(), ctx.position_embed_cache.data(), (int64_t)num_pos * H);
            }
        }
        const std::vector<float> & table = ctx.position_embed_cache;
        struct axis_weight {
            int i0, i1;
            float l0, l1;
        };
        auto axis = [side](int out_size) {
            std::vector<axis_weight> result(out_size);
            const float scale = (float)side / (float)out_size;
            for (int d = 0; d < out_size; ++d) {
                float src = scale * ((float)d + 0.5f) - 0.5f;
                if (src < 0.0f) src = 0.0f;
                const int i0 = std::min((int)std::floor(src), side - 1);
                const float l1 = std::min(std::max(src - (float)i0, 0.0f), 1.0f);
                result[d] = { i0, i0 + (i0 < side - 1 ? 1 : 0), 1.0f - l1, l1 };
            }
            return result;
        };
        const int t_p = grid_thw[0], h_p = grid_thw[1], w_p = grid_thw[2];
        const int merge = (int)ctx.m.vhp.spatial_merge_size;
        const auto hw = axis(h_p), ww = axis(w_p);
        std::vector<float> pos_embeds((size_t)n_patches * H);
        // Row index of raster patch (ih, iw) in the input's patch order.
        auto row_of = [&](int ih, int iw) -> size_t {
            if (ctx.vision_raster_layout) return (size_t)ih * w_p + iw;
            const int block = (ih / merge) * (w_p / merge) + iw / merge;
            return (size_t)block * merge * merge + (size_t)(ih % merge) * merge + iw % merge;
        };
        for (int ih = 0; ih < h_p; ++ih) {
            for (int iw = 0; iw < w_p; ++iw) {
                const auto & a = hw[ih];
                const auto & b = ww[iw];
                const float * v00 = table.data() + ((size_t)a.i0 * side + b.i0) * H;
                const float * v01 = table.data() + ((size_t)a.i0 * side + b.i1) * H;
                const float * v10 = table.data() + ((size_t)a.i1 * side + b.i0) * H;
                const float * v11 = table.data() + ((size_t)a.i1 * side + b.i1) * H;
                float * dst = pos_embeds.data() + row_of(ih, iw) * H;
                for (int d = 0; d < H; ++d)
                    dst[d] = a.l0 * (b.l0 * v00[d] + b.l1 * v01[d]) + a.l1 * (b.l0 * v10[d] + b.l1 * v11[d]);
            }
        }
        for (int frame = 1; frame < t_p; ++frame)
            std::copy(pos_embeds.begin(), pos_embeds.begin() + (size_t)h_p * w_p * H,
                      pos_embeds.begin() + (size_t)frame * h_p * w_p * H);
        if (!set_in("pos_embed_in", pos_embeds.data(), pos_embeds.size() * sizeof(float))) return false;
    }

    // Qwen3-VL: compute bilinear-interpolated position embeddings on CPU
    if (ctx.m.position_embed_w && !ctx.m.packing_pos_embed_w) {
        const int H = (int)ctx.m.vhp.hidden_size;
        const int num_pos = (int)ctx.m.position_embed_w->ne[1]; // 2304
        const int side = (int)std::sqrt((float)num_pos);        // 48
        const int merge = (int)ctx.m.vhp.spatial_merge_size;
        const int h_p = grid_thw[1];
        const int w_p = grid_thw[2];
        const int t_p = grid_thw[0];

        // Read position embedding weights from backend, dequantizing if needed.
        // The production Q4_K GGUF stores v.pos_embed.weight as Q8_0 — reading
        // ggml_nbytes (quantized) then calling to_float avoids the out-of-bounds
        // assert that fires when we ask for F32-sized bytes from a quantized
        // buffer.
        if (ctx.position_embed_cache.size() != (size_t)num_pos * H) {
            ctx.position_embed_cache.assign((size_t)num_pos * H, 0.0f);
            if (ctx.m.position_embed_w->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(ctx.m.position_embed_w, ctx.position_embed_cache.data(), 0,
                                        ctx.position_embed_cache.size() * sizeof(float));
            } else {
                size_t qsz = ggml_nbytes(ctx.m.position_embed_w);
                std::vector<uint8_t> qbuf(qsz);
                ggml_backend_tensor_get(ctx.m.position_embed_w, qbuf.data(), 0, qsz);
                const auto * tt = ggml_get_type_traits(ctx.m.position_embed_w->type);
                if (tt && tt->to_float) {
                    tt->to_float(qbuf.data(), ctx.position_embed_cache.data(), (int64_t)num_pos * H);
                } else {
                    fprintf(stderr, "qwen2vl_ocr: cannot dequant pos_embed type %d\n",
                            (int)ctx.m.position_embed_w->type);
                    return false;
                }
            }
        }
        const std::vector<float> & pos_w = ctx.position_embed_cache;

        // Compute bilinear grid positions
        auto linspace = [](int n, float end) -> std::vector<float> {
            std::vector<float> v(n);
            if (n == 1) {
                v[0] = 0.0f;
                return v;
            }
            for (int i = 0; i < n; i++) v[i] = end * (float)i / (float)(n - 1);
            return v;
        };

        auto h_grid = linspace(h_p, (float)(side - 1));
        auto w_grid = linspace(w_p, (float)(side - 1));

        // For each (h,w) position, compute 4 corner indices and bilinear weights
        struct bilinear_corner {
            int idx[4];  // indices into pos_embed table
            float wt[4]; // bilinear weights
        };

        std::vector<bilinear_corner> corners(h_p * w_p);
        for (int ih = 0; ih < h_p; ih++) {
            int hf = (int)h_grid[ih];
            int hc = std::min(hf + 1, side - 1);
            float hfrac = h_grid[ih] - (float)hf;
            for (int iw = 0; iw < w_p; iw++) {
                int wf = (int)w_grid[iw];
                int wc = std::min(wf + 1, side - 1);
                float wfrac = w_grid[iw] - (float)wf;

                auto & c = corners[ih * w_p + iw];
                c.idx[0] = hf * side + wf; // top-left
                c.idx[1] = hf * side + wc; // top-right
                c.idx[2] = hc * side + wf; // bottom-left
                c.idx[3] = hc * side + wc; // bottom-right
                c.wt[0] = (1.0f - hfrac) * (1.0f - wfrac);
                c.wt[1] = (1.0f - hfrac) * wfrac;
                c.wt[2] = hfrac * (1.0f - wfrac);
                c.wt[3] = hfrac * wfrac;
            }
        }

        // Merge-aware reordering:
        // (h_p, w_p) → (h_p/m, m, w_p/m, m) → transpose(1,2) → flatten
        int hm = h_p / merge;
        int wm = w_p / merge;
        std::vector<int> reorder(h_p * w_p);
        int ridx = 0;
        for (int mh = 0; mh < hm; mh++) {
            for (int mw = 0; mw < wm; mw++) {
                for (int ir = 0; ir < merge; ir++) {
                    for (int ic = 0; ic < merge; ic++) {
                        int row = mh * merge + ir;
                        int col = mw * merge + ic;
                        reorder[ridx++] = row * w_p + col;
                    }
                }
            }
        }

        // Compute bilinear-interpolated position embeddings in reordered order
        int total_patches = t_p * h_p * w_p;
        std::vector<float> pos_embeds((size_t)total_patches * H, 0.0f);

        for (int frame = 0; frame < t_p; frame++) {
            for (int i = 0; i < h_p * w_p; i++) {
                int src = reorder[i];
                const auto & c = corners[src];
                float * dst = pos_embeds.data() + ((size_t)frame * h_p * w_p + i) * H;
                for (int ci = 0; ci < 4; ci++) {
                    const float * emb = pos_w.data() + (size_t)c.idx[ci] * H;
                    float weight = c.wt[ci];
                    for (int d = 0; d < H; d++) {
                        dst[d] += emb[d] * weight;
                    }
                }
            }
        }

        if (!set_in("pos_embed_in", pos_embeds.data(), (size_t)total_patches * H * sizeof(float))) return false;

        if (ctx.verbosity >= 2) {
            fprintf(stderr,
                    "  bilinear pos_embed: side=%d, h=%d w=%d, first5=[%.4f, %.4f, "
                    "%.4f, %.4f, %.4f]\n",
                    side, h_p, w_p, pos_embeds[0], pos_embeds[1], pos_embeds[2], pos_embeds[3], pos_embeds[4]);
        }
    }
    stage_ms("inputs");

    // Compute
    if (ggml_backend_sched_graph_compute(ctx.sched, gr.gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "qwen2vl_ocr: graph compute failed\n");
        return false;
    }
    paddle_graph_placement encoder;
    if (placement) encoder = observe_paddle_graph(ctx, gr.gf, paddle_stage::vision, n_patches, batch);
    stage_ms("graph_compute");
    if (bench) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_vis_start)
                      .count();
        fprintf(stderr, "[qwen2vl-bench] vision_encoder: %lldms\n", (long long)ms);
    }

    // Read pre-merger output (normed ViT features)
    ggml_tensor * pre_merger = ggml_graph_get_tensor(gr.gf, "vis_pre_merger");
    if (!pre_merger) {
        fprintf(stderr, "qwen2vl_ocr: vis_pre_merger not found\n");
        return false;
    }

#ifdef CRISPEMBED_TELEOCR_TESTING
    observe_tensor(ctx, gr.gf, "patch_embed_out", "vis_patch_embed");
    for (uint32_t il = 0; il < ctx.m.vhp.depth; ++il) {
        const std::string name = "vis_layer_" + std::to_string(il);
        observe_tensor(ctx, gr.gf, name.c_str());
    }
    observe_tensor(ctx, gr.gf, "vis_pre_merger");
#endif

    // Per-layer vision diff — done HERE while gr.gf buffers are still valid
    // (the merger graph below resets the scheduler and reuses these buffers).
    if (!ctx.diff_ref_path.empty()) {
        crispembed_diff::Ref vref;
        if (vref.load(ctx.diff_ref_path)) {
            const int Hd = (int)ctx.m.vhp.hidden_size;

            // Compare patch_embed output first
            if (vref.has("vis_patch_embed")) {
                ggml_tensor * pe = ggml_graph_get_tensor(gr.gf, "patch_embed_out");
                if (pe) {
                    std::vector<float> pd((size_t)n_patches * Hd);
                    ggml_backend_tensor_get(pe, pd.data(), 0, pd.size() * sizeof(float));
                    if (ctx.stage_observer)
                        ctx.stage_observer(ctx.stage_observer_user, "vis_patch_embed", pd.data(), pd.size());
                    auto r = vref.compare("vis_patch_embed", pd.data(), pd.size());
                    fprintf(stderr,
                            "  diff vis_patch_embed: cos_min=%.6f max_abs=%.2e %s "
                            "C++[%.4f %.4f %.4f]\n",
                            r.cos_min, r.max_abs, r.is_pass() ? "PASS" : "FAIL", pd[0], pd[1], pd[2]);
                }
            }

            for (uint32_t il = 0; il < ctx.m.vhp.depth; il++) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "vis_layer_%u", il);
                if (!vref.has(nm)) continue;
                ggml_tensor * lt = ggml_graph_get_tensor(gr.gf, nm);
                if (!lt) {
                    fprintf(stderr, "  diff %s: TENSOR NOT IN GRAPH\n", nm);
                    continue;
                }
                std::vector<float> ld((size_t)n_patches * Hd);
                ggml_backend_tensor_get(lt, ld.data(), 0, ld.size() * sizeof(float));
                if (ctx.stage_observer) ctx.stage_observer(ctx.stage_observer_user, nm, ld.data(), ld.size());
                auto r = vref.compare(nm, ld.data(), ld.size());
                fprintf(stderr,
                        "  diff %s: cos_min=%.6f max_abs=%.2e %s "
                        "C++[%.4f %.4f %.4f]\n",
                        nm, r.cos_min, r.max_abs, r.is_pass() ? "PASS" : "FAIL", ld[0], ld[1], ld[2]);
            }

            // PaddleOCR-VL: post_layernorm output, separating the vision tower
            // from the projector (pre_norm + 2x2 merge + MLP) in stage reports.
            if (vref.has("vis_post_layernorm")) {
                if (ggml_tensor * pl = ggml_graph_get_tensor(gr.gf, "post_layernorm_out")) {
                    std::vector<float> pd((size_t)n_patches * Hd);
                    ggml_backend_tensor_get(pl, pd.data(), 0, pd.size() * sizeof(float));
                    if (ctx.stage_observer)
                        ctx.stage_observer(ctx.stage_observer_user, "vis_post_layernorm", pd.data(), pd.size());
                }
            }
            if (ctx.fine_stage_observer) {
                for (uint32_t il = 0; il < ctx.m.vhp.depth; ++il) {
                    for (const char * suffix : { "norm1", "qkv", "attn", "post_attn", "norm2", "mlp" }) {
                        const std::string fine_name = "vis_layer_" + std::to_string(il) + "." + suffix;
                        if (!vref.has(fine_name)) continue;
                        ggml_tensor * ft = ggml_graph_get_tensor(gr.gf, fine_name.c_str());
                        if (!ft) continue;
                        std::vector<float> values(ggml_nelements(ft));
                        ggml_backend_tensor_get(ft, values.data(), 0, values.size() * sizeof(float));
                        auto r = vref.compare(fine_name, values.data(), values.size());
                        fprintf(stderr, "  diff %s: cos_min=%.6f max_abs=%.2e %s\n", fine_name.c_str(), r.cos_min,
                                r.max_abs, r.is_pass() ? "PASS" : "FAIL");
                    }
                }
            }
        }
    }
    if (ctx.fine_stage_observer && ctx.stage_observer) {
        auto emit_fine = [&](const std::string & fine_name) {
            ggml_tensor * tensor = ggml_graph_get_tensor(gr.gf, fine_name.c_str());
            if (!tensor) return;
            std::vector<float> values(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
            ctx.stage_observer(ctx.stage_observer_user, fine_name.c_str(), values.data(), values.size());
        };
        for (uint32_t il = 0; il < ctx.m.vhp.depth; ++il)
            for (const char * suffix : { "norm1", "qkv", "attn", "post_attn", "norm2", "mlp" })
                emit_fine("vis_layer_" + std::to_string(il) + "." + suffix);
    }

    const int H = (int)ctx.m.vhp.hidden_size;
    const int merge = (int)ctx.m.vhp.spatial_merge_size;
    const int h_p = gr.h_patches;
    const int w_p = gr.w_patches;
    // With equal patch grids this stacks complete merge-block rows and
    // never combines a patch from one image with a patch from another.
    const int merged_h = (h_p / merge) * batch;
    const int merged_w = w_p / merge;
    const int n_merged = merged_h * merged_w;
    const int merger_in_dim = H * merge * merge;

    // Read normed features for main merger NOW (before deepstack resets
    // scheduler)
    std::vector<float> normed_data((size_t)n_patches * H);
    ggml_backend_tensor_get(pre_merger, normed_data.data(), 0, normed_data.size() * sizeof(float));
    stage_ms("read_pre_merger");

    // ── Qwen3-VL: deepstack merger processing ──
    // Extract ALL intermediate layer outputs FIRST (before any sched_reset),
    // then run through per-layer mergers.
    // DeepStack mergers use post-shuffle norm: spatial_merge → LayerNorm → FC1 →
    // GELU → FC2
    std::vector<std::vector<float>> ds_merged_data; // spatially-merged data per deepstack
    if (!ctx.m.deepstack_mergers.empty()) {
        int n_ds = (int)ctx.m.deepstack_mergers.size();
        ds_merged_data.resize(n_ds);

        // Phase 1: extract all deepstack layer outputs while vision graph buffers
        // are valid
        for (int dsi = 0; dsi < n_ds; dsi++) {
            int layer_idx = ctx.m.vhp.deepstack_indexes[dsi];
            char lname[64];
            std::snprintf(lname, sizeof(lname), "vis_layer_%d", layer_idx);
            ggml_tensor * lt = ggml_graph_get_tensor(gr.gf, lname);
            if (!lt) {
                fprintf(stderr, "qwen2vl_ocr: deepstack layer %d not in graph\n", layer_idx);
                continue;
            }

            std::vector<float> layer_data((size_t)n_patches * H);
            ggml_backend_tensor_get(lt, layer_data.data(), 0, layer_data.size() * sizeof(float));

            // Spatial merge: consecutive merge² patches → merger_in_dim vector
            ds_merged_data[dsi].resize((size_t)n_merged * merger_in_dim);
            for (int midx = 0; midx < n_merged; midx++) {
                float * dst = ds_merged_data[dsi].data() + (size_t)midx * merger_in_dim;
                const float * src = layer_data.data() + (size_t)midx * merge * merge * H;
                std::memcpy(dst, src, (size_t)merger_in_dim * sizeof(float));
            }
        }
        stage_ms("deepstack_extract");

        // Phase 2: run each deepstack merger graph (these reset the scheduler)
        const int out_dim = (int)ctx.m.vhp.out_hidden_size;
        out.deepstack_embeds.resize(n_ds);

        for (int dsi = 0; dsi < n_ds; dsi++) {
            if (ds_merged_data[dsi].empty()) {
                out.deepstack_embeds[dsi] = nullptr;
                continue;
            }

            const auto & dm = ctx.m.deepstack_mergers[dsi];

            ggml_init_params ip_ds{
                ctx.compute_meta.size(),
                ctx.compute_meta.data(),
                true,
            };
            ggml_context * g_ds = ggml_init(ip_ds);
            ggml_cgraph * gf_ds = ggml_new_graph(g_ds);

            ggml_tensor * ds_in = ggml_new_tensor_2d(g_ds, GGML_TYPE_F32, merger_in_dim, n_merged);
            ggml_set_name(ds_in, "ds_in");
            ggml_set_input(ds_in);

            // Post-shuffle LayerNorm (on merger_in_dim = 4096)
            ggml_tensor * ds = ds_in;
            if (dm.norm_w) {
                ds = ggml_norm(g_ds, ds, 1e-6f);
                ds = ggml_mul(g_ds, ds, dm.norm_w);
                if (dm.norm_b) ds = ggml_add(g_ds, ds, dm.norm_b);
            }

            // FC1 → GELU → FC2
            ds = model_matmul(ctx, g_ds, dm.fc1_w, ds);
            if (dm.fc1_b) ds = ggml_add(g_ds, ds, dm.fc1_b);
            ds = ggml_gelu_erf(g_ds, ds);
            ds = model_matmul(ctx, g_ds, dm.fc2_w, ds);
            if (dm.fc2_b) ds = ggml_add(g_ds, ds, dm.fc2_b);

            ggml_set_name(ds, "ds_out");
            ggml_set_output(ds);
            ggml_build_forward_expand(gf_ds, ds);

            ggml_backend_sched_reset(ctx.sched);
            if (!core_sched::alloc_graph(ctx.sched, gf_ds, "qwen2vl_ocr")) {
                fprintf(stderr, "qwen2vl_ocr: deepstack %d graph alloc failed\n", dsi);
                ggml_free(g_ds);
                out.deepstack_embeds[dsi] = nullptr;
                continue;
            }

            ggml_tensor * ds_in_t = ggml_graph_get_tensor(gf_ds, "ds_in");
            ggml_backend_tensor_set(ds_in_t, ds_merged_data[dsi].data(), 0, ds_merged_data[dsi].size() * sizeof(float));

            if (ggml_backend_sched_graph_compute(ctx.sched, gf_ds) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "qwen2vl_ocr: deepstack %d graph compute failed\n", dsi);
                ggml_free(g_ds);
                out.deepstack_embeds[dsi] = nullptr;
                continue;
            }

            ggml_tensor * ds_out_t = ggml_graph_get_tensor(gf_ds, "ds_out");
            out.deepstack_embeds[dsi] = (float *)malloc((size_t)n_merged * out_dim * sizeof(float));
            ggml_backend_tensor_get(ds_out_t, out.deepstack_embeds[dsi], 0, (size_t)n_merged * out_dim * sizeof(float));

            if (ctx.verbosity >= 1) {
                int layer_idx = ctx.m.vhp.deepstack_indexes[dsi];
                fprintf(stderr,
                        "  deepstack %d (layer %d): %d merged, first5=[%.4f, %.4f, "
                        "%.4f, %.4f, %.4f]\n",
                        dsi, layer_idx, n_merged, out.deepstack_embeds[dsi][0], out.deepstack_embeds[dsi][1],
                        out.deepstack_embeds[dsi][2], out.deepstack_embeds[dsi][3], out.deepstack_embeds[dsi][4]);
            }

            ggml_free(g_ds);
            if (dbg_t) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "deepstack_%d", dsi);
                stage_ms(nm);
            }
        }
    }

    // CPU spatial merge: group 2×2 patches, concatenate features
    // normed_data layout: patch_idx * H + dim_idx (column-major ggml)
    // Patch index = row * w_p + col
    std::vector<float> merged_data((size_t)n_merged * merger_in_dim);

    // The image preprocessor (image_preprocess.cpp `patchify_qwen_layout`) always
    // orders patches by merge groups — (merged_h, merged_w, merge_h, merge_w) — so
    // each 2×2 spatial block is merge² *consecutive* patches for every Qwen2VL
    // family member. HF's PatchMerger does ln_q(x).view(-1, merge*merge*H), i.e.
    // exactly this consecutive grouping. Unconditional for the same reason as the
    // rope order above: keying it off is_qwen2_vl mis-grouped Qwen2.5-VL, and off
    // deepstack_indexes.empty() mis-grouped Qwen3-VL (garbage OCR). The raster
    // else-branch is retained only for a hypothetical raster-order preprocessor;
    // no current model reaches it.
    const bool merge_block_order = !ctx.vision_raster_layout;
    if (merge_block_order) {
        for (int midx = 0; midx < n_merged; midx++) {
            float * dst = merged_data.data() + (size_t)midx * merger_in_dim;
            const float * src = normed_data.data() + (size_t)midx * merge * merge * H;
            std::memcpy(dst, src, (size_t)merger_in_dim * sizeof(float));
        }
    } else {
        int midx = 0;
        for (int mh = 0; mh < merged_h; mh++) {
            for (int mw = 0; mw < merged_w; mw++) {
                float * dst = merged_data.data() + (size_t)midx * merger_in_dim;
                int off = 0;
                for (int ir = 0; ir < merge; ir++) {
                    for (int ic = 0; ic < merge; ic++) {
                        int row = mh * merge + ir;
                        int col = mw * merge + ic;
                        int patch_idx = row * w_p + col;
                        const float * src = normed_data.data() + (size_t)patch_idx * H;
                        std::memcpy(dst + off, src, H * sizeof(float));
                        off += H;
                    }
                }
                midx++;
            }
        }
    }

    if (ctx.verbosity >= 2) {
        fprintf(stderr,
                "  merger: %d merged tokens, in_dim=%d, first5=[%.4f, %.4f, %.4f, "
                "%.4f, %.4f]\n",
                n_merged, merger_in_dim, merged_data[0], merged_data[1], merged_data[2], merged_data[3],
                merged_data[4]);
    }
    stage_ms("spatial_merge");

    // FC1 → GELU → FC2 via a second ggml graph
    {
        ggml_init_params ip2{
            ctx.compute_meta.size(),
            ctx.compute_meta.data(),
            true,
        };
        ggml_context * g2 = ggml_init(ip2);
        ggml_cgraph * gf2 = ggml_new_graph(g2);

        ggml_tensor * merged_in = ggml_new_tensor_2d(g2, GGML_TYPE_F32, merger_in_dim, n_merged);
        ggml_set_name(merged_in, "merged_in");
        ggml_set_input(merged_in);

        ggml_tensor * m = model_matmul(ctx, g2, ctx.m.merger.fc1_w, merged_in);
        if (ctx.m.merger.fc1_b) m = ggml_add(g2, m, ctx.m.merger.fc1_b);
        m = ggml_gelu_erf(g2, m); // Qwen2.5-VL merger uses exact GELU (nn.GELU())
        m = model_matmul(ctx, g2, ctx.m.merger.fc2_w, m);
        if (ctx.m.merger.fc2_b) m = ggml_add(g2, m, ctx.m.merger.fc2_b);

        ggml_set_name(m, "merger_output");
        ggml_set_output(m);
        ggml_build_forward_expand(gf2, m);

        ggml_backend_sched_reset(ctx.sched);
        if (!core_sched::alloc_graph(ctx.sched, gf2, "qwen2vl_ocr")) {
            fprintf(stderr, "qwen2vl_ocr: merger graph allocation failed\n");
            ggml_free(g2);
            return false;
        }

        ggml_tensor * min_t = ggml_graph_get_tensor(gf2, "merged_in");
        ggml_backend_tensor_set(min_t, merged_data.data(), 0, merged_data.size() * sizeof(float));

        if (ggml_backend_sched_graph_compute(ctx.sched, gf2) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "qwen2vl_ocr: merger graph compute failed\n");
            ggml_free(g2);
            return false;
        }

        if (placement) {
            encoder.projections &= observe_paddle_graph(ctx, gf2, paddle_stage::merger, n_merged, batch).projections;
            encoder.add_to(*placement);
        }
        ggml_tensor * mout = ggml_graph_get_tensor(gf2, "merger_output");
        int out_dim = (int)ctx.m.vhp.out_hidden_size;
        out.n_merged = n_merged;
        out.embed_dim = out_dim;
        out.image_embeds = (float *)malloc((size_t)n_merged * out_dim * sizeof(float));
        if (!out.image_embeds) {
            ggml_free(g2);
            return false;
        }
        ggml_backend_tensor_get(mout, out.image_embeds, 0, (size_t)n_merged * out_dim * sizeof(float));

        if (by_plan) {
            std::vector<float> natural((size_t)n_merged * out_dim);
            for (int u = 0; u < n_merged; ++u) {
                std::copy_n(out.image_embeds + (size_t)u * out_dim, out_dim,
                            natural.data() + (size_t)window_plan.units[u] * out_dim);
            }
            std::copy(natural.begin(), natural.end(), out.image_embeds);
        }
#ifdef CRISPEMBED_TELEOCR_TESTING
        observe(ctx, "merger_output", out.image_embeds, (size_t)n_merged * out_dim, out_dim);
#endif

        ggml_free(g2);
    }
    stage_ms("merger");
    if (bench) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_vis_start)
                      .count();
        fprintf(stderr, "[qwen2vl-bench] merger: %lldms\n", (long long)ms);
    }

    if (ctx.stage_observer && out.image_embeds)
        ctx.stage_observer(ctx.stage_observer_user, "vis_merger_output", out.image_embeds,
                           size_t(out.n_merged) * out.embed_dim);
    stage_dump(ctx, "vis_merger_output", out.image_embeds, size_t(out.n_merged) * out.embed_dim);

    // Note: per-vision-layer diff comparison is done earlier (right after the
    // vision graph compute), while gr.gf's buffers are still valid — the merger
    // graph above resets the scheduler and reuses those buffers.

    return true;
}

bool encode_vision(context & ctx, const float * patches, int n_patches, const int32_t * grid_thw, vision_result & out) {
    return encode_vision_impl(ctx, patches, n_patches, grid_thw, out, 1);
}

void vision_result_free(vision_result & r) {
    if (r.image_embeds) {
        free(r.image_embeds);
        r.image_embeds = nullptr;
    }
    for (auto * p : r.deepstack_embeds) {
        if (p) free(p);
    }
    r.deepstack_embeds.clear();
}

// ── LLM decoder forward pass (text-only, no KV cache) ───────────────

static bool run_llm_forward_impl(context & ctx, const int32_t * token_ids, int n_tokens, llm_result & out,
                                 const image_input * img, bool logits_last_only, bool materialize_hidden,
                                 bool populate_kvc, int batch, context::kv_cache ** caches,
                                 paddle_phase_counts * placement = nullptr) {
    const int length = n_tokens / batch;
    if (ctx.is_teleocr) {
        if (!core_env::on("CRISPEMBED_TELEOCR") || !token_ids || n_tokens <= 0 ||
            n_tokens > (int)ctx.m.lhp.max_position_embeddings)
            return false;
        for (int i = 0; i < n_tokens; ++i)
            if (token_ids[i] < 0 || token_ids[i] >= (int)ctx.m.lhp.vocab_size) return false;
        if (img && img->image_embeds &&
            (img->n_images != 1 || img->n_image_tokens <= 0 || !img->grid_thw || img->grid_thw[0] != 1 ||
             img->grid_thw[1] <= 0 || img->grid_thw[2] <= 0 || img->grid_thw[1] % 2 || img->grid_thw[2] % 2 ||
             (int64_t)img->grid_thw[1] * img->grid_thw[2] / 4 != img->n_image_tokens ||
             std::count(token_ids, token_ids + n_tokens, (int32_t)ctx.m.lhp.image_token_id) != img->n_image_tokens))
            return false;
    }
    if (ctx.is_mineru25_pro) {
        if (!core_env::on(mineru25_profile::gate) || !token_ids || n_tokens < 1 ||
            n_tokens > mineru25_profile::context_length)
            return false;
        for (int i = 0; i < n_tokens; ++i)
            if (token_ids[i] < 0 || uint32_t(token_ids[i]) >= ctx.m.lhp.vocab_size) return false;
        if (img && img->image_embeds) {
            if (!img->grid_thw || img->n_images != 1 || img->grid_thw[0] != 1 || img->n_image_tokens < 1 ||
                img->n_image_tokens > n_tokens || img->grid_thw[1] <= 0 || img->grid_thw[2] <= 0 ||
                img->grid_thw[1] % 2 || img->grid_thw[2] % 2 ||
                int64_t(img->grid_thw[1]) * img->grid_thw[2] != int64_t(img->n_image_tokens) * 4)
                return false;
            if (std::count(token_ids, token_ids + n_tokens, int32_t(ctx.m.lhp.image_token_id)) != img->n_image_tokens)
                return false;
        }
    }
    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int n_heads = (int)lhp.num_attention_heads;
    const int n_kv_heads = (int)lhp.num_key_value_heads;
    const int head_dim = (int)lhp.head_dim;
    // Total attention width = n_heads * head_dim. Equals D for standard Qwen but
    // NOT for ERNIE-4.5 (PaddleOCR-VL): head_dim=128 -> q_dim=2048 while D=1024.
    const int q_dim = head_dim * n_heads;
    const int n_layers = (int)lhp.num_hidden_layers;
    const float rms_eps = lhp.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);

    ggml_init_params ip{
        ctx.compute_meta.size(),
        ctx.compute_meta.data(),
        true,
    };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // Token IDs input
    ggml_tensor * ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_tokens);
    ggml_set_name(ids, "token_ids");
    ggml_set_input(ids);

    // Token embedding lookup
    ggml_tensor * x = ggml_get_rows(g, ctx.m.embed_tokens, ids);
    // x: ne=(D, n_tokens)

    // Vision-text splicing: replace image_pad token embeddings with
    // image embeddings from the vision encoder
    bool has_image = (img && img->image_embeds && img->n_image_tokens > 0);
    if (has_image) {
        // keep_mask: (1, n_tokens) — 1.0 for text, 0.0 for image positions
        ggml_tensor * keep_mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_name(keep_mask, "keep_mask");
        ggml_set_input(keep_mask);

        // image_patches: (D, n_tokens) — image embeds at image positions, 0
        // elsewhere
        ggml_tensor * image_patches = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, n_tokens);
        ggml_set_name(image_patches, "image_patches");
        ggml_set_input(image_patches);

        // x = x * keep_mask + image_patches
        x = ggml_add(g, ggml_mul(g, x, keep_mask), image_patches);
    }

    ggml_set_name(x, "llm_embed");
    if (observing(ctx)) ggml_set_output(x);

    // Supply an explicit mask per independent sequence. CUDA's optimized
    // FA mask scanner indexes the fourth axis by batch without broadcasting.
    ggml_tensor * causal_mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, length, length, 1, batch);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    // mRoPE position IDs: (n_tokens * 4) I32
    // Layout: [t0..t_{n-1}, h0..h_{n-1}, w0..w_{n-1}, 0..0]
    ggml_tensor * pos_ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_tokens * 4);
    ggml_set_name(pos_ids, "pos_ids");
    ggml_set_input(pos_ids);

    // mRoPE sections
    int sections[4] = {
        lhp.rope_sections[0], // 16 (temporal)
        lhp.rope_sections[1], // 24 (height)
        lhp.rope_sections[2], // 24 (width)
        lhp.rope_sections[3], // 0
    };

    auto rmsnorm = [&](ggml_tensor * t, ggml_tensor * w) -> ggml_tensor * {
        ggml_tensor * y = ggml_rms_norm(g, t, rms_eps);
        return ggml_mul(g, y, w);
    };

    // Collect post-RoPE K/V output tensors so the graph builder includes them
    // (they are side outputs, not ancestors of the logits — without this they
    // are pruned and the KV cache can't be extracted).
    std::vector<ggml_tensor *> kv_out_tensors;
    std::vector<ggml_tensor *> debug_tensors; // layer 0 intermediates for diff

    // Qwen3-VL deepstack: pre-computed injection tensors per layer
    // These are set as graph inputs — one per deepstack layer
    int n_ds = (int)ctx.m.vhp.deepstack_indexes.size();
    std::vector<ggml_tensor *> ds_inject_tensors(n_ds, nullptr);
    if (has_image && n_ds > 0) {
        for (int dsi = 0; dsi < n_ds; dsi++) {
            // ds_inject: (D, n_tokens) — deepstack embeds at image positions, 0
            // elsewhere
            char dsname[64];
            std::snprintf(dsname, sizeof(dsname), "ds_inject_%d", dsi);
            ds_inject_tensors[dsi] = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, n_tokens);
            ggml_set_name(ds_inject_tensors[dsi], dsname);
            ggml_set_input(ds_inject_tensors[dsi]);
        }
    }

    // Decoder layers
    auto mark_fine_tensor = [&](ggml_tensor * t, const char * layer, const char * suffix) {
        if (!ctx.fine_stage_observer || !t) return;
        char fine_name[96];
        std::snprintf(fine_name, sizeof(fine_name), "%s.%s", layer, suffix);
        ggml_set_name(t, fine_name);
        ggml_set_output(t);
    };
    for (int il = 0; il < n_layers; il++) {
        const auto & ly = ctx.m.llm_layers[il];
        char llm_layer_prefix[64];
        std::snprintf(llm_layer_prefix, sizeof(llm_layer_prefix), "llm_layer_%d", il);

        ggml_tensor * residual = x;

        // Pre-attn RMSNorm
        ggml_tensor * normed = rmsnorm(x, ly.attn_norm_w);
        mark_fine_tensor(normed, llm_layer_prefix, "attn_norm");

        // Q/K/V projections (separate, not fused)
        ggml_tensor * Q = model_matmul(ctx, g, ly.q_w, normed);
        if (ly.q_b) Q = ggml_add(g, Q, ly.q_b);
        ggml_tensor * K = model_matmul(ctx, g, ly.k_w, normed);
        if (ly.k_b) K = ggml_add(g, K, ly.k_b);
        ggml_tensor * V = model_matmul(ctx, g, ly.v_w, normed);
        if (ly.v_b) V = ggml_add(g, V, ly.v_b);

        // Reshape for multi-head: Q (head_dim, n_heads, T), K/V (head_dim, n_kv, T)
        Q = ggml_reshape_3d(g, Q, head_dim, n_heads, n_tokens);
        K = ggml_reshape_3d(g, K, head_dim, n_kv_heads, n_tokens);
        V = ggml_reshape_3d(g, V, head_dim, n_kv_heads, n_tokens);

        // Qwen3-VL: per-head QK RMSNorm (applied after reshape, before RoPE)
        if (ly.q_norm_w) {
            Q = ggml_rms_norm(g, Q, lhp.rms_norm_eps);
            Q = ggml_mul(g, Q, ly.q_norm_w);
        }
        if (ly.k_norm_w) {
            K = ggml_rms_norm(g, K, lhp.rms_norm_eps);
            K = ggml_mul(g, K, ly.k_norm_w);
        }

        // Layer 0 debug: Q before RoPE
        if (il == 0 && observing(ctx) && !ctx.fine_stage_observer) {
            ggml_tensor * Q_pre = ggml_cont(g, Q);
            Q_pre = ggml_reshape_2d(g, Q_pre, q_dim, n_tokens);
            Q_pre = ggml_cont(g, Q_pre);
            ggml_set_name(Q_pre, "llm_L0_Q_pre_rope");
            ggml_set_output(Q_pre);
            debug_tensors.push_back(Q_pre);
        }

        // Apply mRoPE (multi-dimensional rotary position embedding)
        // Qwen3-VL uses interleaved mRoPE (IMROPE); Qwen2/2.5-VL uses MROPE
        const int rope_type = lhp.mrope_interleaved ? GGML_ROPE_TYPE_IMROPE : GGML_ROPE_TYPE_MROPE;
        Q = ggml_rope_multi(g, Q, pos_ids, nullptr, head_dim, sections, rope_type,
                            0, // n_ctx_orig
                            lhp.rope_theta,
                            1.0f,  // freq_scale
                            0.0f,  // ext_factor
                            1.0f,  // attn_factor
                            0.0f,  // beta_fast
                            0.0f); // beta_slow
        K = ggml_rope_multi(g, K, pos_ids, nullptr, head_dim, sections, rope_type, 0, lhp.rope_theta, 1.0f, 0.0f, 1.0f,
                            0.0f, 0.0f);

        // Layer 0 debug: dump Q/K after RoPE for parity testing
        if (il == 0 && observing(ctx) && !ctx.fine_stage_observer) {
            // Q: (head_dim, n_heads, T) → cont → reshape to (D, T) for comparison
            ggml_tensor * Q_dbg = ggml_cont(g, Q);
            Q_dbg = ggml_reshape_2d(g, Q_dbg, q_dim, n_tokens);
            Q_dbg = ggml_cont(g, Q_dbg); // ensure separate buffer
            ggml_set_name(Q_dbg, "llm_L0_Q_rope");
            ggml_set_output(Q_dbg);
            debug_tensors.push_back(Q_dbg);
        }

        // K/V for cache: either write directly into the pre-allocated backend tensor
        // (no CPU round-trip, F32→F16 conversion in graph) or export as side outputs
        // for the legacy download-then-reupload seeding path.
        if (caches) {
            for (int i = 0; i < batch; ++i) {
                auto copy_rows = [&](ggml_tensor * projected, ggml_tensor * cache) {
                    const int dim = head_dim * n_kv_heads;
                    auto * rows = ggml_view_2d(g, projected, dim, length, projected->nb[2],
                                               size_t(i) * length * projected->nb[2]);
                    auto * dst = ggml_view_2d(g, cache, dim, length, cache->nb[1], size_t(il) * cache->nb[2]);
                    ggml_build_forward_expand(gf, ggml_cpy(g, rows, dst));
                };
                copy_rows(K, caches[i]->k);
                copy_rows(V, caches[i]->v);
            }
        } else if (populate_kvc && ctx.kvc.k && n_tokens <= ctx.kvc.max_seq) {
            ggml_tensor * K_flat = ggml_reshape_2d(g, ggml_cont(g, K), head_dim * n_kv_heads, n_tokens);
            ggml_tensor * V_flat = ggml_reshape_2d(g, ggml_cont(g, V), head_dim * n_kv_heads, n_tokens);
            ggml_tensor * k_wr = ggml_view_2d(g, ctx.kvc.k, head_dim * n_kv_heads, n_tokens, ctx.kvc.k->nb[1],
                                              (size_t)il * ctx.kvc.k->nb[2]);
            ggml_tensor * v_wr = ggml_view_2d(g, ctx.kvc.v, head_dim * n_kv_heads, n_tokens, ctx.kvc.v->nb[1],
                                              (size_t)il * ctx.kvc.v->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(g, K_flat, k_wr));
            ggml_build_forward_expand(gf, ggml_cpy(g, V_flat, v_wr));
        } else {
            char kname[64], vname[64];
            std::snprintf(kname, sizeof(kname), "k_out_%d", il);
            std::snprintf(vname, sizeof(vname), "v_out_%d", il);
            ggml_tensor * K_flat = ggml_reshape_2d(g, ggml_cont(g, K), head_dim * n_kv_heads, n_tokens);
            ggml_tensor * V_flat = ggml_reshape_2d(g, ggml_cont(g, V), head_dim * n_kv_heads, n_tokens);
            ggml_set_name(K_flat, kname);
            ggml_set_name(V_flat, vname);
            ggml_set_output(K_flat);
            ggml_set_output(V_flat);
            kv_out_tensors.push_back(K_flat);
            kv_out_tensors.push_back(V_flat);
        }

        if (batch > 1) {
            Q = ggml_reshape_4d(g, Q, head_dim, n_heads, length, batch);
            K = ggml_reshape_4d(g, K, head_dim, n_kv_heads, length, batch);
            V = ggml_reshape_4d(g, V, head_dim, n_kv_heads, length, batch);
        }
        // Attention
        Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3)); // (hd, T, nh)
        K = ggml_cont(g, ggml_permute(g, K, 0, 2, 1, 3));
        V = ggml_cont(g, ggml_permute(g, V, 0, 2, 1, 3));

        ggml_tensor * attn_out = ggml_flash_attn_ext(g, Q, K, V, causal_mask, attn_scale, 0.0f, 0.0f);
        set_attention_prec(ctx, attn_out);
        attn_out = ggml_reshape_2d(g, attn_out, q_dim, n_tokens);

        // Output projection
        attn_out = model_matmul(ctx, g, ly.o_w, attn_out);
        if (ly.o_b) attn_out = ggml_add(g, attn_out, ly.o_b);
        mark_fine_tensor(attn_out, llm_layer_prefix, "attn");

        // Layer 0 debug: dump attn output and post-attn (fine mode uses its
        // per-layer names above and must not overwrite them)
        if (il == 0 && observing(ctx) && !ctx.fine_stage_observer) {
            ggml_set_name(attn_out, "llm_L0_attn_out");
            ggml_set_output(attn_out);
        }

        x = ggml_add(g, residual, attn_out);
        mark_fine_tensor(x, llm_layer_prefix, "post_attn");

        if (il == 0 && observing(ctx) && !ctx.fine_stage_observer) {
            x = ggml_cont(g, x); // keep the materialized observation in the live graph
            ggml_set_name(x, "llm_L0_post_attn");
            ggml_set_output(x);
        }

        // Pre-FFN RMSNorm
        residual = x;
        normed = rmsnorm(x, ly.ffn_norm_w);
        mark_fine_tensor(normed, llm_layer_prefix, "ffn_norm");

        // SwiGLU FFN
        ggml_tensor * gate = model_matmul(ctx, g, ly.ffn_gate_w, normed);
        mark_fine_tensor(gate, llm_layer_prefix, "ffn_gate");
        gate = ggml_silu(g, gate);
        ggml_tensor * up = model_matmul(ctx, g, ly.ffn_up_w, normed);
        mark_fine_tensor(up, llm_layer_prefix, "ffn_up");
        ggml_tensor * ffn = ggml_mul(g, gate, up);
        ffn = model_matmul(ctx, g, ly.ffn_down_w, ffn);
        mark_fine_tensor(ffn, llm_layer_prefix, "ffn");
        x = ggml_add(g, residual, ffn);

        char name[64];
        std::snprintf(name, sizeof(name), "llm_layer_%d", il);
        ggml_set_name(x, name);
        if (observing(ctx)) ggml_set_output(x);

        // Qwen3-VL deepstack: deepstack[il] is added at image positions to the
        // OUTPUT of decoder layer il (transformers Qwen3VLTextModel.forward:
        // decoder_layer(...) then _deepstack_process(..., embeds[layer_idx])).
        // It used to be added to the layer's INPUT - one layer early - which
        // perturbed every row from the first image token on from layer 0 and
        // scrambled large display text (stage diff vs transformers, 2026-09-29).
        if (has_image && il < n_ds && ds_inject_tensors[il]) {
            x = ggml_add(g, x, ds_inject_tensors[il]);
            if (!ctx.diff_ref_path.empty()) {
                char dsname[64];
                std::snprintf(dsname, sizeof(dsname), "llm_post_ds_%d", il);
                ggml_set_name(x, dsname);
                ggml_set_output(x);
            }
        }
    }

    // Final RMSNorm
    if (ctx.m.output_norm_w) {
        x = rmsnorm(x, ctx.m.output_norm_w);
        ggml_set_name(x, "llm_final_norm");
        if (observing(ctx) || !ctx.stage_dump_dir.empty()) ggml_set_output(x);
    }

    // LM head (logits) — compute in graph to handle quantized weights
    ggml_tensor * lm_head = ctx.m.lm_head_w;
    if (!lm_head && lhp.tie_word_embeddings && ctx.m.embed_tokens) {
        lm_head = ctx.m.embed_tokens;
    }
    if (lm_head) {
        ggml_tensor * logit_input = x;
        if (logits_last_only && n_tokens > 1) {
            // Gather only the final hidden row of each prompt before the
            // expensive vocabulary projection, keeping one column per lane.
            logit_input = ggml_view_2d(g, x, D, batch, length * x->nb[1], size_t(length - 1) * x->nb[1]);
            logit_input = ggml_cont(g, logit_input);
        }
        ggml_tensor * logits = model_matmul(ctx, g, lm_head, logit_input);
        ggml_set_name(logits, "logits");
        ggml_set_output(logits);
        x = logits;
    }

    ggml_build_forward_expand(gf, x);
    // Also expand for the KV-cache side outputs so they are computed and
    // retrievable by generate() (otherwise the KV cache silently disables).
    for (ggml_tensor * t : kv_out_tensors) ggml_build_forward_expand(gf, t);
    // Expand debug tensors (layer 0 intermediates for parity testing)
    for (ggml_tensor * t : debug_tensors) ggml_build_forward_expand(gf, t);

    // Allocate and compute
    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, gf, "qwen2vl_ocr")) {
        fprintf(stderr, "qwen2vl_ocr: LLM graph allocation failed\n");
        ggml_free(g);
        return false;
    }

    // Set inputs
    ggml_tensor * ids_t = ggml_graph_get_tensor(gf, "token_ids");
    ggml_backend_tensor_set(ids_t, token_ids, 0, n_tokens * sizeof(int32_t));

    // Build causal mask on CPU
    std::vector<ggml_fp16_t> mask_data((size_t)length * length * batch, ggml_fp32_to_fp16(-INFINITY));
    for (int i = 0; i < length; i++) {
        for (int j = 0; j <= i; j++) {
            mask_data[(size_t)i * length + j] = ggml_fp32_to_fp16(0.0f);
        }
    }
    for (int i = 1; i < batch; ++i)
        std::copy_n(mask_data.data(), size_t(length) * length, mask_data.data() + size_t(i) * length * length);
    ggml_tensor * mask_t = ggml_graph_get_tensor(gf, "causal_mask");
    ggml_backend_tensor_set(mask_t, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    // Build mRoPE position IDs and image splicing data
    std::vector<int32_t> pos_data(n_tokens * 4, 0);
    const int img_tok_id = (int)lhp.image_token_id;
    const int spatial_merge = (int)ctx.m.vhp.spatial_merge_size;
    int rope_delta = 0;

    if (has_image) {
        // Build keep_mask and image_patches
        std::vector<float> keep_data(n_tokens, 1.0f);
        std::vector<float> patch_data((size_t)n_tokens * D, 0.0f);

        int img_idx = 0;
        for (int t = 0; t < n_tokens && img_idx < img->n_image_tokens; t++) {
            if (token_ids[t] != img_tok_id) continue;
            keep_data[t] = 0.0f;
            std::memcpy(patch_data.data() + (size_t)t * D, img->image_embeds + (size_t)img_idx * D,
                        (size_t)D * sizeof(float));
            img_idx++;
        }

        ggml_tensor * km = ggml_graph_get_tensor(gf, "keep_mask");
        ggml_backend_tensor_set(km, keep_data.data(), 0, keep_data.size() * sizeof(float));
        ggml_tensor * ip = ggml_graph_get_tensor(gf, "image_patches");
        ggml_backend_tensor_set(ip, patch_data.data(), 0, patch_data.size() * sizeof(float));

        // Qwen3-VL deepstack injection: build per-layer injection tensors
        // Each ds_inject_i is (D, n_tokens) — deepstack embeds at image positions,
        // 0 elsewhere
        for (int dsi = 0; dsi < n_ds; dsi++) {
            char dsname[64];
            std::snprintf(dsname, sizeof(dsname), "ds_inject_%d", dsi);
            ggml_tensor * ds_t = ggml_graph_get_tensor(gf, dsname);
            if (!ds_t) continue;

            std::vector<float> ds_data((size_t)n_tokens * D, 0.0f);

            if (img->deepstack_embeds && dsi < img->n_deepstack && img->deepstack_embeds[dsi]) {
                // Map deepstack embeds to image token positions (same mapping as
                // image_patches)
                int ds_idx = 0;
                for (int t = 0; t < n_tokens && ds_idx < img->n_image_tokens; t++) {
                    if (token_ids[t] != img_tok_id) continue;
                    std::memcpy(ds_data.data() + (size_t)t * D, img->deepstack_embeds[dsi] + (size_t)ds_idx * D,
                                (size_t)D * sizeof(float));
                    ds_idx++;
                }
            }

            ggml_backend_tensor_set(ds_t, ds_data.data(), 0, ds_data.size() * sizeof(float));
        }

        // Build mRoPE positions with image awareness
        // Text tokens: pos_t = pos_h = pos_w = sequential
        // Image tokens: pos_t = 0, pos_h = row, pos_w = col (within merged grid)
        int last_max = -1;
        int img_consumed = 0;
        int st = 0;
        while (st < n_tokens) {
            // Find next image_pad token
            int ed = n_tokens;
            if (img_consumed < img->n_images) {
                for (int p = st; p < n_tokens; p++) {
                    if (token_ids[p] == img_tok_id) {
                        ed = p;
                        break;
                    }
                }
            }

            // Text segment [st, ed)
            int text_len = ed - st;
            int st_idx = last_max + 1;
            for (int i = 0; i < text_len; i++) {
                pos_data[st + i] = st_idx + i;
                pos_data[n_tokens + st + i] = st_idx + i;
                pos_data[2 * n_tokens + st + i] = st_idx + i;
            }
            if (text_len > 0) last_max = st_idx + text_len - 1;

            if (ed >= n_tokens) break;

            // Image segment: count consecutive image_pad tokens
            int img_start = ed;
            while (ed < n_tokens && token_ids[ed] == img_tok_id) ed++;
            int n_img_tokens = ed - img_start;

            // Get grid for this image
            int grid_t = img->grid_thw[img_consumed * 3 + 0];
            int grid_h = img->grid_thw[img_consumed * 3 + 1] / spatial_merge;
            int grid_w = img->grid_thw[img_consumed * 3 + 2] / spatial_merge;
            int image_pos_offset = last_max + 1;

            int tok = 0;
            for (int ft = 0; ft < grid_t && tok < n_img_tokens; ft++) {
                for (int fh = 0; fh < grid_h && tok < n_img_tokens; fh++) {
                    for (int fw = 0; fw < grid_w && tok < n_img_tokens; fw++) {
                        int pos = img_start + tok;
                        pos_data[pos] = image_pos_offset + ft;
                        pos_data[n_tokens + pos] = image_pos_offset + fh;
                        pos_data[2 * n_tokens + pos] = image_pos_offset + fw;
                        tok++;
                    }
                }
            }

            last_max = image_pos_offset + std::max(grid_t, std::max(grid_h, grid_w)) - 1;
            img_consumed++;
            st = ed;
        }
        // The text/image walk above initially assigns consecutive positions
        // across the packed prompts. Each prompt begins with a text token.
        // Reset all three mRoPE axes to its own origin before graph execution.
        if (batch > 1) {
            for (int i = 1; i < batch; ++i) {
                const int start = i * length;
                const int origin = pos_data[start];
                for (int axis = 0; axis < 3; ++axis)
                    for (int t = start; t < start + length; ++t) pos_data[axis * n_tokens + t] -= origin;
            }
        }
        // All lanes in this graph have the same image grid and prompt length.
        rope_delta = (last_max + 1) / batch - length;
    } else {
        // Text-only: all 3 dims = sequential position
        for (int i = 0; i < n_tokens; i++) {
            pos_data[i] = i;
            pos_data[n_tokens + i] = i;
            pos_data[2 * n_tokens + i] = i;
        }
    }

    if (ctx.stage_observer) {
        std::vector<float> observed_ids(token_ids, token_ids + n_tokens), observed_positions(size_t(n_tokens) * 3);
        for (int i = 0; i < n_tokens; ++i)
            for (int axis = 0; axis < 3; ++axis)
                observed_positions[3 * size_t(i) + axis] = float(pos_data[size_t(axis) * n_tokens + i]);
        ctx.stage_observer(ctx.stage_observer_user, "input_ids", observed_ids.data(), observed_ids.size());
        ctx.stage_observer(ctx.stage_observer_user, "mrope_positions", observed_positions.data(),
                           observed_positions.size());
    }

    ggml_tensor * pos_t_tensor = ggml_graph_get_tensor(gf, "pos_ids");
    ggml_backend_tensor_set(pos_t_tensor, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));

#ifdef CRISPEMBED_TELEOCR_TESTING
    if (ctx.observer) {
        std::vector<float> positions((size_t)n_tokens * 3);
        for (int i = 0; i < n_tokens; ++i)
            for (int axis = 0; axis < 3; ++axis) positions[(size_t)i * 3 + axis] = (float)pos_data[axis * n_tokens + i];
        observe(ctx, "mrope_positions", positions.data(), positions.size(), 3);
    }
#endif

    // Debug: dump mRoPE positions for comparison
    if (ctx.verbosity >= 2 && !ctx.diff_ref_path.empty()) {
        fprintf(stderr, "  mRoPE positions (C++):\n");
        for (int i = 0; i < std::min(n_tokens, 20); i++) {
            fprintf(stderr, "    tok %3d: t=%d h=%d w=%d\n", i, pos_data[i], pos_data[n_tokens + i],
                    pos_data[2 * n_tokens + i]);
        }
        if (n_tokens > 20) {
            // Show a few image tokens and last tokens
            for (int i = 20; i < std::min(n_tokens, 25); i++) {
                fprintf(stderr, "    tok %3d: t=%d h=%d w=%d\n", i, pos_data[i], pos_data[n_tokens + i],
                        pos_data[2 * n_tokens + i]);
            }
            fprintf(stderr, "    ...\n");
            for (int i = std::max(20, n_tokens - 5); i < n_tokens; i++) {
                fprintf(stderr, "    tok %3d: t=%d h=%d w=%d\n", i, pos_data[i], pos_data[n_tokens + i],
                        pos_data[2 * n_tokens + i]);
            }
        }

        // Compare with reference if available
        if (!ctx.diff_ref_path.empty()) {
            crispembed_diff::Ref pref;
            if (pref.load(ctx.diff_ref_path) && pref.has("mrope_positions")) {
                auto [rp, rn] = pref.get_f32("mrope_positions");
                int n_ref = (int)(rn / 3);
                if (n_ref == n_tokens) {
                    int n_mismatch = 0;
                    for (int i = 0; i < n_tokens; i++) {
                        int rt = (int)rp[i * 3 + 0];
                        int rh = (int)rp[i * 3 + 1];
                        int rw = (int)rp[i * 3 + 2];
                        int ct = pos_data[i];
                        int ch = pos_data[n_tokens + i];
                        int cw = pos_data[2 * n_tokens + i];
                        if (rt != ct || rh != ch || rw != cw) {
                            if (n_mismatch < 10) {
                                fprintf(stderr, "    MISMATCH tok %d: C++(%d,%d,%d) ref(%d,%d,%d)\n", i, ct, ch, cw, rt,
                                        rh, rw);
                            }
                            n_mismatch++;
                        }
                    }
                    fprintf(stderr, "    mRoPE pos mismatches: %d/%d\n", n_mismatch, n_tokens);
                }
            }
        }
    }

    if (ggml_backend_sched_graph_compute(ctx.sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "qwen2vl_ocr: LLM graph compute failed\n");
        ggml_free(g);
        return false;
    }
    if (placement) observe_paddle_graph(ctx, gf, paddle_stage::prefill, n_tokens, batch, caches).add_to(*placement);

#ifdef CRISPEMBED_TELEOCR_TESTING
    observe_tensor(ctx, gf, "llm_embed");
    for (const char * name : { "llm_L0_Q_pre_rope", "llm_L0_Q_rope", "llm_L0_attn_out", "llm_L0_post_attn" })
        observe_tensor(ctx, gf, name);
    for (int il = 0; il < n_layers; ++il) {
        const std::string name = "llm_layer_" + std::to_string(il);
        observe_tensor(ctx, gf, name.c_str());
    }
    observe_tensor(ctx, gf, "llm_final_norm");
    observe_tensor(ctx, gf, "logits", "logits_step0");
#endif

    // Read outputs
    out.n_tokens = n_tokens;
    out.hidden_dim = D;
    out.rope_delta = rope_delta;

    // Read logits if available (for generation)
    ggml_tensor * logits_t = ggml_graph_get_tensor(gf, "logits");
    if (logits_t) {
        int V = (int)logits_t->ne[0];
        int n_logits = (int)logits_t->ne[1];
        out.vocab_size = V;
        out.n_logits = n_logits;
        out.logits = (float *)malloc((size_t)n_logits * V * sizeof(float));
        if (!out.logits) {
            ggml_free(g);
            return false;
        }
        ggml_backend_tensor_get(logits_t, out.logits, 0, (size_t)n_logits * V * sizeof(float));
        if (ctx.stage_observer)
            ctx.stage_observer(ctx.stage_observer_user, "llm_logits_last", out.logits + size_t(n_logits - 1) * V, V);
        stage_dump(ctx, "prefill_logits_last", out.logits + size_t(n_logits - 1) * V, V);
    }
    stage_dump_tensor(ctx, gf, "llm_final_norm", "prefill_final_norm");

    // Read hidden states
    if (materialize_hidden) {
        out.hidden = (float *)malloc((size_t)n_tokens * D * sizeof(float));
        ggml_tensor * final_out = ggml_graph_get_tensor(gf, "llm_final_norm");
        if (final_out) {
            ggml_backend_tensor_get(final_out, out.hidden, 0, (size_t)n_tokens * D * sizeof(float));
        }
    }

    // Diff comparison
    if (!ctx.diff_ref_path.empty()) {
        crispembed_diff::Ref ref;
        if (ref.load(ctx.diff_ref_path)) {
            // Compare embed
            ggml_tensor * emb = ggml_graph_get_tensor(gf, "llm_embed");
            if (emb && ref.has("llm_embed")) {
                std::vector<float> emb_data((size_t)n_tokens * D);
                ggml_backend_tensor_get(emb, emb_data.data(), 0, emb_data.size() * sizeof(float));
                if (ctx.stage_observer)
                    ctx.stage_observer(ctx.stage_observer_user, "llm_embed", emb_data.data(), emb_data.size());
                auto r = ref.compare("llm_embed", emb_data.data(), emb_data.size());
                fprintf(stderr, "  diff llm_embed: cos_min=%.6f max_abs=%.2e %s\n", r.cos_min, r.max_abs,
                        r.is_pass() ? "PASS" : "FAIL");
            }

            // Compare intra-layer 0 intermediates
            for (const char * iname : { "llm_L0_Q_pre_rope", "llm_L0_Q_rope", "llm_L0_attn_out", "llm_L0_post_attn" }) {
                ggml_tensor * it = ggml_graph_get_tensor(gf, iname);
                if (it && ref.has(iname)) {
                    size_t n = (size_t)ggml_nelements(it);
                    std::vector<float> id(n);
                    ggml_backend_tensor_get(it, id.data(), 0, n * sizeof(float));
                    auto r = ref.compare(iname, id.data(), n);
                    fprintf(stderr, "  diff %s: cos_min=%.6f max_abs=%.2e %s\n", iname, r.cos_min, r.max_abs,
                            r.is_pass() ? "PASS" : "FAIL");
                    if (!r.is_pass()) {
                        auto [rd, rn] = ref.get_f32(iname);
                        fprintf(stderr, "    C++: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", id[0], id[1], id[2], id[3], id[4]);
                        fprintf(stderr, "    Ref: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", rd[0], rd[1], rd[2], rd[3], rd[4]);
                    }
                }
            }

            // Compare post-deepstack injection
            for (int dsi = 0; dsi < n_ds; dsi++) {
                char dsname[64];
                std::snprintf(dsname, sizeof(dsname), "llm_post_ds_%d", dsi);
                ggml_tensor * dst = ggml_graph_get_tensor(gf, dsname);
                if (dst && ref.has(dsname)) {
                    std::vector<float> dd((size_t)n_tokens * D);
                    ggml_backend_tensor_get(dst, dd.data(), 0, dd.size() * sizeof(float));
                    auto r = ref.compare(dsname, dd.data(), dd.size());
                    fprintf(stderr, "  diff %s: cos_min=%.6f max_abs=%.2e %s\n", dsname, r.cos_min, r.max_abs,
                            r.is_pass() ? "PASS" : "FAIL");
                    if (!r.is_pass()) {
                        auto [rd, rn] = ref.get_f32(dsname);
                        fprintf(stderr, "    C++: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", dd[0], dd[1], dd[2], dd[3], dd[4]);
                        fprintf(stderr, "    Ref: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", rd[0], rd[1], rd[2], rd[3], rd[4]);
                    }
                }
            }

            // Compare per-layer
            for (int il = 0; il < n_layers; il++) {
                char name[64];
                std::snprintf(name, sizeof(name), "llm_layer_%d", il);
                ggml_tensor * lt = ggml_graph_get_tensor(gf, name);
                if (lt && ref.has(name)) {
                    std::vector<float> ld((size_t)n_tokens * D);
                    ggml_backend_tensor_get(lt, ld.data(), 0, ld.size() * sizeof(float));
                    if (ctx.stage_observer) ctx.stage_observer(ctx.stage_observer_user, name, ld.data(), ld.size());
                    auto r = ref.compare(name, ld.data(), ld.size());
                    fprintf(stderr, "  diff %s: cos_min=%.6f max_abs=%.2e %s\n", name, r.cos_min, r.max_abs,
                            r.is_pass() ? "PASS" : "FAIL");
                    if (!r.is_pass()) {
                        auto [rd, rn] = ref.get_f32(name);
                        fprintf(stderr, "    C++: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", ld[0], ld[1], ld[2], ld[3], ld[4]);
                        fprintf(stderr, "    Ref: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", rd[0], rd[1], rd[2], rd[3], rd[4]);
                    }
                }
            }

            // Compare final norm
            if (ref.has("llm_final_norm") && out.hidden) {
                if (ctx.stage_observer)
                    ctx.stage_observer(ctx.stage_observer_user, "llm_final_norm", out.hidden, size_t(n_tokens) * D);
                auto r = ref.compare("llm_final_norm", out.hidden, (size_t)n_tokens * D);
                fprintf(stderr, "  diff llm_final_norm: cos_min=%.6f max_abs=%.2e %s\n", r.cos_min, r.max_abs,
                        r.is_pass() ? "PASS" : "FAIL");
            }
            if (ref.has("llm_logits_last") && out.logits && out.n_logits > 0) {
                const float * last = out.logits + size_t(out.n_logits - 1) * out.vocab_size;
                auto r = ref.compare("llm_logits_last", last, size_t(out.vocab_size));
                fprintf(stderr, "  diff llm_logits_last: cos_min=%.6f max_abs=%.2e %s\n", r.cos_min, r.max_abs,
                        r.is_pass() ? "PASS" : "FAIL");
            }
            if (ctx.fine_stage_observer) {
                for (int il = 0; il < n_layers; ++il) {
                    for (const char * suffix :
                         { "attn_norm", "attn", "post_attn", "ffn_norm", "ffn_gate", "ffn_up", "ffn" }) {
                        const std::string fine_name = "llm_layer_" + std::to_string(il) + "." + suffix;
                        if (!ref.has(fine_name)) continue;
                        ggml_tensor * ft = ggml_graph_get_tensor(gf, fine_name.c_str());
                        if (!ft) continue;
                        std::vector<float> values(ggml_nelements(ft));
                        ggml_backend_tensor_get(ft, values.data(), 0, values.size() * sizeof(float));
                        auto r = ref.compare(fine_name, values.data(), values.size());
                        fprintf(stderr, "  diff %s: cos_min=%.6f max_abs=%.2e %s\n", fine_name.c_str(), r.cos_min,
                                r.max_abs, r.is_pass() ? "PASS" : "FAIL");
                    }
                }
            }
        }
    }
    if (ctx.fine_stage_observer && ctx.stage_observer) {
        auto emit_fine = [&](const std::string & fine_name) {
            ggml_tensor * tensor = ggml_graph_get_tensor(gf, fine_name.c_str());
            if (!tensor) return;
            std::vector<float> values(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
            ctx.stage_observer(ctx.stage_observer_user, fine_name.c_str(), values.data(), values.size());
        };
        for (int il = 0; il < n_layers; ++il)
            for (const char * suffix : { "attn_norm", "attn", "post_attn", "ffn_norm", "ffn_gate", "ffn_up", "ffn" })
                emit_fine("llm_layer_" + std::to_string(il) + "." + suffix);
    }

    // Keep graph alive for KV cache extraction by generate()
    out.kv_graph = gf;
    out.kv_graph_ctx = g;
    // Caller must ggml_free(out.kv_graph_ctx) after extracting KV

    return true;
}

bool run_llm_forward(context & ctx, const int32_t * token_ids, int n_tokens, llm_result & out, const image_input * img,
                     bool logits_last_only, bool materialize_hidden, bool populate_kvc) {
    return run_llm_forward_impl(ctx, token_ids, n_tokens, out, img, logits_last_only, materialize_hidden, populate_kvc,
                                1, nullptr);
}

// One decode step per active request. The scalar and continuous paths
// share the decoder math. Token embedding, mRoPE, every projection, FFN
// and LM head process all active columns together. Only attention splits
// into separate KV histories, so a lane can be removed or replaced at
// any step without compacting or copying the surviving caches.
struct decode_lane {
    context::kv_cache * kv;
    int extent;
    ggml_tensor * index = nullptr;
    ggml_tensor * mask = nullptr;
};

static ggml_cgraph * build_decode_step_graph(context & ctx, ggml_context * g, int n_kv, int max_seq,
                                             bool dynamic_kv_index = false, decode_lane * lanes = nullptr,
                                             int batch = 1) {
    decode_lane scalar{ &ctx.kvc, max_seq };
    if (!lanes) lanes = &scalar;
    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int n_heads = (int)lhp.num_attention_heads;
    const int n_kv_heads = (int)lhp.num_key_value_heads;
    const int head_dim = (int)lhp.head_dim;
    const int q_dim = head_dim * n_heads; // != D when head_dim != D/n_heads
    const int n_layers = (int)lhp.num_hidden_layers;
    const float rms_eps = lhp.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);
    const int kv_dim = head_dim * n_kv_heads;

    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // Input: token ID — embedding lookup runs on GPU, no separate mini-graph.
    ggml_tensor * tok_id = ggml_new_tensor_1d(g, GGML_TYPE_I32, batch);
    ggml_set_name(tok_id, "tok_id");
    ggml_set_input(tok_id);

    // Embedding lookup (shape: D × batch)
    ggml_tensor * x = ggml_reshape_2d(g, ggml_get_rows(g, ctx.m.embed_tokens, tok_id), D, batch);

    // mRoPE position IDs grouped by axis (t, h, w, 0)
    ggml_tensor * pos_ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, 4 * batch);
    ggml_set_name(pos_ids, "pos_ids");
    ggml_set_input(pos_ids);

    // Attention mask: F16[max_seq, batch].  0.0 for attended slots, -INF for empty.
    // Caller sets mask[n_kv]=0.0 before each step so the newly-written KV slot
    // is included; mask[n_kv+1..max_seq-1] stay -INF.
    ggml_tensor * kv_mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, max_seq, batch);
    ggml_set_name(kv_mask, "kv_mask");
    ggml_set_input(kv_mask);

    // A graph input selects the cache row without changing any view offsets.
    // The opt-in persistent graph can therefore be allocated once per bucket.
    ggml_tensor * kv_index = nullptr;
    if (dynamic_kv_index) {
        kv_index = ggml_new_tensor_1d(g, GGML_TYPE_I64, batch);
        ggml_set_name(kv_index, "kv_index");
        ggml_set_input(kv_index);
    }

    for (int i = 0; i < batch; ++i) {
        lanes[i].mask = batch == 1 ? kv_mask : ggml_view_1d(g, kv_mask, lanes[i].extent, i * kv_mask->nb[1]);
        if (kv_index) lanes[i].index = batch == 1 ? kv_index : ggml_view_1d(g, kv_index, 1, i * kv_index->nb[0]);
    }

    int sections[4] = {
        lhp.rope_sections[0],
        lhp.rope_sections[1],
        lhp.rope_sections[2],
        lhp.rope_sections[3],
    };

    auto rmsnorm = [&](ggml_tensor * t, ggml_tensor * w) -> ggml_tensor * {
        return ggml_mul(g, ggml_rms_norm(g, t, rms_eps), w);
    };

    ggml_tensor * outputs[kPaddleBatchLimit];
    for (int il = 0; il < n_layers; il++) {
        const auto & ly = ctx.m.llm_layers[il];
        ggml_tensor * residual = x;

        ggml_tensor * normed = rmsnorm(x, ly.attn_norm_w);

        // Q/K/V for one new token per request
        ggml_tensor * Q = model_matmul(ctx, g, ly.q_w, normed);
        if (ly.q_b) Q = ggml_add(g, Q, ly.q_b);
        ggml_tensor * K_new = model_matmul(ctx, g, ly.k_w, normed);
        if (ly.k_b) K_new = ggml_add(g, K_new, ly.k_b);
        ggml_tensor * V_new = model_matmul(ctx, g, ly.v_w, normed);
        if (ly.v_b) V_new = ggml_add(g, V_new, ly.v_b);

        // Reshape: Q (head_dim, n_heads, batch), K/V (head_dim, n_kv_heads, batch)
        Q = ggml_reshape_3d(g, Q, head_dim, n_heads, batch);
        K_new = ggml_reshape_3d(g, K_new, head_dim, n_kv_heads, batch);
        V_new = ggml_reshape_3d(g, V_new, head_dim, n_kv_heads, batch);

        // Qwen3-VL: per-head QK RMSNorm (after reshape, before RoPE — same as
        // prefill)
        if (ly.q_norm_w) {
            Q = ggml_mul(g, ggml_rms_norm(g, Q, rms_eps), ly.q_norm_w);
        }
        if (ly.k_norm_w) {
            K_new = ggml_mul(g, ggml_rms_norm(g, K_new, rms_eps), ly.k_norm_w);
        }

        // Apply mRoPE to Q and K (IMROPE for Qwen3-VL, MROPE for Qwen2/2.5-VL)
        const int rope_type = lhp.mrope_interleaved ? GGML_ROPE_TYPE_IMROPE : GGML_ROPE_TYPE_MROPE;
        Q = ggml_rope_multi(g, Q, pos_ids, nullptr, head_dim, sections, rope_type, 0, lhp.rope_theta, 1.0f, 0.0f, 1.0f,
                            0.0f, 0.0f);
        K_new = ggml_rope_multi(g, K_new, pos_ids, nullptr, head_dim, sections, rope_type, 0, lhp.rope_theta, 1.0f,
                                0.0f, 1.0f, 0.0f, 0.0f);

        K_new = ggml_cont(g, K_new);
        V_new = ggml_cont(g, V_new);

        ggml_tensor * K_flat = ggml_reshape_2d(g, K_new, kv_dim, batch);
        ggml_tensor * V_flat = ggml_reshape_2d(g, V_new, kv_dim, batch);

        for (int i = 0; i < batch; ++i) {
            const auto & cache = *lanes[i].kv;
            const int extent = lanes[i].extent;
            ggml_tensor * q =
                batch == 1 ? Q : ggml_view_3d(g, Q, head_dim, n_heads, 1, Q->nb[1], Q->nb[2], i * Q->nb[2]);
            ggml_tensor * k_row = batch == 1 ? K_flat : ggml_view_1d(g, K_flat, kv_dim, i * K_flat->nb[1]);
            ggml_tensor * v_row = batch == 1 ? V_flat : ggml_view_1d(g, V_flat, kv_dim, i * V_flat->nb[1]);

            // Write K_new/V_new into the backend KV cache at slot n_kv.
            // view_offs varies per step but shape (kv_dim,1) is constant →
            // sched_alloc compatibility check passes → fast-path from step 2 on.
            const int write_extent = dynamic_kv_index ? cache.max_seq : extent;
            ggml_tensor * k_layer =
                ggml_view_2d(g, cache.k, kv_dim, write_extent, cache.k->nb[1], (size_t)il * cache.k->nb[2]);
            ggml_tensor * v_layer =
                ggml_view_2d(g, cache.v, kv_dim, write_extent, cache.v->nb[1], (size_t)il * cache.v->nb[2]);
            if (dynamic_kv_index) {
                // Feed the write nodes directly into attention. This explicit
                // dependency prevents a scheduler from reading the previous row.
                k_layer = ggml_set_rows(g, k_layer, k_row, lanes[i].index);
                v_layer = ggml_set_rows(g, v_layer, v_row, lanes[i].index);
                k_layer = ggml_view_2d(g, k_layer, kv_dim, extent, cache.k->nb[1], 0);
                v_layer = ggml_view_2d(g, v_layer, kv_dim, extent, cache.v->nb[1], 0);
            } else {
                ggml_tensor * k_write = ggml_view_2d(g, cache.k, kv_dim, 1, cache.k->nb[1],
                                                     (size_t)il * cache.k->nb[2] + (size_t)n_kv * cache.k->nb[1]);
                ggml_tensor * v_write = ggml_view_2d(g, cache.v, kv_dim, 1, cache.v->nb[1],
                                                     (size_t)il * cache.v->nb[2] + (size_t)n_kv * cache.v->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(g, k_row, k_write));
                ggml_build_forward_expand(gf, ggml_cpy(g, v_row, v_write));
            }

            // Attention: Q(hd, nh, 1) @ K_full^T(hd, nh, seq) → scores(seq, 1, nh)
            // over a KV read view whose shape stays constant within an attention bucket;
            // kv_mask (0.0 / -INF) limits it to the populated prefix.
            q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // (hd, 1, nh)
            auto cache_attention = [&](ggml_tensor * k_src, ggml_tensor * v_src) {
                ggml_tensor * K_full = ggml_reshape_3d(g, k_src, head_dim, n_kv_heads, extent);
                ggml_tensor * V_full = ggml_reshape_3d(g, v_src, head_dim, n_kv_heads, extent);
                K_full = ggml_permute(g, K_full, 0, 2, 1, 3); // (hd, seq, nkv)
                V_full = ggml_permute(g, V_full, 0, 2, 1, 3);
                ggml_tensor * fa = ggml_flash_attn_ext(g, q, K_full, V_full, lanes[i].mask, attn_scale, 0.0f, 0.0f);
                set_attention_prec(ctx, fa);
                return fa;
            };
            // A quantised cache goes into flash attention as is where the backend
            // supports that, and is dequantised to F32 first where it does not.
            ggml_tensor * attn_out = cache_attention(k_layer, v_layer);
            if (ggml_is_quantized(k_layer->type) &&
                !core_kv::attention_reads_quantized(
                    attn_out, ctx.backend,
                    cache.buf && ggml_backend_buffer_is_host(cache.buf) ? ctx.backend_cpu : nullptr)) {
                attn_out = cache_attention(core_kv::read_view(g, k_layer), core_kv::read_view(g, v_layer));
            }
            outputs[i] = ggml_reshape_2d(g, attn_out, q_dim, 1);
        }
        // Pairwise concatenation preserves column order without repeatedly
        // copying an ever-growing prefix. No cache is gathered here.
        for (int stride = 1; stride < batch; stride *= 2) {
            for (int i = 0; i + stride < batch; i += 2 * stride)
                outputs[i] = ggml_concat(g, outputs[i], outputs[i + stride], 1);
        }
        ggml_tensor * attn_out = outputs[0];

        attn_out = model_matmul(ctx, g, ly.o_w, attn_out);
        if (ly.o_b) attn_out = ggml_add(g, attn_out, ly.o_b);
        x = ggml_add(g, residual, attn_out);

        // FFN
        residual = x;
        normed = rmsnorm(x, ly.ffn_norm_w);
        ggml_tensor * gate = ggml_silu(g, model_matmul(ctx, g, ly.ffn_gate_w, normed));
        ggml_tensor * up = model_matmul(ctx, g, ly.ffn_up_w, normed);
        ggml_tensor * ffn = model_matmul(ctx, g, ly.ffn_down_w, ggml_mul(g, gate, up));
        x = ggml_add(g, residual, ffn);
    }

    // Final norm + logits
    if (ctx.m.output_norm_w) {
        x = rmsnorm(x, ctx.m.output_norm_w);
        if (!ctx.stage_dump_dir.empty()) {
            ggml_set_name(x, "decode_final_norm");
            ggml_set_output(x);
        }
    }
    ggml_tensor * lm_head = ctx.m.lm_head_w;
    if (!lm_head && lhp.tie_word_embeddings && ctx.m.embed_tokens) {
        lm_head = ctx.m.embed_tokens;
    }
    if (lm_head) {
        x = model_matmul(ctx, g, lm_head, x);
    }
    ggml_set_name(x, "logits");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    return gf;
}

// Greedy argmax with no-repeat-ngram blocking. Plain greedy decoding loops on
// repetitive document text; banning any token that would complete an already-
// seen n-gram of size `ngram` breaks those loops deterministically. ngram<=1
// disables. Mirrors the helper in internvl2_ocr.cpp.
// Shared greedy no-repeat-ngram argmax (core/no_repeat_ngram.h, hermetically
// tested; also used by internvl2_ocr.cpp and deepseek_ocr2.cpp).
using core_decode::argmax_no_repeat_ngram;

bool generate(context & ctx, const float * image_embeds, int n_image_tokens, int embed_dim,
              const int32_t * grid_thw, // actual image grid (t,h,w) for mRoPE
              const int32_t * prompt_token_ids, int n_prompt_tokens, int max_new_tokens, generate_result & out) {
    out = {};
    // Stage dumps cover the first recognition of a context only.
    struct dump_call_guard {
        context & c;
        ~dump_call_guard() {
            if (!c.stage_dump_dir.empty()) ++c.stage_dump_call;
        }
    } dump_guard{ ctx };
    // Diagnostic teacher forcing (default off): CRISPEMBED_QWEN2VL_FORCE_IDS
    // names a file of whitespace-separated token IDs that replace the greedy
    // choice step by step, so every generated position of a candidate is
    // conditioned on the same prefix as the reference run whose logits it is
    // compared with. Generation stops where the forced list ends.
    // CRISPEMBED_QWEN2VL_FORCE_FROM_CALL=N leaves the first N recognitions of
    // a context free-running (decoded agreement) and forces the later ones;
    // CRISPEMBED_QWEN2VL_STAGE_DUMP_CALL selects which recognition is dumped.
    std::vector<int32_t> forced_ids;
    const char * force_from = getenv("CRISPEMBED_QWEN2VL_FORCE_FROM_CALL");
    const bool force_this_call = !force_from || !*force_from || ctx.stage_dump_call >= atoi(force_from);
    if (const char * forced_path = getenv("CRISPEMBED_QWEN2VL_FORCE_IDS"); forced_path && force_this_call) {
        if (*forced_path) {
            if (FILE * f = std::fopen(forced_path, "r")) {
                int v = 0;
                while (std::fscanf(f, "%d", &v) == 1) forced_ids.push_back(v);
                std::fclose(f);
            }
            if (forced_ids.empty()) return false;
            max_new_tokens = std::min<int>(max_new_tokens, (int)forced_ids.size());
        }
    }
    auto force_choice = [&](int step, int chosen) {
        return step < (int)forced_ids.size() ? forced_ids[(size_t)step] : chosen;
    };
    const int dump_decode_steps = [] {
        const char * e = getenv("CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS");
        return e && *e ? std::max(0, atoi(e)) : kStageDumpDecodeSteps;
    }();
    if (!prompt_token_ids || n_prompt_tokens <= 0 || max_new_tokens <= 0 ||
        (ctx.is_mineru25_pro &&
         (!core_env::on(mineru25_profile::gate) || n_prompt_tokens >= mineru25_profile::context_length ||
          max_new_tokens > mineru25_profile::context_length - n_prompt_tokens)))
        return false;
    std::vector<int32_t> mineru_history;
    if (ctx.is_mineru25_pro) mineru_history.assign(prompt_token_ids, prompt_token_ids + n_prompt_tokens);
    if (ctx.is_teleocr) {
        out = {};
        if (!core_env::on("CRISPEMBED_TELEOCR") || !prompt_token_ids || n_prompt_tokens <= 0 || max_new_tokens <= 0 ||
            (int64_t)n_prompt_tokens + max_new_tokens > ctx.m.lhp.max_position_embeddings ||
            (image_embeds && embed_dim != (int)ctx.m.lhp.hidden_size))
            return false;
        for (int i = 0; i < n_prompt_tokens; ++i)
            if (prompt_token_ids[i] < 0 || prompt_token_ids[i] >= (int)ctx.m.lhp.vocab_size) return false;
        if (image_embeds && (n_image_tokens <= 0 || !grid_thw || grid_thw[0] != 1 ||
                             (int64_t)grid_thw[1] * grid_thw[2] / 4 != n_image_tokens ||
                             std::count(prompt_token_ids, prompt_token_ids + n_prompt_tokens,
                                        (int32_t)ctx.m.lhp.image_token_id) != n_image_tokens))
            return false;
    }
    const bool bench = ctx.bench;
    auto t_gen_total = std::chrono::steady_clock::now();
    const bool dbg_t = qwen2vl_ocr::qwen_dbg();
    auto t_stage = qwen2vl_ocr::qwen_clock::now();
    auto stage_ms = [&](const char * name) {
        if (!dbg_t) return;
        auto now = qwen2vl_ocr::qwen_clock::now();
        fprintf(stderr, "  [time] llm.%s %lldms\n", name,
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - t_stage).count());
        t_stage = now;
    };

    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int V = (int)lhp.vocab_size;
    const int n_layers = (int)lhp.num_hidden_layers;
    const int n_kv_heads = (int)lhp.num_key_value_heads;
    const int head_dim = (int)lhp.head_dim;
    const int kv_dim = head_dim * n_kv_heads;

    std::vector<uint8_t> prompt_seen;
    std::vector<int> output_counts;
    std::vector<float> processed_logits;
    if (ctx.is_teleocr) {
        prompt_seen.assign(V, 0);
        output_counts.assign(V, 0);
        processed_logits.resize(V);
        for (int i = 0; i < n_prompt_tokens; ++i) prompt_seen[prompt_token_ids[i]] = 1;
    }
    auto process_logits = [&](const float * logits) -> const float * {
        if (!ctx.is_teleocr) return logits;
        std::copy_n(logits, V, processed_logits.data());
        for (int token = 0; token < V; ++token) {
            float & value = processed_logits[token];
            if (prompt_seen[token] || output_counts[token])
                value = value < 0.0f ? value * ctx.repetition_penalty : value / ctx.repetition_penalty;
            if (output_counts[token]) value -= ctx.presence_penalty + ctx.frequency_penalty * output_counts[token];
        }
        return processed_logits.data();
    };
    auto is_eos = [&](int token) {
        if (ctx.is_mineru25_pro) return mineru25_profile::is_eos(token);
        return ctx.matches_eos(token) || (ctx.is_teleocr && token == 151643);
    };

    // ── Step 1: Prefill — full forward pass to get logits + KV cache ──
    image_input img_in = {};
    if (image_embeds && n_image_tokens > 0) {
        img_in.image_embeds = image_embeds;
        img_in.n_image_tokens = n_image_tokens;
        img_in.grid_thw = grid_thw; // actual spatial grid for mRoPE
        img_in.n_images = 1;
        // Qwen3-VL: deepstack embeds passed via context temporary
        img_in.deepstack_embeds = ctx.deepstack_embeds_tmp;
        img_in.n_deepstack = ctx.n_deepstack_tmp;
    }

    // Stay inside the model's positions (TeleOCR and MinerU are checked above
    // and are unaffected): a larger request is clamped and reported.
    max_new_tokens = core_decode::clamp_new_tokens(max_new_tokens, (int)ctx.m.lhp.max_position_embeddings,
                                                   n_prompt_tokens, "qwen2vl_ocr");
    if (max_new_tokens <= 0) return false;

    // Pre-allocate backend KV cache before prefill so run_llm_forward can write
    // K/V directly into it (eliminates n_layers GPU→CPU→GPU round-trips).
    const bool no_kv_cache =
        ctx.is_mineru25_pro ? core_env::on("CRISPEMBED_NO_KV_CACHE") : core_env::on("CRISPEMBED_NO_KV_CACHE");
    bool pre_alloc_ok = !no_kv_cache && alloc_kv_cache(ctx, n_prompt_tokens + max_new_tokens);
    if (!no_kv_cache && !pre_alloc_ok) {
        // Out of device memory. Going on without the cache recomputes the whole
        // sequence per token in a still larger graph, which is what aborted
        // ggml; the caller retries the page smaller instead (core/vlm_fit.h).
        fprintf(stderr, "qwen2vl_ocr: not generating without a KV cache\n");
        return false;
    }

    // ── Prefill: full forward pass, extract KV cache ──
    llm_result prefill = {};
    bool ok =
        run_llm_forward(ctx, prompt_token_ids, n_prompt_tokens, prefill, (img_in.image_embeds) ? &img_in : nullptr,
                        /*logits_last_only=*/true,
                        /*materialize_hidden=*/false,
                        /*populate_kvc=*/pre_alloc_ok);
    if (!ok || !prefill.logits) {
        if (prefill.hidden) free(prefill.hidden);
        if (prefill.logits) free(prefill.logits);
        fprintf(stderr, "qwen2vl_ocr: prefill failed\n");
        return false;
    }
    stage_ms("prefill");
    core_vlm_fit::mem_report("qwen2vl_ocr", "after prefill", ctx.sched, ctx.backend,
                             ctx.kvc.buf ? ggml_backend_buffer_get_size(ctx.kvc.buf) : 0);
    if (bench) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_gen_total)
                      .count();
        fprintf(stderr, "[qwen2vl-bench] prefill: %lldms\n", (long long)ms);
    }

    bool backend_kv_ok = pre_alloc_ok;
    bool kv_ok = backend_kv_ok;

    if (pre_alloc_ok) {
        // K/V already written to kvc by the prefill graph — free the graph now.
        if (prefill.kv_graph_ctx) {
            ggml_free(prefill.kv_graph_ctx);
            prefill.kv_graph_ctx = nullptr;
        }
        prefill.kv_graph = nullptr;
    } else {
        // Legacy fallback: extract K/V from prefill side-output tensors.
        kv_ok = (prefill.kv_graph != nullptr) && !no_kv_cache;
        if (kv_ok) {
            backend_kv_ok = alloc_kv_cache(ctx, n_prompt_tokens + max_new_tokens);
            if (backend_kv_ok) {
                const size_t kv_seed_sz = (size_t)kv_dim * n_prompt_tokens;
                std::vector<float> kv_seed(kv_seed_sz);
                std::vector<ggml_fp16_t> kv_seed_f16(kv_seed_sz);
                for (int il = 0; il < n_layers; il++) {
                    char name[64];
                    std::snprintf(name, sizeof(name), "k_out_%d", il);
                    ggml_tensor * kt = ggml_graph_get_tensor(prefill.kv_graph, name);
                    std::snprintf(name, sizeof(name), "v_out_%d", il);
                    ggml_tensor * vt = ggml_graph_get_tensor(prefill.kv_graph, name);
                    if (!kt || !vt) {
                        backend_kv_ok = false;
                        break;
                    }
                    ggml_backend_tensor_get(kt, kv_seed.data(), 0, kv_seed_sz * sizeof(float));
                    if (ctx.kvc.k->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_set(ctx.kvc.k, kv_seed.data(), (size_t)il * ctx.kvc.k->nb[2],
                                                kv_seed_sz * sizeof(float));
                    } else {
                        for (size_t i = 0; i < kv_seed_sz; i++) kv_seed_f16[i] = ggml_fp32_to_fp16(kv_seed[i]);
                        ggml_backend_tensor_set(ctx.kvc.k, kv_seed_f16.data(), (size_t)il * ctx.kvc.k->nb[2],
                                                kv_seed_sz * sizeof(ggml_fp16_t));
                    }
                    ggml_backend_tensor_get(vt, kv_seed.data(), 0, kv_seed_sz * sizeof(float));
                    if (ctx.kvc.v->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_set(ctx.kvc.v, kv_seed.data(), (size_t)il * ctx.kvc.v->nb[2],
                                                kv_seed_sz * sizeof(float));
                    } else {
                        for (size_t i = 0; i < kv_seed_sz; i++) kv_seed_f16[i] = ggml_fp32_to_fp16(kv_seed[i]);
                        ggml_backend_tensor_set(ctx.kvc.v, kv_seed_f16.data(), (size_t)il * ctx.kvc.v->nb[2],
                                                kv_seed_sz * sizeof(ggml_fp16_t));
                    }
                }
                if (!backend_kv_ok) free_kv_cache(ctx);
            }
        }
        stage_ms("kv_extract");
    }

    // Greedy: argmax prefill logits at last position
    out.token_confidences.clear();
    const int prefill_logit_row = (prefill.n_logits == n_prompt_tokens) ? (n_prompt_tokens - 1) : 0;
    const float * last_logits = process_logits(prefill.logits + (size_t)prefill_logit_row * V);
    const int no_repeat_ngram = ctx.no_repeat_ngram;
    auto initial_choice = ctx.is_mineru25_pro ? mineru25_profile::greedy_choice(last_logits, V, mineru_history)
                                              : mineru25_profile::token_choice{};
    int best_id = ctx.is_mineru25_pro ? initial_choice.id
                                      : argmax_no_repeat_ngram(last_logits, V, out.token_ids, no_repeat_ngram);
    if (best_id < 0 || best_id >= V) {
        if (prefill.hidden) free(prefill.hidden);
        free(prefill.logits);
        if (prefill.kv_graph_ctx) ggml_free(prefill.kv_graph_ctx);
        fprintf(stderr, "qwen2vl_ocr: non-finite or fully masked logits\n");
        return false;
    }
    float best_score = last_logits[best_id];

    // Confidence: numerically-stable softmax for winning token
    if (ctx.is_mineru25_pro) {
        out.token_confidences.push_back(initial_choice.probability);
    } else {
        float max_l = best_score;
        float sum_exp = 0.0f;
        for (int v = 0; v < V; v++) sum_exp += expf(last_logits[v] - max_l);
        out.token_confidences.push_back(expf(best_score - max_l) / sum_exp);
    }

    if (prefill.hidden) free(prefill.hidden);
    free(prefill.logits);
    // Free prefill graph context if not already freed in the pre_alloc_ok branch
    if (prefill.kv_graph_ctx) ggml_free(prefill.kv_graph_ctx);

    best_id = force_choice(0, best_id);
    out.token_ids.push_back(best_id);
    if (ctx.is_teleocr) ++output_counts[best_id];
    if (ctx.is_mineru25_pro) mineru_history.push_back(best_id);
    if (ctx.verbosity >= 1) {
        fprintf(stderr, "  gen[0]: token=%d score=%.2f (prefill)\n", best_id, best_score);
    }

    if (is_eos(best_id) || max_new_tokens <= 1) return true;
    core_decode::repetition_guard repeat_guard;
    repeat_guard.push(best_id);

    // ── Decode: single-token steps with KV cache ──
    long long decode_total_ms = 0;
    int decode_steps = 0;
    int n_kv = n_prompt_tokens; // grows each step
    const int rope_delta = prefill.rope_delta;

    // Attention mask shared across steps: F16[max_seq_kv, 1].
    // Slots [0..n_prompt_tokens-1] are pre-populated by prefill.
    // Each decode step sets mask[n_kv]=0.0 before compute so the just-written
    // KV slot is visible to flash_attn; slots beyond are kept at -INF.
    int max_seq_kv = ctx.kvc.max_seq;
    std::vector<ggml_fp16_t> kv_mask_data((size_t)max_seq_kv, ggml_fp32_to_fp16(-INFINITY));
    if (backend_kv_ok) {
        for (int i = 0; i < n_prompt_tokens; i++) kv_mask_data[i] = ggml_fp32_to_fp16(0.0f);
    }

    // Logits buffer reused every step.
    std::vector<float> logits_data(V);

    // One persistent decode graph per 256-token attention bucket (set_rows KV
    // write at a graph-input row). Opt-in per profile; all keep the
    // rebuild-every-step path as the default.
    const bool paddle_reuse = qwen2vl_decode_policy::paddle_reuse_decode_graph(
        ctx.paddle_upstream_profile, backend_kv_ok && ctx.kvc.k && ctx.kvc.k->type == GGML_TYPE_F16,
        core_env::on("CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH"));
    const bool reuse_decode =
        backend_kv_ok && ((ctx.is_mineru25_pro && core_env::on("CRISPEMBED_MINERU25_PRO_REUSE_DECODE_GRAPH")) ||
                          (ctx.is_teleocr && core_env::on("CRISPEMBED_TELEOCR_REUSE_DECODE_GRAPH")) || paddle_reuse);
    int decode_graph_builds = 0;
    const bool bucket_attention = reuse_decode || (backend_kv_ok && ggml_is_quantized(ctx.kvc.k->type));
    struct decode_graph_owner {
        context & owner;
        std::vector<uint8_t> meta;
        ggml_context * g = nullptr;
        ggml_cgraph * gf = nullptr;
        int attention_extent = 0;
        ~decode_graph_owner() {
            if (g) {
                ggml_backend_sched_reset(owner.sched);
                ggml_free(g);
            }
        }
    } cached{ ctx, {}, nullptr, nullptr, 0 };

    for (int gen = 1; gen < max_new_tokens; gen++) {
        auto t_step = std::chrono::steady_clock::now();
        if (!kv_ok || !backend_kv_ok) {
            // Fallback: full recompute (no KV cache available).
            std::vector<int32_t> all_tokens(prompt_token_ids, prompt_token_ids + n_prompt_tokens);
            for (auto id : out.token_ids) all_tokens.push_back(id);

            llm_result fwd = {};
            ok = run_llm_forward(ctx, all_tokens.data(), (int)all_tokens.size(), fwd,
                                 (img_in.image_embeds) ? &img_in : nullptr);
            if (!ok || !fwd.logits) {
                if (fwd.hidden) free(fwd.hidden);
                if (fwd.logits) free(fwd.logits);
                return false;
            }
            last_logits = process_logits(fwd.logits + (size_t)((int)all_tokens.size() - 1) * V);
            if (ctx.is_mineru25_pro) {
                const auto choice = mineru25_profile::greedy_choice(last_logits, V, mineru_history);
                best_id = choice.id;
                best_score = choice.logit;
                if (best_id < 0) {
                    if (fwd.hidden) free(fwd.hidden);
                    free(fwd.logits);
                    if (fwd.kv_graph_ctx) ggml_free(fwd.kv_graph_ctx);
                    return false;
                }
                out.token_confidences.push_back(choice.probability);
            } else {
                if (ctx.is_teleocr) {
                    best_id = argmax_no_repeat_ngram(last_logits, V, out.token_ids, no_repeat_ngram);
                    best_score = last_logits[best_id];
                } else {
                    best_id = 0;
                    best_score = -INFINITY;
                    for (int v = 0; v < V; v++) {
                        if (last_logits[v] > best_score) {
                            best_score = last_logits[v];
                            best_id = v;
                        }
                    }
                }
                float max_l = best_score;
                float sum_exp = 0.0f;
                for (int v = 0; v < V; v++) sum_exp += expf(last_logits[v] - max_l);
                out.token_confidences.push_back(expf(best_score - max_l) / sum_exp);
            }
            if (fwd.hidden) free(fwd.hidden);
            free(fwd.logits);
            if (fwd.kv_graph_ctx) ggml_free(fwd.kv_graph_ctx);
        } else {
            // ── KV-cached decode step ──
            auto t_decode = qwen_clock::now();
            int pos = n_kv;
            int rope_pos = pos + rope_delta;

            // Unmask this step's write slot before building the graph so the
            // ggml_cpy → flash_attn_ext ordering in the graph is correct.
            kv_mask_data[n_kv] = ggml_fp32_to_fp16(0.0f);

            // Read only a 256-token bucket around the populated prefix. The
            // future cache remains allocated, but a quantized-cache fallback
            // also avoids casting the entire reservation to F32. Keep shapes
            // stable between bucket boundaries for scheduler reuse.
            const int attention_extent =
                bucket_attention ? std::min(max_seq_kv, ((n_kv + 256) / 256) * 256) : max_seq_kv;
            if (reuse_decode && cached.g && attention_extent != cached.attention_extent) {
                ggml_backend_sched_reset(ctx.sched);
                ggml_free(cached.g);
                cached.g = nullptr;
                cached.gf = nullptr;
            }
            const bool first_cached_step = reuse_decode && !cached.g;
            ggml_context * g = cached.g;
            ggml_cgraph * gf = cached.gf;
            if (!reuse_decode || first_cached_step) {
                if (reuse_decode) cached.meta.resize(ctx.compute_meta.size());
                ggml_init_params ip{ ctx.compute_meta.size(),
                                     reuse_decode ? cached.meta.data() : ctx.compute_meta.data(), true };
                g = ggml_init(ip);
                if (!g) return false;
                gf = build_decode_step_graph(ctx, g, n_kv, attention_extent, reuse_decode);
                ++decode_graph_builds;
                if (reuse_decode) {
                    cached.g = g;
                    cached.gf = gf;
                    cached.attention_extent = attention_extent;
                }
                ggml_backend_sched_reset(ctx.sched);
                if (!ggml_backend_sched_alloc_graph(ctx.sched, gf)) {
                    fprintf(stderr, "qwen2vl_ocr: decode step alloc failed\n");
                    core_sched::note_failure();
                    if (!reuse_decode) {
                        ggml_backend_sched_reset(ctx.sched);
                        ggml_free(g);
                    }
                    return false;
                }
            }
            long long build_ms = qwen_ms_since(t_decode);
            auto t_part = qwen_clock::now();

            // Set inputs: tok_id replaces the old tok_emb (embedding runs on GPU).
            ggml_tensor * tid = ggml_graph_get_tensor(gf, "tok_id");
            ggml_backend_tensor_set(tid, &best_id, 0, sizeof(int32_t));

            int32_t pos_data[4] = { rope_pos, rope_pos, rope_pos, 0 };
            ggml_tensor * pi = ggml_graph_get_tensor(gf, "pos_ids");
            ggml_backend_tensor_set(pi, pos_data, 0, 4 * sizeof(int32_t));

            ggml_tensor * km = ggml_graph_get_tensor(gf, "kv_mask");
            if (reuse_decode) {
                const int64_t row = n_kv;
                ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "kv_index"), &row, 0, sizeof(row));
            }
            // Upload the whole mask every step, also for the persistent graph:
            // ggml-alloc frees graph inputs after their last consumer, so the
            // mask's memory holds intermediates from the previous compute.
            ggml_backend_tensor_set(km, kv_mask_data.data(), 0, size_t(attention_extent) * sizeof(ggml_fp16_t));
            long long upload_ms = qwen_ms_since(t_part);
            t_part = qwen_clock::now();

            const ggml_status decode_status = ggml_backend_sched_graph_compute(ctx.sched, gf);
            if (decode_status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "qwen2vl_ocr: decode step compute failed\n");
                if (decode_status == GGML_STATUS_ALLOC_FAILED) core_sched::note_failure();
                if (!reuse_decode) {
                    ggml_backend_sched_reset(ctx.sched);
                    ggml_free(g);
                }
                return false;
            }
            long long compute_ms = qwen_ms_since(t_part);
            t_part = qwen_clock::now();

            // Read logits + greedy argmax.
            ggml_tensor * logits_t = ggml_graph_get_tensor(gf, "logits");
            ggml_backend_tensor_get(logits_t, logits_data.data(), 0, V * sizeof(float));
            if (!ctx.stage_dump_dir.empty() && gen <= dump_decode_steps)
                stage_dump(ctx, "decode" + std::to_string(gen) + "_logits", logits_data.data(), V);
            if (!ctx.stage_dump_dir.empty() && gen <= kStageDumpDecodeSteps)
                stage_dump_tensor(ctx, gf, "decode_final_norm", "decode" + std::to_string(gen) + "_final_norm");
            if (ctx.is_mineru25_pro) {
                const auto choice = mineru25_profile::greedy_choice(logits_data.data(), V, mineru_history);
                best_id = choice.id;
                best_score = choice.logit;
                if (best_id < 0) {
                    fprintf(stderr, "qwen2vl_ocr: non-finite or fully masked decode logits (step %d)\n", gen);
                    if (!reuse_decode) ggml_free(g);
                    return false;
                }
                out.token_confidences.push_back(choice.probability);
            } else {
                const float * scores = process_logits(logits_data.data());
                best_id = argmax_no_repeat_ngram(scores, V, out.token_ids, no_repeat_ngram);
                best_score = scores[best_id];
                float max_l = best_score;
                float sum_exp = 0.0f;
                for (int v = 0; v < V; v++) sum_exp += expf(scores[v] - max_l);
                out.token_confidences.push_back(expf(best_score - max_l) / sum_exp);
            }

            n_kv++;
            long long read_ms = qwen_ms_since(t_part);
            if (dbg_t) {
                fprintf(stderr,
                        "  [time] llm.decode gen=%d build=%lldms upload=%lldms "
                        "compute=%lldms read=%lldms total=%lldms\n",
                        gen, build_ms, upload_ms, compute_ms, read_ms, qwen_ms_since(t_decode));
            }

            if (!reuse_decode) ggml_free(g);
        }

        best_id = force_choice(gen, best_id);
        out.token_ids.push_back(best_id);
        if (ctx.is_teleocr) ++output_counts[best_id];
        if (ctx.is_mineru25_pro) mineru_history.push_back(best_id);
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  gen[%d]: token=%d score=%.2f%s\n", gen, best_id, best_score, kv_ok ? " (cached)" : "");
        }
        if (bench) {
            auto step_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_step)
                    .count();
            decode_total_ms += step_ms;
            decode_steps++;
            fprintf(stderr, "[qwen2vl-bench] decode_step[%d]: %lldms\n", gen, (long long)step_ms);
        }
        if (is_eos(best_id)) break;
        if (repeat_guard.push(best_id)) {
            core_decode::report_repetition_stop("qwen2vl_ocr", repeat_guard, (int)out.token_ids.size());
            break;
        }
    }

    if (bench) {
        fprintf(stderr, "[qwen2vl-bench] decode_total: %lldms (%d steps)\n", decode_total_ms, decode_steps);
        fprintf(stderr, "[qwen2vl-bench] decode_graphs: reuse=%d builds=%d steps=%d\n", reuse_decode ? 1 : 0,
                decode_graph_builds, decode_steps);
        auto total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_gen_total)
                .count();
        fprintf(stderr, "[qwen2vl-bench] total: %lldms\n", (long long)total_ms);
    }

    return true;
}

} // namespace qwen2vl_ocr

// ── GPT-2 BPE byte decoder ───────────────────────────────────────────

namespace {

// Decode a sequence of GPT-2 BPE token IDs to UTF-8 text via the shared
// core_bpe decoder (inverse of byte_encoder(); 'Ġ' -> space, etc.).
std::string gpt2_bpe_decode(const std::vector<int32_t> & ids, const std::vector<std::string> & vocab) {
    std::string merged;
    for (int32_t id : ids)
        if (id >= 0 && id < (int32_t)vocab.size()) merged += vocab[id];
    return core_bpe::unicode_to_bytes(merged);
}

// SentencePiece-style decode (ERNIE-4.5 / PaddleOCR-VL). Tokens are raw UTF-8
// with ▁ (U+2581) as the space marker and <0xXX> byte tokens for raw bytes.
std::string spm_decode(const std::vector<int32_t> & ids, const std::vector<std::string> & vocab) {
    std::string merged;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t)vocab.size()) continue;
        const std::string & t = vocab[id];
        // <0xXX> byte token -> the raw byte
        if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
            int hi = t[3], lo = t[4];
            auto hexv = [](int c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return 0;
            };
            merged += (char)((hexv(hi) << 4) | hexv(lo));
        } else {
            merged += t;
        }
    }
    // Replace ▁ (U+2581, bytes e2 96 81) with a space.
    std::string out;
    for (size_t i = 0; i < merged.size();) {
        if (i + 3 <= merged.size() && (uint8_t)merged[i] == 0xe2 && (uint8_t)merged[i + 1] == 0x96 &&
            (uint8_t)merged[i + 2] == 0x81) {
            out += ' ';
            i += 3;
        } else {
            out += merged[i++];
        }
    }
    return out;
}

} // namespace

// ── C ABI wrapper ────────────────────────────────────────────────────

struct qwen2vl_ocr_context {
    qwen2vl_ocr::context inner;
    BPETokenizer tokenizer;
    bool has_tokenizer = false;
    bool tokenizer_can_encode = false;
    bool use_qari_default_prompt = false;
    // Qwen3-VL's chat template adds NO default system message (Qwen2-VL's
    // does). Set for arch "qwen3vl" in post_load_init; the stage diff against
    // transformers showed 11 extra leading tokens otherwise.
    bool no_default_system = false;
    std::string prompt = "Describe this image.";
    std::vector<int32_t> prompt_ids; // cached tokenized prompt
    int max_tokens = 2048;
    std::unordered_set<int32_t> special_tokens;
    qwen2vl_ocr::owned_result last;

    void clear_last() { last.clear(); }

    // Special token IDs (from GGUF metadata)
    int32_t im_start_id = 151644;
    int32_t im_end_id = 151645;
    int32_t system_id = 8948;     // "system" token
    int32_t user_id = 872;        // "user" token
    int32_t assistant_id = 77091; // "assistant" token
    int32_t newline_id = 198;     // "\n" token
    int32_t vision_start_id = 151652;
    int32_t image_pad_id = 151655;
    int32_t vision_end_id = 151653;

    // PaddleOCR-VL (ERNIE-4.5) uses a different chat template with no <|im_*|>
    // tokens; it wraps the turn as "<|begin_of_sentence|>User: <image>\nOCR:\n
    // Assistant:". Detected at load time from general.name / image token.
    bool is_paddleocr = false;
    bool paddle_eos_matches_profile = false;
    // Generation prompt after the user turn. PaddleOCR-VL v1.0's template uses
    // "Assistant: "; 1.5/1.6/1.8 use "Assistant:\n". Taken from GGUF
    // paddleocr_vl.generation_prompt when the converter recorded it (legacy
    // GGUFs keep "Assistant: "); CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15=1/0
    // forces "Assistant:\n"/"Assistant: " for A/B.
    std::string paddle_generation_prompt = "Assistant: ";
    int32_t begin_of_sentence_id = 100273; // <|begin_of_sentence|>

    // olmOCR (Qwen2.5-VL document fine-tune): its reference pipeline sends the
    // instruction text BEFORE the image in the user turn and the model answers
    // in markdown with a YAML front-matter block. Detected at load time from
    // the path / general.name.
    bool is_olmocr = false;

    // Tokenize a text string via BPE. Falls back to hardcoded IDs if no
    // tokenizer.
    std::vector<int32_t> tokenize(const std::string & text) {
        if (has_tokenizer && tokenizer_can_encode) {
            if (inner.is_mineru25_pro) {
                // These seven added tokens are not <|...|>-shaped; the
                // generic Qwen tokenizer otherwise splits them as ordinary
                // punctuation. Required by text-only cross-page table input.
                const auto & vocab = tokenizer.get_vocab();
                std::vector<int32_t> ids;
                size_t pos = 0;
                while (pos < text.size()) {
                    size_t at = std::string::npos;
                    int32_t special = -1;
                    for (int32_t id = 151661; id <= 151667 && id < int32_t(vocab.size()); ++id) {
                        const size_t found = text.find(vocab[id], pos);
                        if (found < at) {
                            at = found;
                            special = id;
                        }
                    }
                    const auto ordinary = tokenizer.encode(text.substr(pos, at == std::string::npos ? at : at - pos));
                    ids.insert(ids.end(), ordinary.ids.begin(), ordinary.ids.end());
                    if (special < 0) break;
                    ids.push_back(special);
                    pos = at + vocab[special].size();
                }
                return ids;
            }
            auto enc = tokenizer.encode(text);
            // BPETokenizer.encode() adds BOS/EOS — strip them for raw text
            // We just want the raw token IDs without special tokens
            return enc.ids;
        }
        // Fallback: return empty (caller uses hardcoded defaults)
        return {};
    }

    // Build full chat-format token sequence with image placeholders
    std::vector<int32_t> build_token_ids(int n_image_tokens, const char * paddle_prompt = nullptr) {
        std::vector<int32_t> ids;

        if (inner.is_mineru25_pro) {
            // Tokenize the complete rendered template: adjacent newlines in a
            // text-only custom prompt may form one BPE token with the role's
            // newline. Concatenating separately tokenized fragments is wrong.
            std::string rendered = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                                   "<|im_start|>user\n";
            if (n_image_tokens > 0) {
                rendered += "<|vision_start|>";
                for (int i = 0; i < n_image_tokens; ++i) rendered += "<|image_pad|>";
                rendered += "<|vision_end|>";
            }
            rendered += prompt;
            rendered += "<|im_end|>\n<|im_start|>assistant\n";
            return tokenize(rendered);
        }

        // PaddleOCR-VL (ERNIE-4.5) template:
        //   <|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|>...
        //   <|IMAGE_END|>\nOCR:\nAssistant:
        // The <|im_*|> ids (151644/151645) are out of range for the 103424-row
        // ERNIE embedding table, so this path must NOT use the Qwen chat format.
        if (is_paddleocr) {
            ids.push_back(begin_of_sentence_id);
            auto up = tokenize("User: ");
            ids.insert(ids.end(), up.begin(), up.end());
            ids.push_back(vision_start_id);
            for (int i = 0; i < n_image_tokens; i++) ids.push_back(image_pad_id);
            ids.push_back(vision_end_id);
            // Faithful to chat_template.jinja: the image block is immediately
            // followed by the user text ("OCR:"), a newline, then the generation
            // prompt. v1.0 uses "Assistant: " (WITH a trailing space — dropping it
            // makes v1.0 emit </s> before any text); 1.5+ use "Assistant:\n"
            // (see paddle_generation_prompt). All one BPE segment.
            auto tail =
                tokenize((paddle_prompt ? std::string(paddle_prompt) : prompt) + "\n" + paddle_generation_prompt);
            ids.insert(ids.end(), tail.begin(), tail.end());
            return ids;
        }

        // <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
        // Qari-OCR is used WITHOUT a system message (just the user turn with
        // the image + OCR instruction), so skip the system block in that mode.
        // Qwen2-VL's chat template prepends a default system message when none
        // is supplied. Include it (set CRISPEMBED_QARI_NO_SYSTEM=1 to drop it).
        if (inner.is_mineru25_pro ||
            ((inner.is_teleocr || !core_env::on("CRISPEMBED_QARI_NO_SYSTEM")) && !no_default_system)) {
            ids.push_back(im_start_id);
            ids.push_back(system_id);
            ids.push_back(newline_id);
            // "You are a helpful assistant."
            auto sys_tokens = tokenize("You are a helpful assistant.");
            if (sys_tokens.empty()) {
                ids.insert(ids.end(), { 2610, 525, 264, 10950, 17847, 13 });
            } else {
                ids.insert(ids.end(), sys_tokens.begin(), sys_tokens.end());
            }
            ids.push_back(im_end_id);
            ids.push_back(newline_id);
        }

        // <|im_start|>user\n
        ids.push_back(im_start_id);
        ids.push_back(user_id);
        ids.push_back(newline_id);

        auto push_prompt_text = [&]() {
            if (inner.is_mineru25_pro) {
                ids.insert(ids.end(), prompt_ids.begin(), prompt_ids.end());
                return;
            }
            if (!prompt_ids.empty()) {
                ids.insert(ids.end(), prompt_ids.begin(), prompt_ids.end());
            } else {
                auto toks = tokenize(prompt);
                if (toks.empty()) {
                    // Fallback: "Describe this image."
                    ids.insert(ids.end(), { 74785, 419, 2168, 13 });
                } else {
                    ids.insert(ids.end(), toks.begin(), toks.end());
                }
            }
        };
        auto push_vision_block = [&]() {
            if (inner.is_mineru25_pro && n_image_tokens == 0) return;
            ids.push_back(vision_start_id);
            for (int i = 0; i < n_image_tokens; i++) ids.push_back(image_pad_id);
            ids.push_back(vision_end_id);
        };

        // olmOCR's reference request places the instruction text BEFORE the
        // image in the user turn; the chat template renders content items in
        // order, so the token stream must match. Every other model here uses
        // image-first.
        if (is_olmocr) {
            push_prompt_text();
            push_vision_block();
        } else {
            push_vision_block();
            push_prompt_text();
        }

        // <|im_end|>\n<|im_start|>assistant\n
        ids.push_back(im_end_id);
        ids.push_back(newline_id);
        ids.push_back(im_start_id);
        ids.push_back(assistant_id);
        ids.push_back(newline_id);

        return ids;
    }
};

// Shared post-load init: load tokenizer from GGUF, set special IDs
static bool post_load_init(qwen2vl_ocr_context * ctx, const char * gguf_path) {
    // Stage-by-stage comparison against a reference GGUF (vis_patch_embed,
    // vis_layer_N, mrope_positions, llm_embed, llm_layer_N, llm_post_ds_N,
    // llm_final_norm) - e.g. tools/ci-heavy/qwen3vl_stage_diff.py. The compare
    // code in this file was unreachable before: nothing ever set diff_ref_path.
    // Verbosity 2 also enables the mRoPE position comparison.
    // Current PaddleOCR-VL profile uses upstream greedy decoding. The legacy
    // trigram ban corrupts legitimate repeated OCR text (receipt rows and
    // Japanese line endings); existing non-profile GGUFs keep their defaults.
    // MinerU's pinned decoding contract remains independent.
    if (!ctx->inner.is_mineru25_pro) {
        ctx->inner.no_repeat_ngram =
            qwen2vl_decode_policy::no_repeat_ngram(ctx->inner.no_repeat_ngram, ctx->inner.paddle_upstream_profile,
                                                   core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM"));
    }
    if (const char * ref = getenv("CRISPEMBED_QWEN2VL_REF")) {
        if (*ref) {
            ctx->inner.diff_ref_path = ref;
            if (ctx->inner.verbosity < 2) ctx->inner.verbosity = 2;
        }
    }
    std::string model_path_lc = gguf_path ? gguf_path : "";
    for (char & c : model_path_lc) c = (char)std::tolower((unsigned char)c);
    bool is_qari =
        model_path_lc.find("qari-ocr") != std::string::npos || model_path_lc.find("qari_ocr") != std::string::npos;
    const bool is_unimumer =
        model_path_lc.find("uni-mumer") != std::string::npos || model_path_lc.find("unimumer") != std::string::npos;
    // Qari-OCR direct OCR prompt: outputs only the transcribed text with no
    // preamble. Set CRISPEMBED_QARI_STD_PROMPT=1 for the generic "Describe this
    // image." fallback instead.
    if (is_qari && !core_env::on("CRISPEMBED_QARI_STD_PROMPT")) {
        ctx->use_qari_default_prompt = true;
        ctx->prompt = "Read all text in this image and output it exactly as it appears. "
                      "Output only the transcribed text, nothing else.";
    }
    // Uni-MuMER handwritten math recognition prompt (from paper, Appendix A).
    // Plain greedy like upstream: the n-gram ban turned "x ^ { 2 } + y ^ { 2 }"
    // into "y ^ { \prime ..." (stage diff: prefill exact, text off).
    if (is_unimumer) {
        if (!core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM")) ctx->inner.no_repeat_ngram = 0;
        ctx->prompt = "I have an image of a handwritten mathematical expression. Please "
                      "write out the expression of the formula in the image using LaTeX "
                      "format.";
        ctx->max_tokens = 2048;
    }
    // olmOCR-2: the exact no-anchoring prompt the checkpoint was fine-tuned
    // with (byte-exact, including the "LateX" spelling — this is the training
    // contract, do not "fix" it). Reference sends it at temperature 0 with an
    // 8000-token output budget.
    auto set_olmocr_mode = [&]() {
        ctx->is_olmocr = true;
        ctx->prompt = "Attached is one page of a document that you must process. "
                      "Just return the plain text representation of this document as if you were reading it naturally. "
                      "Convert equations to LateX and tables to HTML.\n"
                      "If there are any figures or charts, label them with the following markdown syntax "
                      "![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
                      "Return your output as markdown, with a front matter section on top specifying values for the "
                      "primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters.";
        ctx->max_tokens = 8000;
    };
    if (model_path_lc.find("olmocr") != std::string::npos) set_olmocr_mode();

    // Load BPE tokenizer from GGUF metadata
    gguf_context * g = core_gguf::open_metadata(gguf_path);
    if (g) {
        int tok_idx = gguf_find_key(g, "tokenizer.ggml.tokens");
        if (ctx->inner.is_teleocr) {
            const int merges = gguf_find_key(g, "tokenizer.ggml.merges");
            const int types = gguf_find_key(g, "tokenizer.ggml.token_type");
            if (tok_idx < 0 || gguf_get_kv_type(g, tok_idx) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(g, tok_idx) != GGUF_TYPE_STRING ||
                gguf_get_arr_n(g, tok_idx) != ctx->inner.m.lhp.vocab_size || merges < 0 ||
                gguf_get_kv_type(g, merges) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, merges) != GGUF_TYPE_STRING ||
                gguf_get_arr_n(g, merges) == 0 || types < 0 || gguf_get_kv_type(g, types) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(g, types) != GGUF_TYPE_INT32 ||
                gguf_get_arr_n(g, types) != ctx->inner.m.lhp.vocab_size) {
                fprintf(stderr, "TeleOCR: tokenizer tokens, merges and types are required\n");
                core_gguf::free_metadata(g);
                return false;
            }
            const auto * token_types = static_cast<const int32_t *>(gguf_get_arr_data(g, types));
            for (uint32_t i = 0; i < ctx->inner.m.lhp.vocab_size; ++i)
                if (token_types[i] == 3 || token_types[i] == 5) ctx->special_tokens.insert((int32_t)i);
            for (const auto & expected : std::vector<std::pair<int, const char *>>{ { 151643, "<|endoftext|>" },
                                                                                    { 151644, "<|im_start|>" },
                                                                                    { 151645, "<|im_end|>" },
                                                                                    { 151652, "<|vision_start|>" },
                                                                                    { 151653, "<|vision_end|>" },
                                                                                    { 151655, "<|image_pad|>" } }) {
                if (std::string(gguf_get_arr_str(g, tok_idx, expected.first)) != expected.second ||
                    token_types[expected.first] != 3) {
                    fprintf(stderr, "TeleOCR: incompatible special token vocabulary\n");
                    core_gguf::free_metadata(g);
                    return false;
                }
            }
        }
        if (tok_idx >= 0) {
            int n = gguf_get_arr_n(g, tok_idx);
            std::vector<std::string> vocab(n);
            for (int i = 0; i < n; i++) {
                vocab[i] = gguf_get_arr_str(g, tok_idx, i);
            }

            // Load merges
            std::vector<std::string> merges;
            int merge_idx = gguf_find_key(g, "tokenizer.ggml.merges");
            if (merge_idx >= 0) {
                int nm = gguf_get_arr_n(g, merge_idx);
                merges.resize(nm);
                for (int i = 0; i < nm; i++) {
                    merges[i] = gguf_get_arr_str(g, merge_idx, i);
                }
            }

            int eos_id = (int)core_gguf::kv_u32(g, "tokenizer.ggml.eos_token_id", ctx->im_end_id);
            ctx->paddle_eos_matches_profile = eos_id == 2 && n > 2;
            int pad_id = (int)core_gguf::kv_u32(g, "tokenizer.ggml.padding_token_id", ctx->im_end_id);

            // Detect a SentencePiece-style vocab (ERNIE-4.5 / PaddleOCR-VL uses ▁
            // for spaces, not GPT-2's Ġ). Loading such a vocab as byte-level BPE
            // silently drops all prompt whitespace, corrupting the chat template.
            bool spm_vocab = false;
            for (const auto & t : vocab) {
                if (t == "\xe2\x96\x81" || t == "\xe2\x96\x81The") {
                    spm_vocab = true;
                    break;
                }
            }
            // GPT-2 BPE for Qwen (Ġ); SentencePiece BPE + add_dummy_prefix for ERNIE.
            // Older PaddleOCR-VL 1.0 exports omit add_space_prefix. The pinned
            // tokenizer only replaces existing spaces. Respect explicit metadata.
            const bool legacy_paddle_no_prefix =
                core_env::on("CRISPEMBED_PADDLEOCR_VL_NO_DUMMY_PREFIX") &&
                core_gguf::kv_str(g, "general.source", "") == "PaddlePaddle/PaddleOCR-VL";
            ctx->tokenizer.load(vocab, merges, eos_id, pad_id, -1, -1, spm_vocab,
                                ctx->inner.is_mineru25_pro ? 8193 : 8192,
                                /*spm_dummy_prefix=*/spm_vocab &&
                                    core_gguf::kv_bool(g, "tokenizer.ggml.add_space_prefix", !legacy_paddle_no_prefix));
            ctx->has_tokenizer = true;
            ctx->tokenizer_can_encode = !merges.empty();
            fprintf(stderr, "qwen2vl_ocr: loaded BPE tokenizer (%d tokens, %zu merges)\n", n, merges.size());
            if (merges.empty()) {
                fprintf(stderr, "qwen2vl_ocr: tokenizer merges missing; prompt "
                                "encoding uses built-in fallbacks\n");
            }
        }

        // Read special token IDs (try qwen3vl prefix first, then qwen2vl)
        auto kv_u32_multi = [&](const char * key3, const char * key2, uint32_t def) -> uint32_t {
            uint32_t v = core_gguf::kv_u32(g, key3, 0xFFFFFFFF);
            return (v != 0xFFFFFFFF) ? v : core_gguf::kv_u32(g, key2, def);
        };
        ctx->vision_start_id = (int32_t)kv_u32_multi("qwen3vl.vision_start_token_id", "qwen2vl.vision_start_token_id",
                                                     ctx->vision_start_id);
        ctx->image_pad_id =
            (int32_t)kv_u32_multi("qwen3vl.image_token_id", "qwen2vl.image_token_id", ctx->image_pad_id);
        ctx->vision_end_id =
            (int32_t)kv_u32_multi("qwen3vl.vision_end_token_id", "qwen2vl.vision_end_token_id", ctx->vision_end_id);

        // Detect architecture and model name from GGUF metadata
        int arch_idx = gguf_find_key(g, "general.architecture");
        if (arch_idx >= 0) {
            std::string arch = gguf_get_val_str(g, arch_idx);
            // Qwen3-VL template: no default system block (upstream token-exact;
            // CRISPEMBED_QWEN3VL_SYSTEM=1 restores the Qwen2-VL-style block).
            // Includes Uni-MuMER: its processor uses the same template (stage
            // diff vs phxember/Uni-MuMER-Qwen3-VL-2B: 11 extra leading tokens).
            if (arch == "qwen3vl" && !core_env::on("CRISPEMBED_QWEN3VL_SYSTEM")) {
                ctx->no_default_system = true;
            }
            if ((arch == "qwen3vl" || arch == "qwen2vl") && !is_qari && !is_unimumer && !ctx->is_olmocr) {
                // Both Qwen2.5-VL (arch "qwen2vl") and Qwen3-VL are instruct VLMs whose
                // default "Describe this image." prompt yields a verbose description
                // instead of a transcription. Use an explicit OCR prompt so --ocr
                // returns the bare text.
                ctx->prompt = "Read all the text in this image. Output the exact text content "
                              "only.";
                if (ctx->inner.verbosity >= 1) {
                    fprintf(stderr, "qwen2vl_ocr: detected %s architecture, using OCR prompt\n", arch.c_str());
                }
            }
        }

        // Auto-detect Qari / Uni-MuMER from general.name (robust to filename changes)
        {
            std::string model_name = core_gguf::kv_str(g, "general.name", "");
            std::string name_lc = model_name;
            for (char & c : name_lc) c = (char)std::tolower((unsigned char)c);
            if (!is_qari && !core_env::on("CRISPEMBED_QARI_STD_PROMPT") && name_lc.find("qari") != std::string::npos) {
                is_qari = true;
                ctx->use_qari_default_prompt = true;
                ctx->prompt = "Read all text in this image and output it exactly as it appears. "
                              "Output only the transcribed text, nothing else.";
                if (ctx->inner.verbosity >= 1)
                    fprintf(stderr, "qwen2vl_ocr: detected Qari-OCR from general.name, using OCR prompt\n");
            }
            // olmOCR fallback detection from general.name (robust to renamed
            // files). Same contract as the path-based detection above.
            if (!ctx->is_olmocr && name_lc.find("olmocr") != std::string::npos) {
                set_olmocr_mode();
                if (ctx->inner.verbosity >= 1)
                    fprintf(stderr, "qwen2vl_ocr: detected olmOCR from general.name, using document prompt\n");
            }
            // PaddleOCR-VL: ERNIE-4.5 text decoder. Its chat tokens differ from
            // Qwen's (which are out of range for the 103424-row embed table), so
            // switch the template, stop token and default OCR prompt.
            if (name_lc.find("paddleocr") != std::string::npos || ctx->image_pad_id == 100295) {
                ctx->is_paddleocr = true;
                ctx->inner.eos_token_id = 2; // </s> (PaddleOCR-VL generation_config)
                ctx->paddle_generation_prompt = core_gguf::kv_str(g, "paddleocr_vl.generation_prompt", "Assistant: ");
                if (core_env::on("CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15"))
                    ctx->paddle_generation_prompt = "Assistant:\n";
                else if (core_env::explicitly_off("CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15"))
                    ctx->paddle_generation_prompt = "Assistant: ";
                if (!core_env::on("CRISPEMBED_PADDLEOCR_STD_PROMPT")) ctx->prompt = "OCR:";
                if (ctx->inner.verbosity >= 1)
                    fprintf(stderr, "qwen2vl_ocr: detected PaddleOCR-VL (ERNIE-4.5), "
                                    "using ERNIE chat template + OCR prompt\n");
            }
            if (!is_unimumer &&
                (name_lc.find("uni-mumer") != std::string::npos || name_lc.find("unimumer") != std::string::npos)) {
                ctx->prompt = "I have an image of a handwritten mathematical expression. Please "
                              "write out the expression of the formula in the image using LaTeX "
                              "format.";
                ctx->max_tokens = 2048;
                if (ctx->inner.verbosity >= 1)
                    fprintf(stderr, "qwen2vl_ocr: detected Uni-MuMER model, using math OCR prompt\n");
            }
            // FireRed-OCR: plain greedy like upstream. HTML tables repeat
            // "</td><td>", so the n-gram ban corrupts them. Exact names only:
            // the wrapper converter writes the first, the files published in
            // 2026 carry the second. Other Qwen3-VL models keep the ban.
            if (core_gguf::kv_str(g, "general.architecture", "") == "qwen3vl" &&
                (name_lc == "firered-ocr" || name_lc == "firered-ocr-qwen3vl-2b")) {
                ctx->inner.is_firered = true;
                if (!core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM")) ctx->inner.no_repeat_ngram = 0;
                if (ctx->inner.verbosity >= 1)
                    fprintf(stderr, "qwen2vl_ocr: detected FireRed-OCR from general.name, no-repeat n-gram %d\n",
                            ctx->inner.no_repeat_ngram);
            }
        }

        if (ctx->inner.is_teleocr) {
            // Architecture metadata takes precedence over filenames and
            // other fine-tune heuristics in this shared backend.
            ctx->is_paddleocr = false;
            ctx->is_olmocr = false;
            ctx->use_qari_default_prompt = false;
            ctx->no_default_system = false;
            ctx->prompt =
                core_gguf::kv_str(g, "teleocr.default_prompt", "Please output the text content from the image.");
            ctx->max_tokens = 4096;
            if (!core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM")) ctx->inner.no_repeat_ngram = 0;
            ctx->inner.eos_token_id = 151645;
        }

        core_gguf::free_metadata(g);
    }

    if (ctx->inner.is_mineru25_pro) {
        // Metadata, not a filename heuristic, owns the complete profile.
        // Reject the generic tokenizer's historical whitespace experiment:
        // that path removes prompt newlines even if its variable says "0".
        const auto & vocab = ctx->tokenizer.get_vocab();
        static const char * specials[] = { "<|endoftext|>",
                                           "<|im_start|>",
                                           "<|im_end|>",
                                           "<|object_ref_start|>",
                                           "<|object_ref_end|>",
                                           "<|box_start|>",
                                           "<|box_end|>",
                                           "<|quad_start|>",
                                           "<|quad_end|>",
                                           "<|vision_start|>",
                                           "<|vision_end|>",
                                           "<|vision_pad|>",
                                           "<|image_pad|>",
                                           "<|video_pad|>",
                                           "<|ref_start|>",
                                           "<|ref_end|>",
                                           "<|md_start|>",
                                           "<|md_end|>",
                                           "<ched>",
                                           "<ecel>",
                                           "<fcel>",
                                           "<lcel>",
                                           "<ucel>",
                                           "<xcel>",
                                           "<nl>",
                                           "<|rotate_up|>",
                                           "<|rotate_down|>",
                                           "<|rotate_left|>",
                                           "<|rotate_right|>",
                                           "<|txt_contd|>",
                                           "<|paratext|>" };
        bool specials_valid = vocab.size() == 151674;
        if (specials_valid)
            for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i)
                specials_valid = specials_valid && vocab[151643 + i] == specials[i];
        if (!ctx->tokenizer_can_encode || !specials_valid || core_env::on("CRISPEMBED_BPE_LEGACY_WHITESPACE")) {
            fprintf(stderr, "qwen2vl_ocr: invalid MinerU tokenizer or incompatible legacy whitespace override\n");
            return false;
        }
        ctx->is_paddleocr = ctx->is_olmocr = ctx->use_qari_default_prompt = false;
        ctx->no_default_system = false;
        ctx->inner.no_repeat_ngram = mineru25_profile::no_repeat_ngram;
        ctx->inner.eos_token_id = 151645;
        ctx->prompt = "\nText Recognition:";
        ctx->max_tokens = 0; // HF max_length=8192, subtract prompt at call time.
    }

    // Opt-in only: emit per-layer norm/QKV/attention/post-attn/MLP boundaries
    // for reference diffs; default-off leaves the production graph unchanged.
    if (core_env::on("CRISPEMBED_QWEN2VL_FINE_STAGES")) ctx->inner.fine_stage_observer = true;
    // Pre-tokenize prompt when BPE merges are available
    if (ctx->tokenizer_can_encode) ctx->prompt_ids = ctx->tokenize(ctx->prompt);
    if (ctx->inner.is_teleocr &&
        (!ctx->tokenizer_can_encode || ctx->prompt_ids.empty() || ctx->prompt_ids.size() >= 8192)) {
        fprintf(stderr, "TeleOCR: invalid default prompt or tokenizer\n");
        return false;
    }
    return true;
}

qwen2vl_ocr_context * qwen2vl_ocr_init(const char * model_path, int n_threads) {
    if (!model_path) return nullptr;
    auto * ctx = new qwen2vl_ocr_context();
    if (!qwen2vl_ocr::load(ctx->inner, model_path, n_threads, 1)) {
        qwen2vl_ocr::free_(ctx->inner);
        delete ctx;
        return nullptr;
    }
    if (!post_load_init(ctx, model_path)) {
        qwen2vl_ocr_free(ctx);
        return nullptr;
    }
    return ctx;
}

qwen2vl_ocr_context * qwen2vl_ocr_init_split(const char * llm_path, const char * mmproj_path, int n_threads) {
    if (!llm_path) return nullptr;
    auto * ctx = new qwen2vl_ocr_context();
    if (!qwen2vl_ocr::load(ctx->inner, llm_path, n_threads, 1, mmproj_path)) {
        qwen2vl_ocr::free_(ctx->inner);
        delete ctx;
        return nullptr;
    }
    if (!post_load_init(ctx, llm_path)) {
        qwen2vl_ocr_free(ctx);
        return nullptr;
    }
    return ctx;
}

void qwen2vl_ocr_free(qwen2vl_ocr_context * ctx) {
    if (ctx) {
        qwen2vl_ocr::free_(ctx->inner);
        delete ctx;
    }
}

int qwen2vl_ocr_set_prompt(qwen2vl_ocr_context * ctx, const char * prompt) {
    if (ctx && prompt) {
        if (ctx->inner.is_teleocr) {
            const std::string text(prompt);
            if (text.empty() || text.size() > 65536) return 0;
            auto ids = ctx->tokenize(text);
            if (ids.empty() || ids.size() >= 8192) return 0;
            ctx->prompt = text;
            ctx->prompt_ids = std::move(ids);
            return 1;
        }
        if (ctx->inner.is_mineru25_pro && std::strlen(prompt) > 1048576) return 0;
        ctx->prompt = prompt;
        if (ctx->tokenizer_can_encode) {
            ctx->use_qari_default_prompt = false;
            ctx->prompt_ids = ctx->tokenize(prompt);
            fprintf(stderr, "qwen2vl_ocr: prompt tokenized to %zu tokens\n", ctx->prompt_ids.size());
            return 1;
        } else {
            // No BPE merges in this GGUF: build_token_ids() would fall back to
            // the hardcoded "Describe this image." ids and the new prompt would
            // be ignored without a trace. Say so instead.
            fprintf(stderr, "qwen2vl_ocr: warning: GGUF has no BPE merges; custom prompt cannot be tokenized "
                            "and will be ignored\n");
            ctx->prompt_ids.clear();
            return 0;
        }
    }
    return 0;
}

const char * qwen2vl_ocr_get_prompt(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->prompt.c_str() : nullptr;
}

void qwen2vl_ocr_set_max_pixels(qwen2vl_ocr_context * ctx, long long max_pixels) {
    if (ctx) ctx->inner.max_pixels_api = max_pixels > 0 ? max_pixels : 0;
}

int qwen2vl_ocr_set_kv_type(qwen2vl_ocr_context * ctx, const char * type) {
    if (!ctx) return 0;
    if (!type || !*type) {
        ctx->inner.kv_type_api = GGML_TYPE_COUNT;
        return 1;
    }
    const ggml_type t = core_kv::parse_type(type, "qwen2vl_ocr", "kv_type", GGML_TYPE_COUNT);
    if (t == GGML_TYPE_COUNT) return 0;
    ctx->inner.kv_type_api = t;
    return 1;
}

void qwen2vl_ocr_set_kv_on_cpu(qwen2vl_ocr_context * ctx, int on_cpu) {
    if (ctx) ctx->inner.kv_on_cpu_api = on_cpu < 0 ? -1 : (on_cpu ? 1 : 0);
}

void qwen2vl_ocr_set_max_tokens(qwen2vl_ocr_context * ctx, int max_tokens) {
    if (ctx && ctx->inner.is_teleocr &&
        (max_tokens <= 0 || max_tokens >= (int)ctx->inner.m.lhp.max_position_embeddings))
        return;
    if (ctx) ctx->max_tokens = ctx->inner.is_mineru25_pro ? std::max(0, max_tokens) : max_tokens;
}

extern "C" int qwen2vl_ocr_get_max_tokens(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->max_tokens : 0;
}

int qwen2vl_ocr_set_generation_params(qwen2vl_ocr_context * ctx, float repetition_penalty, float presence_penalty,
                                      float frequency_penalty, int no_repeat_ngram) {
    if (!ctx || !ctx->inner.is_teleocr || !std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f ||
        repetition_penalty > 100.0f || !std::isfinite(presence_penalty) || std::abs(presence_penalty) > 2.0f ||
        !std::isfinite(frequency_penalty) || std::abs(frequency_penalty) > 2.0f || no_repeat_ngram < 0 ||
        no_repeat_ngram > 4096)
        return 0;
    ctx->inner.repetition_penalty = repetition_penalty;
    ctx->inner.presence_penalty = presence_penalty;
    ctx->inner.frequency_penalty = frequency_penalty;
    ctx->inner.no_repeat_ngram = no_repeat_ngram;
    return 1;
}

int qwen2vl_ocr_get_generation_params(const qwen2vl_ocr_context * ctx, float * repetition_penalty,
                                      float * presence_penalty, float * frequency_penalty, int * no_repeat_ngram) {
    if (!ctx || !ctx->inner.is_teleocr) return 0;
    if (repetition_penalty) *repetition_penalty = ctx->inner.repetition_penalty;
    if (presence_penalty) *presence_penalty = ctx->inner.presence_penalty;
    if (frequency_penalty) *frequency_penalty = ctx->inner.frequency_penalty;
    if (no_repeat_ngram) *no_repeat_ngram = ctx->inner.no_repeat_ngram;
    return 1;
}

#ifdef CRISPEMBED_TELEOCR_TESTING
void qwen2vl_ocr_test_set_observer(qwen2vl_ocr_context * ctx, qwen2vl_ocr::context::observer_fn callback,
                                   void * user_data) {
    if (ctx) {
        ctx->inner.observer = callback;
        ctx->inner.observer_data = user_data;
    }
}
#endif

// Shared image/text generation and exact result capture. Takes ownership of vis buffers.
static void decode_completion(qwen2vl_ocr_context * ctx, qwen2vl_ocr::owned_result & result) {
    if (ctx->has_tokenizer) {
        result.raw_text = ctx->is_paddleocr ? spm_decode(result.completion_ids, ctx->tokenizer.get_vocab())
                                            : gpt2_bpe_decode(result.completion_ids, ctx->tokenizer.get_vocab());
        if (ctx->inner.is_mineru25_pro) result.raw_text = mineru25_profile::replace_invalid_utf8(result.raw_text);
    }

    // 4. Decode token IDs to text (strip EOS/special tokens first)
    std::vector<int32_t> decode_ids;
    decode_ids.reserve(result.completion_ids.size());
    for (int32_t id : result.completion_ids) {
        if (ctx->inner.is_teleocr) {
            if (ctx->special_tokens.count(id)) continue;
        } else if (ctx->inner.is_mineru25_pro) {
            if (mineru25_profile::is_eos(id)) continue; // only BOS/EOS/PAD, as TransformersVlmClient
        } else if (id == ctx->im_end_id || id == ctx->im_start_id || ctx->inner.matches_eos(id) ||
                   id == ctx->begin_of_sentence_id)
            continue;
        decode_ids.push_back(id);
    }
    if (ctx->has_tokenizer) {
        result.text = ctx->is_paddleocr ? spm_decode(decode_ids, ctx->tokenizer.get_vocab())
                                        : gpt2_bpe_decode(decode_ids, ctx->tokenizer.get_vocab());
    } else {
        // Fallback: raw token IDs as comma-separated string
        result.text.clear();
        for (size_t i = 0; i < decode_ids.size(); i++) {
            if (i > 0) result.text += ",";
            result.text += std::to_string(decode_ids[i]);
        }
    }

    if (ctx->inner.is_mineru25_pro) result.text = mineru25_profile::replace_invalid_utf8(result.text);

    // Strip Qwen3 <think>...</think> blocks (nothink fine-tunes emit empty
    // thinking tags; regular Qwen3 models may emit actual thinking content).
    if (!ctx->inner.is_teleocr && !ctx->inner.is_mineru25_pro) {
        size_t think_start = result.text.find("<think>");
        if (think_start != std::string::npos) {
            size_t think_end = result.text.find("</think>", think_start);
            if (think_end != std::string::npos) {
                think_end += 8; // len("</think>")
                // Skip whitespace after </think>
                while (think_end < result.text.size() &&
                       (result.text[think_end] == '\n' || result.text[think_end] == ' '))
                    think_end++;
                result.text.erase(think_start, think_end - think_start);
            }
        }
    }
    // olmOCR answers in markdown with a YAML front-matter block carrying page
    // metadata (primary_language / rotation / is_table / is_diagram). The
    // document text is what OCR callers want, so strip the block by default;
    // CRISPEMBED_OLMOCR_RAW=1 keeps the full model output.
    if (ctx->is_olmocr && !core_env::on("CRISPEMBED_OLMOCR_RAW")) {
        std::string & r = result.text;
        size_t p = r.find_first_not_of(" \n\t");
        if (p != std::string::npos && r.compare(p, 3, "---") == 0) {
            size_t body = std::string::npos;
            size_t close = r.find("\n---", p + 3);
            if (close != std::string::npos) {
                body = close + 4; // past "\n---"
            } else {
                // Quantized decodes sometimes drop the closing "---" and end
                // the block with a blank line instead (the reference pipeline
                // would reject such a page and retry; we salvage the text).
                // Only treat it as front matter if the lines look like the
                // contract's "key: value" fields.
                size_t blank = r.find("\n\n", p + 3);
                if (blank != std::string::npos && blank < (size_t)512 &&
                    r.find("primary_language:", p) != std::string::npos && r.find("primary_language:", p) < blank) {
                    body = blank + 2;
                }
            }
            if (body != std::string::npos) {
                while (body < r.size() && (r[body] == '\n' || r[body] == ' ')) body++;
                r.erase(0, body);
            }
        }
    }
}

static const char * run_generation(qwen2vl_ocr_context * ctx, qwen2vl_ocr::vision_result & vis,
                                   const int32_t * grid_thw, int * out_len) {
    const bool dbg_t = qwen2vl_ocr::qwen_dbg();
    auto t_stage = qwen2vl_ocr::qwen_clock::now();
    auto stage_ms = [&](const char * name) {
        if (!dbg_t) return;
        auto now = qwen2vl_ocr::qwen_clock::now();
        fprintf(stderr, "  [time] %s %lldms\n", name,
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - t_stage).count());
        t_stage = now;
    };

    // 2. Build token IDs with image_pad placeholders
    auto token_ids = ctx->build_token_ids(vis.n_merged);
    int max_tokens = ctx->max_tokens;
    if (ctx->inner.is_mineru25_pro) {
        const int available = mineru25_profile::context_length - int(token_ids.size());
        if (available <= 0 || !core_env::on(mineru25_profile::gate)) {
            qwen2vl_ocr::vision_result_free(vis);
            return nullptr;
        }
        if (max_tokens > available) {
            fprintf(stderr, "qwen2vl_ocr: requested MinerU generation exceeds the supported 8192-token context; "
                            "use max_tokens=0 for the remaining-context budget\n");
            qwen2vl_ocr::vision_result_free(vis);
            return nullptr;
        }
        max_tokens = max_tokens == 0 ? available : max_tokens;
    }
    ctx->last.prompt_ids = token_ids;
    ctx->last.max_tokens = max_tokens;
    if (grid_thw) std::copy_n(grid_thw, 3, ctx->last.grid);
#ifdef CRISPEMBED_TELEOCR_TESTING
    if (ctx->inner.observer) {
        std::vector<float> ids(token_ids.begin(), token_ids.end());
        qwen2vl_ocr::observe(ctx->inner, "prompt_ids", ids.data(), ids.size(), (int64_t)ids.size());
    }
#endif

    // 3. Generate text
    qwen2vl_ocr::generate_result gen = {};

    // Wire deepstack embeds for Qwen3-VL injection
    // Store pointers for image_input (generate will pass them to run_llm_forward)
    std::vector<const float *> ds_ptrs;
    for (auto * p : vis.deepstack_embeds) ds_ptrs.push_back(p);

    // Temporarily store deepstack info in context for generate() to pick up
    ctx->inner.deepstack_embeds_tmp = ds_ptrs.empty() ? nullptr : ds_ptrs.data();
    ctx->inner.n_deepstack_tmp = (int)ds_ptrs.size();

    bool ok = qwen2vl_ocr::generate(ctx->inner, vis.image_embeds, vis.n_merged, vis.embed_dim,
                                    grid_thw, // actual grid, or null for text-only
                                    token_ids.data(), (int)token_ids.size(), max_tokens, gen);
    stage_ms("generate");

    ctx->inner.deepstack_embeds_tmp = nullptr;
    ctx->inner.n_deepstack_tmp = 0;

    qwen2vl_ocr::vision_result_free(vis);

    if (!ok) {
        fprintf(stderr, "qwen2vl_ocr: generation failed\n");
        return nullptr;
    }

#ifdef CRISPEMBED_TELEOCR_TESTING
    if (ctx->inner.observer) {
        std::vector<float> ids(gen.token_ids.begin(), gen.token_ids.end());
        qwen2vl_ocr::observe(ctx->inner, "generated_ids", ids.data(), ids.size(), (int64_t)ids.size());
    }
#endif

    ctx->last.confidences = std::move(gen.token_confidences);
    ctx->last.completion_ids = gen.token_ids;
    ctx->last.eos =
        !gen.token_ids.empty() && (ctx->inner.is_mineru25_pro ? mineru25_profile::is_eos(gen.token_ids.back())
                                                              : ctx->inner.matches_eos(gen.token_ids.back()));
    ctx->last.capped = !ctx->last.eos && int(gen.token_ids.size()) >= max_tokens;
    decode_completion(ctx, ctx->last);
    stage_ms("decode_text");

    ctx->last.ok = true;
    if (out_len) *out_len = (int)ctx->last.text.size();
    return ctx->last.text.c_str();
}

static const char * run_pipeline(qwen2vl_ocr_context * ctx, const image_preproc::result & pp, int * out_len) {
    // The previous page's KV cache is not needed while this page is encoded.
    qwen2vl_ocr::release_kv_cache(ctx->inner);
    const auto t_vision = qwen2vl_ocr::qwen_clock::now();
    // 1. Run vision encoder
    qwen2vl_ocr::vision_result vis = {};
    if (!qwen2vl_ocr::encode_vision(ctx->inner, pp.patches.data(), pp.n_patches, pp.grid_thw, vis)) {
        fprintf(stderr, "qwen2vl_ocr: vision encoder failed\n");
        qwen2vl_ocr::vision_result_free(vis);
        return nullptr;
    }
    if (qwen2vl_ocr::qwen_dbg())
        fprintf(
            stderr, "  [time] vision %lldms\n",
            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(qwen2vl_ocr::qwen_clock::now() - t_vision)
                .count());

    if (const char * dp = getenv("CRISPEMBED_DUMP_MERGER")) {
        FILE * df = fopen(dp, "wb");
        if (df) {
            int hdr[2] = { vis.n_merged, vis.embed_dim };
            fwrite(hdr, sizeof(int), 2, df);
            fwrite(vis.image_embeds, sizeof(float), (size_t)vis.n_merged * vis.embed_dim, df);
            fclose(df);
            fprintf(stderr, "qwen2vl_ocr: dumped merger to %s (%d x %d)\n", dp, vis.n_merged, vis.embed_dim);
        }
    }

    core_vlm_fit::mem_report("qwen2vl_ocr", "after vision", ctx->inner.sched, ctx->inner.backend,
                             ctx->inner.kvc.buf ? ggml_backend_buffer_get_size(ctx->inner.kvc.buf) : 0);
    // The compute buffer has grown to the vision graph (~54 KB per patch);
    // release it so it is not still held when the KV cache is allocated and
    // through decode. The decoder's graphs then size their own.
    qwen2vl_ocr::release_compute_buffers(ctx->inner);
    return run_generation(ctx, vis, pp.grid_thw, out_len);
}

const char * qwen2vl_ocr_generate_text(qwen2vl_ocr_context * ctx, const char * prompt, int * out_len) {
    if (out_len) *out_len = 0;
    if (!ctx) return nullptr;
    ctx->clear_last();
    if (!ctx->inner.is_mineru25_pro || !core_env::on(mineru25_profile::gate) || !prompt ||
        !qwen2vl_ocr_set_prompt(ctx, prompt))
        return nullptr;
    qwen2vl_ocr::vision_result vis;
    return run_generation(ctx, vis, nullptr, out_len);
}

static image_preproc::config recognition_config(qwen2vl_ocr_context * ctx, double fixed_tokens) {
    // Preprocess image via image_preprocess.cpp
    const auto & vhp = ctx->inner.m.vhp;
    image_preproc::config cfg;
    cfg.patch_size = (int)vhp.spatial_patch_size;           // 14
    cfg.temporal_patch_size = (int)vhp.temporal_patch_size; // 2
    cfg.merge_size = (int)vhp.spatial_merge_size;           // 2
    cfg.min_pixels = (int)vhp.min_pixels;
    cfg.max_pixels = (int)vhp.max_pixels;
    // Allow runtime override of max_pixels for CPU-friendly inference
    if (!ctx->inner.is_mineru25_pro) {
        if (ctx->inner.max_pixels_api > 0) {
            cfg.max_pixels = (int)std::min<long long>(ctx->inner.max_pixels_api, INT32_MAX);
        } else if (const char * mp = getenv("CRISPEMBED_QWEN2VL_MAX_PIXELS")) {
            cfg.max_pixels = atoi(mp);
        } else if (const char * mp2 = getenv("CRISPEMBED_MAX_PIXELS")) {
            cfg.max_pixels = atoi(mp2);
        }
    }
    // olmOCR's reference renders every page with its longest side at 1288 px
    // before the standard resize; match that geometry (up- and downscale).
    // CRISPEMBED_OLMOCR_LONGEST overrides the target, 0 disables it.
    if (ctx->is_olmocr) {
        int tl = 1288;
        if (const char * e = getenv("CRISPEMBED_OLMOCR_LONGEST")) tl = atoi(e);
        if (tl > 0) cfg.target_longest = tl;
    }
    for (int i = 0; i < 3; i++) {
        cfg.mean[i] = vhp.image_mean[i];
        cfg.std[i] = vhp.image_std[i];
    }

    const bool paddle_original_preproc =
        ctx->is_paddleocr && qwen2vl_ocr::paddle_gate(ctx->inner, "CRISPEMBED_PADDLEOCR_VL_PREPROC");
    ctx->inner.vision_raster_layout = paddle_original_preproc;
    // Fit the page to the GPU's free memory before encoding it, and retry
    // smaller if an allocation still fails (core/vlm_fit.h). MinerU's
    // processor is pinned and keeps its own budget.
    const bool fit_memory = !ctx->inner.is_mineru25_pro;
    if (fit_memory) {
        auto & in = ctx->inner;
        const auto & lh = in.m.lhp;
        const double ps = (double)vhp.spatial_patch_size, ms = (double)vhp.spatial_merge_size;
        const int head_dim =
            lh.head_dim ? (int)lh.head_dim : (int)(lh.hidden_size / std::max(1u, lh.num_attention_heads));
        const int kv_dim = head_dim * (int)lh.num_key_value_heads;
        const int kv_elem = in.is_teleocr ? 4 : 2; // alloc_kv_cache's cache type
        core_vlm_fit::cost c;
        c.pixels_per_patch = ps * ps;
        c.pixels_per_token = ps * ps * ms * ms;
        c.encoder_per_patch = core_vlm_fit::encoder_bytes_per_patch((int)vhp.hidden_size, (int)vhp.intermediate_size);
        c.decoder_per_token = core_vlm_fit::decoder_bytes_per_token((int)lh.num_hidden_layers, kv_dim, kv_elem,
                                                                    (int)lh.hidden_size, (int)lh.intermediate_size);
        c.kv_per_token = 2.0 * lh.num_hidden_layers * kv_dim * kv_elem;
        c.fixed_tokens = fixed_tokens;
        c.stages_released = !core_env::explicitly_off("CRISPEMBED_VLM_RELEASE_COMPUTE"); // run_pipeline
        const ggml_type kvt = core_kv::cache_type("qwen2vl_ocr", "QWEN2VL", GGML_TYPE_F16, in.kv_type_api);
        if (!in.is_teleocr && kvt != GGML_TYPE_F16) {
            const double per = (double)ggml_row_size(kvt, kv_dim) / kv_dim; // bytes per element
            const double kv_tok = 2.0 * lh.num_hidden_layers * kv_dim * per;
            c.decoder_per_token += kv_tok - c.kv_per_token;
            c.kv_per_token = kv_tok;
        }
        if (core_kv::cache_backend(in.backend, in.backend_cpu, "qwen2vl_ocr", in.kv_on_cpu_api) != in.backend) {
            c.decoder_per_token -= c.kv_per_token; // the cache is in host RAM
            c.kv_per_token = 0;
        }
        size_t reusable = in.sched ? ggml_backend_sched_get_buffer_size(in.sched, in.backend) : 0;
        if (in.kvc.buf) reusable += ggml_backend_buffer_get_size(in.kvc.buf);
        cfg.max_pixels = (int)core_vlm_fit::fit_and_report("qwen2vl_ocr", c, cfg.max_pixels, cfg.min_pixels,
                                                           core_vlm_fit::device_budget(in.backend, reusable));
    }

    return cfg;
}

const char * qwen2vl_ocr_recognize_raw(qwen2vl_ocr_context * ctx, const uint8_t * pixel_bytes, int width, int height,
                                       int channels, int * out_len) {
    if (out_len) *out_len = 0;
    if (!ctx) return nullptr;
    ctx->clear_last();
    if (!pixel_bytes || width <= 0 || height <= 0 ||
        (ctx->inner.is_mineru25_pro && !core_env::on(mineru25_profile::gate)) ||
        (ctx->inner.is_teleocr && !core_env::on("CRISPEMBED_TELEOCR")))
        return nullptr;

    const bool dbg_t = qwen2vl_ocr::qwen_dbg();
    auto t0 = qwen2vl_ocr::qwen_clock::now();

    auto cfg = recognition_config(ctx, (double)ctx->prompt_ids.size() + 64 + qwen2vl_ocr_effective_max_tokens(ctx));
    const bool fit_memory = !ctx->inner.is_mineru25_pro;
    const bool paddle_original_preproc = ctx->inner.vision_raster_layout;

    for (;;) {
        image_preproc::result pp;
        const bool preprocessed =
            ctx->inner.is_teleocr ? qwen2vl_ocr::preprocess_teleocr(pixel_bytes, height, width, channels, cfg, pp)
            : ctx->inner.is_mineru25_pro
                ? mineru25_profile::preprocess_rgb(pixel_bytes, height, width, channels, cfg, pp)
            : paddle_original_preproc
                ? qwen2vl_ocr::preprocess_paddleocr_vl(pixel_bytes, height, width, channels, cfg, pp)
                : image_preproc::preprocess_rgb(pixel_bytes, height, width, channels, cfg, pp);
        if (!preprocessed) {
            fprintf(stderr, "qwen2vl_ocr: image preprocessing failed\n");
            return nullptr;
        }
#ifdef CRISPEMBED_TELEOCR_TESTING
        qwen2vl_ocr::observe(ctx->inner, "input_patches", pp.patches.data(), pp.patches.size(), pp.row_dim);
        const float grid[] = { (float)pp.grid_thw[0], (float)pp.grid_thw[1], (float)pp.grid_thw[2] };
        qwen2vl_ocr::observe(ctx->inner, "image_grid", grid, 3, 3);
#endif
        if (dbg_t) {
            fprintf(stderr, "  [time] preprocess %lldms\n", qwen2vl_ocr::qwen_ms_since(t0));
        }

        fprintf(stderr, "qwen2vl_ocr: %dx%d → %dx%d, %d patches (%dx%d)\n", width, height, pp.resized_w, pp.resized_h,
                pp.n_patches, pp.grid_thw[1], pp.grid_thw[2]);

        if (const char * dp = getenv("CRISPEMBED_DUMP_PATCHES")) {
            FILE * df = fopen(dp, "wb");
            if (df) {
                int hdr[4] = { pp.n_patches, (int)pp.patches.size() / pp.n_patches, pp.grid_thw[1], pp.grid_thw[2] };
                fwrite(hdr, sizeof(int), 4, df);
                fwrite(pp.patches.data(), sizeof(float), pp.patches.size(), df);
                fclose(df);
                fprintf(stderr, "qwen2vl_ocr: dumped patches to %s (%d x %d)\n", dp, hdr[0], hdr[1]);
            }
        }

        const int failures_before = core_sched::failures();
        const char * result = run_pipeline(ctx, pp, out_len);
        if (result || !fit_memory || core_sched::failures() == failures_before) return result;
        const long long next =
            core_vlm_fit::retry_pixels((long long)pp.resized_w * pp.resized_h, (long long)cfg.min_pixels);
        if (next == 0) return result;
        fprintf(stderr, "qwen2vl_ocr: out of GPU memory at %dx%d; retrying at %.1f MP\n", pp.resized_w, pp.resized_h,
                next / 1e6);
        cfg.max_pixels = (int)next;
        ctx->clear_last();
    }
}

const char * qwen2vl_ocr_recognize(qwen2vl_ocr_context * ctx, const float * pixels, int width, int height,
                                   int * out_len) {
    if (out_len) *out_len = 0;
    if (!ctx || !pixels) return nullptr;
    if (ctx->inner.is_teleocr &&
        (width <= 0 || height <= 0 || (uint64_t)width * height > (uint64_t)std::numeric_limits<int>::max() / 4))
        return nullptr;
    if (ctx->inner.is_mineru25_pro) {
        ctx->clear_last();
        if (out_len) *out_len = 0;
        if (width < 1 || height < 1 || width > 65536 || height > 65536 || int64_t(width) * height > 67108864 ||
            !core_env::on(mineru25_profile::gate))
            return nullptr;
        for (size_t i = 0; i < size_t(width) * height; ++i)
            if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1) return nullptr;
    }

    // Convert grayscale float [0,1] to uint8 RGB for preprocess_rgb
    std::vector<uint8_t> rgb(width * height * 3);
    for (int i = 0; i < width * height; i++) {
        const float value = ctx->inner.is_teleocr ? std::max(0.0f, std::min(1.0f, pixels[i])) : pixels[i];
        uint8_t v = (uint8_t)(value * 255.0f + 0.5f);
        rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v;
    }

    return qwen2vl_ocr_recognize_raw(ctx, rgb.data(), width, height, 3, out_len);
}

const float * qwen2vl_ocr_confidences(const qwen2vl_ocr_context * ctx, int * n_tokens) {
    if (!ctx || ctx->last.confidences.empty()) {
        if (n_tokens) *n_tokens = 0;
        return nullptr;
    }
    if (n_tokens) *n_tokens = (int)ctx->last.confidences.size();
    return ctx->last.confidences.data();
}

int qwen2vl_ocr_is_mineru(const qwen2vl_ocr_context * ctx) {
    return ctx && ctx->inner.is_mineru25_pro;
}

int qwen2vl_ocr_last_ok(const qwen2vl_ocr_context * ctx) {
    return ctx && ctx->last.ok;
}

const int32_t * qwen2vl_ocr_completion_ids(const qwen2vl_ocr_context * ctx, int * count) {
    if (count) *count = ctx ? int(ctx->last.completion_ids.size()) : 0;
    return ctx && !ctx->last.completion_ids.empty() ? ctx->last.completion_ids.data() : nullptr;
}

const int32_t * qwen2vl_ocr_prompt_ids(const qwen2vl_ocr_context * ctx, int * count) {
    if (count) *count = ctx ? int(ctx->last.prompt_ids.size()) : 0;
    return ctx && !ctx->last.prompt_ids.empty() ? ctx->last.prompt_ids.data() : nullptr;
}

const char * qwen2vl_ocr_raw_text(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->last.raw_text.c_str() : nullptr;
}
int qwen2vl_ocr_stopped_eos(const qwen2vl_ocr_context * ctx) {
    return ctx && ctx->last.eos;
}
int qwen2vl_ocr_capped(const qwen2vl_ocr_context * ctx) {
    return ctx && ctx->last.capped;
}
const int32_t * qwen2vl_ocr_grid_thw(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->last.grid : nullptr;
}
int qwen2vl_ocr_effective_max_tokens(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->last.max_tokens : 0;
}

float qwen2vl_ocr_mean_confidence(const qwen2vl_ocr_context * ctx) {
    return ctx ? ctx->last.mean_confidence() : 0.0f;
}

bool qwen2vl_ocr_recognize_owned(qwen2vl_ocr_context * ctx, const uint8_t * pixels, int width, int height, int channels,
                                 qwen2vl_ocr::owned_result & result) {
    // A copied result is valid only for the just-completed call. Do not copy
    // partial output from a failed allocation, unsupported image, or request.
    const char * text = qwen2vl_ocr_recognize_raw(ctx, pixels, width, height, channels, nullptr);
    return qwen2vl_ocr::copy_owned_result(text && ctx ? &ctx->last : nullptr, result);
}

namespace qwen2vl_ocr {

bool paddle_supported(const qwen2vl_ocr_context * engine) {
    if (!engine || !engine->is_paddleocr || !engine->inner.paddle_upstream_profile ||
        !engine->paddle_eos_matches_profile || engine->inner.eos_token_id != 2 || !engine->tokenizer_can_encode ||
        core_env::on("CRISPEMBED_NO_KV_CACHE"))
        return false;
    const auto & ctx = engine->inner;
    const auto & m = ctx.m;
    const ggml_type type = core_kv::cache_type("qwen2vl_ocr", "QWEN2VL", GGML_TYPE_F16, ctx.kv_type_api);
    // Keep packed graph sizes within the scheduler capacity. Quantized KV
    // and offloaded caches need independent device-placement qualification.
    return (type == GGML_TYPE_F16 || type == GGML_TYPE_F32) &&
           core_kv::cache_backend(ctx.backend, ctx.backend_cpu, "qwen2vl_ocr", ctx.kv_on_cpu_api) == ctx.backend &&
           ctx.sched && ctx.backend && m.vhp.is_qwen2_vl && m.vhp.deepstack_indexes.empty() && m.patch_embed_w &&
           m.embed_tokens && (m.lm_head_w || m.lhp.tie_word_embeddings) && m.lhp.num_hidden_layers > 0 &&
           m.lhp.num_hidden_layers <= 32 && m.lhp.max_position_embeddings <= INT32_MAX &&
           m.lhp.vocab_size == m.embed_tokens->ne[1] && m.lhp.image_token_id == uint32_t(engine->image_pad_id) &&
           m.vhp.temporal_patch_size == 1 && m.vhp.spatial_merge_size == 2 && m.vhp.spatial_patch_size == 14;
}

const char * paddle_backend(const qwen2vl_ocr_context * engine) {
    return engine && engine->inner.backend ? ggml_backend_name(engine->inner.backend) : nullptr;
}

const char * paddle_device_description(const qwen2vl_ocr_context * engine) {
    if (!engine || !engine->inner.backend) return nullptr;
    const auto device = ggml_backend_get_device(engine->inner.backend);
    return device ? ggml_backend_dev_description(device) : nullptr;
}

bool paddle_device_memory(const qwen2vl_ocr_context * engine, uint64_t * free_bytes, uint64_t * total_bytes) {
    if (free_bytes) *free_bytes = 0;
    if (total_bytes) *total_bytes = 0;
    if (!engine || !engine->inner.backend) return false;
    const auto device = ggml_backend_get_device(engine->inner.backend);
    if (!device) return false;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(device, &free_b, &total_b);
    if (!total_b) return false;
    if (free_bytes) *free_bytes = uint64_t(free_b);
    if (total_bytes) *total_bytes = uint64_t(total_b);
    return true;
}

bool paddle_software_device(const char * description) {
    // Software Vulkan implementations can advertise a GPU device type.
    // Unknown/empty descriptions cannot substantiate a hardware run.
    if (!description || !*description) return true;
    std::string name(description);
    for (char & ch : name) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    for (auto * software : { "llvmpipe", "lavapipe", "swiftshader", "softpipe", "swrast", "software rasterizer",
                             "microsoft basic render driver" })
        if (name.find(software) != std::string::npos) return true;
    return false;
}

bool paddle_hardware_gpu(const qwen2vl_ocr_context * engine) {
    if (!engine || !engine->inner.backend) return false;
    const auto device = ggml_backend_get_device(engine->inner.backend);
    if (!device) return false;
    const auto kind = ggml_backend_dev_type(device);
    return (kind == GGML_BACKEND_DEVICE_TYPE_GPU || kind == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
           !paddle_software_device(ggml_backend_dev_description(device));
}

// The terminal ID is always an actual greedy choice, including the first
// (prefill) token and the last token at the limit. No step-count heuristic.
static bool sample_paddle(qwen2vl_ocr_context * engine, paddle_sequence & seq, const float * logits) {
    const auto & ctx = engine->inner;
    auto & out = seq.result;
    const int vocab = (int)ctx.m.lhp.vocab_size;
    const int id = argmax_no_repeat_ngram(logits, vocab, out.completion_ids, ctx.no_repeat_ngram);
    if (id < 0 || !std::isfinite(logits[id])) return false;
    float sum = 0;
    for (int v = 0; v < vocab; ++v) sum += expf(logits[v] - logits[id]);
    if (std::isnan(sum) || sum < 1.f) return false;
    out.completion_ids.push_back(id);
    out.confidences.push_back(1.f / sum);
    out.eos = id == ctx.eos_token_id;
    if (out.eos) seq.terminal_token = id;
    out.capped = !out.eos && (int)out.completion_ids.size() >= out.max_tokens;
    if (out.eos || out.capped || seq.guard.push(id)) {
        decode_completion(engine, out);
        out.ok = true;
    }
    return true;
}

struct prepared_paddle {
    paddle_input * request;
    image_preproc::result pp;
};

static bool prepare_paddle(qwen2vl_ocr_context * engine, prepared_paddle & item) {
    auto & request = *item.request;
    auto & seq = *request.seq;
    const auto * pixels = request.pixels;
    const int width = request.width, height = request.height, channels = request.channels;
    const int max_tokens = request.max_tokens;
    const char * prompt = request.prompt;
    if (!pixels || width < 1 || height < 1 || (channels != 1 && channels != 3 && channels != 4) || max_tokens < 1 ||
        seq.kv.allocated || !seq.result.completion_ids.empty())
        return false;
    auto & ctx = engine->inner;
    const auto & hp = ctx.m.lhp;
    auto & out = seq.result;
    const auto cfg =
        recognition_config(engine, double(prompt ? std::strlen(prompt) : engine->prompt.size()) + 64 + max_tokens);
    auto & pp = item.pp;
    if (!(ctx.vision_raster_layout ? preprocess_paddleocr_vl(pixels, height, width, channels, cfg, pp)
                                   : image_preproc::preprocess_rgb(pixels, height, width, channels, cfg, pp)))
        return false;
    const int merged = pp.n_patches / 4;
    if (merged < 1 || pp.grid_thw[0] != 1 || pp.grid_thw[1] % 2 || pp.grid_thw[2] % 2 ||
        (!ctx.paddle_interp_pos && ctx.m.packing_pos_embed_w && pp.n_patches > ctx.m.packing_pos_embed_w->ne[1]))
        return false;
    out.prompt_ids = engine->build_token_ids(merged, prompt);
    const auto & ids = out.prompt_ids;
    if (ids.size() >= hp.max_position_embeddings ||
        std::count(ids.begin(), ids.end(), (int32_t)hp.image_token_id) != merged ||
        std::any_of(ids.begin(), ids.end(), [&](int32_t id) { return id < 0 || uint32_t(id) >= hp.vocab_size; }))
        return false;
    out.max_tokens =
        core_decode::clamp_new_tokens(max_tokens, (int)hp.max_position_embeddings, (int)ids.size(), "paddle_batch");
    if (out.max_tokens < 1) return false;
    std::copy_n(pp.grid_thw, 3, out.grid);
    return true;
}

// Same grid and prompt length within a prefill group. Different image data,
// prompt text, output budgets and independent caches remain per lane.
static bool prefill_group(qwen2vl_ocr_context * engine, prepared_paddle * group, int batch,
                          paddle_placement * placement = nullptr) {
    auto & ctx = engine->inner;
    if (!ctx.sched) return false;
    struct input_owner {
        context & ctx;
        vision_result vis;
        llm_result llm;
        ~input_owner() {
            if (ctx.sched) ggml_backend_sched_reset(ctx.sched);
            vision_result_free(vis);
            std::free(llm.hidden);
            std::free(llm.logits);
            if (llm.kv_graph_ctx) ggml_free(llm.kv_graph_ctx);
        }
    } input{ ctx, {}, {} };
    auto & vis = input.vis;
    auto & llm = input.llm;
    const auto & first = group[0].pp;
    const int32_t grid[3] = { batch, first.grid_thw[1], first.grid_thw[2] };
    std::vector<float> packed;
    std::vector<int32_t> ids, grids;
    if (batch > 1) packed.reserve(first.patches.size() * batch);
    for (int i = 0; i < batch; ++i) {
        const auto & pp = group[i].pp;
        const auto & r = group[i].request->seq->result;
        if (batch > 1) packed.insert(packed.end(), pp.patches.begin(), pp.patches.end());
        ids.insert(ids.end(), r.prompt_ids.begin(), r.prompt_ids.end());
        grids.insert(grids.end(), r.grid, r.grid + 3);
    }
    const auto * data = batch > 1 ? packed.data() : first.patches.data();
    release_kv_cache(ctx);
    if (!encode_vision_impl(ctx, data, first.n_patches * batch, grid, vis, batch,
                            placement ? &placement->vision : nullptr) ||
        !vis.image_embeds || vis.n_merged != first.n_patches * batch / 4 || vis.embed_dim != (int)ctx.m.lhp.hidden_size)
        return false;
    release_compute_buffers(ctx);
    if (!ctx.sched) return false;

    context::kv_cache * caches[kPaddleBatchLimit];
    for (int i = 0; i < batch; ++i) {
        auto & seq = *group[i].request->seq;
        if (!alloc_kv_cache(ctx, (int)seq.result.prompt_ids.size() + seq.result.max_tokens)) return false;
        std::swap(ctx.kvc, seq.kv);
        caches[i] = &seq.kv;
    }
    image_input img{ vis.image_embeds, vis.n_merged, grids.data(), batch };
    if (!run_llm_forward_impl(ctx, ids.data(), (int)ids.size(), llm, &img, true, false, true, batch, caches,
                              placement ? &placement->prefill : nullptr) ||
        !llm.logits || llm.n_logits != batch || llm.vocab_size != (int)ctx.m.lhp.vocab_size)
        return false;
    for (int i = 0; i < batch; ++i) {
        auto & req = *group[i].request;
        req.seq->rope_delta = llm.rope_delta;
        req.success = sample_paddle(engine, *req.seq, llm.logits + size_t(i) * llm.vocab_size);
        req.shared_width = batch;
    }
    return true;
}

bool paddle_prefill_batch(qwen2vl_ocr_context * engine, std::vector<paddle_input> & inputs,
                          paddle_placement * placement) {
    if (!paddle_supported(engine) || inputs.empty() || inputs.size() > kPaddleBatchLimit) return false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto & req = inputs[i];
        req.success = false;
        req.shared_width = 0;
        if (!req.seq) return false;
        for (size_t j = 0; j < i; ++j)
            if (inputs[j].seq == req.seq) return false;
    }
    // Limit packed compute and patch staging even if many large crops arrive
    // at once. A single larger request keeps its original resolution.
    constexpr int max_patches = 4096;
    constexpr int max_tokens = 2048;
    std::vector<prepared_paddle> ready;
    ready.reserve(inputs.size());
    auto key = [](const prepared_paddle & p) {
        return std::make_tuple(p.pp.grid_thw[1], p.pp.grid_thw[2], p.request->seq->result.prompt_ids.size());
    };
    auto flush = [&]() {
        std::stable_sort(ready.begin(), ready.end(), [&](const auto & a, const auto & b) { return key(a) < key(b); });
        for (int i = 0; i < (int)ready.size();) {
            int end = i + 1;
            const auto & first = ready[i];
            while (end < (int)ready.size() && key(first) == key(ready[end]) &&
                   (end - i + 1) * first.pp.n_patches <= max_patches &&
                   (end - i + 1) * first.request->seq->result.prompt_ids.size() <= max_tokens)
                ++end;
            if (!prefill_group(engine, ready.data() + i, end - i, end - i > 1 ? placement : nullptr)) {
                // Allocation failed before any row was sampled. Drop the
                // partial allocations, then retry independently at the same
                // resolution. A failed lane can never become someone else's.
                for (int j = i; j < end; ++j) free_cache_storage(ready[j].request->seq->kv);
                if (end > i + 1) {
                    for (int j = i; j < end; ++j)
                        if (!prefill_group(engine, ready.data() + j, 1)) free_cache_storage(ready[j].request->seq->kv);
                }
            }
            i = end;
        }
        ready.clear();
    };
    int staged = 0;
    for (auto & req : inputs) {
        prepared_paddle next{ &req, {} };
        if (!prepare_paddle(engine, next)) continue;
        if (staged + next.pp.n_patches > max_patches) {
            flush();
            staged = 0;
        }
        staged += next.pp.n_patches;
        ready.push_back(std::move(next));
    }
    flush();
    return true;
}

bool paddle_prefill(qwen2vl_ocr_context * engine, paddle_sequence & seq, const uint8_t * pixels, int width, int height,
                    int channels, const char * prompt, int max_tokens) {
    std::vector<paddle_input> inputs{ { &seq, pixels, width, height, channels, prompt, max_tokens } };
    return paddle_prefill_batch(engine, inputs) && inputs[0].success;
}

bool paddle_decode(qwen2vl_ocr_context * engine, const std::vector<paddle_sequence *> & seqs,
                   paddle_placement * placement) {
    if (!paddle_supported(engine) || seqs.empty() || seqs.size() > kPaddleBatchLimit) return false;
    auto & ctx = engine->inner;
    const int batch = (int)seqs.size();
    decode_lane lanes[kPaddleBatchLimit];
    int32_t tokens[kPaddleBatchLimit], positions[4 * kPaddleBatchLimit] = {};
    int64_t rows[kPaddleBatchLimit];
    int stride = 0;
    for (int i = 0; i < batch; ++i) {
        auto * seq = seqs[i];
        if (!seq || !seq->kv.allocated || seq->result.ok || seq->result.completion_ids.empty() ||
            std::find(seqs.begin(), seqs.begin() + i, seq) != seqs.begin() + i)
            return false;
        const auto & r = seq->result;
        const int64_t row = int64_t(r.prompt_ids.size()) + int64_t(r.completion_ids.size()) - 1;
        if (row < 0 || row >= seq->kv.max_seq || row + seq->rope_delta < 0 ||
            row + seq->rope_delta >= ctx.m.lhp.max_position_embeddings)
            return false;
        tokens[i] = r.completion_ids.back();
        rows[i] = row;
        for (int axis = 0; axis < 3; ++axis) positions[axis * batch + i] = (int32_t)(row + seq->rope_delta);
        const int extent = (int)std::min<int64_t>(seq->kv.max_seq, ((row + 256) / 256) * 256);
        lanes[i] = { &seq->kv, extent };
        stride = std::max(stride, extent);
    }
    if (batch > 1) stride = (stride + 15) & ~15;
    std::vector<ggml_fp16_t> masks(size_t(stride) * batch, ggml_fp32_to_fp16(-INFINITY));
    for (int i = 0; i < batch; ++i) std::fill_n(masks.data() + size_t(i) * stride, rows[i] + 1, ggml_fp32_to_fp16(0.f));

    ggml_backend_sched_reset(ctx.sched);
    struct graph_owner {
        context & ctx;
        ggml_context * g;
        ~graph_owner() {
            ggml_backend_sched_reset(ctx.sched);
            if (g) ggml_free(g);
        }
    } owner{ ctx, ggml_init({ ctx.compute_meta.size(), ctx.compute_meta.data(), true }) };
    if (!owner.g) return false;
    auto * gf = build_decode_step_graph(ctx, owner.g, 0, stride, true, lanes, batch);
    if (!core_sched::alloc_graph(ctx.sched, gf, "paddle_batch")) return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "tok_id"), tokens, 0, batch * sizeof(int32_t));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pos_ids"), positions, 0, batch * 4 * sizeof(int32_t));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "kv_index"), rows, 0, batch * sizeof(int64_t));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "kv_mask"), masks.data(), 0, masks.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_sched_graph_compute(ctx.sched, gf) != GGML_STATUS_SUCCESS) return false;
    ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    const size_t vocab = ctx.m.lhp.vocab_size;
    if (!logits || logits->ne[0] != (int64_t)vocab || logits->ne[1] != batch || logits->type != GGML_TYPE_F32)
        return false;
    std::vector<float> scores(vocab * batch);
    ggml_backend_tensor_get(logits, scores.data(), 0, scores.size() * sizeof(float));
    for (int i = 0; i < batch; ++i) {
        if (!sample_paddle(engine, *seqs[i], scores.data() + size_t(i) * vocab)) return false;
    }
    if (placement && batch > 1) {
        context::kv_cache * caches[kPaddleBatchLimit];
        for (int i = 0; i < batch; ++i) caches[i] = lanes[i].kv;
        observe_paddle_graph(ctx, gf, paddle_stage::decode, batch, batch, caches).add_to(placement->decode);
    }
    return true;
}

} // namespace qwen2vl_ocr
