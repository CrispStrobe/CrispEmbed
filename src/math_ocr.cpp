// math_ocr.cpp — DeiT+TrOCR math OCR via ggml graph compute.
//
// Uses ggml's graph-based computation for SIMD + multi-threading,
// following the same pattern as crispembed.cpp's BERT encoder.

#include "math_ocr.h"
#include "image_preprocess.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "core/gpu_backend_pref.h"
#include "core/gguf_loader.h"
#include "core/cpu_ops.h"
#include "crispembed_diff.h" // per-stage parity harness (env-gated: MATH_OCR_DIFF_REF)
#include "core/env_gate.h"

// stb_image declarations (implementation lives in image_preprocess.cpp)
extern "C" {
typedef unsigned char stbi_uc;
stbi_uc * stbi_load(char const * filename, int * x, int * y, int * channels_in_file, int desired_channels);
void stbi_image_free(void * retval_from_stbi_load);
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <string>
#include <vector>
#include "core/env_value.h"

// ---------------------------------------------------------------------------
// FP16/quantized → F32 dequantization for CPU-side tensor access
// ---------------------------------------------------------------------------

static std::vector<float> to_f32(const ggml_tensor * t) {
    if (!t) return {};
    int n = (int)ggml_nelements(t);
    std::vector<float> out(n);
    // A weight resident on CUDA/Vulkan/SYCL/HIP has a DEVICE pointer in t->data
    // that segfaults if read on the host; go through the backend buffer. Only
    // fall back to a direct read for buffer-less host tensors (CPU/Metal buffers
    // are host-visible so both paths agree there).
    std::vector<uint8_t> raw;
    const void * src_bytes;
    if (t->buffer) {
        raw.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        src_bytes = raw.data();
    } else {
        src_bytes = t->data;
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), src_bytes, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * src = (const ggml_fp16_t *)src_bytes;
        for (int i = 0; i < n; i++) out[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        // Quantized types — use ggml's dequantize
        const auto * traits = ggml_get_type_traits(t->type);
        if (traits && traits->to_float) {
            traits->to_float(src_bytes, out.data(), n);
        } else {
            memset(out.data(), 0, n * sizeof(float));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Structs
// ---------------------------------------------------------------------------

struct math_ocr_enc_layer {
    ggml_tensor *ln1_w, *ln1_b, *q_w, *q_b, *k_w, *k_b, *v_w, *v_b;
    ggml_tensor *attn_out_w, *attn_out_b, *ln2_w, *ln2_b;
    ggml_tensor *ff_up_w, *ff_up_b, *ff_down_w, *ff_down_b;
};

struct math_ocr_dec_layer {
    ggml_tensor *self_ln_w, *self_ln_b;
    ggml_tensor *self_q_w, *self_q_b, *self_k_w, *self_k_b, *self_v_w, *self_v_b;
    ggml_tensor *self_out_w, *self_out_b;
    ggml_tensor *cross_ln_w, *cross_ln_b;
    ggml_tensor *cross_q_w, *cross_q_b, *cross_k_w, *cross_k_b, *cross_v_w, *cross_v_b;
    ggml_tensor *cross_out_w, *cross_out_b;
    ggml_tensor *ff_ln_w, *ff_ln_b, *ff_up_w, *ff_up_b, *ff_down_w, *ff_down_b;
};

struct math_ocr_context {
    math_ocr_hparams hparams;

    // Encoder
    ggml_tensor *cls_token, *dist_token, *patch_proj_w, *patch_proj_b, *pos_embed;
    ggml_tensor *enc_ln_w, *enc_ln_b;
    std::vector<math_ocr_enc_layer> enc_layers;

    // Decoder
    ggml_tensor *tok_embed, *pos_embed_dec, *dec_embed_ln_w, *dec_embed_ln_b;
    ggml_tensor *dec_final_ln_w, *dec_final_ln_b, *lm_head_w, *lm_head_b;
    std::vector<math_ocr_dec_layer> dec_layers;

    // Infrastructure
    std::vector<std::string> vocab;
    core_gguf::WeightLoad wl;
    // Optional CPU-resident copy of the decoder weights (MATH_OCR_DEC_CPU=1):
    // on WebGPU-in-browser the autoregressive decode is ~5x slower on GPU
    // (per-token submit/suspend overhead on tiny matrices), so the sched is
    // steered to run decode on CPU by placing the decoder weights there.
    core_gguf::WeightLoad wl_dec;
    bool dec_on_cpu = false;
    core_cpu::DequantCache dcache; // per-context (replaces global _deq_cache)
    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    // Decode-step graph cache (MATH_OCR_DECODE_CACHE=1): dedicated gallocr
    // reserved once at max decode length, computed sched-free — see
    // run_decoder_graph.
    ggml_gallocr_t decode_galloc = nullptr;
    int n_threads;
    std::string result_buf;
    std::vector<float> char_confidences; // per-token softmax probabilities

    bool scale_embedding = true; // TrOCR: scale tok embed by sqrt(d_model)
    bool ffn_gelu = false;       // decoder FFN activation: false=ReLU (pix2tex), true=GELU (TexTeller/medieval TrOCR)
    bool byte_level_bpe = false; // RoBERTa/GPT-2 ByteLevel BPE UTF-8 detokenizer (trocr.byte_level_bpe / gpt2)
    bool rgb_input = false;      // ViTImageProcessor 3-channel RGB + PIL bicubic resize (encoder.rgb_input)
    int image_resample = 3;      // PIL resample code from encoder.resample (3 bicubic default, 2 bilinear)
    float enc_ln_eps = 1e-6f;    // encoder LayerNorm epsilon (1e-12 for ViT, 1e-6 legacy default)
    float dec_ln_eps = 1e-6f;    // decoder LayerNorm epsilon (1e-5 for HF TrOCRDecoder, 1e-6 legacy default)

    // Cached encoder output + cross-attention K/V (precomputed once)
    std::vector<float> enc_out;
    int n_enc_tokens = 0;
    std::vector<std::vector<float>> cross_k_cache; // per layer [n_enc * D]
    std::vector<std::vector<float>> cross_v_cache;

    // Cached encoder ggml graph (built once per T, reused for all crops of same size)
    ggml_context * enc_graph_g = nullptr;
    ggml_cgraph * enc_graph = nullptr;
    int enc_graph_T = -1;
    std::vector<uint8_t> enc_graph_meta; // backing memory for enc_graph_g

    // Batched encoder graph (cached per T×B)
    ggml_context * enc_batch_g = nullptr;
    ggml_cgraph * enc_batch = nullptr;
    std::vector<uint8_t> enc_batch_meta; // backing memory for enc_batch_g
    int enc_batch_T = -1;
    int enc_batch_B = -1;

    // Per-crop encoder outputs from the last encode_batch call
    std::vector<std::vector<float>> batch_enc_outs; // [n_crops][T * H]

    // Pre-allocated decoder scratch (avoids per-step heap allocs)
    struct dec_scratch {
        std::vector<float> x, normed, q, k, v, sa, sa_proj;
        std::vector<float> cq, ca, ca_proj;
        std::vector<float> inter, ffn;
        std::vector<float> logits;
        std::vector<float> scores; // for mha_1q
        bool allocated = false;
    } ds;

    // Persistent decoder KV cache on the compute device (avoids per-step re-upload).
    struct dec_kv_cache {
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor * self_k = nullptr; // [D, max_seq, n_layers]
        ggml_tensor * self_v = nullptr;
        ggml_tensor * cross_k = nullptr; // [D, n_enc, n_layers]
        ggml_tensor * cross_v = nullptr;
        int max_seq = 0;
        int n_enc = 0;
        int n_past = 0;
        bool allocated = false;
    } dkv;

    bool bench = false;

    // Per-stage diff capture (enabled when MATH_OCR_DIFF_REF is set at init).
    bool diff_capture = false;
    std::vector<float> diff_input;                                 // [n_channels*S*S] normalized CHW
    std::vector<float> diff_embed;                                 // [T*H] patch+cls+pos embedding
    std::vector<std::vector<float>> diff_enc_layers;               // per layer [T*H]
    std::vector<std::vector<float>> diff_cross_k;                  // per layer [n_enc*D]
    std::vector<std::vector<float>> diff_cross_v;                  // per layer [n_enc*D]
    std::vector<std::vector<float>> diff_step_logits;              // per step [V]
    std::vector<std::vector<std::vector<float>>> diff_step_layers; // [step][layer][D]
    std::vector<int> diff_tokens;                                  // start token + generated (pre-EOS)
};

// ---------------------------------------------------------------------------
// Tensor lookup
// ---------------------------------------------------------------------------

static ggml_tensor * F(const std::unordered_map<std::string, ggml_tensor *> & m, const char * n) {
    auto it = m.find(n);
    if (it != m.end()) return it->second;
    std::string alt(n);
    for (auto & c : alt)
        if (c == '.') c = '_';
    it = m.find(alt);
    return it != m.end() ? it->second : nullptr;
}

static void map_tensors(math_ocr_context * ctx) {
    const auto & m = ctx->wl.tensors;
    // Decoder-side tensors come from the CPU copy when the split is active.
    const auto & md = ctx->dec_on_cpu ? ctx->wl_dec.tensors : ctx->wl.tensors;
    const auto & hp = ctx->hparams;
    char buf[256];

    ctx->cls_token = F(m, "enc.embeddings.cls_token");
    ctx->dist_token = F(m, "enc.embeddings.distillation_token");
    ctx->patch_proj_w = F(m, "enc.embeddings.patch_embeddings.projection.weight");
    ctx->patch_proj_b = F(m, "enc.embeddings.patch_embeddings.projection.bias");
    ctx->pos_embed = F(m, "enc.embeddings.position_embeddings");
    ctx->enc_ln_w = F(m, "enc.layernorm.weight");
    ctx->enc_ln_b = F(m, "enc.layernorm.bias");

    ctx->enc_layers.resize(hp.enc_layers);
    for (int i = 0; i < hp.enc_layers; i++) {
        auto & l = ctx->enc_layers[i];
        auto E = [&](const char * s) {
            snprintf(buf, sizeof(buf), "enc.encoder.layer.%d.%s", i, s);
            return F(m, buf);
        };
        l.ln1_w = E("layernorm_before.weight");
        l.ln1_b = E("layernorm_before.bias");
        l.q_w = E("attention.attention.query.weight");
        l.q_b = E("attention.attention.query.bias");
        l.k_w = E("attention.attention.key.weight");
        l.k_b = E("attention.attention.key.bias");
        l.v_w = E("attention.attention.value.weight");
        l.v_b = E("attention.attention.value.bias");
        l.attn_out_w = E("attention.output.dense.weight");
        l.attn_out_b = E("attention.output.dense.bias");
        l.ln2_w = E("layernorm_after.weight");
        l.ln2_b = E("layernorm_after.bias");
        l.ff_up_w = E("intermediate.dense.weight");
        l.ff_up_b = E("intermediate.dense.bias");
        l.ff_down_w = E("output.dense.weight");
        l.ff_down_b = E("output.dense.bias");
    }

    auto D2 = [&](const char * s, const char * f) {
        auto * t = F(md, s);
        return t ? t : F(md, f);
    };
    ctx->tok_embed = D2("dec.d.embed_tokens.weight", "dec.decoder.model.decoder.embed_tokens.weight");
    ctx->pos_embed_dec = D2("dec.d.embed_positions.weight", "dec.decoder.model.decoder.embed_positions.weight");
    ctx->dec_embed_ln_w =
        D2("dec.d.layernorm_embedding.weight", "dec.decoder.model.decoder.layernorm_embedding.weight");
    ctx->dec_embed_ln_b = D2("dec.d.layernorm_embedding.bias", "dec.decoder.model.decoder.layernorm_embedding.bias");
    ctx->dec_final_ln_w = D2("dec.d.layer_norm.weight", "dec.decoder.model.decoder.layer_norm.weight");
    ctx->dec_final_ln_b = D2("dec.d.layer_norm.bias", "dec.decoder.model.decoder.layer_norm.bias");
    ctx->lm_head_w = F(md, "dec.lm_head.weight");
    ctx->lm_head_b = F(md, "dec.lm_head.bias");
    // Tied embeddings: lm_head shares embed_tokens weight
    if (!ctx->lm_head_w && ctx->tok_embed) ctx->lm_head_w = ctx->tok_embed;

    ctx->dec_layers.resize(hp.dec_layers);
    for (int i = 0; i < hp.dec_layers; i++) {
        auto & l = ctx->dec_layers[i];
        auto DL = [&](const char * s) {
            snprintf(buf, sizeof(buf), "dec.d.layers.%d.%s", i, s);
            auto * t = F(md, buf);
            if (t) return t;
            snprintf(buf, sizeof(buf), "dec.decoder.model.decoder.layers.%d.%s", i, s);
            return F(md, buf);
        };
        l.self_ln_w = DL("self_attn_layer_norm.weight");
        l.self_ln_b = DL("self_attn_layer_norm.bias");
        l.self_q_w = DL("self_attn.q_proj.weight");
        l.self_q_b = DL("self_attn.q_proj.bias");
        l.self_k_w = DL("self_attn.k_proj.weight");
        l.self_k_b = DL("self_attn.k_proj.bias");
        l.self_v_w = DL("self_attn.v_proj.weight");
        l.self_v_b = DL("self_attn.v_proj.bias");
        l.self_out_w = DL("self_attn.out_proj.weight");
        l.self_out_b = DL("self_attn.out_proj.bias");
        auto * xw = DL("xaln.weight");
        l.cross_ln_w = xw ? xw : DL("encoder_attn_layer_norm.weight");
        auto * xb = DL("xaln.bias");
        l.cross_ln_b = xb ? xb : DL("encoder_attn_layer_norm.bias");
        l.cross_q_w = DL("encoder_attn.q_proj.weight");
        l.cross_q_b = DL("encoder_attn.q_proj.bias");
        l.cross_k_w = DL("encoder_attn.k_proj.weight");
        l.cross_k_b = DL("encoder_attn.k_proj.bias");
        l.cross_v_w = DL("encoder_attn.v_proj.weight");
        l.cross_v_b = DL("encoder_attn.v_proj.bias");
        l.cross_out_w = DL("encoder_attn.out_proj.weight");
        l.cross_out_b = DL("encoder_attn.out_proj.bias");
        l.ff_ln_w = DL("final_layer_norm.weight");
        l.ff_ln_b = DL("final_layer_norm.bias");
        l.ff_up_w = DL("fc1.weight");
        l.ff_up_b = DL("fc1.bias");
        l.ff_down_w = DL("fc2.weight");
        l.ff_down_b = DL("fc2.bias");
    }
}

// ---------------------------------------------------------------------------
// ggml graph helpers
// ---------------------------------------------------------------------------

// LayerNorm via ggml ops
// Ensure tensor is F32 for binary ops (quantized models keep biases as F16)
static ggml_tensor * ensure_f32(ggml_context * g, ggml_tensor * t) {
    if (!t || t->type == GGML_TYPE_F32) return t;
    return ggml_cast(g, t, GGML_TYPE_F32);
}

static ggml_tensor * g_ln(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps = 1e-6f) {
    if (!w) return x;
    x = ggml_norm(g, x, eps);
    x = ggml_mul(g, x, ensure_f32(g, w));
    if (b) x = ggml_add(g, x, ensure_f32(g, b));
    return x;
}

// Linear projection: out = W @ x + b  (W is [out, in], x is [in, T])
// ggml_mul_mat handles mixed-precision natively; only bias add needs F32 cast.
static ggml_tensor * g_linear(ggml_context * g, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    if (!w) return x;
    x = ggml_mul_mat(g, w, x);
    if (b) x = ggml_add(g, x, ensure_f32(g, b));
    return x;
}

// Multi-head self-attention (non-causal, symmetric Q/K/V length)
static ggml_tensor * g_mha(ggml_context * g, ggml_tensor * Q, ggml_tensor * K, ggml_tensor * V, int n_heads, int T) {
    int H = Q->ne[0];
    int hd = H / n_heads;
    // Reshape [H, T] → [hd, nh, T] → permute → [hd, T, nh] → cont.
    // NOTE: this MUST stay manual F32 matmul + soft_max_ext. Converting the
    // encoder to ggml_flash_attn_ext (F16 intermediate) is byte-identical on
    // Metal but DIVERGES on the CPU kernel for this 578×578 full-attention shape
    // (transcript changed: GOOD→DSP.90, CARDS→RECEIPT) — the mul_mat kernels
    // also require contiguous src, so the conts are load-bearing here. Only the
    // single-query decoder (g_mha_1q) can drop conts + use flash safely.
    Q = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, Q, hd, n_heads, T), 0, 2, 1, 3));
    K = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, K, hd, n_heads, T), 0, 2, 1, 3));
    V = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, V, hd, n_heads, T), 0, 2, 1, 3));
    // Q,K,V: [hd, T, nh]

    ggml_tensor * attn;
    // Manual matmul attention (more reliable than flash_attn_ext for some models)
    ggml_tensor * scores = ggml_mul_mat(g, K, Q); // [T, T, nh]
    scores = ggml_soft_max_ext(g, scores, nullptr, 1.0f / sqrtf((float)hd), 0.0f);
    ggml_tensor * V_t = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3)); // [T, hd, nh]
    attn = ggml_mul_mat(g, V_t, scores);                              // [hd, T, nh]

    // Output: [hd, T, nh] → [hd, nh, T] → [H, T]
    attn = ggml_cont(g, ggml_permute(g, attn, 0, 2, 1, 3));
    return ggml_reshape_2d(g, attn, H, T);
}

// Multi-head self-attention with batch dimension.
// Q, K, V: [H, T, B]; returns [H, T, B]
static ggml_tensor * g_mha_batch(ggml_context * g, ggml_tensor * Q, ggml_tensor * K, ggml_tensor * V, int n_heads,
                                 int T, int B) {
    int H = (int)Q->ne[0];
    int hd = H / n_heads;
    // [H, T, B] → [hd, nh, T, B] → permute → [hd, T, nh, B]
    Q = ggml_cont(g, ggml_permute(g, ggml_reshape_4d(g, Q, hd, n_heads, T, B), 0, 2, 1, 3));
    K = ggml_cont(g, ggml_permute(g, ggml_reshape_4d(g, K, hd, n_heads, T, B), 0, 2, 1, 3));
    V = ggml_cont(g, ggml_permute(g, ggml_reshape_4d(g, V, hd, n_heads, T, B), 0, 2, 1, 3));
    // flash_attn: Q[hd,T,nh,B] → result[hd,nh,T,B] (permuted)
    ggml_tensor * attn = ggml_flash_attn_ext(g, Q, K, V, nullptr, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    // flash_attn_ext already applies permute(0,2,1,3): output is [hd, nh, T, B].
    // Reshape straight to [H, T, B] — the old manual-path permute scrambled it.
    return ggml_reshape_3d(g, attn, H, T, B);
}

// Batched encoder graph: processes B images simultaneously.
// Input: [H, T, B] pre-embedded patches; output: [H, T, B] encoder features.
static ggml_cgraph * build_encoder_graph_batch(math_ocr_context * ctx, ggml_context * g, int T, int B) {
    const auto & hp = ctx->hparams;
    const int H = hp.enc_hidden;

    ggml_cgraph * gf = ggml_new_graph_custom(g, hp.enc_layers * 80 + 512, false);

    ggml_tensor * inp = ggml_new_tensor_3d(g, GGML_TYPE_F32, H, T, B);
    ggml_set_name(inp, "enc_batch_input");
    ggml_set_input(inp);

    ggml_tensor * cur = inp;

    for (int il = 0; il < hp.enc_layers; il++) {
        const auto & L = ctx->enc_layers[il];
        if (!L.q_w) continue;

        ggml_tensor * residual = cur;
        cur = g_ln(g, cur, L.ln1_w, L.ln1_b, ctx->enc_ln_eps);

        ggml_tensor * Q = g_linear(g, cur, L.q_w, L.q_b);
        ggml_tensor * K = g_linear(g, cur, L.k_w, L.k_b);
        ggml_tensor * V = g_linear(g, cur, L.v_w, L.v_b);
        ggml_tensor * attn = g_mha_batch(g, Q, K, V, hp.enc_heads, T, B);
        attn = g_linear(g, attn, L.attn_out_w, L.attn_out_b);
        cur = ggml_add(g, residual, attn);

        residual = cur;
        cur = g_ln(g, cur, L.ln2_w, L.ln2_b, ctx->enc_ln_eps);
        ggml_tensor * up = g_linear(g, cur, L.ff_up_w, L.ff_up_b);
        up = ggml_gelu_erf(g, up); // DeiT encoder: exact GELU (hidden_act="gelu")
        cur = g_linear(g, up, L.ff_down_w, L.ff_down_b);
        cur = ggml_add(g, residual, cur);
    }

    if (ctx->enc_ln_w) cur = g_ln(g, cur, ctx->enc_ln_w, ctx->enc_ln_b, ctx->enc_ln_eps);

    ggml_set_name(cur, "enc_batch_output");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// Multi-head attention with single-token query vs multi-token K/V (asymmetric).
// Q: [D, 1], K: [D, n_kv], V: [D, n_kv]
// Returns: [D, 1]
static ggml_tensor * g_mha_1q(ggml_context * g, ggml_tensor * Q, ggml_tensor * K, ggml_tensor * V, int n_heads,
                              int n_kv) {
    int H = (int)Q->ne[0];
    int hd = H / n_heads;
    // flash_attn_ext only requires row-contiguous src (nb0 == type_size), which
    // permute(0,2,1,3) preserves — so the ggml_cont copies after each permute
    // were unnecessary. Dropping them removes 3 copy-kernels per attention call
    // (6/layer across self+cross): decode-step graph 355 -> 319 nodes and the
    // decode step runs ~30% faster (interleaved trocr q8 Metal: 45.5 -> 31.5 ms,
    // no overlap), transcript byte-identical on Metal AND CPU (fox + scan_strip).
    // Default is now cont-off; MATH_OCR_ATTN_CONT=1 restores the old copies for
    // regression bisection.
    static const bool keep_cont = core_env::on("MATH_OCR_ATTN_CONT");
    auto shape = [&](ggml_tensor * t, int seq) {
        t = ggml_permute(g, ggml_reshape_3d(g, t, hd, n_heads, seq), 0, 2, 1, 3); // [hd, seq, nh]
        return keep_cont ? ggml_cont(g, t) : t;
    };
    Q = shape(Q, 1);
    K = shape(K, n_kv);
    V = shape(V, n_kv);

    // flash_attn_ext: Q [hd,1,nh], K [hd,n_kv,nh], V [hd,n_kv,nh] → output [hd,1,nh]
    ggml_tensor * attn = ggml_flash_attn_ext(g, Q, K, V, nullptr, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    // flash_attn_ext output is already [hd, nh, 1]; reshape straight to [H, 1].
    return ggml_reshape_2d(g, attn, H, 1);
}

// ---------------------------------------------------------------------------
// Encoder graph
// ---------------------------------------------------------------------------

static ggml_cgraph * build_encoder_graph(math_ocr_context * ctx, ggml_context * g, int T) {
    const auto & hp = ctx->hparams;
    const int H = hp.enc_hidden;

    // Env-gated per-layer outputs for the crispembed_diff harness (MATH_OCR_DIFF_REF).
    // ggml_set_output keeps each layer's activation live so run_encoder can read it
    // back and compare it to the Python reference — the doc's "first layer < 0.999
    // = the bug" recipe. Off by default (no perturbation of the normal forward).
    const bool diff_layers = core_env::value("MATH_OCR_DIFF_REF") != nullptr;

    ggml_cgraph * gf = ggml_new_graph_custom(g, hp.enc_layers * 60 + 512, false);

    // Input: pre-embedded patches [H, T] as a float input tensor
    ggml_tensor * inp = ggml_new_tensor_2d(g, GGML_TYPE_F32, H, T);
    ggml_set_name(inp, "enc_input");
    ggml_set_input(inp);

    ggml_tensor * cur = inp;

    // Log input tensor shape
    fprintf(stderr, "math_ocr: graph input ne=[%lld, %lld]\n", (long long)inp->ne[0], (long long)inp->ne[1]);

    // Transformer layers
    for (int il = 0; il < hp.enc_layers; il++) {
        const auto & L = ctx->enc_layers[il];
        if (!L.q_w) continue;

        ggml_tensor * residual = cur;

        // Pre-LN
        cur = g_ln(g, cur, L.ln1_w, L.ln1_b, ctx->enc_ln_eps);

        // Self-attention
        if (il == 0 && L.q_w) {
            fprintf(stderr, "math_ocr: layer 0 q_w ne=[%lld, %lld], cur ne=[%lld, %lld]\n", (long long)L.q_w->ne[0],
                    (long long)L.q_w->ne[1], (long long)cur->ne[0], (long long)cur->ne[1]);
        }
        ggml_tensor * Q = g_linear(g, cur, L.q_w, L.q_b);
        ggml_tensor * K = g_linear(g, cur, L.k_w, L.k_b);
        ggml_tensor * V = g_linear(g, cur, L.v_w, L.v_b);
        ggml_tensor * attn = g_mha(g, Q, K, V, hp.enc_heads, T);
        attn = g_linear(g, attn, L.attn_out_w, L.attn_out_b);
        cur = ggml_add(g, residual, attn);

        // Post-LN + FFN
        residual = cur;
        cur = g_ln(g, cur, L.ln2_w, L.ln2_b, ctx->enc_ln_eps);
        ggml_tensor * up = g_linear(g, cur, L.ff_up_w, L.ff_up_b);
        up = ggml_gelu_erf(g, up); // DeiT uses exact GELU (hidden_act="gelu"), not the tanh approx
        cur = g_linear(g, up, L.ff_down_w, L.ff_down_b);
        cur = ggml_add(g, residual, cur);

        if (diff_layers) {
            char lname[24];
            snprintf(lname, sizeof(lname), "enc_layer_%d", il);
            ggml_set_name(cur, lname);
            ggml_set_output(cur);
        }
    }

    // Final LN
    if (ctx->enc_ln_w) cur = g_ln(g, cur, ctx->enc_ln_w, ctx->enc_ln_b, ctx->enc_ln_eps);

    ggml_set_name(cur, "enc_output");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// ---------------------------------------------------------------------------
// Cross-attention K/V precomputation helper
// (shared by single-image recognize and batch decode paths)
// ---------------------------------------------------------------------------

static void precompute_cross_kv(math_ocr_context * ctx) {
    const int n_enc = ctx->n_enc_tokens;
    const int D = ctx->hparams.dec_d_model;
    const int E = ctx->hparams.enc_hidden;
    const int n_dec = ctx->hparams.dec_layers;

    ctx->cross_k_cache.resize(n_dec);
    ctx->cross_v_cache.resize(n_dec);

    size_t meta_sz = 64 * 1024 * 1024;
    std::vector<uint8_t> meta(meta_sz);
    ggml_init_params ip = { meta_sz, meta.data(), true };
    ggml_context * g = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(g, n_dec * 6 + 16, false);

    ggml_tensor * enc_inp = ggml_new_tensor_2d(g, GGML_TYPE_F32, E, n_enc);
    ggml_set_name(enc_inp, "enc_for_cross");
    ggml_set_input(enc_inp);

    for (int li = 0; li < n_dec; li++) {
        const auto & l = ctx->dec_layers[li];
        char name[64];

        ggml_tensor * k = ggml_mul_mat(g, l.cross_k_w, enc_inp);
        if (l.cross_k_b) k = ggml_add(g, k, ensure_f32(g, l.cross_k_b));
        snprintf(name, sizeof(name), "cross_k_%d", li);
        ggml_set_name(k, name);
        ggml_set_output(k);

        ggml_tensor * v = ggml_mul_mat(g, l.cross_v_w, enc_inp);
        if (l.cross_v_b) v = ggml_add(g, v, ensure_f32(g, l.cross_v_b));
        snprintf(name, sizeof(name), "cross_v_%d", li);
        ggml_set_name(v, name);
        ggml_set_output(v);

        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, v);
    }

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "math_ocr: cross K/V alloc failed\n");
        ggml_free(g);
        return;
    }

    ggml_tensor * inp_t = ggml_graph_get_tensor(gf, "enc_for_cross");
    if (inp_t) ggml_backend_tensor_set(inp_t, ctx->enc_out.data(), 0, n_enc * E * sizeof(float));
    ggml_backend_sched_graph_compute(ctx->sched, gf);

    for (int li = 0; li < n_dec; li++) {
        ctx->cross_k_cache[li].resize(n_enc * D);
        ctx->cross_v_cache[li].resize(n_enc * D);
        char name[64];
        snprintf(name, sizeof(name), "cross_k_%d", li);
        ggml_tensor * kt = ggml_graph_get_tensor(gf, name);
        if (kt) ggml_backend_tensor_get(kt, ctx->cross_k_cache[li].data(), 0, n_enc * D * sizeof(float));
        snprintf(name, sizeof(name), "cross_v_%d", li);
        ggml_tensor * vt = ggml_graph_get_tensor(gf, name);
        if (vt) ggml_backend_tensor_get(vt, ctx->cross_v_cache[li].data(), 0, n_enc * D * sizeof(float));
    }
    if (ctx->diff_capture) {
        ctx->diff_cross_k = ctx->cross_k_cache;
        ctx->diff_cross_v = ctx->cross_v_cache;
    }
    ggml_free(g);
}

// ---------------------------------------------------------------------------
// Run encoder
// ---------------------------------------------------------------------------

static void run_encoder(math_ocr_context * ctx, const float * pixels_rgb, int img_w, int img_h) {
    const auto & hp = ctx->hparams;
    const int P = hp.patch_size, H = hp.enc_hidden;
    const int npw = img_w / P, nph = img_h / P;
    const int n_patches = npw * nph;
    // DeiT has CLS + distillation = +2; ViT has only CLS = +1
    const int n_special = (ctx->dist_token != nullptr) ? 2 : 1;
    const int T = n_patches + n_special;

    // Step 1: CPU-side patch embedding (conv projection)
    // This is a small op — keep on CPU, feed result to graph as input
    std::vector<float> embedded(T * H, 0.0f);

    // Derive channel count from patch embedding weight: shape [H, C*P*P]
    const int patch_weight_dim = ctx->patch_proj_w ? (int)(ggml_nelements(ctx->patch_proj_w) / H) : 3 * P * P;
    const int n_channels = patch_weight_dim / (P * P);

    if (ctx->patch_proj_w) {
        auto W_buf = to_f32(ctx->patch_proj_w);
        auto B_buf = to_f32(ctx->patch_proj_b);
        const float * W = W_buf.data();
        const float * B = B_buf.empty() ? nullptr : B_buf.data();
        for (int py = 0; py < nph; py++) {
            for (int px = 0; px < npw; px++) {
                // ggml stores in column-major: tensor[H, T] → data[t * H + h]
                int t = py * npw + px + n_special;
                for (int h = 0; h < H; h++) {
                    float sum = B ? B[h] : 0.0f;
                    for (int c = 0; c < n_channels; c++)
                        for (int dy = 0; dy < P; dy++)
                            for (int dx = 0; dx < P; dx++) {
                                int sy = py * P + dy, sx = px * P + dx;
                                float v = pixels_rgb[(c * img_h + sy) * img_w + sx];
                                sum += v * W[h * patch_weight_dim + c * P * P + dy * P + dx];
                            }
                    embedded[t * H + h] = sum;
                }
            }
        }
    }

    // CLS + distillation tokens (dequantize for FP16/quantized models)
    if (ctx->cls_token) {
        auto d = to_f32(ctx->cls_token);
        for (int h = 0; h < H && h < (int)d.size(); h++) embedded[0 * H + h] = d[h];
    }
    if (ctx->dist_token) {
        auto d = to_f32(ctx->dist_token);
        for (int h = 0; h < H && h < (int)d.size(); h++) embedded[1 * H + h] = d[h];
    }

    // Positional embeddings
    if (ctx->pos_embed) {
        auto pe = to_f32(ctx->pos_embed);
        int n = std::min(T * H, (int)pe.size());
        for (int i = 0; i < n; i++) embedded[i] += pe[i];
    }

    // Step 2: Build the ggml graph for the transformer layers.
    // Always rebuild: reusing a cached graph across ggml_backend_sched_reset
    // + alloc cycles is not re-entrant (second compute traps 'unreachable'
    // on WebGPU and returned empty output on other backends — same class as
    // the Parakeet enc-cache collapse). Graph build cost is microseconds
    // next to the encoder compute.
    if (true) {
        // Free old cached graph if T changed (different image size)
        if (ctx->enc_graph_g) {
            ggml_free(ctx->enc_graph_g);
            ctx->enc_graph_g = nullptr;
        }
        ctx->enc_graph = nullptr;

        // The graph + tensor structs are CACHED in ctx beyond this scope, so
        // the metadata pool must be owned by the ggml context (mem_buffer =
        // nullptr → ggml mallocs it, ggml_free releases it). A stack-local
        // buffer here is a use-after-free: the CPU backend's work buffer
        // reuses the freed block and mul_mat's quantized-activation writes
        // clobber the cached tensor structs (hard crash on WASM, silent on
        // macOS malloc).
        size_t meta_size = 16 * 1024 * 1024;
        ctx->enc_graph_meta.resize(meta_size);
        ggml_init_params ip = { meta_size, ctx->enc_graph_meta.data(), true };
        ggml_context * g = ggml_init(ip);
        ctx->enc_graph = build_encoder_graph(ctx, g, T);
        ctx->enc_graph_g = g;
        ctx->enc_graph_T = T;

        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, ctx->enc_graph)) {
            fprintf(stderr, "math_ocr: encoder alloc failed\n");
            ggml_free(ctx->enc_graph_g);
            ctx->enc_graph_g = nullptr;
            ctx->enc_graph = nullptr;
            ctx->enc_graph_T = -1;
            return;
        }
    } else {
        ggml_backend_sched_reset(ctx->sched);
        if (!ggml_backend_sched_alloc_graph(ctx->sched, ctx->enc_graph)) {
            fprintf(stderr, "math_ocr: encoder realloc failed\n");
            return;
        }
    }

    ggml_tensor * inp = ggml_graph_get_tensor(ctx->enc_graph, "enc_input");
    if (inp) ggml_backend_tensor_set(inp, embedded.data(), 0, T * H * sizeof(float));

    ggml_backend_sched_graph_compute(ctx->sched, ctx->enc_graph);

    ggml_tensor * out = ggml_graph_get_tensor(ctx->enc_graph, "enc_output");
    ctx->enc_out.resize(T * H);
    if (out) ggml_backend_tensor_get(out, ctx->enc_out.data(), 0, T * H * sizeof(float));
    if (const char * dp = std::getenv("MATH_OCR_DUMP_ENC")) { // DEBUG: dump encoder memory [T,H]
        FILE * fp = fopen(dp, "wb");
        if (fp) {
            fwrite(ctx->enc_out.data(), sizeof(float), (size_t)T * H, fp);
            fclose(fp);
            fprintf(stderr, "math_ocr: dumped enc_out [%d,%d] to %s\n", T, H, dp);
        }
    }

    if (ctx->diff_capture) {
        ctx->diff_embed = embedded;
        ctx->diff_enc_layers.assign((size_t)hp.enc_layers, std::vector<float>());
        std::vector<float> buf((size_t)T * H);
        for (int il = 0; il < hp.enc_layers; il++) {
            char lname[24];
            snprintf(lname, sizeof(lname), "enc_layer_%d", il);
            ggml_tensor * lt = ggml_graph_get_tensor(ctx->enc_graph, lname);
            if (lt) {
                ggml_backend_tensor_get(lt, buf.data(), 0, (size_t)T * H * sizeof(float));
                ctx->diff_enc_layers[(size_t)il] = buf;
            }
        }
    }

    // --- Per-stage parity harness (MATH_OCR_DIFF_REF=ref.gguf) ----------------
    // Compare the input embed (structural gate FIRST), each encoder layer, and
    // the final output vs the Python reference. Per-token cos (row_dim=0 → D=
    // hidden, gguf dim order). If enc_embed < ~0.99999 the divergence is a
    // structural input/preprocessing mismatch, not a per-layer numeric bug.
    if (const char * diff_ref = core_env::value("MATH_OCR_DIFF_REF")) {
        crispembed_diff::Ref ref;
        if (ref.load(diff_ref)) {
            auto report = [](const char * nm, const crispembed_diff::Report & r) {
                fprintf(stderr, "[math-ocr-diff] %-13s cos_min=%.6f cos_mean=%.6f max_abs=%.2e %s\n", nm, r.cos_min,
                        r.cos_mean, r.max_abs, r.is_pass() ? "PASS" : "FAIL");
            };
            if (ref.has("enc_embed")) {
                report("enc_embed", ref.compare("enc_embed", embedded.data(), (size_t)T * H, 0));
            }
            std::vector<float> buf((size_t)T * H);
            for (int il = 0; il < ctx->hparams.enc_layers; il++) {
                char lname[24];
                snprintf(lname, sizeof(lname), "enc_layer_%d", il);
                if (!ref.has(lname)) continue;
                ggml_tensor * lt = ggml_graph_get_tensor(ctx->enc_graph, lname);
                if (!lt) continue;
                ggml_backend_tensor_get(lt, buf.data(), 0, (size_t)T * H * sizeof(float));
                report(lname, ref.compare(lname, buf.data(), (size_t)T * H, 0));
            }
            if (ref.has("enc_output")) {
                report("enc_output", ref.compare("enc_output", ctx->enc_out.data(), (size_t)T * H, 0));
            }
        }
    }

    ctx->n_enc_tokens = T;
}

// ---------------------------------------------------------------------------
// Decoder (scalar — fast enough for autoregressive single-token steps)
// ---------------------------------------------------------------------------

// Per-context dequant cache (was global static — thread-unsafe + leaked across contexts)
static const float * cached_f32(math_ocr_context * ctx, const ggml_tensor * t) {
    return ctx->dcache.get(t);
}

static void layernorm_cpu(math_ocr_context * ctx, const float * x, float * y, int D, const ggml_tensor * w,
                          const ggml_tensor * b, float eps = 1e-6f) {
    if (!w || !b) {
        if (x != y) memcpy(y, x, D * sizeof(float));
        return;
    }
    const float * W = cached_f32(ctx, w);
    const float * B = cached_f32(ctx, b);
    float mean = 0, var = 0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var / D + eps);
    for (int i = 0; i < D; i++) y[i] = (x[i] - mean) * inv * W[i] + B[i];
}

static void linear_cpu(math_ocr_context * ctx, const float * inp, float * out, int in_d, int out_d,
                       const ggml_tensor * w, const ggml_tensor * b) {
    if (!w) {
        memset(out, 0, out_d * sizeof(float));
        return;
    }
    const float * W = cached_f32(ctx, w);
    const float * B = cached_f32(ctx, b);
    core_cpu::linear_cpu(inp, out, in_d, out_d, W, B);
}

// MHA with pre-allocated scores buffer (avoids per-head heap alloc)
static void mha_1q(const float * q, const float * K, const float * V, float * out, int n_kv, int D, int n_heads,
                   float * scores_buf) {
    int hd = D / n_heads;
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < n_heads; h++) {
        int off = h * hd;
        float mx = -1e9f;
        for (int k = 0; k < n_kv; k++) {
            scores_buf[k] = core_cpu::dot_product(q + off, &K[k * D + off], hd) * scale;
            if (scores_buf[k] > mx) mx = scores_buf[k];
        }
        float se = 0;
        for (int k = 0; k < n_kv; k++) {
            scores_buf[k] = expf(scores_buf[k] - mx);
            se += scores_buf[k];
        }
        float inv = 1.0f / se;
        for (int k = 0; k < n_kv; k++) scores_buf[k] *= inv;
        for (int d = 0; d < hd; d++) {
            float sum = 0;
            for (int k = 0; k < n_kv; k++) sum += scores_buf[k] * V[k * D + off + d];
            out[off + d] = sum;
        }
    }
}

static void ensure_dec_scratch(math_ocr_context * ctx, int max_kv) {
    if (ctx->ds.allocated) return;
    const auto & hp = ctx->hparams;
    const int D = hp.dec_d_model, V = hp.vocab_size, FF = hp.dec_ffn_dim;
    int n_enc = ctx->n_enc_tokens;

    ctx->ds.x.resize(D);
    ctx->ds.q.resize(D);
    ctx->ds.k.resize(D);
    ctx->ds.v.resize(D);
    ctx->ds.sa.resize(D);
    ctx->ds.sa_proj.resize(D);
    ctx->ds.cq.resize(D);
    ctx->ds.ca.resize(D);
    ctx->ds.ca_proj.resize(D);
    ctx->ds.inter.resize(FF);
    ctx->ds.ffn.resize(D);
    ctx->ds.logits.resize(V);
    ctx->ds.scores.resize(std::max(max_kv, n_enc));
    ctx->ds.allocated = true;
}

static bool alloc_dec_kv_cache(math_ocr_context * ctx, int max_seq, int n_enc) {
    auto & kv = ctx->dkv;
    if (kv.allocated && kv.max_seq >= max_seq && kv.n_enc >= n_enc) {
        kv.n_past = 0;
        if (kv.buf) ggml_backend_buffer_clear(kv.buf, 0);
        return true;
    }
    if (kv.buf) {
        ggml_backend_buffer_free(kv.buf);
        kv.buf = nullptr;
    }
    if (kv.ctx) {
        ggml_free(kv.ctx);
        kv.ctx = nullptr;
    }
    kv.allocated = false;

    const int D = ctx->hparams.dec_d_model;
    const int nl = ctx->hparams.dec_layers;

    size_t mem = 4 * ggml_tensor_overhead() + ggml_graph_overhead();
    ggml_init_params ip = { mem, nullptr, true };
    kv.ctx = ggml_init(ip);
    if (!kv.ctx) return false;

    kv.self_k = ggml_new_tensor_3d(kv.ctx, GGML_TYPE_F32, D, max_seq, nl);
    kv.self_v = ggml_new_tensor_3d(kv.ctx, GGML_TYPE_F32, D, max_seq, nl);
    kv.cross_k = ggml_new_tensor_3d(kv.ctx, GGML_TYPE_F32, D, n_enc, nl);
    kv.cross_v = ggml_new_tensor_3d(kv.ctx, GGML_TYPE_F32, D, n_enc, nl);

    kv.buf = ggml_backend_alloc_ctx_tensors(kv.ctx, ctx->backend);
    if (!kv.buf) {
        fprintf(stderr, "math_ocr: KV cache alloc failed\n");
        ggml_free(kv.ctx);
        kv.ctx = nullptr;
        return false;
    }
    ggml_backend_buffer_clear(kv.buf, 0);

    kv.max_seq = max_seq;
    kv.n_enc = n_enc;
    kv.n_past = 0;
    kv.allocated = true;

    size_t bytes = ggml_backend_buffer_get_size(kv.buf);
    fprintf(stderr, "math_ocr: decoder KV cache: %d layers, max_seq=%d, n_enc=%d, %.1f MB\n", nl, max_seq, n_enc,
            (float)bytes / 1024 / 1024);
    return true;
}

static void free_dec_kv_cache(math_ocr_context * ctx) {
    auto & kv = ctx->dkv;
    if (kv.buf) {
        ggml_backend_buffer_free(kv.buf);
        kv.buf = nullptr;
    }
    if (kv.ctx) {
        ggml_free(kv.ctx);
        kv.ctx = nullptr;
    }
    kv.allocated = false;
    kv.n_past = 0;
}

static std::vector<float> decoder_step_scalar(math_ocr_context * ctx, int tok, int step,
                                              std::vector<std::vector<float>> & kv_k,
                                              std::vector<std::vector<float>> & kv_v) {
    const auto & hp = ctx->hparams;
    const int D = hp.dec_d_model, V = hp.vocab_size;
    auto & ds = ctx->ds;

    memset(ds.x.data(), 0, D * sizeof(float));

    // Token + positional embedding
    if (ctx->tok_embed && tok >= 0 && tok < V) {
        auto emb = to_f32(ctx->tok_embed);
        float sc = ctx->scale_embedding ? sqrtf((float)D) : 1.0f;
        for (int i = 0; i < D; i++) ds.x[i] = emb[tok * D + i] * sc;
    }
    if (ctx->pos_embed_dec) {
        auto pe = to_f32(ctx->pos_embed_dec);
        int pos = step + 2;
        if (pos < hp.max_seq_len)
            for (int i = 0; i < D && pos * D + i < (int)pe.size(); i++) ds.x[i] += pe[pos * D + i];
    }
    layernorm_cpu(ctx, ds.x.data(), ds.x.data(), D, ctx->dec_embed_ln_w, ctx->dec_embed_ln_b, ctx->dec_ln_eps);
    if (step == 0) {
        fprintf(stderr, "math_ocr: dec embed+pos+ln x[:5]=[%.4f %.4f %.4f %.4f %.4f]\n", ds.x[0], ds.x[1], ds.x[2],
                ds.x[3], ds.x[4]);
    }

    for (int li = 0; li < hp.dec_layers; li++) {
        const auto & l = ctx->dec_layers[li];
        if (!l.self_q_w) continue;

        // Self-attention
        linear_cpu(ctx, ds.x.data(), ds.q.data(), D, D, l.self_q_w, l.self_q_b);
        linear_cpu(ctx, ds.x.data(), ds.k.data(), D, D, l.self_k_w, l.self_k_b);
        linear_cpu(ctx, ds.x.data(), ds.v.data(), D, D, l.self_v_w, l.self_v_b);
        kv_k[li].insert(kv_k[li].end(), ds.k.begin(), ds.k.end());
        kv_v[li].insert(kv_v[li].end(), ds.v.begin(), ds.v.end());

        mha_1q(ds.q.data(), kv_k[li].data(), kv_v[li].data(), ds.sa.data(), step + 1, D, hp.dec_heads,
               ds.scores.data());
        linear_cpu(ctx, ds.sa.data(), ds.sa_proj.data(), D, D, l.self_out_w, l.self_out_b);
        for (int i = 0; i < D; i++) ds.x[i] += ds.sa_proj[i];
        layernorm_cpu(ctx, ds.x.data(), ds.x.data(), D, l.self_ln_w, l.self_ln_b, ctx->dec_ln_eps);

        // Cross-attention
        if (l.cross_q_w && !ctx->enc_out.empty()) {
            linear_cpu(ctx, ds.x.data(), ds.cq.data(), D, D, l.cross_q_w, l.cross_q_b);

            int n_enc = ctx->n_enc_tokens;
            const float * ck = ctx->cross_k_cache[li].data();
            const float * cv = ctx->cross_v_cache[li].data();

            mha_1q(ds.cq.data(), ck, cv, ds.ca.data(), n_enc, D, hp.dec_heads, ds.scores.data());
            linear_cpu(ctx, ds.ca.data(), ds.ca_proj.data(), D, D, l.cross_out_w, l.cross_out_b);
            for (int i = 0; i < D; i++) ds.x[i] += ds.ca_proj[i];
            layernorm_cpu(ctx, ds.x.data(), ds.x.data(), D, l.cross_ln_w, l.cross_ln_b, ctx->dec_ln_eps);
        }

        // FFN
        if (l.ff_up_w) {
            const int FF = hp.dec_ffn_dim;
            linear_cpu(ctx, ds.x.data(), ds.inter.data(), D, FF, l.ff_up_w, l.ff_up_b);
            if (ctx->ffn_gelu)
                for (int i = 0; i < FF; i++) {
                    float v = ds.inter[i];
                    ds.inter[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f)); // exact GELU
                }
            else
                for (int i = 0; i < FF; i++) ds.inter[i] = ds.inter[i] > 0 ? ds.inter[i] : 0;
            linear_cpu(ctx, ds.inter.data(), ds.ffn.data(), FF, D, l.ff_down_w, l.ff_down_b);
            for (int i = 0; i < D; i++) ds.x[i] += ds.ffn[i];
            layernorm_cpu(ctx, ds.x.data(), ds.x.data(), D, l.ff_ln_w, l.ff_ln_b, ctx->dec_ln_eps);
        }
        if (step == 0 && li < 3) {
            fprintf(stderr, "math_ocr: dec L%d end x[:5]=[%.4f %.4f %.4f %.4f %.4f]\n", li, ds.x[0], ds.x[1], ds.x[2],
                    ds.x[3], ds.x[4]);
        }
    }

    layernorm_cpu(ctx, ds.x.data(), ds.x.data(), D, ctx->dec_final_ln_w, ctx->dec_final_ln_b, ctx->dec_ln_eps);
    if (step == 0) {
        fprintf(stderr, "math_ocr: dec final x[:5]=[%.4f %.4f %.4f %.4f %.4f]\n", ds.x[0], ds.x[1], ds.x[2], ds.x[3],
                ds.x[4]);
    }
    std::vector<float> logits(V, 0.0f);
    linear_cpu(ctx, ds.x.data(), logits.data(), D, V, ctx->lm_head_w, ctx->lm_head_b);
    return logits;
}

// ---------------------------------------------------------------------------
// Beam search decoder (scalar — reuses decoder_step_scalar per beam)
// ---------------------------------------------------------------------------

struct MathOcrBeam {
    std::vector<int> tokens;
    float score;
    int prev_token;
    bool finished;
    std::vector<std::vector<float>> kv_k;
    std::vector<std::vector<float>> kv_v;
};

static std::vector<int> run_decoder_beam_scalar(math_ocr_context * ctx, int beam_width) {
    const auto & hp = ctx->hparams;
    const int V = hp.vocab_size;
    const int n_dec = hp.dec_layers;
    const int max_steps = std::min(hp.max_seq_len, 200);

    ctx->ds.allocated = false;
    ensure_dec_scratch(ctx, hp.max_seq_len);

    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, 1);

    std::vector<MathOcrBeam> beams(1);
    beams[0].score = 0.0f;
    beams[0].prev_token = hp.decoder_start_token;
    beams[0].finished = false;
    beams[0].kv_k.resize(n_dec);
    beams[0].kv_v.resize(n_dec);

    std::vector<MathOcrBeam> completed;

    for (int step = 0; step < max_steps; step++) {
        struct Cand {
            int bi;
            int tok;
            float score;
        };
        std::vector<Cand> cands;

        for (int bi = 0; bi < (int)beams.size(); bi++) {
            if (beams[bi].finished) continue;
            auto logits = decoder_step_scalar(ctx, beams[bi].prev_token, step, beams[bi].kv_k, beams[bi].kv_v);
            float max_l = *std::max_element(logits.begin(), logits.end());
            float sum_e = 0.0f;
            for (int v = 0; v < V; v++) {
                logits[v] = expf(logits[v] - max_l);
                sum_e += logits[v];
            }
            float log_sum = logf(sum_e) + max_l;
            for (int v = 0; v < V; v++) {
                float log_p = logits[v] > 0 ? logf(logits[v]) + max_l - log_sum : -100.0f;
                cands.push_back({ bi, v, beams[bi].score + log_p });
            }
        }

        if (cands.empty()) break;

        int keep = std::min(beam_width, (int)cands.size());
        std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                          [](const Cand & a, const Cand & b) { return a.score > b.score; });

        std::vector<MathOcrBeam> new_beams;
        new_beams.reserve(keep);
        for (int i = 0; i < keep; i++) {
            const auto & c = cands[i];
            MathOcrBeam nb;
            nb.tokens = beams[c.bi].tokens;
            nb.kv_k = beams[c.bi].kv_k;
            nb.kv_v = beams[c.bi].kv_v;
            nb.score = c.score;
            if (c.tok == hp.eos_token || c.tok == hp.pad_token) {
                nb.finished = true;
                nb.prev_token = c.tok;
                float len = (float)nb.tokens.size();
                nb.score /= len > 0 ? len : 1.0f;
                completed.push_back(std::move(nb));
            } else {
                nb.tokens.push_back(c.tok);
                nb.prev_token = c.tok;
                nb.finished = false;
                new_beams.push_back(std::move(nb));
            }
        }

        beams = std::move(new_beams);
        if (beams.empty()) break;
    }

    for (auto & b : beams) {
        float len = (float)b.tokens.size();
        b.score /= len > 0 ? len : 1.0f;
        completed.push_back(std::move(b));
    }

    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, ctx->n_threads);

    if (completed.empty()) return {};
    auto best = std::max_element(completed.begin(), completed.end(),
                                 [](const MathOcrBeam & a, const MathOcrBeam & b) { return a.score < b.score; });
    return best->tokens;
}

// ---------------------------------------------------------------------------
// Graph-based decoder (one step at a time, with external KV cache)
// ---------------------------------------------------------------------------

// Build a ggml graph for one autoregressive decoder step.
// Inputs (named tensors, set externally):
//   "dec_tok_emb"   — [D, 1] token+pos embedding (pre-computed on CPU)
//   "self_k_in_L"   — [D, n_kv] self-attn K cache for layer L (0..n_dec-1)
//   "self_v_in_L"   — [D, n_kv] self-attn V cache for layer L
//   "cross_k_L"     — [D, n_enc] cross-attn K for layer L
//   "cross_v_L"     — [D, n_enc] cross-attn V for layer L
// Outputs:
//   "logits"        — [V, 1] logits for next token
//   "self_k_out_L"  — [D, 1] new self-attn K for layer L (to append to cache)
//   "self_v_out_L"  — [D, 1] new self-attn V for layer L

// Build a ggml graph for one autoregressive decoder step.
// Uses persistent device-side KV cache (ctx->dkv): new K/V are written
// into the cache via ggml_cpy at position n_kv, and full K/V history
// is read via ggml_view. Cross-attention K/V are also in the persistent
// cache — no per-step CPU→GPU upload.
static ggml_cgraph * build_decoder_step_graph(math_ocr_context * ctx, ggml_context * g, int n_kv, int n_enc,
                                              bool diff_layers = false) {
    const auto & hp = ctx->hparams;
    const int D = hp.dec_d_model;
    const int V = hp.vocab_size;
    const int n_dec = hp.dec_layers;
    auto & kv = ctx->dkv;

    ggml_cgraph * gf = ggml_new_graph_custom(g, n_dec * 100 + 512, false);

    ggml_tensor * cur = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, 1);
    ggml_set_name(cur, "dec_tok_emb");
    ggml_set_input(cur);

    for (int li = 0; li < n_dec; li++) {
        const auto & l = ctx->dec_layers[li];
        if (!l.self_q_w) continue;

        ggml_tensor * residual = cur;

        // ---- Self-attention ----
        ggml_tensor * q = g_linear(g, cur, l.self_q_w, l.self_q_b);
        ggml_tensor * k_new = g_linear(g, cur, l.self_k_w, l.self_k_b);
        ggml_tensor * v_new = g_linear(g, cur, l.self_v_w, l.self_v_b);

        // Write new K/V into persistent cache at position n_kv
        size_t k_layer_off = (size_t)li * kv.self_k->nb[2];
        ggml_tensor * k_dst =
            ggml_view_2d(g, kv.self_k, D, 1, kv.self_k->nb[1], k_layer_off + (size_t)n_kv * kv.self_k->nb[1]);
        ggml_tensor * v_dst = ggml_view_2d(g, kv.self_v, D, 1, kv.self_v->nb[1],
                                           (size_t)li * kv.self_v->nb[2] + (size_t)n_kv * kv.self_v->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(g, k_new, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(g, v_new, v_dst));

        // Read full KV history [0..n_kv+1)
        int Lk = n_kv + 1;
        ggml_tensor * k_full = ggml_view_2d(g, kv.self_k, D, Lk, kv.self_k->nb[1], k_layer_off);
        ggml_tensor * v_full = ggml_view_2d(g, kv.self_v, D, Lk, kv.self_v->nb[1], (size_t)li * kv.self_v->nb[2]);

        ggml_tensor * sa = g_mha_1q(g, q, k_full, v_full, hp.dec_heads, Lk);
        sa = g_linear(g, sa, l.self_out_w, l.self_out_b);

        cur = ggml_add(g, residual, sa);
        cur = g_ln(g, cur, l.self_ln_w, l.self_ln_b, ctx->dec_ln_eps);

        // ---- Cross-attention (from persistent device cache) ----
        if (l.cross_q_w) {
            residual = cur;
            ggml_tensor * cq = g_linear(g, cur, l.cross_q_w, l.cross_q_b);

            ggml_tensor * ck = ggml_view_2d(g, kv.cross_k, D, n_enc, kv.cross_k->nb[1], (size_t)li * kv.cross_k->nb[2]);
            ggml_tensor * cv = ggml_view_2d(g, kv.cross_v, D, n_enc, kv.cross_v->nb[1], (size_t)li * kv.cross_v->nb[2]);

            ggml_tensor * ca = g_mha_1q(g, cq, ck, cv, hp.dec_heads, n_enc);
            ca = g_linear(g, ca, l.cross_out_w, l.cross_out_b);

            cur = ggml_add(g, residual, ca);
            cur = g_ln(g, cur, l.cross_ln_w, l.cross_ln_b, ctx->dec_ln_eps);
        }

        // ---- FFN ----
        if (l.ff_up_w) {
            residual = cur;
            ggml_tensor * up = g_linear(g, cur, l.ff_up_w, l.ff_up_b);
            up = ctx->ffn_gelu ? ggml_gelu_erf(g, up) : ggml_relu(g, up);
            ggml_tensor * down = g_linear(g, up, l.ff_down_w, l.ff_down_b);

            cur = ggml_add(g, residual, down);
            cur = g_ln(g, cur, l.ff_ln_w, l.ff_ln_b, ctx->dec_ln_eps);
        }
        if (diff_layers) {
            char lname[32];
            snprintf(lname, sizeof(lname), "dec_l%d", li);
            ggml_set_name(cur, lname);
            ggml_set_output(cur);
        }
    }

    if (ctx->dec_final_ln_w) cur = g_ln(g, cur, ctx->dec_final_ln_w, ctx->dec_final_ln_b, ctx->dec_ln_eps);

    cur = g_linear(g, cur, ctx->lm_head_w, ctx->lm_head_b);
    ggml_set_name(cur, "logits");
    ggml_set_output(cur);

    ggml_build_forward_expand(gf, cur);
    if (core_env::on("MATH_OCR_NODES")) {
        static bool printed = false;
        if (!printed) {
            printed = true;
            fprintf(stderr, "[math_ocr] decode-step graph: n_nodes=%d (n_dec=%d, n_kv=%d, n_enc=%d)\n",
                    ggml_graph_n_nodes(gf), n_dec, n_kv, n_enc);
        }
    }
    return gf;
}

// Cosine similarity between two float vectors
static float cosine_sim(const float * a, const float * b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na < 1e-30 || nb < 1e-30) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

// Run the full decoder loop with persistent device-side KV cache.
// Eliminates per-step CPU→GPU cache re-uploads.
static std::vector<int> run_decoder_graph(math_ocr_context * ctx) {
    ctx->char_confidences.clear();
    if (ctx->diff_capture) {
        ctx->diff_step_logits.clear();
        ctx->diff_step_layers.clear();
        ctx->diff_tokens.clear();
    }
    const auto & hp = ctx->hparams;
    const int D = hp.dec_d_model;
    const int V = hp.vocab_size;
    const int n_dec = hp.dec_layers;
    const int n_enc = ctx->n_enc_tokens;

    int max_steps = std::min(hp.max_seq_len, 200);

    // Allocate persistent KV cache on device (or reset if already allocated)
    if (!alloc_dec_kv_cache(ctx, max_steps, n_enc)) {
        fprintf(stderr, "math_ocr: failed to allocate decoder KV cache\n");
        return {};
    }

    // Upload cross-attention K/V once (stays on device for all steps)
    for (int li = 0; li < n_dec; li++) {
        size_t off = (size_t)li * ctx->dkv.cross_k->nb[2];
        ggml_backend_tensor_set(ctx->dkv.cross_k, ctx->cross_k_cache[li].data(), off, n_enc * D * sizeof(float));
        ggml_backend_tensor_set(ctx->dkv.cross_v, ctx->cross_v_cache[li].data(), off, n_enc * D * sizeof(float));
    }

    // Pre-cache dequantized embeddings (once, not per step)
    std::vector<float> tok_emb_f32;
    std::vector<float> pos_emb_f32;
    if (ctx->tok_embed) tok_emb_f32 = to_f32(ctx->tok_embed);
    if (ctx->pos_embed_dec) pos_emb_f32 = to_f32(ctx->pos_embed_dec);

    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, 1);

    const size_t meta_sz = 16 * 1024 * 1024;
    std::vector<uint8_t> meta_buf(meta_sz);
    ggml_init_params ip = { meta_sz, meta_buf.data(), true };

    // MATH_OCR_DECODE_CACHE=1: reserve a dedicated gallocr once for the longest
    // decode graph (n_kv = max_steps) and run each step sched-free — the decode
    // graph is single-backend (weights + self/cross KV on ctx->backend) and its
    // node count is constant per step (only the self-attn KV read length grows
    // with n_kv), so every per-step alloc takes the no-realloc fast path and the
    // sched's split_graph is skipped. Output-identical. Same trick as got_ocr.
    static const bool use_cache = core_env::on("MATH_OCR_DECODE_CACHE") && !ctx->diff_capture;
    if (use_cache && !ctx->decode_galloc) {
        ctx->decode_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
        ggml_context * rg = ggml_init(ip);
        ggml_cgraph * rgf = build_decoder_step_graph(ctx, rg, max_steps - 1, n_enc);
        bool reserved = ggml_gallocr_reserve(ctx->decode_galloc, rgf);
        ggml_free(rg);
        if (!reserved) {
            fprintf(stderr, "math_ocr: decode gallocr reserve failed; using sched\n");
            ggml_gallocr_free(ctx->decode_galloc);
            ctx->decode_galloc = nullptr;
        } else {
            fprintf(stderr, "math_ocr: decode-step graph cache active (max_steps=%d)\n", max_steps);
        }
    }

    std::vector<int> tokens = { hp.decoder_start_token };

    for (int step = 0; step < max_steps; step++) {
        int tok = tokens.back();
        int n_kv = step;

        std::vector<float> emb(D, 0.0f);
        if (!tok_emb_f32.empty() && tok >= 0 && tok < V) {
            float sc = ctx->scale_embedding ? sqrtf((float)D) : 1.0f;
            for (int i = 0; i < D; i++) emb[i] = tok_emb_f32[tok * D + i] * sc;
        }
        if (!pos_emb_f32.empty()) {
            int pos = step + 2;
            if (pos < hp.max_seq_len)
                for (int i = 0; i < D && pos * D + i < (int)pos_emb_f32.size(); i++) emb[i] += pos_emb_f32[pos * D + i];
        }
        layernorm_cpu(ctx, emb.data(), emb.data(), D, ctx->dec_embed_ln_w, ctx->dec_embed_ln_b, ctx->dec_ln_eps);

        if (step == 0) {
            fprintf(stderr, "math_ocr: [graph] dec embed+pos+ln x[:5]=[%.4f %.4f %.4f %.4f %.4f]\n", emb[0], emb[1],
                    emb[2], emb[3], emb[4]);
        }

        ggml_context * g = ggml_init(ip);
        ggml_cgraph * gf = build_decoder_step_graph(ctx, g, n_kv, n_enc, ctx->diff_capture);

        if (ctx->decode_galloc) {
            if (!ggml_gallocr_alloc_graph(ctx->decode_galloc, gf)) {
                fprintf(stderr, "math_ocr: decoder gallocr alloc failed at step %d\n", step);
                ggml_free(g);
                break;
            }
        } else {
            ggml_backend_sched_reset(ctx->sched);
            if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
                fprintf(stderr, "math_ocr: decoder graph alloc failed at step %d\n", step);
                ggml_free(g);
                break;
            }
        }

        // Only input: token embedding (KV cache is persistent, handled by graph)
        ggml_tensor * t_emb = ggml_graph_get_tensor(gf, "dec_tok_emb");
        if (t_emb) ggml_backend_tensor_set(t_emb, emb.data(), 0, D * sizeof(float));

        if (ctx->decode_galloc) {
            ggml_backend_graph_compute(ctx->backend, gf);
        } else {
            ggml_backend_sched_graph_compute(ctx->sched, gf);
        }

        std::vector<float> logits(V);
        ggml_tensor * logits_t = ggml_graph_get_tensor(gf, "logits");
        if (logits_t) ggml_backend_tensor_get(logits_t, logits.data(), 0, V * sizeof(float));

        if (ctx->diff_capture) {
            ctx->diff_step_logits.push_back(logits);
            std::vector<std::vector<float>> layers((size_t)n_dec);
            for (int li = 0; li < n_dec; li++) {
                char lname[32];
                snprintf(lname, sizeof(lname), "dec_l%d", li);
                ggml_tensor * lt = ggml_graph_get_tensor(gf, lname);
                if (lt) {
                    layers[(size_t)li].resize((size_t)D);
                    ggml_backend_tensor_get(lt, layers[(size_t)li].data(), 0, (size_t)D * sizeof(float));
                }
            }
            ctx->diff_step_layers.push_back(std::move(layers));
        }

        ggml_free(g);

        // Greedy argmax with no-repeat-ngram blocking (prevents TOOO→TOO loops).
        // Ban any token that would complete an already-seen trigram.
        const int no_repeat_ngram = 3;
        int best = -1;
        {
            std::unordered_set<int> banned;
            const int k = no_repeat_ngram - 1;
            const int n = (int)tokens.size();
            if (no_repeat_ngram > 1 && n >= k && k > 0) {
                for (int i = 0; i + k < n; i++) {
                    bool match = true;
                    for (int j = 0; j < k; j++) {
                        if (tokens[i + j] != tokens[n - k + j]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) banned.insert(tokens[i + k]);
                }
            }
            float best_s = -INFINITY;
            for (int v = 0; v < V; v++) {
                if (!banned.empty() && banned.count(v)) continue;
                if (logits[v] > best_s) {
                    best_s = logits[v];
                    best = v;
                }
            }
            if (best < 0) best = 0; // fallback (all banned — shouldn't happen)
        }

        if (step < 5) {
            fprintf(stderr, "math_ocr: [graph] dec step %d: tok=%d logits[0..4]=[%.3f %.3f %.3f %.3f %.3f] best=%d\n",
                    step, tok, logits[0], logits[1], logits[2], logits[3], logits[4], best);
        }

        if (best == hp.eos_token || best == hp.pad_token) break;

        {
            float max_l = logits[0];
            for (int v = 1; v < V; v++)
                if (logits[v] > max_l) max_l = logits[v];
            float sum_e = 0;
            for (int v = 0; v < V; v++) sum_e += expf(logits[v] - max_l);
            ctx->char_confidences.push_back(expf(logits[best] - max_l) / sum_e);
        }

        tokens.push_back(best);
    }

    // Restore multi-threading for subsequent encoder runs
    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, ctx->n_threads);
    if (ctx->diff_capture) ctx->diff_tokens = tokens;

    return tokens;
}

// ---------------------------------------------------------------------------
// Init / Free / API
// ---------------------------------------------------------------------------

math_ocr_context * math_ocr_init(const char * model_path, int n_threads) {
    auto ctx = std::make_unique<math_ocr_context>();
    ctx->n_threads = n_threads > 0 ? n_threads : 1;

    gguf_context * gctx = core_gguf::open_metadata(model_path);
    if (!gctx) {
        fprintf(stderr, "math_ocr: can't open %s\n", model_path);
        return nullptr;
    }
    const std::string gguf_arch = core_gguf::kv_str(gctx, "general.architecture", "(none)");

    auto & hp = ctx->hparams;
    hp.enc_layers = core_gguf::kv_u32(gctx, "encoder.num_hidden_layers", 12);
    hp.enc_heads = core_gguf::kv_u32(gctx, "encoder.num_attention_heads", 6);
    hp.enc_hidden = core_gguf::kv_u32(gctx, "encoder.hidden_size", 384);
    hp.enc_intermediate = core_gguf::kv_u32(gctx, "encoder.intermediate_size", 1536);
    hp.image_size = core_gguf::kv_u32(gctx, "encoder.image_size", 384);
    hp.patch_size = core_gguf::kv_u32(gctx, "encoder.patch_size", 16);
    // Input preprocessing (data-driven; defaults reproduce the historical
    // pix2tex/TrOCR path: mean=std=0.5 with a plain squash-resize). TexTeller
    // needs its own grayscale normalization + trim/aspect/white-pad — carried
    // in the GGUF as encoder.image_mean/std/preprocess_pad. Env vars override
    // for A/B on a GGUF that predates these keys (see LEARNINGS).
    hp.image_mean = core_gguf::kv_f32(gctx, "encoder.image_mean", 0.5f);
    hp.image_std = core_gguf::kv_f32(gctx, "encoder.image_std", 0.5f);
    hp.preprocess_pad = core_gguf::kv_bool(gctx, "encoder.preprocess_pad", false) ? 1 : 0;
    if (const char * e = std::getenv("MATH_OCR_MEAN")) hp.image_mean = (float)atof(e);
    if (const char * e = std::getenv("MATH_OCR_STD")) hp.image_std = (float)atof(e);
    if (const char * e = std::getenv("MATH_OCR_PAD")) hp.preprocess_pad = atoi(e) ? 1 : 0;
    hp.dec_layers = core_gguf::kv_u32(gctx, "decoder.decoder_layers", 6);
    hp.dec_heads = core_gguf::kv_u32(gctx, "decoder.decoder_attention_heads", 8);
    hp.dec_d_model = core_gguf::kv_u32(gctx, "decoder.d_model", 256);
    hp.dec_ffn_dim = core_gguf::kv_u32(gctx, "decoder.decoder_ffn_dim", 1024);
    hp.vocab_size = core_gguf::kv_u32(gctx, "decoder.vocab_size", 1200);
    hp.max_seq_len = core_gguf::kv_u32(gctx, "decoder.max_position_embeddings", 512);
    hp.cross_attn_dim = core_gguf::kv_u32(gctx, "decoder.cross_attention_hidden_size", hp.enc_hidden);
    hp.bos_token = core_gguf::kv_u32(gctx, "decoder.bos_token_id", 0);
    hp.eos_token = core_gguf::kv_u32(gctx, "decoder.eos_token_id", 2);
    hp.pad_token = core_gguf::kv_u32(gctx, "decoder.pad_token_id", 1);
    hp.decoder_start_token = core_gguf::kv_u32(gctx, "decoder.decoder_start_token_id", 2);
    {
        int idx = gguf_find_key(gctx, "decoder.scale_embedding");
        ctx->scale_embedding = (idx < 0) ? true : gguf_get_val_bool(gctx, idx);
    }
    // Decoder FFN activation is model-dependent: pix2tex/TrOCR-small use ReLU,
    // TexTeller's TrOCR decoder uses GELU (config activation_function). Hardcoding
    // ReLU silently corrupted the TexTeller FFN → drifting/garbled LaTeX. Read it
    // from the GGUF (default ReLU); env override MATH_OCR_FFN_GELU for A/B.
    {
        std::string act = core_gguf::kv_str(gctx, "decoder.activation_function", "relu");
        ctx->ffn_gelu = (act.find("gelu") != std::string::npos);
        if (const char * e = std::getenv("MATH_OCR_FFN_GELU")) ctx->ffn_gelu = atoi(e) != 0;
    }
    ctx->enc_ln_eps = core_gguf::kv_f32(gctx, "encoder.layer_norm_eps", 1e-6f);
    ctx->dec_ln_eps = core_gguf::kv_f32(gctx, "decoder.layer_norm_eps", 1e-6f);
    {
        const bool gguf_bpe = core_gguf::kv_bool(gctx, "trocr.byte_level_bpe", false) ||
                              core_gguf::kv_str(gctx, "tokenizer.ggml.model", "") == "gpt2";
        ctx->byte_level_bpe = gguf_bpe && !core_env::explicitly_off("CRISPEMBED_TROCR_BYTE_LEVEL_BPE");
    }
    ctx->rgb_input =
        core_gguf::kv_bool(gctx, "encoder.rgb_input", false) && !core_env::explicitly_off("CRISPEMBED_TROCR_RGB");
    ctx->image_resample = (int)core_gguf::kv_u32(gctx, "encoder.resample", 3);
    ctx->vocab = core_gguf::kv_str_array(gctx, "tokenizer.tokens");
    if (ctx->vocab.empty()) ctx->vocab = core_gguf::kv_str_array(gctx, "tokenizer.ggml.tokens");
    core_gguf::free_metadata(gctx);

    fprintf(stderr, "math_ocr: enc=%dL/%dH/%d dec=%dL/%dH/%d vocab=%d(%zu) bpe=%d rgb=%d\n", hp.enc_layers,
            hp.enc_heads, hp.enc_hidden, hp.dec_layers, hp.dec_heads, hp.dec_d_model, hp.vocab_size, ctx->vocab.size(),
            (int)ctx->byte_level_bpe, (int)ctx->rgb_input);

    // Init backend — prefer GPU when available
    fprintf(stderr, "math_ocr: init backend...\n");
    bool force_cpu = (getenv("MATH_OCR_FORCE_CPU") && atoi(getenv("MATH_OCR_FORCE_CPU")));
    ctx->backend = force_cpu ? ggml_backend_cpu_init() : crispasr_init_gpu_backend();
    if (!ctx->backend) ctx->backend = ggml_backend_cpu_init();
    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, ctx->n_threads);
    ctx->backend_cpu = ggml_backend_is_cpu(ctx->backend) ? nullptr : ggml_backend_cpu_init();
    if (ctx->backend_cpu) ggml_backend_cpu_set_n_threads(ctx->backend_cpu, ctx->n_threads);
    fprintf(stderr, "math_ocr: loading weights...\n");
    if (!core_gguf::load_weights(model_path, ctx->backend, "math_ocr", ctx->wl)) {
        ggml_backend_free(ctx->backend);
        return nullptr;
    }
    fprintf(stderr, "math_ocr: weights loaded (%zu tensors)\n", ctx->wl.tensors.size());

    // Decoder-on-CPU split (opt-in, requires a GPU primary backend).
    bool dec_cpu = (getenv("MATH_OCR_DEC_CPU") && atoi(getenv("MATH_OCR_DEC_CPU")));
    if (dec_cpu && ctx->backend_cpu) {
        if (core_gguf::load_weights(model_path, ctx->backend_cpu, "math_ocr(dec-cpu)", ctx->wl_dec)) {
            ctx->dec_on_cpu = true;
            fprintf(stderr, "math_ocr: decoder weights duplicated on CPU (decode runs on CPU)\n");
        } else {
            fprintf(stderr, "math_ocr: dec-cpu load failed — decoder stays on the primary backend\n");
        }
    }

    // Create scheduler — GPU + CPU fallback
    fprintf(stderr, "math_ocr: creating scheduler...\n");
    std::vector<ggml_backend_t> backends;
    backends.push_back(ctx->backend);
    if (ctx->backend_cpu) backends.push_back(ctx->backend_cpu);
    ctx->sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 8192, false, false);
    fprintf(stderr, "math_ocr: scheduler created\n");

    map_tensors(ctx.get());
    fprintf(stderr, "math_ocr: tensors mapped\n");

    int me = 0, md = 0;
    for (int i = 0; i < hp.enc_layers; i++)
        if (ctx->enc_layers[i].q_w) me++;
    for (int i = 0; i < hp.dec_layers; i++)
        if (ctx->dec_layers[i].self_q_w) md++;
    fprintf(stderr, "math_ocr: mapped %d/%d enc, %d/%d dec\n", me, hp.enc_layers, md, hp.dec_layers);

    // Every hparam above has a default, so a foreign GGUF (e.g. a Tesseract
    // LSTM handed to the flat pipeline's rec slot) "loads" as a vocab-1200
    // math model with every tensor pointer null and segfaults on the first
    // crop. Fail loudly here instead.
    if (me == 0 || md == 0 || !ctx->patch_proj_w || !ctx->tok_embed) {
        fprintf(stderr,
                "math_ocr: %s is not a TrOCR-style encoder/decoder GGUF "
                "(general.architecture=%s, %d/%d enc + %d/%d dec layers mapped) — "
                "refusing to run with missing tensors. Pass this model to the "
                "engine that matches its architecture instead.\n",
                model_path, gguf_arch.c_str(), me, hp.enc_layers, md, hp.dec_layers);
        math_ocr_free(ctx.release());
        return nullptr;
    }

    ctx->bench = core_env::on("CRISPEMBED_MATH_OCR_BENCH");
    ctx->diff_capture = core_env::value("MATH_OCR_DIFF_REF") != nullptr;

    fprintf(stderr, "math_ocr: init complete, returning context\n");
    return ctx.release();
}

void math_ocr_free(math_ocr_context * ctx) {
    if (!ctx) return;
    free_dec_kv_cache(ctx);
    if (ctx->enc_graph_g) ggml_free(ctx->enc_graph_g);
    if (ctx->enc_batch_g) ggml_free(ctx->enc_batch_g);
    if (ctx->decode_galloc) ggml_gallocr_free(ctx->decode_galloc);
    if (ctx->sched) ggml_backend_sched_free(ctx->sched);
    if (ctx->backend_cpu) ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend) ggml_backend_free(ctx->backend);
    core_gguf::free_weights(ctx->wl);
    if (ctx->dec_on_cpu) core_gguf::free_weights(ctx->wl_dec);
    delete ctx;
}

const math_ocr_hparams * math_ocr_get_hparams(const math_ocr_context * ctx) {
    return ctx ? &ctx->hparams : nullptr;
}

// Bilinear-sample the [0,1] grayscale source (sw×sh) into a dw×dh block.
static float bilerp_gray(const float * g, int sw, int sh, float fx, float fy) {
    int x0 = (int)fx, x1 = std::min(x0 + 1, sw - 1);
    int y0 = (int)fy, y1 = std::min(y0 + 1, sh - 1);
    float wx = fx - x0, wy = fy - y0;
    return (1 - wy) * ((1 - wx) * g[y0 * sw + x0] + wx * g[y0 * sw + x1]) +
           wy * ((1 - wx) * g[y1 * sw + x0] + wx * g[y1 * sw + x1]);
}

// Prepare the encoder input buffer `rgb` (n_channels × S × S, normalized,
// grayscale replicated across channels) from a [0,1] grayscale image.
//
//   preprocess_pad==0 (pix2tex/TrOCR): squash-resize width×height → S×S.
//   preprocess_pad==1 (TexTeller): trim the uniform background border, resize
//     preserving aspect (short edge → S-1, long edge capped at S), then place
//     top-left and white-pad the right/bottom to S×S. Matches TexTeller's
//     torchvision transform (trim_white_border → Resize(S-1,max_size=S) →
//     Normalize(mean,std) → pad). Pad value is 0 in normalized space == the
//     mean grey (≈ white), exactly as v2.functional.pad(fill=0) after Normalize.
static bool trocr_pillow(const math_ocr_hparams & hp) {
    return hp.vocab_size == 64044 && hp.image_size == 384 && !hp.preprocess_pad &&
           core_env::on("CRISPEMBED_TROCR_PILLOW");
}

static void preprocess_image(const math_ocr_hparams & hp, int n_channels, const float * gray, int width, int height,
                             std::vector<float> & rgb, const uint8_t * bytes = nullptr, int channels = 1,
                             int resample = 3) {
    const int S = hp.image_size;
    const float mean = hp.image_mean, std_ = hp.image_std;
    rgb.assign((size_t)n_channels * S * S, 0.0f);

    if (bytes || trocr_pillow(hp)) {
        std::vector<uint8_t> mono;
        if (!bytes) {
            mono.resize(size_t(width) * height);
            for (size_t i = 0; i < mono.size(); ++i)
                mono[i] = uint8_t(std::lround(255.0f * std::clamp(gray[i], 0.0f, 1.0f)));
            bytes = mono.data();
            channels = 1;
        }
        std::vector<float> resized(size_t(S) * S * channels);
        if (resample == 2)
            image_preproc::resize_bilinear_pil_u8_hwc(bytes, height, width, resized.data(), S, S, channels);
        else
            image_preproc::resize_bicubic_pil_u8_hwc(bytes, height, width, resized.data(), S, S, channels);
        for (int c = 0; c < n_channels; ++c)
            for (int i = 0; i < S * S; ++i)
                rgb[size_t(c) * S * S + i] = (resized[i * channels + std::min(c, channels - 1)] / 255.0f - mean) / std_;
        return;
    }

    if (!hp.preprocess_pad) {
        const float fsx = (float)width / S, fsy = (float)height / S;
        for (int y = 0; y < S; y++) {
            for (int x = 0; x < S; x++) {
                float v = bilerp_gray(gray, width, height, x * fsx, y * fsy);
                v = (v - mean) / std_;
                for (int c = 0; c < n_channels; c++) rgb[(size_t)c * S * S + y * S + x] = v;
            }
        }
        return;
    }

    // --- TexTeller path ---
    // 1) trim uniform background border (bg = modal corner value; thresh 15/255).
    auto q8 = [](float v) { return (int)std::lround(v * 255.0f); };
    int c00 = q8(gray[0]), c01 = q8(gray[width - 1]), c10 = q8(gray[(height - 1) * width]),
        c11 = q8(gray[(height - 1) * width + (width - 1)]);
    int corners[4] = { c00, c01, c10, c11 }, bg = c00, best = 0;
    for (int i = 0; i < 4; i++) {
        int cnt = 0;
        for (int j = 0; j < 4; j++)
            if (corners[j] == corners[i]) cnt++;
        if (cnt > best) {
            best = cnt;
            bg = corners[i];
        }
    }
    int minx = width, miny = height, maxx = -1, maxy = -1;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if (std::abs(q8(gray[y * width + x]) - bg) > 15) {
                minx = std::min(minx, x);
                maxx = std::max(maxx, x);
                miny = std::min(miny, y);
                maxy = std::max(maxy, y);
            }
    if (maxx < minx) { // fully uniform image → keep as-is
        minx = 0;
        miny = 0;
        maxx = width - 1;
        maxy = height - 1;
    }
    const int tw = maxx - minx + 1, th = maxy - miny + 1;

    // 2) aspect-preserving scale: short edge → S-1, but cap long edge at S.
    float scale = (float)(S - 1) / std::min(tw, th);
    if (std::max(tw, th) * scale > (float)S) scale = (float)S / std::max(tw, th);
    int dw = std::max(1, std::min(S, (int)std::lround(tw * scale)));
    int dh = std::max(1, std::min(S, (int)std::lround(th * scale)));

    // 3) bilinear-resize the trimmed region into the top-left of the S×S buffer.
    const float fsx = (float)tw / dw, fsy = (float)th / dh;
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float sx = std::min((float)tw - 1, x * fsx), sy = std::min((float)th - 1, y * fsy);
            int x0 = minx + (int)sx, x1 = std::min(x0 + 1, maxx);
            int y0 = miny + (int)sy, y1 = std::min(y0 + 1, maxy);
            float wx = sx - (int)sx, wy = sy - (int)sy;
            float v = (1 - wy) * ((1 - wx) * gray[y0 * width + x0] + wx * gray[y0 * width + x1]) +
                      wy * ((1 - wx) * gray[y1 * width + x0] + wx * gray[y1 * width + x1]);
            v = (v - mean) / std_;
            for (int c = 0; c < n_channels; c++) rgb[(size_t)c * S * S + y * S + x] = v;
        }
    }
    // right/bottom padding stays 0.0f (== mean grey after Normalize).
}

// Exact inverse of OpenAI GPT-2 / HuggingFace RoBERTa `bytes_to_unicode()`.
// Maps Unicode codepoints U+0000..U+0143 back to their original raw bytes
// (0..255), or -1 if outside the GPT-2 byte-level alphabet.
static const int16_t * gpt2_unicode_to_byte() {
    static int16_t table[324];
    static bool initialized = false;
    if (!initialized) {
        for (int i = 0; i < 324; i++) table[i] = -1;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            const int cp = direct ? b : (256 + n++);
            table[cp] = (int16_t)b;
        }
        initialized = true;
    }
    return table;
}

// Replace invalid UTF-8 sequences with U+FFFD (Python bytes.decode(
// "utf-8", errors="replace") maximal-subpart rule), so a rare byte-level BPE
// token sequence that splits a multi-byte glyph still yields valid UTF-8 as
// HuggingFace tokenizer.decode does.
static void sanitize_utf8(std::string & s) {
    std::string out;
    out.reserve(s.size());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            out += s[i++];
            continue;
        }
        int need = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF)
            need = 1;
        else if (c == 0xE0) {
            need = 2;
            lo = 0xA0;
        } else if (c >= 0xE1 && c <= 0xEC)
            need = 2;
        else if (c == 0xED) {
            need = 2;
            hi = 0x9F;
        } else if (c >= 0xEE && c <= 0xEF)
            need = 2;
        else if (c == 0xF0) {
            need = 3;
            lo = 0x90;
        } else if (c >= 0xF1 && c <= 0xF3)
            need = 3;
        else if (c == 0xF4) {
            need = 3;
            hi = 0x8F;
        } else {
            out += "\xEF\xBF\xBD";
            i++;
            continue;
        }
        int got = 0;
        bool ok = true;
        for (int k = 0; k < need; k++) {
            if (i + 1 + (size_t)k >= n) {
                ok = false;
                break;
            }
            const unsigned char cc = (unsigned char)s[i + 1 + (size_t)k];
            const unsigned char cl = (k == 0) ? lo : 0x80;
            const unsigned char ch = (k == 0) ? hi : 0xBF;
            if (cc < cl || cc > ch) {
                ok = false;
                break;
            }
            got++;
        }
        if (ok) {
            out.append(s, i, (size_t)need + 1);
            i += (size_t)need + 1;
        } else {
            out += "\xEF\xBF\xBD";
            i += 1 + (size_t)got;
        }
    }
    s.swap(out);
}

static void detokenize_tokens(const math_ocr_context * ctx, const std::vector<int> & tokens, size_t start_idx,
                              std::string & out) {
    out.clear();
    const auto & hp = ctx->hparams;
    if (ctx->byte_level_bpe) {
        const int16_t * inv = gpt2_unicode_to_byte();
        for (size_t i = start_idx; i < tokens.size(); i++) {
            const int tok = tokens[i];
            if (tok < 0 || tok >= (int)ctx->vocab.size()) continue;
            if (tok == hp.bos_token || tok == hp.eos_token || tok == hp.pad_token) continue;
            const auto & piece = ctx->vocab[tok];
            for (size_t j = 0; j < piece.size();) {
                const uint8_t c0 = (uint8_t)piece[j];
                uint32_t cp = 0;
                size_t len = 1;
                if (c0 < 0x80) {
                    cp = c0;
                    len = 1;
                } else if ((c0 & 0xE0) == 0xC0 && j + 1 < piece.size()) {
                    cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)((uint8_t)piece[j + 1] & 0x3F);
                    len = 2;
                } else if ((c0 & 0xF0) == 0xE0 && j + 2 < piece.size()) {
                    cp = ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)((uint8_t)piece[j + 1] & 0x3F) << 6) |
                         (uint32_t)((uint8_t)piece[j + 2] & 0x3F);
                    len = 3;
                } else if ((c0 & 0xF8) == 0xF0 && j + 3 < piece.size()) {
                    cp = ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)((uint8_t)piece[j + 1] & 0x3F) << 12) |
                         ((uint32_t)((uint8_t)piece[j + 2] & 0x3F) << 6) | (uint32_t)((uint8_t)piece[j + 3] & 0x3F);
                    len = 4;
                } else {
                    out += (char)c0;
                    j += 1;
                    continue;
                }
                if (cp < 324 && inv[cp] >= 0) {
                    out += (char)(uint8_t)inv[cp];
                } else {
                    out.append(piece, j, len);
                }
                j += len;
            }
        }
    } else {
        for (size_t i = start_idx; i < tokens.size(); i++) {
            const int tok = tokens[i];
            if (tok >= 0 && tok < (int)ctx->vocab.size()) {
                const auto & piece = ctx->vocab[tok];
                // Replace word-boundary markers with space:
                //   SentencePiece ▁ (U+2581) = 3 bytes: 0xE2 0x96 0x81
                //   GPT-2 BPE Ġ (U+0120) = 2 bytes: 0xC4 0xA0
                for (size_t j = 0; j < piece.size();) {
                    if (j + 2 < piece.size() && (uint8_t)piece[j] == 0xE2 && (uint8_t)piece[j + 1] == 0x96 &&
                        (uint8_t)piece[j + 2] == 0x81) {
                        out += ' ';
                        j += 3;
                    } else if (j + 1 < piece.size() && (uint8_t)piece[j] == 0xC4 && (uint8_t)piece[j + 1] == 0xA0) {
                        out += ' ';
                        j += 2;
                    } else {
                        out += piece[j];
                        j++;
                    }
                }
            }
        }
    }
    // Trim leading/trailing ASCII spaces
    if (ctx->byte_level_bpe) sanitize_utf8(out);
    while (!out.empty() && out.front() == ' ') out.erase(out.begin());
    while (!out.empty() && out.back() == ' ') out.pop_back();
}

static const char * recognize_image(math_ocr_context * ctx, const float * pixels, int width, int height, int * out_len,
                                    const uint8_t * bytes, int channels) {
    if (!ctx || (!pixels && !bytes) || width <= 0 || height <= 0) return nullptr;
    const int S = ctx->hparams.image_size;

    const bool bench = ctx->bench;
    auto t_total = std::chrono::steady_clock::now();

    // Derive channel count from patch embedding weight
    const int n_channels = ctx->patch_proj_w ? (int)(ggml_nelements(ctx->patch_proj_w) / ctx->hparams.enc_hidden) /
                                                   (ctx->hparams.patch_size * ctx->hparams.patch_size)
                                             : 3;
    fprintf(stderr, "math_ocr: image_size S=%d, channels=%d, mean=%.4f std=%.4f pad=%d\n", S, n_channels,
            ctx->hparams.image_mean, ctx->hparams.image_std, ctx->hparams.preprocess_pad);
    // Resize + expand gray→CHW + normalize (data-driven mean/std + preprocess mode)
    auto tb0 = std::chrono::steady_clock::now();
    std::vector<float> rgb;
    // DEBUG: inject a raw normalized pixel_values buffer (S*S f32, replicated to
    // n_channels) to isolate the graph from native preprocessing (see LEARNINGS).
    if (const char * pv = std::getenv("MATH_OCR_PV_BIN")) {
        FILE * fp = fopen(pv, "rb");
        std::vector<float> plane((size_t)S * S);
        if (fp && fread(plane.data(), sizeof(float), plane.size(), fp) == plane.size()) {
            rgb.assign((size_t)n_channels * S * S, 0.0f);
            for (int c = 0; c < n_channels; c++)
                for (int i = 0; i < S * S; i++) rgb[(size_t)c * S * S + i] = plane[i];
            fprintf(stderr, "math_ocr: injected pixel_values from %s\n", pv);
        }
        if (fp) fclose(fp);
        if (rgb.empty()) return nullptr;
    } else {
        preprocess_image(ctx->hparams, n_channels, pixels, width, height, rgb, bytes, channels, ctx->image_resample);
    }
    if (bench)
        fprintf(stderr, "[math_ocr-bench] preprocess: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count());
    if (ctx->diff_capture) ctx->diff_input = rgb;

    // Encoder (ggml graph — fast)
    fprintf(stderr, "math_ocr: about to run encoder S=%d\n", S);
    tb0 = std::chrono::steady_clock::now();
    run_encoder(ctx, rgb.data(), S, S);
    if (bench)
        fprintf(stderr, "[math_ocr-bench] encoder: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count());
    fprintf(stderr, "math_ocr: encoder done, n_enc=%d\n", ctx->n_enc_tokens);

    // Precompute cross-attention K/V via ggml graph (SIMD, fast)
    precompute_cross_kv(ctx);
    fprintf(stderr, "math_ocr: cross K/V cached (%d enc tokens × %d layers)\n", ctx->n_enc_tokens,
            ctx->hparams.dec_layers);

    // Decoder (ggml graph — SIMD-accelerated, with scalar fallback)
    fprintf(stderr, "math_ocr: starting decoder (vocab=%d, start_tok=%d) [graph mode]\n", ctx->hparams.vocab_size,
            ctx->hparams.decoder_start_token);
    const auto & hp = ctx->hparams;

    auto dec_t0 = std::chrono::steady_clock::now();
    std::vector<int> tokens = run_decoder_graph(ctx);
    auto dec_t1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(dec_t1 - dec_t0).count();
    fprintf(stderr, "math_ocr: decoder done in %.1f ms (%zu tokens)\n", dec_ms, tokens.size());
    if (bench) fprintf(stderr, "[math_ocr-bench] decoder: %.1f ms\n", dec_ms);

    detokenize_tokens(ctx, tokens, 1, ctx->result_buf);

    if (bench)
        fprintf(stderr, "[math_ocr-bench] total: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total).count());

    if (out_len) *out_len = (int)ctx->result_buf.size();
    return ctx->result_buf.c_str();
}

const char * math_ocr_recognize(math_ocr_context * ctx, const float * pixels, int width, int height, int * out_len) {
    return recognize_image(ctx, pixels, width, height, out_len, nullptr, 1);
}

const float * math_ocr_get_encoder_output(const math_ocr_context * ctx, int * out_n, int * out_h) {
    if (!ctx || ctx->enc_out.empty()) return nullptr;
    if (out_n) *out_n = ctx->n_enc_tokens;
    if (out_h) *out_h = ctx->hparams.enc_hidden;
    return ctx->enc_out.data();
}

const char * math_ocr_recognize_file(math_ocr_context * ctx, const char * path, int * out_len) {
    if (!ctx || !path) return nullptr;
    int w, h, c;
    unsigned char * img = stbi_load(path, &w, &h, &c, 3);
    if (!img) {
        fprintf(stderr, "math_ocr: cannot load image: %s\n", path);
        return nullptr;
    }
    const char * result = math_ocr_recognize_raw(ctx, img, w, h, 3, out_len);
    stbi_image_free(img);
    return result;
}

const char * math_ocr_recognize_raw(math_ocr_context * ctx, const uint8_t * bytes, int w, int h, int ch,
                                    int * out_len) {
    if (!ctx || !bytes || w <= 0 || h <= 0 || (ch != 1 && ch != 3 && ch != 4)) return nullptr;
    if (trocr_pillow(ctx->hparams) || ctx->rgb_input) return recognize_image(ctx, nullptr, w, h, out_len, bytes, ch);
    std::vector<float> gray(size_t(w) * h);
    for (size_t i = 0; i < gray.size(); i++) {
        if (ch == 1)
            gray[i] = bytes[i] / 255.0f;
        else {
            size_t b = i * ch;
            gray[i] = (0.299f * bytes[b] + 0.587f * bytes[b + 1] + 0.114f * bytes[b + 2]) / 255.0f;
        }
    }
    return math_ocr_recognize(ctx, gray.data(), w, h, out_len);
}

const char * math_ocr_recognize_beam(math_ocr_context * ctx, const float * pixels, int width, int height,
                                     int beam_width, int * out_len) {
    if (!ctx || !pixels) return nullptr;
    if (beam_width <= 1) return math_ocr_recognize(ctx, pixels, width, height, out_len);

    const int S = ctx->hparams.image_size;

    // Preprocess: resize + gray→CHW + normalize (data-driven mean/std + mode)
    const int n_channels = ctx->patch_proj_w ? (int)(ggml_nelements(ctx->patch_proj_w) / ctx->hparams.enc_hidden) /
                                                   (ctx->hparams.patch_size * ctx->hparams.patch_size)
                                             : 3;
    std::vector<float> rgb;
    preprocess_image(ctx->hparams, n_channels, pixels, width, height, rgb);

    run_encoder(ctx, rgb.data(), S, S);

    // Precompute cross-attention K/V
    precompute_cross_kv(ctx);

    std::vector<int> tokens = run_decoder_beam_scalar(ctx, beam_width);

    detokenize_tokens(ctx, tokens, 1, ctx->result_buf);

    if (out_len) *out_len = (int)ctx->result_buf.size();
    return ctx->result_buf.c_str();
}

const char * math_ocr_recognize_raw_beam(math_ocr_context * ctx, const uint8_t * bytes, int w, int h, int ch,
                                         int beam_width, int * out_len) {
    if (!ctx || !bytes) return nullptr;
    std::vector<float> gray(w * h);
    for (int i = 0; i < w * h; i++) {
        if (ch == 1)
            gray[i] = bytes[i] / 255.0f;
        else {
            int b = i * ch;
            gray[i] = (0.299f * bytes[b] + 0.587f * bytes[b + 1] + 0.114f * bytes[b + 2]) / 255.0f;
        }
    }
    return math_ocr_recognize_beam(ctx, gray.data(), w, h, beam_width, out_len);
}

const float * math_ocr_confidences(const math_ocr_context * ctx, int * n_chars) {
    if (!ctx || ctx->char_confidences.empty()) {
        if (n_chars) *n_chars = 0;
        return nullptr;
    }
    if (n_chars) *n_chars = (int)ctx->char_confidences.size();
    return ctx->char_confidences.data();
}

float math_ocr_mean_confidence(const math_ocr_context * ctx) {
    if (!ctx || ctx->char_confidences.empty()) return 0.0f;
    double sum = 0;
    for (float c : ctx->char_confidences) sum += c;
    return (float)(sum / ctx->char_confidences.size());
}

// ---------------------------------------------------------------------------
// Batch encoder API
// ---------------------------------------------------------------------------

bool math_ocr_encode_batch_raw(math_ocr_context * ctx, const uint8_t * const * crops, const int * widths,
                               const int * heights, int n_crops) {
    if (!ctx || !crops || n_crops <= 0) return false;

    const int S = ctx->hparams.image_size;
    const int P = ctx->hparams.patch_size;
    const int H = ctx->hparams.enc_hidden;
    const int npw = S / P, nph = S / P;
    const int n_patches = npw * nph;
    // DeiT has CLS + distillation = +2; ViT (medieval TrOCR, TexTeller) has only CLS = +1
    const int n_special = (ctx->dist_token != nullptr) ? 2 : 1;
    const int T = n_patches + n_special;
    const int B = n_crops;
    const float mean = ctx->hparams.image_mean;
    const float std_ = ctx->hparams.image_std;

    // --- Step 1: preprocess all crops and compute patch embeddings ---
    // Stacked layout: embedded[b * T * H + t * H + h]  (batch-major)
    std::vector<float> embedded(B * T * H, 0.0f);

    auto cls_f32 = to_f32(ctx->cls_token);
    auto dist_f32 = to_f32(ctx->dist_token);
    auto pe_f32 = to_f32(ctx->pos_embed);
    auto W_buf = to_f32(ctx->patch_proj_w);
    auto B_buf = to_f32(ctx->patch_proj_b);

    std::vector<float> rgb(3 * S * S);
    std::vector<float> resized;
    for (int b = 0; b < B; b++) {
        const uint8_t * src = crops[b];
        int sw = widths[b], sh = heights[b];

        if (ctx->rgb_input) {
            resized.resize((size_t)S * S * 3);
            image_preproc::resize_bicubic_pil_u8_hwc(src, sh, sw, resized.data(), S, S, 3);
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < S * S; i++)
                    rgb[(size_t)c * S * S + i] = (resized[i * 3 + c] / 255.0f - mean) / std_;
        } else {
            // Bilinear resize + gray→3ch CHW + normalize
            float fsx = (float)sw / S, fsy = (float)sh / S;
            for (int y = 0; y < S; y++) {
                float fy = y * fsy;
                int y0 = (int)fy, y1 = std::min(y0 + 1, sh - 1);
                float wy = fy - y0;
                for (int x = 0; x < S; x++) {
                    float fx = x * fsx;
                    int x0 = (int)fx, x1 = std::min(x0 + 1, sw - 1);
                    float wx = fx - x0;
                    // Assume 3-channel RGB; convert to grayscale-replicated CHW
                    int p00 = (y0 * sw + x0) * 3, p01 = (y0 * sw + x1) * 3;
                    int p10 = (y1 * sw + x0) * 3, p11 = (y1 * sw + x1) * 3;
                    auto luma = [&](int p) {
                        return (0.299f * src[p] + 0.587f * src[p + 1] + 0.114f * src[p + 2]) / 255.0f;
                    };
                    float v = (1 - wy) * ((1 - wx) * luma(p00) + wx * luma(p01)) +
                              wy * ((1 - wx) * luma(p10) + wx * luma(p11));
                    v = (v - mean) / std_;
                    rgb[0 * S * S + y * S + x] = v;
                    rgb[1 * S * S + y * S + x] = v;
                    rgb[2 * S * S + y * S + x] = v;
                }
            }
        }

        float * emb = embedded.data() + b * T * H;

        // CLS + optional dist token
        if (!cls_f32.empty())
            for (int h = 0; h < H && h < (int)cls_f32.size(); h++) emb[0 * H + h] = cls_f32[h];
        if (!dist_f32.empty())
            for (int h = 0; h < H && h < (int)dist_f32.size(); h++) emb[1 * H + h] = dist_f32[h];

        // Patch embeddings
        if (ctx->patch_proj_w) {
            const int patch_dim = 3 * P * P;
            const float * W = W_buf.data();
            const float * Bv = B_buf.empty() ? nullptr : B_buf.data();
            for (int py = 0; py < nph; py++) {
                for (int px = 0; px < npw; px++) {
                    int t = py * npw + px + n_special;
                    for (int h = 0; h < H; h++) {
                        float sum = Bv ? Bv[h] : 0.0f;
                        for (int c = 0; c < 3; c++)
                            for (int dy = 0; dy < P; dy++)
                                for (int dx = 0; dx < P; dx++) {
                                    int sy = py * P + dy, sx = px * P + dx;
                                    float v = rgb[(c * S + sy) * S + sx];
                                    sum += v * W[h * patch_dim + c * P * P + dy * P + dx];
                                }
                        emb[t * H + h] = sum;
                    }
                }
            }
        }

        // Add positional embeddings
        if (!pe_f32.empty()) {
            int n = std::min(T * H, (int)pe_f32.size());
            for (int i = 0; i < n; i++) emb[i] += pe_f32[i];
        }
    }

    // --- Step 2: build/reuse batched encoder graph ---
    if (true) { // always rebuild — see single-image encoder comment

        if (ctx->enc_batch_g) {
            ggml_free(ctx->enc_batch_g);
            ctx->enc_batch_g = nullptr;
        }
        ctx->enc_batch = nullptr;

        size_t meta_size = (size_t)(ctx->hparams.enc_layers * 80 + 512) * ggml_tensor_overhead() +
                           ggml_graph_overhead_custom(ctx->hparams.enc_layers * 80 + 512, false) + 4 * 1024 * 1024;
        ctx->enc_batch_meta.resize(meta_size);
        ggml_init_params ip = { meta_size, ctx->enc_batch_meta.data(), true };
        ggml_context * g = ggml_init(ip);
        ctx->enc_batch = build_encoder_graph_batch(ctx, g, T, B);
        ctx->enc_batch_g = g;
        ctx->enc_batch_T = T;
        ctx->enc_batch_B = B;
    }

    // --- Step 3: run the batch encoder graph ---
    // Input tensor layout for ggml: [H, T, B] — innermost dim H, then T, outermost B.
    // Our `embedded` is [B, T, H] (B-major) — need to transpose to [H, T, B].
    std::vector<float> inp_ggml(H * T * B);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) inp_ggml[h + t * H + b * T * H] = embedded[b * T * H + t * H + h];

    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, ctx->enc_batch)) {
        fprintf(stderr, "math_ocr: batch encoder alloc failed\n");
        return false;
    }

    ggml_tensor * inp_t = ggml_graph_get_tensor(ctx->enc_batch, "enc_batch_input");
    if (inp_t) ggml_backend_tensor_set(inp_t, inp_ggml.data(), 0, H * T * B * sizeof(float));

    ggml_backend_sched_graph_compute(ctx->sched, ctx->enc_batch);

    // --- Step 4: extract per-crop encoder outputs ---
    ggml_tensor * out_t = ggml_graph_get_tensor(ctx->enc_batch, "enc_batch_output");
    if (!out_t) {
        fprintf(stderr, "math_ocr: batch encoder output tensor missing\n");
        return false;
    }

    // Output shape: [H, T, B] (ggml layout) → read and split
    std::vector<float> out_ggml(H * T * B);
    ggml_backend_tensor_get(out_t, out_ggml.data(), 0, H * T * B * sizeof(float));

    ctx->batch_enc_outs.resize(B);
    for (int b = 0; b < B; b++) {
        ctx->batch_enc_outs[b].resize(T * H);
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) ctx->batch_enc_outs[b][t * H + h] = out_ggml[h + t * H + b * T * H];
    }

    if (ctx->bench) fprintf(stderr, "[math_ocr-bench] batch encode: B=%d T=%d H=%d\n", B, T, H);

    return true;
}

const char * math_ocr_decode_batch_crop(math_ocr_context * ctx, int crop_idx, int * out_len) {
    if (!ctx || crop_idx < 0 || crop_idx >= (int)ctx->batch_enc_outs.size()) {
        if (out_len) *out_len = 0;
        return nullptr;
    }

    // Restore encoder output for this crop
    ctx->enc_out = ctx->batch_enc_outs[crop_idx];
    ctx->n_enc_tokens = (int)(ctx->enc_out.size() / ctx->hparams.enc_hidden);

    // Precompute cross-attention K/V for this crop's encoder output
    precompute_cross_kv(ctx);

    // Run decoder
    std::vector<int> tokens = run_decoder_graph(ctx);

    detokenize_tokens(ctx, tokens, 1, ctx->result_buf);

    if (out_len) *out_len = (int)ctx->result_buf.size();
    return ctx->result_buf.c_str();
}


// ---------------------------------------------------------------------------
// Per-stage parity diff against a tools/dump_trocr_medieval_reference.py archive
// ---------------------------------------------------------------------------
extern "C" int math_ocr_diff(math_ocr_context * ctx, const char * ref_path) {
    if (!ctx || !ref_path) return 1;
    if (!ctx->diff_capture) {
        fprintf(stderr, "math_ocr_diff: MATH_OCR_DIFF_REF was not set when the context was loaded\n");
        return 1;
    }
    crispembed_diff::Ref ref;
    if (!ref.load(ref_path)) return 1;
    int failures = 0;
    auto check = [&](const std::string & name, const float * data, size_t n, int row_dim = -1) {
        if (!ref.has(name)) {
            fprintf(stderr, "trocr-diff: reference is missing '%s'\n", name.c_str());
            failures++;
            return;
        }
        if (!data || n == 0) {
            fprintf(stderr, "trocr-diff: native capture for '%s' is empty\n", name.c_str());
            failures++;
            return;
        }
        auto r = ref.compare(name, data, n, row_dim);
        const bool pass = r.is_pass(0.999f);
        printf("%-18s cos_min=%.7f cos_global=%.7f max_abs=%.3e rms=%.3e mine=%.4g ref=%.4g %s\n", name.c_str(),
               r.cos_min, r.cos_global, r.max_abs, r.rms, r.mine_norm, r.ref_norm, pass ? "PASS" : "FAIL");
        if (!pass) failures++;
    };

    const int nc = ctx->patch_proj_w ? (int)(ggml_nelements(ctx->patch_proj_w) / ctx->hparams.enc_hidden) /
                                           (ctx->hparams.patch_size * ctx->hparams.patch_size)
                                     : 3;
    const size_t input_n = (size_t)nc * ctx->hparams.image_size * ctx->hparams.image_size;
    check("input_image", ctx->diff_input.data(), std::min(input_n, ctx->diff_input.size()));
    check("enc_embed", ctx->diff_embed.data(), ctx->diff_embed.size());
    for (int il = 0; il < ctx->hparams.enc_layers; il++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "enc_layer_%d", il);
        check(nm, ctx->diff_enc_layers[(size_t)il].data(), ctx->diff_enc_layers[(size_t)il].size());
    }
    check("enc_output", ctx->enc_out.data(), ctx->enc_out.size());
    for (int li = 0; li < ctx->hparams.dec_layers; li++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "cross_k_%d", li);
        check(nm, ctx->diff_cross_k[(size_t)li].data(), ctx->diff_cross_k[(size_t)li].size());
        snprintf(nm, sizeof(nm), "cross_v_%d", li);
        check(nm, ctx->diff_cross_v[(size_t)li].data(), ctx->diff_cross_v[(size_t)li].size());
    }
    for (size_t s = 0; s < ctx->diff_step_logits.size(); s++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "step%zu_logits", s);
        check(nm, ctx->diff_step_logits[s].data(), ctx->diff_step_logits[s].size());
        if (s < ctx->diff_step_layers.size()) {
            for (int li = 0; li < ctx->hparams.dec_layers; li++) {
                snprintf(nm, sizeof(nm), "step%zu_dec%d", s, li);
                const auto & lv = ctx->diff_step_layers[s][(size_t)li];
                check(nm, lv.data(), lv.size());
            }
        }
    }

    const std::string expected = ref.meta("trocr.decoded");
    if (!expected.empty()) {
        const bool match = expected == ctx->result_buf;
        printf("decoded_vs_ref     mine=%s ref=%s %s\n", ctx->result_buf.c_str(), expected.c_str(),
               match ? "PASS" : "FAIL");
        if (!match) failures++;
    }

    // Token sequence identity (start token + generated tokens before EOS/pad)
    const std::string ref_tok = ref.meta("trocr.tokens");
    if (!ref_tok.empty()) {
        std::vector<int> rt;
        const char * p = ref_tok.c_str();
        while (*p) {
            char * end = nullptr;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            rt.push_back((int)v);
            p = end;
            while (*p == ',' || *p == ' ') p++;
        }
        size_t mm = 0;
        const size_t nn = std::max(rt.size(), ctx->diff_tokens.size());
        for (size_t i = 0; i < nn; i++) {
            int a = i < ctx->diff_tokens.size() ? ctx->diff_tokens[i] : -999;
            int b = i < rt.size() ? rt[i] : -999;
            if (a != b) mm++;
        }
        printf("tokens_vs_ref      mismatches=%zu/%zu PASS=%d %s\n", mm, nn, mm == 0 ? 1 : 0,
               mm == 0 ? "PASS" : "FAIL");
        if (mm != 0) failures++;
    }

    // Raw logits argmax identity over all decode steps
    {
        size_t mismatches = 0, steps = 0;
        for (size_t s = 0; s < ctx->diff_step_logits.size(); s++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "step%zu_logits", s);
            auto rl = ref.get_f32(nm);
            if (!rl.first || rl.second == 0) continue;
            const int V = (int)std::min(rl.second, ctx->diff_step_logits[s].size());
            if (V <= 0) continue;
            const float * a = ctx->diff_step_logits[s].data();
            const float * b = rl.first;
            int am = 0, bm = 0;
            for (int k = 1; k < V; k++) {
                if (a[k] > a[am]) am = k;
                if (b[k] > b[bm]) bm = k;
            }
            if (am != bm) mismatches++;
            steps++;
        }
        printf("logits_argmax      mismatches=%zu/%zu %s\n", mismatches, steps, mismatches == 0 ? "PASS" : "FAIL");
        if (mismatches != 0) failures++;
    }
    return failures;
}
