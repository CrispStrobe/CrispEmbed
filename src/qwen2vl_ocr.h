// qwen2vl_ocr.h — Qwen2.5-VL OCR inference engine.
//
// Loads a Qwen2.5-VL GGUF (vision encoder + LLM decoder), processes an
// image + text prompt, and generates text output. Primary use case:
// German business document OCR via Keyven/german-ocr fine-tunes.
//
// Architecture:
//   Image → preprocess → ViT (32 layers, 1280d, RoPE, windowed attn)
//         → spatial merger (4:1 merge, 2048d)
//         → splice into text token sequence
//         → Qwen2.5 LLM decoder (36 layers, 2048d, GQA, mRoPE)
//         → autoregressive text generation
//
// The vision encoder reuses patterns from bidirlm_vision.cpp (same Qwen
// family), with key differences:
//   - RMSNorm instead of LayerNorm (no bias in norms)
//   - SwiGLU FFN (gate + up + down) instead of GELU (fc1 + fc2)
//   - Windowed attention (window_size=112) with full attn at specific layers
//   - No DeepStack
//
// Integration with crispembed_diff.h for per-layer parity validation.

#pragma once

#include "ggml-backend.h"
#include "core/qwen2vl_owned_result.h"
#include "ggml.h"

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

namespace image_preproc {
struct config;
struct result;
} // namespace image_preproc

namespace qwen2vl_ocr {

// ── Hyperparameters ──────────────────────────────────────────────────

struct vision_hparams {
    uint32_t depth = 32;
    uint32_t hidden_size = 1280;
    uint32_t intermediate_size = 3420;
    uint32_t num_heads = 16;
    uint32_t in_channels = 3;
    uint32_t spatial_patch_size = 14;
    uint32_t spatial_merge_size = 2;
    uint32_t temporal_patch_size = 2;
    uint32_t out_hidden_size = 2048;
    uint32_t window_size = 112;                                 // windowed attention
    std::vector<int> fullatt_block_indexes = { 7, 15, 23, 31 }; // full attention layers
    std::vector<int> deepstack_indexes;                         // Qwen3-VL: multi-layer feature concat
                                                                // (e.g. [5,11,17])

    // Image preprocessor
    float image_mean[3] = { 0.4815f, 0.4578f, 0.4082f };
    float image_std[3] = { 0.2686f, 0.2613f, 0.2758f };
    uint32_t min_pixels = 3136;
    uint32_t max_pixels = 12845056;

    // Vision variant detection (auto-detected from weights):
    //   false = Qwen2.5-VL (RMSNorm, fused QKV, SwiGLU FFN)
    //   true  = Qwen2-VL   (LayerNorm with bias, fused QKV, GELU fc1/fc2 FFN)
    bool is_qwen2_vl = false;

    // PaddleOCR-VL: learned position embeddings + post_layernorm
    bool has_position_embed = false;
    float layer_norm_eps = 1e-6f;
};

struct llm_hparams {
    uint32_t vocab_size = 151936;
    uint32_t hidden_size = 2048;
    uint32_t intermediate_size = 11008;
    uint32_t num_hidden_layers = 36;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 2;
    // Per-head dimension. 0 = derive at load time from the q_proj output width
    // (head_dim = q_w->ne[1] / num_attention_heads). ERNIE-4.5 (PaddleOCR-VL)
    // uses head_dim=128 while hidden_size/num_heads=64, so head_dim must NOT be
    // assumed equal to hidden_size / num_attention_heads.
    uint32_t head_dim = 0;
    uint32_t max_position_embeddings = 128000;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int rope_sections[4] = { 16, 24, 24, 0 }; // mRoPE sections
    bool mrope_interleaved = false;           // Qwen3-VL: interleaved mRoPE
    bool has_qk_norm = false;                 // Qwen3-VL: RMSNorm on Q/K per head
    bool tie_word_embeddings = true;

    // Special token IDs. image_token_id defaults to the Qwen2/2.5-VL
    // <|image_pad|> (151655) so the vision-text splice fires even when
    // qwen2vl.image_token_id is absent from the GGUF (e.g. llama.cpp-sourced
    // mmproj merges) — it MUST match the prompt builder's image_pad_id default,
    // else the prompt emits 151655 pads while the splice hunts for token 0 and
    // the image is silently dropped.
    uint32_t image_token_id = 151655;
    uint32_t video_token_id = 0;
    uint32_t vision_start_token_id = 0;
    uint32_t vision_end_token_id = 0;
};

// ── Weight structures ────────────────────────────────────────────────

struct vision_block {
    // Norms: RMSNorm (Qwen2.5-VL, no bias) or LayerNorm (Qwen2-VL, with bias)
    ggml_tensor *norm1_w = nullptr, *norm1_b = nullptr;
    ggml_tensor *norm2_w = nullptr, *norm2_b = nullptr;
    // Attention: fused QKV (CrispEmbed) or separate Q/K/V (llama.cpp mmproj)
    ggml_tensor *qkv_w = nullptr, *qkv_b = nullptr; // fused
    ggml_tensor *q_w = nullptr, *q_b = nullptr;     // separate (mmproj)
    ggml_tensor *k_w = nullptr, *k_b = nullptr;
    ggml_tensor *v_w = nullptr, *v_b = nullptr;
    ggml_tensor *proj_w = nullptr, *proj_b = nullptr;
    // FFN: SwiGLU (Qwen2.5-VL: gate+up+down) or GELU (Qwen2-VL: fc1+fc2)
    // SwiGLU fields:
    ggml_tensor *ffn_gate_w = nullptr, *ffn_gate_b = nullptr;
    ggml_tensor *ffn_up_w = nullptr, *ffn_up_b = nullptr;
    ggml_tensor *ffn_down_w = nullptr, *ffn_down_b = nullptr;
    // GELU fc1/fc2 fields (Qwen2-VL):
    ggml_tensor *ffn_fc1_w = nullptr, *ffn_fc1_b = nullptr;
    ggml_tensor *ffn_fc2_w = nullptr, *ffn_fc2_b = nullptr;
};

struct vision_merger {
    ggml_tensor *norm_w = nullptr, *norm_b = nullptr; // LayerNorm
    ggml_tensor *fc1_w = nullptr, *fc1_b = nullptr;
    ggml_tensor *fc2_w = nullptr, *fc2_b = nullptr;
};

struct llm_layer {
    ggml_tensor * attn_norm_w = nullptr; // RMSNorm
    ggml_tensor * ffn_norm_w = nullptr;
    // Attention: Qwen2-VL has Q/K/V/O bias; Qwen2.5-VL generally omits them.
    ggml_tensor *q_w = nullptr, *q_b = nullptr;
    ggml_tensor *k_w = nullptr, *k_b = nullptr;
    ggml_tensor *v_w = nullptr, *v_b = nullptr;
    ggml_tensor *o_w = nullptr, *o_b = nullptr;
    // Qwen3-VL: per-head QK RMSNorm
    ggml_tensor * q_norm_w = nullptr;
    ggml_tensor * k_norm_w = nullptr;
    // SwiGLU FFN (no biases)
    ggml_tensor * ffn_gate_w = nullptr;
    ggml_tensor * ffn_up_w = nullptr;
    ggml_tensor * ffn_down_w = nullptr;
};

struct model {
    vision_hparams vhp;
    llm_hparams lhp;

    // Vision encoder
    ggml_tensor *patch_embed_w = nullptr, *patch_embed_b = nullptr;
    ggml_tensor * position_embed_w = nullptr;    // PaddleOCR-VL: learned pos embed
    ggml_tensor * packing_pos_embed_w = nullptr; // PaddleOCR-VL: packing pos embed
    ggml_tensor * post_layernorm_w = nullptr;    // PaddleOCR-VL: post-encoder layernorm
    ggml_tensor * post_layernorm_b = nullptr;
    std::vector<vision_block> vis_blocks;
    vision_merger merger;
    std::vector<vision_merger> deepstack_mergers; // Qwen3-VL: mergers at deepstack_indexes

    // LLM decoder
    ggml_tensor * embed_tokens = nullptr;
    std::vector<llm_layer> llm_layers;
    ggml_tensor * output_norm_w = nullptr;
    ggml_tensor * lm_head_w = nullptr; // may be nullptr if tied
};

// ── Context ──────────────────────────────────────────────────────────

struct context {
    model m;
    ggml_context * model_ctx = nullptr;
    ggml_backend_buffer_t model_buf = nullptr;
    // Second buffer for mmproj (split GGUF loading)
    ggml_context * mmproj_ctx = nullptr;
    ggml_backend_buffer_t mmproj_buf = nullptr;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> compute_meta;

    // Memory budgets set through the C API (core/kv_cache_opts.h); unset
    // values fall back to the CRISPEMBED_KV_* environment variables.
    ggml_type kv_type_api = GGML_TYPE_COUNT;
    int kv_on_cpu_api = -1;
    long long max_pixels_api = 0;

    int n_threads = 1;
    int verbosity = 1;
    bool bench = false;

    // TeleOCR combines a Qwen2.5-VL vision encoder with a Qwen3-style
    // decoder. This profile is admitted only with CRISPEMBED_TELEOCR=1.
    bool is_teleocr = false;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

#ifdef CRISPEMBED_TELEOCR_TESTING
    // Test-only live tensor observer; absent from production builds.
    using observer_fn = void (*)(void *, const char *, const float *, size_t, int64_t);
    observer_fn observer = nullptr;
    void * observer_data = nullptr;
#endif

    // Generation stop token. Qwen2/2.5/3-VL use <|im_end|> (151645); ERNIE-4.5
    // (PaddleOCR-VL) uses <|end_of_sentence|> (100272). Set at load time.
    int eos_token_id = 151645;
    // FireRed generation_config also ends on <|endoftext|>. Other Qwen3-VL
    // models sharing the same tokenizer retain their original stop policy.
    bool is_firered = false;
    bool matches_eos(int id) const { return id == eos_token_id || (is_firered && id == 151643); }

    // Explicit GGUF profile, never inferred from a filename. The opt-in
    // MinerU contract also stops on endoftext and applies HF's ngram ban to
    // the whole prompt+completion history.
    bool is_mineru25_pro = false;

    // Optional diff harness path (set before encode to enable comparison)
    std::string diff_ref_path;
    // Test-only observer of the already materialized reference stages. Leave
    // null in production; setting diff_ref_path preserves graph intermediates.
    void (*stage_observer)(void *, const char *, const float *, size_t) = nullptr;
    void * stage_observer_user = nullptr;
    // Opt-in finer per-layer stages (norm/QKV/attention/post-attn/MLP/mixer
    // boundaries) for test-only observers and reference diff harnesses. The
    // default false path leaves the production graph unchanged.
    bool fine_stage_observer = false;
    // Device A/B evidence: when CRISPEMBED_QWEN2VL_STAGE_DUMP names a
    // directory, the vision merger output, prefill final-norm hidden states,
    // prefill last-row logits and the first decode steps' logits/hidden are
    // written there as raw little-endian F32 files. Empty = off (default).
    std::string stage_dump_dir;
    // Metal: run flash attention natively instead of tagging it PREC_F32.
    // The bundled ggml-metal refuses PREC_F32 flash attention, so the tagged
    // op falls back to the CPU backend in every layer and decode step. The
    // native kernel keeps F32 K/V and F32 accumulators but rounds Q to F16.
    // Gate: CRISPEMBED_QWEN2VL_METAL_FA (default on for Metal; =0 restores
    // the PREC_F32/CPU-attention path). Set at load from the chosen backend.
    bool metal_native_fa = false;
    // Metal: F32-activation matmul kernels (see model_matmul). Set at load.
    bool metal_f32_matmul = false;
    // Metal: split non-32-aligned batch matmul reductions (opt-in,
    // CRISPEMBED_QWEN2VL_METAL_SPLIT_K=1). See model_matmul.
    bool metal_split_k = false;
    int stage_dump_call = 0;
    // Greedy decode bans repeated n-grams of this size (0/1 = off). 3 keeps VLM
    // OCR out of loops (#25); formula models set 0 - LaTeX legitimately repeats
    // trigrams ("^ { 2" in x^2 + y^2) and upstream decodes plain greedy.
    int no_repeat_ngram = 3;

    // Temporary: deepstack embeds for passing through generate → run_llm_forward
    const float * const * deepstack_embeds_tmp = nullptr;
    int n_deepstack_tmp = 0;

    // Qwen3-VL position embeddings may be quantized. Keep the dequantized
    // table once per loaded model instead of expanding it for every image.
    std::vector<float> position_embed_cache;

    // PaddleOCR-VL original vision position embedding (default on,
    // CRISPEMBED_PADDLEOCR_VL_INTERP_POS=1): the upstream full-model forward
    // passes interpolate_pos_encoding=True, so it adds the 27x27 learned
    // position_embedding bilinearly resized (align_corners=False) to the patch
    // grid. The legacy path adds packing_position_embedding[0..N-1].
    bool paddle_interp_pos = false;
    // Patch order of the current encode_vision input. Every Qwen2VL-family
    // preprocessor emits 2x2 merge-block order (the default, unchanged).
    // PaddleOCR-VL's original processor emits raster (grid_h, grid_w) order and
    // its vision RoPE ids and projector merge are raster too; set by
    // preprocess_paddleocr_vl callers and reference-fed stage tests.
    bool vision_raster_layout = false;
    // PaddleOCR-VL exact ops (opt-in, CRISPEMBED_PADDLEOCR_VL_EXACT_OPS=1):
    // vision MLP gelu_pytorch_tanh evaluated in F32 (the CPU ggml_gelu rounds
    // through an fp16 table) and projector pre_norm eps 1e-5 (upstream
    // Projector LayerNorm(eps=1e-05); legacy native 1e-6).
    bool paddle_exact_ops = false;
    // GGUF carries paddleocr_vl.runtime_profile == "upstream-1.5" (converter
    // marker for the qualified 1.5+ family). For such files INTERP_POS,
    // EXACT_OPS and PREPROC default ON and =0 restores each legacy path; for
    // older GGUFs only INTERP_POS defaults on when both tables are present.
    bool paddle_upstream_profile = false;

    struct kv_cache {
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        int max_seq = 0;
        bool allocated = false;
    } kvc;

    // Persistent decode graph — built once per generate() call, reused every
    // step.
    struct decode_cache {
        ggml_context * gctx = nullptr;
        std::vector<uint8_t> meta;
        ggml_cgraph * gf = nullptr;
        bool allocated = false;
    } dkvc;
};

// ── API ──────────────────────────────────────────────────────────────

// Load model from GGUF file. For llama.cpp split format (Keyven etc.),
// pass the vision encoder mmproj GGUF as the second path.
bool load(context & ctx, const char * gguf_path, int n_threads = 1, int verbosity = 1,
          const char * mmproj_path = nullptr);

// TeleOCR's slow processor: Pillow 13 bicubic, Python half-to-even geometry,
// float32 normalization and temporal/merge-block patch order.
bool preprocess_teleocr(const uint8_t * pixels, int height, int width, int channels, const image_preproc::config & cfg,
                        image_preproc::result & out);

// PaddleOCR-VL 1.x slow processor (opt-in, CRISPEMBED_PADDLEOCR_VL_PREPROC=1):
// upstream smart_resize (proportional <28px branch, Python half-to-even,
// no clamps), Pillow bicubic uint8 resize, float32 normalization and raster
// (grid_h, grid_w) patches of (C, 14, 14) with temporal_patch_size 1.
bool preprocess_paddleocr_vl(const uint8_t * pixels, int height, int width, int channels,
                             const image_preproc::config & cfg, image_preproc::result & out);

// Free model resources.
void free_(context & ctx);

// Run vision encoder on preprocessed patches.
// patches: (n_patches, C * T * P * P) row-major float
// grid_thw: (t, h, w) as int32_t[3]
// Returns merged image embeddings (n_merged, out_hidden_size).
struct vision_result {
    float * image_embeds = nullptr; // malloc'd, caller frees
    int n_merged = 0;
    int embed_dim = 0;
    // Qwen3-VL deepstack: per-layer merged features for LLM injection
    std::vector<float *> deepstack_embeds; // each malloc'd, caller frees
};

bool encode_vision(context & ctx, const float * patches, int n_patches, const int32_t * grid_thw, vision_result & out);

void vision_result_free(vision_result & r);

// Run LLM decoder forward pass (text-only, no KV cache).
// For parity testing. Returns final hidden states.
struct llm_result {
    float * hidden = nullptr; // (T, D) final hidden states (malloc'd)
    float * logits = nullptr; // (n_logits, V) logits (if lm_head available)
    int n_tokens = 0;
    int n_logits = 0;
    int hidden_dim = 0;
    int vocab_size = 0;
    int rope_delta = 0; // mRoPE delta for cached decode after image prefill
    // Graph pointer for KV cache extraction (valid until next call)
    struct ggml_cgraph * kv_graph = nullptr;
    struct ggml_context * kv_graph_ctx = nullptr; // owns the graph memory
};

// image_input: optional, for vision-text splicing
struct image_input {
    const float * image_embeds = nullptr; // (n_image_tokens, D)
    int n_image_tokens = 0;
    const int32_t * grid_thw = nullptr; // (3,) per image
    int n_images = 0;
    // Qwen3-VL deepstack: per-layer features for injection into LLM layers 0..N-1
    const float * const * deepstack_embeds = nullptr; // array of (n_image_tokens, D) pointers
    int n_deepstack = 0;
};

bool run_llm_forward(context & ctx, const int32_t * token_ids, int n_tokens, llm_result & out,
                     const image_input * img = nullptr, bool logits_last_only = false, bool materialize_hidden = false,
                     bool populate_kvc = false);

// Generate text from image + prompt.
// Returns generated token IDs and decoded text.
struct generate_result {
    std::vector<int32_t> token_ids;
    std::string text;
    std::vector<float> token_confidences;
};

bool generate(context & ctx, const float * image_embeds, int n_image_tokens, int embed_dim,
              const int32_t * grid_thw, // actual image grid (t,h,w) for mRoPE
              const int32_t * prompt_token_ids, int n_prompt_tokens, int max_new_tokens, generate_result & out);

} // namespace qwen2vl_ocr

// ── C ABI (for crispembed.cpp dispatch) ──────────────────────────────

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen2vl_ocr_context qwen2vl_ocr_context;

qwen2vl_ocr_context * qwen2vl_ocr_init(const char * model_path, int n_threads);
qwen2vl_ocr_context * qwen2vl_ocr_init_split(const char * llm_path, const char * mmproj_path, int n_threads);
void qwen2vl_ocr_free(qwen2vl_ocr_context * ctx);

// Set the text prompt for generation (default: "Describe this image.")
// Returns 1 when the prompt was tokenized and will be used, 0 when this GGUF
// lacks the tokenizer data needed to apply arbitrary text.
int qwen2vl_ocr_set_prompt(qwen2vl_ocr_context * ctx, const char * prompt);

// Current text prompt (the model-specific default until set_prompt is called).
// Owned by ctx, valid until the next set_prompt or free.
const char * qwen2vl_ocr_get_prompt(const qwen2vl_ocr_context * ctx);

// Set max generation tokens (default: 512)
void qwen2vl_ocr_set_max_tokens(qwen2vl_ocr_context * ctx, int max_tokens);
// MinerU: max_tokens=0 restores the reference total-context budget (8192).
int qwen2vl_ocr_get_max_tokens(const qwen2vl_ocr_context * ctx);

// Memory budgets. Each overrides its environment variable for this context;
// see docs/environment-variables.md ("VLM memory budgets").
// Pixel cap after resizing; 0 = CRISPEMBED_QWEN2VL_MAX_PIXELS,
// CRISPEMBED_MAX_PIXELS, or the model's reference max_pixels.
void qwen2vl_ocr_set_max_pixels(qwen2vl_ocr_context * ctx, long long max_pixels);
// KV cache dtype "f16", "f32", "q8_0" or "q4_0"; NULL or "" = environment.
// Returns 0 for an unknown name. TeleOCR and MinerU keep their F32 cache.
int qwen2vl_ocr_set_kv_type(qwen2vl_ocr_context * ctx, const char * type);
// 1 = KV cache in host RAM, 0 = on the model's device, -1 = environment.
void qwen2vl_ocr_set_kv_on_cpu(qwen2vl_ocr_context * ctx, int on_cpu);

// TeleOCR sampling contract: repetition covers prompt+output; presence and
// frequency cover generated tokens only. Returns 0 for invalid values or
// contexts belonging to another architecture.
int qwen2vl_ocr_set_generation_params(qwen2vl_ocr_context * ctx, float repetition_penalty, float presence_penalty,
                                      float frequency_penalty, int no_repeat_ngram);
// Each output pointer may be null to skip that value.
int qwen2vl_ocr_get_generation_params(const qwen2vl_ocr_context * ctx, float * repetition_penalty,
                                      float * presence_penalty, float * frequency_penalty, int * no_repeat_ngram);

#ifdef CRISPEMBED_TELEOCR_TESTING
void qwen2vl_ocr_test_set_observer(qwen2vl_ocr_context * ctx, qwen2vl_ocr::context::observer_fn callback,
                                   void * user_data);
#endif

// Text-only ChatML generation, needed by MinerU's cross-page table merge.
// Restricted to the opted-in MinerU profile; does not add vision placeholders.
const char * qwen2vl_ocr_generate_text(qwen2vl_ocr_context * ctx, const char * prompt, int * out_len);

// Last-call diagnostics. Buffers belong to ctx and are invalidated on the
// next recognition/generation call. Completion IDs include an emitted EOS;
// raw_text decodes all IDs, while recognize returns only BOS/EOS/PAD-filtered
// text for MinerU. Structured layout/table tokens are preserved in both.
int qwen2vl_ocr_is_mineru(const qwen2vl_ocr_context * ctx);
int qwen2vl_ocr_last_ok(const qwen2vl_ocr_context * ctx);
const int32_t * qwen2vl_ocr_completion_ids(const qwen2vl_ocr_context * ctx, int * count);
const int32_t * qwen2vl_ocr_prompt_ids(const qwen2vl_ocr_context * ctx, int * count);
const char * qwen2vl_ocr_raw_text(const qwen2vl_ocr_context * ctx);
int qwen2vl_ocr_stopped_eos(const qwen2vl_ocr_context * ctx);
int qwen2vl_ocr_capped(const qwen2vl_ocr_context * ctx);
const int32_t * qwen2vl_ocr_grid_thw(const qwen2vl_ocr_context * ctx);
int qwen2vl_ocr_effective_max_tokens(const qwen2vl_ocr_context * ctx);

// Run OCR on raw pixel bytes (RGB/RGBA/grayscale).
// Returns generated text (owned by ctx, valid until next call or free).
const char * qwen2vl_ocr_recognize_raw(qwen2vl_ocr_context * ctx, const uint8_t * pixel_bytes, int width, int height,
                                       int channels, int * out_len);

// Run OCR on grayscale float pixels [0..1].
const char * qwen2vl_ocr_recognize(qwen2vl_ocr_context * ctx, const float * pixels, int width, int height,
                                   int * out_len);

const float * qwen2vl_ocr_confidences(const qwen2vl_ocr_context * ctx, int * n_tokens);
float qwen2vl_ocr_mean_confidence(const qwen2vl_ocr_context * ctx);

#ifdef __cplusplus
}
#endif

// C++ internal request-owned recognition. The result is independent of the
// engine context on return. Recognition itself still requires exclusive
// access, just like the borrowed C ABI; this is not a batching/concurrency API.
bool qwen2vl_ocr_recognize_owned(qwen2vl_ocr_context * ctx, const uint8_t * pixel_bytes, int width, int height,
                                 int channels, qwen2vl_ocr::owned_result & result);
