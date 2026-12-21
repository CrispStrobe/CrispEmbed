// internvl2_ocr.cpp — InternVL2/2.5 OCR inference engine.
//
// Architecture (InternVL2.5-2B):
//
// Vision encoder (InternViT-300M):
//   image → Conv2D patches → + CLS + position embedding
//   24 × pre-LayerNorm ViT block:
//     LayerNorm → fused QKV + bias → attention → * LayerScale → residual
//     LayerNorm → GELU MLP (fc1, fc2) + bias → * LayerScale → residual
//   Remove CLS → pixel unshuffle (4:1, dim 1024→4096)
//   → LayerNorm → Linear → GELU → Linear → (n_merged, 2048)
//
// LLM decoder (InternLM2.5-1.8B):
//   embed_tokens → splice image_embeds at <IMG_CONTEXT> positions
//   24 × pre-RMSNorm InternLM2 block:
//     RMSNorm → Q/K/V (split from wqkv, GQA 16/8) + RoPE → attention → residual
//     RMSNorm → SwiGLU FFN (w1=gate, w3=up, w2=down) → residual
//   RMSNorm → lm_head → logits → greedy decode
//
// Per-layer diff comparison via crispembed_diff.h when ctx.diff_ref_path is set.

#include "internvl2_ocr.h"
#include "image_preprocess.h"
#include "crispembed_diff.h"
#include "core/sched_fit.h"
#include "core/kv_cache_opts.h"
#include "core/vlm_fit.h"
#include "core/gguf_loader.h"
#include "core/bpe.h"
#include "core/quant_f32_matmul.h"
#include "imatrix.h"

#include <iterator>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "core/gpu_backend_pref.h"
#include "core/generation_bounds.h"
#include "core/no_repeat_ngram.h"
#include "gguf.h"
#include "core/env_gate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <unordered_set>

namespace internvl2_ocr {

static constexpr char kDefaultOcrPrompt[] = "Read all the text in this image. Output the exact text content only.";

// Diff-harness helpers: one parsed reference is shared by every tile/stage,
// and multi-tile pages use per-tile names (vis_*_t<N>) with a bare-name
// fallback for legacy single-tile references.
static crispembed_diff::Ref * diff_ref(context & ctx) {
    return static_cast<crispembed_diff::Ref *>(ctx.diff_ref_handle);
}

static const char * backend_reg_name(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_name(reg) : nullptr;
}

static ggml_tensor * vlm_mul_mat(context & ctx, ggml_context * g, ggml_tensor * a, ggml_tensor * b, bool use_f32_prec) {
    // CPU quantized matmuls otherwise quantize the F32 activations to
    // Q8_0/Q8_K inside vec_dot (GGML_PREC_F32 is not consulted by ggml-cpu's
    // MUL_MAT). The shared custom op dequantizes one weight row per worker and
    // keeps F32 activations, matching the Vulkan full-F32-staging path.
    if (use_f32_prec && ggml_backend_is_cpu(ctx.backend) && ggml_is_quantized(a->type) &&
        ggml_get_type_traits(a->type)->to_float && b->type == GGML_TYPE_F32 && a->ne[2] == 1 && a->ne[3] == 1 &&
        b->ne[2] == 1 && b->ne[3] == 1) {
        return core_cpu::quant_f32_matmul(g, a, ggml_cont(g, b));
    }
    ggml_tensor * r = ggml_mul_mat(g, a, b);
    if (use_f32_prec) ggml_prec_set_acc(r, GGML_PREC_F32);
    return r;
}

// Explicit F32 attention used when a backend's flash-attention path stages
// K/V (or softmax accumulators) in FP16 even under GGML_PREC_F32. Returns
// (D, T) with D = hd * nh, matching the flash_attn_ext result after its
// reshape. Q: (hd, T, nh); K/V: (hd, Lk, nkv) (GQA broadcast nkv -> nh);
// mask: (Lk, T) F16 or null. Query rows are chunked to bound score memory.
static ggml_tensor * manual_attention(context & ctx, ggml_context * g, ggml_tensor * Q, ggml_tensor * K,
                                      ggml_tensor * V, ggml_tensor * mask, int hd, int nh, int T, float scale,
                                      int chunk) {
    const int D = hd * nh;
    ggml_tensor * Vt = ggml_cont(g, ggml_permute(g, V, 1, 0, 2, 3)); // (Lk, hd, nkv)
    ggml_tensor * out = nullptr;
    for (int q0 = 0; q0 < T; q0 += chunk) {
        const int qn = std::min(chunk, T - q0);
        ggml_tensor * Qc = Q;
        if (qn != T) {
            Qc = ggml_view_3d(g, Q, hd, qn, nh, Q->nb[1], Q->nb[2], (size_t)q0 * Q->nb[1]);
            Qc = ggml_cont(g, Qc);
        }
        ggml_tensor * scores = vlm_mul_mat(ctx, g, K, Qc, ctx.prec_attention); // (Lk, qn, nh)
        ggml_tensor * m = mask;
        if (mask && qn != T) {
            m = ggml_view_2d(g, mask, mask->ne[0], qn, mask->nb[1], (size_t)q0 * mask->nb[1]);
        }
        scores = ggml_soft_max_ext(g, scores, m, scale, 0.0f);
        ggml_tensor * a = vlm_mul_mat(ctx, g, Vt, scores, ctx.prec_attention); // (hd, qn, nh)
        a = ggml_cont(g, ggml_permute(g, a, 0, 2, 1, 3));                      // (hd, nh, qn)
        a = ggml_reshape_2d(g, a, D, qn);
        out = out ? ggml_concat(g, out, a, 1) : a;
    }
    return out;
}

static constexpr int kVisionAttnChunk = 512;
static constexpr int kLlmAttnChunk = 256;

static bool diff_pick_name(context & ctx, const char * base, std::string & out) {
    auto * ref = diff_ref(ctx);
    if (!ref) return false;
    char suffixed[96];
    std::snprintf(suffixed, sizeof(suffixed), "%s_t%d", base, ctx.diff_tile_index);
    if (ref->has(suffixed)) {
        out = suffixed;
        return true;
    }
    if (ctx.diff_tile_index == 0 && ref->has(base)) {
        out = base;
        return true;
    }
    return false;
}

// ── Tokenizer decode ─────────────────────────────────────────────────

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Decode a GPT-2 BPE token string (byte-encoded utf-8 codepoints) to raw
// bytes via the shared core_bpe decoder (inverse of byte_encoder()).
static std::string gpt2_token_to_bytes(const std::string & token) {
    return core_bpe::unicode_to_bytes(token);
}

std::string tokenizer::decode(const int32_t * ids, int n) const {
    // Detect tokenizer type: SentencePiece (InternLM2, vocab ~92K)
    // vs GPT-2 BPE (Qwen2, vocab ~151K)
    bool is_gpt2_bpe = vocab_size > 100000;

    std::string result;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= vocab_size) continue;
        if (id == bos_id || id == eos_id) continue;
        if (id == im_end_id) break;

        const std::string & piece = id_to_piece[id];
        if (piece.empty()) continue;

        // Skip special/control tokens
        if (piece[0] == '[' && piece.back() == ']') continue; // [UNUSED_*]
        if (piece == "<s>" || piece == "</s>") continue;
        if (piece.size() > 3 && piece[0] == '<' && piece[1] == '|' && piece.back() == '>' &&
            piece[piece.size() - 2] == '|')
            continue; // <|...|>

        if (is_gpt2_bpe) {
            // GPT-2 BPE: each char is a byte-mapped codepoint
            result += gpt2_token_to_bytes(piece);
        } else {
            // SentencePiece: <0xNN> = byte fallback, ▁ = space
            if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
                int h = hex_val(piece[3]);
                int l = hex_val(piece[4]);
                if (h >= 0 && l >= 0) {
                    result += (char)(h * 16 + l);
                    continue;
                }
            }
            std::string text = piece;
            size_t pos = 0;
            while ((pos = text.find("\xe2\x96\x81", pos)) != std::string::npos) {
                text.replace(pos, 3, " ");
                pos += 1;
            }
            result += text;
        }
    }

    // Trim leading space
    if (!result.empty() && result[0] == ' ') {
        result = result.substr(1);
    }
    return result;
}

std::string tokenizer::decode(const std::vector<int32_t> & ids) const {
    return decode(ids.data(), (int)ids.size());
}

void tokenizer::build_reverse_map() {
    piece_to_id.clear();
    for (int i = 0; i < (int)id_to_piece.size(); i++) piece_to_id[id_to_piece[i]] = i;
    // Find special tokens
    auto find = [&](const char * s) -> int {
        auto it = piece_to_id.find(s);
        return it != piece_to_id.end() ? it->second : -1;
    };
    if (im_start_id < 0) im_start_id = find("<|im_start|>");
    if (im_end_id < 0) im_end_id = find("<|im_end|>");
    newline_id = find("\n");
    if (newline_id < 0) newline_id = find("Ċ"); // GPT-2 BPE '\n'

    img_start_id = find("<img>");
    img_end_id = find("</img>");
    end_marker_id = find("<|end|>");

    // Prompt style. The GGUF key is authoritative when the converter emitted it
    // (internvl2.chat_template), but artifacts built before that key existed
    // must still work, so infer from the vocab: a checkpoint with no
    // <|im_start|>/<|im_end|> cannot express ChatML at all — every role marker
    // would be add_special(-1), i.e. dropped — while <|end|> present is the
    // h2ogpt2 signature. Inference only fires when the key is absent.
    if (!h2ogpt2 && im_start_id < 0 && im_end_id < 0 && end_marker_id >= 0) {
        h2ogpt2 = true;
        fprintf(stderr,
                "internvl2_ocr: no <|im_start|>/<|im_end|> in vocab but <|end|>=%d present "
                "— using the h2ogpt2 prompt template\n",
                end_marker_id);
    }

    // Stop set. h2ovl's generation_config lists eos_token_id [2, 32009]; a
    // single eos_id is not enough, and a missed stop token is indistinguishable
    // from a runaway decode.
    auto add_stop = [&](int id) {
        if (id < 0) return;
        for (int s : stop_ids)
            if (s == id) return;
        stop_ids.push_back(id);
    };
    add_stop(eos_id);
    add_stop(im_end_id);
    add_stop(end_marker_id);
}

std::vector<int32_t> tokenizer::encode(const std::string & text) const {
    // Greedy longest-match encoding using vocab.
    // Not full BPE but sufficient for short prompts.
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        int best_len = 0;
        int32_t best_id = -1;
        // Try longest match first (up to 16 bytes)
        for (int len = std::min((int)(text.size() - pos), 16); len >= 1; len--) {
            std::string piece = text.substr(pos, len);
            auto it = piece_to_id.find(piece);
            if (it != piece_to_id.end()) {
                best_len = len;
                best_id = it->second;
                break;
            }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            pos += best_len;
        } else {
            // Byte fallback: <0xNN>
            char hex[8];
            snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)text[pos]);
            auto it = piece_to_id.find(hex);
            ids.push_back(it != piece_to_id.end() ? it->second : 0);
            pos++;
        }
    }
    return ids;
}

std::vector<int32_t> tokenizer::build_prompt(const std::string & user_text, int n_image_tokens) const {
    if ((reference_25_2b ? !core_env::explicitly_off("CRISPEMBED_INTERNVL25_2B_PROMPT")
                         : core_env::on("CRISPEMBED_INTERNVL25_2B_PROMPT")) &&
        user_text == kDefaultOcrPrompt && n_image_tokens > 0 && im_start_id == 92543 && im_end_id == 92542 &&
        img_start_id == 92544 && img_end_id == 92545 && image_token_id == 92546 && bos_id == 1) {
        // OpenGVLab/InternVL2_5-2B@573169ee, InternLM2Tokenizer with the
        // internvl2_5 conversation template. Includes BOS, system and image delimiters.
        static constexpr int32_t prefix[] = {
            1,     92543, 9081,  364,   70447, 60628, 60384, 60721, 60775, 60978, 60353, 79448, 60357, 1214,
            1070,  30924, 60353, 69643, 68589, 76659, 71581, 60359, 77859, 60543, 75438, 68558, 68542, 69504,
            68640, 71434, 60838, 60921, 60368, 68790, 70218, 60355, 92542, 364,   92543, 1008,  364,   92544,
        };
        static constexpr int32_t suffix[] = {
            92545, 364,  4580, 810,  410, 1614,  435, 550,   2321, 281,   9391, 410,
            4896,  1614, 2364, 1317, 281, 92542, 364, 92543, 525,  11353, 364,
        };
        std::vector<int32_t> ids(std::begin(prefix), std::end(prefix));
        ids.insert(ids.end(), n_image_tokens, image_token_id);
        ids.insert(ids.end(), std::begin(suffix), std::end(suffix));
        fprintf(stderr, "internvl2_ocr: internvl2_5 prompt, %d visual tokens\n", n_image_tokens);
        return ids;
    }
    if (use_hermes2_ocr_prompt && user_text == kDefaultOcrPrompt && n_image_tokens > 0) {
        // Tokenized OpenGVLab/InternVL2-1B Hermes-2 chat at 0d75ccd166b1.
        // The fixed prefix and suffix also work with released GGUFs that do
        // not store BPE merges. Insert the actual number of visual tokens.
        static constexpr int32_t prefix[] = {
            151644, 8948,   198,   56568, 104625, 100633, 104455, 104800, 101101, 32022,  102022, 99602, 100013, 9370,
            90286,  21287,  42140, 53772, 35243,  26288,  104949, 3837,   105205, 109641, 67916,  30698, 11,     54851,
            46944,  115404, 42192, 99441, 100623, 48692,  100168, 110498, 1773,   151645, 151644, 872,   198,    151646,
        };
        static constexpr int32_t suffix[] = {
            151647, 198,  4418, 678,  279,  1467, 304,    419,    2168,  13,  9258,
            279,    4734, 1467, 2213, 1172, 13,   151645, 151644, 77091, 198,
        };
        std::vector<int32_t> ids(std::begin(prefix), std::end(prefix));
        ids.insert(ids.end(), n_image_tokens, image_token_id);
        ids.insert(ids.end(), std::begin(suffix), std::end(suffix));
        return ids;
    }
    if (h2ogpt2) {
        // H2OVL "h2ogpt2" template, from the checkpoint's own tokenizer_config
        // chat_template:
        //   <|prompt|>{content}<|end|><|answer|>
        // with the image block wrapped <img><IMG_CONTEXT>*N</img> as InternVL's
        // own loader does. <|prompt|> and <|answer|> are NOT special tokens in
        // this vocab (added_tokens.json has only the <img>/<box>/<ref> family
        // plus <|end|>=32009), so they encode as ordinary text.
        std::vector<int32_t> ids;
        auto add_text = [&](const std::string & s) {
            auto t = encode(s);
            ids.insert(ids.end(), t.begin(), t.end());
        };
        // h2ovl's tokenizer_config declares add_bos_token: false (both the 2b
        // and the 800m), and upstream chat() just calls tokenizer(query) — so
        // the blueprint prompt carries NO <s>. We were prepending one
        // unconditionally.
        if (add_bos_token && bos_id >= 0) ids.push_back(bos_id);
        add_text("<|prompt|>");
        if (img_start_id >= 0) ids.push_back(img_start_id);
        for (int i = 0; i < n_image_tokens; i++) ids.push_back(image_token_id);
        if (img_end_id >= 0) ids.push_back(img_end_id);
        add_text("\n" + user_text);
        if (end_marker_id >= 0) {
            ids.push_back(end_marker_id);
        } else {
            add_text("<|end|>");
        }
        add_text("<|answer|>");
        return ids;
    }

    // InternVL2 chat template:
    // <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    // <|im_start|>user\n<IMG_CONTEXT>*N\n{text}<|im_end|>\n
    // <|im_start|>assistant\n
    std::vector<int32_t> ids;

    auto add_special = [&](int id) {
        if (id >= 0) ids.push_back(id);
    };
    auto add_text = [&](const std::string & s) {
        auto toks = encode(s);
        ids.insert(ids.end(), toks.begin(), toks.end());
    };

    // System
    add_special(im_start_id);
    add_text("system");
    add_special(newline_id);
    add_text("You are a helpful assistant.");
    add_special(im_end_id);
    add_special(newline_id);

    // User with image
    add_special(im_start_id);
    add_text("user");
    add_special(newline_id);
    for (int i = 0; i < n_image_tokens; i++) ids.push_back(image_token_id);
    add_special(newline_id);
    add_text(user_text);
    add_special(im_end_id);
    add_special(newline_id);

    // Assistant
    add_special(im_start_id);
    add_text("assistant");
    add_special(newline_id);

    return ids;
}

namespace {

// ── Hparams loading ──────────────────────────────────────────────────

bool load_hparams(context & ctx, const char * path) {
    gguf_context * g = core_gguf::open_metadata(path);
    if (!g) return false;

    auto u32 = [&](const char * k, uint32_t d) { return core_gguf::kv_u32(g, k, d); };
    auto f32v = [&](const char * k, float d) { return core_gguf::kv_f32(g, k, d); };
    auto boolv = [&](const char * k, bool d) -> bool {
        int idx = gguf_find_key(g, k);
        return idx >= 0 ? gguf_get_val_bool(g, idx) : d;
    };

    auto & vhp = ctx.m.vhp;
    auto & php = ctx.m.php;
    auto & lhp = ctx.m.lhp;

    // Vision
    vhp.num_hidden_layers = u32("internvl2.vision.num_hidden_layers", vhp.num_hidden_layers);
    vhp.hidden_size = u32("internvl2.vision.hidden_size", vhp.hidden_size);
    vhp.intermediate_size = u32("internvl2.vision.intermediate_size", vhp.intermediate_size);
    vhp.num_attention_heads = u32("internvl2.vision.num_attention_heads", vhp.num_attention_heads);
    vhp.patch_size = u32("internvl2.vision.patch_size", vhp.patch_size);
    vhp.image_size = u32("internvl2.vision.image_size", vhp.image_size);
    vhp.layer_norm_eps = f32v("internvl2.vision.layer_norm_eps", vhp.layer_norm_eps);
    vhp.qkv_bias = boolv("internvl2.vision.qkv_bias", vhp.qkv_bias);

    // Derived
    vhp.head_dim = vhp.hidden_size / vhp.num_attention_heads;
    vhp.n_patches_per_side = vhp.image_size / vhp.patch_size;
    vhp.n_patches = vhp.n_patches_per_side * vhp.n_patches_per_side;
    vhp.n_positions = vhp.n_patches + 1; // +CLS

    // Image preprocessor
    int idx = gguf_find_key(g, "internvl2.vision.image_mean");
    if (idx >= 0 && gguf_get_arr_n(g, idx) >= 3) {
        auto * data = (const float *)gguf_get_arr_data(g, idx);
        for (int i = 0; i < 3; i++) vhp.image_mean[i] = data[i];
    }
    idx = gguf_find_key(g, "internvl2.vision.image_std");
    if (idx >= 0 && gguf_get_arr_n(g, idx) >= 3) {
        auto * data = (const float *)gguf_get_arr_data(g, idx);
        for (int i = 0; i < 3; i++) vhp.image_std[i] = data[i];
    }

    // Projector
    php.downsample_ratio = f32v("internvl2.downsample_ratio", php.downsample_ratio);
    php.n_merged_tokens = u32("internvl2.vision.num_merged_tokens", php.n_merged_tokens);
    php.merge_dim = u32("internvl2.vision.merge_dim", php.merge_dim);
    php.output_dim = u32("internvl2.hidden_size", // same as LLM hidden
                         php.output_dim);

    // LLM
    lhp.vocab_size = u32("internvl2.vocab_size", lhp.vocab_size);
    lhp.hidden_size = u32("internvl2.hidden_size", lhp.hidden_size);
    lhp.intermediate_size = u32("internvl2.intermediate_size", lhp.intermediate_size);
    lhp.num_hidden_layers = u32("internvl2.num_hidden_layers", lhp.num_hidden_layers);
    lhp.num_attention_heads = u32("internvl2.num_attention_heads", lhp.num_attention_heads);
    lhp.num_key_value_heads = u32("internvl2.num_key_value_heads", lhp.num_key_value_heads);
    lhp.head_dim = lhp.hidden_size / lhp.num_attention_heads;
    lhp.max_position_embeddings = u32("internvl2.max_position_embeddings", lhp.max_position_embeddings);
    lhp.rms_norm_eps = f32v("internvl2.rms_norm_eps", lhp.rms_norm_eps);
    lhp.rope_theta = f32v("internvl2.rope_theta", lhp.rope_theta);
    lhp.rope_scaling_factor = f32v("internvl2.rope_scaling_factor", lhp.rope_scaling_factor);
    lhp.tie_word_embeddings = boolv("internvl2.tie_word_embeddings", lhp.tie_word_embeddings);
    lhp.image_token_id = u32("internvl2.image_token_id", lhp.image_token_id);

    // Dynamic resolution
    lhp.max_dynamic_patch = u32("internvl2.max_dynamic_patch", lhp.max_dynamic_patch);
    lhp.min_dynamic_patch = u32("internvl2.min_dynamic_patch", lhp.min_dynamic_patch);
    lhp.use_thumbnail = boolv("internvl2.use_thumbnail", lhp.use_thumbnail);

    // H2OVL Multi-Scale Adaptive Cropping. Such a model was trained on a
    // two-scale tile stack: coarse tiles, plus a finer grid chosen so it does
    // not divide the coarse one, concatenated fine[:-1] + coarse[:-1] +
    // fine[-1:]. We only build single-scale tiles, so an MSAC model receives a
    // visual token layout it never saw and answers with fluent nonsense —
    // h2ovl-mississippi-2b emitted one repeated token then EOS at both f16 and
    // q4_k before the second scale existed. Now honoured in preprocessing.
    lhp.use_msac = boolv("internvl2.use_msac", lhp.use_msac);

    // Tokenizer special tokens
    lhp.bos_token_id = u32("internvl2.tokenizer.bos_id", lhp.bos_token_id);
    lhp.eos_token_id = u32("internvl2.tokenizer.eos_id", lhp.eos_token_id);

    php.output_dim = lhp.hidden_size; // projector output = LLM hidden

    // Tokenizer: load vocab for decode
    auto & tok = ctx.tok;
    tok.bos_id = (int)lhp.bos_token_id;
    tok.eos_id = (int)lhp.eos_token_id;
    tok.image_token_id = (int)lhp.image_token_id;

    int im_end_idx = gguf_find_key(g, "internvl2.tokenizer.im_end_id");
    if (im_end_idx >= 0) {
        tok.im_end_id = (int)gguf_get_val_u32(g, im_end_idx);
    }

    // Authoritative prompt style, when the converter recorded it. Absent on
    // artifacts built before that key existed — build_reverse_map() then infers
    // it from the vocab.
    int tpl_idx = gguf_find_key(g, "internvl2.chat_template");
    if (tpl_idx >= 0 && gguf_get_kv_type(g, tpl_idx) == GGUF_TYPE_STRING) {
        std::string tpl = gguf_get_val_str(g, tpl_idx);
        tok.h2ogpt2 = (tpl == "h2ogpt2");
        fprintf(stderr, "internvl2_ocr: chat template '%s'\n", tpl.c_str());
    }

    // h2ogpt2 is H2OVL's template, and both H2OVL checkpoints declare
    // add_bos_token: false — upstream chat() tokenizes the query plainly, so
    // the blueprint prompt carries no <s>. GGUFs converted before this key
    // existed carry no value, so default it off for that template rather than
    // inheriting the generic true. Measured on the 2b: with BOS the model
    // describes the page whatever the instruction; without it, and with an
    // explicit imperative, it transcribes. Neither change works alone.
    // Must come AFTER tok.h2ogpt2 is known — reading it earlier silently
    // yielded the generic default and made this a no-op.

    // Load vocab from standard GGUF tokenizer keys
    int vocab_idx = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (vocab_idx >= 0) {
        int n = gguf_get_arr_n(g, vocab_idx);
        tok.id_to_piece.resize(n);
        for (int i = 0; i < n; i++) {
            tok.id_to_piece[i] = gguf_get_arr_str(g, vocab_idx, i);
        }
        tok.vocab_size = n;
        tok.build_reverse_map();
    }
    tok.reference_25_2b = !lhp.use_msac && lhp.hidden_size == 2048 && lhp.num_hidden_layers == 24 &&
                          tok.im_start_id == 92543 && tok.im_end_id == 92542 && tok.img_start_id == 92544 &&
                          tok.img_end_id == 92545 && tok.image_token_id == 92546 && tok.bos_id == 1;
    tok.reference_1b = lhp.hidden_size == 896 && lhp.num_hidden_layers == 24 && tok.im_start_id == 151644 &&
                       tok.im_end_id == 151645 && tok.img_start_id == 151646 && tok.img_end_id == 151647 &&
                       tok.image_token_id == 151648;
    tok.use_hermes2_ocr_prompt =
        tok.reference_1b && !core_env::explicitly_off("CRISPEMBED_INTERNVL2_HERMES2_OCR_PROMPT");

    // MUST come after build_reverse_map(): when the GGUF carries no
    // internvl2.chat_template key, h2ogpt2 is only known once the vocab has
    // been scanned for <|im_start|>/<|end|>. Evaluating the default before that
    // read h2ogpt2==false and left BOS on — the template was still selected (by
    // the later inference) but with the spurious <s>, which is the one
    // combination that fails. Measured on the published q8_0, which carries no
    // template key: defaults produced EMPTY output, CRISPEMBED_INTERNVL2_ADD_BOS=0
    // transcribed the page. Every artifact converted before that key existed is
    // in this state, so ordering here is not a nicety.
    tok.add_bos_token = boolv("internvl2.tokenizer.add_bos_token", !tok.h2ogpt2);
    if (const char * b = getenv("CRISPEMBED_INTERNVL2_ADD_BOS")) tok.add_bos_token = atoi(b) != 0;

    core_gguf::free_metadata(g);
    return true;
}

// ── Tensor loading ───────────────────────────────────────────────────

bool load_tensors(context & ctx, const char * path) {
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, ctx.backend, "internvl2_ocr", wl)) {
        return false;
    }
    ctx.model_ctx = wl.ctx;
    ctx.model_buf = wl.buf;

    auto & m = ctx.m;
    auto get = [&](const std::string & name) -> ggml_tensor * {
        auto it = wl.tensors.find(name);
        return it != wl.tensors.end() ? it->second : nullptr;
    };

    // Vision encoder
    m.patch_embed_w = get("v.patch_embed.weight");
    m.patch_embed_b = get("v.patch_embed.bias");
    m.class_embedding = get("v.class_embedding");
    m.position_embedding = get("v.position_embedding");

    m.vis_blocks.resize(m.vhp.num_hidden_layers);
    for (uint32_t i = 0; i < m.vhp.num_hidden_layers; i++) {
        auto & blk = m.vis_blocks[i];
        std::string p = "v.blk." + std::to_string(i) + ".";
        blk.norm1_w = get(p + "norm1.weight");
        blk.norm1_b = get(p + "norm1.bias");
        blk.norm2_w = get(p + "norm2.weight");
        blk.norm2_b = get(p + "norm2.bias");
        blk.ls1 = get(p + "ls1");
        blk.ls2 = get(p + "ls2");
        blk.qkv_w = get(p + "attn_qkv.weight");
        blk.qkv_b = get(p + "attn_qkv.bias");
        blk.proj_w = get(p + "attn_proj.weight");
        blk.proj_b = get(p + "attn_proj.bias");
        blk.fc1_w = get(p + "ffn_fc1.weight");
        blk.fc1_b = get(p + "ffn_fc1.bias");
        blk.fc2_w = get(p + "ffn_fc2.weight");
        blk.fc2_b = get(p + "ffn_fc2.bias");
    }

    // MLP projector
    m.proj.norm_w = get("v.proj.norm.weight");
    m.proj.norm_b = get("v.proj.norm.bias");
    m.proj.fc1_w = get("v.proj.fc1.weight");
    m.proj.fc1_b = get("v.proj.fc1.bias");
    m.proj.fc2_w = get("v.proj.fc2.weight");
    m.proj.fc2_b = get("v.proj.fc2.bias");

    // LLM decoder
    m.embed_tokens = get("l.embed_tokens.weight");

    m.llm_layers.resize(m.lhp.num_hidden_layers);
    for (uint32_t i = 0; i < m.lhp.num_hidden_layers; i++) {
        auto & ly = m.llm_layers[i];
        std::string p = "l.blk." + std::to_string(i) + ".";
        ly.attn_norm_w = get(p + "attn_norm.weight");
        ly.ffn_norm_w = get(p + "ffn_norm.weight");
        ly.q_w = get(p + "attn_q.weight");
        ly.q_b = get(p + "attn_q.bias");
        ly.k_w = get(p + "attn_k.weight");
        ly.k_b = get(p + "attn_k.bias");
        ly.v_w = get(p + "attn_v.weight");
        ly.v_b = get(p + "attn_v.bias");
        ly.o_w = get(p + "attn_o.weight");
        ly.ffn_gate_w = get(p + "ffn_gate.weight");
        ly.ffn_up_w = get(p + "ffn_up.weight");
        ly.ffn_down_w = get(p + "ffn_down.weight");
    }

    m.output_norm_w = get("l.output_norm.weight");
    m.lm_head_w = get("l.lm_head.weight");

    return true;
}

// ── Vision encoder graph ─────────────────────────────────────────────

// Build vision encoder graph for a single 448×448 tile.
// Input: (3*P*P, n_patches) patch pixels
// Output: (hidden_size, n_positions) = (1024, 1025) hidden states

struct vision_graph {
    ggml_cgraph * gf = nullptr;
    ggml_context * gctx = nullptr;
    ggml_tensor * pixel_in = nullptr;         // input: (patch_flat_dim, n_patches)
    ggml_tensor * output = nullptr;           // output: (D, n_pos) including CLS
    std::vector<ggml_tensor *> layer_outputs; // for diff comparison
};

vision_graph build_vision_graph(context & ctx) {
    vision_graph vg;
    const auto & vhp = ctx.m.vhp;
    const int D = (int)vhp.hidden_size;           // 1024
    const int nh = (int)vhp.num_attention_heads;  // 16
    const int hd = D / nh;                        // 64
    const int inter = (int)vhp.intermediate_size; // 4096
    const int P = (int)vhp.patch_size;            // 14
    const int n_patches = (int)vhp.n_patches;     // 1024
    const int n_pos = (int)vhp.n_positions;       // 1025
    const int patch_flat = 3 * P * P;             // 588
    const float ln_eps = vhp.layer_norm_eps;
    const int n_layers = (int)vhp.num_hidden_layers;
    const int attn_chunks = ctx.explicit_attention ? (n_pos + kVisionAttnChunk - 1) / kVisionAttnChunk : 0;
    const int per_layer_tensors = 40 + attn_chunks * 12;

    size_t meta_size = (size_t)(n_layers * per_layer_tensors + 100) * ggml_tensor_overhead() +
                       ggml_graph_overhead_custom(16384, false);
    ctx.compute_meta.resize(meta_size);
    ggml_init_params ip{ meta_size, ctx.compute_meta.data(), true };
    ggml_context * g = ggml_init(ip);
    vg.gctx = g;

    ggml_cgraph * gf = ggml_new_graph_custom(g, 16384, false);

    // Input patches: (patch_flat, n_patches) = (588, 1024)
    ggml_tensor * pixel_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, patch_flat, n_patches);
    ggml_set_name(pixel_in, "pixel_in");
    ggml_set_input(pixel_in);
    vg.pixel_in = pixel_in;

    // Patch embedding: mul_mat(patch_embed_w, pixel_in) + bias
    // patch_embed_w: (patch_flat, D) → result: (D, n_patches)
    ggml_tensor * x = vlm_mul_mat(ctx, g, ctx.m.patch_embed_w, pixel_in, ctx.prec_vision_mm);
    if (ctx.m.patch_embed_b) {
        x = ggml_add(g, x, ctx.m.patch_embed_b);
    }

    // Prepend CLS token: class_embedding is (1, D) or (1, 1, D)
    // We need to concat along the sequence dimension (dim 1 in ggml = columns)
    // x is (D, n_patches), CLS is (D, 1), result is (D, n_patches+1)
    ggml_tensor * cls = ggml_reshape_2d(g, ctx.m.class_embedding, D, 1);
    x = ggml_concat(g, cls, x, 1); // (D, 1+n_patches) = (D, n_pos)

    // Add position embedding: (D, n_pos)
    ggml_tensor * pos = ggml_reshape_2d(g, ctx.m.position_embedding, D, n_pos);
    x = ggml_add(g, x, pos);

    ggml_set_name(x, "vis_patch_embed");
    ggml_set_output(x);

    // ── LayerNorm helper ──
    auto layer_norm = [&](ggml_tensor * t, ggml_tensor * w, ggml_tensor * b) -> ggml_tensor * {
        ggml_tensor * y = ggml_norm(g, t, ln_eps);
        y = ggml_mul(g, y, w);
        if (b) y = ggml_add(g, y, b);
        return y;
    };

    // ── Transformer layers ──
    for (int i = 0; i < n_layers; i++) {
        auto & blk = ctx.m.vis_blocks[i];
        int T = n_pos; // sequence length (1025)

        // ── Self-attention ──
        // Pre-norm
        ggml_tensor * h = layer_norm(x, blk.norm1_w, blk.norm1_b);

        // Fused QKV: (D, T) → (3*D, T) via mul_mat
        ggml_tensor * qkv = vlm_mul_mat(ctx, g, blk.qkv_w, h, ctx.prec_vision_mm); // (3*D, T)
        if (blk.qkv_b) qkv = ggml_add(g, qkv, blk.qkv_b);

        // Split Q, K, V: each (D, T) → reshape to (hd, nh, T)
        // qkv is (3*D, T) in ggml layout = ne[0]=3*D, ne[1]=T
        ggml_tensor * Q = ggml_view_2d(g, qkv, D, T, qkv->nb[1], 0);
        ggml_tensor * K = ggml_view_2d(g, qkv, D, T, qkv->nb[1], D * sizeof(float));
        ggml_tensor * V = ggml_view_2d(g, qkv, D, T, qkv->nb[1], 2 * D * sizeof(float));

        // Reshape for multi-head: (hd, nh, T)
        Q = ggml_reshape_3d(g, ggml_cont(g, Q), hd, nh, T);
        K = ggml_reshape_3d(g, ggml_cont(g, K), hd, nh, T);
        V = ggml_reshape_3d(g, ggml_cont(g, V), hd, nh, T);

        // Attention: use flash_attn_ext for efficiency
        // flash_attn_ext expects: Q(hd, T, nh), K(hd, T_k, nh), V(hd, T_k, nh)
        Q = ggml_permute(g, Q, 0, 2, 1, 3); // (hd, T, nh)
        K = ggml_permute(g, K, 0, 2, 1, 3); // (hd, T, nh)
        V = ggml_permute(g, V, 0, 2, 1, 3); // (hd, T, nh)
        // V needs to be (hd, T, nh) for flash_attn, which expects V contiguous
        V = ggml_cont(g, V);
        K = ggml_cont(g, K);

        float scale = 1.0f / std::sqrt((float)hd);
        ggml_tensor * attn_out;
        if (ctx.explicit_attention) {
            Q = ggml_cont(g, Q);
            attn_out = manual_attention(ctx, g, Q, K, V, nullptr, hd, nh, T, scale, kVisionAttnChunk);
        } else {
            attn_out = ggml_flash_attn_ext(g, Q, K, V,
                                           nullptr, // no mask (bidirectional)
                                           scale, 0.0f, 0.0f);
            if (ctx.prec_attention) ggml_prec_set_acc(attn_out, GGML_PREC_F32);
            // attn_out: (hd, T, nh) → reshape to (D, T)
            attn_out = ggml_reshape_2d(g, attn_out, D, T);
        }

        // Output projection
        ggml_tensor * attn_proj = vlm_mul_mat(ctx, g, blk.proj_w, attn_out, ctx.prec_vision_mm);
        if (blk.proj_b) attn_proj = ggml_add(g, attn_proj, blk.proj_b);

        // LayerScale + residual
        if (blk.ls1) attn_proj = ggml_mul(g, attn_proj, blk.ls1);
        x = ggml_add(g, x, attn_proj);

        // ── MLP ──
        // Pre-norm
        h = layer_norm(x, blk.norm2_w, blk.norm2_b);

        // fc1 → GELU → fc2
        ggml_tensor * mlp = vlm_mul_mat(ctx, g, blk.fc1_w, h, ctx.prec_vision_mm);
        if (blk.fc1_b) mlp = ggml_add(g, mlp, blk.fc1_b);
        // Upstream InternViT uses ACT2FN["gelu"] (exact erf), not the tanh
        // approximation behind ggml_gelu. The legacy path stays default;
        // the opt-in exact-erf arm isolates this operator in A/B replays.
        mlp = ctx.tok.gelu_erf ? ggml_gelu_erf(g, mlp) : ggml_gelu(g, mlp);
        mlp = vlm_mul_mat(ctx, g, blk.fc2_w, mlp, ctx.prec_vision_mm);
        if (blk.fc2_b) mlp = ggml_add(g, mlp, blk.fc2_b);

        // LayerScale + residual
        if (blk.ls2) mlp = ggml_mul(g, mlp, blk.ls2);
        x = ggml_add(g, x, mlp);

        char name[64];
        snprintf(name, sizeof(name), "vis_layer_%d", i);
        ggml_set_name(x, name);
        ggml_set_output(x);
        vg.layer_outputs.push_back(x);
    }

    ggml_build_forward_expand(gf, x);
    vg.gf = gf;
    vg.output = x;
    return vg;
}

// ── Pixel unshuffle (host-side, no ggml graph needed) ───────────────

// Pixel unshuffle v2: (n_patches, D) → (n_merged, merge_dim)
// n_patches = H*W, D = hidden_size
// n_merged = (H*ratio)*(W*ratio), merge_dim = D / ratio^2
void pixel_unshuffle_v2(const float * in, float * out, int n_patches_per_side, int hidden_size,
                        float downsample_ratio) {
    int H = n_patches_per_side;
    int W = n_patches_per_side;
    int D = hidden_size;
    int scale = (int)(1.0f / downsample_ratio); // 2
    int H2 = H / scale;
    int W2 = W / scale;
    int D2 = D * scale * scale; // 4096

    // Allocate temp buffer for reshaping
    // Step 1: reshape (H, W, D) → (H, W/s, D*s)
    std::vector<float> tmp1(H * W2 * D * scale);
    for (int h = 0; h < H; h++) {
        for (int w2 = 0; w2 < W2; w2++) {
            for (int s = 0; s < scale; s++) {
                int w_orig = w2 * scale + s;
                const float * src = in + (h * W + w_orig) * D;
                float * dst = tmp1.data() + (h * W2 + w2) * D * scale + s * D;
                std::memcpy(dst, src, D * sizeof(float));
            }
        }
    }

    // Step 2: permute(1, 0, 2) → (W/s, H, D*s)
    int D_s = D * scale;
    std::vector<float> tmp2(W2 * H * D_s);
    for (int h = 0; h < H; h++) {
        for (int w2 = 0; w2 < W2; w2++) {
            const float * src = tmp1.data() + (h * W2 + w2) * D_s;
            float * dst = tmp2.data() + (w2 * H + h) * D_s;
            std::memcpy(dst, src, D_s * sizeof(float));
        }
    }

    // Step 3: reshape (W/s, H, D*s) → (W/s, H/s, D*s*s)
    std::vector<float> tmp3(W2 * H2 * D2);
    for (int w2 = 0; w2 < W2; w2++) {
        for (int h2 = 0; h2 < H2; h2++) {
            for (int s = 0; s < scale; s++) {
                int h_orig = h2 * scale + s;
                const float * src = tmp2.data() + (w2 * H + h_orig) * D_s;
                float * dst = tmp3.data() + (w2 * H2 + h2) * D2 + s * D_s;
                std::memcpy(dst, src, D_s * sizeof(float));
            }
        }
    }

    // Step 4: permute(1, 0, 2) → (H/s, W/s, D*s*s)
    for (int w2 = 0; w2 < W2; w2++) {
        for (int h2 = 0; h2 < H2; h2++) {
            const float * src = tmp3.data() + (w2 * H2 + h2) * D2;
            float * dst = out + (h2 * W2 + w2) * D2;
            std::memcpy(dst, src, D2 * sizeof(float));
        }
    }
}

// ── Projector graph ──────────────────────────────────────────────────

struct proj_graph {
    ggml_cgraph * gf = nullptr;
    ggml_context * gctx = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    std::vector<uint8_t> meta; // must outlive gctx
};

proj_graph build_proj_graph(context & ctx, int n_merged) {
    proj_graph pg;
    const auto & php = ctx.m.php;
    const int merge_dim = (int)php.merge_dim; // 4096
    const int out_dim = (int)php.output_dim;  // 2048

    size_t meta_size = 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false);
    pg.meta.resize(meta_size);
    ggml_init_params ip{ meta_size, pg.meta.data(), true };
    ggml_context * g = ggml_init(ip);

    ggml_cgraph * gf = ggml_new_graph_custom(g, 256, false);

    // Input: (merge_dim, n_merged) = (4096, 256)
    ggml_tensor * x = ggml_new_tensor_2d(g, GGML_TYPE_F32, merge_dim, n_merged);
    ggml_set_name(x, "proj_in");
    ggml_set_input(x);
    pg.input = x;

    // LayerNorm
    ggml_tensor * h = ggml_norm(g, x, 1e-6f);
    h = ggml_mul(g, h, ctx.m.proj.norm_w);
    if (ctx.m.proj.norm_b) h = ggml_add(g, h, ctx.m.proj.norm_b);

    // Linear 4096 → 2048
    h = vlm_mul_mat(ctx, g, ctx.m.proj.fc1_w, h, ctx.prec_vision_mm);
    if (ctx.m.proj.fc1_b) h = ggml_add(g, h, ctx.m.proj.fc1_b);

    // GELU. Upstream mlp1 uses nn.GELU() (exact erf), not tanh approx.
    h = ctx.tok.gelu_erf ? ggml_gelu_erf(g, h) : ggml_gelu(g, h);

    // Linear 2048 → 2048
    h = vlm_mul_mat(ctx, g, ctx.m.proj.fc2_w, h, ctx.prec_vision_mm);
    if (ctx.m.proj.fc2_b) h = ggml_add(g, h, ctx.m.proj.fc2_b);

    ggml_set_name(h, "proj_out");
    ggml_set_output(h);

    ggml_build_forward_expand(gf, h);
    pg.gf = gf;
    pg.gctx = g;
    pg.output = h;
    return pg;
}

// ── KV cache allocation ──────────────────────────────────────────────

bool alloc_kv_cache(context & ctx, int max_seq) {
    const auto & lhp = ctx.m.lhp;
    const int hd = (int)lhp.head_dim;
    const int nkv = (int)lhp.num_key_value_heads;
    const int n_layers = (int)lhp.num_hidden_layers;

    // KV cache: (hd, max_seq, n_kv_heads, n_layers). F16 by default; the
    // strict-F32 path keeps the cache in F32 so decode steps do not requantize
    // K/V.
    const ggml_type kv_type = ctx.kv_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    size_t n_tensors = 2; // k + v
    size_t ctx_size = n_tensors * ggml_tensor_overhead() + 256;
    ggml_init_params ip{ ctx_size, nullptr, /*no_alloc=*/true };
    ctx.kvc.ctx = ggml_init(ip);

    ctx.kvc.k = ggml_new_tensor_4d(ctx.kvc.ctx, kv_type, hd, max_seq, nkv, n_layers);
    ctx.kvc.v = ggml_new_tensor_4d(ctx.kvc.ctx, kv_type, hd, max_seq, nkv, n_layers);
    ggml_set_name(ctx.kvc.k, "kv_k");
    ggml_set_name(ctx.kvc.v, "kv_v");

    // CRISPEMBED_KV_ON_CPU=1 keeps the cache in host RAM (core/kv_cache_opts.h).
    ctx.kvc.buf = ggml_backend_alloc_ctx_tensors(ctx.kvc.ctx,
                                                 core_kv::cache_backend(ctx.backend, ctx.backend_cpu, "internvl2_ocr"));
    if (!ctx.kvc.buf) {
        fprintf(stderr, "internvl2_ocr: KV cache alloc failed (max_seq=%d)\n", max_seq);
        ggml_free(ctx.kvc.ctx);
        ctx.kvc.ctx = nullptr;
        return false;
    }

    // Zero-fill the cache
    ggml_backend_buffer_clear(ctx.kvc.buf, 0);

    ctx.kvc.max_seq = max_seq;
    ctx.kvc.n_past = 0;
    ctx.kvc.allocated = true;

    size_t kv_bytes = ggml_backend_buffer_get_size(ctx.kvc.buf);
    if (ctx.verbosity >= 1) {
        fprintf(stderr, "  KV cache: %d layers, max_seq=%d, %.1f MB\n", n_layers, max_seq,
                (float)kv_bytes / 1024 / 1024);
    }
    return true;
}

void free_kv_cache(context & ctx) {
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

// ── LLM decoder graph ───────────────────────────────────────────────

struct llm_graph {
    ggml_cgraph * gf = nullptr;
    ggml_context * gctx = nullptr;
    ggml_tensor * token_in = nullptr;   // (1, T) int32 token IDs
    ggml_tensor * output = nullptr;     // (D, T) hidden states
    ggml_tensor * logits_out = nullptr; // (V, T) logits
    std::vector<ggml_tensor *> layer_outputs;
};

// Build LLM graph with optional KV cache.
// If kvc is null or unallocated, builds the old uncached graph (for parity testing).
// If kvc is allocated, writes new K/V at n_past, reads [0..n_past+T].
llm_graph build_llm_graph(context & ctx, int n_tokens, int n_past, bool use_kv_cache = false,
                          bool last_token_logits = false) {
    llm_graph lg;
    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int nh = (int)lhp.num_attention_heads;
    const int nkv = (int)lhp.num_key_value_heads;
    const int hd = (int)lhp.head_dim;
    const int inter = (int)lhp.intermediate_size;
    const int V = (int)lhp.vocab_size;
    const int T = n_tokens;
    const int n_layers = (int)lhp.num_hidden_layers;
    const float rms_eps = lhp.rms_norm_eps;
    const int Lk = use_kv_cache ? (n_past + T) : T; // total KV length

    // KV cache path needs ~80 tensors/layer (projections, views, cpy, cont,
    // reshape, repeat for GQA, permute, flash_attn, ffn). Uncached ~50.
    int tensors_per_layer = use_kv_cache ? 80 : 50;
    if (ctx.explicit_attention) {
        const int qchunks = (T + kLlmAttnChunk - 1) / kLlmAttnChunk;
        tensors_per_layer += qchunks * 12 + 16;
    }
    size_t meta_size = (size_t)(n_layers * tensors_per_layer + 300) * ggml_tensor_overhead() +
                       ggml_graph_overhead_custom(32768, false);
    ctx.compute_meta.resize(meta_size);
    ggml_init_params ip{ meta_size, ctx.compute_meta.data(), true };
    ggml_context * g = ggml_init(ip);

    ggml_cgraph * gf = ggml_new_graph_custom(g, 32768, false);

    // Input token IDs
    ggml_tensor * token_in = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(token_in, "token_ids");
    ggml_set_input(token_in);
    lg.token_in = token_in;

    // Token embedding lookup
    ggml_tensor * x = ggml_get_rows(g, ctx.m.embed_tokens, token_in);

    ggml_set_name(x, "llm_embed");
    ggml_set_output(x);

    // Vision-text splicing: replace embeddings at image_token positions
    // with vision encoder output. Uses mask-based splicing:
    //   x = embed * keep_mask + image_patches
    // where keep_mask is 1.0 for text tokens, 0.0 for image positions,
    // and image_patches has vision embeds at image positions, 0 elsewhere.
    ggml_tensor * image_embeds_in = nullptr;
    ggml_tensor * splice_mask = nullptr;
    if (n_past == 0) {
        // Only splice during prefill (n_past == 0)
        image_embeds_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, T);
        ggml_set_name(image_embeds_in, "image_embeds");
        ggml_set_input(image_embeds_in);

        splice_mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, T);
        ggml_set_name(splice_mask, "splice_mask");
        ggml_set_input(splice_mask);

        // x = x * mask + image_embeds * (1 - mask)
        // Simplify: x = x * mask + image_embeds_in
        // where image_embeds_in is already zeroed at text positions
        x = ggml_add(g, ggml_mul(g, x, splice_mask), image_embeds_in);
    }

    // RoPE position IDs
    ggml_tensor * rope_pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(rope_pos, "rope_pos");
    ggml_set_input(rope_pos);

    // Causal mask: (Lk, T) F16 — flash_attn_ext mask shape is (kv_len, q_len)
    // For uncached: (T, T). For cached: (n_past+T, T).
    ggml_tensor * mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, Lk, T);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);

    auto rmsnorm = [&](ggml_tensor * t, ggml_tensor * w) -> ggml_tensor * {
        return ggml_mul(g, ggml_rms_norm(g, t, rms_eps), w);
    };

    for (int i = 0; i < n_layers; i++) {
        auto & ly = ctx.m.llm_layers[i];

        // ── Self-attention ──
        ggml_tensor * h = rmsnorm(x, ly.attn_norm_w);

        // Q/K/V projections (optional bias for Qwen2)
        ggml_tensor * Q = vlm_mul_mat(ctx, g, ly.q_w, h, ctx.prec_llm_mm);
        if (ly.q_b) Q = ggml_add(g, Q, ly.q_b);
        ggml_tensor * K_new = vlm_mul_mat(ctx, g, ly.k_w, h, ctx.prec_llm_mm);
        if (ly.k_b) K_new = ggml_add(g, K_new, ly.k_b);
        ggml_tensor * V_new = vlm_mul_mat(ctx, g, ly.v_w, h, ctx.prec_llm_mm);
        if (ly.v_b) V_new = ggml_add(g, V_new, ly.v_b);

        Q = ggml_reshape_3d(g, Q, hd, nh, T);
        K_new = ggml_reshape_3d(g, K_new, hd, nkv, T);
        V_new = ggml_reshape_3d(g, V_new, hd, nkv, T);

        // Apply RoPE
        Q = ggml_rope_ext(g, Q, rope_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, lhp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        K_new = ggml_rope_ext(g, K_new, rope_pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, lhp.rope_theta, 1.0f, 0.0f, 1.0f,
                              0.0f, 0.0f);

        ggml_tensor *Kfull, *Vfull;

        if (use_kv_cache && ctx.kvc.allocated) {
            // ── Write new K/V into cache at [n_past..n_past+T) ──
            ggml_tensor * K_new_perm = ggml_permute(g, K_new, 0, 2, 1, 3); // (hd, T, nkv)
            ggml_tensor * V_new_perm = ggml_permute(g, V_new, 0, 2, 1, 3);

            // View into cache for this layer at n_past offset
            ggml_tensor * k_view =
                ggml_view_4d(g, ctx.kvc.k, hd, T, nkv, 1, ctx.kvc.k->nb[1], ctx.kvc.k->nb[2], ctx.kvc.k->nb[3],
                             (size_t)i * ctx.kvc.k->nb[3] + (size_t)n_past * ctx.kvc.k->nb[1]);
            ggml_tensor * v_view =
                ggml_view_4d(g, ctx.kvc.v, hd, T, nkv, 1, ctx.kvc.v->nb[1], ctx.kvc.v->nb[2], ctx.kvc.v->nb[3],
                             (size_t)i * ctx.kvc.v->nb[3] + (size_t)n_past * ctx.kvc.v->nb[1]);

            ggml_build_forward_expand(gf, ggml_cpy(g, K_new_perm, k_view));
            ggml_build_forward_expand(gf, ggml_cpy(g, V_new_perm, v_view));

            // ── Read full K/V history [0..n_past+T) ──
            ggml_tensor * k_layer = ggml_view_3d(g, ctx.kvc.k, hd, Lk, nkv, ctx.kvc.k->nb[1], ctx.kvc.k->nb[2],
                                                 (size_t)i * ctx.kvc.k->nb[3]);
            ggml_tensor * v_layer = ggml_view_3d(g, ctx.kvc.v, hd, Lk, nkv, ctx.kvc.v->nb[1], ctx.kvc.v->nb[2],
                                                 (size_t)i * ctx.kvc.v->nb[3]);

            // Cont to make contiguous (F16→F16 copy)
            Kfull = ggml_cont(g, k_layer); // (hd, Lk, nkv)
            Vfull = ggml_cont(g, v_layer);

            // flash_attn_ext handles GQA natively (rk2 = neq2/nek2 broadcast)
            // — no need to ggml_repeat K/V heads to match Q head count
        } else {
            // ── No KV cache: use current K/V directly ──
            // Permute to (hd, T, nkv) for flash_attn — GQA handled internally
            Kfull = ggml_cont(g, ggml_permute(g, K_new, 0, 2, 1, 3));
            Vfull = ggml_cont(g, ggml_permute(g, V_new, 0, 2, 1, 3));
        }

        // ── Attention ──
        // Q: (hd, nh, T) → permute to (hd, T, nh)
        Q = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3));

        float scale = 1.0f / std::sqrt((float)hd);
        ggml_tensor * attn_out;
        if (ctx.explicit_attention) {
            attn_out = manual_attention(ctx, g, Q, Kfull, Vfull, mask, hd, nh, T, scale, kLlmAttnChunk);
        } else {
            attn_out = ggml_flash_attn_ext(g, Q, Kfull, Vfull, mask, scale, 0.0f, 0.0f);
            if (ctx.prec_attention) ggml_prec_set_acc(attn_out, GGML_PREC_F32);
            attn_out = ggml_reshape_2d(g, attn_out, D, T);
        }

        // Output projection
        attn_out = vlm_mul_mat(ctx, g, ly.o_w, attn_out, ctx.prec_llm_mm);

        x = ggml_add(g, x, attn_out);

        // ── SwiGLU FFN ──
        h = rmsnorm(x, ly.ffn_norm_w);
        ggml_tensor * gate = vlm_mul_mat(ctx, g, ly.ffn_gate_w, h, ctx.prec_llm_mm);
        gate = ggml_silu(g, gate);
        ggml_tensor * up = vlm_mul_mat(ctx, g, ly.ffn_up_w, h, ctx.prec_llm_mm);
        ggml_tensor * ffn = ggml_mul(g, gate, up);
        ffn = vlm_mul_mat(ctx, g, ly.ffn_down_w, ffn, ctx.prec_llm_mm);
        x = ggml_add(g, x, ffn);

        char name[64];
        snprintf(name, sizeof(name), "llm_layer_%d", i);
        ggml_set_name(x, name);
        ggml_set_output(x);
        lg.layer_outputs.push_back(x);
    }

    // Final norm
    x = rmsnorm(x, ctx.m.output_norm_w);

    // LM head
    if (ctx.m.lm_head_w) {
        ggml_tensor * lm_in = x;
        if (last_token_logits && T > 1) {
            // Generation prefill needs only the last token's logits. Applying
            // lm_head to all T prompt rows allocated a (V, T) F32 buffer
            // (about 1.1-2.1 GB for 7-13 tile pages) and multiplied every
            // prompt token by the vocabulary matrix. The parity harness keeps
            // last_token_logits=false because it compares every completion
            // position.
            ggml_tensor * x_last = ggml_view_2d(g, x, D, 1, x->nb[1], (size_t)(T - 1) * x->nb[1]);
            lm_in = ggml_cont(g, x_last);
        }
        ggml_tensor * logits = vlm_mul_mat(ctx, g, ctx.m.lm_head_w, lm_in, ctx.prec_llm_mm);
        ggml_set_name(logits, "logits");
        ggml_set_output(logits);
        lg.logits_out = logits;
        ggml_build_forward_expand(gf, logits);
    } else {
        ggml_build_forward_expand(gf, x);
    }

    lg.gf = gf;
    lg.gctx = g;
    lg.output = x;
    return lg;
}

} // anonymous namespace

// ── Public API ───────────────────────────────────────────────────────

static bool configure_precision_mode(context & ctx) {
    const char * env_mode = std::getenv("CRISPEMBED_INTERNVL2_PRECISION_MODE");
    std::string mode = (env_mode && *env_mode) ? env_mode : "";
    if (mode.empty()) {
        mode = core_env::on("CRISPEMBED_INTERNVL2_F32_EXACT") ? "full" : "default";
    }
    ctx.prec_vision_mm = false;
    ctx.prec_llm_mm = false;
    ctx.prec_attention = false;
    ctx.kv_f32 = false;
    if (mode == "default") {
    } else if (mode == "attn") {
        ctx.prec_attention = true;
        ctx.kv_f32 = true;
    } else if (mode == "vision") {
        ctx.prec_vision_mm = true;
    } else if (mode == "vision_attn") {
        ctx.prec_vision_mm = true;
        ctx.prec_attention = true;
        ctx.kv_f32 = true;
    } else if (mode == "llm") {
        ctx.prec_llm_mm = true;
        ctx.prec_attention = true;
        ctx.kv_f32 = true;
    } else if (mode == "matmul") {
        ctx.prec_vision_mm = true;
        ctx.prec_llm_mm = true;
    } else if (mode == "full") {
        ctx.prec_vision_mm = true;
        ctx.prec_llm_mm = true;
        ctx.prec_attention = true;
        ctx.kv_f32 = true;
    } else {
        fprintf(stderr,
                "internvl2_ocr: unknown CRISPEMBED_INTERNVL2_PRECISION_MODE '%s' "
                "(default|attn|vision|vision_attn|llm|matmul|full)\n",
                mode.c_str());
        return false;
    }
    ctx.precision_mode = mode;
    return true;
}

bool load(context & ctx, const char * gguf_path, int n_threads, int verbosity) {
    ctx.n_threads = n_threads;
    ctx.verbosity = verbosity;
    if (!configure_precision_mode(ctx)) return false;

    if (verbosity >= 1) {
        fprintf(stderr, "internvl2_ocr: loading %s\n", gguf_path);
    }

    // Load hparams
    if (!load_hparams(ctx, gguf_path)) {
        fprintf(stderr, "internvl2_ocr: failed to load hparams\n");
        return false;
    }

    if (verbosity >= 1) {
        fprintf(stderr, "  Vision: %uL, %ud, %uH, patch=%u, image=%u\n", ctx.m.vhp.num_hidden_layers,
                ctx.m.vhp.hidden_size, ctx.m.vhp.num_attention_heads, ctx.m.vhp.patch_size, ctx.m.vhp.image_size);
        fprintf(stderr, "  Projector: ratio=%.1f, %u→%u tokens, dim %u→%u\n", ctx.m.php.downsample_ratio,
                ctx.m.vhp.n_patches, ctx.m.php.n_merged_tokens, ctx.m.php.merge_dim, ctx.m.php.output_dim);
        fprintf(stderr, "  LLM: %uL, %ud, %uH/%uKV, inter=%u, vocab=%u\n", ctx.m.lhp.num_hidden_layers,
                ctx.m.lhp.hidden_size, ctx.m.lhp.num_attention_heads, ctx.m.lhp.num_key_value_heads,
                ctx.m.lhp.intermediate_size, ctx.m.lhp.vocab_size);
    }

    // Init backend — prefer GPU when available
    bool force_cpu = (getenv("INTERNVL2_OCR_FORCE_CPU") && atoi(getenv("INTERNVL2_OCR_FORCE_CPU")));
    ctx.backend = force_cpu ? ggml_backend_cpu_init() : crispasr_init_gpu_backend();
    if (!ctx.backend) ctx.backend = ggml_backend_cpu_init();
    if (ggml_backend_is_cpu(ctx.backend)) ggml_backend_cpu_set_n_threads(ctx.backend, n_threads);
    // CPU fallback for scheduler (sched asserts last backend is CPU)
    ctx.backend_cpu = ggml_backend_is_cpu(ctx.backend) ? nullptr : ggml_backend_cpu_init();
    if (ctx.backend_cpu) ggml_backend_cpu_set_n_threads(ctx.backend_cpu, n_threads);

    // Load tensors
    if (!load_tensors(ctx, gguf_path)) {
        fprintf(stderr, "internvl2_ocr: failed to load tensors\n");
        return false;
    }

    // The F16 2B CPU replay isolates exact GELU as the cause of the parity recovery.
    const bool reference_gelu = ctx.tok.reference_25_2b && ggml_backend_is_cpu(ctx.backend) &&
                                !ctx.m.llm_layers.empty() && ctx.m.llm_layers.front().q_w &&
                                ctx.m.llm_layers.front().q_w->type == GGML_TYPE_F16;
    ctx.tok.gelu_erf = reference_gelu ? !core_env::explicitly_off("CRISPEMBED_INTERNVL2_GELU_ERF")
                                      : core_env::on("CRISPEMBED_INTERNVL2_GELU_ERF");

    // Init scheduler — GPU + CPU fallback when available
    std::vector<ggml_backend_t> backends;
    backends.push_back(ctx.backend);
    if (ctx.backend_cpu) backends.push_back(ctx.backend_cpu);
    ctx.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 16384, false, false);
    // Calibration only: no-op unless CRISPEMBED_IMATRIX_OUT is set.
    crispembed_imatrix_install(ctx.sched);

    ctx.bench = core_env::on("CRISPEMBED_INTERNVL2_BENCH");
    {
        const bool is_cpu = ggml_backend_is_cpu(ctx.backend);
        const char * reg = backend_reg_name(ctx.backend);
        const bool is_vulkan = reg && std::strcmp(reg, "Vulkan") == 0;
        // CPU and the fixed Vulkan backend keep F32 through flash_attention
        // itself; CUDA/Metal flash-attention stages K/V as FP16, so use the
        // explicit F32 attention graph there when attention precision F32 is
        // selected.
        ctx.explicit_attention = ctx.prec_attention && !is_cpu && !is_vulkan;
    }

    if (verbosity >= 1) {
        const char * bname = ggml_backend_is_cpu(ctx.backend) ? "CPU" : "GPU";
        fprintf(stderr, "  Ready (%s, %d threads)\n", bname, n_threads);
        if (ctx.precision_mode != "default") {
            fprintf(stderr, "  precision mode: %s (%s)\n", ctx.precision_mode.c_str(),
                    ctx.explicit_attention ? "explicit attention + F32 matmuls/KV" : "backend precision hints");
        }
    }

    if (!ctx.diff_ref_path.empty() && !ctx.diff_ref_handle) {
        auto * ref = new crispembed_diff::Ref();
        if (!ref->load(ctx.diff_ref_path.c_str())) {
            delete ref;
            fprintf(stderr, "internvl2_ocr: failed to load diff reference %s\n", ctx.diff_ref_path.c_str());
            return false;
        }
        ctx.diff_ref_handle = ref;
    }

    return true;
}

void free_(context & ctx) {
    free_kv_cache(ctx);
    crispembed_imatrix_flush(); // no-op unless a calibration run collected statistics
    if (ctx.diff_ref_handle) {
        delete static_cast<crispembed_diff::Ref *>(ctx.diff_ref_handle);
        ctx.diff_ref_handle = nullptr;
    }
    if (ctx.vis_graph_ctx) {
        ggml_free(ctx.vis_graph_ctx);
        ctx.vis_graph_ctx = nullptr;
    }
    ctx.vis_graph_cached = false;
    if (ctx.decode_galloc) {
        ggml_gallocr_free(ctx.decode_galloc);
        ctx.decode_galloc = nullptr;
    }
    if (ctx.sched) {
        ggml_backend_sched_free(ctx.sched);
        ctx.sched = nullptr;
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

bool encode_vision_tile(context & ctx, const float * pixels, vision_result & out) {
    const auto & vhp = ctx.m.vhp;
    const int D = (int)vhp.hidden_size;
    const int P = (int)vhp.patch_size;
    const int n_patches = (int)vhp.n_patches;
    const int n_pos = (int)vhp.n_positions;
    const int patch_flat = 3 * P * P;

    // Extract patches from (3, 448, 448) → (n_patches, 3*P*P)
    int n_ph = (int)vhp.n_patches_per_side;
    int n_pw = n_ph;
    std::vector<float> patches(n_patches * patch_flat);
    int idx = 0;
    for (int ph = 0; ph < n_ph; ph++) {
        for (int pw = 0; pw < n_pw; pw++) {
            for (int c = 0; c < 3; c++) {
                for (int py = 0; py < P; py++) {
                    for (int px = 0; px < P; px++) {
                        int y = ph * P + py;
                        int x = pw * P + px;
                        patches[idx * patch_flat + c * P * P + py * P + px] =
                            pixels[c * vhp.image_size * vhp.image_size + y * vhp.image_size + x];
                    }
                }
            }
            idx++;
        }
    }

    // Build + compute the vision graph FRESH per tile, and free it. Do NOT
    // cache the graph across tiles: encode_vision_tile and project_vision share
    // the same ggml_backend_sched (ctx.sched), and project_vision calls
    // ggml_backend_sched_reset between tiles — which invalidates any allocation
    // (and any reused cgraph) belonging to the vision graph. c714758 cached the
    // built graph + its tensors and reused them across tiles; from the 2nd tile
    // on that read freed/realloc'd scheduler buffers → SIGSEGV/SIGBUS on Metal,
    // non-terminating decode on CUDA (#25). Fresh-build-per-tile is the proven
    // correct path (matches the pre-c714758 behaviour verified by bisection).
    vision_graph vg = build_vision_graph(ctx);

    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, vg.gf, "internvl2_ocr")) {
        fprintf(stderr, "internvl2_ocr: vision graph alloc failed\n");
        ggml_free(vg.gctx);
        return false;
    }

    // Set input and compute
    ggml_backend_tensor_set(vg.pixel_in, patches.data(), 0, n_patches * patch_flat * sizeof(float));
    ggml_backend_sched_graph_compute(ctx.sched, vg.gf);

    // Read output: (D, n_pos)
    out.n_tokens = n_pos;
    out.hidden_dim = D;
    out.hidden = (float *)malloc(n_pos * D * sizeof(float));
    ggml_backend_tensor_get(vg.output, out.hidden, 0, n_pos * D * sizeof(float));

    // Diff comparison if enabled
    if (auto * ref = diff_ref(ctx)) {
        std::string nm;
        ggml_tensor * pe_t = ggml_graph_get_tensor(vg.gf, "vis_patch_embed");
        if (pe_t && diff_pick_name(ctx, "vis_patch_embed", nm)) {
            float * vis_pe = (float *)malloc(n_pos * D * sizeof(float));
            ggml_backend_tensor_get(pe_t, vis_pe, 0, n_pos * D * sizeof(float));
            auto r = ref->compare(nm, vis_pe, n_pos * D);
            printf("  %s: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", nm.c_str(), r.cos_min,
                   r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
            free(vis_pe);
        }

        // Per-layer vision stages: every vis_* tensor is ggml_set_output(), so
        // reading the graph tensor here snapshots the actual block output.
        for (int i = 0; i < (int)ctx.m.vis_blocks.size(); i++) {
            char base[64];
            snprintf(base, sizeof(base), "vis_layer_%d", i);
            if (!diff_pick_name(ctx, base, nm)) continue;
            ggml_tensor * lt = ggml_graph_get_tensor(vg.gf, base);
            if (!lt) continue;
            float * buf = (float *)malloc(n_pos * D * sizeof(float));
            ggml_backend_tensor_get(lt, buf, 0, n_pos * D * sizeof(float));
            auto rl = ref->compare(nm, buf, n_pos * D);
            printf("  %s: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", nm.c_str(), rl.cos_min,
                   rl.cos_global, rl.max_abs, rl.mine_norm, rl.ref_norm, rl.is_pass() ? "PASS" : "FAIL");
            free(buf);
        }
    }

    ggml_free(vg.gctx);
    return true;
}

bool project_vision(context & ctx, const float * vis_hidden, int n_patches, project_result & out) {
    const auto & vhp = ctx.m.vhp;
    const auto & php = ctx.m.php;
    const int n_merged = (int)php.n_merged_tokens;
    const int merge_dim = (int)php.merge_dim;
    const int out_dim = (int)php.output_dim;

    // Pixel unshuffle: (n_patches, D) → (n_merged, merge_dim)
    std::vector<float> unshuffled(n_merged * merge_dim);
    pixel_unshuffle_v2(vis_hidden, unshuffled.data(), (int)vhp.n_patches_per_side, (int)vhp.hidden_size,
                       php.downsample_ratio);

    // The last stage before the projector, and the only one computed on the
    // host — so it separates "the vision encoder drifted" from "the unshuffle
    // reshaped wrongly", which the projector output alone cannot distinguish.
    if (auto * ref = diff_ref(ctx)) {
        std::string nm;
        if (diff_pick_name(ctx, "vis_pixel_unshuffle", nm)) {
            auto ru = ref->compare(nm, unshuffled.data(), n_merged * merge_dim);
            printf("  %s: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", nm.c_str(), ru.cos_min,
                   ru.cos_global, ru.max_abs, ru.mine_norm, ru.ref_norm, ru.is_pass() ? "PASS" : "FAIL");
        }
    }

    // Build and compute projector graph
    proj_graph pg = build_proj_graph(ctx, n_merged);

    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, pg.gf, "internvl2_ocr")) {
        fprintf(stderr, "internvl2_ocr: projector graph alloc failed\n");
        ggml_free(pg.gctx);
        return false;
    }

    ggml_backend_tensor_set(pg.input, unshuffled.data(), 0, n_merged * merge_dim * sizeof(float));

    ggml_backend_sched_graph_compute(ctx.sched, pg.gf);

    out.n_tokens = n_merged;
    out.embed_dim = out_dim;
    out.embeds = (float *)malloc(n_merged * out_dim * sizeof(float));
    ggml_backend_tensor_get(pg.output, out.embeds, 0, n_merged * out_dim * sizeof(float));

    if (auto * ref = diff_ref(ctx)) {
        std::string nm;
        if (diff_pick_name(ctx, "vis_proj_output", nm)) {
            auto r = ref->compare(nm, out.embeds, n_merged * out_dim);
            printf("  %s: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", nm.c_str(), r.cos_min,
                   r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
        }
    }

    ggml_free(pg.gctx);
    return true;
}

bool encode_vision(context & ctx, const float * tiles, int n_tiles, vision_pipeline_result & out) {
    const bool bench = ctx.bench;
    auto t_vis_total = std::chrono::steady_clock::now();

    const auto & vhp = ctx.m.vhp;
    const auto & php = ctx.m.php;
    const int img_size = (int)vhp.image_size;
    const int tile_pixels = 3 * img_size * img_size;
    const int n_merged_per_tile = (int)php.n_merged_tokens;
    const int out_dim = (int)php.output_dim;

    int total_tokens = n_tiles * n_merged_per_tile;
    float * all_embeds = (float *)malloc(total_tokens * out_dim * sizeof(float));

    for (int t = 0; t < n_tiles; t++) {
        ctx.diff_tile_index = t;
        // Encode tile
        vision_result vr;
        if (!encode_vision_tile(ctx, tiles + t * tile_pixels, vr)) {
            free(all_embeds);
            return false;
        }

        // Remove CLS token: skip first row
        const float * no_cls = vr.hidden + vr.hidden_dim; // skip (D,) for CLS
        int n_patches = vr.n_tokens - 1;

        // Project
        project_result pr;
        if (!project_vision(ctx, no_cls, n_patches, pr)) {
            free(vr.hidden);
            free(all_embeds);
            return false;
        }

        // Copy to output buffer
        std::memcpy(all_embeds + t * n_merged_per_tile * out_dim, pr.embeds,
                    n_merged_per_tile * out_dim * sizeof(float));

        free(vr.hidden);
        free(pr.embeds);
    }

    out.image_embeds = all_embeds;
    out.n_image_tokens = total_tokens;
    out.embed_dim = out_dim;
    if (auto * ref = diff_ref(ctx)) {
        if (ref->has("image_embeds")) {
            auto r = ref->compare("image_embeds", out.image_embeds, (size_t)total_tokens * out_dim);
            printf("  image_embeds: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", r.cos_min,
                   r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
        }
    }
    if (bench) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_vis_total)
                      .count();
        fprintf(stderr, "[internvl2-bench] vision_encoder: %lldms\n", (long long)ms);
    }
    return true;
}

bool run_llm_forward(context & ctx, const int32_t * token_ids, int n_tokens, llm_result & out,
                     const image_input * img) {
    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int V = (int)lhp.vocab_size;
    const int T = n_tokens;

    llm_graph lg = build_llm_graph(ctx, T, /*n_past=*/0, /*use_kv_cache=*/false);

    ggml_backend_sched_reset(ctx.sched);
    if (!core_sched::alloc_graph(ctx.sched, lg.gf, "internvl2_ocr")) {
        fprintf(stderr, "internvl2_ocr: LLM graph alloc failed\n");
        ggml_free(lg.gctx);
        return false;
    }

    // Set token IDs
    ggml_backend_tensor_set(lg.token_in, token_ids, 0, T * sizeof(int32_t));

    // Set position IDs: sequential 0..T-1
    std::vector<int32_t> pos_ids(T);
    for (int i = 0; i < T; i++) pos_ids[i] = i;
    ggml_tensor * rope_pos = ggml_graph_get_tensor(lg.gf, "rope_pos");
    if (rope_pos) {
        ggml_backend_tensor_set(rope_pos, pos_ids.data(), 0, T * sizeof(int32_t));
    }

    // Set causal mask: upper triangular = -inf (F16)
    std::vector<ggml_fp16_t> mask_data(T * T);
    for (int i = 0; i < T; i++) {
        for (int j = 0; j < T; j++) {
            mask_data[i * T + j] = ggml_fp32_to_fp16((j > i) ? -INFINITY : 0.0f);
        }
    }
    ggml_tensor * mask = ggml_graph_get_tensor(lg.gf, "causal_mask");
    if (mask) {
        ggml_backend_tensor_set(mask, mask_data.data(), 0, T * T * sizeof(ggml_fp16_t));
    }

    // Set splice inputs: identity when no image is supplied; otherwise place
    // each vision token at the matching <IMG_CONTEXT> position and zero the
    // token-embedding contribution there (x = x * mask + image_embeds).
    ggml_tensor * splice_m = ggml_graph_get_tensor(lg.gf, "splice_mask");
    ggml_tensor * img_e = ggml_graph_get_tensor(lg.gf, "image_embeds");
    if (splice_m || img_e) {
        std::vector<float> mask_buf((size_t)D * T, 1.0f);
        std::vector<float> img_buf((size_t)D * T, 0.0f);
        if (img && img->image_embeds && img->n_image_tokens > 0) {
            int img_idx = 0;
            const int img_tok = (int)ctx.m.lhp.image_token_id;
            for (int t = 0; t < T && img_idx < img->n_image_tokens; t++) {
                if (token_ids[t] != img_tok) continue;
                std::memcpy(img_buf.data() + (size_t)t * D, img->image_embeds + (size_t)img_idx * D,
                            (size_t)D * sizeof(float));
                for (int d = 0; d < D; d++) mask_buf[(size_t)t * D + d] = 0.0f;
                img_idx++;
            }
        }
        if (splice_m) ggml_backend_tensor_set(splice_m, mask_buf.data(), 0, (size_t)D * T * sizeof(float));
        if (img_e) ggml_backend_tensor_set(img_e, img_buf.data(), 0, (size_t)D * T * sizeof(float));
    }

    // Compute
    ggml_backend_sched_graph_compute(ctx.sched, lg.gf);

    // Read output
    out.n_tokens = T;
    out.hidden_dim = D;
    out.hidden = (float *)malloc(T * D * sizeof(float));
    ggml_backend_tensor_get(lg.output, out.hidden, 0, T * D * sizeof(float));

    if (lg.logits_out) {
        out.vocab_size = V;
        out.logits = (float *)malloc(T * V * sizeof(float));
        ggml_backend_tensor_get(lg.logits_out, out.logits, 0, T * V * sizeof(float));
    }

    // Diff comparison
    if (auto * ref = diff_ref(ctx)) {
        // Compare embedding (pre-splice token embedding).
        {
            float * buf = (float *)malloc(T * D * sizeof(float));
            ggml_tensor * e = ggml_graph_get_tensor(lg.gf, "llm_embed");
            if (e && ref->has("llm_embed")) {
                ggml_backend_tensor_get(e, buf, 0, T * D * sizeof(float));
                auto r = ref->compare("llm_embed", buf, T * D);
                printf("  llm_embed: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", r.cos_min,
                       r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
            }
            free(buf);
        }
        for (size_t i = 0; i < lg.layer_outputs.size(); i++) {
            char name[64];
            snprintf(name, sizeof(name), "llm_layer_%zu", i);
            if (!ref->has(name)) continue;
            float * buf = (float *)malloc(T * D * sizeof(float));
            ggml_backend_tensor_get(lg.layer_outputs[i], buf, 0, T * D * sizeof(float));
            auto r = ref->compare(name, buf, T * D);
            printf("  %s: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", name, r.cos_min,
                   r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
            free(buf);
        }
        if (ref->has("llm_output_norm")) {
            auto r = ref->compare("llm_output_norm", out.hidden, T * D);
            printf("  llm_output_norm: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", r.cos_min,
                   r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
        }
        if (out.logits && ref->has("llm_logits")) {
            // The reference stores only the last C positions (the generation
            // prefix); compare those rows against the native full-sequence
            // logits. C is the slow axis in the GGUF shape [V, C].
            auto sh = ref->shape("llm_logits");
            const int rows = sh.size() >= 2 ? (int)sh[1] : 1;
            if (rows > 0 && rows <= T) {
                const float * mine = out.logits + (size_t)(T - rows) * V;
                auto r = ref->compare("llm_logits", mine, (size_t)rows * V);
                printf("  llm_logits: cos_min=%.6f cos_glob=%.6f max_abs=%.6f |mine|=%.4f |ref|=%.4f %s\n", r.cos_min,
                       r.cos_global, r.max_abs, r.mine_norm, r.ref_norm, r.is_pass() ? "PASS" : "FAIL");
            }
        }
    }

    ggml_free(lg.gctx);
    return true;
}

// Helper: run a single LLM forward step with KV cache.
// Returns logits for the last token only (V floats).
// Splice data for vision-text interleaving during prefill.
struct splice_data {
    const float * image_embeds = nullptr; // (D, n_image_tokens)
    int n_image_tokens = 0;
    // Map: for each token position, if it's an image token, the index
    // into image_embeds; else -1.
    const int * token_to_image = nullptr; // (n_tokens,)
};

static bool run_cached_step(context & ctx, const int32_t * token_ids, int n_tokens, int n_past,
                            std::vector<float> & last_logits_out, const splice_data * splice = nullptr) {
    const auto & lhp = ctx.m.lhp;
    const int D = (int)lhp.hidden_size;
    const int V = (int)lhp.vocab_size;
    const int T = n_tokens;
    const int Lk = n_past + T;

    // INTERNVL2_DECODE_CACHE=1: reserve a dedicated gallocr once for the
    // max-length decode graph and compute sched-free — the decode graph is
    // single-backend and its node count is constant per step, so every per-step
    // ggml_gallocr_alloc_graph takes the no-realloc fast path (skips the sched's
    // split_graph). Output-identical. Same trick as got_ocr.
    // Cache DECODE steps only (n_past > 0). Prefill (n_past == 0) has a different
    // graph shape (image splice) and stays on the sched.
    static const bool use_cache = core_env::on("INTERNVL2_DECODE_CACHE");
    const bool cache_this = use_cache && n_past > 0;
    if (cache_this && !ctx.decode_galloc) {
        ctx.decode_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx.backend));
        llm_graph rg = build_llm_graph(ctx, 1, ctx.kvc.max_seq - 1, /*use_kv_cache=*/true,
                                       /*last_token_logits=*/true);
        bool reserved = ggml_gallocr_reserve(ctx.decode_galloc, rg.gf);
        ggml_free(rg.gctx);
        if (!reserved) {
            fprintf(stderr, "internvl2_ocr: decode gallocr reserve failed; using sched\n");
            ggml_gallocr_free(ctx.decode_galloc);
            ctx.decode_galloc = nullptr;
        } else {
            fprintf(stderr, "internvl2_ocr: decode-step graph cache active (reserved at max_seq=%d)\n",
                    ctx.kvc.max_seq);
        }
    }
    const bool cache_active = cache_this && ctx.decode_galloc;

    llm_graph lg = build_llm_graph(ctx, T, n_past, /*use_kv_cache=*/true, /*last_token_logits=*/true);

    if (cache_active) {
        if (!ggml_gallocr_alloc_graph(ctx.decode_galloc, lg.gf)) {
            fprintf(stderr, "internvl2_ocr: cached step gallocr alloc failed\n");
            ggml_free(lg.gctx);
            return false;
        }
    } else {
        ggml_backend_sched_reset(ctx.sched);
        if (!ggml_backend_sched_alloc_graph(ctx.sched, lg.gf)) {
            fprintf(stderr, "internvl2_ocr: cached step graph alloc failed\n");
            ggml_free(lg.gctx);
            return false;
        }
    }

    // Set token IDs
    ggml_backend_tensor_set(lg.token_in, token_ids, 0, T * sizeof(int32_t));

    // Set position IDs: [n_past, n_past+1, ..., n_past+T-1]
    std::vector<int32_t> pos_ids(T);
    for (int i = 0; i < T; i++) pos_ids[i] = n_past + i;
    ggml_tensor * rope_pos = ggml_graph_get_tensor(lg.gf, "rope_pos");
    if (rope_pos) {
        ggml_backend_tensor_set(rope_pos, pos_ids.data(), 0, T * sizeof(int32_t));
    }

    // Set causal mask: (Lk, T) — each new token attends to all past + self
    // Row i (query at position n_past+i) can attend to positions [0..n_past+i]
    std::vector<ggml_fp16_t> mask_data((size_t)Lk * T);
    for (int qi = 0; qi < T; qi++) {
        int q_pos = n_past + qi;
        for (int ki = 0; ki < Lk; ki++) {
            mask_data[(size_t)qi * Lk + ki] = ggml_fp32_to_fp16((ki > q_pos) ? -INFINITY : 0.0f);
        }
    }
    ggml_tensor * mask = ggml_graph_get_tensor(lg.gf, "causal_mask");
    if (mask) {
        ggml_backend_tensor_set(mask, mask_data.data(), 0, (size_t)Lk * T * sizeof(ggml_fp16_t));
    }

    // Set vision splice inputs (only during prefill, n_past == 0)
    if (splice && n_past == 0) {
        const int D = (int)ctx.m.lhp.hidden_size;

        // Build image_embeds tensor: (D, T) with vision embeds at image positions
        std::vector<float> img_data((size_t)D * T, 0.0f);
        // Build keep_mask: (D, T) with 1.0 for text, 0.0 for image
        std::vector<float> mask_f((size_t)D * T, 1.0f);

        if (splice->token_to_image) {
            for (int t = 0; t < T; t++) {
                int img_idx = splice->token_to_image[t];
                if (img_idx >= 0 && img_idx < splice->n_image_tokens) {
                    // This position is an image token
                    for (int d = 0; d < D; d++) {
                        img_data[(size_t)t * D + d] = splice->image_embeds[(size_t)img_idx * D + d];
                        mask_f[(size_t)t * D + d] = 0.0f;
                    }
                }
            }
        }

        ggml_tensor * img_t = ggml_graph_get_tensor(lg.gf, "image_embeds");
        ggml_tensor * mask_t = ggml_graph_get_tensor(lg.gf, "splice_mask");
        if (img_t) {
            ggml_backend_tensor_set(img_t, img_data.data(), 0, (size_t)D * T * sizeof(float));
        }
        if (mask_t) {
            ggml_backend_tensor_set(mask_t, mask_f.data(), 0, (size_t)D * T * sizeof(float));
        }
    } else if (n_past == 0) {
        // No splice data, but graph has splice inputs — fill with identity
        const int D = (int)ctx.m.lhp.hidden_size;
        ggml_tensor * img_t = ggml_graph_get_tensor(lg.gf, "image_embeds");
        ggml_tensor * mask_t = ggml_graph_get_tensor(lg.gf, "splice_mask");
        if (img_t) {
            std::vector<float> zeros((size_t)D * T, 0.0f);
            ggml_backend_tensor_set(img_t, zeros.data(), 0, (size_t)D * T * sizeof(float));
        }
        if (mask_t) {
            std::vector<float> ones((size_t)D * T, 1.0f);
            ggml_backend_tensor_set(mask_t, ones.data(), 0, (size_t)D * T * sizeof(float));
        }
    }

    // Compute
    if (cache_active) {
        ggml_backend_graph_compute(ctx.backend, lg.gf);
    } else {
        ggml_backend_sched_graph_compute(ctx.sched, lg.gf);
    }

    // Read logits for the last token only (the graph may contain one row).
    if (lg.logits_out) {
        last_logits_out.resize(V);
        const int rows = (int)lg.logits_out->ne[1];
        ggml_backend_tensor_get(lg.logits_out, last_logits_out.data(), (size_t)(rows - 1) * V * sizeof(float),
                                V * sizeof(float));
    }

    ggml_free(lg.gctx);
    return true;
}

// Greedy argmax with no-repeat-ngram blocking. Greedy decoding on repetitive
// document text degenerates into loops ("...Two co Two co Two co..."); banning
// any token that would complete an already-seen n-gram of size `ngram` breaks
// those loops deterministically without needing sampling. ngram <= 1 disables.
// Shared implementation: core/no_repeat_ngram.h (hermetically tested; also
// used by qwen2vl_ocr.cpp and deepseek_ocr2.cpp).
using core_decode::argmax_no_repeat_ngram;

bool generate(context & ctx, const float * image_embeds, int n_image_tokens, int embed_dim,
              const int32_t * prompt_token_ids, int n_prompt_tokens, int max_new_tokens, generate_result & out) {
    const auto & lhp = ctx.m.lhp;
    const int V = (int)lhp.vocab_size;
    const int eos_id = (int)lhp.eos_token_id;
    const int im_end_id = ctx.tok.im_end_id;
    max_new_tokens = core_decode::clamp_new_tokens(max_new_tokens, (int)lhp.max_position_embeddings, n_prompt_tokens,
                                                   "internvl2_ocr");
    if (max_new_tokens <= 0) return false;
    const int max_seq = n_prompt_tokens + max_new_tokens + 16;

    // Allocate KV cache if needed
    if (!ctx.kvc.allocated || ctx.kvc.max_seq < max_seq) {
        free_kv_cache(ctx);
        if (!alloc_kv_cache(ctx, max_seq)) {
            fprintf(stderr, "internvl2_ocr: KV cache alloc failed\n");
            return false;
        }
    }
    ctx.kvc.n_past = 0; // reset for new generation

    // Build splice mapping if we have image embeddings
    splice_data sd = {};
    std::vector<int> token_to_image;
    if (image_embeds && n_image_tokens > 0) {
        sd.image_embeds = image_embeds;
        sd.n_image_tokens = n_image_tokens;
        // Build token→image mapping: find image_token_id positions in prompt
        int img_idx = 0;
        token_to_image.resize(n_prompt_tokens, -1);
        int img_token_id = (int)lhp.image_token_id;
        for (int t = 0; t < n_prompt_tokens && img_idx < n_image_tokens; t++) {
            if (prompt_token_ids[t] == img_token_id) {
                token_to_image[t] = img_idx++;
            }
        }
        sd.token_to_image = token_to_image.data();
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  Spliced %d image tokens into %d prompt tokens\n", img_idx, n_prompt_tokens);
        }
    }

    const bool bench = ctx.bench;
    auto t_gen_total = std::chrono::steady_clock::now();

    // ── Prefill: process all prompt tokens at once ──
    auto t_prefill = std::chrono::steady_clock::now();
    std::vector<float> logits;
    const splice_data * sd_ptr = (image_embeds && n_image_tokens > 0) ? &sd : nullptr;
    if (!run_cached_step(ctx, prompt_token_ids, n_prompt_tokens, 0, logits, sd_ptr)) {
        fprintf(stderr, "internvl2_ocr: prefill failed\n");
        return false;
    }
    ctx.kvc.n_past = n_prompt_tokens;
    if (bench) {
        auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_prefill).count();
        fprintf(stderr, "[internvl2-bench] prefill: %lldms\n", (long long)ms);
    }

    // The pinned InternVL2-1B chat reference uses greedy decoding without
    // no-repeat n-gram blocking. The existing policy suppresses valid repeated
    // trigrams as well as loops, so compare those decoding policies separately.
    out.token_confidences.clear();
    const bool reference = ctx.tok.reference_1b || ctx.tok.reference_25_2b;
    const bool greedy = reference ? !core_env::explicitly_off("CRISPEMBED_INTERNVL2_GREEDY")
                                  : core_env::on("CRISPEMBED_INTERNVL2_GREEDY");
    const int no_repeat_ngram = greedy ? 0 : 3;
    int best_id = argmax_no_repeat_ngram(logits.data(), V, out.token_ids, no_repeat_ngram);
    float best_score = logits[best_id];

    // Confidence: numerically-stable softmax for winning token
    {
        float max_l = best_score;
        float sum_exp = 0.0f;
        for (int v = 0; v < V; v++) sum_exp += expf(logits[v] - max_l);
        out.token_confidences.push_back(expf(best_score - max_l) / sum_exp);
    }

    out.token_ids.push_back(best_id);
    if (ctx.verbosity >= 1) {
        fprintf(stderr, "  gen[0]: token=%d score=%.2f (prefill %d tokens)\n", best_id, best_score, n_prompt_tokens);
    }
    if (ctx.tok.is_stop(best_id)) {
        out.text = ctx.tok.decode(out.token_ids);
        return true;
    }

    // ── Decode: one token at a time with KV cache ──
    long long decode_total_ms = 0;
    int decode_steps = 0;
    core_decode::repetition_guard repeat_guard;
    repeat_guard.push(best_id);
    for (int gen = 1; gen < max_new_tokens; gen++) {
        auto t_step = std::chrono::steady_clock::now();
        int32_t next_token = best_id;

        if (!run_cached_step(ctx, &next_token, 1, ctx.kvc.n_past, logits)) {
            fprintf(stderr, "internvl2_ocr: decode step %d failed\n", gen);
            return false;
        }
        ctx.kvc.n_past += 1;
        if (bench) {
            auto step_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_step)
                    .count();
            decode_total_ms += step_ms;
            decode_steps++;
            fprintf(stderr, "[internvl2-bench] decode_step[%d]: %lldms\n", gen, (long long)step_ms);
        }

        best_id = argmax_no_repeat_ngram(logits.data(), V, out.token_ids, no_repeat_ngram);
        best_score = logits[best_id];

        {
            float max_l = best_score;
            float sum_exp = 0.0f;
            for (int v = 0; v < V; v++) sum_exp += expf(logits[v] - max_l);
            out.token_confidences.push_back(expf(best_score - max_l) / sum_exp);
        }

        out.token_ids.push_back(best_id);
        if (ctx.verbosity >= 1) {
            fprintf(stderr, "  gen[%d]: token=%d score=%.2f\n", gen, best_id, best_score);
        }
        if (ctx.tok.is_stop(best_id)) break;
        if (repeat_guard.push(best_id)) {
            core_decode::report_repetition_stop("internvl2_ocr", repeat_guard, (int)out.token_ids.size());
            break;
        }
    }

    // Decode generated tokens to text
    out.text = ctx.tok.decode(out.token_ids);
    if (bench) {
        fprintf(stderr, "[internvl2-bench] decode_total: %lldms (%d steps)\n", decode_total_ms, decode_steps);
        auto total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_gen_total)
                .count();
        fprintf(stderr, "[internvl2-bench] total: %lldms\n", (long long)total_ms);
    }
    return true;
}

} // namespace internvl2_ocr

// ── C ABI wrappers ───────────────────────────────────────────────────

struct internvl2_ocr_context {
    internvl2_ocr::context ctx;
    std::string last_text;
    // "OCR this image." is too terse an instruction for these general-purpose
    // VLMs: H2OVL answered it with an accurate DESCRIPTION ("The image presents
    // a page from a book, specifically page 36...") rather than a
    // transcription. Upstream's own examples are all explicit imperatives
    // ("Extract the details from the form image and structure them into..."),
    // and qwen2vl_ocr already had to make exactly this change for the same
    // reason. Same phrasing here, so the two engines behave alike under --ocr.
    std::string prompt = internvl2_ocr::kDefaultOcrPrompt;
    int max_tokens = 512;
    std::vector<float> char_confidences;
};

internvl2_ocr_context * internvl2_ocr_init(const char * model_path, int n_threads) {
    auto * c = new internvl2_ocr_context();
    if (!internvl2_ocr::load(c->ctx, model_path, n_threads, 1)) {
        delete c;
        return nullptr;
    }
    // Overridable so prompt behaviour can be bisected without a rebuild. These
    // models are sharply phrasing-sensitive: the same page yields a 1109-char
    // description, a verbatim transcription, or an immediate <|end|> depending
    // only on the instruction, and that is only findable by trying.
    if (const char * pe = getenv("CRISPEMBED_INTERNVL2_PROMPT")) c->prompt = pe;
    return c;
}

void internvl2_ocr_free(internvl2_ocr_context * ctx) {
    if (ctx) {
        internvl2_ocr::free_(ctx->ctx);
        delete ctx;
    }
}

void internvl2_ocr_set_prompt(internvl2_ocr_context * ctx, const char * prompt) {
    if (ctx && prompt) ctx->prompt = prompt;
}

const char * internvl2_ocr_get_prompt(const internvl2_ocr_context * ctx) {
    return ctx ? ctx->prompt.c_str() : nullptr;
}

void internvl2_ocr_set_max_tokens(internvl2_ocr_context * ctx, int max_tokens) {
    if (ctx) ctx->max_tokens = max_tokens;
}

extern "C" int internvl2_ocr_get_max_tokens(const internvl2_ocr_context * ctx) {
    return ctx ? ctx->max_tokens : 0;
}

const char * internvl2_ocr_recognize_raw(internvl2_ocr_context * ctx, const uint8_t * pixel_bytes, int width,
                                         int height, int channels, int * out_len) {
    if (!ctx || !pixel_bytes) {
        if (out_len) *out_len = 0;
        return "";
    }

    // Use proper dynamic tiling preprocessor from image_preprocess.cpp
    const auto & vhp = ctx->ctx.m.vhp;
    image_preproc::internvl_config cfg;
    const auto & lhp_cfg = ctx->ctx.m.lhp;
    cfg.image_size = (int)vhp.image_size; // 448
    // Honour the model's own declared limits. These were hardcoded to 1/12,
    // which silently overrode the GGUF: H2OVL declares max_dynamic_patch=6, so
    // a page was tiled with a grid the model was never trained on. Harmless-
    // looking for single-scale models whose chosen grid happens to fall below
    // 12, but MSAC derives its second grid from the first, so the extra
    // headroom changed the whole stack (19 tiles where the reference gives 13).
    cfg.min_dynamic_patch = (int)std::max(1u, lhp_cfg.min_dynamic_patch);
    cfg.max_dynamic_patch = (int)std::max(cfg.min_dynamic_patch, (int)lhp_cfg.max_dynamic_patch);
    // Allow runtime override for CPU-friendly inference (fewer tiles = faster)
    const char * mp = getenv("CRISPEMBED_INTERNVL2_MAX_PIXELS");
    if (!mp) mp = getenv("CRISPEMBED_MAX_PIXELS");
    if (mp) {
        int max_px = atoi(mp);
        int tile_px = cfg.image_size * cfg.image_size; // 448*448 = 200704
        int max_tiles = std::max(1, max_px / tile_px);
        cfg.max_dynamic_patch = std::min(cfg.max_dynamic_patch, max_tiles);
    }
    // Fit the tile count to the GPU's free memory (core/vlm_fit.h); the
    // thumbnail tile is counted as one more.
    {
        auto & in = ctx->ctx;
        const auto & lh = in.m.lhp;
        const double tile_px = (double)cfg.image_size * cfg.image_size;
        const int kv_dim = (int)(lh.head_dim * lh.num_key_value_heads);
        core_vlm_fit::cost c;
        c.pixels_per_patch = tile_px / std::max(1u, vhp.n_patches);
        c.pixels_per_token = tile_px / std::max(1u, in.m.php.n_merged_tokens);
        c.encoder_per_patch = core_vlm_fit::encoder_bytes_per_patch((int)vhp.hidden_size, (int)vhp.intermediate_size);
        c.decoder_per_token = core_vlm_fit::decoder_bytes_per_token((int)lh.num_hidden_layers, kv_dim, 2,
                                                                    (int)lh.hidden_size, (int)lh.intermediate_size);
        c.kv_per_token = 2.0 * lh.num_hidden_layers * kv_dim * 2;
        c.fixed_tokens = 64.0 + ctx->max_tokens;
        size_t reusable = in.sched ? ggml_backend_sched_get_buffer_size(in.sched, in.backend) : 0;
        if (in.kvc.buf) reusable += ggml_backend_buffer_get_size(in.kvc.buf);
        const long long tiles_px = (long long)((cfg.max_dynamic_patch + 1) * tile_px);
        const long long fitted = core_vlm_fit::fit_and_report("internvl2_ocr", c, tiles_px, (long long)(2 * tile_px),
                                                              core_vlm_fit::device_budget(in.backend, reusable));
        if (fitted < tiles_px)
            cfg.max_dynamic_patch = std::max(1, std::min(cfg.max_dynamic_patch, (int)(fitted / tile_px) - 1));
        cfg.min_dynamic_patch = std::min(cfg.min_dynamic_patch, cfg.max_dynamic_patch);
    }
    const bool reference_resize = (ctx->ctx.tok.reference_1b || ctx->ctx.tok.reference_25_2b)
                                      ? !core_env::explicitly_off("CRISPEMBED_INTERNVL2_PIL_RESIZE")
                                      : core_env::on("CRISPEMBED_INTERNVL2_PIL_RESIZE");
    cfg.reference_resize = !lhp_cfg.use_msac && reference_resize;
    cfg.use_thumbnail = !cfg.reference_resize || lhp_cfg.use_thumbnail;
    for (int i = 0; i < 3; i++) {
        cfg.mean[i] = vhp.image_mean[i];
        cfg.std[i] = vhp.image_std[i];
    }

    image_preproc::internvl_result pp;
    const bool msac = ctx->ctx.m.lhp.use_msac;
    const bool pp_ok = msac ? image_preproc::preprocess_internvl_msac_rgb(pixel_bytes, height, width, channels, cfg, pp)
                            : image_preproc::preprocess_internvl_rgb(pixel_bytes, height, width, channels, cfg, pp);
    if (!pp_ok) {
        fprintf(stderr, "internvl2_ocr: image preprocessing failed%s\n",
                msac ? " (MSAC: no admissible second-scale grid for this image)" : "");
        if (out_len) *out_len = 0;
        return "";
    }

    if (msac) fprintf(stderr, "internvl2_ocr: MSAC two-scale tiling\n");
    fprintf(stderr, "internvl2_ocr: %dx%d → %d tiles (%dx%d grid, %dpx)\n", width, height, pp.n_tiles, pp.grid_rows,
            pp.grid_cols, pp.tile_size);

    // Encode vision with all tiles (dynamic tiling + optional thumbnail)
    internvl2_ocr::vision_pipeline_result vpr;
    if (!internvl2_ocr::encode_vision(ctx->ctx, pp.tiles.data(), pp.n_tiles, vpr)) {
        if (out_len) *out_len = 0;
        return "";
    }

    // Build prompt tokens using proper tokenizer
    int n_img_tokens = vpr.n_image_tokens;
    std::vector<int32_t> prompt_tokens = ctx->ctx.tok.build_prompt(ctx->prompt, n_img_tokens);

    // Generate
    internvl2_ocr::generate_result gen;
    bool ok = internvl2_ocr::generate(ctx->ctx, vpr.image_embeds, vpr.n_image_tokens, vpr.embed_dim,
                                      prompt_tokens.data(), (int)prompt_tokens.size(), ctx->max_tokens, gen);

    free(vpr.image_embeds);

    if (!ok) {
        if (out_len) *out_len = 0;
        return "";
    }

    ctx->last_text = ctx->ctx.tok.decode(gen.token_ids);
    ctx->char_confidences = std::move(gen.token_confidences);

    if (out_len) *out_len = (int)ctx->last_text.size();
    return ctx->last_text.c_str();
}

const char * internvl2_ocr_recognize(internvl2_ocr_context * ctx, const float * pixels, int width, int height,
                                     int * out_len) {
    // Convert grayscale float to RGB uint8 and delegate
    if (!ctx || !pixels) {
        if (out_len) *out_len = 0;
        return "";
    }
    std::vector<uint8_t> rgb(width * height * 3);
    for (int i = 0; i < width * height; i++) {
        uint8_t v = (uint8_t)std::min(255.0f, std::max(0.0f, pixels[i] * 255.0f));
        rgb[i * 3 + 0] = v;
        rgb[i * 3 + 1] = v;
        rgb[i * 3 + 2] = v;
    }
    return internvl2_ocr_recognize_raw(ctx, rgb.data(), width, height, 3, out_len);
}

const float * internvl2_ocr_confidences(const internvl2_ocr_context * ctx, int * n_tokens) {
    if (!ctx || ctx->char_confidences.empty()) {
        if (n_tokens) *n_tokens = 0;
        return nullptr;
    }
    if (n_tokens) *n_tokens = (int)ctx->char_confidences.size();
    return ctx->char_confidences.data();
}

float internvl2_ocr_mean_confidence(const internvl2_ocr_context * ctx) {
    if (!ctx || ctx->char_confidences.empty()) return 0.0f;
    double sum = 0;
    for (float c : ctx->char_confidences) sum += c;
    return (float)(sum / ctx->char_confidences.size());
}
