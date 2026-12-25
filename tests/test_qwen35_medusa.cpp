#include "qwen35_decoder.h"
#include "qwen35_frontend.h"
#include "qwen35_graph_kv_decoder.h"
#include "qwen35_ocr.h"
#include "qwen35_ocr_gpu.h"
#include "qwen35_vision.h"
#include "core/bpe.h"
#include "core/clean_exit.h"
#include "core/lighton4b_release_fence.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

void fill_det(ggml_tensor * t, uint32_t seed, float scale) {
    const int64_t n = ggml_nelements(t);
    auto * dst = static_cast<float *>(t->data);
    uint32_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = float((s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        dst[i] = u * scale;
    }
}

bool test_grouped_gdn_parity() {
    set_env("CRISPEMBED_QWEN35_OCR", "1");
    set_env("CRISPEMBED_MEDUSA_HTR", "1");
    set_env("CRISPEMBED_QWEN35_OCR_GPU", "1");

    // 2-layer hybrid decoder with grouped GDN (key_heads=2, value_heads=4, head_dim=16)
    // and full gated attention (query_heads=4, kv_heads=2, head_dim=16, rotary_dim=8).
    constexpr int D = 64, FFN = 128, V = 64;
    constexpr int QH = 4, KVH = 2, HD = 16;
    constexpr int LKH = 2, LVH = 4, LHD = 16, K = 4;
    constexpr int LIN_CH = (2 * LKH + LVH) * LHD; // (4 + 4) * 16 = 128
    constexpr int LIN_V = LVH * LHD;              // 64

    // Tiny vision weights (1 layer) so ggml_pipeline::init succeeds too.
    constexpr int VW = 32, VH = 2, VFFN = 64, VP = 32;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return false;
    ggml_context * ctx = ggml_init({ 256 * ggml_tensor_overhead(), nullptr, true });
    if (!ctx) return false;

    auto mk1 = [&](int64_t a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
    auto mk2 = [&](int64_t a, int64_t b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    auto mk3 = [&](int64_t a, int64_t b, int64_t c) { return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c); };

    qwen35_ocr::decoder_weights dw;
    dw.embedding = mk2(D, V);
    dw.head = dw.embedding;
    dw.norm = mk1(D);

    // Layer 0: grouped GDN (2 key heads -> 4 value heads)
    qwen35_ocr::decoder_layer_weights l0;
    l0.full_attention = false;
    l0.input_norm = mk1(D);
    l0.post_norm = mk1(D);
    l0.gate = mk2(D, FFN);
    l0.up = mk2(D, FFN);
    l0.down = mk2(FFN, D);
    l0.linear.qkv = mk2(D, LIN_CH);
    l0.linear.z = mk2(D, LIN_V);
    l0.linear.a = mk2(D, LVH);
    l0.linear.b = mk2(D, LVH);
    l0.linear.out = mk2(LIN_V, D);
    l0.linear.conv = mk3(K, 1, LIN_CH);
    l0.linear.a_log = mk1(LVH);
    l0.linear.dt_bias = mk1(LVH);
    l0.linear.norm = mk1(LHD);
    dw.layers.push_back(l0);

    // Layer 1: full gated attention with mRoPE
    qwen35_ocr::decoder_layer_weights l1;
    l1.full_attention = true;
    l1.input_norm = mk1(D);
    l1.post_norm = mk1(D);
    l1.gate = mk2(D, FFN);
    l1.up = mk2(D, FFN);
    l1.down = mk2(FFN, D);
    l1.attention.q = mk2(D, 2 * QH * HD);
    l1.attention.k = mk2(D, KVH * HD);
    l1.attention.v = mk2(D, KVH * HD);
    l1.attention.out = mk2(QH * HD, D);
    l1.attention.q_norm = mk1(HD);
    l1.attention.k_norm = mk1(HD);
    dw.layers.push_back(l1);

    qwen35_ocr::vision_weights vw;
    vw.patch = mk2(VP, VW);
    vw.patch_bias = mk1(VW);
    vw.position = mk2(VW, 16);
    vw.merger_norm = mk1(VW);
    vw.merger_norm_bias = mk1(VW);
    vw.merger_up = mk2(VW * 4, VW * 4);
    vw.merger_up_bias = mk1(VW * 4);
    vw.merger_down = mk2(VW * 4, D);
    vw.merger_down_bias = mk1(D);
    vw.layers.push_back({ mk1(VW), mk1(VW), mk1(VW), mk1(VW), mk2(VW, 3 * VW), mk1(3 * VW), mk2(VW, VW), mk1(VW),
                          mk2(VW, VFFN), mk1(VFFN), mk2(VFFN, VW), mk1(VW) });

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) return false;

    uint32_t seed = 42;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        fill_det(t, seed += 17, 0.12f);
    }

    qwen35_ocr::attention_config ac;
    ac.query_heads = QH;
    ac.kv_heads = KVH;
    ac.head_dim = HD;
    ac.rotary_dim = 8;
    ac.mrope_section[0] = 2;
    ac.mrope_section[1] = 1;
    ac.mrope_section[2] = 1;
    ac.theta = 10000000.0f;
    ac.eps = 1e-6f;

    qwen35_ocr::vision_config vc;
    vc.width = VW;
    vc.heads = VH;
    vc.intermediate = VFFN;
    vc.output = D;
    vc.patch_width = VP;
    vc.merge = 2;
    vc.position_side = 4;

    qwen35_ocr::graph_kv_decoder gkv;
    if (!gkv.init(dw, ac, cpu, 64, true, "native")) {
        std::fprintf(stderr, "FAIL: graph_kv_decoder::init failed for grouped GDN\n");
        return false;
    }
    qwen35_ocr::ggml_pipeline pipe;
    if (!pipe.init(dw, vw, ac, vc, 64, 2)) {
        std::fprintf(stderr, "FAIL: ggml_pipeline::init failed for grouped GDN\n");
        return false;
    }

    // Step 0: prefill T=4 tokens with 3D mRoPE positions.
    const int T0 = 4;
    std::vector<float> h0(size_t(T0) * D);
    for (size_t i = 0; i < h0.size(); ++i) h0[i] = std::sin(float(i) * 0.13f) * 0.5f;
    const float pos0[3 * T0] = {
        0, 1, 1, 2, // t
        0, 1, 1, 2, // h
        0, 1, 2, 2  // w
    };

    qwen35_ocr::decoder_outputs ref0;
    std::vector<float> gkv0, pipe0;
    if (!qwen35_ocr::decoder_cpu(dw, ac, h0.data(), pos0, 1, T0, 2, nullptr, ref0) ||
        !gkv.forward(h0.data(), T0, 2, gkv0, nullptr, nullptr, pos0) || !pipe.forward(h0.data(), T0, pos0, pipe0)) {
        std::fprintf(stderr, "FAIL: prefill forward failed\n");
        return false;
    }

    const double cos_gkv0 = cosine_sim(ref0.logits, gkv0);
    const float max_gkv0 = max_abs_diff(ref0.logits, gkv0);
    const double cos_pipe0 = cosine_sim(ref0.logits, pipe0);
    const float max_pipe0 = max_abs_diff(ref0.logits, pipe0);
    std::printf("PREFILL T=4: graph_kv cos=%.9f max=%.3e | pipeline cos=%.9f max=%.3e\n", cos_gkv0, max_gkv0, cos_pipe0,
                max_pipe0);
    if (cos_gkv0 < 0.999999 || max_gkv0 > 1e-4f || cos_pipe0 < 0.999999 || max_pipe0 > 1e-4f) {
        std::fprintf(stderr, "FAIL: prefill grouped-GDN parity mismatch\n");
        return false;
    }

    // Steps 1 & 2: cached single-token autoregressive decode (exercises conv_state + recurrent state carry!).
    qwen35_ocr::decoder_cache cache = std::move(ref0.cache);
    for (int step = 1; step <= 2; ++step) {
        std::vector<float> hs(D);
        for (int i = 0; i < D; ++i) hs[i] = std::cos(float(step * 37 + i) * 0.19f) * 0.4f;
        const float poss[3] = { float(2 + step), float(2 + step), float(2 + step) };
        qwen35_ocr::decoder_outputs refs;
        std::vector<float> gkvs, pipes;
        if (!qwen35_ocr::decoder_cpu(dw, ac, hs.data(), poss, 1, 1, 2, &cache, refs) ||
            !gkv.forward(hs.data(), 1, 2, gkvs, nullptr, nullptr, poss) || !pipe.forward(hs.data(), 1, poss, pipes)) {
            std::fprintf(stderr, "FAIL: decode step %d forward failed\n", step);
            return false;
        }
        const double cg = cosine_sim(refs.logits, gkvs);
        const float mg = max_abs_diff(refs.logits, gkvs);
        const double cp = cosine_sim(refs.logits, pipes);
        const float mp = max_abs_diff(refs.logits, pipes);
        std::printf("DECODE step=%d: graph_kv cos=%.9f max=%.3e | pipeline cos=%.9f max=%.3e\n", step, cg, mg, cp, mp);
        if (cg < 0.999999 || mg > 1e-4f || cp < 0.999999 || mp > 1e-4f) {
            std::fprintf(stderr, "FAIL: decode step %d grouped-GDN parity mismatch\n", step);
            return false;
        }
        cache = std::move(refs.cache);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return true;
}

bool test_medusa_frontend_and_fence() {
    auto * meta = gguf_init_empty();
    if (!meta) return false;

    gguf_set_val_str(meta, "general.architecture", "qwen35_ocr");
    gguf_set_val_str(meta, "general.source.huggingface.repository", "ENC-PSL/Medusa0.2Line-4B");
    gguf_set_val_str(meta, "general.source.huggingface.revision", "2e891246c709976eb8fd90274932d1f08debcb15");
    gguf_set_val_u32(meta, "qwen35_ocr.format_version", 7);
    gguf_set_val_str(meta, "qwen35_ocr.profile", "medusa02-4b");
    gguf_set_val_str(meta, "qwen35_ocr.profile.prompt_order", "text-first");
    gguf_set_val_u32(meta, "qwen35_ocr.image_min_pixels", 65536);
    gguf_set_val_u32(meta, "qwen35_ocr.image_max_pixels", 401408);
    gguf_set_val_u32(meta, "qwen35_ocr.primary_eos_id", 248046);
    gguf_set_val_u32(meta, "qwen35_ocr.generation_eos_id", 248044);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 248046);
    gguf_set_val_str(meta, "tokenizer.ggml.pre", "qwen35");
    gguf_set_val_str(meta, "qwen35_ocr.normalizer", "NFC");
    gguf_set_val_str(
        meta, "qwen35_ocr.pretokenizer_pattern",
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
    const int32_t stops[2] = { 248044, 248046 };
    gguf_set_arr_data(meta, "qwen35_ocr.stop_token_ids", GGUF_TYPE_INT32, stops, 2);

    // Build minimal valid 248320-token BPE vocab covering all 256 bytes + Qwen3.5 special tokens.
    std::vector<std::string> vocab(248320);
    for (int b = 0; b < 256; ++b) {
        const char ch = char(b);
        vocab[size_t(b)] = core_bpe::bytes_to_unicode(&ch, 1);
    }
    vocab[248044] = "<|endoftext|>";
    vocab[248045] = "<|im_start|>";
    vocab[248046] = "<|im_end|>";
    vocab[248053] = "<|vision_start|>";
    vocab[248054] = "<|vision_end|>";
    vocab[248056] = "<|image_pad|>";
    vocab[248068] = "<think>";
    vocab[248069] = "</think>";

    std::vector<const char *> vptrs(vocab.size());
    for (size_t i = 0; i < vocab.size(); ++i) vptrs[i] = vocab[i].c_str();
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", vptrs.data(), vptrs.size());
    const std::string merge0 = vocab[size_t('a')] + " " + vocab[size_t('b')];
    const char * merges[1] = { merge0.c_str() };
    gguf_set_arr_str(meta, "tokenizer.ggml.merges", merges, 1);
    const int32_t added[8] = { 248044, 248045, 248046, 248053, 248054, 248056, 248068, 248069 };
    const int32_t special[6] = { 248044, 248045, 248046, 248053, 248054, 248056 };
    gguf_set_arr_data(meta, "qwen35_ocr.added_token_ids", GGUF_TYPE_INT32, added, 8);
    gguf_set_arr_data(meta, "qwen35_ocr.special_token_ids", GGUF_TYPE_INT32, special, 6);

    // Format 7 must NOT be blocked by the LightOn4B release fence (formats 5/6 only).
    if (core_lighton4b_release_fence::blocked(meta)) {
        std::fprintf(stderr, "FAIL: LightOn4B release fence blocked Medusa format 7\n");
        gguf_free(meta);
        return false;
    }

    // Gate off -> must reject!
    set_env("CRISPEMBED_QWEN35_OCR", "1");
    set_env("CRISPEMBED_MEDUSA_HTR", "0");
    qwen35_ocr::frontend_tokenizer tok;
    if (tok.load(meta)) {
        std::fprintf(stderr, "FAIL: Medusa loaded while CRISPEMBED_MEDUSA_HTR=0\n");
        gguf_free(meta);
        return false;
    }

    // Gate on -> must succeed!
    set_env("CRISPEMBED_MEDUSA_HTR", "1");
    if (!tok.load(meta) || !tok.is_medusa02() || tok.is_ovisocr2() || tok.is_ovisocr3() || tok.is_xiaomi0()) {
        std::fprintf(stderr, "FAIL: Medusa failed to load with CRISPEMBED_MEDUSA_HTR=1\n");
        gguf_free(meta);
        return false;
    }
    if (!tok.is_stop(248044) || !tok.is_stop(248046) || tok.is_stop(248045)) {
        std::fprintf(stderr, "FAIL: Medusa stop tokens mismatch\n");
        gguf_free(meta);
        return false;
    }

    // Default prompt must be text-before-image with enable_thinking=False.
    std::vector<int> ids, mods;
    std::string rendered;
    if (!tok.image_prompt("", 4, ids, mods, rendered)) {
        std::fprintf(stderr, "FAIL: Medusa default image_prompt failed\n");
        gguf_free(meta);
        return false;
    }
    const std::string expected_default =
        "<|im_start|>user\nTranscribe the handwritten text in this line image.\n"
        "Output ONLY the transcription.<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (rendered != expected_default) {
        std::fprintf(stderr, "FAIL: Medusa default rendered prompt mismatch:\n%s\n", rendered.c_str());
        gguf_free(meta);
        return false;
    }
    if (std::count(mods.begin(), mods.end(), 1) != 4) {
        std::fprintf(stderr, "FAIL: Medusa image token modality count mismatch\n");
        gguf_free(meta);
        return false;
    }

    // Custom diplomatic prompt override must preserve text-before-image layout.
    if (!tok.image_prompt("Diplomatic Latin.", 3, ids, mods, rendered) ||
        rendered != "<|im_start|>user\nDiplomatic Latin.<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
        std::fprintf(stderr, "FAIL: Medusa custom prompt rendering mismatch\n");
        gguf_free(meta);
        return false;
    }

    // Combining marks / medieval UTF-8 round-trip through byte-level BPE.
    const std::string medieval = "In p\xcc\x83"
                                 "ncipio \xc5\xbf"
                                 "cript\xc5\xab";
    std::vector<int> enc;
    std::string dec;
    if (!tok.encode(medieval, enc) || !tok.decode(enc, dec) || dec != medieval) {
        std::fprintf(stderr, "FAIL: Medusa medieval UTF-8 round-trip mismatch: got '%s'\n", dec.c_str());
        gguf_free(meta);
        return false;
    }

    // Reuse the synthetic byte vocabulary, but switch to Lector page metadata.
    gguf_set_val_str(meta, "qwen35_ocr.profile.prompt_order", "image-first");
    gguf_set_val_u32(meta, "qwen35_ocr.image_min_pixels", 262144);
    gguf_set_val_u32(meta, "qwen35_ocr.native_patch_limit", 4096);
    gguf_set_val_u32(meta, "qwen35_ocr.generation_eos_id", 248046);
    const int32_t page_stop = 248046;
    gguf_set_arr_data(meta, "qwen35_ocr.stop_token_ids", GGUF_TYPE_INT32, &page_stop, 1);
    set_env("CRISPEMBED_MEDUSA_HTR", "0");
    for (bool small : { false, true }) {
        const std::string name = small ? "lector-2b-v1" : "lector-4b-v2";
        const std::string prompt = small ? std::string(789, 'a') : std::string(613, 'a') + "ſ";
        gguf_set_val_str(meta, "general.source.huggingface.repository", ("julioalonzom/" + name).c_str());
        gguf_set_val_str(meta, "general.source.huggingface.revision",
                         small ? "b9cae26117e5c0571820f8d9251735d1ad6cd35e"
                               : "bb88fba590026c62d2c3e1f601b7028f633361bc");
        gguf_set_val_u32(meta, "qwen35_ocr.format_version", small ? 9 : 8);
        gguf_set_val_str(meta, "qwen35_ocr.profile", name.c_str());
        gguf_set_val_str(meta, "qwen35_ocr.profile.default_prompt", prompt.c_str());
        gguf_set_val_u32(meta, "qwen35_ocr.image_max_pixels", small ? 1638400 : 2560000);
        set_env("CRISPEMBED_LECTOR_OCR", "0");
        const bool disabled = !tok.load(meta);
        set_env("CRISPEMBED_LECTOR_OCR", "1");
        int h, w, limit;
        if (!disabled || !tok.load(meta) || tok.lector_size() != (small ? 2 : 4) || tok.is_medusa02() ||
            tok.is_stop(248044) || !tok.is_stop(248046) || tok.image_prompt("override", 4, ids, mods, rendered) ||
            !tok.image_prompt("", 1024, ids, mods, rendered) || std::count(mods.begin(), mods.end(), 1) != 1024 ||
            rendered.find("<|vision_end|>" + prompt + "<|im_end|>") == std::string::npos ||
            !qwen35_ocr::planned_size(1600, 1200, tok.image_limits(), h, w, limit) || limit != 4096 ||
            h * w > 4096 * 256 || h * w <= 1024 * 256) {
            std::fprintf(stderr, "FAIL: %s page frontend\n", name.c_str());
            gguf_free(meta);
            return false;
        }
    }
    set_env("CRISPEMBED_LECTOR_OCR", "0");
    gguf_free(meta);
    std::printf("PASS MEDUSA_FRONTEND_AND_FENCE\n");
    return true;
}

} // namespace

int main() {
    const bool ok = test_grouped_gdn_parity() && test_medusa_frontend_and_fence();
    std::printf("%s test-qwen35-medusa\n", ok ? "PASS" : "FAIL");
    core_util::clean_exit(ok ? 0 : 1);
}
