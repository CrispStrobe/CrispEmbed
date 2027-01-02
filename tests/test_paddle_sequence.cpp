// No external models or network. A tiny GGUF exercises the production ViT,
// ERNIE GQA/mRoPE, prefill, KV writes and decoder through both public paths.
#include "paddle_batch.h"
#include "core/clean_exit.h"
#include "core/paddle_sequence.h"
#include "qwen2vl_ocr.h"
#include "waraqa_ocr.h"
#include "heocr_ocr.h"
#include "heocr_crnn_ocr.h"
#include "pylaia_ocr.h"
#include "muharaf_ocr.h"
#include "uvdoc.h"
#include "heocr_table_det.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

void exercise_heocr_crnn();
void exercise_uvdoc();
void exercise_heocr_table_det();

struct fixture_file {
    std::string path =
        (std::filesystem::temp_directory_path() /
         ("paddle-sequence-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf"))
            .string();
    ~fixture_file() { std::remove(path.c_str()); }
};

// Reserve the first hidden component for a deterministic transition A->B
// or A->EOS. All other components carry nonzero, image-dependent activations.
// Comparing the winner probabilities catches attention/cache corruption even
// when it doesn't change the chosen token.
void fixture(const char * path, bool eos, int layers = 2) {
    constexpr int H = 64, D = 32, V = 100300;
    ggml_context * g = ggml_init({ 48u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "qwen2vl");
    gguf_set_val_str(f, "general.name", "PaddleOCR-VL synthetic graph check");
    gguf_set_val_str(f, "paddleocr_vl.runtime_profile", "upstream-1.5");
    gguf_set_val_str(f, "paddleocr_vl.generation_prompt", "Assistant:\n");
    auto param = [&](const char * key, int value) {
        gguf_set_val_u32(f, (std::string("qwen2vl.") + key).c_str(), value);
    };
    param("vision.depth", 1);
    param("vision.hidden_size", H);
    param("vision.intermediate_size", 2 * H);
    param("vision.num_heads", 1);
    param("vision.temporal_patch_size", 1);
    param("vision.out_hidden_size", D);
    param("vision.min_pixels", 28 * 28);
    param("vision.max_pixels", 224 * 224);
    param("hidden_size", D);
    param("intermediate_size", 64);
    param("num_hidden_layers", layers);
    param("num_attention_heads", 2);
    param("num_key_value_heads", 1);
    param("attention.head_dim", 64);
    param("max_position_embeddings", 512);
    param("vocab_size", V);
    param("vision_start_token_id", 100293);
    param("vision_end_token_id", 100294);
    param("image_token_id", 100295);
    uint32_t sections[] = { 8, 12, 12, 0 };
    gguf_set_arr_data(f, "qwen2vl.rope_sections", GGUF_TYPE_UINT32, sections, 4);
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[i] = "tok" + std::to_string(i);
    for (int i = 1; i < 128; ++i) vocab[10 + i] = std::string(1, (char)i);
    vocab[2] = "</s>";
    vocab[3] = "A";
    vocab[4] = "B";
    vocab[5] = "\xe2\x96\x81";
    vocab[6] = "Us";
    vocab[75] = "tok75";
    vocab[76] = "tok76";
    std::vector<const char *> tokens;
    for (const auto & v : vocab) tokens.push_back(v.c_str());
    const char * merges[] = { "U s" };
    gguf_set_arr_str(f, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_str(f, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(f, "tokenizer.ggml.eos_token_id", 2);
    uint32_t seed = 41;
    auto matrix = [&](std::string name, int n, int m = 1, float scale = 0.075f) {
        auto * t = ggml_new_tensor_2d(g, GGML_TYPE_F32, n, m);
        ggml_set_name(t, name.c_str());
        auto * v = static_cast<float *>(t->data);
        for (int i = 0; i < n * m; ++i) {
            seed = 1664525u * seed + 1013904223u;
            v[i] = scale * (float(seed >> 8) / 8388608.0f - 1.f);
        }
        gguf_add_tensor(f, t);
        return v;
    };
    auto norm = [&](std::string key, int n) { std::fill_n(matrix(key + ".weight", n), n, 1.f); };
    matrix("v.patch_embed.weight", 588, H);
    matrix("v.position_embed.weight", H, 16);
    matrix("v.packing_pos_embed.weight", H, 256);
    for (std::string k : { "v.blk.0.norm1", "v.blk.0.norm2", "v.merger.norm" }) {
        norm(k, H);
        matrix(k + ".bias", H);
    }
    for (std::string k : { "q", "k", "v", "proj" }) matrix("v.blk.0.attn_" + k + ".weight", H, H);
    matrix("v.blk.0.ffn_fc1.weight", H, 2 * H);
    matrix("v.blk.0.ffn_fc2.weight", 2 * H, H);
    matrix("v.merger.fc1.weight", 4 * H, 2 * H);
    matrix("v.merger.fc2.weight", 2 * H, D);
    auto * embed = matrix("l.embed_tokens.weight", D, V, 0.35f);
    for (int i = 0; i < V; ++i) embed[i * D] = i == 3 ? -1.f : 1.f;
    for (int layer = 0; layer < layers; ++layer) {
        auto prefix = "l.blk." + std::to_string(layer) + ".";
        norm(prefix + "attn_norm", D);
        norm(prefix + "ffn_norm", D);
        matrix(prefix + "attn_q.weight", D, 128);
        matrix(prefix + "attn_k.weight", D, 64);
        matrix(prefix + "attn_v.weight", D, 64);
        std::fill_n(matrix(prefix + "attn_o.weight", 128, D), 128, 0.f);
        matrix(prefix + "ffn_gate.weight", D, 64);
        matrix(prefix + "ffn_up.weight", D, 64);
        std::fill_n(matrix(prefix + "ffn_down.weight", 64, D), 64, 0.f);
    }
    norm("l.output_norm", D);
    auto * head = matrix("l.lm_head.weight", D, V, 0.f);
    head[3 * D] = 3.f;
    head[(eos ? 2 : 4) * D] = -3.f;
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic GGUF");
}

struct sample {
    int w, h, n;
    const char * prompt;
    std::vector<uint8_t> pixels;
    qwen2vl_ocr::owned_result expected;
    sample(int w_, int h_, int n_, const char * p, uint8_t val)
        : w(w_), h(h_), n(n_), prompt(p), pixels(w * h * 3, val) {}
    void scalar(qwen2vl_ocr_context * engine) {
        require(qwen2vl_ocr_set_prompt(engine, prompt), "scalar prompt");
        qwen2vl_ocr_set_max_tokens(engine, n);
        require(qwen2vl_ocr_recognize_owned(engine, pixels.data(), w, h, 3, expected), "scalar recognize");
    }
    crispembed_paddle_request * submit(crispembed_paddle_batch * engine) {
        auto * req = crispembed_paddle_submit(engine, pixels.data(), w, h, 3, prompt, n);
        require(req != nullptr, "submit");
        return req;
    }
    void check(crispembed_paddle_request * req) {
        require(crispembed_paddle_poll(req) == (expected.eos ? CRISPEMBED_PADDLE_EOS : CRISPEMBED_PADDLE_LIMIT),
                "finish reason");
        require(crispembed_paddle_terminal_token(req) == (expected.eos ? 2 : -1), "EOS proof");
        require(crispembed_paddle_cancel(req) == 0, "late cancellation");
        int count = 0;
        auto * ids = crispembed_paddle_tokens(req, &count);
        require(ids && count == (int)expected.completion_ids.size() &&
                    std::equal(ids, ids + count, expected.completion_ids.begin()),
                "token parity");
        auto * probs = crispembed_paddle_confidences(req, &count);
        require(probs && count == (int)expected.confidences.size(), "confidence count");
        for (int i = 0; i < count; ++i)
            require(std::abs(probs[i] - expected.confidences[i]) < 2e-5f, "KV/attention parity");
        require(crispembed_paddle_text(req) && expected.text == crispembed_paddle_text(req), "text parity");
        crispembed_paddle_request_free(req);
    }
};

// Synthetic Waraqa GGUF: tiny channel widths, same stem/encoder/head graph.
// The zero weight path leaves the head bias as the only signal (class 1 "ا"
// wins at every timestep; CTC collapses repeats to one character).
void waraqa_fixture(const char * path) {
    constexpr int c0 = 4, c1 = 4, c2 = 4, c3 = 4, H = 8, FFN = 16;
    ggml_context * g = ggml_init({ 16u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "waraqa");
    gguf_set_val_str(f, "general.name", "Waraqa synthetic graph check");
    gguf_set_val_u32(f, "waraqa.format_version", 1);
    gguf_set_val_str(f, "waraqa.version", "synthetic");
    gguf_set_val_u32(f, "waraqa.line_height", 64);
    gguf_set_val_u32(f, "waraqa.max_width", 2048);
    gguf_set_val_u32(f, "waraqa.num_classes", 3);
    const char * alphabet[] = { "\xd8\xa7", "\xd8\xa8" }; // ا ب
    gguf_set_arr_str(f, "waraqa.alphabet", alphabet, 2);
    gguf_set_val_u32(f, "waraqa.hidden_size", H);
    gguf_set_val_u32(f, "waraqa.proj_in", c3 * 8);
    gguf_set_val_u32(f, "waraqa.ffn_size", FFN);
    gguf_set_val_u32(f, "waraqa.num_layers", 1);
    gguf_set_val_u32(f, "waraqa.num_heads", 1);
    gguf_set_val_u32(f, "waraqa.stem_channels", 4);
    gguf_set_val_u32(f, "waraqa.stem.c0", c0);
    gguf_set_val_u32(f, "waraqa.stem.c1", c1);
    gguf_set_val_u32(f, "waraqa.stem.c2", c2);
    gguf_set_val_u32(f, "waraqa.stem.c3", c3);
    auto tensor4 = [&](const char * name, int ne0, int ne1, int ne2, int ne3) {
        auto * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        std::fill_n(static_cast<float *>(t->data), (size_t)ne0 * ne1 * ne2 * ne3, 0.f);
        gguf_add_tensor(f, t);
        return t;
    };
    auto tensor2 = [&](const char * name, int ne0, int ne1) { return tensor4(name, ne0, ne1, 1, 1); };
    auto tensor1 = [&](const char * name, int ne0) { return tensor4(name, ne0, 1, 1, 1); };
    auto conv = [&](const char * base, int in, int out) {
        tensor4((std::string(base) + ".weight").c_str(), 3, 3, in, out);
        tensor1((std::string(base) + ".bias").c_str(), out);
    };
    conv("stem.0", 1, c0);
    conv("stem.1", c0, c1);
    conv("stem.2", c1, c2);
    conv("stem.3.a", c2, c2);
    conv("stem.3.b", c2, c2);
    conv("stem.4", c2, c3);
    conv("stem.5.a", c3, c3);
    conv("stem.5.b", c3, c3);
    tensor2("proj.weight", c3 * 8, H);
    tensor1("proj.bias", H);
    for (int k = 0; k < 9; ++k) tensor1(("pos.weight." + std::to_string(k)).c_str(), H);
    tensor1("pos.bias", H);
    auto norm = [&](const char * name) {
        auto * w = tensor1((std::string(name) + ".weight").c_str(), H);
        std::fill_n(static_cast<float *>(w->data), H, 1.f);
        tensor1((std::string(name) + ".bias").c_str(), H);
    };
    norm("enc.blk.0.norm1");
    tensor2("enc.blk.0.attn.qkv.weight", H, 3 * H);
    tensor1("enc.blk.0.attn.qkv.bias", 3 * H);
    tensor2("enc.blk.0.attn.out.weight", H, H);
    tensor1("enc.blk.0.attn.out.bias", H);
    norm("enc.blk.0.norm2");
    tensor2("enc.blk.0.ffn.up.weight", H, FFN);
    tensor1("enc.blk.0.ffn.up.bias", FFN);
    tensor2("enc.blk.0.ffn.down.weight", FFN, H);
    tensor1("enc.blk.0.ffn.down.bias", H);
    norm("enc.norm");
    tensor2("head.weight", H, 3);
    auto * head_bias = tensor1("head.bias", 3);
    static_cast<float *>(head_bias->data)[1] = 2.f;
    static_cast<float *>(head_bias->data)[2] = -20.f; // keep the beam from inserting spaces
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic Waraqa GGUF");
}

void exercise_waraqa() {
    fixture_file file;
    waraqa_fixture(file.path.c_str());
    waraqa_ocr_context * ctx = waraqa_ocr_init(file.path.c_str(), 1);
    require(ctx, "loading synthetic Waraqa GGUF");
    require(waraqa_ocr_line_height(ctx) == 64 && waraqa_ocr_max_width(ctx) == 2048 && waraqa_ocr_num_classes(ctx) == 3,
            "Waraqa metadata");
    // Two widths exercise the width-keyed graph rebuild and the CTC collapse.
    for (int w : { 16, 24 }) {
        std::vector<uint8_t> gray((size_t)w * 64, 200);
        int n = 0;
        const char * text = waraqa_ocr_recognize_gray(ctx, gray.data(), w, 64, &n);
        require(text && std::string(text) == "\xd8\xa7", "Waraqa CTC single-character output");
        require(n == 2, "Waraqa UTF-8 byte length");
        require(waraqa_ocr_last_confidence(ctx) > 0.0f, "Waraqa confidence");
        require(std::string(waraqa_ocr_last_visual(ctx)) == "\xd8\xa7", "Waraqa visual text");
        int steps = 0, classes = 0;
        const float * logits = waraqa_ocr_last_logits(ctx, &steps, &classes);
        require(logits && steps == (w + 3) / 4 && classes == 3, "Waraqa logits shape");
    }
    // RGB input path (uniform grey keeps the same result).
    std::vector<uint8_t> rgb(32 * 64 * 3, 200);
    int n = 0;
    const char * text = waraqa_ocr_recognize(ctx, rgb.data(), 32, 64, 3, &n);
    require(text && std::string(text) == "\xd8\xa7", "Waraqa RGB recognize");
    require(std::string(waraqa_ocr_logical_from_visual(
                "\xd8\xa9\xd9\x8a\xd8\xa8\xd8\xb1\xd8\xb9 \xd8\xa9\xd9\x8a\xd8\xaf\xd8\xac\xd8\xa8\xd8\xa3")) ==
                "\xd8\xa3\xd8\xa8\xd8\xac\xd8\xaf\xd9\x8a\xd8\xa9 \xd8\xb9\xd8\xb1\xd8\xa8\xd9\x8a\xd8\xa9",
            "Waraqa visual-to-logical Arabic order");
    require(std::string(waraqa_ocr_logical_from_visual("abc123")) == "abc123", "Waraqa LTR unchanged");
    waraqa_ocr_free(ctx);
}


// Synthetic HeOCR GGUF: tiny channel widths, same stem/blocks/encoder/head
// graph.  Zero weights leave the head bias as the only signal (class 1 "א"
// wins at every timestep; CTC/beam collapse repeats to one character).  The
// metadata carries a minimal valid decoder-priors text.
void heocr_fixture(const char * path) {
    constexpr int H = 64, FFN = 8, PL = 2048;
    ggml_context * g = ggml_init({ 32u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "heocr");
    gguf_set_val_str(f, "general.name", "HeOCR synthetic graph check");
    gguf_set_val_u32(f, "heocr.format_version", 1);
    gguf_set_val_str(f, "heocr.version", "synthetic");
    gguf_set_val_u32(f, "heocr.line_height", 64);
    gguf_set_val_u32(f, "heocr.max_width", 2048);
    gguf_set_val_u32(f, "heocr.min_width", 4);
    gguf_set_val_u32(f, "heocr.width_stride", 4);
    gguf_set_val_u32(f, "heocr.height_stride", 16);
    gguf_set_val_u32(f, "heocr.num_classes", 3);
    const char * alphabet[] = { "\xd7\x90", " " }; // א, space
    gguf_set_arr_str(f, "heocr.alphabet", alphabet, 2);
    gguf_set_val_u32(f, "heocr.hidden_size", H);
    gguf_set_val_u32(f, "heocr.proj_in", 4 * 4);
    gguf_set_val_u32(f, "heocr.ffn_size", FFN);
    gguf_set_val_u32(f, "heocr.num_layers", 1);
    gguf_set_val_u32(f, "heocr.num_heads", 1);
    gguf_set_val_u32(f, "heocr.head_dim", 64);
    const uint32_t channels[] = { 2, 3, 3, 4, 4 };
    gguf_set_arr_data(f, "heocr.cnn_channels", GGUF_TYPE_UINT32, channels, 5);
    const uint32_t permille[] = { 1000, 900, 1100 };
    gguf_set_arr_data(f, "heocr.width_scales_permille", GGUF_TYPE_UINT32, permille, 3);
    gguf_set_val_u32(f, "heocr.beam_width", 12);
    gguf_set_val_u32(f, "heocr.top_k", 8);
    // Zero LM/word weights: the zero-weight fixture's only signal is the head
    // bias, so the beam must collapse to the single most likely character.
    gguf_set_val_u32(f, "heocr.lm_weight_x1000", 0);
    gguf_set_val_u32(f, "heocr.length_bonus_x10", 0);
    gguf_set_val_u32(f, "heocr.word_weight_x100", 0);
    gguf_set_val_u32(f, "heocr.lm_order", 6);
    gguf_set_val_str(f, "heocr.activation_quant", "none");
    const char * priors = "heocr-handwriting-decoder-priors 1\n"
                          "char 6 0.4 1\n"
                          "c0 0\n"
                          "c1 1\n"
                          "\xd7\x90\t1\n"
                          "c2 0\n"
                          "c3 0\n"
                          "c4 0\n"
                          "c5 0\n"
                          "c6 0\n"
                          "word 1 -14 -2.5\n"
                          "w 0\n";
    gguf_set_val_str(f, "heocr.priors", priors);
    gguf_set_val_str(f, "heocr.priors_source_sha256", "synthetic");
    auto tensor4 = [&](const char * name, int ne0, int ne1, int ne2, int ne3) {
        auto * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        std::fill_n(static_cast<float *>(t->data), (size_t)ne0 * ne1 * ne2 * ne3, 0.f);
        gguf_add_tensor(f, t);
        return t;
    };
    auto tensor2 = [&](const char * name, int ne0, int ne1) { return tensor4(name, ne0, ne1, 1, 1); };
    auto tensor1 = [&](const char * name, int ne0) { return tensor4(name, ne0, 1, 1, 1); };
    auto conv = [&](const std::string & base, int in, int out, int k = 3) {
        tensor4((base + ".weight").c_str(), k, k, in, out);
        tensor1((base + ".bias").c_str(), out);
    };
    const int c[6] = { 1, 2, 2, 3, 3, 4 };
    conv("stem.0", c[0], c[1]);
    conv("blk.0.conv1", c[1], c[2]);
    conv("blk.0.conv2", c[2], c[2]);
    conv("blk.1.conv1", c[2], c[3]);
    conv("blk.1.skip", c[2], c[3], 1);
    conv("blk.1.conv2", c[3], c[3]);
    conv("blk.2.conv1", c[3], c[4]);
    conv("blk.2.conv2", c[4], c[4]);
    conv("blk.3.conv1", c[4], c[5]);
    conv("blk.3.skip", c[4], c[5], 1);
    conv("blk.3.conv2", c[5], c[5]);
    conv("blk.4.conv1", c[5], c[5]);
    conv("blk.4.conv2", c[5], c[5]);
    tensor2("proj.weight", 4 * c[5], H);
    tensor1("proj.bias", H);
    tensor2("position_embedding", H, PL);
    auto norm = [&](const char * name) {
        auto * w = tensor1((std::string(name) + ".weight").c_str(), H);
        std::fill_n(static_cast<float *>(w->data), H, 1.f);
        tensor1((std::string(name) + ".bias").c_str(), H);
    };
    norm("enc.blk.0.norm1");
    tensor2("enc.blk.0.attn.qkv.weight", H, 3 * H);
    tensor1("enc.blk.0.attn.qkv.bias", 3 * H);
    tensor2("enc.blk.0.attn.out.weight", H, H);
    tensor1("enc.blk.0.attn.out.bias", H);
    norm("enc.blk.0.norm2");
    tensor2("enc.blk.0.ffn.up.weight", H, FFN);
    tensor1("enc.blk.0.ffn.up.bias", FFN);
    tensor2("enc.blk.0.ffn.down.weight", FFN, H);
    tensor1("enc.blk.0.ffn.down.bias", H);
    norm("enc.norm");
    tensor2("head.weight", H, 3);
    auto * head_bias = tensor1("head.bias", 3);
    static_cast<float *>(head_bias->data)[1] = 2.f;
    static_cast<float *>(head_bias->data)[2] = -20.f; // keep the beam from inserting spaces
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic HeOCR GGUF");
}

void exercise_heocr() {
    fixture_file file;
    heocr_fixture(file.path.c_str());
    heocr_ocr_context * ctx = heocr_ocr_init(file.path.c_str(), 1);
    require(ctx, "loading synthetic HeOCR GGUF");
    require(heocr_ocr_line_height(ctx) == 64 && heocr_ocr_max_width(ctx) == 2048 && heocr_ocr_num_classes(ctx) == 3,
            "HeOCR metadata");
    // Two source widths exercise the width-keyed graph rebuild and the three
    // width scales (line_width rounds the scaled width up to a multiple of 4).
    for (int w : { 16, 24 }) {
        std::vector<uint8_t> gray((size_t)w * 64, 200);
        int n = 0;
        const char * text = heocr_ocr_recognize_gray(ctx, gray.data(), w, 64, &n);
        require(text && std::string(text) == "\xd7\x90", "HeOCR beam-decoded single-character output");
        require(n == 2, "HeOCR UTF-8 byte length");
        require(heocr_ocr_last_confidence(ctx) > 0.5f, "HeOCR greedy confidence");
        require(std::string(heocr_ocr_last_visual(ctx)) == "\xd7\x90", "HeOCR visual text");
        int steps = 0, classes = 0;
        const float * logits = heocr_ocr_last_logits(ctx, &steps, &classes);
        require(logits && steps == w / 4 && classes == 3, "HeOCR logits shape (scale 1.0 canvas)");
        require(logits[classes * (steps - 1) + 1] > logits[classes * (steps - 1) + 2], "HeOCR head bias signal");
    }
    // RGB input path (uniform grey keeps the same result).
    std::vector<uint8_t> rgb(32 * 64 * 3, 200);
    int n = 0;
    const char * text = heocr_ocr_recognize(ctx, rgb.data(), 32, 64, 3, &n);
    require(text && std::string(text) == "\xd7\x90", "HeOCR RGB recognize");
    // Upstream bidi vectors (heocr.ocr.bidi logical_with_order / logical_left_to_right).
    require(std::string(heocr_ocr_logical_from_visual("\xd7\x9d\xd7\x95\xd7\x9c\xd7\xa9")) ==
                "\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d",
            "HeOCR logical_with_order plain Hebrew");
    require(std::string(heocr_ocr_logical_from_visual("\xd7\x9d\xd7\x95\xd7\x9c\xd7\xa9 123")) ==
                "123 \xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d",
            "HeOCR logical_with_order digits stay left");
    require(std::string(heocr_ocr_logical_from_visual("\xd7\x9d\xd7\x95\xd7\x9c\xd7\xa9 8:00")) ==
                "8:00 \xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d",
            "HeOCR logical_with_order clock numeral");
    require(std::string(heocr_ocr_logical_from_visual("\xd7\x90\xd7\x91\xd7\x92 (\xd7\x93\xd7\x94\xd7\x95)")) ==
                "(\xd7\x95\xd7\x94\xd7\x93) \xd7\x92\xd7\x91\xd7\x90",
            "HeOCR logical_with_order mirrored brackets");
    require(std::string(heocr_ocr_logical_left_to_right("\xd7\x9d\xd7\x95\xd7\x9c\xd7\xa9 abc")) ==
                "\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d abc",
            "HeOCR logical_left_to_right Hebrew then Latin");
    require(std::string(heocr_ocr_logical_left_to_right("2026 \xd7\x94\xd7\xa0\xd7\xa9\xd7\x9e")) ==
                "2026 \xd7\x9e\xd7\xa9\xd7\xa0\xd7\x94",
            "HeOCR logical_left_to_right leading digits");
    require(std::string(heocr_ocr_logical_from_visual("abc")) == "abc", "HeOCR Latin unchanged");
    heocr_ocr_free(ctx);
}


// Synthetic PyLaia GGUF: four tiny 3x3 conv blocks (channels 1 -> 1 -> 1 -> 1
// -> 1, max-pool 2x2, 2x2, none, 2x2 so height 128 -> 16), three tiny
// bidirectional LSTM layers and the 512-analogue linear head.  All weights are
// zero, so the head bias is the only signal: class 1 ("a") wins at every
// timestep and CTC collapses repeats to one character.
void pylaia_fixture(const char * path) {
    constexpr int H = 4; // rnn_units per direction
    ggml_context * g = ggml_init({ 16u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "pylaia");
    gguf_set_val_str(f, "general.name", "PyLaia synthetic graph check");
    gguf_set_val_u32(f, "pylaia.format_version", 1);
    gguf_set_val_str(f, "pylaia.version", "synthetic");
    gguf_set_val_u32(f, "pylaia.line_height", 128);
    gguf_set_val_u32(f, "pylaia.height_after_conv", 16);
    gguf_set_val_u32(f, "pylaia.width_stride", 8);
    gguf_set_val_u32(f, "pylaia.max_width", 64);
    gguf_set_val_u32(f, "pylaia.num_classes", 3);
    gguf_set_val_u32(f, "pylaia.blank_index", 0);
    gguf_set_val_u32(f, "pylaia.space_index", 2);
    const char * alphabet[] = { "a", "<space>" };
    gguf_set_arr_str(f, "pylaia.alphabet", alphabet, 2);
    const int32_t channels[] = { 1, 1, 1, 1 };
    gguf_set_arr_data(f, "pylaia.conv_channels", GGUF_TYPE_INT32, channels, 4);
    const int32_t pools[] = { 2, 2, 0, 2 };
    gguf_set_arr_data(f, "pylaia.conv_pools", GGUF_TYPE_INT32, pools, 4);
    gguf_set_val_u32(f, "pylaia.rnn_layers", 3);
    gguf_set_val_u32(f, "pylaia.rnn_units", H);
    auto tensor4 = [&](const char * name, int ne0, int ne1, int ne2, int ne3) {
        auto * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        std::fill_n(static_cast<float *>(t->data), (size_t)ne0 * ne1 * ne2 * ne3, 0.f);
        gguf_add_tensor(f, t);
        return t;
    };
    auto tensor2 = [&](const char * name, int ne0, int ne1) { return tensor4(name, ne0, ne1, 1, 1); };
    auto tensor1 = [&](const char * name, int ne0) { return tensor4(name, ne0, 1, 1, 1); };
    for (int b = 0; b < 4; ++b) {
        const std::string base = "conv." + std::to_string(b);
        tensor4((base + ".weight").c_str(), 3, 3, channels[b], channels[b]);
        tensor1((base + ".bias").c_str(), channels[b]);
    }
    for (int l = 0; l < 3; ++l) {
        const int in_dim = (l == 0) ? 16 * channels[3] : 2 * H;
        const std::string base = "rnn.blk." + std::to_string(l);
        for (const char * suffix : { "", "_reverse" }) {
            tensor2((base + ".weight_ih" + suffix).c_str(), in_dim, 4 * H);
            tensor2((base + ".weight_hh" + suffix).c_str(), H, 4 * H);
            tensor1((base + ".bias_ih" + suffix).c_str(), 4 * H);
            tensor1((base + ".bias_hh" + suffix).c_str(), 4 * H);
        }
    }
    tensor2("linear.weight", 2 * H, 3);
    auto * linear_bias = tensor1("linear.bias", 3);
    static_cast<float *>(linear_bias->data)[1] = 2.f;
    static_cast<float *>(linear_bias->data)[2] = -20.f;
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic PyLaia GGUF");
}

void exercise_pylaia() {
    fixture_file file;
    pylaia_fixture(file.path.c_str());
    pylaia_ocr_context * ctx = pylaia_ocr_init(file.path.c_str(), 1);
    require(ctx, "loading synthetic PyLaia GGUF");
    require(pylaia_ocr_line_height(ctx) == 128 && pylaia_ocr_max_width(ctx) == 64 && pylaia_ocr_num_classes(ctx) == 3,
            "PyLaia metadata");
    // Two widths exercise the width-keyed graph rebuild and the CTC collapse.
    for (int w : { 16, 24 }) {
        std::vector<uint8_t> gray((size_t)w * 128, 200);
        int n = 0;
        const char * text = pylaia_ocr_recognize_gray(ctx, gray.data(), w, 128, &n);
        require(text && std::string(text) == "a", "PyLaia CTC single-character output");
        require(n == 1, "PyLaia UTF-8 byte length");
        require(pylaia_ocr_last_confidence(ctx) > 0.0f, "PyLaia confidence");
        int steps = 0, classes = 0;
        const float * logits = pylaia_ocr_last_logits(ctx, &steps, &classes);
        require(logits && steps == w / 8 && classes == 3, "PyLaia logits shape");
        int tokens = 0;
        const float * conf = pylaia_ocr_last_confidences(ctx, &tokens);
        require(conf && tokens == 1, "PyLaia per-character confidence");
    }
    // RGB input path (uniform grey keeps the same result) and an off-height
    // crop (Pillow-LANCZOS resize to 128).
    std::vector<uint8_t> rgb(32 * 128 * 3, 200);
    int n = 0;
    const char * text = pylaia_ocr_recognize(ctx, rgb.data(), 32, 128, 3, &n);
    require(text && std::string(text) == "a", "PyLaia RGB recognize");
    std::vector<uint8_t> tall(32 * 192, 200);
    text = pylaia_ocr_recognize_gray(ctx, tall.data(), 32, 192, &n);
    require(text && std::string(text) == "a" && n == 1, "PyLaia resized crop");
    pylaia_ocr_timing timing;
    require(pylaia_ocr_last_timing(ctx, &timing) && timing.total_ms >= 0.0, "PyLaia timing");
    pylaia_ocr_free(ctx);
}

// Synthetic Muharaf GGUF: tiny widths, same CNN -> attention height pooling ->
// Transformer -> CTC head graph.  Zero weights leave the head bias as the only
// signal (class 1 "A" wins at every frame; greedy CTC collapses repeats).
void muharaf_fixture(const char * path) {
    constexpr int H = 8, FFN = 16, PH = 4;
    ggml_context * g = ggml_init({ 32u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "muharaf");
    gguf_set_val_str(f, "general.name", "Muharaf synthetic graph check");
    gguf_set_val_u32(f, "muharaf.format_version", 1);
    gguf_set_val_str(f, "muharaf.version", "synthetic");
    gguf_set_val_u32(f, "muharaf.line_height", 96);
    gguf_set_val_u32(f, "muharaf.width_stride", 4);
    gguf_set_val_u32(f, "muharaf.max_width", 4096);
    gguf_set_val_u32(f, "muharaf.num_classes", 3);
    gguf_set_val_u32(f, "muharaf.blank_id", 0);
    const char * alphabet[] = { "A", " " };
    gguf_set_arr_str(f, "muharaf.alphabet", alphabet, 2);
    gguf_set_val_u32(f, "muharaf.hidden_size", H);
    gguf_set_val_u32(f, "muharaf.ffn_size", FFN);
    gguf_set_val_u32(f, "muharaf.num_layers", 1);
    gguf_set_val_u32(f, "muharaf.num_heads", 2);
    gguf_set_val_u32(f, "muharaf.head_dim", 4);
    gguf_set_val_u32(f, "muharaf.pool_hidden", PH);
    gguf_set_val_u32(f, "muharaf.positional_max_len", 8192);
    gguf_set_val_u32(f, "muharaf.layer_norm_eps_x1e9", 1000000000u);
    const uint32_t channels[] = { 2, 2, 4, 8 };
    gguf_set_arr_data(f, "muharaf.conv_channels", GGUF_TYPE_UINT32, channels, 4);
    gguf_set_val_str(f, "muharaf.height_pooling", "attention");
    gguf_set_val_str(f, "muharaf.decode", "greedy_ctc");
    auto tensor4 = [&](const char * name, int ne0, int ne1, int ne2, int ne3) {
        auto * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        std::fill_n(static_cast<float *>(t->data), (size_t)ne0 * ne1 * ne2 * ne3, 0.f);
        gguf_add_tensor(f, t);
        return t;
    };
    auto tensor2 = [&](const char * name, int ne0, int ne1) { return tensor4(name, ne0, ne1, 1, 1); };
    auto tensor1 = [&](const char * name, int ne0) { return tensor4(name, ne0, 1, 1, 1); };
    auto conv = [&](const std::string & base, int in, int out, int k = 3) {
        tensor4((base + ".weight").c_str(), k, k, in, out);
        tensor1((base + ".bias").c_str(), out);
    };
    conv("stem.0", 1, 2);
    conv("stem.1", 2, 2);
    conv("stem.2", 2, 4);
    conv("stem.3", 4, 8);
    tensor4("height_attention.score.0.weight", 1, 1, H, PH);
    tensor1("height_attention.score.0.bias", PH);
    tensor4("height_attention.score.2.weight", 1, 1, PH, 1);
    tensor1("height_attention.score.2.bias", 1);
    tensor2("projection.weight", H, H);
    tensor1("projection.bias", H);
    tensor1("enc.blk.0.norm1.weight", H);
    tensor1("enc.blk.0.norm1.bias", H);
    tensor2("enc.blk.0.attn.qkv.weight", H, 3 * H);
    tensor1("enc.blk.0.attn.qkv.bias", 3 * H);
    tensor2("enc.blk.0.attn.out.weight", H, H);
    tensor1("enc.blk.0.attn.out.bias", H);
    tensor1("enc.blk.0.norm2.weight", H);
    tensor1("enc.blk.0.norm2.bias", H);
    tensor2("enc.blk.0.ffn.up.weight", H, FFN);
    tensor1("enc.blk.0.ffn.up.bias", FFN);
    tensor2("enc.blk.0.ffn.down.weight", FFN, H);
    tensor1("enc.blk.0.ffn.down.bias", H);
    tensor1("enc.norm.weight", H);
    tensor1("enc.norm.bias", H);
    tensor2("head.weight", H, 3);
    auto * head_bias = tensor1("head.bias", 3);
    static_cast<float *>(head_bias->data)[1] = 2.f;
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic Muharaf GGUF");
}

void exercise_muharaf() {
    fixture_file file;
    muharaf_fixture(file.path.c_str());
    muharaf_ocr_context * ctx = muharaf_ocr_init(file.path.c_str(), 1);
    require(ctx, "loading synthetic Muharaf GGUF");
    require(muharaf_ocr_line_height(ctx) == 96 && muharaf_ocr_max_width(ctx) == 4096 &&
                muharaf_ocr_num_classes(ctx) == 3,
            "Muharaf metadata");
    for (int w : { 16, 24 }) {
        std::vector<uint8_t> gray((size_t)w * 96, 200);
        int n = 0;
        const char * text = muharaf_ocr_recognize_gray(ctx, gray.data(), w, 96, &n);
        require(text && std::string(text) == "A", "Muharaf CTC single-character output");
        require(n == 1, "Muharaf UTF-8 byte length");
        require(muharaf_ocr_last_confidence(ctx) > 0.5f, "Muharaf confidence");
        int steps = 0, classes = 0;
        const float * logits = muharaf_ocr_last_logits(ctx, &steps, &classes);
        require(logits && steps == w / 4 && classes == 3, "Muharaf logits shape");
        require(logits[classes * (steps - 1) + 1] > logits[classes * (steps - 1) + 2], "Muharaf head bias signal");
    }
    // Height-96 source: no resize; RGB path (uniform grey keeps the result).
    std::vector<uint8_t> rgb(32 * 96 * 3, 200);
    int n = 0;
    const char * text = muharaf_ocr_recognize(ctx, rgb.data(), 32, 96, 3, &n);
    require(text && std::string(text) == "A", "Muharaf RGB recognize");
    // Height 48 input resizes to height 96 with width round(w*2) = 104 -> T=26.
    std::vector<uint8_t> tall(52 * 48, 200);
    text = muharaf_ocr_recognize_gray(ctx, tall.data(), 52, 48, &n);
    require(text && std::string(text) == "A", "Muharaf resize path");
    int steps = 0, classes = 0;
    muharaf_ocr_last_logits(ctx, &steps, &classes);
    require(steps == 26, "Muharaf resized width strides");
    muharaf_ocr_free(ctx);
}

void verify_placement(crispembed_paddle_batch * batch, uint64_t groups, uint64_t steps) {
    auto placement = crispembed_paddle_batch_placement_v1(batch);
    auto stats = crispembed_paddle_batch_stats(batch);
    require(placement.shared_vision_steps == groups && placement.shared_prefill_steps == groups &&
                placement.shared_decode_steps == steps && placement.shared_decode_steps == stats.shared_steps &&
                placement.gpu_decode_projection_steps == stats.gpu_projection_steps,
            "packed group counts and legacy stats");
    const auto * description = crispembed_paddle_batch_device_description(batch);
    require(!batch || (description && *description), "device description");
    const bool cpu = !batch || std::string(crispembed_paddle_batch_backend(batch)) == "CPU" ||
                     qwen2vl_ocr::paddle_software_device(description);
    for (uint64_t value : { placement.gpu_vision_projection_steps, placement.gpu_vision_attention_steps,
                            placement.gpu_prefill_projection_steps, placement.gpu_prefill_attention_steps,
                            placement.gpu_prefill_kv_steps })
        require(value <= (cpu ? 0 : groups), "GPU vision/prefill placement bounds");
    for (uint64_t value :
         { placement.gpu_decode_projection_steps, placement.gpu_decode_attention_steps, placement.gpu_decode_kv_steps })
        require(value <= (cpu ? 0 : steps), "GPU decode placement bounds");
}

void verify_prefill(qwen2vl_ocr_context * engine, sample & a, sample & b) {
    // One invalid input must not contaminate the valid pair. b is capped
    // immediately and has the same patch grid but different image content.
    using namespace qwen2vl_ocr;
    paddle_sequence x, invalid, y;
    std::vector<paddle_input> jobs{ { &x, a.pixels.data(), a.w, a.h, 3, a.prompt, a.n },
                                    { &invalid, nullptr, 1, 1, 1, "OCR:", 2 },
                                    { &y, b.pixels.data(), b.w, b.h, 3, b.prompt, b.n } };
    paddle_placement placement;
    require(paddle_prefill_batch(engine, jobs, &placement), "compatible prefill");
    require(placement.vision.shared == 1 && placement.prefill.shared == 1 && placement.decode.shared == 0,
            "invalid lane excluded from placement");
    require(jobs[0].success && !jobs[1].success && jobs[2].success && jobs[0].shared_width == 2 &&
                jobs[2].shared_width == 2,
            "isolated invalid input");
    require(x.kv.buf && y.kv.buf && x.kv.buf != y.kv.buf && !invalid.kv.buf, "independent allocations");
    require(y.result.ok && !y.result.eos && y.result.capped && !x.result.ok, "independent first-token cap");
    require(a.expected.confidences.front() != b.expected.confidences.front(), "different pixel activations");
    require(std::abs(x.result.confidences.front() - a.expected.confidences.front()) < 2e-5f &&
                std::abs(y.result.confidences.front() - b.expected.confidences.front()) < 2e-5f,
            "batched vision/prefill parity");
    require(!paddle_decode(engine, { &x, &x }, &placement), "duplicate lane rejected");
    require(paddle_decode(engine, { &x }, &placement) &&
                std::abs(x.result.confidences.back() - a.expected.confidences[1]) < 2e-5f,
            "survivor KV parity");
    require(placement.decode.shared == 0, "failed or scalar decode counted");
    // The CPU-only control must see all actual operations, including both
    // writes to every layer of each cache. A detector returning all zeroes
    // would otherwise pass the public API's CPU-negative test.
    if (std::string(paddle_backend(engine)) == "CPU") {
        require(!paddle_hardware_gpu(engine), "CPU advertised as GPU");
        require(placement.vision.projections == 1 && placement.vision.attention == 1, "observed both vision graphs");
        require(placement.prefill.projections == 1 && placement.prefill.attention == 1 && placement.prefill.kv == 1,
                "observed packed prefill operations");
        paddle_sequence left, right;
        jobs = { { &left, a.pixels.data(), a.w, a.h, 3, a.prompt, 2 },
                 { &right, b.pixels.data(), b.w, b.h, 3, b.prompt, 2 } };
        require(paddle_prefill_batch(engine, jobs, &placement) && jobs[0].success && jobs[1].success &&
                    paddle_decode(engine, { &right, &left }, &placement),
                "packed decode placement control");
        require(placement.vision.shared == 2 && placement.prefill.shared == 2 && placement.decode.shared == 1 &&
                    placement.decode.projections == 1 && placement.decode.attention == 1 && placement.decode.kv == 1,
                "observed packed decode operations");
    }
}

// A short backend smoke test for machines with Mesa but no physical GPU.
// Explicit opt-in only. CPU fallback and accidental hardware selection fail.
void exercise_software_vulkan() {
    fixture_file file;
    fixture(file.path.c_str(), true);
    auto * batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 2);
    require(batch, "Vulkan fixture load");
    const char * name = crispembed_paddle_batch_backend(batch);
    const char * device = crispembed_paddle_batch_device_description(batch);
    require(name && std::string(name).find("Vulkan") == 0 && device && *device &&
                qwen2vl_ocr::paddle_software_device(device),
            "expected software Vulkan device");
    sample a(28, 28, 2, "OCR:", 17), b(28, 28, 2, "OCR:", 120);
    auto * x = a.submit(batch);
    auto * y = b.submit(batch);
    require(crispembed_paddle_step(batch) == 0, "software Vulkan step");
    verify_placement(batch, 1, 1);
    auto stats = crispembed_paddle_batch_stats(batch);
    require(stats.peak_prefill_width == 2 && stats.peak_width == 2 && stats.decoded_tokens == 2,
            "software Vulkan batch width");
    std::printf("Software backend %s (%s), prefill=2 decode=2 hardware steps=0\n", name, device);
    crispembed_paddle_batch_free(batch);
    for (auto * r : { x, y }) {
        int n = 0;
        const auto * ids = crispembed_paddle_tokens(r, &n);
        require(crispembed_paddle_poll(r) == CRISPEMBED_PADDLE_EOS && crispembed_paddle_terminal_token(r) == 2 &&
                    n == 2 && ids && ids[0] == 3 && ids[1] == 2,
                "software Vulkan token IDs and EOS");
        crispembed_paddle_request_free(r);
    }
    std::puts("Both software Vulkan requests returned [3, 2] with verified EOS");
}

void exercise_capacity() {
    // Exercise the configured graph-size bound rather than extrapolating
    // from a two-layer, two-lane test.
    fixture_file file;
    fixture(file.path.c_str(), true, 32);
    auto * batch = crispembed_paddle_batch_init(file.path.c_str(), 1, qwen2vl_ocr::kPaddleBatchLimit);
    require(batch, "max-width model load");
    std::vector<crispembed_paddle_request *> requests;
    for (int i = 0; i < qwen2vl_ocr::kPaddleBatchLimit; ++i) {
        sample s(28, 28, 2, "OCR:", uint8_t(i * 13));
        requests.push_back(s.submit(batch));
    }
    require(crispembed_paddle_step(batch) == 0, "max-width shared decode");
    auto stats = crispembed_paddle_batch_stats(batch);
    require(stats.peak_prefill_width == qwen2vl_ocr::kPaddleBatchLimit &&
                stats.peak_width == qwen2vl_ocr::kPaddleBatchLimit && stats.shared_steps == 1,
            "max-width graph");
    verify_placement(batch, 1, 1);
    crispembed_paddle_batch_free(batch);
    for (auto * r : requests) {
        require(crispembed_paddle_terminal_token(r) == 2, "max-width EOS");
        crispembed_paddle_request_free(r);
    }
}

void set_variable(const char * name, const char * value) {
#ifdef _WIN32
    require(_putenv_s(name, value) == 0, "setting test variable");
#else
    require(setenv(name, value, 1) == 0, "setting test variable");
#endif
}

void exercise_priority() {
    fixture_file file;
    fixture(file.path.c_str(), true);
    set_variable("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT", "");
    auto * batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 3);
    require(batch, "priority model load");
    auto sched = [&] { return crispembed_paddle_batch_schedule_v1(batch); };
    auto s = sched();
    require(s.interactive_weight == 3 && !s.bulk_queued && !s.interactive_queued && !s.bulk_admitted &&
                !s.interactive_admitted && !s.contention_admissions,
            "default priority schedule snapshot");
    std::vector<uint8_t> pixels(28 * 28 * 3, 17);
    auto submit = [&](int priority, uint8_t value = 17) {
        std::fill(pixels.begin(), pixels.end(), value);
        return crispembed_paddle_submit_priority(batch, pixels.data(), 28, 28, 3, "OCR:", 2, priority);
    };
    require(!submit(2) && !submit(-1), "unknown priority class rejected");
    require(
        !crispembed_paddle_submit_priority(batch, pixels.data(), 0, 28, 3, "OCR:", 2, CRISPEMBED_PADDLE_INTERACTIVE),
        "priority path keeps input bounds");
    // Six waiting requests fill 2 * slots. Within each class the requests are
    // FIFO; smooth WRR with a 3:1 interactive:bulk weight yields I,I,B,I,I,B
    // across the three active slots and the next three admissions.
    auto * b1 = submit(CRISPEMBED_PADDLE_BULK, 1);
    auto * i1 = submit(CRISPEMBED_PADDLE_INTERACTIVE, 2);
    auto * i2 = submit(CRISPEMBED_PADDLE_INTERACTIVE, 3);
    auto * b2 = crispembed_paddle_submit(batch, pixels.data(), 28, 28, 3, "OCR:", 2);
    auto * i3 = submit(CRISPEMBED_PADDLE_INTERACTIVE, 5);
    auto * i4 = submit(CRISPEMBED_PADDLE_INTERACTIVE, 6);
    require(b1 && i1 && i2 && b2 && i3 && i4, "mixed priority submit");
    require(!submit(CRISPEMBED_PADDLE_BULK), "combined queue capacity applies");
    s = sched();
    require(s.bulk_queued == 2 && s.interactive_queued == 4 && !s.interactive_admitted && !s.bulk_admitted,
            "waiting classes reported separately");
    require(crispembed_paddle_step(batch) == 3, "first mixed admission wave");
    auto done = [](crispembed_paddle_request * r) { return crispembed_paddle_poll(r) == CRISPEMBED_PADDLE_EOS; };
    auto waiting = [](crispembed_paddle_request * r) { return crispembed_paddle_poll(r) == CRISPEMBED_PADDLE_PENDING; };
    require(done(i1) && done(i2) && done(b1) && waiting(i3) && waiting(i4) && waiting(b2),
            "weighted class order I,I,B before the next interactive turn");
    s = sched();
    require(s.bulk_queued == 1 && s.interactive_queued == 2 && s.bulk_admitted == 1 && s.interactive_admitted == 2 &&
                s.contention_admissions == 3,
            "first wave schedule counters");
    require(crispembed_paddle_step(batch) == 0, "second mixed admission wave");
    require(done(i3) && done(i4) && done(b2), "all mixed requests completed");
    s = sched();
    require(s.bulk_admitted == 2 && s.interactive_admitted == 4 && s.contention_admissions == 5 && !s.bulk_queued &&
                !s.interactive_queued,
            "final mixed schedule counters");
    for (auto * r : { i1, i2, i3, i4, b1, b2 }) crispembed_paddle_request_free(r);
    crispembed_paddle_batch_free(batch);

    // Equal weights alternate the classes instead of giving interactive work
    // a threefold share.
    set_variable("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT", "1");
    batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 3);
    require(batch && sched().interactive_weight == 1, "equal priority weight accepted");
    std::vector<crispembed_paddle_request *> requests;
    for (int i = 0; i < 3; ++i) requests.push_back(submit(CRISPEMBED_PADDLE_BULK, uint8_t(10 + i)));
    for (int i = 0; i < 3; ++i) requests.push_back(submit(CRISPEMBED_PADDLE_INTERACTIVE, uint8_t(20 + i)));
    require(crispembed_paddle_step(batch) == 3 && done(requests[3]) && done(requests[0]) && done(requests[4]) &&
                waiting(requests[1]) && waiting(requests[2]) && waiting(requests[5]),
            "equal weight alternates I,B,I");
    require(crispembed_paddle_step(batch) == 0 && done(requests[1]) && done(requests[5]) && done(requests[2]),
            "equal weight alternates B,I,B");
    s = sched();
    require(s.bulk_admitted == 3 && s.interactive_admitted == 3 && s.contention_admissions == 5,
            "equal weight counters");
    for (auto * r : requests) crispembed_paddle_request_free(r);
    crispembed_paddle_batch_free(batch);

    for (const char * invalid : { "0", "65", "1x", "-1", "18446744073709551616" }) {
        set_variable("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT", invalid);
        require(!crispembed_paddle_batch_init(file.path.c_str(), 1, 3), "invalid interactive weight fails closed");
    }
    set_variable("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT", "64");
    batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 1);
    require(batch && sched().interactive_weight == 64, "maximum interactive weight accepted");
    crispembed_paddle_batch_free(batch);
    set_variable("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT", "");
}

void exercise_admission() {
    fixture_file file;
    fixture(file.path.c_str(), false);
    auto open = [&] { return crispembed_paddle_batch_init(file.path.c_str(), 1, 3); };
    set_variable("CRISPEMBED_PADDLE_ACTIVE_PIXELS", "1568");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_BYTES", "4704");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", "0");
    auto * batch = open();
    require(batch && !crispembed_paddle_batch_admission(batch).pixel_limit, "disabled admission ignored overrides");
    crispembed_paddle_batch_free(batch);
    set_variable("CRISPEMBED_PADDLE_ADMISSION", "1");
    for (const char * invalid : { "0", "1x", "-1", "18446744073709551616" }) {
        set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", invalid);
        require(!open(), "invalid budget must fail closed");
    }

    set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", "8");
    batch = open();
    require(batch, "admission model load");
    // Changing the environment cannot affect a live engine.
    set_variable("CRISPEMBED_PADDLE_ACTIVE_PIXELS", "");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_BYTES", "");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", "");
    std::vector<uint8_t> pixels(28 * 56 * 4, 178);
    auto submit = [&](int height, int channels, int tokens) {
        return crispembed_paddle_submit(batch, pixels.data(), 28, height, channels, "OCR:", tokens);
    };
    auto stats = [&] { return crispembed_paddle_batch_admission(batch); };
    require(stats().pixel_limit == 1568 && stats().byte_limit == 4704 && stats().token_limit == 8,
            "immutable per-engine budget");
    require(!submit(57, 1, 1) && !submit(56, 4, 1) && !submit(28, 1, 9) && stats().oversized_requests == 3 &&
                !stats().queued_requests,
            "oversized work must never block FIFO");
    auto * first = submit(28, 3, 7);
    auto * second = submit(28, 3, 2);
    auto * third = submit(28, 3, 1);
    require(first && second && third && crispembed_paddle_step(batch) == 3, "token backpressure");
    auto s = stats();
    require(s.active_requests == 1 && s.active_pixels == 784 && s.active_bytes == 2352 && s.active_tokens == 7 &&
                s.queued_requests == 2 && s.queued_pixels == 1568 && s.queued_bytes == 4704 && s.queued_tokens == 3 &&
                s.deferred_turns == 1 && s.admitted_requests == 1,
            "live reservations, no bypass by fitting tail");
    require(crispembed_paddle_cancel(first) && stats().active_tokens == 7, "keep reservation until actual retirement");
    require(crispembed_paddle_step(batch) == 0 && crispembed_paddle_poll(second) == CRISPEMBED_PADDLE_LIMIT &&
                crispembed_paddle_poll(third) == CRISPEMBED_PADDLE_LIMIT,
            "resume FIFO at exact image limits");
    s = stats();
    require(s.admitted_requests == 3 && s.cancelled == 1 && s.truncated == 2 && !s.eos && !s.active_requests &&
                !s.active_pixels && !s.active_bytes && !s.active_tokens && !s.queued_requests,
            "retired budgets released while callers retain results");
    for (auto * r : { first, second, third }) crispembed_paddle_request_free(r);

    for (bool byte_pressure : { false, true }) {
        auto * a = byte_pressure ? submit(28, 4, 2) : submit(56, 1, 2);
        auto * b = submit(28, 3, 2);
        require(a && b && crispembed_paddle_step(batch) == 1 && crispembed_paddle_poll(a) == CRISPEMBED_PADDLE_LIMIT &&
                    crispembed_paddle_poll(b) == CRISPEMBED_PADDLE_PENDING,
                "defer on aggregate input cost");
        require(crispembed_paddle_step(batch) == 0 && crispembed_paddle_poll(b) == CRISPEMBED_PADDLE_LIMIT,
                "deferred head resumes");
        crispembed_paddle_request_free(a);
        crispembed_paddle_request_free(b);
    }
    require(stats().deferred_turns == 3, "distinct token, pixel and byte deferrals");

    // The document parser stages twice the lane count before any step.
    std::vector<crispembed_paddle_request *> staged;
    for (int i = 0; i < 6; ++i) {
        auto * request = submit(28, 3, 4);
        require(request, "ingress independent of active budget");
        staged.push_back(request);
    }
    require(crispembed_paddle_step(batch) == 6 && stats().active_tokens == 8 && stats().active_requests == 2,
            "shared pair reaches all three active limits");
    require(crispembed_paddle_cancel(staged.back()), "cancel deferred crop");
    int turns = 0;
    for (;;) {
        int n = crispembed_paddle_step(batch);
        require(n >= 0 && ++turns <= 12, "drain staged crops under pressure");
        if (!n) break;
    }
    s = stats();
    require(s.admitted_requests == 12 && s.truncated == 11 && s.cancelled == 1 && !s.queued_requests &&
                !s.active_requests && crispembed_paddle_batch_stats(batch).peak_width == 2,
            "staged completion and queued cancellation accounting");
    for (auto * r : staged) crispembed_paddle_request_free(r);
    // Valid ingress, but the synthetic model only has a 512-token context.
    // A failed prefill must release its share of a mixed active batch.
    const std::string too_long(1024, 'A');
    first = crispembed_paddle_submit(batch, pixels.data(), 28, 28, 3, too_long.c_str(), 2);
    second = submit(28, 3, 2);
    require(first && second && crispembed_paddle_step(batch) == 0 &&
                crispembed_paddle_poll(first) == CRISPEMBED_PADDLE_ERROR &&
                crispembed_paddle_poll(second) == CRISPEMBED_PADDLE_LIMIT && stats().failed == 1 &&
                !stats().active_requests && !stats().active_tokens,
            "prefill failure releases budget independently");
    crispembed_paddle_request_free(first);
    crispembed_paddle_request_free(second);
    first = submit(28, 3, 8);
    second = submit(28, 3, 8);
    require(first && second && crispembed_paddle_step(batch) == 2, "pending active and deferred requests");
    crispembed_paddle_batch_free(batch);
    for (auto * r : { first, second }) {
        require(crispembed_paddle_poll(r) == CRISPEMBED_PADDLE_CANCELLED, "teardown retires requests");
        crispembed_paddle_request_free(r);
    }
}

void exercise_memory() {
    fixture_file file;
    fixture(file.path.c_str(), false);
    auto open = [&] { return crispembed_paddle_batch_init(file.path.c_str(), 1, 3); };
    set_variable("CRISPEMBED_PADDLE_ADMISSION", "off");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "100");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES", "200");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES", "2");
    auto * disabled = open();
    auto off = crispembed_paddle_batch_memory_v1(disabled);
    require(disabled && !off.reserve_bytes && !off.recover_bytes && off.recover_samples == 2 &&
                crispembed_paddle_batch_observe_memory(disabled, 0) == CRISPEMBED_PADDLE_MEMORY_DISABLED,
            "memory feedback requires admission");
    crispembed_paddle_batch_free(disabled);

    set_variable("CRISPEMBED_PADDLE_ADMISSION", "1");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_PIXELS", "1568");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_BYTES", "4704");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", "8");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "");
    require(!open(), "memory recover without reserve rejected");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "200");
    require(!open(), "memory recovery must exceed reserve");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "0");
    require(!open(), "zero memory reserve rejected");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "100");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES", "0");
    require(!open(), "zero recovery sample count rejected");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES", "1x");
    require(!open(), "malformed recovery sample count rejected");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES", "2");

    auto * batch = open();
    require(batch, "memory model load");
    auto mem = [&] { return crispembed_paddle_batch_memory_v1(batch); };
    auto m = mem();
    require(m.reserve_bytes == 100 && m.recover_bytes == 200 && m.recover_samples == 2 && !m.constrained &&
                !m.backoffs && !m.rejections,
            "memory config snapshot");
    require(crispembed_paddle_batch_observe_memory(batch, 150) == CRISPEMBED_PADDLE_MEMORY_WITHIN_BUDGET &&
                !mem().constrained,
            "within memory budget");
    std::vector<uint8_t> pixels(28 * 56 * 4, 178);
    auto submit = [&](int height, int channels, int tokens) {
        return crispembed_paddle_submit(batch, pixels.data(), 28, height, channels, "OCR:", tokens);
    };
    auto stats = [&] { return crispembed_paddle_batch_admission(batch); };
    auto * first = submit(28, 3, 7);
    auto * second = submit(28, 3, 2);
    require(first && second && crispembed_paddle_step(batch) == 2, "memory backpressure setup");
    require(stats().active_requests == 1 && stats().queued_requests == 1 && stats().deferred_turns == 1,
            "token budget holds second request");
    require(crispembed_paddle_batch_observe_memory(batch, 99) == CRISPEMBED_PADDLE_MEMORY_CONSTRAINED &&
                mem().constrained == 1 && mem().backoffs == 1 && !mem().rejections && stats().active_requests == 1,
            "memory pressure constrains without dropping active work");
    require(crispembed_paddle_cancel(first) && crispembed_paddle_step(batch) == 1 &&
                crispembed_paddle_poll(second) == CRISPEMBED_PADDLE_PENDING,
            "constrained engine does not admit after capacity frees");
    require(stats().active_requests == 0 && stats().queued_requests == 1 && stats().deferred_turns == 2 &&
                mem().rejections == 1,
            "memory admission rejection accounted separately");
    require(crispembed_paddle_cancel(second) && crispembed_paddle_step(batch) == 0,
            "cancel deferred request while constrained");
    require(crispembed_paddle_batch_observe_memory(batch, 150) == CRISPEMBED_PADDLE_MEMORY_CONSTRAINED &&
                mem().constrained == 1 && mem().backoffs == 1,
            "between thresholds keeps constraint");
    require(crispembed_paddle_batch_observe_memory(batch, 200) == CRISPEMBED_PADDLE_MEMORY_RECOVERING &&
                mem().constrained == 1,
            "one recovery sample is pending");
    require(crispembed_paddle_batch_observe_memory(batch, 199) == CRISPEMBED_PADDLE_MEMORY_CONSTRAINED &&
                mem().constrained == 1,
            "below recovery threshold resets streak");
    require(crispembed_paddle_batch_observe_memory(batch, 200) == CRISPEMBED_PADDLE_MEMORY_RECOVERING &&
                crispembed_paddle_batch_observe_memory(batch, 300) == CRISPEMBED_PADDLE_MEMORY_RECOVERED &&
                !mem().constrained,
            "consecutive high samples recover");
    auto * third = submit(28, 3, 2);
    require(third && crispembed_paddle_step(batch) == 0 && crispembed_paddle_poll(third) == CRISPEMBED_PADDLE_LIMIT,
            "admissions resume after recovery");
    for (auto * r : { first, second, third }) crispembed_paddle_request_free(r);
    crispembed_paddle_batch_free(batch);

    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES", "");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES", "");
    set_variable("CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE", "1");
    require(!open(), "sample device without memory reserve rejected");

    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "100");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES", "200");
    set_variable("CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE", "1");
    batch = open();
    require(batch, "device memory sampling model load");
    uint64_t free_bytes = 0, total_bytes = 0;
    require(crispembed_paddle_batch_device_memory(batch, &free_bytes, &total_bytes) && free_bytes > 0 &&
                total_bytes >= free_bytes,
            "backend device memory query");
    require(crispembed_paddle_batch_sample_device_memory(batch) == CRISPEMBED_PADDLE_MEMORY_WITHIN_BUDGET &&
                !crispembed_paddle_batch_memory_v1(batch).constrained,
            "device sampler within configured reserve");
    crispembed_paddle_batch_free(batch);

    // A reserve above the machine's reported total forces the auto sampler to
    // constrain admissions at step time.
    set_variable("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES", "1152921504606846976");
    set_variable("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES", "2305843009213693952");
    batch = open();
    require(batch, "device memory pressure model load");
    auto * blocked = crispembed_paddle_submit(batch, pixels.data(), 28, 28, 3, "OCR:", 2);
    require(blocked && crispembed_paddle_step(batch) == 1 &&
                crispembed_paddle_poll(blocked) == CRISPEMBED_PADDLE_PENDING &&
                crispembed_paddle_batch_memory_v1(batch).constrained == 1 &&
                crispembed_paddle_batch_memory_v1(batch).backoffs == 1 &&
                crispembed_paddle_batch_admission(batch).deferred_turns == 1,
            "auto device sample constrains before admission");
    require(crispembed_paddle_cancel(blocked) && crispembed_paddle_step(batch) == 0,
            "cancelled request releases constrained queue");
    crispembed_paddle_request_free(blocked);
    crispembed_paddle_batch_free(batch);
    set_variable("CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE", "");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_PIXELS", "");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_BYTES", "");
    set_variable("CRISPEMBED_PADDLE_ACTIVE_TOKENS", "");
}

void exercise_cancel_race() {
    fixture_file file;
    fixture(file.path.c_str(), true);
    auto * batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 2);
    require(batch, "race model load");
    const auto limits = crispembed_paddle_batch_admission(batch);
    require(limits.pixel_limit == 64000000 && limits.byte_limit == (256u << 20) && limits.token_limit == 16384,
            "default admission limits");
    sample job(28, 28, 2, "OCR:", 4);
    for (int i = 0; i < 8; ++i) {
        auto * survivor = job.submit(batch);
        auto * target = job.submit(batch);
        std::atomic<bool> start{ false };
        bool cancelled = false;
        std::thread other([&] {
            while (!start.load()) std::this_thread::yield();
            cancelled = crispembed_paddle_cancel(target) == 1;
        });
        start.store(true);
        const int remaining = crispembed_paddle_step(batch);
        other.join();
        require(remaining == 0 && crispembed_paddle_terminal_token(survivor) == 2, "survivor unaffected");
        if (cancelled) {
            require(crispembed_paddle_poll(target) == CRISPEMBED_PADDLE_CANCELLED &&
                        crispembed_paddle_terminal_token(target) == -1 && !crispembed_paddle_text(target),
                    "cancelled request published output");
        } else {
            require(crispembed_paddle_poll(target) == CRISPEMBED_PADDLE_EOS &&
                        crispembed_paddle_terminal_token(target) == 2 && crispembed_paddle_text(target),
                    "completed request lost output");
        }
        require(!crispembed_paddle_cancel(target), "terminal state changed twice");
        const auto counts = crispembed_paddle_batch_admission(batch);
        require(!counts.active_requests && !counts.queued_requests && counts.eos >= uint64_t(i + 1) &&
                    counts.eos + counts.cancelled == counts.admitted_requests,
                "cancellation and completion must release exactly once");
        crispembed_paddle_request_free(target);
        crispembed_paddle_request_free(survivor);
    }
    crispembed_paddle_batch_free(batch);
}

void exercise(bool eos) {
    fixture_file file;
    fixture(file.path.c_str(), eos);
    sample a(56, 56, 7, "OCR:", 0), b(84, 56, 2, "Table Recognition:", 255), c(112, 84, 4, "Formula Recognition:", 87);
    auto * scalar = qwen2vl_ocr_init(file.path.c_str(), 1);
    require(scalar, "loading scalar graph");
    a.scalar(scalar);
    b.scalar(scalar);
    c.scalar(scalar);
    sample d(56, 56, 1, "OCR:", 224);
    d.scalar(scalar);
    verify_prefill(scalar, a, d);
    qwen2vl_ocr_free(scalar);
    require(a.expected.completion_ids.size() >= 2 && a.expected.completion_ids[0] == 3 &&
                a.expected.completion_ids[1] == (eos ? 2 : 4),
            "controlled greedy transition");
    require(a.expected.eos == eos && b.expected.eos == eos, "EOS on exact cap");
    require(a.expected.confidences.size() >= 2 && b.expected.confidences.size() >= 2 &&
                a.expected.confidences[1] != b.expected.confidences[1],
            "distinct histories");
    auto * batch = crispembed_paddle_batch_init(file.path.c_str(), 1, 3);
    require(batch, "loading batch graph");
    verify_placement(batch, 0, 0);
    auto *ra = a.submit(batch), *rb = b.submit(batch), *cancel = a.submit(batch);
    // Fill the waiting queue, cancel a waiter in the middle, and replace it
    // without advancing the driver. The other requests must retain FIFO order.
    auto * waiting = a.submit(batch);
    auto * extra = b.submit(batch);
    auto * last = c.submit(batch);
    require(!crispembed_paddle_submit(batch, a.pixels.data(), a.w, a.h, 3, "OCR:", a.n), "queue overflow rejected");
    require(crispembed_paddle_cancel(extra) == 1, "queued cancellation");
    auto * replacement = a.submit(batch);
    for (auto * r : { waiting, last, replacement }) {
        require(crispembed_paddle_cancel(r) == 1, "waiting request retained");
        crispembed_paddle_request_free(r);
    }
    require(crispembed_paddle_poll(extra) == CRISPEMBED_PADDLE_CANCELLED, "reclaimed waiter retains status");
    crispembed_paddle_request_free(extra);
    require(crispembed_paddle_step(batch) == (eos ? 0 : 2), "initial decode step");
    auto stats = crispembed_paddle_batch_stats(batch);
    require(stats.peak_prefill_width == 2 && stats.peak_width == 3 && stats.shared_steps == 1 &&
                stats.decoded_tokens == 3,
            "shared graph width");
    verify_placement(batch, 1, 1);
    if (!eos) {
        require(crispembed_paddle_poll(ra) == CRISPEMBED_PADDLE_PENDING, "surviving sequence");
        require(crispembed_paddle_cancel(cancel) == 1, "active cancellation");
        require(crispembed_paddle_poll(cancel) == CRISPEMBED_PADDLE_CANCELLED, "cancel status");
    }
    auto * rc = c.submit(batch);
    std::fill(c.pixels.begin(), c.pixels.end(), 255);
    int turns = 0;
    for (;;) {
        int n = crispembed_paddle_step(batch);
        require(n >= 0 && ++turns < 12, "draining continuous decode");
        if (!n) break;
    }
    stats = crispembed_paddle_batch_stats(batch);
    if (!eos) require(stats.shared_steps == 4 && stats.decoded_tokens == 11, "slot refill before long request ends");
    verify_placement(batch, 1, eos ? 1 : 4);
    crispembed_paddle_batch_free(batch);
    a.check(ra);
    b.check(rb);
    c.check(rc);
    if (!eos) {
        require(!crispembed_paddle_text(cancel), "cancelled partial text");
        crispembed_paddle_request_free(cancel);
    } else
        a.check(cancel);
}
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    try {
        set_variable("CRISPEMBED_PADDLE_BATCH", "1");
        set_variable("CRISPEMBED_PADDLE_ADMISSION", "off");
        if (argc == 3 &&
            (std::string(argv[1]) == "--write-fixture" || std::string(argv[1]) == "--write-repeat-fixture")) {
            require(!std::filesystem::exists(argv[2]), "refusing to replace existing file");
            fixture(argv[2], std::string(argv[1]) == "--write-fixture");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--software-vulkan") {
            exercise_software_vulkan();
            return 0;
        }
        require(argc == 1,
                "usage: test-paddle-sequence [--write-fixture FILE | --write-repeat-fixture FILE | --software-vulkan]");
        verify_placement(nullptr, 0, 0);
        for (const char * name : { "Mesa llvmpipe (LLVM 17.0)", "LaVaPiPe", "Google SwiftShader", "softpipe", "" })
            require(qwen2vl_ocr::paddle_software_device(name), "software renderer exclusion");
        require(!qwen2vl_ocr::paddle_software_device("NVIDIA T4"), "hardware renderer classification");
        exercise(false);
        exercise(true);
        exercise_waraqa();
        exercise_heocr();
        exercise_heocr_crnn();
        exercise_uvdoc();
        exercise_heocr_table_det();
        exercise_pylaia();
        exercise_muharaf();
        exercise_capacity();
        exercise_priority();
        exercise_admission();
        exercise_memory();
        exercise_cancel_race();
        std::puts("Paddle VLM shared graph, scalar parity, EOS, cancellation and slot reuse passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "paddle batch test: %s\n", e.what());
        return 1;
    }
}


namespace {
// Synthetic HeOCR 48 px CRNN GGUF: tiny widths, same six-conv / collapse /
// positional-conv / transformer / head graph.  Zero weights leave the head
// bias as the only signal (class 1 "א" wins at every timestep; CTC collapses
// repeats to one character).  The second fixture adds the pointed/fullypointed
// convention metadata and a zero-weight correction stage.
void heocr_crnn_fixture(const char * path, bool with_convention) {
    constexpr int H = 4, FFN = 8;
    ggml_context * g = ggml_init({ 16u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "heocr_crnn");
    gguf_set_val_str(f, "general.name", "HeOCR CRNN synthetic graph check");
    gguf_set_val_u32(f, "heocr.format_version", 1);
    gguf_set_val_str(f, "heocr.version", "synthetic");
    gguf_set_val_u32(f, "heocr.line_height", 48);
    gguf_set_val_u32(f, "heocr.max_width", 2048);
    gguf_set_val_u32(f, "heocr.min_width", 4);
    gguf_set_val_u32(f, "heocr.stride", 4);
    gguf_set_val_u32(f, "heocr.height_stride", 16);
    gguf_set_val_u32(f, "heocr.num_classes", 3);
    const char * alphabet[] = { "\xd7\x90", " " }; // א, space
    gguf_set_arr_str(f, "heocr.alphabet", alphabet, 2);
    gguf_set_val_f32(f, "heocr.min_confidence", 0.0f);
    gguf_set_val_str(f, "heocr.resample", "bilinear");
    gguf_set_val_f32(f, "heocr.margin_y", 0.05f);
    gguf_set_val_u32(f, "heocr.canonical_marks", 0);
    gguf_set_val_u32(f, "heocr.hidden_size", H);
    gguf_set_val_u32(f, "heocr.ffn_size", FFN);
    gguf_set_val_u32(f, "heocr.num_layers", 1);
    gguf_set_val_u32(f, "heocr.num_heads", 1);
    gguf_set_val_u32(f, "heocr.head_dim", H);
    const uint32_t channels[] = { 2, 2, 2, 2, 2, 2 };
    gguf_set_arr_data(f, "heocr.cnn_channels", GGUF_TYPE_UINT32, channels, 6);
    const int32_t pool_kh[] = { 2, 2, 0, 2, 0, 2 };
    const int32_t pool_kw[] = { 2, 2, 0, 1, 0, 1 };
    gguf_set_arr_data(f, "heocr.cnn_pool_kh", GGUF_TYPE_INT32, pool_kh, 6);
    gguf_set_arr_data(f, "heocr.cnn_pool_kw", GGUF_TYPE_INT32, pool_kw, 6);
    gguf_set_val_u32(f, "heocr.collapse_kernel_h", 3);
    gguf_set_val_u32(f, "heocr.collapse_kernel_w", 1);
    gguf_set_val_u32(f, "heocr.pos_kernel", 7);
    gguf_set_val_u32(f, "heocr.pos_pad", 3);
    gguf_set_val_str(f, "heocr.activation_quant", "none");
    if (with_convention) {
        gguf_set_val_str(f, "heocr.conventions", "[\"modern\", \"biblical\", \"liturgical\"]");
        gguf_set_val_u32(f, "heocr.num_conventions", 3);
        gguf_set_val_u32(f, "heocr.router.nconv", 3);
        const int mid = 2;
        std::vector<float> zeros(3 * H * mid, 0.f);
        gguf_set_arr_data(f, "heocr.router.w1", GGUF_TYPE_FLOAT32, zeros.data(), (int)zeros.size());
        std::vector<float> b1(3 * mid, 0.f);
        gguf_set_arr_data(f, "heocr.router.b1", GGUF_TYPE_FLOAT32, b1.data(), (int)b1.size());
        std::vector<float> w2(3 * mid * 3, 0.f);
        gguf_set_arr_data(f, "heocr.router.w2", GGUF_TYPE_FLOAT32, w2.data(), (int)w2.size());
        std::vector<float> b2(3 * 3, 0.f);
        gguf_set_arr_data(f, "heocr.router.b2", GGUF_TYPE_FLOAT32, b2.data(), (int)b2.size());
        const int32_t cpoints[] = { 0, 0, 0 };
        gguf_set_arr_data(f, "heocr.router.cpoints", GGUF_TYPE_INT32, cpoints, 3);
        gguf_set_val_f32(f, "heocr.router.cfloor", -1000000.f);
        gguf_set_val_f32(f, "heocr.router.cmargin", 0.2f);
        const int32_t eligible[] = { 0, 1, 1 };
        gguf_set_arr_data(f, "heocr.router.eligible", GGUF_TYPE_INT32, eligible, 3);
    }
    auto tensor4 = [&](const char * name, int ne0, int ne1, int ne2, int ne3) {
        auto * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        std::fill_n(static_cast<float *>(t->data), (size_t)ne0 * ne1 * ne2 * ne3, 0.f);
        gguf_add_tensor(f, t);
        return t;
    };
    auto tensor2 = [&](const char * name, int ne0, int ne1) { return tensor4(name, ne0, ne1, 1, 1); };
    auto tensor1 = [&](const char * name, int ne0) { return tensor4(name, ne0, 1, 1, 1); };
    for (int i = 0; i < 6; i++) {
        const std::string p = "cnn." + std::to_string(i) + ".";
        const int in_ch = i == 0 ? 1 : 2;
        tensor4((p + "weight").c_str(), 3, 3, in_ch, 2); // ggml [kw,kh,ic,oc]
        tensor1((p + "bias").c_str(), 2);
    }
    tensor4("collapse.weight", 1, 3, 2, H);
    tensor1("collapse.bias", H);
    tensor2("positional.pos.weight", H, 7); // ggml [hidden, 7]
    tensor1("positional.pos.bias", H);
    auto norm = [&](const char * name) {
        auto * w = tensor1((std::string(name) + ".weight").c_str(), H);
        std::fill_n(static_cast<float *>(w->data), H, 1.f);
        tensor1((std::string(name) + ".bias").c_str(), H);
    };
    norm("enc.blk.0.norm1");
    tensor2("enc.blk.0.attn.qkv.weight", H, 3 * H);
    tensor1("enc.blk.0.attn.qkv.bias", 3 * H);
    tensor2("enc.blk.0.attn.out.weight", H, H);
    tensor1("enc.blk.0.attn.out.bias", H);
    norm("enc.blk.0.norm2");
    tensor2("enc.blk.0.ffn.up.weight", H, FFN);
    tensor1("enc.blk.0.ffn.up.bias", FFN);
    tensor2("enc.blk.0.ffn.down.weight", FFN, H);
    tensor1("enc.blk.0.ffn.down.bias", H);
    norm("enc.norm");
    tensor2("head.weight", H, 3);
    auto * head_bias = tensor1("head.bias", 3);
    static_cast<float *>(head_bias->data)[1] = 2.f;
    static_cast<float *>(head_bias->data)[2] = -20.f;
    const bool ok = gguf_write_to_file(f, path, false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic HeOCR CRNN GGUF");
}

void exercise_heocr_crnn() {
    fixture_file file;
    heocr_crnn_fixture(file.path.c_str(), false);
    heocr_crnn_context * ctx = heocr_crnn_init(file.path.c_str(), 1);
    require(ctx, "loading synthetic HeOCR CRNN GGUF");
    require(heocr_crnn_line_height(ctx) == 48 && heocr_crnn_max_width(ctx) == 2048 &&
                heocr_crnn_num_classes(ctx) == 3 && heocr_crnn_convention_count(ctx) == 0,
            "HeOCR CRNN metadata");
    for (int w : { 24, 32 }) {
        std::vector<uint8_t> gray((size_t)w * 48, 200);
        int n = 0;
        const char * text = heocr_crnn_recognize_gray(ctx, gray.data(), w, 48, &n);
        require(text && std::string(text) == "\xd7\x90", "HeOCR CRNN greedy CTC output");
        require(n == 2, "HeOCR CRNN UTF-8 byte length");
        require(heocr_crnn_last_confidence(ctx) > 0.5f, "HeOCR CRNN softmax confidence");
        require(heocr_crnn_last_accepted(ctx), "HeOCR CRNN confidence gate");
        require(std::string(heocr_crnn_last_visual(ctx)) == "\xd7\x90", "HeOCR CRNN visual text");
        int steps = 0, classes = 0;
        const float * logits = heocr_crnn_last_logits(ctx, &steps, &classes);
        require(logits && steps == w / 4 && classes == 3, "HeOCR CRNN logits shape");
        require(logits[classes * (steps - 1) + 1] > logits[classes * (steps - 1) + 2], "HeOCR CRNN head bias signal");
    }
    std::vector<uint8_t> rgb(32 * 48 * 3, 200);
    int n = 0;
    const char * text = heocr_crnn_recognize(ctx, rgb.data(), 32, 48, 3, &n);
    require(text && std::string(text) == "\xd7\x90", "HeOCR CRNN RGB recognize");
    require(std::string(heocr_crnn_logical_from_visual("\xd7\x9d\xd7\x95\xd7\x9c\xd7\xa9 123")) ==
                "123 \xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d",
            "HeOCR CRNN logical_with_order digits stay left");
    require(std::string(heocr_crnn_round_letters("o\xd7\x90o")) == "\xd7\xa1\xd7\x90\xd7\xa1",
            "HeOCR CRNN round letters between Hebrew");
    heocr_crnn_free(ctx);

    fixture_file conv_file;
    heocr_crnn_fixture(conv_file.path.c_str(), true);
    heocr_crnn_context * cctx = heocr_crnn_init(conv_file.path.c_str(), 1);
    require(cctx, "loading synthetic HeOCR CRNN convention GGUF");
    require(heocr_crnn_convention_count(cctx) == 3, "HeOCR CRNN convention count");
    require(std::string(heocr_crnn_convention_name(cctx, 1)) == "biblical", "HeOCR CRNN convention name");
    require(heocr_crnn_set_convention(cctx, 1) == 0, "HeOCR CRNN set convention");
    require(heocr_crnn_set_convention(cctx, 9) != 0, "HeOCR CRNN reject bad convention");
    std::vector<uint8_t> gray(32 * 48, 200);
    int cn = 0;
    const char * ctext = heocr_crnn_recognize_gray(cctx, gray.data(), 32, 48, &cn);
    require(ctext && std::string(ctext) == "\xd7\x90", "HeOCR CRNN convention decode");
    require(heocr_crnn_last_convention(cctx) == 1, "HeOCR CRNN last convention");
    require(heocr_crnn_set_convention(cctx, -1) == 0, "HeOCR CRNN auto convention");
    ctext = heocr_crnn_recognize_gray(cctx, gray.data(), 32, 48, &cn);
    require(ctext && std::string(ctext) == "\xd7\x90", "HeOCR CRNN auto convention decode");
    heocr_crnn_free(cctx);
}

void exercise_uvdoc() {
    fixture_file file;
    ggml_context * g = ggml_init({ 48u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "uvdoc");
    gguf_set_val_str(f, "general.name", "UVDoc synthetic graph check");
    gguf_set_val_u32(f, "uvdoc.format_version", 1);
    gguf_set_val_u32(f, "uvdoc.input_width", 488);
    gguf_set_val_u32(f, "uvdoc.input_height", 712);
    gguf_set_val_u32(f, "uvdoc.grid_rows", 45);
    gguf_set_val_u32(f, "uvdoc.grid_cols", 31);
    gguf_set_val_f32(f, "uvdoc.bent_deg", 7.5f);
    auto t4 = [&](const std::string & n, int k, int ic, int oc) {
        ggml_tensor * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, k, k, ic, oc);
        ggml_set_name(t, n.c_str());
        ggml_set_zero(t);
        gguf_add_tensor(f, t);
    };
    auto t1 = [&](const std::string & n, int c) {
        ggml_tensor * t = ggml_new_tensor_1d(g, GGML_TYPE_F32, c);
        ggml_set_name(t, n.c_str());
        ggml_set_zero(t);
        gguf_add_tensor(f, t);
    };
    auto conv = [&](const std::string & p, int k, int ic, int oc) {
        t4(p + ".weight", k, ic, oc);
        t1(p + ".bias", oc);
    };
    conv("head.0", 5, 3, 32);
    conv("head.1", 5, 32, 32);
    for (int b = 0; b < 3; b++) {
        conv("layer1." + std::to_string(b) + ".conv1", 5, 32, 32);
        conv("layer1." + std::to_string(b) + ".conv2", 5, 32, 32);
    }
    conv("layer2.downsample", 5, 32, 64);
    for (int b = 0; b < 4; b++) {
        conv("layer2." + std::to_string(b) + ".conv1", 5, b == 0 ? 32 : 64, 64);
        conv("layer2." + std::to_string(b) + ".conv2", 5, 64, 64);
    }
    conv("layer3.downsample", 5, 64, 128);
    for (int b = 0; b < 6; b++) {
        conv("layer3." + std::to_string(b) + ".conv1", 5, b == 0 ? 64 : 128, 128);
        conv("layer3." + std::to_string(b) + ".conv2", 5, 128, 128);
    }
    conv("bridge.1.0", 3, 128, 128);
    conv("bridge.2.0", 3, 128, 128);
    conv("bridge.3.0", 3, 128, 128);
    for (int k = 4; k <= 6; k++)
        for (int j = 0; j < 3; j++) conv("bridge." + std::to_string(k) + "." + std::to_string(j), 3, 128, 128);
    conv("bridge_concat", 1, 768, 128);
    conv("out.0", 5, 128, 32);
    conv("out.3", 5, 32, 2);
    t1("out.prelu", 1);
    const bool ok = gguf_write_to_file(f, file.path.c_str(), false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic UVDoc GGUF");

    uvdoc_context * ctx = uvdoc_init(file.path.c_str(), 2);
    require(ctx, "loading synthetic UVDoc GGUF");
    require(uvdoc_input_width(ctx) == 488 && uvdoc_input_height(ctx) == 712 && uvdoc_grid_rows(ctx) == 45 &&
                uvdoc_grid_cols(ctx) == 31 && std::fabs(uvdoc_bent_threshold(ctx) - 7.5f) < 1e-6f,
            "UVDoc metadata");
    std::vector<uint8_t> gray(64 * 48, 200);
    std::vector<float> grid(45 * 31 * 2, -1.0f);
    int rows = 0, cols = 0;
    require(uvdoc_grid(ctx, gray.data(), 64, 48, 1, grid.data(), (int)grid.size(), &rows, &cols) == 0 && rows == 45 &&
                cols == 31,
            "UVDoc grid run");
    for (float v : grid) require(std::fabs(v) < 1e-6f, "UVDoc zero-weight grid is uniform zero");
    int count = 0;
    const float * raw = uvdoc_last_grid(ctx, &count);
    require(raw && count == 2 * 45 * 31, "UVDoc raw grid shape");
    uint8_t * out = nullptr;
    int ow = 0, oh = 0, och = 0;
    float bend = 0.0f;
    // A constant grid has zero bend: the upstream flatten check leaves it as lies.
    require(uvdoc_flatten(ctx, gray.data(), 64, 48, 1, &out, &ow, &oh, &och, &bend) == 0 && out == nullptr,
            "UVDoc flat-sheet short circuit");
    uvdoc_free(ctx);
}

void exercise_heocr_table_det() {
    fixture_file file;
    ggml_context * g = ggml_init({ 8u << 20, nullptr, false });
    gguf_context * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", "heocr_table_det");
    gguf_set_val_str(f, "general.name", "HeOCR table detector synthetic graph check");
    gguf_set_val_u32(f, "heocr_table_det.format_version", 1);
    gguf_set_val_u32(f, "heocr_table_det.page_width", 384);
    gguf_set_val_u32(f, "heocr_table_det.page_height", 512);
    gguf_set_val_u32(f, "heocr_table_det.grid_rows", 32);
    gguf_set_val_u32(f, "heocr_table_det.grid_cols", 24);
    gguf_set_val_u32(f, "heocr_table_det.link_dim", 68);
    gguf_set_val_u32(f, "heocr_table_det.link_hidden", 240);
    gguf_set_val_f32(f, "heocr_table_det.score_threshold", 0.25f);
    const int ch[9] = { 16, 24, 32, 48, 64, 64, 80, 80, 64 };
    const int kk[9] = { 3, 3, 3, 3, 3, 3, 3, 3, 1 };
    auto t4 = [&](const std::string & n, int a, int b, int c, int d) {
        ggml_tensor * t = ggml_new_tensor_4d(g, GGML_TYPE_F32, a, b, c, d);
        ggml_set_name(t, n.c_str());
        ggml_set_zero(t);
        gguf_add_tensor(f, t);
    };
    auto t2 = [&](const std::string & n, int a, int b) {
        ggml_tensor * t = ggml_new_tensor_2d(g, GGML_TYPE_F32, a, b);
        ggml_set_name(t, n.c_str());
        ggml_set_zero(t);
        gguf_add_tensor(f, t);
        return t;
    };
    auto t1 = [&](const std::string & n, int a) {
        ggml_tensor * t = ggml_new_tensor_1d(g, GGML_TYPE_F32, a);
        ggml_set_name(t, n.c_str());
        ggml_set_zero(t);
        gguf_add_tensor(f, t);
        return t;
    };
    for (int i = 0; i < 9; i++) {
        const int ic = i == 0 ? 1 : ch[i - 1];
        t4("page." + std::to_string(i) + ".weight", kk[i], kk[i], ic, ch[i]);
        t1("page." + std::to_string(i) + ".bias", ch[i]);
    }
    t4("centers.weight", 1, 1, 64, 1);
    t1("centers.bias", 1);
    t4("distances.weight", 1, 1, 64, 4);
    auto * distances_bias = t1("distances.bias", 4);
    // ltrb distances of 1 page make every cell's box the full page, so all
    // equal-score candidates overlap and NMS keeps only the first.
    for (int i = 0; i < 4; i++) static_cast<float *>(distances_bias->data)[i] = 1.0f;
    t2("link.w1", 68, 240);
    t1("link.b1", 240);
    t2("link.w2", 240, 1);
    t1("link.b2", 1);
    const bool ok = gguf_write_to_file(f, file.path.c_str(), false);
    gguf_free(f);
    ggml_free(g);
    require(ok, "writing synthetic HeOCR table detector GGUF");

    heocr_table_det_context * ctx = heocr_table_det_init(file.path.c_str(), 2);
    require(ctx, "loading synthetic HeOCR table detector GGUF");
    require(heocr_table_det_page_width(ctx) == 384 && heocr_table_det_page_height(ctx) == 512 &&
                heocr_table_det_link_dim(ctx) == 68 && std::fabs(heocr_table_det_score_threshold(ctx) - 0.25f) < 1e-6f,
            "table detector metadata");
    std::vector<uint8_t> gray(64 * 48, 200);
    heocr_table_box boxes[12];
    const int n = heocr_table_det_detect_gray(ctx, gray.data(), 64, 48, boxes, 12);
    // sigmoid(0) = 0.5 everywhere and ltrb = 1 page spans the whole page, so
    // every peak overlaps and NMS keeps the first (surest) cell only.
    require(n == 1, "zero-weight detector keeps one full-page box after NMS");
    for (int i = 0; i < n; i++) {
        require(std::fabs(boxes[i].score - 0.5f) < 1e-5f, "zero-weight detector score sigmoid(0)");
        require(boxes[i].x1 > boxes[i].x0 && boxes[i].y1 > boxes[i].y0, "detector box geometry");
    }
    int count = 0;
    const float * center = heocr_table_det_last_center_logits(ctx, &count);
    require(center && count == 32 * 24, "table detector center logits shape");
    const float * ltrb = heocr_table_det_last_box_ltrb(ctx, &count);
    require(ltrb && count == 4 * 32 * 24, "table detector box_ltrb shape");
    std::vector<float> feats(2 * 68, 0.0f);
    float logits[2] = { 1.0f, 1.0f };
    require(heocr_table_det_continuation(ctx, feats.data(), 2, logits) == 0 && std::fabs(logits[0]) < 1e-6f &&
                std::fabs(logits[1]) < 1e-6f,
            "zero-weight link head logits");
    heocr_table_det_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
