// minicpm_ocr.cpp - experimental MiniCPM-OCR-1.0 orchestrator (CPU).
//
//   preprocess (minicpm_ocr_tiles.h + minicpm_ocr_vision.cpp: overview + slices)
//   -> SigLIP vision + 4x projector per image (minicpm_ocr_vision.cpp)
//   -> prompt ids (shared qwen35_ocr::frontend_tokenizer, chat template per spec)
//   -> embedding injection at <|image_pad|> (overview first, slices row-major)
//   -> qwen35 decoder (src/qwen35_decoder.cpp) with 1-D positions written as
//      equal t/h/w axes, greedy decode, stop on 248044 / 248046.
//
// Default-off (CRISPEMBED_MINICPM_OCR). Not parity-qualified yet (no reference
// capture run); every rule is pinned to transformers 5.21.0 source in the
// decision table of docs/minicpm-ocr-inference-spec.md.
#include "minicpm_ocr.h"

#include "core/env_gate.h"
#include "core/generation_bounds.h"
#include "core/low_memory.h"
#include "ggml-cpu.h"
#include "minicpm_ocr_tiles.h"
#include "minicpm_ocr_vision.h"
#include "qwen35_decoder.h"
#include "qwen35_graph_decoder.h"
#include "qwen35_graph_kv_decoder.h"
#include "qwen35_frontend.h"
#include "qwen35_weight_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kImagePad = 248056, kImageStart = 248078, kImageEnd = 248079, kSliceStart = 248088, kSliceEnd = 248089,
              kImageIdStart = 248090, kImageIdEnd = 248091;
constexpr int kStopA = 248044, kStopB = 248046;
constexpr int kWidth = 1024, kMaxContext = 4096;
constexpr const char * kDefaultTask = "Text Recognition:";

// ---- debug dump (.npy, names follow tools/minicpm-ocr/reference.py) ----
void write_npy(const std::string & dir, const std::string & name, const void * data, const char * descr, size_t elem,
               const std::vector<size_t> & shape) {
    std::string dims;
    size_t count = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
        count *= shape[i];
    }
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    FILE * f = std::fopen((dir + "/" + name + ".npy").c_str(), "wb");
    if (!f) return;
    const unsigned char magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    const uint16_t len = uint16_t(header.size());
    const unsigned char lenb[2] = { uint8_t(len & 0xff), uint8_t(len >> 8) };
    std::fwrite(magic, 1, 8, f);
    std::fwrite(lenb, 1, 2, f);
    std::fwrite(header.data(), 1, header.size(), f);
    std::fwrite(data, elem, count, f);
    std::fclose(f);
}
void dump_f32(const std::string & dir, const std::string & name, const std::vector<float> & v, size_t cols) {
    if (dir.empty() || v.empty() || !cols || v.size() % cols) return;
    write_npy(dir, name, v.data(), "<f4", 4, { v.size() / cols, cols });
}
void dump_i32(const std::string & dir, const std::string & name, const std::vector<int> & v) {
    if (dir.empty()) return;
    std::vector<int32_t> w(v.begin(), v.end());
    write_npy(dir, name, w.data(), "<i4", 4, { w.size() });
}

} // namespace

struct minicpm_ocr_context {
    ggml_backend_t backend = nullptr;
    core_gguf::WeightLoad loaded;
    qwen35_ocr::frontend_tokenizer tok; // shared Qwen3.5 BPE (load_minicpm_ocr profile)
    minicpm_ocr::vision_weights vision;
    qwen35_ocr::decoder_weights decoder;
    qwen35_ocr::attention_config attention;
    qwen35_ocr::converted_weight_cache weights_cache;
    qwen35_ocr::graph_decoder graph_decoder;
    // Default-off speed paths (CRISPEMBED_QWEN35_GRAPH_DECODER, CRISPEMBED_MINICPM_OCR_VISION_F32).
    std::unique_ptr<qwen35_ocr::graph_kv_decoder> graph_kv;
    std::unique_ptr<minicpm_ocr::vision_f32_store> vision_f32;
    minicpm_ocr_tiles::config tiles;
    int threads = 1, max_tokens = 1024;
    std::string task = kDefaultTask, text, error;
    std::vector<int> ids;
    std::vector<float> confidences;
    ~minicpm_ocr_context() {
        graph_decoder.clear();
        weights_cache.clear();
        graph_kv.reset();
        vision_f32.reset();
        core_gguf::free_weights(loaded);
        if (backend) ggml_backend_free(backend);
    }
    const char * fail(const std::string & message) {
        text.clear();
        ids.clear();
        confidences.clear();
        error = message;
        return nullptr;
    }
};

namespace {

// Prompt (chat_template.jinja + MiniCPMOcrProcessor, transformers 5.21.0):
//   <|im_start|>user\n{image}\n{task}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
//   image = <image_id>0</image_id><image>{pad x N0}</image>{rows joined "\n";
//           row = (<slice>{pad x Ni}</slice>) x cols}
// No separator between </image> and the first <slice> (processing_minicpm_ocr.py:164-180).
// HF tokenizes the whole string after splitting on added tokens; every ordinary
// piece below is delimited by added tokens, so piecewise encoding is identical.
bool build_prompt(const qwen35_ocr::frontend_tokenizer & tok, const std::string & task,
                  const minicpm_ocr_tiles::plan & plan, std::vector<int> & ids) {
    ids.clear();
    auto text = [&](const std::string & s) {
        std::vector<int> piece;
        if (!tok.encode(s, piece)) return false;
        ids.insert(ids.end(), piece.begin(), piece.end());
        return true;
    };
    auto pads = [&](int n) { ids.insert(ids.end(), size_t(n), kImagePad); };
    if (!text("<|im_start|>user\n")) return false;
    ids.push_back(kImageIdStart);
    if (!text("0")) return false;
    ids.push_back(kImageIdEnd);
    ids.push_back(kImageStart);
    pads(plan.parts[0].tokens);
    ids.push_back(kImageEnd);
    int row = 0;
    for (size_t i = 1; i < plan.parts.size(); ++i) {
        if (plan.parts[i].row != row) {
            row = plan.parts[i].row;
            if (!text("\n")) return false;
        }
        ids.push_back(kSliceStart);
        pads(plan.parts[i].tokens);
        ids.push_back(kSliceEnd);
    }
    if (!text("\n" + task + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")) return false;
    return ids.size() < size_t(kMaxContext);
}

// Stage wall times on stderr, CRISPEMBED_MINICPM_OCR_TIMING=1 (default off; one clock read
// per stage when on). Lines follow the "  [time] <stage> <ms>" pattern of unlimited_ocr.cpp
// and are parsed by tools/kaggle/minicpm-ocr-bench. No computation depends on it.
struct stage_clock {
    bool on = core_env::on("CRISPEMBED_MINICPM_OCR_TIMING");
    std::chrono::steady_clock::time_point mark = std::chrono::steady_clock::now();
    double lap() {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
        mark = now;
        return ms;
    }
    void stage(const std::string & name, const std::string & extra = "") {
        const double ms = lap();
        if (on)
            std::fprintf(stderr, "  [time] minicpm_ocr.%s %.3fms%s%s\n", name.c_str(), ms, extra.empty() ? "" : " ",
                         extra.c_str());
    }
};

std::vector<float> equal_axes(int start, int count) {
    std::vector<float> axes(3 * size_t(count));
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < count; ++i) axes[a * size_t(count) + i] = float(start + i);
    return axes;
}

const char * recognize(minicpm_ocr_context & c, const uint8_t * pixels, int w, int h, int channels) {
    if (!core_env::on("CRISPEMBED_MINICPM_OCR") || !core_env::on("CRISPEMBED_QWEN35_OCR"))
        return c.fail("experimental gates off (CRISPEMBED_MINICPM_OCR and CRISPEMBED_QWEN35_OCR)");
    if (!pixels || w < 1 || h < 1 || w > 16384 || h > 16384 || int64_t(w) * h > 16777216 ||
        (channels != 1 && channels != 3 && channels != 4))
        return c.fail("invalid image dimensions or channels");
    stage_clock clk;
    const char * dump_env = std::getenv("CRISPEMBED_MINICPM_OCR_DUMP");
    const std::string dump = dump_env && *dump_env && std::strcmp(dump_env, "0") != 0 ? dump_env : "";
    std::vector<uint8_t> rgb;
    if (channels != 3) {
        rgb.resize(size_t(w) * h * 3);
        for (size_t i = 0; i < size_t(w) * h; ++i)
            for (int k = 0; k < 3; ++k) rgb[i * 3 + k] = pixels[i * channels + (channels == 1 ? 0 : k)];
        pixels = rgb.data();
    }
    minicpm_ocr_tiles::plan plan;
    std::vector<minicpm_ocr::image_part> parts;
    if (!minicpm_ocr::preprocess(pixels, w, h, c.tiles, plan, parts)) return c.fail("preprocessing failed");
    clk.stage("preprocess", "parts=" + std::to_string(parts.size()) + " grid=" + std::to_string(plan.grid.w) + "x" +
                                std::to_string(plan.grid.h));
    if (!dump.empty()) {
        std::string meta =
            "{\"grid\":[" + std::to_string(plan.grid.w) + "," + std::to_string(plan.grid.h) + "],\"parts\":[";
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto & p = parts[i];
            meta += std::string(i ? "," : "") + "{\"w\":" + std::to_string(p.width) +
                    ",\"h\":" + std::to_string(p.height) + ",\"tokens\":" + std::to_string(p.tokens) +
                    ",\"overview\":" + (p.overview ? "true" : "false") + ",\"row\":" + std::to_string(p.row) +
                    ",\"col\":" + std::to_string(p.col) + "}";
            write_npy(dump, "native_pixels_" + std::to_string(i), p.chw.data(), "<f4", 4,
                      { 3, size_t(p.height), size_t(p.width) });
        }
        meta += "]}\n";
        if (FILE * f = std::fopen((dump + "/native_meta.json").c_str(), "wb")) {
            std::fwrite(meta.data(), 1, meta.size(), f);
            std::fclose(f);
        }
    }
    std::vector<int> ids;
    if (!build_prompt(c.tok, c.task, plan, ids)) return c.fail("prompt exceeds the native context bound");
    dump_i32(dump, "input_ids", ids);
    clk.stage("prompt", "tokens=" + std::to_string(ids.size()));

    std::vector<float> merged;
    minicpm_ocr::vision_debug dbg;
    dbg.enabled = !dump.empty();
    // CRISPEMBED_MINICPM_OCR_VISION_BATCH (default on since 2026-11-02, =0 opts out): equally
    // sized consecutive parts (the slices) run as one graph of independent sequences.
    const bool batch = !core_env::explicitly_off("CRISPEMBED_MINICPM_OCR_VISION_BATCH");
    for (size_t i = 0; i < parts.size();) {
        const auto & p = parts[i];
        size_t count = 1;
        while (batch && i + count < parts.size() && count < 64 && parts[i + count].width == p.width &&
               parts[i + count].height == p.height)
            ++count;
        minicpm_ocr::vision_timing vt;
        const bool ok =
            count > 1 ? minicpm_ocr::encode_batch(c.vision, c.backend, parts.data() + i, int(count), c.threads, merged,
                                                  &dbg, clk.on ? &vt : nullptr)
                      : minicpm_ocr::encode(c.vision, c.backend, p, c.threads, merged, &dbg, clk.on ? &vt : nullptr);
        if (!ok) return c.fail("vision inference failed");
        const double total = clk.lap();
        if (clk.on)
            std::fprintf(stderr,
                         "  [time] minicpm_ocr.vision part=%zu %dx%d patches=%d tokens=%d total=%.3fms setup=%.3fms "
                         "encoder=%.3fms projector=%.3fms readback=%.3fms count=%zu\n",
                         i, p.width, p.height, int(count) * (p.width / 14) * (p.height / 14), int(count) * p.tokens,
                         total, vt.setup_ms, vt.encoder_ms, vt.projector_ms, vt.readback_ms, count);
        i += count;
    }
    if (!dump.empty()) {
        const size_t D = size_t(c.vision.width);
        dump_f32(dump, "model_vision_tower_embeddings", dbg.embeddings, D);
        dump_f32(dump, "model_vision_tower_encoder_layers_0", dbg.layer0, D);
        dump_f32(dump, "model_vision_tower_encoder_layers_6", dbg.layer6, D);
        dump_f32(dump, "model_vision_tower_encoder_layers_26", dbg.layer26, D);
        dump_f32(dump, "model_vision_tower_post_layernorm", dbg.post_ln, D);
        dump_f32(dump, "model_merger", dbg.merged, size_t(kWidth));
    }

    std::vector<float> hidden;
    if (!qwen35_ocr::embed_cpu(c.decoder.embedding, ids, hidden)) return c.fail("embedding failed");
    size_t image_token = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == kImagePad) {
            if ((image_token + 1) * kWidth > merged.size()) return c.fail("image embedding count mismatch");
            std::copy_n(merged.data() + image_token * kWidth, kWidth, hidden.data() + i * kWidth);
            ++image_token;
        }
    if (image_token * kWidth != merged.size()) return c.fail("image embedding count mismatch");
    clk.stage("embed", "image_tokens=" + std::to_string(image_token));

    auto * cache_ptr = core_env::on("CRISPEMBED_QWEN35_WEIGHT_CACHE") ? &c.weights_cache : nullptr;
    // position_ids = None -> arange expanded to 4 equal rows (qwen3_5 modeling:1247-1256); with equal
    // t/h/w axes the default mrope_section interleave is the identity, i.e. plain 1-D RoPE
    // over 64 of 256 dims (partial_rotary_factor 0.25), theta 1e7, rotate_half (NeoX) pairs.
    auto positions = equal_axes(0, int(ids.size()));
    qwen35_ocr::decoder_outputs current;
    // Snapshot once for the entire request. Never silently fall back after a
    // candidate failure, which would mix arithmetic within one decode.
    const bool graph = core_env::on("CRISPEMBED_MINICPM_OCR_GRAPH");
    // CRISPEMBED_QWEN35_GRAPH_DECODER (default on for MiniCPM, bound at init): the decoder as one ggml
    // graph per call with a persistent KV / delta-net state; logits go into current.logits
    // and the sequence length into current.cache.tokens, so the greedy loop is shared.
    auto * graph_kv = c.graph_kv.get();
    if (graph && graph_kv)
        return c.fail("the MiniCPM stateless graph gate and CRISPEMBED_QWEN35_GRAPH_DECODER are exclusive");
    if (graph_kv) graph_kv->reset();
    auto decode = [&](const float * input, const float * pos, int count, const qwen35_ocr::decoder_cache * previous) {
        if (graph_kv) {
            std::vector<std::vector<float>> layers;
            const bool capture = !previous && !dump.empty();
            current = {};
            if (!graph_kv->forward(input, count, c.threads, current.logits, capture ? &layers : nullptr,
                                   capture ? &current.norm : nullptr))
                return false;
            current.hidden = std::move(layers);
            current.cache.tokens = graph_kv->tokens();
            return true;
        }
        if (graph) return c.graph_decoder.run(c.decoder, c.attention, input, pos, count, c.threads, previous, current);
        return qwen35_ocr::decoder_cpu(c.decoder, c.attention, input, pos, 1, count, c.threads, previous, current,
                                       cache_ptr);
    };
    if (!decode(hidden.data(), positions.data(), int(ids.size()), nullptr)) return c.fail("decoder prefill failed");
    clk.stage("prefill",
              "tokens=" + std::to_string(ids.size()) + (graph_kv ? std::string(" graph=") + graph_kv->mode() : ""));
    if (!dump.empty()) {
        for (size_t i = 0; i < current.hidden.size(); ++i)
            dump_f32(dump, "model_language_model_layers_" + std::to_string(i), current.hidden[i], size_t(kWidth));
        dump_f32(dump, "model_language_model_norm", current.norm, size_t(kWidth));
        dump_f32(dump, "lm_head", current.logits, current.logits.size());
    }
    const size_t vocab = size_t(c.decoder.head->ne[1]);
    // Diagnostic teacher forcing for quantization A/B (default off, test-only):
    // CRISPEMBED_MINICPM_OCR_FORCE_IDS names a file of whitespace-separated token IDs
    // that replace the greedy choice step by step, so every generated position is
    // conditioned on the reference prefix; generation stops where the list ends.
    // CRISPEMBED_MINICPM_OCR_LOGITS_OUT appends each step's raw F32 vocabulary
    // scores (vocab floats per step) to a file. Unset, empty or "0" disables either.
    std::vector<int> forced;
    if (const char * fp = std::getenv("CRISPEMBED_MINICPM_OCR_FORCE_IDS"); fp && *fp && std::strcmp(fp, "0") != 0) {
        FILE * f = std::fopen(fp, "r");
        if (!f) return c.fail("CRISPEMBED_MINICPM_OCR_FORCE_IDS file unreadable");
        int v = 0;
        while (std::fscanf(f, "%d", &v) == 1) forced.push_back(v);
        std::fclose(f);
        if (forced.empty() || int(forced.size()) > c.max_tokens)
            return c.fail("forced ID list empty or above the token cap");
        for (int id : forced)
            if (id < 0 || size_t(id) >= vocab) return c.fail("forced ID outside the vocabulary");
    }
    FILE * logits_out = nullptr;
    if (const char * lp = std::getenv("CRISPEMBED_MINICPM_OCR_LOGITS_OUT"); lp && *lp && std::strcmp(lp, "0") != 0) {
        logits_out = std::fopen(lp, "wb");
        if (!logits_out) return c.fail("CRISPEMBED_MINICPM_OCR_LOGITS_OUT not writable");
    }
    struct file_closer {
        FILE *& f;
        ~file_closer() {
            if (f) std::fclose(f);
        }
    } close_logits{ logits_out };
    std::vector<double> step_ms;
    core_decode::repetition_guard repeat_guard;
    for (int step = 0; step < c.max_tokens; ++step) {
        if (current.logits.size() != vocab ||
            !std::all_of(current.logits.begin(), current.logits.end(), [](float x) { return std::isfinite(x); }))
            return c.fail("nonfinite or missing vocabulary scores");
        if (logits_out && std::fwrite(current.logits.data(), sizeof(float), vocab, logits_out) != vocab)
            return c.fail("logits output write failed");
        const auto best = std::max_element(current.logits.begin(), current.logits.end());
        const int id = forced.empty() ? int(best - current.logits.begin()) : forced[size_t(step)];
        double total = 0;
        for (float x : current.logits) total += std::exp(double(x) - *best);
        c.ids.push_back(id);
        c.confidences.push_back(float(std::exp(double(current.logits[size_t(id)]) - *best) / total));
        if (c.tok.is_stop(id)) break; // generation_config eos_token_id [248044, 248046]
        if (!forced.empty() && size_t(step) + 1 == forced.size()) break;
        if (forced.empty() && repeat_guard.push(id)) {
            core_decode::report_repetition_stop("minicpm_ocr", repeat_guard, step + 1);
            break;
        }
        if (step + 1 == c.max_tokens || current.cache.tokens >= kMaxContext) break;
        auto cache = std::move(current.cache);
        if (!qwen35_ocr::embed_cpu(c.decoder.embedding, { id }, hidden)) return c.fail("embedding failed");
        positions = equal_axes(cache.tokens, 1);
        if (!decode(hidden.data(), positions.data(), 1, &cache)) return c.fail("cached decoder failed");
        if (clk.on) step_ms.push_back(clk.lap()); // argmax + embed + one cached decoder step
    }
    if (clk.on) {
        clk.lap();
        double sum = 0;
        for (double v : step_ms) sum += v;
        auto sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        std::fprintf(stderr,
                     "  [time] minicpm_ocr.decode steps=%zu total=%.3fms mean=%.3fms p50=%.3fms max=%.3fms list=",
                     step_ms.size(), sum, step_ms.empty() ? 0.0 : sum / double(step_ms.size()),
                     sorted.empty() ? 0.0 : sorted[sorted.size() / 2], sorted.empty() ? 0.0 : sorted.back());
        for (size_t i = 0; i < step_ms.size(); ++i) std::fprintf(stderr, "%s%.1f", i ? "," : "", step_ms[i]);
        std::fprintf(stderr, "\n");
        // Generated IDs for out-of-process exactness checks (no dump directory needed).
        std::fprintf(stderr, "  [time] minicpm_ocr.ids n=%zu list=", c.ids.size());
        for (size_t i = 0; i < c.ids.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", c.ids[i]);
        std::fprintf(stderr, "\n");
    }
    if (!dump.empty()) {
        dump_i32(dump, "ids", c.ids);
        dump_f32(dump, "confidences", c.confidences, c.confidences.size());
        std::fprintf(stderr, "minicpm_ocr gen_ids (%zu):", c.ids.size());
        for (int id : c.ids) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }
    if (!c.tok.decode(c.ids, c.text)) return c.fail("output decoding failed");
    clk.stage("detokenize", "generated=" + std::to_string(c.ids.size()));
    return c.text.c_str();
}

} // namespace

extern "C" minicpm_ocr_context * minicpm_ocr_init(const char * path, int threads) {
    if (!core_env::on("CRISPEMBED_MINICPM_OCR") || !path || !*path || threads < 1 || threads > 256) return nullptr;
    if (!core_env::on("CRISPEMBED_QWEN35_OCR")) {
        std::fprintf(stderr, "minicpm_ocr: the reused qwen35 decoder also needs CRISPEMBED_QWEN35_OCR=1\n");
        return nullptr;
    }
    try {
        stage_clock clk;
        auto c = std::make_unique<minicpm_ocr_context>();
        c->threads = threads;
        std::string error;
        {
            std::unique_ptr<gguf_context, decltype(&core_gguf::free_metadata)> meta(core_gguf::open_metadata(path),
                                                                                    core_gguf::free_metadata);
            if (!meta) return nullptr;
            auto * m = meta.get();
            const bool ok = core_gguf::kv_str(m, "general.architecture", "") == "minicpm_ocr" &&
                            core_gguf::kv_u32(m, "minicpm_ocr.format_version", 0) == 1 &&
                            core_gguf::kv_str(m, "minicpm_ocr.downsample_mode", "") == "4x" &&
                            core_gguf::kv_bool(m, "minicpm_ocr.tie_word_embeddings", false) &&
                            core_gguf::kv_bool(m, "minicpm_ocr.zero_centered_text_norm", false);
            if (!ok) error = "not a minicpm_ocr format_version 1 / 4x GGUF";
            if (ok && !c->tok.load_minicpm_ocr(m)) error = "tokenizer metadata rejected";
            auto & t = c->tiles;
            t.scale_resolution = int(core_gguf::kv_u32(m, "minicpm_ocr.scale_resolution", 448));
            t.max_slice_nums = int(core_gguf::kv_u32(m, "minicpm_ocr.max_slice_nums", 9));
            t.patch_size = int(core_gguf::kv_u32(m, "minicpm_ocr.patch_size", 14));
            t.slice_mode = core_gguf::kv_bool(m, "minicpm_ocr.slice_mode", true);
            if (t.scale_resolution != 448 || t.max_slice_nums != 9 || t.patch_size != 14)
                error = "unaudited preprocessing parameters";
            const auto eos = core_gguf::kv_i32_array(m, "minicpm_ocr.source_eos_token_ids");
            if (eos != std::vector<int>{ kStopA, kStopB }) error = "EOS list differs from [248044, 248046]";
            auto & a = c->attention; // Qwen3.5-0.8B shape; theta 1e7, eps 1e-6
            a.theta = float(core_gguf::kv_f32(m, "minicpm_ocr.rope_theta", 10000000.0f));
            a.eps = float(core_gguf::kv_f32(m, "minicpm_ocr.text_rms_eps", 1e-6f));
            c->vision.eps = float(core_gguf::kv_f32(m, "minicpm_ocr.vision_ln_eps", 1e-6f));
            c->vision.merger_eps = float(core_gguf::kv_f32(m, "minicpm_ocr.merger_ln_eps", 1e-6f));
        }
        if (!error.empty()) {
            std::fprintf(stderr, "minicpm_ocr: %s\n", error.c_str());
            return nullptr;
        }
        c->backend = ggml_backend_cpu_init();
        if (!c->backend || !core_gguf::load_weights(path, c->backend, "minicpm-ocr", c->loaded)) return nullptr;
        if (!qwen35_ocr::map_small_decoder(c->loaded.tensors, c->decoder, 248100)) error = "decoder tensors";
        if (!error.empty() || !minicpm_ocr::map_vision(c->loaded.tensors, c->vision, error)) {
            std::fprintf(stderr, "minicpm_ocr: %s\n", error.c_str());
            return nullptr;
        }
        // Graph decoder default on for MiniCPM since 2026-11-02 (=0 opts out); it yields to
        // the exclusive stateless CRISPEMBED_MINICPM_OCR_GRAPH candidate unless forced with =1.
        const bool graph_kv_on = core_env::on("CRISPEMBED_QWEN35_GRAPH_DECODER") ||
                                 (!core_env::explicitly_off("CRISPEMBED_QWEN35_GRAPH_DECODER") &&
                                  !core_env::on("CRISPEMBED_MINICPM_OCR_GRAPH"));
        // Low-memory fallback (core/low_memory.h): the default F32 copies (vision matrices and the
        // graph decoder's "f32" matmul) add several GB. When the host cannot hold them, skip the
        // copies: F16 vision products and the "exact" decoder matmul, both token-identical on the
        // measured panels. CRISPEMBED_MINICPM_OCR_LOW_MEMORY=1 forces this, =0 disables the check.
        bool vision_f32 = !core_env::explicitly_off("CRISPEMBED_MINICPM_OCR_VISION_F32");
        bool decoder_f32 = graph_kv_on;
        {
            uint64_t extra = 0;
            if (vision_f32) extra += minicpm_ocr::vision_f32_bytes(c->vision);
            if (decoder_f32) extra += qwen35_ocr::graph_kv_decoder::f32_copy_bytes(c->decoder);
            if (extra && core_lowmem::skip_f32_copies("minicpm_ocr", "CRISPEMBED_MINICPM_OCR_LOW_MEMORY", extra))
                vision_f32 = decoder_f32 = false;
        }
        if (vision_f32) {
            c->vision_f32 = std::make_unique<minicpm_ocr::vision_f32_store>();
            if (!minicpm_ocr::upcast_vision_f32(c->vision, c->backend, *c->vision_f32)) {
                std::fprintf(stderr, "minicpm_ocr: F32 vision weight copy failed\n");
                return nullptr;
            }
        }
        if (graph_kv_on) {
            c->graph_kv = std::make_unique<qwen35_ocr::graph_kv_decoder>();
            if (!c->graph_kv->init(c->decoder, c->attention, c->backend, kMaxContext, decoder_f32)) {
                std::fprintf(stderr, "minicpm_ocr: graph decoder initialization failed\n");
                return nullptr;
            }
        }
        clk.stage("init");
        return c.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void minicpm_ocr_free(minicpm_ocr_context * c) {
    delete c;
}

extern "C" int minicpm_ocr_set_max_tokens(minicpm_ocr_context * c, int n) {
    if (!c || n < 1 || n > kMaxContext) return 0;
    c->max_tokens = n;
    return 1;
}

extern "C" int minicpm_ocr_get_max_tokens(const minicpm_ocr_context * c) {
    return c ? c->max_tokens : 0;
}

extern "C" int minicpm_ocr_set_prompt(minicpm_ocr_context * c, const char * prompt) {
    if (!c) return 0;
    if (!prompt || !*prompt) {
        c->task = kDefaultTask;
        return 1;
    }
    if (std::strlen(prompt) > 65536) return 0;
    c->task = prompt;
    return 1;
}

extern "C" const char * minicpm_ocr_recognize_raw(minicpm_ocr_context * c, const uint8_t * p, int w, int h, int ch,
                                                  int * len) {
    if (len) *len = 0;
    if (!c) return nullptr;
    c->text.clear();
    c->ids.clear();
    c->confidences.clear();
    c->error.clear();
    try {
        const char * text = recognize(*c, p, w, h, ch);
        if (text && len) *len = int(c->text.size());
        return text;
    } catch (...) {
        return c->fail("recognition exception");
    }
}

extern "C" const int * minicpm_ocr_token_ids(const minicpm_ocr_context * c, int * n) {
    if (n) *n = c ? int(c->ids.size()) : 0;
    return c && !c->ids.empty() ? c->ids.data() : nullptr;
}

extern "C" const float * minicpm_ocr_confidences(const minicpm_ocr_context * c, int * n) {
    if (n) *n = c ? int(c->confidences.size()) : 0;
    return c && !c->confidences.empty() ? c->confidences.data() : nullptr;
}

extern "C" const char * minicpm_ocr_last_error(const minicpm_ocr_context * c) {
    return c ? c->error.c_str() : "null context";
}
