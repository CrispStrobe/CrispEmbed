// SPDX-License-Identifier: Apache-2.0
#include "paddle_document_api.h"
#include "paddle_document.h"
#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "core/json.h"
#include "core/sha256.h"
#include "core/paddle_placement_json.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

// This engine is private to the parser, unlike the public batch API whose
// counters are cumulative. Reset even on a failed previous parse.
crispembed_paddle_stats paddle_take_stats(crispembed_paddle_batch * b);

namespace {
constexpr const char * kSourceSha = "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61";

bool check_profile(const char * path) {
    std::unique_ptr<gguf_context, decltype(&core_gguf::free_metadata)> meta(core_gguf::open_metadata(path),
                                                                            core_gguf::free_metadata);
    return meta && core_gguf::kv_str(meta.get(), "general.architecture", "") == "qwen2vl" &&
           core_gguf::kv_str(meta.get(), "general.name", "").find("PaddleOCR-VL-1.8") != std::string::npos &&
           core_gguf::kv_str(meta.get(), "paddleocr_vl.source.safetensors_sha256", "") == kSourceSha &&
           core_gguf::kv_str(meta.get(), "paddleocr_vl.runtime_profile", "") == "upstream-1.5";
}
} // namespace

struct crispembed_paddle_document {
    pp_doclayout_v4::Model layout;
    paddle_document::options settings;
    std::unique_ptr<crispembed_paddle_batch, decltype(&crispembed_paddle_batch_free)> batch;
    std::mutex driver;

    crispembed_paddle_document(const char * layout_path, const char * path, int threads, paddle_document::options opts)
        : layout(layout_path), settings(opts),
          batch(crispembed_paddle_batch_init(path, threads, opts.slots), crispembed_paddle_batch_free) {}
};

int crispembed_paddle_document_abi(void) {
    return 1;
}

crispembed_paddle_document * crispembed_paddle_document_init(const char * layout_path, const char * recognizer_path,
                                                             int threads, int slots, int max_tokens, float threshold,
                                                             int charts, int seals) {
    return crispembed_paddle_document_init_ex(layout_path, recognizer_path, threads, slots, max_tokens, threshold,
                                              charts, seals, 0);
}

crispembed_paddle_document * crispembed_paddle_document_init_ex(const char * layout_path, const char * recognizer_path,
                                                                int threads, int slots, int max_tokens, float threshold,
                                                                int charts, int seals, int rectify) {
    try {
        if (!layout_path || !*layout_path || !recognizer_path || !*recognizer_path || threads < 1 || threads > 256 ||
            slots < 1 || slots > 16 || max_tokens < 1 || max_tokens > 8192 || !std::isfinite(threshold) ||
            threshold < 0 || threshold > 1 || (charts != 0 && charts != 1) || (seals != 0 && seals != 1) ||
            !core_env::on("CRISPEMBED_PP_DOCLAYOUT_V4") || !core_env::on("CRISPEMBED_PADDLE_BATCH") ||
            (rectify != 0 && (rectify != 1 || !core_env::on("CRISPEMBED_PADDLE_RECTIFY"))) ||
            !check_profile(recognizer_path))
            return nullptr;
        paddle_document::options options{ max_tokens, slots, threshold, charts != 0, seals != 0, rectify != 0 };
        auto engine = std::make_unique<crispembed_paddle_document>(layout_path, recognizer_path, threads, options);
        return engine->batch ? engine.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

const char * crispembed_paddle_document_parse(crispembed_paddle_document * engine, const uint8_t * rgb, size_t size,
                                              int width, int height, size_t * json_size) {
    if (!json_size) return nullptr;
    *json_size = 0;
    if (!engine || !rgb || width < 2 || height < 2 || width > 32768 || height > 32768 ||
        int64_t(width) * height > 64000000 || size != size_t(width) * height * 3)
        return nullptr;
    try {
        std::unique_lock<std::mutex> lock(engine->driver, std::try_to_lock);
        if (!lock) return nullptr;
        auto * batch = engine->batch.get();
        paddle_take_stats(batch);
        auto page = paddle_document::parse(engine->layout, batch, rgb, width, height, engine->settings);
        const auto stats = crispembed_paddle_batch_stats(batch);
        const char * backend = crispembed_paddle_batch_backend(batch);
        const char * device = crispembed_paddle_batch_device_description(batch);
        auto json = paddle_document::to_json(page);
        json.pop_back();
        std::ostringstream result;
        result.imbue(std::locale::classic());
        result << json << ",\"rgb_sha256\":\"" << core_sha256::bytes(rgb, size) << "\""
               << ",\"layout\":\"PP-DocLayoutV4\",\"recognizer\":\"PaddleOCR-VL-1.8\",\"source_safetensors_sha256\":\""
               << kSourceSha << "\",\"backend\":\"" << core_json::json_escape_strict(backend ? backend : "unknown")
               << "\",\"device_description\":\"" << core_json::json_escape_strict(device ? device : "unknown")
               << "\",\"placement\":" << paddle_placement_json(batch) << ",\"decode_steps\":" << stats.decode_steps
               << ",\"shared_steps\":" << stats.shared_steps << ",\"peak_prefill_width\":" << stats.peak_prefill_width
               << ",\"peak_width\":" << stats.peak_width << ",\"gpu_projection_steps\":" << stats.gpu_projection_steps
               << "}";
        auto bytes = result.str();
        auto owned = std::make_unique<char[]>(bytes.size() + 1);
        std::memcpy(owned.get(), bytes.c_str(), bytes.size() + 1);
        *json_size = bytes.size();
        return owned.release();
    } catch (...) {
        return nullptr;
    }
}

void crispembed_paddle_document_json_free(const char * json) {
    delete[] json;
}

void crispembed_paddle_document_free(crispembed_paddle_document * engine) {
    delete engine;
}
