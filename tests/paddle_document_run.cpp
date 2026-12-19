// SPDX-License-Identifier: Apache-2.0
// One-page CLI for the opt-in PP-DocLayoutV4 + PaddleOCR-VL-1.8 parser.
#include "paddle_document.h"
#include "paddle_placement_json.h"
#include "core/clean_exit.h"
#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "core/json.h"
#include "core/sha256.h"
#include "stb_image.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr const char * kSourceSha = "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61";

void check_profile(const std::string & path) {
    std::unique_ptr<gguf_context, decltype(&core_gguf::free_metadata)> meta(core_gguf::open_metadata(path.c_str()),
                                                                            core_gguf::free_metadata);
    if (!meta || core_gguf::kv_str(meta.get(), "general.architecture", "") != "qwen2vl" ||
        core_gguf::kv_str(meta.get(), "general.name", "").find("PaddleOCR-VL-1.8") == std::string::npos ||
        core_gguf::kv_str(meta.get(), "paddleocr_vl.source.safetensors_sha256", "") != kSourceSha ||
        core_gguf::kv_str(meta.get(), "paddleocr_vl.runtime_profile", "") != "upstream-1.5")
        throw std::runtime_error("expected PaddleOCR-VL-1.8 GGUF with pinned source metadata and upstream profile");
}

int integer(const std::string & value, int lo, int hi) {
    size_t end = 0;
    int n = std::stoi(value, &end);
    if (end != value.size() || n < lo || n > hi) throw std::invalid_argument("out of range");
    return n;
}

int usage() {
    std::cerr << "Usage: test-paddle-document-run --layout V4.gguf --model Paddle1.8.gguf --image page.png "
                 "[--max-tokens 2048] [--threads 4] [--batch-size 4] [--threshold 0.5] [--charts 0|1] [--seals 0|1] "
                 "[--rectify 0|1]\n";
    return 2;
}

int run(int argc, char ** argv) {
    std::string layout_path, model_path, image_path;
    paddle_document::options settings;
    int threads = 4;
    try {
        for (int i = 1; i < argc; ++i) {
            if (i + 1 == argc) return usage();
            const std::string key = argv[i], value = argv[++i];
            if (key == "--layout")
                layout_path = value;
            else if (key == "--model")
                model_path = value;
            else if (key == "--image")
                image_path = value;
            else if (key == "--max-tokens")
                settings.max_tokens = integer(value, 1, 8192);
            else if (key == "--threads")
                threads = integer(value, 1, 256);
            else if (key == "--batch-size")
                settings.slots = integer(value, 1, 16);
            else if (key == "--charts")
                settings.charts = integer(value, 0, 1) != 0;
            else if (key == "--seals")
                settings.seals = integer(value, 0, 1) != 0;
            else if (key == "--rectify")
                settings.rectify = integer(value, 0, 1) != 0;
            else if (key == "--threshold") {
                size_t end = 0;
                settings.threshold = std::stof(value, &end);
                if (end != value.size() || !std::isfinite(settings.threshold) || settings.threshold < 0 ||
                    settings.threshold > 1)
                    return usage();
            } else
                return usage();
        }
    } catch (const std::exception &) {
        return usage();
    }
    if (layout_path.empty() || model_path.empty() || image_path.empty()) return usage();
    if (settings.rectify && !core_env::on("CRISPEMBED_PADDLE_RECTIFY"))
        throw std::invalid_argument("--rectify 1 requires CRISPEMBED_PADDLE_RECTIFY=1");
    int width = 0, height = 0, channels = 0;
    if (!stbi_info(image_path.c_str(), &width, &height, &channels) || width < 2 || height < 2 || width > 32768 ||
        height > 32768 || int64_t(width) * height > 64000000)
        throw std::runtime_error("invalid or oversized page");
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> rgb(
        stbi_load(image_path.c_str(), &width, &height, &channels, 3), stbi_image_free);
    if (!rgb) throw std::runtime_error("page decode failed");
    check_profile(model_path);
    pp_doclayout_v4::Model layout(layout_path.c_str());
    std::unique_ptr<crispembed_paddle_batch, decltype(&crispembed_paddle_batch_free)> engine(
        crispembed_paddle_batch_init(model_path.c_str(), threads, settings.slots), crispembed_paddle_batch_free);
    if (!engine) throw std::runtime_error("Paddle batch init failed (enable CRISPEMBED_PADDLE_BATCH=1)");
    auto page = paddle_document::parse(layout, engine.get(), rgb.get(), width, height, settings);
    const auto stats = crispembed_paddle_batch_stats(engine.get());
    const char * backend = crispembed_paddle_batch_backend(engine.get());
    const char * device = crispembed_paddle_batch_device_description(engine.get());
    auto json = paddle_document::to_json(page);
    json.pop_back();
    std::cout << json << ",\"rgb_sha256\":\"" << core_sha256::bytes(rgb.get(), size_t(width) * height * 3) << "\""
              << ",\"layout\":\"PP-DocLayoutV4\",\"recognizer\":\"PaddleOCR-VL-1.8\",\"source_safetensors_sha256\":\""
              << kSourceSha << "\",\"backend\":\"" << core_json::json_escape_strict(backend ? backend : "unknown")
              << "\",\"device_description\":\"" << core_json::json_escape_strict(device ? device : "unknown")
              << "\",\"placement\":" << paddle_placement_json(engine.get())
              << ",\"decode_steps\":" << stats.decode_steps << ",\"shared_steps\":" << stats.shared_steps
              << ",\"peak_prefill_width\":" << stats.peak_prefill_width << ",\"peak_width\":" << stats.peak_width
              << ",\"gpu_projection_steps\":" << stats.gpu_projection_steps << "}" << std::endl;
    return page.complete() && std::cout ? 0 : 1;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        core_util::clean_exit(run(argc, argv));
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        core_util::clean_exit(1);
    }
}
