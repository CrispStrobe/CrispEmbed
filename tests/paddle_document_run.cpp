// SPDX-License-Identifier: Apache-2.0
// One-page CLI for the opt-in PP-DocLayoutV4 + PaddleOCR-VL-1.8 parser.
#include "paddle_document.h"
#include "core/env_gate.h"
#include "core/clean_exit.h"
#include "paddle_document_api.h"
#include "core/json_value.h"
#include "stb_image.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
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
    std::unique_ptr<crispembed_paddle_document, decltype(&crispembed_paddle_document_free)> engine(
        crispembed_paddle_document_init_ex(layout_path.c_str(), model_path.c_str(), threads, settings.slots,
                                           settings.max_tokens, settings.threshold, settings.charts, settings.seals,
                                           settings.rectify),
        crispembed_paddle_document_free);
    if (!engine) throw std::runtime_error("check pinned model files and both Paddle opt-in gates");
    size_t size = 0;
    std::unique_ptr<const char, decltype(&crispembed_paddle_document_json_free)> json(
        crispembed_paddle_document_parse(engine.get(), rgb.get(), size_t(width) * height * 3, width, height, &size),
        crispembed_paddle_document_json_free);
    engine.reset(); // the returned page has independent ownership
    if (!json) throw std::runtime_error("Paddle document parse failed");
    auto page = core_json_value::parse(std::string(json.get(), size));
    std::cout.write(json.get(), size) << std::endl;
    return page.get("complete") && page.get("complete")->b && std::cout ? 0 : 1;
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
