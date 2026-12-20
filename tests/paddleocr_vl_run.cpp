// Resident-context, machine-readable native PaddleOCR-VL runner for
// tools/paddleocr_vl_validate.py compare. Test executable only.
//
// test-paddleocr-vl-run --model M.gguf --image I.png [--task ocr|table|formula|chart|spotting|seal]
//                       [--max-tokens N] [--threads N] [--repeat N] [--plain-greedy 0|1]
//
// --plain-greedy 1 (default) explicitly selects ngram=0 for PaddleOCR-VL via
// CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0 before init. Pass 0 to measure the
// actual production profile (or an explicit environment override) separately. Preprocessing/position/template gates are
// read from the environment exactly as in production
// (CRISPEMBED_PADDLEOCR_VL_PREPROC / _INTERP_POS / _TEMPLATE_V15).
#include "qwen2vl_ocr.h"
#include "core/clean_exit.h"
#include "core/env_gate.h"
#include "core/env_value.h"
#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::string quote(const std::string & s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out << buf;
            } else {
                out << c;
            }
        }
    }
    out << '"';
    return out.str();
}

std::string ids_json(const int32_t * ids, int n) {
    std::ostringstream out;
    out << '[';
    for (int i = 0; i < n; ++i) out << (i ? "," : "") << ids[i];
    out << ']';
    return out.str();
}

template <typename T> bool borrowed_equal(const T * values, int count, const std::vector<T> & owned) {
    return count >= 0 && size_t(count) == owned.size() &&
           (count == 0 || (values && std::equal(owned.begin(), owned.end(), values)));
}

const std::map<std::string, std::string> kPrompts = {
    { "ocr", "OCR:" },
    { "table", "Table Recognition:" },
    { "formula", "Formula Recognition:" },
    { "chart", "Chart Recognition:" },
    { "spotting", "Spotting:" },
    { "seal", "Seal Recognition:" },
};
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    std::string model, image, task = "ocr";
    int max_tokens = 512, threads = 4, repeat = 3, plain_greedy = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 == argc) {
            std::cerr << "missing option value\n";
            return 2;
        }
        const std::string value = argv[++i];
        try {
            if (key == "--model")
                model = value;
            else if (key == "--image")
                image = value;
            else if (key == "--task")
                task = value;
            else if (key == "--max-tokens")
                max_tokens = std::stoi(value);
            else if (key == "--threads")
                threads = std::stoi(value);
            else if (key == "--repeat")
                repeat = std::stoi(value);
            else if (key == "--plain-greedy")
                plain_greedy = std::stoi(value);
            else {
                std::cerr << "unknown option: " << key << '\n';
                return 2;
            }
        } catch (const std::exception &) {
            std::cerr << "invalid value for " << key << '\n';
            return 2;
        }
    }
    const auto prompt = kPrompts.find(task);
    if (model.empty() || image.empty() || prompt == kPrompts.end() || repeat < 1 || repeat > 100 || threads < 1 ||
        max_tokens < 1 || max_tokens > 8192 || (plain_greedy != 0 && plain_greedy != 1)) {
        std::cerr << "Usage: test-paddleocr-vl-run --model M --image I [--task ocr|table|formula|chart|spotting|seal] "
                     "[--max-tokens N] [--threads N] [--repeat N] [--plain-greedy 0|1]\n";
        return 2;
    }
    int w = 0, h = 0, channels = 0;
    unsigned char * raw = stbi_load(image.c_str(), &w, &h, &channels, 4);
    if (!raw || w <= 0 || h <= 0 || uint64_t(w) * h > 100000000ULL) {
        if (raw) stbi_image_free(raw);
        std::cerr << "image decode failed\n";
        return 2;
    }
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i)
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = raw[i * 4 + c]; // PIL convert("RGB") drops alpha.
    stbi_image_free(raw);

    // qwen2vl_ocr_set_generation_params is TeleOCR-only; PaddleOCR-VL reads its
    // no-repeat-ngram from the environment at init. The explicit greedy arm
    // sets it even for legacy checkpoints. Run 47154131370 and earlier did not
    // do this.
    if (plain_greedy) {
#ifdef _WIN32
        _putenv_s("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM", "0");
#else
        setenv("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM", "0", 1);
#endif
    }
    const auto started = std::chrono::steady_clock::now();
    qwen2vl_ocr_context * ctx = qwen2vl_ocr_init(model.c_str(), threads);
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (!ctx) {
        std::cerr << "model initialization failed\n";
        return 1;
    }
    if (!qwen2vl_ocr_set_prompt(ctx, prompt->second.c_str())) {
        std::cerr << "prompt rejected\n";
        qwen2vl_ocr_free(ctx);
        return 1;
    }
    qwen2vl_ocr_set_max_tokens(ctx, max_tokens);
    if (plain_greedy) qwen2vl_ocr_set_generation_params(ctx, 1.0f, 0.0f, 0.0f, 0); // TeleOCR only; 0 elsewhere

    std::vector<double> times;
    std::vector<std::string> runs;
    std::string first;
    qwen2vl_ocr::owned_result first_owned;
    for (int run = 0; run < repeat; ++run) {
        const auto t = std::chrono::steady_clock::now();
        qwen2vl_ocr::owned_result result;
        const bool ok = qwen2vl_ocr_recognize_owned(ctx, rgb.data(), w, h, 3, result);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        if (!ok || !result.ok || !qwen2vl_ocr_last_ok(ctx)) {
            std::cerr << "recognition failed\n";
            qwen2vl_ocr_free(ctx);
            return 1;
        }
        // Old C ABI accessors remain valid until the next request.
        int n_prompt = 0, n_completion = 0, n_confidences = 0;
        const int32_t * prompt_ids = qwen2vl_ocr_prompt_ids(ctx, &n_prompt);
        const int32_t * completion = qwen2vl_ocr_completion_ids(ctx, &n_completion);
        const float * confidences = qwen2vl_ocr_confidences(ctx, &n_confidences);
        const int32_t * grid = qwen2vl_ocr_grid_thw(ctx);
        if (!borrowed_equal(prompt_ids, n_prompt, result.prompt_ids) ||
            !borrowed_equal(completion, n_completion, result.completion_ids) ||
            !borrowed_equal(confidences, n_confidences, result.confidences) || !grid ||
            !std::equal(result.grid, result.grid + 3, grid) || bool(qwen2vl_ocr_stopped_eos(ctx)) != result.eos ||
            bool(qwen2vl_ocr_capped(ctx)) != result.capped ||
            qwen2vl_ocr_effective_max_tokens(ctx) != result.max_tokens ||
            qwen2vl_ocr_mean_confidence(ctx) != result.mean_confidence()) {
            std::cerr << "owned result differs from existing C ABI diagnostics\n";
            qwen2vl_ocr_free(ctx);
            return 1;
        }
        std::ostringstream one;
        one.imbue(std::locale::classic());
        one << std::setprecision(12) << "{\"grid_thw\":[" << result.grid[0] << ',' << result.grid[1] << ','
            << result.grid[2] << "],\"input_ids\":" << ids_json(result.prompt_ids.data(), int(result.prompt_ids.size()))
            << ",\"token_ids\":" << ids_json(result.completion_ids.data(), int(result.completion_ids.size()))
            << ",\"eos\":" << (result.eos ? "true" : "false") << ",\"capped\":" << (result.capped ? "true" : "false")
            << ",\"text\":" << quote(result.text) << ",\"raw_text\":" << quote(result.raw_text)
            << ",\"mean_confidence\":" << result.mean_confidence() << '}';
        runs.push_back(one.str());
        if (run == 0) {
            first = runs.back();
            first_owned = result;
        }
    }
    const char * effective_prompt_ptr = qwen2vl_ocr_get_prompt(ctx);
    const std::string effective_prompt = effective_prompt_ptr ? effective_prompt_ptr : "";
    const int effective_max = qwen2vl_ocr_effective_max_tokens(ctx);
    // A failed request must clear even a previously populated output, without
    // invalidating snapshots returned by earlier successful requests.
    qwen2vl_ocr::owned_result failed = first_owned;
    if (qwen2vl_ocr_recognize_owned(ctx, nullptr, w, h, 3, failed) || failed.ok || !failed.text.empty() ||
        !failed.completion_ids.empty() || qwen2vl_ocr_last_ok(ctx)) {
        std::cerr << "failed request leaked stale output\n";
        qwen2vl_ocr_free(ctx);
        return 1;
    }
    const std::string first_text = first_owned.text;
    qwen2vl_ocr_free(ctx);
    if (!first_owned.ok || first_owned.text != first_text || first_owned.completion_ids.empty()) {
        std::cerr << "owned result became invalid after engine teardown\n";
        return 1;
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    // Run 0 is cold; runs 1..N-1 are warm. Every run's output is retained so
    // timing never hides drift or stale resident-context state.
    out << std::setprecision(12) << first.substr(0, first.size() - 1) << ",\"engine\":\"crispembed-native\""
        << ",\"task\":" << quote(task) << ",\"prompt\":" << quote(effective_prompt) << ",\"max_tokens\":" << max_tokens
        << ",\"effective_max_tokens\":" << effective_max << ",\"plain_greedy\":" << (plain_greedy ? "true" : "false")
        << ",\"no_repeat_ngram_env\":"
        << quote(core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM")
                     ? core_env::value("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM")
                     : "")
        << ",\"device\":" << quote(core_env::on("QWEN2VL_OCR_FORCE_CPU") ? "cpu" : "auto") << ",\"threads\":" << threads
        << ",\"gates\":{\"preproc\":" << (core_env::on("CRISPEMBED_PADDLEOCR_VL_PREPROC") ? "true" : "false")
        << ",\"interp_pos\":" << (core_env::on("CRISPEMBED_PADDLEOCR_VL_INTERP_POS") ? "true" : "false")
        << ",\"template_v15\":"
        << (core_env::on("CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15")               ? "\"on\""
            : core_env::explicitly_off("CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15") ? "\"off\""
                                                                               : "\"metadata\"")
        << "},\"original_image_width\":" << w << ",\"original_image_height\":" << h
        << ",\"timing\":{\"load_ms\":" << load_ms << ",\"runs_ms\":[";
    for (size_t i = 0; i < times.size(); ++i) out << (i ? "," : "") << times[i];
    out << "],\"scope\":\"resident preprocess+vision+prefill+decode+detokenize+result copy\"},\"runs\":[";
    for (size_t i = 0; i < runs.size(); ++i) out << (i ? "," : "") << runs[i];
    out << "]}";
    std::cout << out.str() << '\n';
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
