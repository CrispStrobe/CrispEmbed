// Diagnostic OXR completion-logits dump: one raw little-endian F32 row of
// vocabulary logits per generated position (prefill plus each cached decode).
// Uses the test-only stage observer; never part of ordinary inference.
//
//   test-oxr-logits-dump --logits-out FILE --model m.gguf --image page.png \
//       --prompt "..." --max-tokens 1024 --threads 4 [--hf-generation 1]
#include "oxr_test_common.h"
#include "core/clean_exit.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct dump_state {
    FILE * stream = nullptr;
    size_t row_width = 0;
    int rows = 0;
};

void observe(void * user, const char * name, const float * values, size_t count, const int64_t * shape, int ndim) {
    auto & state = *static_cast<dump_state *>(user);
    if (std::string(name) != "llm.logits") return;
    if (state.row_width == 0)
        state.row_width = count;
    else if (state.row_width != count)
        throw std::runtime_error("inconsistent llm.logits row width");
    if (!values || count != state.row_width || ndim != 2 || shape[0] != 1 || shape[1] != int64_t(count))
        throw std::runtime_error("unexpected llm.logits shape");
    if (std::fwrite(values, sizeof(float), count, state.stream) != count)
        throw std::runtime_error("cannot write logits row");
    ++state.rows;
}

int execute(int argc, char ** argv) {
    std::string logits_out;
    std::vector<char *> rest{ argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--logits-out" && i + 1 < argc)
            logits_out = argv[++i];
        else
            rest.push_back(argv[i]);
    }
    if (logits_out.empty()) throw std::invalid_argument("--logits-out is required");
    const auto opt = oxr_test::parse(int(rest.size()), rest.data());
    const auto img = oxr_test::load_image(opt.image);
    auto ctx = oxr_test::load_model(opt);
    dump_state state;
    state.stream = std::fopen(logits_out.c_str(), "wb");
    if (!state.stream) throw std::runtime_error("cannot open logits output");
    try {
        oxr_ocr_set_stage_observer(ctx.get(), observe, &state);
        int length = 0;
        const auto started = std::chrono::steady_clock::now();
        const char * text = oxr_ocr_recognize_raw(ctx.get(), img.rgb.data(), img.width, img.height, 3, &length);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        oxr_ocr_set_stage_observer(ctx.get(), nullptr, nullptr);
        if (!text || !oxr_ocr_last_ok(ctx.get())) throw std::runtime_error(oxr_ocr_last_error(ctx.get()));
        bool flushed_ok = std::fflush(state.stream) == 0;
        if (std::fclose(state.stream) != 0) flushed_ok = false;
        state.stream = nullptr;
        if (!flushed_ok) throw std::runtime_error("cannot flush logits output");
        int count = 0;
        const int32_t * ids = oxr_ocr_completion_ids(ctx.get(), &count);
        if (count < 0 || state.rows != count || state.row_width == 0)
            throw std::runtime_error("completion/logits row count mismatch");
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(12) << "{\"schema\":\"crispembed.oxr.logits-dump.v1\",\"rows\":" << state.rows
            << ",\"row_width\":" << state.row_width << ",\"completion_ids\":";
        oxr_test::array(out, ids, count);
        out << ",\"eos\":" << (oxr_ocr_stopped_eos(ctx.get()) ? "true" : "false")
            << ",\"capped\":" << (oxr_ocr_capped(ctx.get()) ? "true" : "false") << ",\"inference_ms\":" << elapsed_ms
            << ",\"text\":" << oxr_test::quote(std::string(text, size_t(length))) << "}\n";
        std::cout << out.str();
        return 0;
    } catch (...) {
        if (state.stream) std::fclose(state.stream);
        throw;
    }
}
} // namespace

int main(int argc, char ** argv) {
    int code = 2;
    try {
        code = execute(argc, argv);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "OXR logits dump: %s\n", error.what());
    }
    core_util::clean_exit(code);
}
