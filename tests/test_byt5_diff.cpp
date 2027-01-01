// Standalone ByT5 candidate probe. Raw arrays make the earliest divergent stage observable.

#include "pix2struct.h"
#include "crispembed_diff.h"
#include "core/clean_exit.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

bool dump(const std::filesystem::path & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), size);
    return out.good();
}

bool finite(const float * data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

void report(const char * name, const crispembed_diff::Ref & ref, const float * data, size_t count, int width) {
    const auto r = ref.compare(name, data, count, width);
    std::cout << std::setprecision(10) << "{\"stage\":\"" << name << "\",\"found\":" << (r.found ? "true" : "false")
              << ",\"elements\":" << count << ",\"cos_min\":" << r.cos_min << ",\"cos_mean\":" << r.cos_mean
              << ",\"cos_global\":" << r.cos_global << ",\"max_abs_error\":" << r.max_abs
              << ",\"mean_abs_error\":" << r.mean_abs << ",\"rms_error\":" << r.rms
              << ",\"native_norm\":" << r.mine_norm << ",\"reference_norm\":" << r.ref_norm
              << ",\"native_finite\":" << (finite(data, count) ? "true" : "false")
              << ",\"cos_pass\":" << (r.is_pass() ? "true" : "false") << "}\n";
}

} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: test-byt5-diff MODEL INPUT_UTF8 OUTPUT_DIR MAX_NEW_TOKENS [REFERENCE_DIR]\n";
        return 2;
    }
    const int max_tokens = std::stoi(argv[4]);
    if (max_tokens < 1 || max_tokens > 383) return 2;
    const std::filesystem::path out = argv[3];
    if (!std::filesystem::create_directory(out)) return 2;
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) return 2;
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (text.size() > 511) return 2;
    std::array<int32_t, 512> tokens;
    const int count = byt5_tokenize_utf8(text.data(), (int)text.size(), tokens.data());
    if (count < 1 || !dump(out / "inputs.i32", tokens.data(), count * sizeof(tokens[0]))) return 1;
    std::unique_ptr<pix2struct_context, decltype(&pix2struct_free)> ctx(byt5_init(argv[1], 2), pix2struct_free);
    if (!ctx) return 1;
    int hidden = 0;
    const float * encoded = byt5_encode_utf8(ctx.get(), text.data(), (int)text.size(), &hidden);
    if (!encoded || !dump(out / "encoder.f32", encoded, count * hidden * sizeof(float))) return 1;
    const int vocab_size = byt5_vocabulary_size(ctx.get());
    std::vector<float> logits(vocab_size);
    if (pix2struct_decode_step0(ctx.get(), logits.data()) != 0 ||
        !dump(out / "step0.f32", logits.data(), logits.size() * sizeof(float)))
        return 1;
    if (argc == 6) {
        const std::filesystem::path expected = argv[5];
        std::ifstream history(expected / "teacher_ids.i32", std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(history)), std::istreambuf_iterator<char>());
        if (bytes.empty() || bytes.size() % sizeof(int32_t) || bytes.size() > 383 * sizeof(int32_t)) return 1;
        std::vector<int32_t> ids(bytes.size() / sizeof(int32_t));
        std::memcpy(ids.data(), bytes.data(), bytes.size());
        std::vector<float> forced(ids.size() * vocab_size);
        if (byt5_decoder_logits(ctx.get(), ids.data(), (int)ids.size(), forced.data()) != 0 ||
            !dump(out / "teacher.f32", forced.data(), forced.size() * sizeof(float)))
            return 1;
        crispembed_diff::Ref ref;
        if (!ref.load((expected / "taps.gguf").string()) || ref.tensor_names().size() != 3) return 1;
        if (!finite(encoded, (size_t)count * hidden) || !finite(logits.data(), logits.size()) ||
            !finite(forced.data(), forced.size()))
            return 1;
        report("encoder", ref, encoded, (size_t)count * hidden, hidden);
        report("step0", ref, logits.data(), logits.size(), vocab_size);
        report("teacher", ref, forced.data(), forced.size(), vocab_size);
    }
    // Test the production preparation route too, which keeps hidden states on-device.
    const auto encoder_start = std::chrono::steady_clock::now();
    if (byt5_prepare_utf8(ctx.get(), text.data(), (int)text.size()) != 0) return 1;
    const auto encoder_end = std::chrono::steady_clock::now();
    std::array<int32_t, 384> generated;
    const int output_count = byt5_generate_ids(ctx.get(), max_tokens, generated.data());
    if (output_count < 1 || !dump(out / "generated.i32", generated.data(), output_count * sizeof(generated[0])))
        return 1;
    std::string decoded;
    for (int i = 1; i < output_count; ++i) {
        const int id = generated[i];
        if (id >= 3 && id < 259) decoded += static_cast<char>(id - 3);
    }
    double measured[3] = {};
    byt5_decode_timings(ctx.get(), measured);
    std::cout << "{\"backend\":" << std::quoted(byt5_graph_backend(ctx.get())) << ",\"graph_encoder_ms\":"
              << std::chrono::duration<double, std::milli>(encoder_end - encoder_start).count()
              << ",\"cross_setup_ms\":" << measured[0] << ",\"initial_step_ms\":" << measured[1]
              << ",\"subsequent_steps_ms\":" << measured[2] << ",\"subsequent_steps\":" << output_count - 2 << "}\n";
    return dump(out / "output.txt", decoded.data(), decoded.size()) ? 0 : 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
