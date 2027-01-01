// Standalone ByT5 candidate probe. Raw arrays make the earliest divergent stage observable.

#include "pix2struct.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

} // namespace

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "usage: test-byt5-diff MODEL INPUT_UTF8 OUTPUT_DIR MAX_NEW_TOKENS\n";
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
    std::vector<float> logits(byt5_vocabulary_size(ctx.get()));
    if (pix2struct_decode_step0(ctx.get(), logits.data()) != 0 ||
        !dump(out / "step0.f32", logits.data(), logits.size() * sizeof(float))) return 1;
    std::array<int32_t, 384> generated;
    const int output_count = byt5_generate_ids(ctx.get(), max_tokens, generated.data());
    if (output_count < 1 || !dump(out / "generated.i32", generated.data(), output_count * sizeof(generated[0]))) return 1;
    std::string decoded;
    for (int i = 1; i < output_count; ++i) {
        const int id = generated[i];
        if (id >= 3 && id < 259) decoded += static_cast<char>(id - 3);
    }
    return dump(out / "output.txt", decoded.data(), decoded.size()) ? 0 : 1;
}
