#include "core/clean_exit.h"
#include "core/token_utf8.h"
#include "pix2struct.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int run(int argc, char ** argv) {
    if (argc < 4) return 2;
    const auto init = Clock::now();
    std::unique_ptr<pix2struct_context, decltype(&pix2struct_free)> context(byt5_init(argv[1], 2), pix2struct_free);
    if (!context) return 3;
    std::printf("{\"init_ms\":%.8f}\n", elapsed_ms(init));
    for (int i = 3; i < argc; ++i) {
        std::ifstream input(argv[i], std::ios::binary);
        if (!input) return 4;
        std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        if (text.empty() || text.size() > 511 || core_utf8::token_utf8_lossy(text.data(), int(text.size())) != text)
            return 5;
        const auto start = Clock::now();
        if (byt5_prepare_utf8(context.get(), text.data(), int(text.size())) != 0) return 6;
        const double encode = elapsed_ms(start);
        std::array<int32_t, 384> ids;
        const int count = byt5_generate_ids(context.get(), int(ids.size()) - 1, ids.data());
        if (count < 2 || ids[count - 1] != 1) return 7;
        std::string decoded;
        for (int index = 1; index < count - 1; ++index) {
            if (ids[index] < 3 || ids[index] >= 259) return 8;
            decoded += static_cast<char>(ids[index] - 3);
        }
        if (core_utf8::token_utf8_lossy(decoded.data(), int(decoded.size())) != decoded) return 9;
        double timing[3] = {};
        byt5_decode_timings(context.get(), timing);
        std::ofstream output(std::filesystem::path(argv[2]) / (std::to_string(i - 3) + ".txt"), std::ios::binary);
        if (!output.write(decoded.data(), decoded.size())) return 10;
        std::printf("{\"encode_ms\":%.8f,\"case_ms\":%.8f,\"prepare_cross_ms\":%.8f,"
                    "\"decode_step0_ms\":%.8f,\"decode_rest_ms\":%.8f,\"output_bytes\":%zu}\n",
                    encode, elapsed_ms(start), timing[0], timing[1], timing[2], decoded.size());
    }
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
