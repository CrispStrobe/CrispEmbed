// Test driver only: compile lightonocr.cpp separately with the observation ABI.
// This file is not part of any production target or installed artifact.
#include "core/clean_exit.h"
#include "crispembed.h"
#include "lightonocr_test.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int run(int argc, char ** argv) {
    if (argc != 8) return 64;
    const int width = std::atoi(argv[3]), height = std::atoi(argv[4]);
    const int cap = std::atoi(argv[5]);
    if (width <= 0 || height <= 0 || cap <= 0) return 64;
    if (std::strcmp(argv[7], "auto") != 0) crispembed_set_gpu_backend(argv[7]);
    std::vector<unsigned char> pixels(size_t(width) * height * 3);
    FILE * file = std::fopen(argv[2], "rb");
    if (!file) return 65;
    const size_t count = std::fread(pixels.data(), 1, pixels.size(), file);
    const bool extra = std::fgetc(file) != EOF;
    std::fclose(file);
    if (count != pixels.size() || extra) return 65;
    const auto t0 = std::chrono::steady_clock::now();
    auto * context = lightonocr_init(argv[1], std::atoi(argv[6]));
    const auto t1 = std::chrono::steady_clock::now();
    if (!context) return 2;
    lightonocr_set_max_tokens(context, cap);
    int bytes = 0;
    const char * text = lightonocr_recognize_raw(context, pixels.data(), width, height, 3, &bytes);
    const auto t2 = std::chrono::steady_clock::now();
    auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::printf("AB_INIT_S %.9g\nAB_RECOG_S %.9g\nAB_TEXT_HEX ", seconds(t0, t1), seconds(t1, t2));
    for (int i = 0; text && i < bytes; ++i) std::printf("%02x", (unsigned char)text[i]);
    int confidence_count = 0;
    const float * confidences = lightonocr_confidences(context, &confidence_count);
    std::printf("\nAB_CONF %d", confidence_count);
    for (int i = 0; confidences && i < confidence_count; ++i) std::printf(" %.9g", confidences[i]);
    std::printf("\nAB_CONF_BITS");
    for (int i = 0; confidences && i < confidence_count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, confidences + i, sizeof(bits));
        std::printf(" %08x", bits);
    }
    size_t ids_count = 0;
    const int32_t * ids = lightonocr_test_generated_ids(context, &ids_count, true);
    std::printf("\nAB_IDS %zu", ids_count);
    for (size_t i = 0; i < ids_count; ++i) std::printf(" %d", ids[i]);
    const bool profile3 = lightonocr_test_is_profile3(context);
    const bool eos = ids_count && (ids[ids_count - 1] == 151645 || (profile3 && ids[ids_count - 1] == 151643));
    std::printf("\nAB_EOS %d\nAB_CAP %d\n", int(eos), int(!eos && ids_count == size_t(cap)));
    std::fflush(stdout);
    const bool success = text != nullptr;
    lightonocr_free(context);
    return success ? 0 : 3;
}

int main(int argc, char ** argv) { core_util::clean_exit(run(argc, argv)); }
