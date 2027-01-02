#include "salamanca_canine.h"
#include "core/clean_exit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>

namespace {
int check(int argc, char ** argv) {
    if (argc != 2) return 2;
    using namespace salamanca_canine;
    std::unique_ptr<model, decltype(&salamanca_canine::free)> full(load(argv[1], 2), salamanca_canine::free);
    std::unique_ptr<model, decltype(&salamanca_canine::free)> compact(load(argv[1], 2, true), salamanca_canine::free);
    if (!full || !compact) return 3;
    constexpr std::array<int, 9> widths{ 5, 58, 59, 83, 90, 91, 126, 127, 128 };
    float peak = 0.0f;
    for (int length : widths) {
        frame input{};
        input.tokens[0] = 0xe000;
        for (int i = 1; i < length - 1; ++i) input.tokens[i] = 'a' + i % 24;
        input.tokens[length / 2] = 0x21b5;
        input.tokens[length - 1] = 0xe001;
        std::fill_n(input.attention.begin(), length, 1);
        float fixed = 0.0f;
        float shortened = 0.0f;
        if (!infer_batch(full.get(), &input, 1, &fixed) ||
            !infer_batch(compact.get(), &input, 1, &shortened)) {
            return 4;
        }
        const float delta = std::fabs(fixed - shortened);
        std::printf("visible %d max_logit_delta %.9g\n", length, double(delta));
        if (delta > 2e-4f || (probability(fixed) >= threshold) != (probability(shortened) >= threshold)) return 5;
        peak = std::max(peak, delta);
    }
    std::printf("PASS frames %zu max_logit_delta %.9g\n", widths.size(), double(peak));
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    core_util::clean_exit(check(argc, argv));
}
