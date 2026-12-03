// Model-free controls and array reader for the production probability observer.
#include "core/ctc_probability.h"
#include "core/clean_exit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

static void require(bool value, const char * label) {
    if (!value) {
        std::fprintf(stderr, "FAIL %s\n", label);
        core_util::clean_exit(1);
    }
}

static float decode(const std::vector<float> & logits, int classes, size_t vocabulary,
                    std::vector<float> * selected = nullptr, std::vector<int> * ids = nullptr) {
    float mean = 123.0f;
    core_ctc::probability_mean probability(&mean, classes, vocabulary);
    int last = -1;
    for (size_t t = 0; t < logits.size() / size_t(classes); ++t) {
        const float * row = logits.data() + t * size_t(classes);
        int best = int(std::max_element(row, row + classes) - row);
        bool emitted = best > 0 && best != last && size_t(best - 1) < vocabulary;
        probability.observe(row, best, emitted);
        if (emitted) {
            if (selected) selected->push_back(probability.last_probability());
            if (ids) ids->push_back(best);
        }
        last = best;
    }
    probability.finish();
    return mean;
}

static int run(int argc, char ** argv) {
    if (argc == 5 && std::string(argv[1]) == "--array") {
        int classes = std::atoi(argv[3]), vocabulary = std::atoi(argv[4]);
        require(classes > 0 && vocabulary >= 0, "array dimensions");
        std::ifstream input(argv[2], std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        require(input.is_open() && !bytes.empty() && bytes.size() % (sizeof(float) * size_t(classes)) == 0,
                "complete native F32 array");
        std::vector<float> logits(bytes.size() / sizeof(float));
        std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char *>(logits.data()));
        std::vector<float> selected;
        std::vector<int> ids;
        float mean = decode(logits, classes, size_t(vocabulary), &selected, &ids);
        std::printf("MEAN %.9g\n", mean);
        for (size_t i = 0; i < ids.size(); ++i) std::printf("TOKEN %d %.9g\n", ids[i], selected[i]);
        return 0;
    }
    require(argc == 1, "usage: test-ppocrv6-ctc-probability [--array FILE CLASSES VOCABULARY]");
    require(decode({ 9, 0, 0, 8, 0, 0 }, 3, 2) == 0.0f, "blank-only is zero");
    std::vector<float> probs;
    std::vector<int> ids;
    const std::vector<float> rows = { 0, 2, 0, 0, 4, 0, 5, 0, 0, 0, 3, 0, 0, 0, 2 };
    float result = decode(rows, 3, 2, &probs, &ids);
    require(ids == std::vector<int>({ 1, 1, 2 }), "duplicate collapse before blank removal");
    double expected = (1 / (1 + 2 * std::exp(-2.0)) + 1 / (1 + 2 * std::exp(-3.0)) + 1 / (1 + 2 * std::exp(-2.0))) / 3;
    require(std::fabs(result - expected) < 1e-7, "arithmetic mean over emitted units only");
    require(decode({ 0, 1000, -1000 }, 3, 2) == 1.0f, "stable extreme finite logits");
    require(decode({ 1, 1, 0 }, 3, 2) == 0.0f, "tie keeps first index blank");
    require(std::fabs(decode({ 0, 1, 1 }, 3, 2) - 1 / (2 + std::exp(-1.0))) < 1e-7, "nonblank tie keeps first index");
    require(decode({ 0, 1, 2 }, 3, 1) == -1.0f, "unsupported dictionary size unavailable");
    require(decode({ 4, 0, std::numeric_limits<float>::quiet_NaN() }, 3, 2) == -1.0f,
            "nonfinite ignored row unavailable");
    require(decode({ 0, std::numeric_limits<float>::infinity(), 0 }, 3, 2) == -1.0f,
            "nonfinite emitted row unavailable");
    core_ctc::probability_mean disabled(nullptr, 3, 2);
    disabled.observe(nullptr, -999, true);
    disabled.finish(); // Null destination must not read even an invalid row.
    float unavailable = 0.5f;
    core_ctc::probability_mean invalid(&unavailable, 4, 2);
    require(unavailable == -1.0f, "fresh call resets stale result");
    invalid.observe(nullptr, 1, true);
    invalid.finish();
    require(unavailable == -1.0f, "unsupported call retains unavailable");
    std::puts("PASS model-free CTC probability controls");
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
