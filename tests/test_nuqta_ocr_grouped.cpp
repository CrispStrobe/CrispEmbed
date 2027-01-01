// Trusted offline 4B captures only. No tokenizer, projection matmuls or decoder registration.
#include "core/clean_exit.h"
#include "crispembed_diff.h"
#include "nuqta_ocr_profile.h"
#include "qwen35_delta.h"
#include <algorithm>
#include <stdexcept>

namespace {
using namespace qwen35_ocr;
using std::string;
using shape = std::vector<int64_t>;

void require(bool ok, const string & why) {
    if (!ok) throw std::runtime_error(why);
}

struct probe {
    crispembed_diff::Ref ref;
    int comparisons = 0, failures = 0;

    const float * get(const string & name, const shape & dims) const {
        const auto [data, n] = ref.get_f32(name);
        size_t expected = 1;
        for (auto v : dims) {
            require(v > 0 && expected <= 16 * 1024 * 1024 / size_t(v), name);
            expected *= size_t(v);
        }
        require(data && n == expected && ref.shape(name) == dims &&
                    std::all_of(data, data + n, [](float x) { return std::isfinite(x); }),
                name);
        return data;
    }

    void measure(const string & name, const shape & dims, const std::vector<float> & actual) {
        const float * target = get(name, dims);
        require(actual.size() == ref.get_f32(name).second &&
                    std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }),
                name);
        auto r = ref.compare(name, actual.data(), actual.size());
        require(r.found && r.n_elem == actual.size() && std::isfinite(r.cos_min) && std::isfinite(r.cos_global) &&
                    std::isfinite(r.max_abs) && std::isfinite(r.mean_abs) && std::isfinite(r.rms) &&
                    std::isfinite(r.mine_norm) && std::isfinite(r.ref_norm) && r.mine_norm > 0 && r.ref_norm > 0,
                name);
        bool pass = r.cos_min >= 0.99999f && r.max_abs <= 0.002f;
        size_t peak = 0;
        for (size_t j = 1; j < actual.size(); ++j)
            if (std::abs(actual[j] - target[j]) > std::abs(actual[peak] - target[peak])) peak = j;
        ++comparisons;
        failures += !pass;
        std::printf("DIFF %s %zu %.9g %.9g %.9g %.9g %.9g %.9g %.9g %zu %d\n", name.c_str(), actual.size(), r.cos_min,
                    r.cos_global, r.max_abs, r.mean_abs, r.rms, r.mine_norm, r.ref_norm, peak / size_t(dims.front()),
                    int(pass));
    }

    void layer(int i, int tokens, bool carry, bool disabled) {
        const auto index = std::to_string(i) + ".", w = "weights." + index;
        const shape state{ 128, 128, 32, 1 }, conv{ 4, 8192, 1 };
        linear_outputs prefix;
        for (const string phase : { "prefill", "cached", "full_prefix" }) {
            const bool cached = phase == "cached";
            int n = cached ? 1 : tokens + int(phase == "full_prefix");
            const auto p = phase + ".linear." + index, k = phase + ".cache." + index;
            const auto previous = "prefill.cache." + index;
            const linear_inputs input{
                1,
                n,
                32,
                128,
                4,
                4,
                1e-6f,
                get(p + "qkv", { 8192, n, 1 }),
                get(p + "z", { 4096, n, 1 }),
                get(p + "a", { 32, n, 1 }),
                get(p + "b", { 32, n, 1 }),
                get(w + "conv_weights", { 4, 1, 8192 }),
                get(w + "a_log", { 32 }),
                get(w + "dt_bias", { 32 }),
                get(w + "norm_weights", { 128 }),
                !cached ? nullptr
                : carry ? prefix.conv_history.data()
                        : get(previous + "conv_states", conv),
                !cached ? nullptr
                : carry ? prefix.state.data()
                        : get(previous + "recurrent_states", state),
            };
            linear_outputs out;
            const bool ran = linear_grouped_core_cpu(input, 16, out);
            if (disabled) {
                require(!ran && out.values.empty() && out.state.empty() && out.conv_history.empty(), "gate");
                return;
            }
            require(ran, p + "grouped core");
            measure(p + "norm", { 128, n * 32 }, out.values);
            if (phase != "full_prefix") {
                measure(k + "conv_states", conv, out.conv_history);
                measure(k + "recurrent_states", state, out.state);
            }
            if (phase == "prefill") prefix = std::move(out);
        }
    }
};
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    try {
        require(argc == 3, "grouped.gguf --original|--carry|--expect-disabled");
        const string mode = argv[2];
        bool disabled = mode == "--expect-disabled";
        require(mode == "--original" || mode == "--carry" || disabled, "mode");
        probe test;
        const auto & spec = nuqta_ocr::large;
        require(test.ref.load(argv[1]) && test.ref.meta("general.architecture") == "nuqta_ocr_grouped" &&
                    test.ref.meta("nuqta.recurrent") == spec.recurrent &&
                    test.ref.meta("nuqta.revision") == "fc8aea831e4280bbe6bd34418ad7d4bcd321e516" &&
                    test.ref.tensor_names().size() == 24 * 23,
                "grouped reference");
        auto dims = test.ref.shape("prefill.linear.0.qkv");
        require(dims.size() == 3 && dims[1] > 0 && dims[1] <= 1024, "prefill length");
        for (int i = 0; i < spec.layers(); ++i)
            if (spec.recurrent[i] == '1') test.layer(i, int(dims[1]), mode == "--carry", disabled);
        require(test.comparisons == (disabled ? 0 : 24 * 7), "comparison coverage");
        std::printf("GROUPED mode=%s comparisons=%d strict_failures=%d\n", argv[2], test.comparisons, test.failures);
        return test.failures ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Invalid or incomplete probe: %s\n", e.what());
        return 2;
    }
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
