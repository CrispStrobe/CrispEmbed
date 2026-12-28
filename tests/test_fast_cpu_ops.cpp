// The fast 1x1 convolution and exact GELU against plain double-precision sums.
#include "core/clean_exit.h"
#include "core/conv1x1_gemm.h"
#include "core/gelu_erf.h"

#include <cstdio>
#include <random>

static int crispembed_test_main() {
    int failures = 0;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1, 1);
    const auto fill = [&](std::vector<float> & v) {
        for (float & x : v) x = uniform(rng);
    };
    if (core_cpu::CONV1X1_GEMM)
        for (int ci : { 1, 7, 48, 200 })
            for (int co : { 1, 6, 13, 96 })
                for (size_t n : { 1, 15, 33, 1000 })
                    for (int threads : { 1, 3 }) {
                        std::vector<float> in(ci * n), w((size_t)ci * co), b(co), out(co * n + 1, 7.0f);
                        fill(in), fill(w), fill(b);
                        core_cpu::conv1x1_gemm(in.data(), out.data(), w.data(), n % 2 ? b.data() : nullptr, ci, co, n,
                                               threads);
                        double worst = 0;
                        for (int oc = 0; oc < co; ++oc)
                            for (size_t p = 0; p < n; ++p) {
                                double sum = n % 2 ? b[oc] : 0;
                                for (int k = 0; k < ci; ++k) sum += (double)w[(size_t)oc * ci + k] * in[k * n + p];
                                worst = std::max(worst, std::fabs(sum - out[oc * n + p]));
                            }
                        if (worst > 2e-5 || out[co * n] != 7.0f)
                            printf("FAIL conv %d to %d, %zu positions: %g\n", ci, co, n, worst), ++failures;
                    }
    std::vector<float> x;
    for (float v = -20; v < 20; v += 0.001f) x.push_back(v);
    std::vector<float> y = x;
    core_cpu::gelu_erf_inplace(y.data(), y.size());
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i)
        worst = std::max(worst, std::fabs(0.5 * x[i] * std::erfc(-x[i] * 0.70710678118654752440) - y[i]));
    if (worst > 5e-7) printf("FAIL gelu: %g\n", worst), ++failures;
    float edge[] = { INFINITY, -INFINITY, NAN };
    core_cpu::gelu_erf_inplace(edge, 3);
    if (edge[0] != INFINITY || std::fabs(edge[1]) > 1e-30f || edge[2] == edge[2]) puts("FAIL gelu edges"), ++failures;
    puts(failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
