// conv1x1_gemm.h — 1x1 convolution as a register-blocked matrix product.
//
// Unlike the general micro-kernel in cpu_ops.h it reads the input rows as they
// are, one vector per channel, instead of gathering a patch for each position,
// and holds enough sums in registers to keep the multiply units busy. The order
// of additions differs from the plain loop, so results differ in the last bits.

#pragma once

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

namespace core_cpu {

#if defined(__GNUC__) || defined(__clang__)
#if defined(__AVX512F__)
constexpr int CONV1X1_LANES = 16, CONV1X1_ROWS = 12;
#elif defined(__AVX2__) && defined(__FMA__)
constexpr int CONV1X1_LANES = 8, CONV1X1_ROWS = 6;
#elif defined(__aarch64__)
constexpr int CONV1X1_LANES = 4, CONV1X1_ROWS = 12;
#else
constexpr int CONV1X1_LANES = 4, CONV1X1_ROWS = 6;
#endif
constexpr bool CONV1X1_GEMM = true;
constexpr int CONV1X1_WIDTH = 2 * CONV1X1_LANES; // positions done at once

// out[r][0..WIDTH) = bias[r] + sum over k of w[r][k] * x[k][0..WIDTH)
template <int R>
inline void conv1x1_block(const float * w, const float * x, int k_n, const float * bias, float * out, size_t out_row,
                          int width) {
    typedef float vec __attribute__((vector_size(CONV1X1_LANES * sizeof(float))));
    vec a[R], b[R];
    for (int r = 0; r < R; ++r) a[r] = b[r] = vec{} + (bias ? bias[r] : 0.0f);
    for (int k = 0; k < k_n; ++k) {
        vec x0, x1;
        std::memcpy(&x0, x + (size_t)k * CONV1X1_WIDTH, sizeof(vec));
        std::memcpy(&x1, x + (size_t)k * CONV1X1_WIDTH + CONV1X1_LANES, sizeof(vec));
        for (int r = 0; r < R; ++r) {
            const vec v = vec{} + w[(size_t)r * k_n + k];
            a[r] += v * x0;
            b[r] += v * x1;
        }
    }
    for (int r = 0; r < R; ++r) {
        float row[CONV1X1_WIDTH];
        std::memcpy(row, &a[r], sizeof(vec));
        std::memcpy(row + CONV1X1_LANES, &b[r], sizeof(vec));
        std::memcpy(out + (size_t)r * out_row, row, (size_t)width * sizeof(float));
    }
}

template <int R>
inline void conv1x1_rows(int rows, const float * w, const float * x, int k_n, const float * bias, float * out,
                         size_t out_row, int width) {
    if (rows == R)
        conv1x1_block<R>(w, x, k_n, bias, out, out_row, width);
    else if constexpr (R > 1)
        conv1x1_rows<R - 1>(rows, w, x, k_n, bias, out, out_row, width);
}

// in [in_ch][n], weight [out_ch][in_ch], bias [out_ch] or null, out [out_ch][n].
inline void conv1x1_gemm(const float * in, float * out, const float * weight, const float * bias, int in_ch, int out_ch,
                         size_t n, int n_threads = 1) {
    const size_t width = CONV1X1_WIDTH, blocks = (n + width - 1) / width;
    const size_t tile = std::max<size_t>(1, 256 * 1024 / sizeof(float) / ((size_t)in_ch * width));
    const auto run = [&](size_t from, size_t to) {
        std::vector<float> pack(tile * width * in_ch);
        for (size_t t = from; t < to; t += tile) {
            const size_t end = std::min(to, t + tile);
            for (size_t b = t; b < end; ++b) {
                const size_t len = std::min(width, n - b * width);
                float * p = pack.data() + (b - t) * width * in_ch;
                if (len < width) std::fill(p, p + width * in_ch, 0.0f);
                for (int k = 0; k < in_ch; ++k)
                    std::memcpy(p + (size_t)k * width, in + (size_t)k * n + b * width, len * sizeof(float));
            }
            for (int oc = 0; oc < out_ch; oc += CONV1X1_ROWS)
                for (size_t b = t; b < end; ++b)
                    conv1x1_rows<CONV1X1_ROWS>(std::min(CONV1X1_ROWS, out_ch - oc), weight + (size_t)oc * in_ch,
                                               pack.data() + (b - t) * width * in_ch, in_ch, bias ? bias + oc : nullptr,
                                               out + (size_t)oc * n + b * width, n,
                                               (int)std::min(width, n - b * width));
        }
    };
    const size_t nt = std::min<size_t>((size_t)std::max(1, n_threads), blocks);
    // Under about a million multiplications a thread costs more than it saves.
    if (nt <= 1 || (double)n * in_ch * out_ch < 1e6) return run(0, blocks);
    std::vector<std::thread> pool;
    for (size_t i = 1; i < nt; ++i) pool.emplace_back(run, blocks * i / nt, blocks * (i + 1) / nt);
    run(0, blocks / nt);
    for (auto & t : pool) t.join();
}
#else
constexpr bool CONV1X1_GEMM = false; // other compilers use the general kernel
inline void conv1x1_gemm(const float *, float *, const float *, const float *, int, int, size_t, int = 1) {}
#endif

} // namespace core_cpu
