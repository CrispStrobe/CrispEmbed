// gelu_erf.h — exact GELU, x * Phi(x), written so that compilers vectorise it.
// ggml's formula: erfc(z) = t * exp(-z^2 + P(t)), t = 1 / (1 + z / 2), and Phi from it.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace core_cpu {

inline void gelu_erf_inplace(float * x, size_t n) {
    static const float coef[10] = { 0.17087277f,  -0.82215223f, 1.48851587f, -1.13520398f, 0.27886807f,
                                    -0.18628806f, 0.09678418f,  0.37409196f, 1.00002368f,  -1.26551223f };
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i], a = std::fabs(v) < 13.0f ? std::fabs(v) : 13.0f, h = a * 0.5f;
        const float t = 1.0f / (1.0f + a * 0.35355339059327376f);
        float p = coef[0];
        for (int k = 1; k < 10; ++k) p = p * t + coef[k];
        const float e = p - h * a; // -86 < e < 0.1, so 2^m below is a normal number
        const float shifted = e * 1.44269504f + 12582912.0f, m = shifted - 12582912.0f;
        const float r = (e - m * 0.693145752f) - m * 1.42860677e-6f;
        float q = 1.0f / 5040;
        q = q * r + 1.0f / 720;
        q = q * r + 1.0f / 120;
        q = q * r + 1.0f / 24;
        q = q * r + 1.0f / 6;
        q = q * r + 0.5f;
        q = q * r + 1.0f;
        q = q * r + 1.0f;
        int32_t bits;
        std::memcpy(&bits, &shifted, 4);
        bits = (int32_t)((uint32_t)(bits - 0x4B400000 + 127) << 23);
        float scale;
        std::memcpy(&scale, &bits, 4);
        x[i] = (v < 0 ? 0.0f : v) - h * (t * (q * scale));
    }
}

} // namespace core_cpu
