// Test-only OvisOCR3 paper probe. Pack one head per worker, SIMD across
// independent keys and value channels. Preserve the reference reduction order.
#pragma once
#include <cstdio>
#include <cstdlib>

namespace qwen35_ocr {
static void paper_attention(const std::vector<float> & q, const std::vector<float> & k,
                            const std::vector<float> & v, std::vector<float> & out, int tokens, int threads) {
    constexpr int width = 768, d = 64, lanes = 32;
    const int workers = std::min(threads, 12);
    const int stride = (tokens + lanes - 1) / lanes * lanes;
    auto work = [&](int worker) {
        std::vector<float> keys(stride * d), values(tokens * d), scores(tokens);
        for (int h = worker; h < 12; h += workers) {
            for (int s = 0; s < tokens; ++s) {
                const int base = s * width + h * d;
                for (int i = 0; i < d; ++i)
                    keys[(s / lanes * d + i) * lanes + s % lanes] = k[base + i];
                std::copy_n(v.data() + base, d, values.data() + s * d);
            }
            for (int t = 0; t < tokens; ++t) {
                const int base = t * width + h * d;
                float maximum = -INFINITY;
                for (int s = 0; s < tokens; s += lanes) {
                    alignas(64) double dots[lanes] = {};
                    for (int i = 0; i < d; ++i) {
                        const double a = q[base + i];
                        const float * row = keys.data() + s * d + i * lanes;
                        for (int j = 0; j < lanes; ++j) dots[j] += a * double(row[j]);
                    }
                    for (int j = 0; j < std::min(lanes, tokens - s); ++j) {
                        scores[s + j] = float(dots[j]) * 0.125f;
                        maximum = std::max(maximum, scores[s + j]);
                    }
                }
                double sum = 0;
                for (float & score : scores) {
                    score = std::exp(score - maximum);
                    sum += double(score);
                }
                const float inverse = 1.0f / float(sum);
                alignas(64) double acc[d] = {};
                for (int s = 0; s < tokens; ++s) {
                    const double p = scores[s] * inverse;
                    for (int i = 0; i < d; ++i) acc[i] += p * double(values[s * d + i]);
                }
                for (int i = 0; i < d; ++i) out[base + i] = float(acc[i]);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int w = 1; w < workers; ++w) pool.emplace_back(work, w);
    work(0);
    for (auto & job : pool) job.join();
    // Validate the packed tail and all heads against the original scalar equations.
    for (int h = 0; h < 12; ++h) {
        const int base = (tokens - 1) * width + h * d;
        std::vector<float> scores(tokens);
        float maximum = -INFINITY;
        for (int s = 0; s < tokens; ++s) {
            double dot = 0;
            for (int i = 0; i < d; ++i) dot += double(q[base + i]) * double(k[s * width + h * d + i]);
            scores[s] = float(dot) * 0.125f;
            maximum = std::max(maximum, scores[s]);
        }
        double sum = 0;
        for (float & score : scores) {
            score = std::exp(score - maximum);
            sum += double(score);
        }
        const float inverse = 1.0f / float(sum);
        for (int i = 0; i < d; ++i) {
            double exact = 0;
            for (int s = 0; s < tokens; ++s)
                exact += double(scores[s] * inverse) * double(v[s * width + h * d + i]);
            if (float(exact) != out[base + i]) {
                std::fprintf(stderr, "paper attention scalar check failed at head %d, channel %d\n", h, i);
                std::abort();
            }
        }
    }
}
} // namespace qwen35_ocr
