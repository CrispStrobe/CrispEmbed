#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pplcnet_orientation {

struct result {
    int angle = 0;
    float confidence = 0.0f;
    float probabilities[2] = {};
    float logits[2] = {};
};

struct context;

context * init(const char * path, int n_threads = 1);
void free(context * ctx);
result classify_raw(context * ctx, const uint8_t * pixels, int width, int height, int channels);
result classify_file(context * ctx, const char * path);

// The network input for interleaved 8-bit pixels: 3x80x160 CHW floats, made
// as PaddleX's predictor makes it (cv2 INTER_LINEAR resize, ImageNet mean/std).
// Exposed for the reference diff (tests/test_pplcnet_orientation_diff.cpp).
std::vector<float> preprocess(const uint8_t * pixels, int width, int height, int channels);

} // namespace pplcnet_orientation
