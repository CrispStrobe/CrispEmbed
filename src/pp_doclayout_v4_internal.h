// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pp_doclayout_v4.h"
#include <initializer_list>
#include <unordered_map>

namespace pp_doclayout_v4 {
struct Tensor {
    int n = 0, c = 0;
    std::vector<float> data;
    Tensor() = default;
    Tensor(int rows, int channels) : n(rows), c(channels), data(size_t(rows) * channels) {}
    float * operator[](int i) { return data.data() + size_t(i) * c; }
    const float * operator[](int i) const { return data.data() + size_t(i) * c; }
};

struct Weights {
    explicit Weights(const char * path);
    const float * get(const std::string & key, std::initializer_list<int> shape) const;

private:
    struct Entry {
        std::vector<int> shape;
        std::vector<float> data;
    };
    std::unordered_map<std::string, Entry> entries;
};

void trace(const std::string & name, const Tensor & t);
void matmul(const float * a, const float * b, float * out, int m, int n, int k);
Tensor linear(const Tensor &, const Weights &, const std::string & prefix, int out, bool bias = true);
void layer_norm(Tensor &, const Weights &, const std::string & prefix, float eps = 1e-5f);
void softmax(float *, int);
Tensor project(const Tensor & x, const Weights & w, const std::string & key);
Tensor self_attention(const Tensor & x, const Tensor & position, const Weights & w, const std::string & key);
Tensor preprocess(const uint8_t * rgb, int width, int height);
std::array<float, 5> deform(const Tensor & pan1, const Weights & w);
std::vector<Tensor> encode(const Weights &, const uint8_t * rgb, int width, int height);
page_output decode(const Weights &, const std::vector<Tensor> & levels);
} // namespace pp_doclayout_v4
