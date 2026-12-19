// SPDX-License-Identifier: Apache-2.0
// Native F32 adaptation of Transformers HGNetV2 and PP-DocLayoutV4. See NOTICE.pp-doclayout-v4.
#include "pp_doclayout_v4_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace pp_doclayout_v4 {
namespace {

constexpr int image_side = 800;
constexpr int channels = 256;

// The processor converts bytes to F32 *before* bicubic resizing with antialias=False.
// Torch uses a = -0.75, half-pixel centers and edge replication for this mode.
struct taps {
    int index[4];
    float weight[4];
};

std::array<taps, image_side> resize_axis(int size) {
    std::array<taps, image_side> table{};
    // Torch 2.9 CPU contracts the coordinate mapping and pixel sums, but
    // rounds each coefficient product before the next addition. Enforce
    // this even on targets with implicit multiply-add contraction.
    const auto inner = [](float x) {
        const volatile float p = 1.25f * x;
        const volatile float q = (p - 2.25f) * x * x;
        return q + 1.f;
    };
    const auto outer = [](float x) {
        const volatile float p = -0.75f * x;
        const volatile float q = (p + 3.75f) * x;
        const volatile float r = (q - 6.f) * x;
        return r + 3.f;
    };
    const float scale = float(size) / image_side;
    for (int i = 0; i < image_side; ++i) {
        const float source = std::fma(i + 0.5f, scale, -0.5f);
        const int base = int(std::floor(source));
        const float t = source - base;
        auto & v = table[i];
        for (int j = 0; j < 4; ++j) v.index[j] = std::clamp(base + j - 1, 0, size - 1);
        v.weight[0] = outer(t + 1);
        v.weight[1] = inner(t);
        v.weight[2] = inner(1 - t);
        v.weight[3] = outer(1 + (1 - t));
    }
    return table;
}

float interpolate(const taps & axis, const float samples[4]) {
    const auto & w = axis.weight;
    const float pair = std::fma(samples[0], w[0], samples[1] * w[1]);
    return std::fma(samples[3], w[3], std::fma(samples[2], w[2], pair));
}

int side(const Tensor & x) {
    const int size = int(std::sqrt(x.n));
    if (size < 1 || size * size != x.n) throw std::invalid_argument("V4 expected a square feature map");
    return size;
}

Tensor concat(const Tensor & x, const Tensor & y) {
    if (x.n != y.n) throw std::invalid_argument("V4 unequal feature sizes");
    Tensor out(x.n, x.c + y.c);
    for (int i = 0; i < x.n; ++i) {
        std::copy_n(x[i], x.c, out[i]);
        std::copy_n(y[i], y.c, out[i] + x.c);
    }
    return out;
}

void add(Tensor & x, const Tensor & y) {
    if (x.n != y.n || x.c != y.c) throw std::invalid_argument("V4 unequal residual shapes");
    for (size_t i = 0; i < x.data.size(); ++i) x.data[i] += y.data[i];
}

// OIHW archive, NHWC feature maps. Pack the small filters once per convolution,
// then bound the im2col scratch to 1024 spatial locations. A pointwise layer
// can use the original input and filter directly.
Tensor convolution(const Tensor & x, const Weights & w, const std::string & key, int out_c, int kernel, int stride = 1,
                   bool depthwise = false, int dilation = 1) {
    const int width = side(x), out_w = width / stride;
    const int padding = dilation * ((kernel - 1) / 2);
    const int k = kernel * kernel * x.c;
    const auto * filters = w.get(key + ".weight", { out_c, depthwise ? 1 : x.c, kernel, kernel });
    Tensor y(out_w * out_w, out_c);
    if (depthwise) {
        if (x.c != out_c) throw std::invalid_argument("V4 invalid depthwise filter");
        std::vector<float> taps_by_channel(k);
        for (int j = 0; j < kernel * kernel; ++j)
            for (int c = 0; c < x.c; ++c) taps_by_channel[j * x.c + c] = filters[c * kernel * kernel + j];
        for (int p = 0; p < y.n; ++p) {
            float * dst = y[p];
            for (int j = 0; j < kernel * kernel; ++j) {
                const int iy = p / out_w * stride + j / kernel * dilation - padding;
                const int ix = p % out_w * stride + j % kernel * dilation - padding;
                if (iy < 0 || iy >= width || ix < 0 || ix >= width) continue;
                const float * src = x[iy * width + ix];
                const float * tap = taps_by_channel.data() + j * x.c;
                for (int c = 0; c < x.c; ++c) dst[c] += src[c] * tap[c];
            }
        }
    } else if (kernel == 1 && stride == 1) {
        matmul(x.data.data(), filters, y.data.data(), y.n, out_c, x.c);
    } else {
        std::vector<float> packed(out_c * k);
        for (int o = 0; o < out_c; ++o)
            for (int j = 0; j < kernel * kernel; ++j)
                for (int c = 0; c < x.c; ++c) packed[o * k + j * x.c + c] = filters[o * k + c * kernel * kernel + j];
        constexpr int tile = 1024;
        std::vector<float> patches(std::min(tile, y.n) * k);
        for (int p = 0; p < y.n; p += tile) {
            const int count = std::min(tile, y.n - p);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < kernel * kernel; ++j) {
                    const int iy = (p + i) / out_w * stride + j / kernel * dilation - padding;
                    const int ix = (p + i) % out_w * stride + j % kernel * dilation - padding;
                    float * dst = patches.data() + i * k + j * x.c;
                    if (iy < 0 || iy >= width || ix < 0 || ix >= width)
                        std::fill_n(dst, x.c, 0.f);
                    else
                        std::copy_n(x[iy * width + ix], x.c, dst);
                }
            }
            matmul(patches.data(), packed.data(), y[p], count, out_c, k);
        }
    }
    return y;
}

enum class Activation { identity, relu, silu };

void activate(Tensor & x, Activation act) {
    if (act == Activation::relu)
        for (float & v : x.data) v = std::max(v, 0.f);
    if (act == Activation::silu)
        for (float & v : x.data) v /= 1.f + std::exp(-v);
}

void batch_norm(Tensor & x, const Weights & w, const std::string & key) {
    const float * gamma = w.get(key + ".weight", { x.c });
    const float * beta = w.get(key + ".bias", { x.c });
    const float * mean = w.get(key + ".running_mean", { x.c });
    const float * var = w.get(key + ".running_var", { x.c });
    std::vector<float> scale(x.c), offset(x.c);
    for (int c = 0; c < x.c; ++c) {
        if (var[c] < 0) throw std::invalid_argument("V4 invalid batch norm variance");
        scale[c] = gamma[c] * (1.f / std::sqrt(var[c] + 1e-5f));
        offset[c] = beta[c] - mean[c] * scale[c];
    }
    for (int i = 0; i < x.n; ++i)
        for (int c = 0; c < x.c; ++c) x[i][c] = x[i][c] * scale[c] + offset[c];
}

Tensor hg_conv(const Tensor & x, const Weights & w, const std::string & key, int out_c, int kernel, int stride = 1,
               bool depthwise = false, Activation act = Activation::relu) {
    auto y = convolution(x, w, key + ".convolution", out_c, kernel, stride, depthwise);
    batch_norm(y, w, key + ".normalization");
    activate(y, act);
    return y;
}

Tensor stem(const Tensor & image, const Weights & w) {
    const std::string key = "model.backbone.model.embedder.stem";
    auto x = hg_conv(image, w, key + "1", 32, 3, 2);
    // Both 2x2 filters and the parallel max pool use bottom/right-only zero padding.
    auto branch = hg_conv(hg_conv(x, w, key + "2a", 16, 2), w, key + "2b", 32, 2);
    const int width = side(x);
    Tensor pooled(x.n, x.c);
    for (int i = 0; i < x.n; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int iy = i / width + j / 2;
            const int ix = i % width + j % 2;
            if (iy >= width || ix >= width) continue;
            const float * src = x[iy * width + ix];
            for (int c = 0; c < x.c; ++c) pooled[i][c] = std::max(pooled[i][c], src[c]);
        }
    }
    return hg_conv(hg_conv(concat(pooled, branch), w, key + "3", 32, 3, 2), w, key + "4", 48, 1);
}

Tensor hg_block(const Tensor & x, const Weights & w, const std::string & key, int mid, int out, bool light,
                bool residual) {
    Tensor joined(x.n, x.c + 6 * mid);
    for (int i = 0; i < x.n; ++i) std::copy_n(x[i], x.c, joined[i]);
    Tensor current;
    for (int layer = 0; layer < 6; ++layer) {
        const std::string name = key + ".layers." + std::to_string(layer);
        const Tensor & input = layer == 0 ? x : current;
        if (light) {
            auto reduced = hg_conv(input, w, name + ".conv1", mid, 1, 1, false, Activation::identity);
            current = hg_conv(reduced, w, name + ".conv2", mid, 5, 1, true);
        } else {
            current = hg_conv(input, w, name, mid, 3);
        }
        for (int i = 0; i < x.n; ++i) std::copy_n(current[i], mid, joined[i] + x.c + layer * mid);
    }
    auto squeezed = hg_conv(joined, w, key + ".aggregation.0", out / 2, 1);
    auto result = hg_conv(squeezed, w, key + ".aggregation.1", out, 1);
    if (residual) add(result, x);
    return result;
}

Tensor aifi(const Tensor & x, const Weights & w) {
    const std::string key = "model.encoder.encoder.0.layers.0";
    const int width = side(x);
    Tensor pos(x.n, channels);
    for (int j = 0; j < 64; ++j) {
        const double omega = 1.0 / std::pow(10000., j / 64.);
        for (int i = 0; i < x.n; ++i) {
            const double h = (i / width) * omega, v = (i % width) * omega;
            pos[i][j] = float(std::sin(h));
            pos[i][j + 64] = float(std::cos(h));
            pos[i][j + 128] = float(std::sin(v));
            pos[i][j + 192] = float(std::cos(v));
        }
    }
    auto y = self_attention(x, pos, w, key + ".self_attn");
    add(y, x);
    layer_norm(y, w, key + ".self_attn_layer_norm");
    auto hidden = linear(y, w, key + ".fc1", 1024);
    for (float & v : hidden.data) v = v * 0.5f * (1.f + std::erf(v * 0.7071067811865475f));
    auto out = linear(hidden, w, key + ".fc2", channels);
    add(out, y);
    layer_norm(out, w, key + ".final_layer_norm");
    return out;
}

Tensor hybrid_conv(const Tensor & x, const Weights & w, const std::string & key, int kernel, int stride = 1,
                   Activation act = Activation::silu) {
    auto out = convolution(x, w, key + ".conv", channels, kernel, stride);
    batch_norm(out, w, key + ".norm");
    activate(out, act);
    return out;
}

Tensor csp(const Tensor & x, const Weights & w, const std::string & key) {
    auto features = hybrid_conv(x, w, key + ".conv1", 1);
    for (int i = 0; i < 3; ++i) {
        const std::string block = key + ".bottlenecks." + std::to_string(i);
        auto local = hybrid_conv(features, w, block + ".conv1", 3, 1, Activation::identity);
        add(local, hybrid_conv(features, w, block + ".conv2", 1, 1, Activation::identity));
        activate(local, Activation::silu);
        features = std::move(local);
    }
    add(features, hybrid_conv(x, w, key + ".conv2", 1));
    return features;
}

Tensor upsample(const Tensor & x) {
    const int width = side(x);
    Tensor out(4 * x.n, x.c);
    for (int i = 0; i < out.n; ++i) {
        const int src = i / (4 * width) * width + (i % (2 * width)) / 2;
        std::copy_n(x[src], x.c, out[i]);
    }
    return out;
}

} // namespace

Tensor preprocess(const uint8_t * rgb, int width, int height) {
    if (!rgb || width < 1 || height < 1 || size_t(width) > SIZE_MAX / 3 / size_t(height))
        throw std::invalid_argument("V4 expected packed RGB pixels with positive dimensions");
    const auto xs = resize_axis(width), ys = resize_axis(height);
    Tensor result(image_side * image_side, 3);
    for (int y = 0; y < image_side; ++y) {
        for (int x = 0; x < image_side; ++x) {
            for (int c = 0; c < 3; ++c) {
                float vertical[4];
                for (int j = 0; j < 4; ++j) {
                    const uint8_t * row = rgb + size_t(ys[y].index[j]) * width * 3;
                    float horizontal[4];
                    for (int k = 0; k < 4; ++k) horizontal[k] = row[3 * size_t(xs[x].index[k]) + c];
                    vertical[j] = interpolate(xs[x], horizontal);
                }
                const float sum = interpolate(ys[y], vertical);
                result[y * image_side + x][c] = std::clamp(std::nearbyint(sum), 0.f, 255.f) * (1.f / 255.f);
            }
        }
    }
    return result;
}

Tensor project(const Tensor & x, const Weights & w, const std::string & key) {
    auto output = convolution(x, w, key + ".0", channels, 1);
    batch_norm(output, w, key + ".1");
    return output;
}

// Position encodings feed Q and K alone. Archive keys use out_proj and fc1/fc2,
// before the name translations applied by the Transformers loader.
Tensor self_attention(const Tensor & x, const Tensor & position, const Weights & w, const std::string & key) {
    if (x.c != channels) throw std::invalid_argument("V4 attention width");
    auto qk = x;
    add(qk, position);
    const auto q = linear(qk, w, key + ".q_proj", channels);
    const auto k = linear(qk, w, key + ".k_proj", channels);
    const auto v = linear(x, w, key + ".v_proj", channels);
    constexpr int depth = channels / 8;
    const int n = x.n;
    Tensor out(n, channels), qh(n, depth), kh(n, depth), vt(depth, n), scores(n, n), weighted(n, depth);
    for (int start = 0; start < channels; start += depth) {
        for (int i = 0; i < n; ++i) {
            std::copy_n(q[i] + start, depth, qh[i]);
            std::copy_n(k[i] + start, depth, kh[i]);
            for (int j = 0; j < depth; ++j) vt[j][i] = v[i][start + j];
        }
        matmul(qh[0], kh[0], scores[0], n, n, depth);
        for (float & s : scores.data) s *= 1.f / std::sqrt(float(depth));
        for (int i = 0; i < n; ++i) softmax(scores[i], n);
        matmul(scores[0], vt[0], weighted[0], n, depth, n);
        for (int i = 0; i < n; ++i) std::copy_n(weighted[i], depth, out[i] + start);
    }
    return linear(out, w, key + ".out_proj", channels);
}

std::vector<Tensor> encode(const Weights & w, const uint8_t * rgb, int width, int height) {
    auto x = preprocess(rgb, width, height);
    trace("pixels", x);
    x = stem(x, w);
    trace("stem", x);
    std::vector<Tensor> levels;
    constexpr int outputs[] = { 128, 512, 1024, 2048 };
    for (int stage = 0; stage < 4; ++stage) {
        const auto key = "model.backbone.model.encoder.stages." + std::to_string(stage);
        if (stage > 0) x = hg_conv(x, w, key + ".downsample", x.c, 3, 2, true, Activation::identity);
        const int blocks = stage == 2 ? 3 : 1;
        for (int block = 0; block < blocks; ++block)
            x = hg_block(x, w, key + ".blocks." + std::to_string(block), 48 << stage, outputs[stage], stage >= 2,
                         block > 0);
        if (stage == 0) {
            trace("stage1", x);
        } else {
            const auto idx = std::to_string(stage - 1);
            trace("backbone" + idx, x);
            levels.push_back(project(x, w, "model.encoder_input_proj." + idx));
            trace("projection" + idx, levels.back());
        }
    }
    levels.back() = aifi(levels.back(), w);
    trace("aifi", levels.back());

    // A lateral projection replaces the corresponding level for the subsequent PAN.
    for (int i = 0; i < 2; ++i) {
        const std::string idx = std::to_string(i);
        auto & top = levels[2 - i];
        auto & lower = levels[1 - i];
        top = hybrid_conv(top, w, "model.encoder.lateral_convs." + idx, 1);
        lower = csp(concat(upsample(top), lower), w, "model.encoder.fpn_blocks." + idx);
        trace("fpn" + idx, lower);
    }
    trace("encoder0", levels[0]);
    for (int i = 0; i < 2; ++i) {
        const std::string idx = std::to_string(i);
        auto down = hybrid_conv(levels[i], w, "model.encoder.downsample_convs." + idx, 3, 2);
        levels[i + 1] = csp(concat(down, levels[i + 1]), w, "model.encoder.pan_blocks." + idx);
        trace("encoder" + std::to_string(i + 1), levels[i + 1]);
    }
    return levels;
}

std::array<float, 5> deform(const Tensor & pan1, const Weights & w) {
    const std::string key = "model.deform_head.";
    if (side(pan1) != 50 || pan1.c != channels) throw std::invalid_argument("V4 deform feature size");
    // Coordinate-aware geometry head uses the middle PAN feature before decoder projection.
    Tensor coords(pan1.n, 2);
    for (int i = 0; i < coords.n; ++i) {
        coords[i][0] = 2.f * (i % 50) / 49.f - 1.f;
        coords[i][1] = 2.f * (i / 50) / 49.f - 1.f;
    }
    auto x = concat(pan1, coords);
    for (int i = 0; i < 4; ++i) {
        const std::string prefix = key + "body." + std::to_string(2 * i);
        x = convolution(x, w, prefix, i == 3 ? 89 : 128, i == 3 ? 1 : 3, 1, false, 1 << i);
        const auto * bias = w.get(prefix + ".bias", { x.c });
        for (int r = 0; r < x.n; ++r)
            for (int c = 0; c < x.c; ++c) x[r][c] += bias[c];
        if (i < 3) activate(x, Activation::relu);
    }
    std::vector<float> attention(x.n);
    for (int i = 0; i < x.n; ++i) attention[i] = x[i][0];
    softmax(attention.data(), x.n);
    std::array<float, 88> pooled{};
    for (int i = 0; i < x.n; ++i)
        for (int c = 0; c < 88; ++c) pooled[c] += attention[i] * x[i][1 + c];
    softmax(pooled.data(), 4);
    const auto quadrant = std::max_element(pooled.begin(), pooled.begin() + 4);
    const float angle = 90.f * float(quadrant - pooled.begin()) + 45.f * pooled[4];
    const float roll = angle - 360.f * std::floor((angle + 180.f) / 360.f);
    const auto * centers = w.get(key + "bin_centers", { 41 });
    auto expectation = [&](int start) {
        softmax(pooled.data() + start, 41);
        float mean = 0;
        for (int j = 0; j < 41; ++j) mean += pooled[start + j] * centers[j];
        return mean;
    };
    return { roll, *quadrant, 45.f * pooled[5], expectation(6), expectation(47) };
}

} // namespace pp_doclayout_v4
