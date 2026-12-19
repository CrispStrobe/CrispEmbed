// Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team
// Copyright 2026 CrispStrobe
// SPDX-License-Identifier: Apache-2.0
// Native F32 adaptation of transformers/models/pp_doclayout_v4/modeling_pp_doclayout_v4.py.
// Uses the pinned checkpoint's original parameter names, before Transformers' renaming.
#include "pp_doclayout_v4_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace pp_doclayout_v4 {
namespace {

constexpr int channels = 256;
constexpr int heads = 8;
constexpr int head_dim = channels / heads;
constexpr int points = 4;
constexpr int levels_count = 3;
constexpr int sides[] = { 100, 50, 25 };
constexpr int positions = 100 * 100 + 50 * 50 + 25 * 25;
constexpr int coords = 10;

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float inverse_sigmoid(float x) {
    return std::log(std::max(x, 1.e-5f) / std::max(1.0f - x, 1.e-5f));
}

Tensor relu(Tensor x) {
    for (float & v : x.data) v = std::max(v, 0.0f);
    return x;
}

void add(Tensor & output, const Tensor & residual) {
    for (size_t i = 0; i < output.data.size(); ++i) output.data[i] += residual.data[i];
}

Tensor bbox_head(const Tensor & hidden, const Weights & w, const std::string & key) {
    auto x = relu(linear(hidden, w, key + ".layers.0", channels));
    x = relu(linear(x, w, key + ".layers.1", channels));
    return linear(x, w, key + ".layers.2", coords);
}

// Each position has a 2D center and four shifted offsets (TL, TR, BR, BL).
// The proposal head sees zeroes on invalid anchors. Deformable attention
// still samples the original unmasked projections.
void proposals(const Weights & w, const Tensor & source, Tensor & hidden, Tensor & quads) {
    Tensor memory = source;
    Tensor anchors(positions, coords);
    int row = 0;
    for (int l = 0; l < levels_count; ++l) {
        const int side = sides[l];
        const float half = 0.025f * (1 << l);
        const float lo = inverse_sigmoid(0.5f - half), hi = inverse_sigmoid(0.5f + half);
        for (int p = 0; p < side * side; ++p, ++row) {
            const float x = ((p % side) + 0.5f) / side;
            const float y = ((p / side) + 0.5f) / side;
            if (x <= 0.01f || x >= 0.99f || y <= 0.01f || y >= 0.99f) {
                std::fill_n(memory[row], channels, 0.0f);
                std::fill_n(anchors[row], coords, std::numeric_limits<float>::max());
            } else {
                const float anchor[coords] = { inverse_sigmoid(x), inverse_sigmoid(y), lo, lo, hi, lo, hi, hi, lo, hi };
                std::copy_n(anchor, coords, anchors[row]);
            }
        }
    }

    memory = linear(memory, w, "model.enc_output.0", channels);
    layer_norm(memory, w, "model.enc_output.1");
    const auto logits = linear(memory, w, "model.enc_score_head", num_classes);
    trace("enc_outputs_class", logits);
    std::vector<float> scores(positions);
    for (int p = 0; p < positions; ++p) {
        scores[p] = *std::max_element(logits[p], logits[p] + num_classes);
        if (!std::isfinite(scores[p])) throw std::runtime_error("nonfinite PP-DocLayoutV4 proposal");
    }
    std::vector<int> order(positions);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + max_queries, order.end(),
                      [&](int a, int b) { return scores[a] == scores[b] ? a < b : scores[a] > scores[b]; });
    for (int q = 0; q < max_queries; ++q) std::copy_n(memory[order[q]], channels, hidden[q]);
    // The encoder box MLP is pointwise, so only evaluate the selected positions.
    quads = bbox_head(hidden, w, "model.enc_bbox_head");
    for (int q = 0; q < max_queries; ++q) {
        for (int c = 0; c < coords; ++c) quads[q][c] += anchors[order[q]][c];
    }
    trace("init_reference_points", quads);
    for (float & x : quads.data) x = sigmoid(x);
}

float extent(const float * offsets) {
    float lo = offsets[0] - 0.5f, hi = lo;
    for (int i = 2; i < 8; i += 2) {
        lo = std::min(lo, offsets[i] - 0.5f);
        hi = std::max(hi, offsets[i] - 0.5f);
    }
    return hi - lo;
}

// grid_sample(..., align_corners=false, padding_mode=zeros). Coordinates
// are in sigmoid space and may lie outside the feature map.
void sample(float * dst, const Tensor & values, int start, int side, int head, float x, float y, float weight) {
    const float px = std::fma(2.0f * x - 1.0f + 1.0f, side * 0.5f, -0.5f);
    const float py = std::fma(2.0f * y - 1.0f + 1.0f, side * 0.5f, -0.5f);
    if (!std::isfinite(px) || !std::isfinite(py)) throw std::runtime_error("nonfinite PP-DocLayoutV4 sampling grid");
    if (px <= -1 || py <= -1 || px >= side || py >= side) return;
    const int x0 = static_cast<int>(std::floor(px)), y0 = static_cast<int>(std::floor(py));
    const float dx = px - x0, dy = py - y0;
    float sampled[head_dim] = {};
    for (int j = 0; j < 2; ++j) {
        if (y0 + j < 0 || y0 + j >= side) continue;
        for (int i = 0; i < 2; ++i) {
            if (x0 + i < 0 || x0 + i >= side) continue;
            const float * src = values[start + (y0 + j) * side + x0 + i] + head * head_dim;
            const float coefficient = (j ? dy : 1 - dy) * (i ? dx : 1 - dx);
            for (int d = 0; d < head_dim; ++d) sampled[d] = std::fma(coefficient, src[d], sampled[d]);
        }
    }
    for (int d = 0; d < head_dim; ++d) dst[d] += weight * sampled[d];
}

Tensor cross_attention(Tensor query, const Tensor & position, const Tensor & source, const Tensor & quads,
                       const Weights & w, const std::string & key) {
    add(query, position);
    constexpr int samples = levels_count * points;
    const auto offsets = linear(query, w, key + ".sampling_offsets", heads * samples * 2);
    auto weights = linear(query, w, key + ".attention_weights", heads * samples);
    const auto values = linear(source, w, key + ".value_proj", channels);
    Tensor output(max_queries, channels);
    for (int q = 0; q < max_queries; ++q) {
        // The sampling rectangle retains the predicted center. Its dimensions
        // are the full range of the four offsets in the respective axis.
        const float width = extent(quads[q] + 2), height = extent(quads[q] + 3);
        for (int h = 0; h < heads; ++h) {
            float * a = weights[q] + h * samples;
            softmax(a, samples);
            const float * delta = offsets[q] + h * samples * 2;
            int start = 0;
            for (int l = 0; l < levels_count; ++l) {
                for (int p = 0; p < points; ++p) {
                    const int s = l * points + p;
                    const float x = quads[q][0] + delta[2 * s] / points * width * 0.5f;
                    const float y = quads[q][1] + delta[2 * s + 1] / points * height * 0.5f;
                    sample(output[q] + h * head_dim, values, start, sides[l], h, x, y, a[s]);
                }
                start += sides[l] * sides[l];
            }
        }
    }
    return linear(output, w, key + ".output_proj", channels);
}

void decoder_layer(const Weights & w, const Tensor & source, int index, Tensor & hidden, Tensor & quads) {
    const auto idx = std::to_string(index);
    const auto key = "model.decoder.layers." + idx;
    const auto pos_input = relu(linear(quads, w, "model.decoder.query_pos_head.layers.0", 2 * channels));
    const auto position = linear(pos_input, w, "model.decoder.query_pos_head.layers.1", channels);
    add(hidden, self_attention(hidden, position, w, key + ".self_attn"));
    layer_norm(hidden, w, key + ".self_attn_layer_norm");
    add(hidden, cross_attention(hidden, position, source, quads, w, key + ".encoder_attn"));
    layer_norm(hidden, w, key + ".encoder_attn_layer_norm");
    const auto intermediate = relu(linear(hidden, w, key + ".fc1", 1024));
    add(hidden, linear(intermediate, w, key + ".fc2", channels));
    layer_norm(hidden, w, key + ".final_layer_norm");
    trace("decoder_" + idx, hidden);
    const auto delta = bbox_head(hidden, w, "model.decoder.bbox_embed." + idx);
    for (size_t i = 0; i < quads.data.size(); ++i) {
        quads.data[i] = sigmoid(inverse_sigmoid(quads.data[i]) + delta.data[i]);
    }
    trace("reference_" + idx, quads);
}

Tensor global_pointer(const Tensor & hidden, const Weights & w, bool successor) {
    const std::string key = successor ? "model.decoder_roor_" : "model.decoder_";
    const auto inputs = linear(hidden, w, key + "order_head.5", channels);
    const auto queries = linear(inputs, w, key + "global_pointer.q_proj", 64);
    const auto keys = linear(inputs, w, key + "global_pointer.k_proj", 64);
    Tensor scores(hidden.n, hidden.n);
    matmul(queries.data.data(), keys.data.data(), scores.data.data(), hidden.n, hidden.n, 64);
    for (float & v : scores.data) v *= 0.125f;
    for (int i = 0; i < scores.n; ++i) {
        if (successor) {
            scores[i][i] -= 1.e4f;
        } else {
            scores[i][i] = 0;
            for (int j = 0; j < i; ++j) {
                scores[i][j] -= scores[j][i];
                scores[j][i] = -scores[i][j];
            }
        }
    }
    return scores;
}

// S2R uses a directed, row-normalized adjacency. Do not amplify weak outgoing
// probabilities at terminal nodes. The checkpoint uses three steps and damping 1/2.
void fuse_order(Tensor & relative, const Tensor & successor, float weight) {
    const int n = relative.n;
    Tensor adjacency(n, n);
    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            adjacency[i][j] = i == j ? 0.0f : sigmoid(successor[i][j]);
            sum += adjacency[i][j];
        }
        for (int j = 0; j < n; ++j) adjacency[i][j] /= std::max(sum, 1.0f);
    }
    Tensor closure = adjacency, power = adjacency, transposed(n, n);
    for (int step = 1; step < 3; ++step) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) transposed[j][i] = power[i][j];
        matmul(adjacency.data.data(), transposed.data.data(), power.data.data(), n, n, n);
        for (float & x : power.data) x *= 0.5f;
        add(closure, power);
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) relative[i][j] += weight * (closure[i][j] - closure[j][i]);
}

} // namespace

page_output decode(const Weights & w, const std::vector<Tensor> & levels) {
    if (levels.size() != levels_count) throw std::invalid_argument("expected three PP-DocLayoutV4 feature levels");
    Tensor source(positions, channels);
    int start = 0;
    for (int l = 0; l < levels_count; ++l) {
        if (levels[l].n != sides[l] * sides[l] || levels[l].c != channels) {
            throw std::invalid_argument("invalid PP-DocLayoutV4 feature shape");
        }
        const auto projection = project(levels[l], w, "model.decoder_input_proj." + std::to_string(l));
        trace("decoder_input_" + std::to_string(l), projection);
        std::copy(projection.data.begin(), projection.data.end(), source[start]);
        start += projection.n;
    }

    Tensor hidden(max_queries, channels), quads(max_queries, coords);
    proposals(w, source, hidden, quads);
    for (int i = 0; i < 6; ++i) decoder_layer(w, source, i, hidden, quads);
    auto logits = linear(hidden, w, "model.decoder.class_embed.5", num_classes);
    auto successor = global_pointer(hidden, w, true);
    auto relative = global_pointer(hidden, w, false);
    fuse_order(relative, successor, w.get("model.s2r_fusion.a", { 1 })[0]);
    trace("logits", logits);
    trace("relative_order_logits", relative);
    trace("successor_order_logits", successor);

    page_output page;
    page.queries = max_queries;
    page.logits = std::move(logits.data);
    page.pred_boxes = std::move(quads.data);
    page.relative_logits = std::move(relative.data);
    page.successor_logits = std::move(successor.data);
    page.warp_params = deform(levels[1], w);
    return page;
}

} // namespace pp_doclayout_v4
