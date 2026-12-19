// Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team
// Copyright 2026 CrispStrobe
// SPDX-License-Identifier: Apache-2.0
// Native adaptation of the output contract and reading-order algorithm from
// transformers/models/pp_doclayout_v4/image_processing_pp_doclayout_v4.py.
// Modified into a bounded, dependency-free single-page C++ component.
#include "pp_doclayout_v4_postprocess.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace pp_doclayout_v4 {
namespace {

float sigmoid(float x) {
    const float e = std::exp(-std::abs(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

bool finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

struct edge {
    int target;
    float weight;
    bool active = true;
};
using graph = std::vector<std::vector<edge>>;

// DFS chooses the first cycle, with ascending query/neighbor indices. This is
// deliberately not a weakest-edge search over a whole SCC: overlapping cycles
// give different orders if a non-cycle edge is removed.
bool dfs_cycle(const graph & g, int v, std::vector<int> & state, std::vector<int> & path,
               std::vector<int> & cycle) {
    state[v] = 1;
    path.push_back(v);
    for (const edge & e : g[v]) {
        if (!e.active)
            continue;
        if (state[e.target] == 1) {
            cycle.assign(std::find(path.begin(), path.end(), e.target), path.end());
            return true;
        }
        if (state[e.target] == 0 && dfs_cycle(g, e.target, state, path, cycle))
            return true;
    }
    path.pop_back();
    state[v] = 2;
    return false;
}

void break_cycles(graph & g) {
    const int n = static_cast<int>(g.size());
    for (;;) {
        std::vector<int> state(n, 0), path, cycle;
        for (int v = 0; v < n && cycle.empty(); ++v)
            if (state[v] == 0)
                dfs_cycle(g, v, state, path, cycle);
        if (cycle.empty())
            return;

        edge * weakest = nullptr;
        for (size_t i = 0; i < cycle.size(); ++i) {
            int target = cycle[(i + 1) % cycle.size()];
            auto & outgoing = g[cycle[i]];
            auto it = std::find_if(outgoing.begin(), outgoing.end(),
                                   [target](const edge & e) { return e.active && e.target == target; });
            if (it == outgoing.end())
                throw std::logic_error("cycle edge missing");
            if (!weakest || it->weight < weakest->weight)
                weakest = &*it;
        }
        // Ties retain the first edge encountered in the cycle traversal.
        weakest->active = false;
    }
}

// Decode graph restricted to unique kept queries (sorted by original index).
std::vector<int> read_ranks(const page_output & page, const std::vector<int> & kept) {
    const int n = static_cast<int>(kept.size());
    std::vector<int> ranks(n, 0);
    if (n <= 1)
        return ranks;

    graph g(n);
    std::vector<float> rel(n * n, 0.0f), votes(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j)
                continue;
            const size_t index = kept[i] * page.queries + kept[j];
            const float s = page.successor_logits[index];
            if (s > 0.0f)
                g[i].push_back({j, s});
            rel[i * n + j] = sigmoid(page.relative_logits[index]);
            votes[j] += rel[i * n + j];
        }
    }
    break_cycles(g);

    std::vector<std::vector<int>> undirected(n);
    std::vector<int> in_degree(n, 0);
    for (int i = 0; i < n; ++i)
        for (const edge & e : g[i])
            if (e.active) {
                undirected[i].push_back(e.target);
                undirected[e.target].push_back(i);
                ++in_degree[e.target];
            }

    struct component {
        std::vector<int> order;
        float mean_vote;
    };
    std::vector<component> components;
    std::vector<bool> visited(n, false);
    for (int root = 0; root < n; ++root) {
        if (visited[root])
            continue;
        std::vector<int> nodes{root};
        visited[root] = true;
        for (size_t i = 0; i < nodes.size(); ++i)
            for (int other : undirected[nodes[i]])
                if (!visited[other]) {
                    visited[other] = true;
                    nodes.push_back(other);
                }
        std::sort(nodes.begin(), nodes.end());
        std::vector<int> candidates;
        for (int v : nodes)
            if (in_degree[v] == 0)
                candidates.push_back(v);

        // Kahn topological sort, resolving competing roots by their relative
        // order votes restricted to the current zero-in-degree candidates.
        component c{{}, 0.0f};
        while (!candidates.empty()) {
            int best = candidates.front();
            float best_vote = -1.0f;
            for (int v : candidates) {
                float vote = 0.0f;
                for (int other : candidates)
                    if (v != other)
                        vote += rel[v * n + other];
                if (vote > best_vote || (vote == best_vote && v < best)) {
                    best = v;
                    best_vote = vote;
                }
            }
            candidates.erase(std::find(candidates.begin(), candidates.end(), best));
            c.order.push_back(best);
            for (const edge & e : g[best])
                if (e.active && --in_degree[e.target] == 0)
                    candidates.push_back(e.target);
        }
        if (c.order.size() != nodes.size())
            throw std::logic_error("reading-order graph still cyclic");
        for (int v : c.order)
            c.mean_vote += votes[v];
        c.mean_vote /= static_cast<float>(c.order.size());
        components.push_back(std::move(c));
    }
    std::stable_sort(components.begin(), components.end(),
                     [](const component & a, const component & b) { return a.mean_vote < b.mean_vote; });
    int rank = 0;
    for (const component & c : components)
        for (int v : c.order)
            ranks[v] = rank++;
    return ranks;
}

} // namespace

const char * label_name(int label) {
    static const char * names[num_classes] = {
        "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title",
        "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image",
        "image", "inline_formula", "number", "paragraph_title", "reference", "reference_content", "seal",
        "table", "text", "vertical_text", "vision_footnote",
    };
    return label >= 0 && label < num_classes ? names[label] : nullptr;
}

page_result postprocess(const page_output & page, int width, int height, float threshold) {
    const int n = page.queries;
    if (n < 0 || n > max_queries || width <= 0 || height <= 0 || !std::isfinite(threshold) ||
        threshold < 0.0f || threshold > 1.0f)
        throw std::invalid_argument("invalid layout dimensions or score threshold");

    if (page.logits.size() != static_cast<size_t>(n * num_classes) ||
        page.pred_boxes.size() != static_cast<size_t>(n * 10) ||
        page.relative_logits.size() != static_cast<size_t>(n * n) ||
        page.successor_logits.size() != static_cast<size_t>(n * n))
        throw std::invalid_argument("invalid PP-DocLayoutV4 tensor sizes");
    if (!finite(page.logits) || !finite(page.relative_logits) || !finite(page.successor_logits) ||
        !std::all_of(page.pred_boxes.begin(), page.pred_boxes.end(),
                     [](float x) { return std::isfinite(x) && x >= 0.0f && x <= 1.0f; }))
        throw std::invalid_argument("invalid PP-DocLayoutV4 tensor values");
    if (page.warp_params && !std::all_of(page.warp_params->begin(), page.warp_params->end(),
                                         [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid page geometry");

    // Flattened top-q over (query, class), NOT one argmax per query. Store
    // scores once and keep exactly the highest n, then apply threshold.
    std::vector<float> scores;
    scores.reserve(page.logits.size());
    for (float logit : page.logits)
        scores.push_back(sigmoid(logit));
    std::vector<int> top(scores.size());
    std::iota(top.begin(), top.end(), 0);
    std::partial_sort(top.begin(), top.begin() + n, top.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    top.resize(n);
    top.erase(std::remove_if(top.begin(), top.end(), [&](int index) { return scores[index] < threshold; }),
              top.end());

    std::vector<int> unique;
    for (int index : top)
        unique.push_back(index / num_classes);
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    const auto ranks = read_ranks(page, unique);

    page_result result;
    result.warp_params = page.warp_params;
    result.regions.reserve(top.size());
    for (int index : top) {
        int query = index / num_classes;
        const float * p = page.pred_boxes.data() + query * 10;
        region r{};
        r.query = query;
        r.label = index % num_classes;
        r.rank = ranks[std::lower_bound(unique.begin(), unique.end(), query) - unique.begin()];
        r.score = scores[index];
        for (int i = 0; i < 4; ++i) {
            r.quad[2 * i] = (p[0] + (p[2 + 2 * i] - 0.5f)) * width;
            r.quad[2 * i + 1] = (p[1] + (p[3 + 2 * i] - 0.5f)) * height;
        }
        r.box = {r.quad[0], r.quad[1], r.quad[0], r.quad[1]};
        for (int i = 1; i < 4; ++i) {
            r.box[0] = std::min(r.box[0], r.quad[2 * i]);
            r.box[1] = std::min(r.box[1], r.quad[2 * i + 1]);
            r.box[2] = std::max(r.box[2], r.quad[2 * i]);
            r.box[3] = std::max(r.box[3], r.quad[2 * i + 1]);
        }
        result.regions.push_back(r);
    }
    std::stable_sort(result.regions.begin(), result.regions.end(),
                     [](const region & a, const region & b) { return a.rank < b.rank; });
    return result;
}

} // namespace pp_doclayout_v4
