#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace crisparabic {
// Chu–Liu/Edmonds, with the root chosen by the relation head. Each matrix
// entry is indexed by dependent first. Keep original endpoints across nested
// contractions so expansion never needs to retain old square matrices.
inline std::vector<size_t> maximum_tree(const std::vector<float> & arcs, size_t n, size_t root) {
    if (!n || n > 512 || arcs.size() != n * n || root >= n) throw std::invalid_argument("invalid dependency graph");
    struct Edge {
        double score = -std::numeric_limits<double>::infinity();
        size_t dep = 0, head = 0;
    };
    struct Level {
        std::vector<Edge> incoming;
        std::vector<size_t> owner;
    };
    std::vector<Level> levels;
    std::vector<Edge> matrix(n * n);
    for (size_t i = 0; i < arcs.size(); ++i) {
        if (!std::isfinite(arcs[i])) throw std::invalid_argument("nonfinite dependency score");
        matrix[i] = { arcs[i], i / n, i % n };
    }
    std::vector<size_t> owner(n);
    std::iota(owner.begin(), owner.end(), 0);
    size_t m = n;
    while (true) {
        const size_t r = owner[root];
        std::vector<Edge> chosen(m);
        std::vector<size_t> parent(m, r), visit(m, m), group(m, m);
        chosen[r] = { 0, root, root };
        for (size_t i = 0; i < m; ++i) {
            if (i == r) continue;
            for (size_t j = 0; j < m; ++j) {
                const auto & e = matrix[i * m + j];
                if (i != j && e.score > chosen[i].score) {
                    chosen[i] = e;
                    parent[i] = j;
                }
            }
        }
        size_t count = 0;
        for (size_t i = 0; i < m; ++i) {
            size_t j = i;
            while (j != r && visit[j] == m) {
                visit[j] = i;
                j = parent[j];
            }
            if (j == r || visit[j] != i) continue;
            const size_t start = j;
            do {
                group[j] = count;
                j = parent[j];
            } while (j != start);
            ++count;
        }
        if (!count) {
            while (!levels.empty()) {
                auto & level = levels.back();
                for (const auto & e : chosen) level.incoming[level.owner[e.dep]] = e;
                chosen.swap(level.incoming);
                levels.pop_back();
            }
            std::vector<size_t> heads(n);
            for (const auto & e : chosen) heads[e.dep] = e.head;
            return heads;
        }
        for (auto & g : group)
            if (g == m) g = count++;
        std::vector<Edge> next(count * count);
        for (size_t i = 0; i < m; ++i) {
            if (i == r) continue;
            for (size_t j = 0; j < m; ++j) {
                if (group[i] == group[j]) continue;
                auto edge = matrix[i * m + j];
                // An incoming edge replaces the locally best one for i.
                edge.score -= chosen[i].score;
                auto & best = next[group[i] * count + group[j]];
                if (edge.score > best.score) best = edge;
            }
        }
        levels.push_back({ std::move(chosen), owner });
        for (auto & i : owner) i = group[i];
        matrix.swap(next);
        m = count;
    }
}
} // namespace crisparabic
