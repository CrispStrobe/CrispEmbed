// word_align.cpp: see word_align.h for provenance and semantics.

#include "word_align.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <utility>

namespace word_align {
namespace {

// Row-major m x n matrix.
struct matrix {
    int m = 0, n = 0;
    std::vector<double> v;
    matrix(int rows, int cols, double fill = 0.0) : m(rows), n(cols), v((size_t)rows * cols, fill) {}
    double & at(int i, int j) { return v[(size_t)i * n + j]; }
    double at(int i, int j) const { return v[(size_t)i * n + j]; }
};

using mask = std::vector<char>; // row-major, 1 = linked

bool valid(const sentence & s) {
    return s.hidden && s.word_ids && s.n_tokens > 0 && s.dim > 0;
}

// Collapse linked token pairs to word pairs, keeping the best score.
std::vector<link> to_words(const mask & linked, const matrix & score, const int32_t * src_ids,
                           const int32_t * tgt_ids) {
    std::map<std::pair<int32_t, int32_t>, float> best; // ordered by (src, tgt)
    for (int i = 0; i < score.m; i++) {
        for (int j = 0; j < score.n; j++) {
            if (!linked[(size_t)i * score.n + j]) continue;
            const float s = (float)score.at(i, j);
            auto ins = best.emplace(std::make_pair(src_ids[i], tgt_ids[j]), s);
            if (!ins.second) ins.first->second = std::max(ins.first->second, s);
        }
    }
    std::vector<link> out;
    out.reserve(best.size());
    for (const auto & kv : best) out.push_back({ kv.first.first, kv.first.second, kv.second });
    return out;
}

// ---------------------------------------------------------------------------
// awesome-align
// ---------------------------------------------------------------------------

void softmax(std::vector<double> & x, double scale) {
    const double hi = *std::max_element(x.begin(), x.end());
    double sum = 0.0;
    for (double & e : x) sum += (e = std::exp((e - hi) * scale));
    for (double & e : x) e /= sum;
}

// 1.5-entmax by full sort (sparsemax.py:_entmax_threshold_and_support, k=None).
void entmax15(std::vector<double> & x, double) {
    const double hi = *std::max_element(x.begin(), x.end());
    for (double & e : x) e = (e - hi) / 2.0;
    std::vector<double> sorted = x;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    std::vector<double> tau(sorted.size());
    double sum = 0.0, sum_sq = 0.0;
    size_t support = 0;
    for (size_t k = 0; k < sorted.size(); k++) {
        const double rho = (double)(k + 1);
        sum += sorted[k];
        sum_sq += sorted[k] * sorted[k];
        const double mean = sum / rho;
        const double ss = rho * (sum_sq / rho - mean * mean);
        tau[k] = mean - std::sqrt(std::max((1.0 - ss) / rho, 0.0));
        support += tau[k] <= sorted[k];
    }
    const double t = tau[support - 1]; // k = 0 always qualifies: tau = sorted[0] - 1
    for (double & e : x) {
        const double d = std::max(e - t, 0.0);
        e = d * d;
    }
}

template <typename F> matrix over_rows(const matrix & s, F && normalize, double scale) {
    matrix out(s.m, s.n);
    std::vector<double> line(s.n);
    for (int i = 0; i < s.m; i++) {
        for (int j = 0; j < s.n; j++) line[j] = s.at(i, j);
        normalize(line, scale);
        for (int j = 0; j < s.n; j++) out.at(i, j) = line[j];
    }
    return out;
}

template <typename F> matrix over_cols(const matrix & s, F && normalize, double scale) {
    matrix out(s.m, s.n);
    std::vector<double> line(s.m);
    for (int j = 0; j < s.n; j++) {
        for (int i = 0; i < s.m; i++) line[i] = s.at(i, j);
        normalize(line, scale);
        for (int i = 0; i < s.m; i++) out.at(i, j) = line[i];
    }
    return out;
}

// ---------------------------------------------------------------------------
// SimAlign
// ---------------------------------------------------------------------------

// First maximum wins, as in numpy.argmax.
int argmax_row(const matrix & s, int i) {
    int best = 0;
    for (int j = 1; j < s.n; j++)
        if (s.at(i, j) > s.at(i, best)) best = j;
    return best;
}

int argmax_col(const matrix & s, int j) {
    int best = 0;
    for (int i = 1; i < s.m; i++)
        if (s.at(i, j) > s.at(best, j)) best = i;
    return best;
}

mask forward(const matrix & s) {
    mask out(s.v.size(), 0);
    for (int i = 0; i < s.m; i++) out[(size_t)i * s.n + argmax_row(s, i)] = 1;
    return out;
}

mask backward(const matrix & s) {
    mask out(s.v.size(), 0);
    for (int j = 0; j < s.n; j++) out[(size_t)argmax_col(s, j) * s.n + j] = 1;
    return out;
}

mask intersect(const matrix & s) {
    mask out = forward(s);
    const mask b = backward(s);
    for (size_t k = 0; k < out.size(); k++) out[k] &= b[k];
    return out;
}

// SentenceAligner.iter_max with its default max_count=2: the intersection, plus
// one more intersection in which rows/columns that already have a link are
// damped by alpha and cells whose row AND column are both linked are excluded.
mask itermax(const matrix & sim) {
    constexpr double alpha = 0.9;
    mask inter = intersect(sim);
    if (std::min(sim.m, sim.n) <= 2) return inter;

    std::vector<char> row_free(sim.m, 1), col_free(sim.n, 1);
    for (int i = 0; i < sim.m; i++)
        for (int j = 0; j < sim.n; j++)
            if (inter[(size_t)i * sim.n + j]) row_free[i] = col_free[j] = 0;
    // Upstream stops once either side is fully covered.
    if (std::find(row_free.begin(), row_free.end(), 1) == row_free.end() ||
        std::find(col_free.begin(), col_free.end(), 1) == col_free.end())
        return inter;

    matrix damped = sim;
    for (int i = 0; i < sim.m; i++)
        for (int j = 0; j < sim.n; j++) damped.at(i, j) *= std::min(alpha * row_free[i] + alpha * col_free[j], 1.0);
    const mask extra = intersect(damped);
    for (int i = 0; i < sim.m; i++)
        for (int j = 0; j < sim.n; j++)
            if ((row_free[i] || col_free[j]) && extra[(size_t)i * sim.n + j]) inter[(size_t)i * sim.n + j] = 1;
    return inter;
}

// Maximum-weight matching of maximum cardinality on the bipartite graph whose
// edges are the non-zero cells (networkx max_weight_matching(maxcardinality=True)
// over a sparse biadjacency matrix). Hungarian algorithm, O(min^2 * max). Absent
// edges get a penalty no set of real edges can outweigh, so cardinality is
// maximized first; any that are still picked are dropped.
mask max_weight_match(const matrix & sim) {
    const bool flip = sim.m > sim.n;
    const int m = flip ? sim.n : sim.m, n = flip ? sim.m : sim.n;
    double top = 0.0;
    for (double x : sim.v) top = std::max(top, x);
    const double absent = (top + 1.0) * (m + 1);
    auto weight = [&](int i, int j) { return flip ? sim.at(j, i) : sim.at(i, j); };
    auto cost = [&](int i, int j) {
        const double w = weight(i, j);
        return w == 0.0 ? absent : -w;
    };

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(m + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> owner(n + 1, 0), prev(n + 1, 0); // 1-based; owner[j] = row matched to column j
    for (int i = 1; i <= m; i++) {
        owner[0] = i;
        int j0 = 0;
        std::vector<double> slack(n + 1, inf);
        std::vector<char> used(n + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = owner[j0];
            double delta = inf;
            int j1 = 0;
            for (int j = 1; j <= n; j++) {
                if (used[j]) continue;
                const double reduced = cost(i0 - 1, j - 1) - u[i0] - v[j];
                if (reduced < slack[j]) {
                    slack[j] = reduced;
                    prev[j] = j0;
                }
                if (slack[j] < delta) {
                    delta = slack[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; j++) {
                if (used[j]) {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            j0 = j1;
        } while (owner[j0] != 0);
        for (; j0; j0 = prev[j0]) owner[j0] = owner[prev[j0]];
    }

    mask out(sim.v.size(), 0);
    for (int j = 1; j <= n; j++) {
        if (!owner[j]) continue;
        const int a = owner[j] - 1, b = j - 1;
        if (weight(a, b) == 0.0) continue;
        out[flip ? (size_t)b * sim.n + a : (size_t)a * sim.n + b] = 1;
    }
    return out;
}

// Unit-length vectors, one per token or (averaged) per word; `ids` receives the
// word index of each.
std::vector<double> unit_vectors(const sentence & s, bool average_words, std::vector<int32_t> & ids) {
    std::vector<double> out;
    ids.clear();
    for (int t = 0; t < s.n_tokens;) {
        int end = t + 1;
        if (average_words)
            while (end < s.n_tokens && s.word_ids[end] == s.word_ids[t]) end++;
        const size_t at = out.size();
        out.resize(at + s.dim, 0.0);
        double norm = 0.0;
        for (int k = t; k < end; k++)
            for (int d = 0; d < s.dim; d++) out[at + d] += s.hidden[(size_t)k * s.dim + d];
        for (int d = 0; d < s.dim; d++) norm += out[at + d] * out[at + d];
        norm = std::sqrt(norm);
        if (norm > 0.0) // sklearn.normalize leaves zero rows alone
            for (int d = 0; d < s.dim; d++) out[at + d] /= norm;
        ids.push_back(s.word_ids[t]);
        t = end;
    }
    return out;
}

} // namespace

std::vector<link> awesome(const sentence & src, const sentence & tgt, extraction ex, float threshold) {
    if (!valid(src) || !valid(tgt) || src.dim != tgt.dim) return {};
    matrix s(src.n_tokens, tgt.n_tokens);
    for (int i = 0; i < s.m; i++) {
        const float * a = src.hidden + (size_t)i * src.dim;
        for (int j = 0; j < s.n; j++) {
            const float * b = tgt.hidden + (size_t)j * tgt.dim;
            double dot = 0.0;
            for (int d = 0; d < src.dim; d++) dot += (double)a[d] * b[d];
            s.at(i, j) = dot;
        }
    }

    const auto normalize = ex == extraction::entmax15 ? entmax15 : softmax;
    const double cut = ex == extraction::entmax15 ? 0.0 : threshold;
    const matrix p_src = over_rows(s, normalize, 1.0);
    const matrix p_tgt = over_cols(s, normalize, 1.0);
    mask linked(s.v.size());
    for (size_t k = 0; k < linked.size(); k++) linked[k] = p_src.v[k] > cut && p_tgt.v[k] > cut;

    // Upstream's reported probability is a tempered softmax for either extraction.
    const matrix q_src = over_rows(s, softmax, 1.0 / std::sqrt((double)s.n));
    const matrix q_tgt = over_cols(s, softmax, 1.0 / std::sqrt((double)s.m));
    matrix prob(s.m, s.n);
    for (size_t k = 0; k < prob.v.size(); k++)
        prob.v[k] = 2.0 * q_src.v[k] * q_tgt.v[k] / (q_src.v[k] + q_tgt.v[k] + 1e-9);
    return to_words(linked, prob, src.word_ids, tgt.word_ids);
}

std::vector<link> simalign(const sentence & src, const sentence & tgt, matching mode, bool average_words,
                           float distortion) {
    if (!valid(src) || !valid(tgt) || src.dim != tgt.dim) return {};
    std::vector<int32_t> src_ids, tgt_ids;
    const std::vector<double> a = unit_vectors(src, average_words, src_ids);
    const std::vector<double> b = unit_vectors(tgt, average_words, tgt_ids);

    matrix sim((int)src_ids.size(), (int)tgt_ids.size());
    for (int i = 0; i < sim.m; i++) {
        for (int j = 0; j < sim.n; j++) {
            double dot = 0.0;
            for (int d = 0; d < src.dim; d++) dot += a[(size_t)i * src.dim + d] * b[(size_t)j * src.dim + d];
            sim.at(i, j) = (dot + 1.0) / 2.0;
            if (distortion != 0.0f && sim.m > 1 && sim.n > 1) {
                const double gap = (double)j / (sim.n - 1) - (double)i / (sim.m - 1);
                sim.at(i, j) *= 1.0 - gap * gap * distortion;
            }
        }
    }

    mask linked;
    switch (mode) {
    case matching::inter:
        linked = intersect(sim);
        break;
    case matching::itermax:
        linked = itermax(sim);
        break;
    case matching::mwmf:
        linked = max_weight_match(sim);
        break;
    case matching::fwd:
        linked = forward(sim);
        break;
    case matching::rev:
        linked = backward(sim);
        break;
    }
    return to_words(linked, sim, src_ids.data(), tgt_ids.data());
}

} // namespace word_align
