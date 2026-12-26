// word_align.cpp: see word_align.h for provenance and semantics.

#include "word_align.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <string>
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

// Links on the wrong side of a cut count this often against those before it.
static constexpr long cross_penalty = 3;

std::vector<cut> sentence_cuts(const std::vector<link> & links, const std::vector<char> & src_ends,
                               const std::vector<char> & tgt_ends) {
    // Shorter parts have too little context, and abbreviations look like them.
    constexpr int min_words = 5;
    std::vector<cut> out;
    cut last;
    std::vector<long> before(tgt_ends.size() + 1), all(tgt_ends.size() + 1);
    for (int i = 1; i <= (int)src_ends.size(); i++) {
        if (!src_ends[i - 1] || i - last.src < min_words) continue;
        // Links behind the last cut: to the first j target words, from the
        // source words before i and from all.
        std::fill(before.begin(), before.end(), 0);
        std::fill(all.begin(), all.end(), 0);
        for (const link & l : links) {
            if (l.src < last.src || l.tgt < last.tgt) continue;
            all[l.tgt + 1]++;
            if (l.src < i) before[l.tgt + 1]++;
        }
        for (size_t j = 1; j < all.size(); j++) {
            all[j] += all[j - 1];
            before[j] += before[j - 1];
        }
        long best = 0;
        cut found;
        for (int j = last.tgt + min_words; j <= (int)tgt_ends.size(); j++) {
            if (!tgt_ends[j - 1]) continue;
            const long crossing = before.back() + all[j] - 2 * before[j];
            const long score = before[j] - cross_penalty * crossing;
            if (score > best) {
                best = score;
                found = { i, j };
            }
        }
        // Enough links have to speak for it, against chance.
        if (10 * best >= 3 * std::min(found.src - last.src, found.tgt - last.tgt) && best > 0) {
            out.push_back(found);
            last = found;
        }
    }
    return out;
}

cut any_cut(const std::vector<link> & links, int n_src, int n_tgt, int rest_src, int rest_tgt) {
    std::vector<std::vector<int>> of_src(n_src);
    std::vector<long> all(n_tgt + 1, 0); // links to the first j target words
    for (const link & l : links) {
        of_src[l.src].push_back(l.tgt);
        all[l.tgt + 1]++;
    }
    for (int j = 0; j < n_tgt; j++) all[j + 1] += all[j];
    // Words near an edge may have their partner behind it.
    const int max_src = n_src - n_src / 3, max_tgt = n_tgt - n_tgt / 3;
    long best = 0, from_src = 0;
    cut found;
    std::vector<int> at_tgt(n_tgt, 0); // links from the first i source words
    for (int i = 1; i <= n_src; i++) {
        for (int j : of_src[i - 1]) at_tgt[j]++;
        from_src += (long)of_src[i - 1].size();
        long before = 0;
        for (int j = 1; j <= n_tgt; j++) {
            before += at_tgt[j - 1];
            const long score = before - cross_penalty * (from_src + all[j] - 2 * before);
            if (score > best && (i <= max_src || rest_src == 0) && (j <= max_tgt || rest_tgt == 0)) {
                best = score;
                found = { i, j };
            }
        }
    }
    if (best > 0) return found;
    const double ratio = (double)(n_tgt + rest_tgt) / (n_src + rest_src);
    found = { n_src, (int)std::lround(n_src * ratio) };
    if (found.tgt > n_tgt) found = { (int)std::lround(n_tgt / ratio), n_tgt };
    return { std::min(std::max(found.src, 1), n_src), std::min(std::max(found.tgt, 1), n_tgt) };
}

namespace {

// How well each token fits each sentence of the other text: its best cosine
// there, less the average over all sentences. [n_tokens, n_sentences]
void subtract_mean(std::vector<float> & fit, int n_sentences) {
    for (size_t at = 0; at < fit.size(); at += n_sentences) {
        float sum = 0.0f;
        for (int k = 0; k < n_sentences; k++) sum += fit[at + k];
        for (int k = 0; k < n_sentences; k++) fit[at + k] -= sum / n_sentences;
    }
}

// Sum over the tokens of the first i sentences of the best fit among `width`
// sentences from j on: [i * n_other + j].
std::vector<double> fit_sums(const std::vector<float> & fit, const std::vector<int> & at, int n_other, int width) {
    std::vector<double> out(at.size() * n_other, 0.0);
    for (size_t i = 1; i < at.size(); i++) {
        double * row = &out[i * n_other];
        std::copy(row - n_other, row, row);
        for (int t = at[i - 1]; t < at[i]; t++) {
            const float * f = &fit[(size_t)t * n_other];
            for (int j = 0; j + width <= n_other; j++) row[j] += *std::max_element(f + j, f + j + width);
        }
    }
    return out;
}

float dot(const float * a, const float * b, int n) {
    float lanes[8] = {};
    int d = 0;
    for (; d + 8 <= n; d += 8)
        for (int k = 0; k < 8; k++) lanes[k] += a[d + k] * b[d + k];
    float sum = 0.0f;
    for (; d < n; d++) sum += a[d] * b[d];
    for (float x : lanes) sum += x;
    return sum;
}

std::vector<float> unit_rows(const sentence & s) {
    std::vector<float> out(s.hidden, s.hidden + (size_t)s.n_tokens * s.dim);
    for (int t = 0; t < s.n_tokens; t++) {
        float * row = &out[(size_t)t * s.dim];
        const float norm = std::sqrt(dot(row, row, s.dim));
        if (norm > 0.0f)
            for (int d = 0; d < s.dim; d++) row[d] /= norm;
    }
    return out;
}

struct fits {
    std::vector<float> src, tgt; // of the tokens on this side to the sentences of the other
};

fits compare(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
             const std::vector<int> & tgt_at) {
    const int m = (int)src_at.size() - 1, n = (int)tgt_at.size() - 1;
    fits out;
    out.src.assign((size_t)src.n_tokens * n, -1.0f);
    out.tgt.assign((size_t)tgt.n_tokens * m, -1.0f);
    const std::vector<float> a = unit_rows(src), b = unit_rows(tgt);
    for (int i = 0; i < m; i++)
        for (int t = src_at[i]; t < src_at[i + 1]; t++)
            for (int j = 0; j < n; j++) {
                float & best = out.src[(size_t)t * n + j];
                for (int u = tgt_at[j]; u < tgt_at[j + 1]; u++) {
                    const float cosine = dot(&a[(size_t)t * src.dim], &b[(size_t)u * src.dim], src.dim);
                    best = std::max(best, cosine);
                    float & back = out.tgt[(size_t)u * m + i];
                    back = std::max(back, cosine);
                }
            }
    subtract_mean(out.src, n);
    subtract_mean(out.tgt, m);
    return out;
}

// match_sentences for texts of moderate length
std::vector<block> match_stretch(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                                 const std::vector<int> & tgt_at) {
    if (src.n_tokens <= 0 || tgt.n_tokens <= 0) return {};
    const int m = (int)src_at.size() - 1, n = (int)tgt_at.size() - 1;
    const fits fit = compare(src, src_at, tgt, tgt_at);

    // Penalties per token, found on joined gold sentences in four language pairs:
    // for sides of different length, and for each sentence beyond one to one.
    constexpr double uneven = 0.05, merged = 0.03;
    constexpr int widest = 3;
    std::vector<std::vector<double>> src_sum, tgt_sum;
    for (int width = 1; width <= widest; width++) {
        src_sum.push_back(fit_sums(fit.src, src_at, n, width));
        tgt_sum.push_back(fit_sums(fit.tgt, tgt_at, m, width));
    }
    const double ratio = (double)src.n_tokens / tgt.n_tokens;
    const auto score = [&](int i, int j, int a, int b) { // the last a and b of the first i and j sentences
        const double p = src_at[i] - src_at[i - a], q = tgt_at[j] - tgt_at[j - b];
        if (p == 0 || q == 0) return -1.0;
        const std::vector<double> &x = src_sum[b - 1], &y = tgt_sum[a - 1];
        const double sum = x[(size_t)i * n + j - b] - x[(size_t)(i - a) * n + j - b] +
                           ratio * (y[(size_t)j * m + i - a] - y[(size_t)(j - b) * m + i - a]);
        const double gap = std::fabs(std::log((p + 3) / (q * ratio + 3)));
        return (sum - (uneven * gap + merged * (a + b - 2)) * (p + q * ratio)) / 2;
    };

    static const int shapes[][2] = { { 1, 1 }, { 1, 2 }, { 2, 1 }, { 1, 3 }, { 3, 1 }, { 2, 2 }, { 1, 0 }, { 0, 1 } };
    std::vector<double> best((size_t)(m + 1) * (n + 1), -1.0);
    std::vector<int> shape(best.size(), -1);
    best[0] = 0.0;
    for (int i = 0; i <= m; i++) {
        for (int j = 0; j <= n; j++) {
            const size_t at = (size_t)i * (n + 1) + j;
            for (int k = 0; k < (int)(sizeof(shapes) / sizeof(shapes[0])); k++) {
                const int a = shapes[k][0], b = shapes[k][1];
                if (a > i || b > j) continue;
                const double total = best[at - (size_t)a * (n + 1) - b] + (a && b ? score(i, j, a, b) : 0.0);
                if (total > best[at] || shape[at] < 0) {
                    best[at] = total;
                    shape[at] = k;
                }
            }
        }
    }
    std::vector<block> out;
    for (int i = m, j = n; i > 0 || j > 0;) {
        const int * s = shapes[shape[(size_t)i * (n + 1) + j]];
        if (s[0] && s[1]) out.push_back({ { i - s[0], j - s[1] }, { i, j } });
        i -= s[0];
        j -= s[1];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// match_pieces for texts of moderate length
std::vector<cut> path_stretch(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                              const std::vector<int> & tgt_at) {
    if (src.n_tokens <= 0 || tgt.n_tokens <= 0) return {};
    const int m = (int)src_at.size() - 1, n = (int)tgt_at.size() - 1;
    // How well each pair of pieces fits, less what pairs have to exceed to count.
    constexpr float least = 0.03f;
    std::vector<float> pair((size_t)m * n, -least);
    {
        const fits fit = compare(src, src_at, tgt, tgt_at);
        for (int i = 0; i < m; i++)
            for (int t = src_at[i]; t < src_at[i + 1]; t++)
                for (int j = 0; j < n; j++)
                    pair[(size_t)i * n + j] += fit.src[(size_t)t * n + j] / (2 * (src_at[i + 1] - src_at[i]));
        for (int j = 0; j < n; j++)
            for (int u = tgt_at[j]; u < tgt_at[j + 1]; u++)
                for (int i = 0; i < m; i++)
                    pair[(size_t)i * n + j] += fit.tgt[(size_t)u * m + i] / (2 * (tgt_at[j + 1] - tgt_at[j]));
    }
    // A step on both sides counts fully, one on a single side half, and passing over
    // a piece costs nothing.
    std::vector<double> best((size_t)(m + 1) * (n + 1), 0.0);
    std::vector<char> step(best.size(), 0);
    static const int moves[][2] = { { 1, 1 }, { 1, 0 }, { 0, 1 }, { 1, 0 }, { 0, 1 } };
    static const double weight[] = { 1.0, 0.5, 0.5, 0.0, 0.0 };
    for (int i = 1; i <= m; i++)
        for (int j = 1; j <= n; j++) {
            const size_t at = (size_t)i * (n + 1) + j;
            best[at] = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < 5; k++) {
                const double total = best[at - (size_t)moves[k][0] * (n + 1) - moves[k][1]] +
                                     weight[k] * pair[(size_t)(i - 1) * n + j - 1];
                if (total > best[at]) {
                    best[at] = total;
                    step[at] = (char)k;
                }
            }
        }
    std::vector<cut> out;
    for (int i = m, j = n; i > 0 && j > 0;) {
        const int k = step[(size_t)i * (n + 1) + j];
        if (weight[k] > 0.0) out.push_back({ i - 1, j - 1 });
        i -= moves[k][0];
        j -= moves[k][1];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

bool comparable(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                const std::vector<int> & tgt_at) {
    return src.hidden && tgt.hidden && src.n_tokens > 0 && tgt.n_tokens > 0 && src.dim > 0 && src.dim == tgt.dim &&
           src_at.size() >= 2 && tgt_at.size() >= 2 && src_at.back() == src.n_tokens && tgt_at.back() == tgt.n_tokens;
}

// The sentences from `first` on that fit into `size` tokens, at least one.
int take(const std::vector<int> & at, int first, int size) {
    const auto it = std::upper_bound(at.begin() + first + 1, at.end(), at[first] + size);
    return std::max((int)(it - at.begin()) - 1, first + 1);
}

// The sentences [first, last) alone, and where their tokens start.
sentence part(const sentence & s, const std::vector<int> & at, int first, int last, std::vector<int> & out) {
    out.assign(at.begin() + first, at.begin() + last + 1);
    for (int & x : out) x -= at[first];
    return sentence{ s.hidden + (size_t)at[first] * s.dim, out.back(), s.dim, nullptr };
}

} // namespace

std::vector<cut> match_pieces(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                              const std::vector<int> & tgt_at, int longest) {
    if (!comparable(src, src_at, tgt, tgt_at)) return {};
    const int m = (int)src_at.size() - 1, n = (int)tgt_at.size() - 1;
    std::vector<cut> out;
    std::vector<int> a_at, b_at;
    for (cut from; from.src < m && from.tgt < n;) {
        const cut to{ take(src_at, from.src, longest), take(tgt_at, from.tgt, longest) };
        const bool last = to.src == m && to.tgt == n;
        const sentence a = part(src, src_at, from.src, to.src, a_at), b = part(tgt, tgt_at, from.tgt, to.tgt, b_at);
        // As in match_sentences, the end of a stretch is matched again with the next.
        const cut sure{ last ? m : take(src_at, from.src, longest * 3 / 4),
                        last ? n : take(tgt_at, from.tgt, longest * 3 / 4) };
        cut next = from;
        for (const cut & k : path_stretch(a, a_at, b, b_at)) {
            const cut whole{ from.src + k.src, from.tgt + k.tgt };
            if (whole.src >= sure.src || whole.tgt >= sure.tgt) break;
            out.push_back(whole);
            next = { whole.src + 1, whole.tgt + 1 };
        }
        if (last || next.src == from.src) break;
        from = next;
    }
    return out;
}

std::vector<block> match_sentences(const sentence & src, const std::vector<int> & src_at, const sentence & tgt,
                                   const std::vector<int> & tgt_at, int longest) {
    if (!comparable(src, src_at, tgt, tgt_at)) return {};
    const int m = (int)src_at.size() - 1, n = (int)tgt_at.size() - 1;
    std::vector<block> out;
    std::vector<int> a_at, b_at;
    for (cut from; from.src < m && from.tgt < n;) {
        const cut to{ take(src_at, from.src, longest), take(tgt_at, from.tgt, longest) };
        const bool last = to.src == m && to.tgt == n;
        const sentence a = part(src, src_at, from.src, to.src, a_at), b = part(tgt, tgt_at, from.tgt, to.tgt, b_at);
        // The partners of the last sentences may lie behind this stretch, so they are
        // matched again with the next one.
        const cut sure{ last ? m : take(src_at, from.src, longest * 3 / 4),
                        last ? n : take(tgt_at, from.tgt, longest * 3 / 4) };
        cut next = from;
        for (const block & k : match_stretch(a, a_at, b, b_at)) {
            const block whole{ { from.src + k.from.src, from.tgt + k.from.tgt },
                               { from.src + k.to.src, from.tgt + k.to.tgt } };
            if (whole.to.src > sure.src || whole.to.tgt > sure.tgt) break;
            out.push_back(whole);
            next = whole.to;
        }
        if (next.src == from.src) break;
        from = next;
    }
    return out;
}

std::vector<char> sentence_ends(const char * const * words, int n_words) {
    static const char * const marks[] = { ".",      "!",      "?",      "\u2026", "\u3002", "\uFF01",
                                          "\uFF1F", "\uFF0E", "\u061F", "\u06D4", "\u0964" };
    static const char * const closers[] = { "\"",     "'",      ")",      "]",      "\u201C", "\u201D",
                                            "\u2019", "\u00BB", "\u00AB", "\u300D", "\u300F", "\uFF09" };
    std::vector<char> out(n_words, 0);
    for (int w = 0; w < n_words; w++) {
        std::string s = words[w] ? words[w] : "";
        const auto strip = [&](const char * end) {
            const size_t k = std::strlen(end);
            if (s.size() < k || s.compare(s.size() - k, k, end) != 0) return false;
            s.resize(s.size() - k);
            return true;
        };
        const auto strip_any = [&](const auto & list) { return std::any_of(std::begin(list), std::end(list), strip); };
        while (strip_any(closers)) {
        }
        out[w] = s.empty() ? (w > 0 && out[w - 1]) : strip_any(marks);
    }
    return out;
}

} // namespace word_align
