#include "nlp/arborescence.h"
#include <iostream>
#include <random>

using namespace crisparabic;
using Heads = std::vector<size_t>;

static double score(const Heads & heads, const std::vector<float> & arcs, size_t root) {
    const size_t n = heads.size();
    double total = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t j = i;
        for (size_t k = 0; j != root && k < n; ++k) j = heads.at(j);
        if (j != root || heads.at(root) != root) return -INFINITY;
        if (i != root) total += arcs.at(i*n + heads.at(i));
    }
    return total;
}

static double oracle(Heads & h, const std::vector<float> & arcs, size_t root, size_t i) {
    if (i == h.size()) return score(h, arcs, root);
    double best = -INFINITY;
    for (size_t j = 0; j < h.size(); ++j) {
        if ((i == root) != (j == i)) continue;
        h[i] = j;
        best = std::max(best, oracle(h, arcs, root, i+1));
    }
    return best;
}

int main() {
    std::mt19937 gen(7024);
    for (size_t n = 1; n <= 6; ++n) {
        for (size_t r = 0; r < n; ++r) {
            for (int k = 0; k < 40; ++k) {
                std::vector<float> a(n*n);
                for (float & v : a) v = int(gen() % (k ? 13 : 1)) - 6;
                Heads h(n);
                const auto tree = maximum_tree(a, n, r);
                if (score(tree, a, r) != oracle(h, a, r, 0) || maximum_tree(a, n, r) != tree)
                    throw std::runtime_error("dependency optimum or tie-breaking failed");
            }
        }
    }
    std::vector<float> deep(512*512);
    for (size_t i = 1; i < 512; ++i) {
        deep[i*512 + i-1] = float(i);
        if (i < 511) deep[i*512 + i+1] = float(i+1);
    }
    if (!std::isfinite(score(maximum_tree(deep,512,0), deep,0))) return 1;
    for (auto bad : {std::vector<float>{}, std::vector<float>{NAN}}) {
        try { maximum_tree(bad, 1, 0); return 1; }
        catch (const std::invalid_argument &) {}
    }
    std::cout << "840 exhaustive comparisons and 512-token stress check passed\n";
}
