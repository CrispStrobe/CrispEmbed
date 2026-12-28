#pragma once

// Deterministic top-to-bottom, left-to-right reading order for recognised
// regions (ocr_orchestrator assemble(), default since 2026-11-02).
//
// The previous comparator ("same row when |top_a - top_b| <= 0.65 * min h,
// then by x") is not transitive, which makes std::stable_sort's result
// implementation-defined; libc++ and libstdc++ produced different page text
// from identical regions. This version only ever sorts with strict weak
// orderings: regions are sorted by vertical centre (then x, then index), split
// greedily into rows -- a region joins the current row when its centre is
// within half the smaller height of the row's first region -- and each row is
// sorted by x (then index). Same input, same output, on every standard library.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace ocr_reading_order {

template <class Region> std::vector<int> rows(const std::vector<Region> & regions) {
    const int n = (int)regions.size();
    std::vector<int> order((size_t)n);
    std::iota(order.begin(), order.end(), 0);
    auto cy = [&](int i) { return regions[(size_t)i].box.y + 0.5f * regions[(size_t)i].box.h; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const float ya = cy(a), yb = cy(b);
        if (ya != yb) return ya < yb;
        if (regions[(size_t)a].box.x != regions[(size_t)b].box.x)
            return regions[(size_t)a].box.x < regions[(size_t)b].box.x;
        return a < b;
    });
    std::vector<int> out;
    out.reserve((size_t)n);
    size_t row_start = 0;
    auto flush = [&](size_t end) {
        std::sort(order.begin() + (long)row_start, order.begin() + (long)end, [&](int a, int b) {
            if (regions[(size_t)a].box.x != regions[(size_t)b].box.x)
                return regions[(size_t)a].box.x < regions[(size_t)b].box.x;
            return a < b;
        });
        out.insert(out.end(), order.begin() + (long)row_start, order.begin() + (long)end);
        row_start = end;
    };
    for (size_t k = 1; k < order.size(); ++k) {
        const int anchor = order[row_start];
        const int cur = order[k];
        const float tol = std::max(4.0f, 0.5f * std::min(regions[(size_t)anchor].box.h, regions[(size_t)cur].box.h));
        if (cy(cur) - cy(anchor) > tol) flush(k);
    }
    if (row_start < order.size()) flush(order.size());
    return out;
}

// Reading order of Kraken 7.3 (polygonal_reading_order, Apache-2.0): blocks that
// overlap sideways go from top to bottom, and side-by-side blocks follow the text
// direction unless another block lies across them.
struct extent {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    bool operator==(const extent & o) const { return x0 == o.x0 && y0 == o.y0 && x1 == o.x1 && y1 == o.y1; }
};

inline std::vector<size_t> order_extents(const std::vector<extent> & b, bool rtl) {
    const size_t n = b.size();
    auto separated = [&](const extent & u, const extent & v) {
        for (const auto & w : b) {
            if (w == u || w == v) continue;
            if (w.y1 < std::min(u.y0, v.y0) || w.y0 > std::max(u.y1, v.y1)) continue;
            if (w.x0 < std::min(u.x1, v.x1) && w.x1 > std::max(u.x0, v.x0)) return true;
        }
        return false;
    };
    auto before = [&](size_t i, size_t j) {
        const extent &u = b[i], &v = b[j];
        if (u.x0 < v.x1 && u.x1 > v.x0) return u.y0 < v.y0;
        const bool first = rtl ? v.x1 <= u.x0 : u.x1 <= v.x0;
        return i != j && first && !separated(u, v);
    };
    // Depth-first topological sort with an explicit stack of (node, next predecessor).
    std::vector<uint8_t> seen(n, 0);
    std::vector<size_t> out;
    out.reserve(n);
    std::vector<std::pair<size_t, size_t>> stack;
    for (size_t k = 0; k < n; ++k) {
        if (seen[k]) continue;
        seen[k] = 1;
        stack.push_back({ k, 0 });
        while (!stack.empty()) {
            const size_t node = stack.back().first;
            size_t i = stack.back().second;
            while (i < n && (seen[i] || !before(i, node))) ++i;
            stack.back().second = i + 1;
            if (i < n) {
                seen[i] = 1;
                stack.push_back({ i, 0 });
            } else {
                out.push_back(node);
                stack.pop_back();
            }
        }
    }
    return out;
}

// Reading order for the text lines of a page with columns, side notes and initials.
class line_cutter {
public:
    explicit line_cutter(std::vector<extent> boxes) : box_(std::move(boxes)), middle_(box_.size()), tall_(box_.size()) {
        std::vector<float> h;
        for (const extent & e : box_) h.push_back(e.y1 - e.y0);
        std::sort(h.begin(), h.end());
        const float usual = h.empty() ? 0.0f : h[h.size() / 2];
        for (size_t i = 0; i < box_.size(); ++i) {
            const extent & e = box_[i];
            // A large initial belongs to the first of the lines beside it.
            tall_[i] = e.x1 - e.x0 < 2 * (e.y1 - e.y0) ? std::min(e.y1 - e.y0, usual) : e.y1 - e.y0;
            middle_[i] = e.y0 + tall_[i] / 2;
        }
    }

    std::vector<int> order() {
        std::vector<int> all(box_.size());
        std::iota(all.begin(), all.end(), 0);
        cut(std::move(all), 0);
        return out_;
    }

private:
    // Splits at the vertical line that crosses the fewest text lines. The crossed ones,
    // such as headings, cut the page into bands: left, right, heading, left, right.
    void cut(std::vector<int> idx, int depth) {
        std::vector<int> left, right, crossed;
        if (idx.size() > 1 && depth < 64 && split(idx, left, right, crossed)) {
            size_t l = 0, r = 0;
            for (size_t k = 0; k <= crossed.size(); ++k) {
                const auto band = [&](const std::vector<int> & side, size_t & from) {
                    const size_t start = from;
                    while (from < side.size() && (k == crossed.size() || centre(side[from]) < centre(crossed[k])))
                        ++from;
                    return std::vector<int>(side.begin() + (long)start, side.begin() + (long)from);
                };
                cut(band(left, l), depth + 1);
                cut(band(right, r), depth + 1);
                if (k < crossed.size()) out_.push_back(crossed[k]);
            }
            return;
        }
        sort_by(idx, middle_);
        for (size_t from = 0, k = 1; from < idx.size(); ++k) {
            const auto y = [&](size_t i) { return middle_[(size_t)idx[i]]; };
            if (k < idx.size() && y(k) - y(from) <= 0.5f * std::min(tall_[(size_t)idx[k]], tall_[(size_t)idx[from]]))
                continue; // same row
            std::sort(idx.begin() + (long)from, idx.begin() + (long)k, [&](int a, int b) {
                const float xa = box_[(size_t)a].x0, xb = box_[(size_t)b].x0;
                return xa != xb ? xa < xb : a < b;
            });
            out_.insert(out_.end(), idx.begin() + (long)from, idx.begin() + (long)k);
            from = k;
        }
    }

    bool split(const std::vector<int> & idx, std::vector<int> & left, std::vector<int> & right,
               std::vector<int> & crossed) const {
        std::vector<float> starts, ends;
        for (int i : idx) {
            starts.push_back(box_[(size_t)i].x0);
            ends.push_back(box_[(size_t)i].x1);
        }
        std::sort(starts.begin(), starts.end());
        std::sort(ends.begin(), ends.end());
        float best = 0.0f, at = 0.0f;
        size_t best_side = 0;
        for (size_t k = 0; k < ends.size(); ++k) {
            if (k + 1 < ends.size() && ends[k + 1] == ends[k]) continue;
            const size_t l = k + 1;
            const size_t r = (size_t)(starts.end() - std::lower_bound(starts.begin(), starts.end(), ends[k]));
            const size_t side = std::min(l, r);
            if (side == 0 || l + r > idx.size()) continue;
            const float cost = (float)(idx.size() - l - r) / (float)side;
            if (cost > 0.25f || (best_side && (cost > best || (cost == best && side <= best_side)))) continue;
            best = cost;
            best_side = side;
            at = ends[k];
        }
        if (!best_side) return false;
        for (int i : idx) (box_[(size_t)i].x1 <= at ? left : box_[(size_t)i].x0 >= at ? right : crossed).push_back(i);
        std::vector<float> c(box_.size());
        for (int i : idx) c[(size_t)i] = centre(i);
        sort_by(left, c);
        sort_by(right, c);
        sort_by(crossed, c);
        return true;
    }

    float centre(int i) const { return (box_[(size_t)i].y0 + box_[(size_t)i].y1) / 2; }

    void sort_by(std::vector<int> & idx, const std::vector<float> & y) const {
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            const float ya = y[(size_t)a], yb = y[(size_t)b], xa = box_[(size_t)a].x0, xb = box_[(size_t)b].x0;
            return ya != yb ? ya < yb : xa != xb ? xa < xb : a < b;
        });
    }

    std::vector<extent> box_;
    std::vector<float> middle_, tall_;
    std::vector<int> out_;
};

template <class Region> std::vector<int> columns(const std::vector<Region> & regions) {
    std::vector<extent> box;
    for (const auto & r : regions) box.push_back({ r.box.x, r.box.y, r.box.x + r.box.w, r.box.y + r.box.h });
    return line_cutter(std::move(box)).order();
}

struct line_region {
    extent box;
    std::vector<int> lines;
};

// Joins consecutive lines of a reading order that lie below each other in one column.
inline std::vector<line_region> line_regions(const std::vector<int> & order, const std::vector<extent> & boxes) {
    std::vector<line_region> regions;
    for (int i : order) {
        const extent & b = boxes[(size_t)i];
        const float h = b.y1 - b.y0;
        extent * r = regions.empty() ? nullptr : &regions.back().box;
        // Below the last line, no more than two line heights away, and in its column.
        if (!r || b.y0 + h / 2 <= r->y1 - h / 2 || b.y0 - r->y1 >= 2 * h || b.x0 >= r->x1 || b.x1 <= r->x0) {
            regions.push_back({ b, { i } });
            continue;
        }
        *r = { std::min(r->x0, b.x0), std::min(r->y0, b.y0), std::max(r->x1, b.x1), std::max(r->y1, b.y1) };
        regions.back().lines.push_back(i);
    }
    return regions;
}

} // namespace ocr_reading_order
