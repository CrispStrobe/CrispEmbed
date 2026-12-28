// Fits the baseline of a text line into its outline.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace line_baseline {

// Leaves out the points between a and b that lie within half a pixel of the line a-b.
inline void simplify(const std::vector<float> & xy, size_t a, size_t b, std::vector<float> & out) {
    const float dx = xy[2 * b] - xy[2 * a], dy = xy[2 * b + 1] - xy[2 * a + 1];
    size_t far = a;
    float most = 0.5f * std::hypot(dx, dy);
    for (size_t i = a + 1; i < b; ++i) {
        const float d = std::fabs((xy[2 * i] - xy[2 * a]) * dy - (xy[2 * i + 1] - xy[2 * a + 1]) * dx);
        if (d > most) most = d, far = i;
    }
    if (far != a) {
        simplify(xy, a, far, out);
        simplify(xy, far, b, out);
    } else {
        out.insert(out.end(), { xy[2 * b], xy[2 * b + 1] });
    }
}

// OCR-D rejects a baseline that leaves the outline of its line, for example at round ends
// or between two words. Finds the longest way through the outline from left to right, the
// one nearest to the baseline if there are several, and cuts ends off that lie well beside it.
inline std::vector<float> inside(const std::vector<float> & base, const std::vector<float> & outline) {
    const size_t n = outline.size() / 2;
    if (base.size() != 4 || n < 3 || base[2] <= base[0]) return base;
    struct Part { // of one pixel column that lies inside the outline
        float x, top, bottom, y, off;
        int before, steps;
        double cost;
    };
    std::vector<Part> parts;
    std::vector<float> cross;
    size_t from = 0, best = 0; // from: where the previous column begins
    for (float x = std::floor(base[0]) + 0.5f; x < base[2]; x += 1.0f) {
        cross.clear();
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const float ax = outline[2 * j], ay = outline[2 * j + 1], bx = outline[2 * i], by = outline[2 * i + 1];
            if ((ax <= x) != (bx <= x)) cross.push_back(ay + (x - ax) * (by - ay) / (bx - ax));
        }
        std::sort(cross.begin(), cross.end());
        const float want = base[1] + (x - base[0]) * (base[3] - base[1]) / (base[2] - base[0]);
        const size_t column = parts.size();
        for (size_t k = 0; k + 1 < cross.size(); k += 2) {
            const float y = std::clamp(want, cross[k], cross[k + 1]);
            Part p = { x, cross[k], cross[k + 1], y, std::fabs(y - want), -1, 1, 0 };
            for (size_t q = from; q < column; ++q) {
                const Part & l = parts[q];
                if (l.bottom < p.top || l.top > p.bottom) continue;
                if (l.steps + 1 > p.steps || (l.steps + 1 == p.steps && l.cost < p.cost))
                    p.before = (int)q, p.steps = l.steps + 1, p.cost = l.cost;
            }
            p.cost += p.off;
            if (parts.empty() || p.steps > parts[best].steps ||
                (p.steps == parts[best].steps && p.cost < parts[best].cost))
                best = parts.size();
            parts.push_back(p);
        }
        from = column;
    }
    if (parts.empty()) return {};
    std::vector<const Part *> way;
    for (int k = (int)best; k >= 0; k = parts[(size_t)k].before) way.push_back(&parts[(size_t)k]);
    std::reverse(way.begin(), way.end());
    // Beside the outline by more than a fifth of its height is off the line, as at round ends.
    std::vector<float> heights;
    for (const Part * p : way) heights.push_back(p->bottom - p->top);
    std::nth_element(heights.begin(), heights.begin() + (long)(heights.size() / 2), heights.end());
    const float beside = 0.2f * heights[heights.size() / 2];
    size_t a = 0, b = way.size();
    while (a < b && way[a]->off > beside) ++a;
    while (b > a && way[b - 1]->off > beside) --b;
    if (b - a < 5) return {}; // Kraken ignores baselines under five pixels
    std::vector<float> path;
    for (size_t k = a; k < b; ++k) path.insert(path.end(), { way[k]->x, way[k]->y });
    std::vector<float> out = { path[0], path[1] };
    simplify(path, 0, path.size() / 2 - 1, out);
    return out;
}

} // namespace line_baseline
