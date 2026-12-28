#include "page_xml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <set>
#include <utility>
#include <vector>

#ifndef CRISPEMBED_VERSION_STR
#define CRISPEMBED_VERSION_STR "unknown"
#endif

namespace page_xml {

namespace {

struct Region {
    float x0, y0, x1, y1;
    std::vector<int> lines;
};

std::string points(const char * element, const std::vector<float> & xy, int width, int height) {
    std::string out;
    std::set<std::pair<int, int>> seen; // a polygon may not visit a point twice
    for (size_t i = 0; i + 1 < xy.size(); i += 2) {
        const int x = std::clamp((int)std::lround(xy[i]), 0, width - 1);
        const int y = std::clamp((int)std::lround(xy[i + 1]), 0, height - 1);
        if (!seen.insert({ x, y }).second) continue;
        out += (out.empty() ? "" : " ") + std::to_string(x) + "," + std::to_string(y);
    }
    return std::string("<") + element + " points=\"" + out + "\"/>\n";
}

// OCR-D compares the text of a region with that of its lines, without outer spaces.
std::string trimmed(const std::string & text) {
    const size_t a = text.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : text.substr(a, text.find_last_not_of(" \t\r\n") - a + 1);
}

std::string coords(const std::vector<float> & outline, int width, int height) {
    return points("Coords", outline, width, height);
}

std::vector<float> box(float x0, float y0, float x1, float y1) {
    return { x0, y0, x1, y0, x1, y1, x0, y1 };
}

// Leaves out the points between a and b that lie within half a pixel of the line a-b.
void simplify(const std::vector<float> & xy, size_t a, size_t b, std::vector<float> & out) {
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
std::vector<float> inside(const std::vector<float> & base, const std::vector<float> & outline) {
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

} // namespace

std::string render(const ocr_orchestrator::result & page, const std::string & image_name) {
    if (!page.coordinates_valid_for_input) return {};
    std::vector<Region> regions;
    for (int i : page.reading_order) {
        const auto & b = page.regions[(size_t)i].box;
        const float x1 = b.x + b.w, y1 = b.y + b.h;
        Region * r = regions.empty() ? nullptr : &regions.back();
        // Below the last line, no more than two line heights away, and in its column.
        const bool joins = r && b.y + b.h / 2 > r->y1 - b.h / 2 && b.y - r->y1 < 2 * b.h && b.x < r->x1 && x1 > r->x0;
        if (!joins) {
            regions.push_back({ b.x, b.y, x1, y1, { i } });
            continue;
        }
        r->x0 = std::min(r->x0, b.x);
        r->y0 = std::min(r->y0, b.y);
        r->x1 = std::max(r->x1, x1);
        r->y1 = std::max(r->y1, y1);
        r->lines.push_back(i);
    }

    char now[32] = "1970-01-01T00:00:00Z";
    const std::time_t t = std::time(nullptr);
    if (const std::tm * utc = std::gmtime(&t)) std::strftime(now, sizeof(now), "%Y-%m-%dT%H:%M:%SZ", utc);
    const std::string ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15";
    std::string out =
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<PcGts xmlns=\"" + ns +
        "\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"" + ns + " " + ns +
        "/pagecontent.xsd\">\n  <Metadata>\n    <Creator>CrispEmbed " CRISPEMBED_VERSION_STR
        "</Creator>\n    <Created>" +
        now + "</Created>\n    <LastChange>" + now + "</LastChange>\n  </Metadata>\n  <Page imageFilename=\"" +
        escape(image_name.c_str()) + "\" imageWidth=\"" + std::to_string(page.input_width) + "\" imageHeight=\"" +
        std::to_string(page.input_height) + "\">\n";
    if (!regions.empty()) {
        out += "    <ReadingOrder>\n      <OrderedGroup id=\"order\">\n";
        for (size_t r = 0; r < regions.size(); ++r)
            out += "        <RegionRefIndexed index=\"" + std::to_string(r) + "\" regionRef=\"r" + std::to_string(r) +
                   "\"/>\n";
        out += "      </OrderedGroup>\n    </ReadingOrder>\n";
    }
    for (size_t r = 0; r < regions.size(); ++r) {
        const Region & g = regions[r];
        const std::string id = "r" + std::to_string(r);
        out += "    <TextRegion id=\"" + id + "\">\n      " +
               coords(box(g.x0, g.y0, g.x1, g.y1), page.input_width, page.input_height);
        std::string text;
        for (size_t k = 0; k < g.lines.size(); ++k) {
            const auto & l = page.regions[(size_t)g.lines[k]];
            const std::string content = escape(trimmed(l.text).c_str());
            char conf[32] = "";
            if (l.confidence >= 0 && l.confidence <= 1) {
                // In thousandths, so that the locale's decimal comma cannot appear.
                const int m = (int)std::lround(l.confidence * 1000);
                std::snprintf(conf, sizeof(conf), " conf=\"%d.%03d\"", m / 1000, m % 1000);
            }
            const std::vector<float> stand = inside(l.baseline, l.polygon);
            const std::string baseline =
                stand.size() >= 4 ? "        " + points("Baseline", stand, page.input_width, page.input_height) : "";
            out +=
                "      <TextLine id=\"" + id + "_l" + std::to_string(k) + "\">\n        " +
                coords(l.polygon.size() >= 6 ? l.polygon : box(l.box.x, l.box.y, l.box.x + l.box.w, l.box.y + l.box.h),
                       page.input_width, page.input_height) +
                baseline + "        <TextEquiv" + conf + "><Unicode>" + content +
                "</Unicode></TextEquiv>\n      </TextLine>\n";
            text += (k ? "\n" : "") + content;
        }
        out += "      <TextEquiv><Unicode>" + text + "</Unicode></TextEquiv>\n    </TextRegion>\n";
    }
    return out + "  </Page>\n</PcGts>\n";
}

} // namespace page_xml
