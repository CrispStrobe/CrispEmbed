// The JSON of eynollah_seg_lines().
#pragma once

#include "eynollah_seg.h"
#include "ocr_reading_order.h"

#include <locale>
#include <sstream>
#include <string>
#include <vector>

inline std::string eynollah_seg_json(const eynollah_seg_line * lines,
                                     const std::vector<ocr_reading_order::line_region> & regions, int w, int h) {
    std::ostringstream out;
    out.imbue(std::locale::classic()); // a decimal comma would break the JSON
    out.precision(9);                  // the recogniser cuts off fractions, so a rounded outline reads differently
    const auto box = [&](float x0, float y0, float x1, float y1) {
        out << "\"bbox\":[" << x0 << "," << y0 << "," << x1 << "," << y1 << "]";
    };
    out << "{\"width\":" << w << ",\"height\":" << h << ",\"regions\":[";
    for (size_t r = 0; r < regions.size(); ++r) {
        const auto & b = regions[r].box;
        out << (r ? "," : "") << "{\"id\":\"r" << r << "\",\"type\":\"text\",\"score\":1,";
        box(b.x0, b.y0, b.x1, b.y1);
        out << ",\"polygon\":[[" << b.x0 << "," << b.y0 << "],[" << b.x1 << "," << b.y0 << "],[" << b.x1 << "," << b.y1
            << "],[" << b.x0 << "," << b.y1 << "]]}";
    }
    out << "],\"lines\":[";
    size_t id = 0;
    for (size_t r = 0; r < regions.size(); ++r)
        for (int i : regions[r].lines) {
            const eynollah_seg_line & l = lines[i];
            out << (id ? "," : "") << "{\"id\":\"l" << id << "\",\"type\":\"default\",\"region_id\":\"r" << r
                << "\",\"score\":" << l.score << ",";
            ++id;
            box(l.x0, l.y0, l.x1, l.y1);
            out << ",\"baseline\":[],\"boundary\":[";
            for (int k = 0; k < l.n_points; ++k)
                out << (k ? "," : "") << "[" << l.boundary[2 * k] << "," << l.boundary[2 * k + 1] << "]";
            out << "]}";
        }
    out << "]}";
    return out.str();
}
