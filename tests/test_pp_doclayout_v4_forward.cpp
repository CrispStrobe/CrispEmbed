// Development probe for tools/pp_doclayout_v4_forward.py. All file I/O and
// reference comparisons stay outside the deployed engine.
// SPDX-License-Identifier: Apache-2.0
#include "../src/core/clean_exit.h"
#include "../src/pp_doclayout_v4.h"
#include "pp_doclayout_v4_preprocess.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static int crispembed_test_main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--preprocess") {
            if (!test_preprocess()) throw std::runtime_error("Torch RGB8 preprocessing mismatch");
            std::cout << "PP-DocLayoutV4 preprocessing passed\n";
            return 0;
        }
        if (argc != 7) throw std::invalid_argument("expected model.gguf page.rgb width height threshold trace.bin");
        const int width = std::stoi(argv[3]);
        const int height = std::stoi(argv[4]);
        const float threshold = std::stof(argv[5]);
        if (width <= 0 || height <= 0 || int64_t(width) * height > 64000000 || !std::isfinite(threshold) ||
            threshold < 0 || threshold > 1)
            throw std::invalid_argument("invalid page dimensions or threshold");

        std::vector<uint8_t> rgb(size_t(width) * height * 3);
        std::ifstream input(argv[2], std::ios::binary);
        if (!input.read(reinterpret_cast<char *>(rgb.data()), std::streamsize(rgb.size())) || input.peek() != EOF)
            throw std::runtime_error("expected exactly width * height * 3 bytes");
        pp_doclayout_v4::Model model(argv[1]);
        std::ofstream out(argv[6], std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        // Shape headers followed by native float32 payloads. The reader runs
        // on the same host and validates each shape before comparing.
        auto write = [&](const std::string & name, const float * data, int rows, int channels) {
            out << name << ' ' << rows << ' ' << channels << '\n';
            if (rows > 0)
                out.write(reinterpret_cast<const char *>(data), std::streamsize(rows) * channels * sizeof(float));
        };
        const auto page = model.forward(rgb.data(), width, height, write);
        const auto parsed = pp_doclayout_v4::postprocess(page, width, height, threshold);
        if (page.queries != pp_doclayout_v4::max_queries || !parsed.warp_params)
            throw std::runtime_error("missing queries or deformation output");
        write("final_logits", page.logits.data(), page.queries, pp_doclayout_v4::num_classes);
        write("final_boxes", page.pred_boxes.data(), page.queries, 10);
        write("final_relative", page.relative_logits.data(), page.queries, page.queries);
        write("final_successor", page.successor_logits.data(), page.queries, page.queries);
        write("warp", parsed.warp_params->data(), 1, 5);
        std::vector<float> regions;
        for (const auto & region : parsed.regions) {
            regions.insert(regions.end(), { float(region.label), float(region.rank), region.score });
            regions.insert(regions.end(), region.quad.begin(), region.quad.end());
            regions.insert(regions.end(), region.box.begin(), region.box.end());
        }
        write("regions", regions.data(), int(parsed.regions.size()), 15);
        out.close();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "PP-DocLayoutV4 probe failed: " << e.what() << '\n';
        return 1;
    }
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
