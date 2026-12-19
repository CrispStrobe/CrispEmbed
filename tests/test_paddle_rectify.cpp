// SPDX-License-Identifier: Apache-2.0
// Weight-free rectification controls and RGB probe for paddle_rectify_reference.py.
#include "../src/core/clean_exit.h"
#include "../src/paddle_rectify.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace paddle_document;
using Warp = std::array<float, 5>;

void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

void controls() {
    const auto plan = [](const Warp & warp) { return plan_correction(12, 8, warp); };
    const auto low = plan({ 93, 0.88f, 4, .2f, .1f });
    require(!low.homography && low.rot90_k == 0, "confidence gate");
    const auto flat = plan({ 1.9f, .99f, -1.9f, 0, 0 });
    require(!flat.homography && flat.rot90_k == 0, "fine correction gate");
    require(plan({ 2, 1, 0, 0, 0 }).homography.has_value(), "inclusive roll threshold");
    require(plan({ 0, 1, -2, 0, 0 }).homography.has_value(), "inclusive shear threshold");
    require(plan({ 0, 1, 0, 0, .1f }).homography.has_value(), "keystone gate");
    const auto mixed = plan({ -95, 1, 3, .1f, 0 });
    require(mixed.homography && mixed.rot90_k == 0, "quarter turn included in full correction");
    const auto turn = plan({ 90, 1, 0, 0, 0 });
    require(!turn.homography && turn.rot90_k == 3, "quarter-turn direction");
    std::array<uint8_t, 12 * 8 * 3> rgb{};
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t(i);
    const std::array<float, 8> quad{ 2, 1, 9, 1, 9, 6, 2, 6 };
    require(rectify(nullptr, 12, 8, quad, turn).rgb.empty(), "missing source");
    require(rectify(rgb.data(), 12, 8, {}, turn).rgb.empty(), "degenerate shape");
    auto invalid = quad;
    invalid[3] = std::numeric_limits<float>::quiet_NaN();
    require(rectify(rgb.data(), 12, 8, invalid, mixed).rgb.empty(), "non-finite point");
    require(rectify(rgb.data(), 12, 8, quad, { matrix3{}, 0 }).rgb.empty(), "singular transform");
    const auto crop = rectify(rgb.data(), 12, 8, quad, turn);
    require(crop.width == 5 && crop.height == 7 && crop.rgb.size() == 105 && crop.crop_matrix,
            "quarter-turn dimensions and map");
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x)
            for (int c = 0; c < 3; ++c)
                require(crop.rgb[3 * (x * 5 + (4 - y)) + c] == rgb[3 * ((1 + y) * 12 + 2 + x) + c],
                        "quarter turn must be an exact pixel permutation");
}

template <class T> void matrix(const T & m) {
    if (m)
        for (double v : *m) std::cout << ' ' << v;
    std::cout << '\n';
}

void probe(const char * source, const char * destination) {
    int w, h;
    if (!(std::cin >> w >> h) || w < 2 || h < 2 || int64_t(w) * h > 64000000)
        throw std::invalid_argument("invalid source dimensions");
    Warp warp{};
    std::array<float, 8> quad{};
    for (auto & v : warp) std::cin >> v;
    for (auto & v : quad) std::cin >> v;
    if (!std::cin) throw std::invalid_argument("expected five warp values and four corner pairs");
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    std::ifstream in(source, std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(rgb.data()), std::streamsize(rgb.size())) || in.peek() != EOF)
        throw std::invalid_argument("RGB8 size mismatch");
    const auto plan = plan_correction(w, h, warp);
    const auto crop = rectify(rgb.data(), w, h, quad, plan);
    require(crop.width > 0 && crop.height > 0 && crop.rgb.size() == size_t(crop.width) * crop.height * 3,
            "invalid crop");
    std::ofstream out(destination, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char *>(crop.rgb.data()), std::streamsize(crop.rgb.size()));
    out.close();
    std::cout << std::setprecision(17) << plan.rot90_k << ' ' << crop.width << ' ' << crop.height << '\n';
    matrix(plan.homography);
    matrix(crop.crop_matrix);
    for (double v : crop.crop_quad) std::cout << ' ' << v;
    std::cout << '\n';
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            controls();
            std::cout << "Paddle correction controls passed\n";
        } else if (argc == 4 && std::string(argv[1]) == "--probe") {
            probe(argv[2], argv[3]);
        } else {
            throw std::invalid_argument("expected no arguments or --probe input.rgb crop.rgb");
        }
        core_util::clean_exit(0);
    } catch (const std::exception & e) {
        std::cerr << "Paddle correction test: " << e.what() << '\n';
        core_util::clean_exit(1);
    }
}
