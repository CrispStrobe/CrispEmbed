#include "granite_anyres.h"
#include "core/clean_exit.h"
#include <cstdio>
#include <cstring>
#include <fstream>

static int dump_tiles(const char * source, const char * dest, bool torch_resize) {
    std::ifstream input(source, std::ios::binary);
    int32_t w = 0, h = 0;
    input.read(reinterpret_cast<char *>(&w), 4);
    input.read(reinterpret_cast<char *>(&h), 4);
    if (!input || w <= 0 || h <= 0 || int64_t(w) * h > 32000000) return 2;
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    if (!input.read(reinterpret_cast<char *>(rgb.data()), rgb.size())) return 2;
    std::ofstream out(dest, std::ios::binary);
    const auto emit = [&](int, const std::vector<float> & tile) {
        out.write(reinterpret_cast<const char *>(tile.data()), tile.size() * sizeof(float));
        return out.good();
    };
    return granite_anyres::images(granite_anyres::select(h, w), rgb.data(), h, w, 3, emit, torch_resize) ? 0 : 1;
}

static int crispembed_test_main(int argc, char ** argv) {
    if (argc == 4 && (!std::strcmp(argv[1], "--torch") || !std::strcmp(argv[1], "--pillow")))
        return dump_tiles(argv[2], argv[3], !std::strcmp(argv[1], "--torch"));
    if (argc != 1) return 2;
    using namespace granite_anyres;
    // Transformers 4.57.6 select_best_resolution and get_patch_output_size.
    struct Example {
        int h, w, rows, cols, content_h, content_w;
    };
    for (const Example & e : { Example{ 200, 800, 1, 3, 288, 1152 }, Example{ 800, 200, 3, 1, 1152, 288 },
                               Example{ 1, 1, 1, 2, 384, 384 }, Example{ 1024, 1024, 3, 3, 1152, 1152 },
                               Example{ 199, 1233, 1, 4, 248, 1536 }, Example{ 817, 653, 3, 2, 961, 768 },
                               Example{ 2400, 220, 7, 1, 2688, 247 }, Example{ 220, 2400, 1, 7, 247, 2688 } }) {
        const Grid g = select(e.h, e.w);
        if (g.rows != e.rows || g.cols != e.cols || g.height != e.content_h || g.width != e.content_w) {
            std::fprintf(stderr, "grid mismatch %dx%d\n", e.h, e.w);
            return 1;
        }
    }
    const Grid g = select(200, 800);
    if (g.trim_y != 3 || g.trim_x != 0 || g.packed() != 729 + 21 * 82) return 2;
    std::vector<float> f(g.count() * tokens);
    for (size_t i = 0; i < f.size(); ++i) f[i] = float(i);
    const float newline = -1;
    std::vector<float> result;
    if (!pack(g, f, 1, &newline, result) || result.size() != size_t(g.packed())) return 3;
    if (!std::equal(f.begin(), f.begin() + tokens, result.begin())) return 4;
    for (int y = 0; y < 21; ++y) {
        const auto * line = result.data() + tokens + y * 82;
        if (line[81] != newline) return 5;
        for (int x = 0; x < 81; ++x)
            if (line[x] != (1 + x / 27) * 729 + (3 + y) * 27 + x % 27) return 6;
    }
    if (pack(g, f, 1, nullptr, result)) return 7;
    f.pop_back();
    if (pack(g, f, 1, &newline, result)) return 8;
    for (bool torch_resize : { false, true }) {
        for (int channels : { 1, 3, 4 }) {
            std::vector<uint8_t> image(200 * 800 * channels, 255);
            int calls = 0;
            if (!images(
                    g, image.data(), 200, 800, channels,
                    [&](int i, const std::vector<float> & tile_data) {
                        ++calls;
                        for (int c = 0; c < 3; ++c) {
                            const auto * p = tile_data.data() + c * tile * tile;
                            if (p[0] != (i == 0 ? 1 : -1) || p[48 * tile] != 1 || p[335 * tile] != 1 ||
                                p[336 * tile] != (i == 0 ? 1 : -1))
                                return false;
                        }
                        return true;
                    },
                    torch_resize) ||
                calls != 4)
                return 9;
        }
    }
    std::puts("Granite any-resolution grid, pixels, patch ordering and row delimiters passed");
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
