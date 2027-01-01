// Self-checks without arguments. With arguments, a filter for the comparison
// with Kraken in test_kraken_line_image.py:
//   test-kraken-line-image page.raw W H C lines.txt out.bin
// lines.txt holds "nb nq x y x y ..." per line. out.bin holds int32 w, h and
// the pixels of every line in the same order.
#include "core/clean_exit.h"
#include "kraken_line_image.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

using kraken_line_image::point;

static int failures = 0;
static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static int self_checks() {
    const int w = 80, h = 40;
    std::vector<uint8_t> page((size_t)w * h, 200);
    page[(size_t)20 * w + 40] = 90;
    const std::vector<point> box = { { 10, 10 }, { 69, 10 }, { 69, 29 }, { 10, 29 } };
    int ow = 0, oh = 0;

    auto level = kraken_line_image::extract(page.data(), w, h, 1, { { 10, 25 }, { 69, 25 } }, box, &ow, &oh);
    check(ow == 60 && oh == 20, "a level line keeps the size of its outline");
    check(level.size() == 1200 && level[(size_t)10 * 60 + 30] == 90, "a level line keeps its pixels");

    // A triangle leaves the opposite corner black.
    auto tri = kraken_line_image::extract(page.data(), w, h, 1, { { 10, 25 }, { 69, 25 } },
                                          { { 10, 10 }, { 69, 10 }, { 10, 29 } }, &ow, &oh);
    check(!tri.empty() && tri.front() == 200 && tri.back() == 0, "pixels outside the outline are black");

    // Three points take the straightening path and must agree on a level line.
    auto bent = kraken_line_image::extract(page.data(), w, h, 1, { { 10, 25 }, { 40, 25 }, { 69, 25 } }, box, &ow, &oh);
    check(!bent.empty() && ow > 50 && ow <= 60 && oh > 15 && oh <= 20, "straightening keeps the size of a level line");

    auto none = [&](std::vector<point> b, std::vector<point> q, int channels) {
        ow = oh = 7;
        return kraken_line_image::extract(page.data(), w, h, channels, b, q, &ow, &oh).empty() && ow == 0 && oh == 0;
    };
    check(none({ { 10, 25 }, { 12, 25 } }, box, 1), "short baselines are refused");
    check(none({ { 10, 25 }, { 10, 25 }, { 10, 25 } }, box, 1), "a baseline of one repeated point is refused");
    check(none({ { 10, 25 }, { 60, 25 } }, { { 1, 1 }, { 2, 2 } }, 1), "two outline points are refused");
    check(none({ { 10, 25 }, { 60, 25 } }, box, 2), "two channels are refused");

    // Far outside the page: clamped, never read out of bounds.
    auto far = kraken_line_image::extract(page.data(), w, h, 1, { { -900, 20 }, { 30, 24 }, { 9000, 20 } },
                                          { { -900, -900 }, { 9000, -900 }, { 9000, 9000 }, { -900, 9000 } }, &ow, &oh);
    // 84 px: the bent baseline is a little longer than the page is wide.
    check(!far.empty() && ow == 84 && oh == 42, "coordinates outside the page are moved to its edge");
    if (!failures) printf("PASS kraken line image self-checks\n");
    return failures ? 1 : 0;
}

static int crispembed_test_main(int argc, char ** argv) {
    if (argc == 1) return self_checks();
    if (argc != 7) {
        fprintf(stderr, "usage: %s [page.raw W H C lines.txt out.bin]\n", argv[0]);
        return 2;
    }
    std::ifstream page_file(argv[1], std::ios::binary);
    const std::vector<uint8_t> page((std::istreambuf_iterator<char>(page_file)), std::istreambuf_iterator<char>());
    const int w = std::atoi(argv[2]), h = std::atoi(argv[3]), c = std::atoi(argv[4]);
    if (w <= 0 || h <= 0 || c <= 0 || page.size() != (size_t)w * h * c) {
        fprintf(stderr, "page size mismatch\n");
        return 2;
    }
    std::ifstream lines(argv[5]);
    std::ofstream out(argv[6], std::ios::binary);
    size_t nb = 0, nq = 0;
    int count = 0;
    double ms = 0.0;
    while (lines >> nb >> nq) {
        std::vector<point> b(nb), q(nq);
        for (auto & p : b) lines >> p.x >> p.y;
        for (auto & p : q) lines >> p.x >> p.y;
        int32_t size[2] = { 0, 0 };
        const auto t0 = std::chrono::steady_clock::now();
        const auto px = kraken_line_image::extract(page.data(), w, h, c, b, q, &size[0], &size[1]);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.write((const char *)size, sizeof(size));
        out.write((const char *)px.data(), (std::streamsize)px.size());
        ++count;
    }
    printf("%d lines in %.1f ms\n", count, ms);
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
