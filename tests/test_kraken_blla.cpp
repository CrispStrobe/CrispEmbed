#include "core/clean_exit.h"
#include "crispembed.h"
#include "kraken_blla.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" unsigned char * stbi_load(const char *, int *, int *, int *, int);
extern "C" void stbi_image_free(void *);

// Model-free unit tests for baseline/region vectorization, separator splitting,
// and two-column + marginalia reading order.
static int run_unit_tests() {
    kraken_blla_context * ctx = kraken_blla_init(nullptr, 1);
    if (!ctx) {
        fprintf(stderr, "FAIL: kraken_blla_init(nullptr) returned null\n");
        return 1;
    }

    // Synthetic 4-channel heatmap [4, 200, 150] representing a 600x800 medieval folio:
    // - Left column (x in 15..60): 3 baselines at y = 40, 60, 80
    // - Right column (x in 70..115): 3 baselines at y = 40, 60, 80
    //   Wait: intentionally bridge y=60 horizontally with a start/end separator at x=64..66
    //   to verify separator splitting keeps the two columns separate!
    // - Right margin gloss (x in 125..142): 1 short baseline at y = 50
    const int C = 4, H = 200, W = 150;
    const size_t plane = (size_t)H * W;
    std::vector<float> hm((size_t)C * plane, 0.01f);

    auto paint_rect = [&](int ch, int x0, int y0, int x1, int y1, float v) {
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) hm[(size_t)ch * plane + (size_t)y * W + x] = v;
    };

    // Regions (channel 3): left col, right col, marginalia
    paint_rect(3, 12, 25, 62, 100, 0.92f);
    paint_rect(3, 68, 25, 118, 100, 0.90f);
    paint_rect(3, 122, 38, 145, 68, 0.85f);

    // Baselines (channel 2)
    for (int y : { 40, 60, 80 }) {
        paint_rect(2, 15, y - 1, 60, y + 1, 0.88f);
        paint_rect(2, 70, y - 1, 115, y + 1, 0.86f);
    }
    // Bridge y=60 across the gutter, then place a start separator (ch 0) & end separator (ch 1)
    paint_rect(2, 60, 59, 70, 61, 0.80f);
    paint_rect(1, 61, 57, 64, 63, 0.95f); // end sep
    paint_rect(0, 66, 57, 69, 63, 0.95f); // start sep

    // Marginalia baseline
    paint_rect(2, 125, 49, 142, 51, 0.82f);

    const char * json = kraken_blla_vectorize_heatmap(ctx, hm.data(), C, H, W, 600, 800, 0.30f, 0.50f);
    if (!json) {
        fprintf(stderr, "FAIL: vectorize_heatmap returned null\n");
        kraken_blla_free(ctx);
        return 1;
    }
    std::string js(json);
    const std::string ltr = js;

    // Verify 3 regions (r0, r1, r2) and 7 lines (l0..l6) in column-major reading order:
    // col 0: l0,l1,l2 (r0); col 1: l3,l4,l5 (r1); col 2: l6 (r2 marginalia)
    auto must_contain = [&](const char * needle) -> bool {
        if (js.find(needle) == std::string::npos) {
            fprintf(stderr, "FAIL: missing %s in JSON:\n%s\n", needle, js.c_str());
            return false;
        }
        return true;
    };
    bool ok = true;
    ok = ok && must_contain("\"id\":\"r0\"");
    ok = ok && must_contain("\"id\":\"r1\"");
    ok = ok && must_contain("\"id\":\"r2\"");
    ok = ok && must_contain("\"id\":\"l0\",\"type\":\"default\",\"region_id\":\"r0\",\"column\":0");
    ok = ok && must_contain("\"id\":\"l1\",\"type\":\"default\",\"region_id\":\"r0\",\"column\":0");
    ok = ok && must_contain("\"id\":\"l2\",\"type\":\"default\",\"region_id\":\"r0\",\"column\":0");
    ok = ok && must_contain("\"id\":\"l3\",\"type\":\"default\",\"region_id\":\"r1\",\"column\":1");
    ok = ok && must_contain("\"id\":\"l4\",\"type\":\"default\",\"region_id\":\"r1\",\"column\":1");
    ok = ok && must_contain("\"id\":\"l5\",\"type\":\"default\",\"region_id\":\"r1\",\"column\":1");
    ok = ok && must_contain("\"id\":\"l6\",\"type\":\"default\",\"region_id\":\"r2\",\"column\":2");
    if (js.find("\"id\":\"l7\"") != std::string::npos) {
        fprintf(stderr, "FAIL: unexpected extra line l7 in JSON:\n%s\n", js.c_str());
        ok = false;
    }

    // Right to left: marginalia at the right edge first, then the right column, then the left one.
    kraken_blla_set_right_to_left(ctx, 1);
    js = kraken_blla_vectorize_heatmap(ctx, hm.data(), C, H, W, 600, 800, 0.30f, 0.50f);
    ok = ok && must_contain("\"id\":\"l0\",\"type\":\"default\",\"region_id\":\"r2\",\"column\":0");
    ok = ok && must_contain("\"id\":\"l1\",\"type\":\"default\",\"region_id\":\"r1\",\"column\":1");
    ok = ok && must_contain("\"id\":\"l3\",\"type\":\"default\",\"region_id\":\"r1\",\"column\":1");
    ok = ok && must_contain("\"id\":\"l4\",\"type\":\"default\",\"region_id\":\"r0\",\"column\":2");
    ok = ok && must_contain("\"id\":\"l6\",\"type\":\"default\",\"region_id\":\"r0\",\"column\":2");
    kraken_blla_set_right_to_left(ctx, 0);
    ok = ok &&
         std::strcmp(kraken_blla_vectorize_heatmap(ctx, hm.data(), C, H, W, 600, 800, 0.30f, 0.50f), ltr.c_str()) == 0;

    // Blank heatmap must return 0 regions and 0 lines cleanly
    std::vector<float> blank((size_t)C * plane, 0.01f);
    const char * blank_js = kraken_blla_vectorize_heatmap(ctx, blank.data(), C, H, W, 600, 800, 0.30f, 0.50f);
    if (!blank_js || std::strstr(blank_js, "\"regions\":[],\"lines\":[]") == nullptr) {
        fprintf(stderr, "FAIL: blank heatmap did not return empty regions/lines: %s\n", blank_js ? blank_js : "<null>");
        ok = false;
    }

    kraken_blla_free(ctx);
    if (ok) printf("PASS kraken-blla unit tests (3 regions, 7 reading-ordered lines, separator split, blank page)\n");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 1 || (argc == 2 && std::strcmp(argv[1], "--unit") == 0)) {
        core_util::clean_exit(run_unit_tests());
    }
    if (argc < 3) {
        fprintf(stderr,
                "Usage:\n  %s --unit\n  %s <blla.gguf> <image> [--dump-heatmap <out.bin>] [--threads N] [--rtl]\n",
                argv[0], argv[0]);
        core_util::clean_exit(1);
    }

    const char * model_path = argv[1];
    const char * image_path = argv[2];
    const char * dump_path = nullptr;
    int n_threads = 2;
    bool rtl = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-heatmap") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rtl") == 0) {
            rtl = true;
        }
    }

    int w = 0, h = 0, ch = 0;
    unsigned char * px = stbi_load(image_path, &w, &h, &ch, 3);
    if (!px) {
        fprintf(stderr, "failed to load image: %s\n", image_path);
        core_util::clean_exit(1);
    }

    auto * ctx = crispembed_blla_init(model_path, n_threads);
    if (!ctx) {
        fprintf(stderr, "failed to init BLLA model: %s\n", model_path);
        stbi_image_free(px);
        core_util::clean_exit(1);
    }

    crispembed_blla_set_right_to_left(ctx, rtl ? 1 : 0);
    const auto t0 = std::chrono::steady_clock::now();
    const char * json = crispembed_blla_segment(ctx, px, w, h, 3, 0.30f, 0.50f);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!json) {
        fprintf(stderr, "segment failed: %s\n", crispembed_blla_last_error(ctx));
        crispembed_blla_free(ctx);
        stbi_image_free(px);
        core_util::clean_exit(1);
    }

    int hm_c = 0, hm_h = 0, hm_w = 0;
    const float * hm = crispembed_blla_heatmap(ctx, &hm_c, &hm_h, &hm_w);
    if (dump_path && hm && hm_c > 0 && hm_h > 0 && hm_w > 0) {
        FILE * f = std::fopen(dump_path, "wb");
        if (!f) {
            fprintf(stderr, "failed to open %s for writing\n", dump_path);
            crispembed_blla_free(ctx);
            stbi_image_free(px);
            core_util::clean_exit(1);
        }
        int32_t hdr[3] = { hm_c, hm_h, hm_w };
        std::fwrite(hdr, sizeof(int32_t), 3, f);
        std::fwrite(hm, sizeof(float), (size_t)hm_c * hm_h * hm_w, f);
        std::fclose(f);
    }

    fprintf(stderr, "blla: %dx%d -> heatmap %dx%dx%d in %.1f ms\n", w, h, hm_c, hm_h, hm_w, ms);
    printf("%s\n", json);

    crispembed_blla_free(ctx);
    stbi_image_free(px);
    core_util::clean_exit(0);
}
