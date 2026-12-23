// DET-01 capture tool. Runs the shipped detector, postprocess and recognizer on
// one input so every stage can be scored against the same labels. Read-only use
// of the library; no new runtime path.
//
//   det01-capture detect DET.gguf IMAGE OUT.f32
//   det01-capture post MAP.f32 H W INV_SCALE PROB BOX UNCLIP MIN_AREA DILATION MAX_CANDIDATES UNDILATED
//   det01-capture read REC.gguf IMAGE < "x0 y0 x1 y1" lines
//   det01-capture pipeline DET.gguf REC.gguf IMAGE NAME:GATE:CAP...
//
// `pipeline` runs ocr_pipeline::run_file once per arm in one context. GATE and CAP are
// the values of CRISPEMBED_OCR_DET_SCORE_UNDILATED and _MAX_UPSCALE, "-" unsets them.
// An arm named `option` passes score_undilated through detect_options instead. Each arm
// also reports the boxes of a separate detector called with the option off and on.
//
// Each mode prints one JSON object per line.
#include "core/clean_exit.h"
#include "ocr_crop.h"
#include "ocr_detect.h"
#ifndef DET01_POST_ONLY
#include "math_ocr.h"
#include "ocr_pipeline.h"
#include <sys/resource.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_box(const ocr_detect::text_box & b) {
    std::printf("{\"x\":%.4f,\"y\":%.4f,\"w\":%.4f,\"h\":%.4f,\"score\":%.6f,\"angle\":%.4f}\n", b.x, b.y, b.w, b.h,
                b.score, b.angle);
}

static int post(char ** a) {
    const int h = std::atoi(a[1]), w = std::atoi(a[2]);
    std::vector<float> map((size_t)h * w);
    FILE * f = std::fopen(a[0], "rb");
    const bool ok = f && std::fread(map.data(), sizeof(float), map.size(), f) == map.size();
    if (f) std::fclose(f);
    if (!ok) return 1;
    const float inv = (float)std::atof(a[3]);
    for (const auto & b : ocr_detect::postprocess_probability_map(
             map.data(), h, w, (float)std::atof(a[4]), (float)std::atof(a[5]), (float)std::atof(a[6]), std::atoi(a[7]),
             inv, inv, std::atoi(a[8]), std::atoi(a[9]), ocr_detect::score_mode::fast, std::atoi(a[10]) != 0))
        print_box(b);
    return 0;
}

#ifndef DET01_POST_ONLY
static int detect(char ** a) {
    ocr_detect::context * ctx = nullptr;
    if (!ocr_detect::load(&ctx, a[0], 4)) return 1;
    const auto boxes = ocr_detect::detect_file(ctx, a[1]);
    int h = 0, w = 0;
    const float * map = ocr_detect::get_prob_map(ctx, &h, &w);
    FILE * f = map ? std::fopen(a[2], "wb") : nullptr;
    const bool ok = f && std::fwrite(map, sizeof(float), (size_t)h * w, f) == (size_t)h * w;
    if (f && std::fclose(f) != 0) return 1;
    if (!ok) return 1;
    std::printf("{\"map\":[%d,%d]}\n", w, h);
    for (const auto & b : boxes) print_box(b);
    ocr_detect::free(ctx);
    return 0;
}

static std::string hex(const std::string & text) {
    std::string out;
    char byte[3];
    for (unsigned char c : text) {
        std::snprintf(byte, sizeof byte, "%02x", c);
        out += byte;
    }
    return out;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static void set_or_clear(const char * name, const std::string & value) {
    if (value == "-") {
        unsetenv(name);
    } else {
        setenv(name, value.c_str(), 1);
    }
}

static int pipeline(int n, char ** a) {
    ocr_pipeline::context * ctx = nullptr;
    ocr_detect::context * det = nullptr;
    if (!ocr_pipeline::load(&ctx, a[0], a[1], 4) || !ocr_detect::load(&det, a[0], 4)) return 1;
    for (int i = 3; i < n; ++i) {
        const std::string arm = a[i];
        const size_t p = arm.find(':'), q = arm.find(':', p + 1);
        if (p == std::string::npos || q == std::string::npos) return 2;
        const std::string name = arm.substr(0, p);
        set_or_clear("CRISPEMBED_OCR_DET_SCORE_UNDILATED", arm.substr(p + 1, q - p - 1));
        set_or_clear("CRISPEMBED_OCR_DET_MAX_UPSCALE", arm.substr(q + 1));
        ocr_detect::detect_options option = ocr_detect::rapid_defaults();
        option.score_undilated = true;
        auto start = std::chrono::steady_clock::now();
        const auto results = ocr_pipeline::run_file(ctx, a[2], 0.3f, 0.5f, 736, name == "option" ? &option : nullptr);
        const double ms = ms_since(start);
        struct rusage use;
        getrusage(RUSAGE_SELF, &use);
        std::printf("{\"arm\":\"%s\",\"ms\":%.1f,\"peak_kb\":%ld,\"regions\":%zu}\n", name.c_str(), ms, use.ru_maxrss,
                    results.size());
        for (const auto & r : results)
            std::printf("{\"x\":%.9g,\"y\":%.9g,\"w\":%.9g,\"h\":%.9g,\"score\":%.9g,\"rec\":%.9g,\"text_hex\":\"%s\"}\n",
                        r.box.x, r.box.y, r.box.w, r.box.h, r.box.score, r.rec_confidence, hex(r.text).c_str());
        for (const bool undilated : { false, true }) {
            option.prob_threshold = 0.3f;
            option.box_threshold = 0.5f;
            option.target_short_side = 736;
            option.score_undilated = undilated;
            start = std::chrono::steady_clock::now();
            const auto boxes = ocr_detect::detect_file_ex(det, a[2], option);
            std::printf("{\"detector\":%s,\"ms\":%.1f,\"boxes\":[", undilated ? "true" : "false", ms_since(start));
            for (size_t k = 0; k < boxes.size(); ++k)
                std::printf("%s[%.9g,%.9g,%.9g,%.9g,%.9g]", k ? "," : "", boxes[k].x, boxes[k].y, boxes[k].w, boxes[k].h,
                            boxes[k].score);
            std::printf("]}\n");
        }
        std::fflush(stdout);
    }
    ocr_detect::free(det);
    ocr_pipeline::free(ctx);
    return 0;
}

static int read(char ** a) {
    int w = 0, h = 0, c = 0;
    unsigned char * image = stbi_load(a[1], &w, &h, &c, 3);
    math_ocr_context * ctx = image ? math_ocr_init(a[0], 4) : nullptr;
    if (!ctx) return 1;
    int x0, y0, x1, y1;
    while (std::scanf("%d %d %d %d", &x0, &y0, &x1, &y1) == 4) {
        int cw = 0, ch = 0, len = 0;
        auto crop = ocr_crop::extract(image, w, h, 3, x0, y0, x1 - x0, y1 - y0, 0, &cw, &ch);
        const auto turn = ocr_crop::orient_180_rgb_info(crop, cw, ch);
        const char * text = crop.empty() ? nullptr : math_ocr_recognize_raw(ctx, crop.data(), cw, ch, 3, &len);
        std::printf("{\"ok\":%s,\"turned\":%s,\"text_hex\":\"%s\"}\n", text ? "true" : "false",
                    turn.corrected ? "true" : "false", hex(text ? std::string(text, len) : "").c_str());
    }
    math_ocr_free(ctx);
    stbi_image_free(image);
    return 0;
}
#endif

static int run(int argc, char ** argv) {
    if (argc == 13 && !std::strcmp(argv[1], "post")) return post(argv + 2);
#ifndef DET01_POST_ONLY
    if (argc == 5 && !std::strcmp(argv[1], "detect")) return detect(argv + 2);
    if (argc == 4 && !std::strcmp(argv[1], "read")) return read(argv + 2);
    if (argc >= 6 && !std::strcmp(argv[1], "pipeline")) return pipeline(argc - 2, argv + 2);
#endif
    std::fprintf(stderr, "usage: see the head of capture.cpp\n");
    return 2;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
