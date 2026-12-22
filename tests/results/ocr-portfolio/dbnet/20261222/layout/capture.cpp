// Captures boxes, text and layout regions through the public C API. No new runtime path.
//
//   det01-layout pipeline DET.gguf REC.gguf LAYOUT.gguf|- IMAGE OUT.json   review JSON of one page
//   det01-layout regions LAYOUT.gguf THRESHOLD IMAGE...                    layout only, twice per page
//   det01-layout boxes DET.gguf IMAGE...                                   detector with the gate's option on
//
// `pipeline` leaves the box score gate to the environment. `boxes` uses the C++ detector call of
// ocr_pipeline.cpp, because the C API has no option for it. Prints one JSON object per line.
#include "core/clean_exit.h"
#include "crispembed.h"
#include "ocr_detect.h"
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using timer = std::chrono::steady_clock;

static double ms_since(timer::time_point t) {
    return std::chrono::duration<double, std::milli>(timer::now() - t).count();
}

static long peak_kb() {
    struct rusage use;
    getrusage(RUSAGE_SELF, &use);
    return use.ru_maxrss;
}

static int pipeline(char ** a) {
    auto params = crispembed_ocr_pipeline_defaults();
    params.router = 0;
    params.cleanup_enabled = 0;
    params.min_chars = 0;
    params.min_confidence = 0.0f;
    params.det_model = a[0];
    params.rec_model = a[1];
    params.layout_model = std::strcmp(a[2], "-") ? a[2] : nullptr;
    void * ctx = crispembed_ocr_pipeline_init(&params, 4);
    if (!ctx) return 1;
    const auto start = timer::now();
    int n = 0, length = 0;
    const char * text = nullptr;
    crispembed_ocr_pipeline_run(ctx, a[3], &n, &text, nullptr);
    const double ms = ms_since(start);
    const char * error = crispembed_ocr_pipeline_last_error(ctx);
    if (!text || (error && *error)) {
        std::fprintf(stderr, "pipeline failed: %s\n", error ? error : "");
        return 1;
    }
    const char * review = crispembed_ocr_pipeline_review_json(ctx, &length);
    FILE * f = review ? std::fopen(a[4], "wb") : nullptr;
    const bool ok = f && std::fwrite(review, 1, (size_t)length, f) == (size_t)length;
    if ((f && std::fclose(f) != 0) || !ok) return 1;
    std::printf("{\"ms\":%.1f,\"peak_kb\":%ld,\"regions\":%d}\n", ms, peak_kb(), n);
    crispembed_ocr_pipeline_free(ctx);
    return 0;
}

static int regions(int n, char ** a) {
    auto start = timer::now();
    void * ctx = crispembed_layout_init(a[0], 4);
    if (!ctx) return 1;
    std::printf("{\"init_ms\":%.1f,\"peak_kb\":%ld}\n", ms_since(start), peak_kb());
    for (int i = 2; i < n; ++i) {
        for (int pass = 0; pass < 2; ++pass) {
            start = timer::now();
            int count = 0;
            const auto * r = crispembed_layout_detect(ctx, a[i], (float)std::atof(a[1]), &count);
            std::printf("{\"page\":%d,\"ms\":%.1f,\"peak_kb\":%ld,\"regions\":[", i - 2, ms_since(start), peak_kb());
            for (int k = 0; k < count; ++k)
                std::printf("%s[\"%s\",%.9g,%.9g,%.9g,%.9g,%.9g]", k ? "," : "", r[k].label_name, r[k].score, r[k].x1,
                            r[k].y1, r[k].x2, r[k].y2);
            std::printf("]}\n");
        }
        std::fflush(stdout);
    }
    crispembed_layout_free(ctx);
    return 0;
}

static int boxes(int n, char ** a) {
    ocr_detect::context * ctx = nullptr;
    if (!ocr_detect::load(&ctx, a[0], 4)) return 1;
    auto option = ocr_detect::rapid_defaults();
    option.prob_threshold = 0.3f;
    option.box_threshold = 0.5f;
    option.target_short_side = 736;
    option.score_undilated = true;
    for (int i = 1; i < n; ++i) {
        const auto start = timer::now();
        const auto found = ocr_detect::detect_file_ex(ctx, a[i], option);
        std::printf("{\"page\":%d,\"ms\":%.1f,\"peak_kb\":%ld,\"boxes\":[", i - 1, ms_since(start), peak_kb());
        for (size_t k = 0; k < found.size(); ++k)
            std::printf("%s[%.9g,%.9g,%.9g,%.9g,%.9g]", k ? "," : "", found[k].x, found[k].y, found[k].w, found[k].h,
                        found[k].score);
        std::printf("]}\n");
        std::fflush(stdout);
    }
    ocr_detect::free(ctx);
    return 0;
}

static int run(int argc, char ** argv) {
    if (argc == 7 && !std::strcmp(argv[1], "pipeline")) return pipeline(argv + 2);
    if (argc >= 5 && !std::strcmp(argv[1], "regions")) return regions(argc - 2, argv + 2);
    if (argc >= 4 && !std::strcmp(argv[1], "boxes")) return boxes(argc - 2, argv + 2);
    std::fprintf(stderr, "usage: see the head of capture.cpp\n");
    return 2;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
