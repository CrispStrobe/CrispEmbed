// Explicit qualification driver: production line/page APIs, no alternate decoder.
#include "core/clean_exit.h"
#include "core/env_gate.h"
#include "ocr_orchestrator.h"
#include "ppocrv6_ocr.h"
#include "stb_image.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

static void hex(const std::string & value) {
    for (unsigned char c : value) std::printf("%02x", unsigned(c));
}

static int run(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "line") == 0) {
        auto * ctx = ppocrv6_ocr_init(argv[2], 2);
        if (!ctx) return 2;
        int w = 0, h = 0, channels = 0, bytes = 0;
        auto * pixels = stbi_load(argv[3], &w, &h, &channels, 3);
        if (!pixels) {
            ppocrv6_ocr_free(ctx);
            return 3;
        }
        const bool probability = core_env::on("CRISPEMBED_PPOCRV6_REC_CONFIDENCE");
        float mean = -1.0f;
        const char * text = probability ? ppocrv6_ocr_recognize_raw_with_confidence(ctx, pixels, w, h, 3, &bytes, &mean)
                                        : ppocrv6_ocr_recognize_raw(ctx, pixels, w, h, 3, &bytes);
        std::printf("TEXT ");
        if (text && bytes >= 0) hex(std::string(text, size_t(bytes)));
        std::printf("\n");
        if (probability) std::printf("CTC_MEAN %.9g\n", mean);
        stbi_image_free(pixels);
        ppocrv6_ocr_free(ctx);
        return text && bytes > 0 ? 0 : 4;
    }
    if (argc == 5 && std::strcmp(argv[1], "page") == 0) {
        using namespace ocr_orchestrator;
        config cfg;
        cfg.router = false;
        chain c;
        c.type = source_type::auto_detect;
        stage s;
        s.eng = engine::ppocrv6;
        s.model_a = argv[2];
        s.model_b = argv[3];
        s.accept.min_chars = 1;
        s.accept.min_confidence = 0;
        c.stages.push_back(s);
        cfg.chains.push_back(c);
        context * ctx = nullptr;
        if (!load(&ctx, cfg, 2)) return 5;
        const auto result = run_file(ctx, argv[4]);
        std::printf("PAGE %zu %.9g\n", result.regions.size(), result.mean_confidence);
        std::printf("TEXT ");
        hex(result.full_text);
        std::printf("\n");
        bool valid = result.stages_tried == 1 && !result.regions.empty();
        for (const auto & r : result.regions) {
            std::printf("REGION %.9g %.9g %.9g %.9g %.9g %.9g %.9g ", r.box.x, r.box.y, r.box.w, r.box.h, r.box.score,
                        r.confidence, r.rec_confidence);
            hex(r.text);
            std::printf("\n");
            valid = valid && std::isfinite(r.confidence) && r.confidence >= 0 && r.confidence <= 1 &&
                    r.confidence == r.box.score && r.char_conf.empty() &&
                    (core_env::on("CRISPEMBED_PPOCRV6_REC_CONFIDENCE")
                         ? std::isfinite(r.rec_confidence) && r.rec_confidence >= 0 && r.rec_confidence <= 1
                         : r.rec_confidence == -1.0f);
        }
        free(ctx);
        return valid ? 0 : 6;
    }
    std::fprintf(stderr, "usage: %s line REC IMAGE | page DET REC IMAGE\n", argv[0]);
    return 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
