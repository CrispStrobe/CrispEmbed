// Manual/parity driver: test-heocr-crnn <model.gguf> <line.png> [more.png ...]
//   [--bench] [--convention N] [--fields]
// Prints the recognized line (reading order) to stdout.  With several images
// or --fields it prints one tab-separated row per image:
//   image  text  confidence  accepted  convention  total_ms
#include "heocr_crnn_ocr.h"
#include "core/clean_exit.h"
#include "stb_image.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int crnn_main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <heocr-crnn.gguf> <line-image> [more-images...] [--bench] [--convention N] [--fields]\n",
                argv[0]);
        return 2;
    }
    bool bench = false, fields = false;
    int convention = -2;
    std::string logits_dir;
    std::vector<std::string> images;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else if (strcmp(argv[i], "--fields") == 0) {
            fields = true;
        } else if (strcmp(argv[i], "--convention") == 0 && i + 1 < argc) {
            convention = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--logits-dir") == 0 && i + 1 < argc) {
            logits_dir = argv[++i];
        } else {
            images.push_back(argv[i]);
        }
    }
    if (images.empty()) {
        fprintf(stderr, "test-heocr-crnn: no image given\n");
        return 2;
    }
    heocr_crnn_context * ctx = heocr_crnn_init(argv[1], 4);
    if (!ctx) return 4;
    if (convention != -2 && heocr_crnn_set_convention(ctx, convention) != 0) {
        fprintf(stderr, "test-heocr-crnn: invalid convention %d\n", convention);
        heocr_crnn_free(ctx);
        return 4;
    }
    const bool multi = images.size() > 1 || fields;
    int rc = 0;
    for (const auto & path : images) {
        int w = 0, h = 0, ch = 0;
        unsigned char * px = stbi_load(path.c_str(), &w, &h, &ch, 0);
        if (!px) {
            fprintf(stderr, "test-heocr-crnn: cannot load %s\n", path.c_str());
            rc = 3;
            continue;
        }
        int n = 0;
        const char * text = heocr_crnn_recognize(ctx, px, w, h, ch, &n);
        stbi_image_free(px);
        if (!text) {
            fprintf(stderr, "test-heocr-crnn: recognition failed for %s\n", path.c_str());
            rc = 5;
            continue;
        }
        heocr_crnn_timing t;
        heocr_crnn_last_timing(ctx, &t);
        if (!logits_dir.empty()) {
            int steps = 0, classes = 0;
            const float * lg = heocr_crnn_last_logits(ctx, &steps, &classes);
            if (lg && steps > 0 && classes > 0) {
                std::string base =
                    path.substr(path.find_last_of("/\\") == std::string::npos ? 0 : path.find_last_of("/\\") + 1);
                std::string out = logits_dir + "/" + base + ".logits.f32";
                if (FILE * f = fopen(out.c_str(), "wb")) {
                    fwrite(lg, sizeof(float), (size_t)steps * classes, f);
                    fclose(f);
                    FILE * mf = fopen((out + ".json").c_str(), "w");
                    if (mf) {
                        fprintf(mf,
                                "{\"steps\":%d,\"classes\":%d,\"confidence\":%.9g,\"accepted\":%d,\"convention\":%d}\n",
                                steps, classes, heocr_crnn_last_confidence(ctx), heocr_crnn_last_accepted(ctx) ? 1 : 0,
                                heocr_crnn_last_convention(ctx));
                        fclose(mf);
                    }
                }
            }
        }
        if (multi) {
            printf("%s\t%s\t%.9g\t%d\t%d\t%.3f\n", path.c_str(), text, heocr_crnn_last_confidence(ctx),
                   heocr_crnn_last_accepted(ctx) ? 1 : 0, heocr_crnn_last_convention(ctx), t.total_ms);
        } else {
            printf("%s\n", text);
        }
        if (bench) {
            fprintf(stderr,
                    "heocr-crnn-bench preprocess=%.3f graph=%.3f decode=%.3f total=%.3f ms conf=%.9g accepted=%d "
                    "conv=%d visual=%s\n",
                    t.preprocess_ms, t.graph_ms, t.decode_ms, t.total_ms, heocr_crnn_last_confidence(ctx),
                    heocr_crnn_last_accepted(ctx) ? 1 : 0, heocr_crnn_last_convention(ctx),
                    heocr_crnn_last_visual(ctx));
        }
    }
    heocr_crnn_free(ctx);
    return rc;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crnn_main(argc, argv));
    return 0;
}
