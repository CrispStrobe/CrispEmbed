// Eynollah line OCR on real lines, for comparison with the original model.
//   test-eynollah-ocr MODEL IMAGE [OUTLINES] [--threads N] [--dump FILE]
// OUTLINES holds one line per row as "x,y x,y ...". Without it the image is one line.
// Prints confidence, tab, text. --dump writes the last pieces' probabilities as F32.
#include "core/clean_exit.h"
#include "eynollah_ocr.h"
#include "stb_image.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char *files[3] = {}, *dump = nullptr;
    int n_files = 0, threads = 2;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc)
            dump = argv[++i];
        else if (n_files < 3)
            files[n_files++] = argv[i];
    }
    if (n_files < 2) {
        fprintf(stderr, "usage: %s MODEL IMAGE [OUTLINES] [--threads N] [--dump FILE]\n", argv[0]);
        core_util::clean_exit(2);
    }
    int w = 0, h = 0, ch = 0;
    unsigned char * px = stbi_load(files[1], &w, &h, &ch, 3);
    eynollah_ocr_context * ctx = px ? eynollah_ocr_init(files[0], threads) : nullptr;
    if (!ctx || !eynollah_ocr_set_page(ctx, px, w, h, 3)) {
        fprintf(stderr, "cannot load model or image\n");
        core_util::clean_exit(1);
    }
    std::vector<std::vector<float>> lines;
    if (files[2]) {
        std::ifstream in(files[2]);
        for (std::string row; std::getline(in, row);) {
            for (char & c : row)
                if (c == ',') c = ' ';
            std::istringstream s(row);
            std::vector<float> p;
            for (float v; s >> v;) p.push_back(v);
            lines.push_back(p);
        }
    } else {
        lines.push_back({ 0, 0, (float)w - 1, 0, (float)w - 1, (float)h - 1, 0, (float)h - 1 });
    }
    FILE * out = dump ? std::fopen(dump, "wb") : nullptr;
    int failed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto & p : lines) {
        float conf = 0;
        const char * text = eynollah_ocr_line(ctx, p.data(), (int)p.size() / 2, &conf);
        if (!text) {
            fprintf(stderr, "%s\n", eynollah_ocr_last_error(ctx));
            ++failed;
        }
        printf("%.6f\t%s\n", conf, text ? text : "");
        int steps = 0, classes = 0;
        const float * prob = eynollah_ocr_probabilities(ctx, &steps, &classes);
        if (out && prob) std::fwrite(prob, sizeof(float), (size_t)steps * classes, out);
    }
    fprintf(stderr, "%zu lines, %.3f s per line\n", lines.size(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (double)lines.size());
    if (out) std::fclose(out);
    eynollah_ocr_free(ctx);
    stbi_image_free(px);
    core_util::clean_exit(failed ? 1 : 0);
}
