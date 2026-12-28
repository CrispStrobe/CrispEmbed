// Eynollah segmentation on a page, for comparison with the original model.
//   test-eynollah-seg MODEL IMAGE [--width N] [--threads N] [--labels FILE] [--scores FILE]
// Prints the text lines as JSON for a text line model, else a count per class.
#include "core/clean_exit.h"
#include "eynollah_seg.h"
#include "stb_image.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void save(const char * path, const void * data, size_t bytes) {
    if (FILE * f = std::fopen(path, "wb")) {
        std::fwrite(data, 1, bytes, f);
        std::fclose(f);
    }
}

int main(int argc, char ** argv) {
    const char *files[2] = {}, *labels = nullptr, *scores = nullptr;
    int n = 0, threads = 2, width = 0;
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (!std::strcmp(argv[i], "--threads") && more)
            threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--width") && more)
            width = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--labels") && more)
            labels = argv[++i];
        else if (!std::strcmp(argv[i], "--scores") && more)
            scores = argv[++i];
        else if (n < 2)
            files[n++] = argv[i];
    }
    if (n < 2) {
        fprintf(stderr, "usage: %s MODEL IMAGE [--width N] [--threads N] [--labels FILE] [--scores FILE]\n", argv[0]);
        core_util::clean_exit(2);
    }
    int w = 0, h = 0, ch = 0;
    unsigned char * px = stbi_load(files[1], &w, &h, &ch, 3);
    eynollah_seg_context * ctx = px ? eynollah_seg_init(files[0], threads) : nullptr;
    if (!ctx) {
        fprintf(stderr, "cannot load model or image\n");
        core_util::clean_exit(1);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int ow = 0, oh = 0, classes = 0;
    const bool lines = !std::strcmp(eynollah_seg_role(ctx), "textline") && !labels;
    const char * json = lines ? eynollah_seg_lines(ctx, px, w, h, 3, width) : nullptr;
    const uint8_t * lab = lines ? nullptr : eynollah_seg_labels(ctx, px, w, h, 3, width, &ow, &oh);
    if (!json && !lab) {
        fprintf(stderr, "%s\n", eynollah_seg_last_error(ctx));
        core_util::clean_exit(1);
    }
    fprintf(stderr, "%.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const float * score = eynollah_seg_scores(ctx, &classes, &oh, &ow);
    if (json) puts(json);
    if (lab) {
        std::vector<size_t> count((size_t)classes);
        for (size_t i = 0; i < (size_t)ow * oh; ++i) ++count[lab[i]];
        for (int c = 0; c < classes; ++c) printf("%s %zu\n", eynollah_seg_class_name(ctx, c), count[(size_t)c]);
        if (labels) save(labels, lab, (size_t)ow * oh);
    }
    if (scores) save(scores, score, (size_t)classes * ow * oh * sizeof(float));
    eynollah_seg_free(ctx);
    stbi_image_free(px);
    core_util::clean_exit(0);
}
