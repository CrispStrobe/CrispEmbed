// Emit the decoded line and losslessly printable float scores for the Python order check.
#include "core/clean_exit.h"
#include "tesseract_lstm.h"

#include <cstdio>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static int test_main(int argc, char ** argv) {
    if (argc != 3) return 1;
    int w, h, channels;
    auto * image = stbi_load(argv[2], &w, &h, &channels, 1);
    if (!image) return 2;
    auto * ctx = tesseract_lstm_init(argv[1], 1);
    if (!ctx) {
        stbi_image_free(image);
        return 3;
    }
    const char * text = tesseract_lstm_recognize(ctx, image, w, h, nullptr);
    stbi_image_free(image);
    int count = 0;
    const float * scores = tesseract_lstm_confidences(ctx, &count);
    const bool valid = text && ((scores && count > 0) || (!scores && count == 0));
    if (valid) {
        std::printf("text=%s\nscores=", text);
        for (int i = 0; i < count; ++i) std::printf(" %.9g", scores[i]);
        std::printf("\naggregate=%.9g %.9g\n", tesseract_lstm_mean_confidence(ctx),
                    tesseract_lstm_word_confidence(ctx));
    }
    tesseract_lstm_free(ctx);
    return valid ? 0 : 4;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(test_main(argc, argv));
}
