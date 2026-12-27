// Invoke with the two verified files in decoder, projector order.
#include "nuqta_ocr_profile.h"
#include <cstdio>
#include <memory>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    using handle = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
    handle text(gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
    handle vision(gguf_init_from_file(argv[2], {true, nullptr}), gguf_free);
    using namespace nuqta_ocr;
    const auto error = check_pair(text.get(), vision.get());
    if (!error.empty()) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (check_pair(vision.get(), text.get()).empty() || check_pair(text.get(), nullptr).empty()) return 3;
    gguf_set_val_u32(vision.get(), "clip.vision.projection_dim", 2048);
    if (check_pair(text.get(), vision.get()).empty()) return 4;
    gguf_set_val_u32(vision.get(), "clip.vision.projection_dim", 1024);
    if (!check_pair(text.get(), vision.get()).empty()) return 5;
    const char * key = "qwen35.attention.recurrent_layers";
    bool flags[decoder_layers + prediction_layers] = {};
    for (int i = 0; i < decoder_layers; ++i) flags[i] = i % 4 != 3;
    gguf_set_arr_data(text.get(), key, GGUF_TYPE_BOOL, flags, decoder_layers + prediction_layers);
    if (check_pair(text.get(), vision.get()).empty()) return 6;
    gguf_set_arr_data(text.get(), key, GGUF_TYPE_BOOL, flags, 1);
    if (layer_map(text.get())) return 7;
    gguf_set_val_u32(text.get(), key, 4);
    if (layer_map(text.get())) return 8;
    std::puts("Nuqta GGUF pair and negative controls passed");
}
