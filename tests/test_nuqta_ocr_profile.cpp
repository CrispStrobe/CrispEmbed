// Invoke with the two verified files in decoder, projector order.
#include "core/clean_exit.h"
#include "nuqta_ocr_profile.h"
#include <cstdio>
#include <memory>

static int crispembed_test_main(int argc, char ** argv) {
    if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "4b")) return 2;
    const auto & spec = argc == 4 ? nuqta_ocr::large : nuqta_ocr::small;
    using handle = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
    handle text(gguf_init_from_file(argv[1], { true, nullptr }), gguf_free);
    handle vision(gguf_init_from_file(argv[2], { true, nullptr }), gguf_free);
    using namespace nuqta_ocr;
    const auto error = check_pair(text.get(), vision.get(), spec);
    if (!error.empty()) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (check_pair(vision.get(), text.get(), spec).empty() || check_pair(text.get(), nullptr, spec).empty()) return 3;
    gguf_set_val_u32(vision.get(), "clip.vision.projection_dim", 2048);
    if (check_pair(text.get(), vision.get(), spec).empty()) return 4;
    gguf_set_val_u32(vision.get(), "clip.vision.projection_dim", spec.width);
    if (!check_pair(text.get(), vision.get(), spec).empty()) return 5;
    const char * key = "qwen35.attention.recurrent_layers";
    const int decoder_layers = spec.layers();
    bool flags[large.recurrent.size() + prediction_layers] = {};
    for (int i = 0; i < decoder_layers; ++i) flags[i] = i % 4 != 3;
    gguf_set_arr_data(text.get(), key, GGUF_TYPE_BOOL, flags, decoder_layers + prediction_layers);
    if (check_pair(text.get(), vision.get(), spec).empty()) return 6;
    gguf_set_arr_data(text.get(), key, GGUF_TYPE_BOOL, flags, 1);
    if (layer_map(text.get(), spec)) return 7;
    gguf_set_val_u32(text.get(), key, 4);
    if (layer_map(text.get(), spec)) return 8;
    std::puts("Nuqta GGUF pair and negative controls passed");
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
