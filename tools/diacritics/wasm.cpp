#include "diacritizer.h"

#include <cstring>

// One model per worker. ccall copies the returned UTF-8 before the next request.
namespace {
crispembed_diacritizer * model = nullptr;
crispembed_diacritizer_result output{};
} // namespace

extern "C" void vowel_close() {
    crispembed_diacritizer_result_free(&output);
    output = {};
    if (model) crispembed_diacritizer_close(model);
    model = nullptr;
}

extern "C" int vowel_open() {
    vowel_close();
    char error[256] = {};
    model = crispembed_diacritizer_open("/model.gguf", 1, error, sizeof(error));
    return model != nullptr;
}

extern "C" const char * vowel_restore(const char * text) {
    if (!model || !text || std::strlen(text) > 16384) return nullptr;
    crispembed_diacritizer_result_free(&output);
    output = {};
    if (crispembed_diacritizer_restore(model, text, std::strlen(text), CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS,
                                       &output) != 0)
        return nullptr;
    return output.text;
}
