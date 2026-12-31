#include "crispembed.h"
#include "arabic.h"
#include "classical_json.h"
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <memory>

struct crispembed_arabic {
    crisparabic::Arabic model;
    std::string json;
    explicit crispembed_arabic(const crisparabic::Options & o) : model(o) {}
};
static void set_error(char * error, size_t n, const char * message) {
    if (error && n) std::snprintf(error, n, "%s", message);
}
extern "C" crispembed_arabic * crispembed_arabic_init(const char * model, const char * manifest, const char * sha256,
                                                      const char * diacritizer, const char * encoder, const char * ner,
                                                      int threads, char * error, size_t n) {
    return crispembed_nlp_init("ar", model, manifest, sha256, diacritizer, encoder, ner, threads, error, n);
}
extern "C" crispembed_arabic * crispembed_nlp_init(const char * language, const char * model, const char * manifest,
                                                   const char * sha256, const char * diacritizer, const char * encoder,
                                                   const char * ner, int threads, char * error, size_t n) {
    try {
        auto str = [](const char * v) { return v ? v : ""; };
        set_error(error, n, "");
        return new crispembed_arabic({ str(model), str(manifest), str(sha256), str(diacritizer), str(encoder), str(ner),
                                       threads, str(language) });
    } catch (const std::exception & e) {
        set_error(error, n, e.what());
    } catch (...) {
        set_error(error, n, "NLP initialization failed");
    }
    return nullptr;
}
extern "C" const char * crispembed_arabic_process(crispembed_arabic * ctx, const char * text, char * error, size_t n) {
    if (!ctx || !text) {
        set_error(error, n, "null argument");
        return nullptr;
    }
    try {
        set_error(error, n, "");
        ctx->json = ctx->model.process(text).json();
        return ctx->json.c_str();
    } catch (const std::exception & e) {
        set_error(error, n, e.what());
    } catch (...) {
        set_error(error, n, "NLP processing failed");
    }
    return nullptr;
}
extern "C" void crispembed_arabic_free(crispembed_arabic * ctx) {
    delete ctx;
}
extern "C" char * crispembed_nlp_rank_classical(const char * input, char * error, size_t n) {
    try {
        set_error(error, n, "");
        if (!input) throw std::invalid_argument("null span");
        const auto result = crisparabic::classical::rank_json(input);
        auto * copy = static_cast<char *>(std::malloc(result.size() + 1));
        if (!copy) throw std::bad_alloc();
        std::memcpy(copy, result.c_str(), result.size() + 1);
        return copy;
    } catch (const std::exception & e) {
        set_error(error, n, e.what());
        return nullptr;
    }
}
extern "C" void crispembed_nlp_rank_free(char * result) {
    std::free(result);
}
