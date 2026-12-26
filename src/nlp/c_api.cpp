#include "crispembed.h"
#include "arabic.h"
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
