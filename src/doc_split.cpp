// C ABI for splitting an ordered stack of pages into documents (PageCleave).
// Used on its own, by the OCR pipeline step in crispembed.cpp and by
// crispembed_marker_split_documents. The engine is pagecleave.cpp.
#include "crispembed.h"

#include "core/env_gate.h"
#include "pagecleave.h"
#include "../ggml/examples/stb_image.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct crispembed_doc_split_context {
    pagecleave::model model;
    std::vector<double> probabilities;
    std::vector<crispembed_doc_split_document> documents;
    std::string error;
};

namespace {
thread_local std::string init_error;
} // namespace

extern "C" crispembed_doc_split_context * crispembed_doc_split_init(const char * model_path) {
    init_error.clear();
    // Expected failures return without a throw, which would abort Emscripten builds.

    // CRISPEMBED_DOC_SPLIT=0 disables document splitting on every surface.
    if (core_env::explicitly_off("CRISPEMBED_DOC_SPLIT"))
        init_error = "document splitting is disabled by CRISPEMBED_DOC_SPLIT";
    else if (!model_path || !*model_path)
        init_error = "a PageCleave model path is required";
    else if (!std::ifstream(std::filesystem::u8path(model_path)).good())
        init_error = std::string("cannot read the PageCleave model: ") + model_path;
    if (!init_error.empty()) return nullptr;
    try {
        auto ctx = std::make_unique<crispembed_doc_split_context>();
        ctx->model = pagecleave::load(model_path);
        return ctx.release();
    } catch (const std::exception & e) {
        init_error = e.what();
    } catch (...) {
        init_error = "unexpected PageCleave initialization failure";
    }
    return nullptr;
}

extern "C" void crispembed_doc_split_free(crispembed_doc_split_context * ctx) {
    delete ctx;
}

extern "C" const char * crispembed_doc_split_error(const crispembed_doc_split_context * ctx) {
    return ctx ? ctx->error.c_str() : init_error.c_str();
}

extern "C" double crispembed_doc_split_default_cut(const crispembed_doc_split_context * ctx) {
    return ctx ? ctx->model.cut : 0.0;
}

extern "C" int crispembed_doc_split_prepare_page(const uint8_t * pixels, int width, int height, int channels,
                                                 uint8_t * out_square) {
    try {
        return pixels && out_square && pagecleave::prepare(pixels, width, height, channels, out_square) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int crispembed_doc_split_prepare_file(const char * image_path, uint8_t * out_square) {
    if (!image_path || !out_square) return 0;
    int w = 0, h = 0, channels = 0;
    unsigned char * pixels = stbi_load(image_path, &w, &h, &channels, 0);
    if (!pixels) return 0;
    const int ok = crispembed_doc_split_prepare_page(pixels, w, h, channels, out_square);
    stbi_image_free(pixels);
    return ok;
}

extern "C" const crispembed_doc_split_document * crispembed_doc_split_run(crispembed_doc_split_context * ctx,
                                                                          const char * const * texts,
                                                                          const uint8_t * squares, int n_pages,
                                                                          double cut, int * out_n) {
    if (out_n) *out_n = 0;
    if (!ctx) return nullptr;
    ctx->error.clear();
    ctx->probabilities.clear();
    ctx->documents.clear();
    if (n_pages < 1 || !texts) {
        ctx->error = "at least one page text is required";
        return nullptr;
    }
    try {
        std::vector<std::string> pages(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i)
            if (texts[i]) pages[static_cast<size_t>(i)] = texts[i];
        ctx->probabilities = pagecleave::start_probabilities(ctx->model, pages, squares);
        // NaN and negative values select the cut stored in the model.
        const double limit = cut >= 0.0 ? cut : ctx->model.cut;
        for (const auto & d : pagecleave::documents(ctx->probabilities, limit))
            ctx->documents.push_back({ d.first_page, d.last_page, d.start_probability });
        if (out_n) *out_n = static_cast<int>(ctx->documents.size());
        return ctx->documents.data();
    } catch (const std::exception & e) {
        ctx->error = e.what();
    } catch (...) {
        ctx->error = "unexpected PageCleave failure";
    }
    ctx->probabilities.clear();
    ctx->documents.clear();
    return nullptr;
}

extern "C" const double * crispembed_doc_split_probabilities(const crispembed_doc_split_context * ctx, int * out_n) {
    if (out_n) *out_n = ctx ? static_cast<int>(ctx->probabilities.size()) : 0;
    return ctx && !ctx->probabilities.empty() ? ctx->probabilities.data() : nullptr;
}
