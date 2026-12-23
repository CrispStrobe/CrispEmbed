#include "doc_split_cli.h"

#include "core/json.h"
#include "crispembed.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>

namespace doc_split_cli {
namespace {

bool read_pages(const std::string & path, std::vector<std::string> & pages) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    if (!in) return false;
    const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t from = 0;
    for (;;) {
        const size_t feed = all.find('\f', from);
        if (feed == std::string::npos) break;
        pages.push_back(all.substr(from, feed - from));
        from = feed + 1;
    }
    // pdftotext ends every page with a form feed, so only text after the last one is a page.
    if (from == 0 || from < all.size()) pages.push_back(all.substr(from));
    return true;
}

void print_documents_json(const crispembed_doc_split_document * docs, int n) {
    printf("\"documents\":[");
    for (int i = 0; i < n; ++i)
        printf("%s{\"first_page\":%d,\"last_page\":%d,\"start_probability\":%.6f}", i ? "," : "", docs[i].first_page,
               docs[i].last_page, docs[i].start_probability);
    printf("]");
}

} // namespace

bool parse(int argc, char ** argv, int & i, options & opts) {
    if (i + 1 >= argc) return false;
    const char * a = argv[i];
    if (strcmp(a, "--doc-split") == 0)
        opts.model = argv[++i];
    else if (strcmp(a, "--doc-page") == 0)
        opts.images.push_back(argv[++i]);
    else if (strcmp(a, "--doc-text") == 0)
        opts.texts.push_back(argv[++i]);
    else if (strcmp(a, "--doc-split-cut") == 0) {
        char * end = nullptr;
        const char * value = argv[++i];
        opts.cut = strtod(value, &end);
        if (end == value || *end || !(opts.cut >= 0 && opts.cut <= 1)) {
            fprintf(stderr, "error: --doc-split-cut must be between 0 and 1\n");
            exit(1);
        }
    } else
        return false;
    return true;
}

void print_help(std::FILE * out) {
    fprintf(out,
            "  --doc-split M    split an ordered page stack into documents (PageCleave; M = pagecleave or a file)\n"
            "       with --ocr-pipeline F (repeat once per page): OCR every page, then split\n"
            "       with --doc-text F: page texts; repeatable, pages in a file separated by form feeds\n"
            "       --doc-page F    page image matching each text page (repeatable, more accurate)\n"
            "       --doc-split-cut F  start threshold 0..1 (default: the model's; lower = more documents)\n");
}

int run(const options & opts, bool json) {
    std::vector<std::string> texts;
    for (const auto & path : opts.texts) {
        if (!read_pages(path, texts)) {
            fprintf(stderr, "error: cannot read %s\n", path.c_str());
            return 1;
        }
    }
    if (texts.empty()) {
        fprintf(stderr, "error: --doc-split needs --doc-text FILE, or --ocr-pipeline PAGE for every page\n");
        return 1;
    }
    if (!opts.images.empty() && opts.images.size() != texts.size()) {
        fprintf(stderr, "error: %zu page images for %zu text pages\n", opts.images.size(), texts.size());
        return 1;
    }
    std::vector<uint8_t> squares(opts.images.size() * CRISPEMBED_DOC_SPLIT_SQUARE_BYTES);
    for (size_t i = 0; i < opts.images.size(); ++i) {
        if (!crispembed_doc_split_prepare_file(opts.images[i].c_str(),
                                               squares.data() + i * CRISPEMBED_DOC_SPLIT_SQUARE_BYTES)) {
            fprintf(stderr, "error: cannot load page image %s\n", opts.images[i].c_str());
            return 1;
        }
    }
    if (squares.empty()) fprintf(stderr, "warning: no --doc-page images; text-only splitting is much less accurate\n");
    std::unique_ptr<crispembed_doc_split_context, decltype(&crispembed_doc_split_free)> ctx(
        crispembed_doc_split_init(opts.model.c_str()), crispembed_doc_split_free);
    if (!ctx) {
        fprintf(stderr, "error: %s\n", crispembed_doc_split_error(nullptr));
        return 1;
    }
    std::vector<const char *> pages;
    for (const auto & text : texts) pages.push_back(text.c_str());
    int n = 0;
    const auto * docs = crispembed_doc_split_run(ctx.get(), pages.data(), squares.empty() ? nullptr : squares.data(),
                                                 (int)pages.size(), opts.cut, &n);
    if (!docs) {
        fprintf(stderr, "error: %s\n", crispembed_doc_split_error(ctx.get()));
        return 1;
    }
    if (json) {
        int n_p = 0;
        const double * p = crispembed_doc_split_probabilities(ctx.get(), &n_p);
        printf("{\"n_pages\":%d,", n_p);
        print_documents_json(docs, n);
        printf(",\"probabilities\":[");
        for (int i = 0; i < n_p; ++i) printf("%s%.6f", i ? "," : "", p[i]);
        printf("]}\n");
    } else {
        for (int i = 0; i < n; ++i)
            printf("%d-%d\t%.4f\n", docs[i].first_page, docs[i].last_page, docs[i].start_probability);
    }
    return 0;
}

int run_pipeline(void * pipeline, const options & opts, bool json) {
    if (!crispembed_ocr_pipeline_set_doc_split(pipeline, opts.model.c_str(), opts.cut)) {
        fprintf(stderr, "error: %s\n", crispembed_doc_split_error(nullptr));
        return 1;
    }
    struct page {
        std::string text;
        int regions = 0;
        float confidence = 0;
    };
    std::vector<page> pages;
    for (const auto & path : opts.ocr) {
        page p;
        const char * text = nullptr;
        crispembed_ocr_pipeline_run(pipeline, path.c_str(), &p.regions, &text, &p.confidence);
        if (!text) {
            fprintf(stderr, "error: OCR pipeline failed on %s: %s\n", path.c_str(),
                    crispembed_ocr_pipeline_last_error(pipeline));
            return 1;
        }
        p.text = text;
        pages.push_back(std::move(p));
    }
    int n = 0;
    const auto * docs = crispembed_ocr_pipeline_documents(pipeline, &n);
    if (!docs) {
        fprintf(stderr, "error: %s\n", crispembed_ocr_pipeline_last_error(pipeline));
        return 1;
    }
    if (json) {
        printf("{\"n_pages\":%zu,", pages.size());
        print_documents_json(docs, n);
        printf(",\"pages\":[");
        for (size_t i = 0; i < pages.size(); ++i)
            printf("%s{\"image\":\"%s\",\"n_regions\":%d,\"mean_confidence\":%.3f,\"full_text\":\"%s\"}", i ? "," : "",
                   core_json::json_escape(opts.ocr[i]).c_str(), pages[i].regions, pages[i].confidence,
                   core_json::json_escape(pages[i].text).c_str());
        printf("]}\n");
        return 0;
    }
    for (int d = 0; d < n; ++d) {
        printf("=== document %d: pages %d-%d (p=%.2f) ===\n", d + 1, docs[d].first_page, docs[d].last_page,
               docs[d].start_probability);
        for (int i = docs[d].first_page; i <= docs[d].last_page; ++i) printf("%s\n", pages[(size_t)i - 1].text.c_str());
    }
    return 0;
}

} // namespace doc_split_cli
