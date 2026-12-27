#include "diacritize_cli.h"

#include "core/json.h"
#include "diacritizer.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace diacritize_cli {

bool parse(int argc, char ** argv, int & i, options & opts) {
    if (strcmp(argv[i], "--diacritize") == 0 && i + 1 < argc)
        opts.model = argv[++i];
    else if (strcmp(argv[i], "--skip-marked-words") == 0)
        opts.skip_marked = true;
    else
        return false;
    return true;
}

void print_help(std::FILE * out) {
    fprintf(out, "  --diacritize M   add vowel points to TEXT, -f FILE or standard input (M = a file or\n"
                 "                   nakdimon: modern Hebrew, older-hebrew-points: Bible and Mishnah,\n"
                 "                   rabbinic-hebrew-points: Talmud, ichkil: Arabic,\n"
                 "                   crisp-tashkeel: experimental Arabic, ancient-greek-accents)\n"
                 "       --skip-marked-words  leave words alone that already have some\n"
                 "       --json          also every letter and word with its probability, and\n"
                 "                   up to two other readings of doubtful words\n");
}

int run(const options & opts, const std::vector<std::string> & texts, const std::string & file, int n_threads,
        bool json) {
    std::vector<std::string> inputs = texts;
    if (!file.empty()) {
        std::ifstream in(std::filesystem::u8path(file), std::ios::binary);
        if (!in) {
            fprintf(stderr, "error: cannot open '%s'\n", file.c_str());
            return 1;
        }
        inputs.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
#ifdef _WIN32
    // Files keep their line ends: nothing but marks may change.
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (inputs.empty()) inputs.emplace_back(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());

    char error[256] = "";
    std::unique_ptr<crispembed_diacritizer, decltype(&crispembed_diacritizer_close)> model(
        crispembed_diacritizer_open(opts.model.c_str(), n_threads, error, sizeof(error)), crispembed_diacritizer_close);
    if (!model) {
        fprintf(stderr, "error: %s\n", error);
        return 1;
    }
    const uint32_t flags =
        CRISPEMBED_DIACRITIZER_GREEK_SPELLING | (opts.skip_marked ? CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS : 0);
    for (size_t t = 0; t < inputs.size(); ++t) {
        const std::string & input = inputs[t];
        crispembed_diacritizer_words all = {};
        const int status =
            json ? crispembed_diacritizer_read_words(model.get(), input.data(), input.size(), flags, 0.8f, 2, &all)
                 : crispembed_diacritizer_restore(model.get(), input.data(), input.size(), flags, &all.marked);
        const std::unique_ptr<crispembed_diacritizer_words, decltype(&crispembed_diacritizer_words_free)> release(
            &all, crispembed_diacritizer_words_free);
        const crispembed_diacritizer_result & result = all.marked;
        if (status != CRISPEMBED_DIACRITIZER_OK) {
            fprintf(stderr, "error: %s\n",
                    status == CRISPEMBED_DIACRITIZER_INPUT_ERROR ? "the text is not valid UTF-8"
                                                                 : "the diacritizer failed");
            return 1;
        }
        const std::string text(result.text, result.text_length);
        if (json) {
            printf("{\"language\":\"%s\",\"text\":\"%s\",\"letters\":[",
                   core_json::json_escape(crispembed_diacritizer_language(model.get())).c_str(),
                   core_json::json_escape(text).c_str());
            for (size_t i = 0; i < result.letter_count; ++i) {
                const auto & l = result.letters[i];
                printf("%s{\"text\":\"%s\",\"input\":[%u,%u],\"output\":[%u,%u],\"probability\":%.6f,\"added\":%u}",
                       i ? "," : "", core_json::json_escape(text.substr(l.output_offset, l.output_length)).c_str(),
                       l.input_offset, l.input_length, l.output_offset, l.output_length, l.probability, l.added);
            }
            printf("],\"words\":[");
            for (size_t i = 0; i < all.word_count; ++i) {
                const auto & w = all.words[i];
                printf("%s{\"text\":\"%s\",\"input\":[%u,%u],\"output\":[%u,%u],\"certainty\":%.6f,\"readings\":[",
                       i ? "," : "", core_json::json_escape(text.substr(w.output_offset, w.output_length)).c_str(),
                       w.input_offset, w.input_length, w.output_offset, w.output_length, w.certainty);
                const char * reading = all.readings + w.reading_offset;
                for (uint32_t k = 0; k < w.reading_count; ++k, reading += strlen(reading) + 1)
                    printf("%s\"%s\"", k ? "," : "", core_json::json_escape(reading).c_str());
                printf("]}");
            }
            printf("]}\n");
        } else {
            fwrite(text.data(), 1, text.size(), stdout);
            // A file or standard input has its own line ends.
            if (t < texts.size()) fputc('\n', stdout);
        }
    }
    return 0;
}

} // namespace diacritize_cli
