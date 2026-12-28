// Read JSON controls from standard input. All expected IDs and bytes must be
// produced independently by the original tokenizer before launching this test.
#include "core/clean_exit.h"
#include "nuqta_ocr_tokenizer.h"
#include <iostream>

static int crispembed_test_main(int argc, char ** argv) {
    try {
        bool large = argc == 3 && std::string(argv[2]) == "--4b";
        if (argc != 2 && !large) throw std::runtime_error("expected original tokenizer.json [--4b]");
        using profile = nuqta_ocr::tokenizer::profile;
        nuqta_ocr::tokenizer tokenizer(argv[1], large ? profile::large : profile::small);
        std::string line;
        int prompts = 0, texts = 0, sequences = 0;
        while (std::getline(std::cin, line)) {
            auto row = core_json_value::parse(line);
            auto ids = row.get("ids"), decoded = row.get("decoded");
            if (!ids || ids->kind != core_json_value::value::array_t || !decoded ||
                decoded->kind != core_json_value::value::string_t)
                throw std::runtime_error("missing expectations");
            std::vector<int> expected;
            for (const auto & item : ids->a) {
                if (item.kind != core_json_value::value::int_t || item.i < 0 || item.i >= 248077)
                    throw std::runtime_error("invalid token control");
                expected.push_back(int(item.i));
            }
            if (auto count = row.get("image_tokens")) {
                if (count->kind != core_json_value::value::int_t || count->i < 1 || count->i > 256 ||
                    tokenizer.prompt(int(count->i)) != expected)
                    throw std::runtime_error("prompt mismatch");
                ++prompts;
            } else if (auto text = row.get("text")) {
                if (text->kind != core_json_value::value::string_t || tokenizer.encode(text->s) != expected)
                    throw std::runtime_error("text mismatch");
                ++texts;
            } else
                ++sequences;
            if (tokenizer.decode(expected) != decoded->s) throw std::runtime_error("decode mismatch");
        }
        if (!prompts || !texts || !sequences) throw std::runtime_error("incomplete controls");
        for (int count : { -1, 0, 257 }) {
            try {
                tokenizer.prompt(count);
                return 1;
            } catch (const std::runtime_error &) {
            }
        }
        for (int id : { -1, 248077, 248319 }) {
            try {
                tokenizer.decode({ id });
                return 1;
            } catch (const std::runtime_error &) {
            }
        }
        std::cout << "PASS prompts=" << prompts << " texts=" << texts << " sequences=" << sequences << '\n';
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
