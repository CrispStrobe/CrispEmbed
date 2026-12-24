// Encode texts with the runtime BPE tokenizer, without a model. Used by test_firered_ocr_conversion.py.
// Input on stdin, NUL-terminated: token count, merge count, tokens, merges, texts. One line of IDs per text.
#include "core/clean_exit.h"
#include "tokenizer.h"

#include <iostream>
#include <iterator>
#include <string>
#include <vector>

static int crispembed_test_main() {
    std::vector<std::string> parts;
    for (std::string part; std::getline(std::cin, part, '\0');) parts.push_back(part);
    if (parts.size() < 2) return 2;
    const size_t tokens = std::stoul(parts[0]), merges = std::stoul(parts[1]), first = 2 + tokens + merges;
    if (parts.size() < first) return 2;
    BPETokenizer tokenizer;
    // The same arguments as src/qwen2vl_ocr.cpp for a FireRed file.
    const auto merge = parts.begin() + 2 + tokens;
    tokenizer.load({ parts.begin() + 2, merge }, { merge, parts.begin() + first }, 151645, 151643, -1, -1, false, 8192,
                   false);
    for (size_t i = first; i < parts.size(); ++i) {
        for (int id : tokenizer.encode(parts[i]).ids) std::cout << id << ' ';
        std::cout << '\n';
    }
    return 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
