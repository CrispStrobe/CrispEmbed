// Hermetic: core/token_offsets.h — places of tokens in the text they came from.

#include "core/clean_exit.h"
#include "core/token_offsets.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

// "?" is an unknown token, "^" a special one, "" a token of blanks only, "_x" one
// that starts a word.
// `want` gives the text each token should cover, "-" none.
static void check(const std::string & text, const std::vector<std::string> & tokens,
                  const std::vector<std::string> & want) {
    std::vector<core_offsets::piece> pieces;
    for (const auto & t : tokens) pieces.push_back({ t[0] == '_' ? t.substr(1) : t, t == "^", t == "?", t[0] == '_' });
    const auto spans = core_offsets::locate(text, pieces);
    for (size_t i = 0; i < want.size(); i++) {
        const auto & s = spans[i];
        const std::string got = s.start < 0 ? "-" : text.substr(s.start, s.end - s.start);
        if (got == want[i]) continue;
        failures++;
        fprintf(stderr, "FAILED \"%s\" token %zu: \"%s\" instead of \"%s\"\n", text.c_str(), i, got.c_str(),
                want[i].c_str());
    }
}

static int run() {
    check("John lives in Bonn.", { "^", "John", "lives", "in", "Bonn", ".", "^" },
          { "-", "John", "lives", "in", "Bonn", ".", "-" });
    // lower case and stripped accents: the byte counts differ
    check("Zoë Müller met Ἀχιλῆα", { "zoe", "mull", "er", "met", "αχι", "ληα" },
          { "Zoë", "Müll", "er", "met", "Ἀχι", "λῆα" });
    check("Mu\u0308ller in Ko\u0308ln", { "muller", "in", "koln" }, { "Mu\u0308ller", "in", "Ko\u0308ln" });
    // unknown tokens, shorter and longer than their own name
    check("x \U00013000 Paul", { "x", "?", "Paul" }, { "x", "\U00013000", "Paul" });
    check("\U00013000\U00013001\U00013000\U00013001, Paul", { "?", ",", "Paul" },
          { "\U00013000\U00013001\U00013000\U00013001", ",", "Paul" });
    check("ab cd Paul", { "?", "?", "Paul" }, { "ab", "cd", "Paul" });
    check("Paul ab cd", { "Paul", "?" }, { "Paul", "ab" });
    check("a\u1FB7b", { "a", "?", "?", "?", "b" }, { "a", "\u1FB7", "\u1FB7", "\u1FB7", "b" });
    // the end of an unknown word looks like the next one
    check("\u01A2anna anna lives", { "?", "_anna", "_lives" }, { "\u01A2anna", "anna", "lives" });
    check("\u01A2anna, anna", { "?", "_,", "_anna" }, { "\u01A2anna", ",", "anna" });
    check("\u01A2\u4E2Danna", { "?", "_\u4E2D", "_anna" }, { "\u01A2", "\u4E2D", "anna" });
    // a word start that the text does not show
    check("\u01A2\u200Banna", { "?", "_anna" }, { "\u01A2\u200B", "anna" });
    // SentencePiece folding, a character the tokenizer dropped, blanks of any kind
    check("ＡＢＣ\u3000ﬁn", { "ABC", "fin" }, { "ＡＢＣ", "ﬁn" });
    check("a\u200B\u200Bbc  d\n\ne", { "a", "bc", "", "d", "\n", "e" }, { "a", "bc", "-", "d", "-", "e" });
    // byte-level tokens that split a character
    check("in Köln", { "in", " K", "\xC3", "\xB6", "ln" }, { "in", "K", "ö", "ö", "ln" });
    check("", { "^", "a" }, { "-", "-" });
    printf(failures ? "%d checks failed\n" : "all checks passed\n", failures);
    return failures != 0;
}

int main() {
    core_util::clean_exit(run());
}
