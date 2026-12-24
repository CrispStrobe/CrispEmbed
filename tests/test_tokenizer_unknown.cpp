// Hermetic: runs of characters missing from a SentencePiece vocabulary, and the
// token strings of BPE vocabularies.

#include "core/bpe.h"
#include "core/clean_exit.h"
#include "tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

static void expect(const char * what, const std::vector<int> & got, const std::vector<int> & want) {
    if (got == want) return;
    failures++;
    fprintf(stderr, "FAILED %s:", what);
    for (int id : got) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n");
}

static std::vector<int> ids(const SentencePieceTokenizer & t, const char * text) {
    const embed_tokens e = t.encode(text);
    std::vector<int> out;
    for (size_t i = 0; i < e.ids.size() && e.attn_mask[i]; i++) out.push_back((int)e.ids[i]);
    return out;
}

static int run() {
    SentencePieceTokenizer spm;
    const std::vector<std::string> vocab = { "<s>", "<pad>", "</s>", "<unk>", "\u2581", "a", "b", "\u2581a" };
    spm.load(vocab, { 0, 0, 0, 0, -2, -3, -3, -2.5f }, 0, 2, 3, 1);
    // U+1FB7 has three bytes. HF gives a run of unknown characters one <unk>.
    spm.set_fuse_unk(true);
    expect("one unknown character", ids(spm, "a\u1FB7b"), { 0, 7, 3, 6, 2 });
    expect("a run", ids(spm, "a\u1FB7\u1FB7\u03B1b"), { 0, 7, 3, 6, 2 });
    expect("two runs", ids(spm, "\u1FB7 \u1FB7"), { 0, 4, 3, 4, 3, 2 });
    expect("known text", ids(spm, "a ab"), { 0, 7, 7, 6, 2 });
    spm.set_fuse_unk(false);
    expect("the former rule", ids(spm, "a\u1FB7b"), { 0, 7, 3, 3, 3, 6, 2 });
    expect("known text, former rule", ids(spm, "a ab"), { 0, 7, 7, 6, 2 });

    // A long piece whose beginnings are no pieces themselves
    SentencePieceTokenizer gaps;
    gaps.load({ "<s>", "<pad>", "</s>", "<unk>", "\u2581", "\u2581abcdef", "a", "\u03B1\u03B2\u03B3" },
              { 0, 0, 0, 0, -2, -1, -3, -1 }, 0, 2, 3, 1);
    expect("a piece behind a gap", ids(gaps, "abcdef a"), { 0, 5, 4, 6, 2 });
    expect("the same with two-byte letters", ids(gaps, "\u03B1\u03B2\u03B3a"), { 0, 4, 7, 6, 2 });
    core_prefix_filter::filter filter;
    std::vector<std::string> many;
    for (int i = 0; i < 5000; i++) many.push_back("piece " + std::to_string(i * 7919));
    filter.build(many);
    int missed = 0, extra = 0;
    for (int i = 0; i < 5000; i++) {
        core_prefix_filter::filter::cursor at, other;
        for (char c : many[i]) {
            at.read(c);
            missed += !filter.may_go_on(at);
        }
        missed += !filter.may_be_token(at);
        for (char c : "other " + std::to_string(i)) other.read(c);
        extra += filter.may_be_token(other);
    }

    BPETokenizer bpe;
    bpe.load({ "<s>", "</s>", "\u0120in", "\u00CE\u00B1" }, {}, 1, 0, -1);
    const auto check = [](bool ok, const char * what) {
        if (!ok) fprintf(stderr, "FAILED %s\n", what);
        failures += !ok;
    };
    check(missed == 0, "the prefix filter must not miss a token");
    check(extra < 1000, "the prefix filter must tell most other strings");
    check(bpe.token_str(2) == "\u0120in", "BPE entry as stored");
    check(core_bpe::unicode_to_bytes(bpe.token_str(2)) == " in", "BPE leading blank");
    check(core_bpe::unicode_to_bytes(bpe.token_str(3)) == "\u03B1", "BPE bytes");
    check(bpe.token_str(-1).empty() && bpe.token_str(4).empty(), "BPE id out of range");
    printf(failures ? "%d checks failed\n" : "all checks passed\n", failures);
    return failures != 0;
}

int main() {
    core_util::clean_exit(run());
}
