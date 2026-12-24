// Contract test of the diacritizer (src/diacritizer.h), without published
// weights: two tiny random models, one of each supported architecture, against
// PyTorch (tools/diacritics/make_fixture.py). Parity on the published models is
// measured with tools/diacritics/parity.py.
#include "core/clean_exit.h"
#include "diacritizer.h"
#include "diacritizer_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void set_gate(const char * value) {
#ifdef _WIN32
    _putenv_s("CRISPEMBED_DIACRITIZER", value);
#else
    setenv("CRISPEMBED_DIACRITIZER", value, 1);
#endif
}

const char * const path = "test-diacritizer.gguf";

crispembed_diacritizer * open(const std::vector<unsigned char> & bytes, std::string & error, int threads = 1) {
    std::FILE * f = std::fopen(path, "wb");
    if (!f) std::abort();
    if (!bytes.empty()) std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    char message[256];
    auto * model = crispembed_diacritizer_open(path, threads, message, sizeof message);
    error = message;
    std::remove(path);
    return model;
}

// Replaces text of the same length, wherever it is.
std::vector<unsigned char> changed(std::vector<unsigned char> bytes, const std::string & from, const std::string & to) {
    bool found = false;
    for (size_t i = 0; i + from.size() <= bytes.size(); ++i)
        if (std::memcmp(&bytes[i], from.data(), from.size()) == 0) {
            std::memcpy(&bytes[i], to.data(), to.size());
            found = true;
        }
    check(found && from.size() == to.size(), "the fixture has " + from);
    return bytes;
}

// Replaces one of the 32-bit numbers after `name`: a value, or the type of a tensor.
std::vector<unsigned char> with_number(std::vector<unsigned char> bytes, const std::string & name, size_t offset,
                                       uint32_t value) {
    const auto at = std::search(bytes.begin(), bytes.end(), name.begin(), name.end());
    check(at != bytes.end(), "the fixture has " + name);
    if (at != bytes.end()) std::memcpy(&*at + name.size() + offset, &value, sizeof value);
    return bytes;
}

// A code point of the lists in the metadata.
std::string number(uint32_t value) {
    return std::string(reinterpret_cast<const char *>(&value), sizeof value);
}

std::string without_marks(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (static_cast<unsigned char>(s[i]) == 0xCC)
            ++i;
        else
            out += s[i];
    }
    return out;
}

std::string restore(crispembed_diacritizer * model, const std::string & text, uint32_t flags = 0,
                    std::vector<crispembed_diacritizer_letter> * letters = nullptr) {
    crispembed_diacritizer_result r;
    const int status = crispembed_diacritizer_restore(model, text.data(), text.size(), flags, &r);
    check(status == CRISPEMBED_DIACRITIZER_OK, "restore " + text);
    if (status != CRISPEMBED_DIACRITIZER_OK) return "";
    const std::string out(r.text, r.text_length);
    check(r.text[r.text_length] == '\0', "the text ends with a zero");
    // The table describes every change: the input can be rebuilt from it.
    std::string rebuilt;
    size_t at = 0;
    for (size_t i = 0; i < r.letter_count; ++i) {
        const auto & l = r.letters[i];
        check(l.output_offset >= at && l.output_offset + l.output_length <= out.size(), "letters are in order");
        rebuilt += out.substr(at, l.output_offset - at);
        check(rebuilt.size() == l.input_offset, "offsets of a letter");
        rebuilt += text.substr(l.input_offset, l.input_length);
        at = l.output_offset + l.output_length;
        check(l.probability > 0.0f && l.probability <= 1.0f, "probability of a letter");
        check(l.output_length == l.input_length + 2 * l.added, "marks of a letter");
    }
    check(rebuilt + out.substr(at) == text, "the input can be rebuilt");
    if (letters) letters->assign(r.letters, r.letters + r.letter_count);
    crispembed_diacritizer_result_free(&r);
    check(!r.text && !r.letters, "a freed result is empty");
    crispembed_diacritizer_result_free(&r);
    return out;
}

template <size_t N, size_t I, size_t S>
void model(const char * name, const unsigned char (&data)[N], const int32_t (&ids)[I], const float (&expected)[S],
           const std::string & text, const std::string & marked) {
    const std::string label = std::string(name) + ": ";
    const std::vector<unsigned char> bytes(data, data + N);
    std::string error;
    auto * m = open(bytes, error);
    check(m && error.empty(), label + "opens " + error);
    if (!m) return;
    check(std::strcmp(crispembed_diacritizer_language(m), "xx") == 0, label + "language");
    check(crispembed_diacritizer_label_count(m) == S / I, label + "labels");

    std::vector<float> scores(S);
    check(crispembed_diacritizer_scores(m, ids, I, scores.data(), S) == CRISPEMBED_DIACRITIZER_OK, label + "scores");
    float largest = 0.0f;
    for (size_t i = 0; i < S; ++i) largest = std::max(largest, std::fabs(scores[i] - expected[i]));
    std::printf("%s: largest difference from PyTorch %g\n", name, largest);
    check(largest < 1e-5f, label + "scores are those of PyTorch");
    check(crispembed_diacritizer_scores(m, ids, I, scores.data(), S - 1) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "room for the scores");
    const int32_t outside[] = { 6 };
    check(crispembed_diacritizer_scores(m, outside, 1, scores.data(), S) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "unknown character number");

    check(restore(m, text) == marked, label + "marks of a long text");
    check(without_marks(marked) == text, label + "the fixture has the same letters");
    check(restore(m, marked) == marked, label + "a marked text stays the same");
    check(restore(m, "").empty(), label + "empty text");
    check(restore(m, "\n .\t") == "\n .\t", label + "text without letters");
    const std::string zero("ab\0ca", 5);
    check(without_marks(restore(m, zero)) == zero, label + "a zero is a character");
    const std::string foreign = "\xCC\x81 \xCC\xA3"
                                "xyz \xF0\x9F\x99\x82";
    check(restore(m, foreign) == foreign, label + "marks without a letter, and foreign letters");

    // Every combination of marks that is there stays, in its place.
    for (const std::string mark : { "\xCC\x81", "\xCC\x88", "\xCC\xA3", "\xCC\xA7", "\xCC\x82", "\xCC\x81\xCC\x88" }) {
        const std::string some = "ab" + mark + "c ca" + mark + " b";
        std::string out = restore(m, some);
        for (size_t at = 0, i = 0; i < mark.size(); i += 2) {
            at = out.find(mark.substr(i, 2), at);
            check(at != std::string::npos, label + "a mark that was there is kept");
        }
        out = restore(m, some, CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS);
        const bool known = mark != "\xCC\x82" && (mark != "\xCC\xA7" || std::string(name) == "gru");
        if (known)
            check(out.rfind("ab" + mark + "c ca" + mark + " b", 0) == 0, label + "words with marks are left alone");
    }

    crispembed_diacritizer_result r;
    for (const std::string bad : { "a\xFF", "\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "b\xCC", "\xE0\x80\x80" })
        check(crispembed_diacritizer_restore(m, bad.data(), bad.size(), 0, &r) == CRISPEMBED_DIACRITIZER_INPUT_ERROR &&
                  !r.text,
              label + "invalid UTF-8");
    check(crispembed_diacritizer_restore(m, "a", 1, 2, &r) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "unknown flag");
    check(crispembed_diacritizer_restore(nullptr, "a", 1, 0, &r) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "no model");
    check(crispembed_diacritizer_restore(m, nullptr, 1, 0, &r) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "no text");
    crispembed_diacritizer_close(m);

    if (auto * more = open(bytes, error, 4)) {
        check(restore(more, text) == marked, label + "marks with four threads");
        crispembed_diacritizer_close(more);
    } else {
        check(false, label + "opens with four threads");
    }

    for (size_t size : { size_t(0), size_t(3), N / 4, N / 2, N - 32 })
        check(!open({ data, data + size }, error) && !error.empty(), label + "a file that was cut off");
    check(!open(changed(bytes, "embed.weight", "embed.wrong!"), error) && !error.empty(), label + "a missing tensor");
    check(!open(changed(bytes, "rnn.1.bwd.wh", "rnn.1.bwd.wz"), error) && !error.empty(), label + "a missing matrix");
    check(!open(changed(bytes, "diacritizer.window", "diacritizer.w_ndow"), error) && !error.empty(),
          label + "no window");
    set_gate("0");
    check(!open(bytes, error) && error.find("CRISPEMBED_DIACRITIZER") != std::string::npos, label + "turned off");
    set_gate("1");
}

// Existing marks that a model knows under another name, or whose letter is written in parts.
void existing_marks() {
    const std::vector<unsigned char> lstm(std::begin(lstm_model), std::end(lstm_model));
    const std::string acute = "\xCC\x81", words = "ab cab bca. acb bac cba abc aab bcc";
    std::string error;
    // The acute of the model becomes `mark`, and the joiner another mark that it does not know.
    const auto renamed = [&](const std::string & mark, uint32_t mark_number, uint32_t other) {
        auto bytes = changed(changed(lstm, acute, mark), number(0x301), number(mark_number));
        return open(changed(bytes, number(0x200D), number(other)), error);
    };
    const auto each_added = [&](crispembed_diacritizer * m, const std::string & mark, const auto & use) {
        int found = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const std::string head = words.substr(0, i + 1), tail = words.substr(i + 1);
            std::vector<crispembed_diacritizer_letter> letters;
            const std::string out = restore(m, words, 0, &letters);
            for (const auto & l : letters)
                if (l.input_offset == i &&
                    out.substr(l.output_offset, l.output_length).find(mark) != std::string::npos) {
                    ++found;
                    use(head, tail);
                }
        }
        check(found > 0, "the fixture adds the mark");
    };
    const auto count = [](const std::string & s, const std::string & part) {
        size_t n = 0;
        for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) ++n;
        return n;
    };

    const std::string holam = "\xD6\xB9", haser = "\xD6\xBA", dagesh = "\xD6\xBC", rafe = "\xD6\xBF";
    if (auto * m = renamed(holam, 0x5B9, 0x5BA)) {
        const size_t all = count(restore(m, words), holam);
        each_added(m, holam, [&](const std::string & head, const std::string & tail) {
            check(count(restore(m, head + haser + tail), holam) == all - 1, "holam haser is a holam");
        });
        const std::string marked = "ab" + haser + "c";
        check(restore(m, marked, CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS) == marked, "holam haser marks a word");
        crispembed_diacritizer_close(m);
    } else {
        check(false, "opens with holam: " + error);
    }
    if (auto * m = renamed(dagesh, 0x5BC, 0x5BF)) {
        const size_t all = count(restore(m, words), dagesh);
        each_added(m, dagesh, [&](const std::string & head, const std::string & tail) {
            check(count(restore(m, head + rafe + tail), dagesh) == all - 1, "no dagesh beside rafe");
        });
        crispembed_diacritizer_close(m);
    } else {
        check(false, "opens with dagesh: " + error);
    }

    // The vocabulary has a letter with breve in place of c. A dot below comes before the breve.
    const std::string breve = "\xCC\x86", dot = "\xCC\xA3";
    auto bytes = changed(changed(lstm, number(0x200D), number(0x306)), number('c'), number(0x103));
    if (auto * m = open(bytes, error)) {
        for (const std::string around : { "b", "ab", "ba", "bab", "aa" }) {
            std::string parts = restore(m, around + "a" + dot + breve + around);
            std::string whole = restore(m, around + "\xC4\x83" + dot + around);
            const size_t at = parts.find(breve), letter = whole.find("\xC4\x83");
            check(at != std::string::npos && letter != std::string::npos, "the letter with breve stays");
            if (at == std::string::npos || letter == std::string::npos) continue;
            check(parts.erase(at, 2) == whole.replace(letter, 2, "a"), "a letter in parts is the whole letter");
        }
        crispembed_diacritizer_close(m);
    } else {
        check(false, "opens with breve: " + error);
    }

    check(!open(with_number(lstm, "diacritizer.unknown_id", 4, 0xFFFFFFFFu), error) && !error.empty(),
          "an unknown character with a negative number");
    for (uint32_t type : { 26u, 36u }) // i32 and one that this ggml does not have
        check(!open(with_number(lstm, "rnn.0.fwd.wx", 4 + 2 * 8, type), error) && !error.empty(),
              "a matrix of whole numbers");
}

} // namespace

static int crispembed_test_main() {
    check(crispembed_diacritizer_abi_version() == CRISPEMBED_DIACRITIZER_ABI_VERSION, "ABI version");
    check(!crispembed_diacritizer_open("missing.gguf", 1, nullptr, 0), "a missing file");
    check(!crispembed_diacritizer_open(nullptr, 1, nullptr, 0), "no path");
    crispembed_diacritizer_close(nullptr);
    crispembed_diacritizer_result_free(nullptr);
    model("lstm", lstm_model, lstm_ids, lstm_scores, lstm_text, lstm_marked);
    model("gru", gru_model, gru_ids, gru_scores, gru_text, gru_marked);
    existing_marks();
    if (failures == 0) std::puts("ok");
    return failures == 0 ? 0 : 1;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
