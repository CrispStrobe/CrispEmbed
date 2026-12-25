// Contract test of the diacritizer (src/diacritizer.h), without published
// weights: two tiny random models, one of each supported architecture, against
// PyTorch (tools/diacritics/make_fixture.py). Parity on the published models is
// measured with tools/diacritics/parity.py.
#include "core/clean_exit.h"
#include "core/greek_accents.h"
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

void set_gate(const char * value, const char * name = "CRISPEMBED_DIACRITIZER") {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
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
        if (!(flags & CRISPEMBED_DIACRITIZER_GREEK_SPELLING))
            check(l.output_length == l.input_length + 2 * l.added, "marks of a letter");
    }
    check(rebuilt + out.substr(at) == text, "the input can be rebuilt");
    if (letters) letters->assign(r.letters, r.letters + r.letter_count);
    crispembed_diacritizer_result_free(&r);
    check(!r.text && !r.letters, "a freed result is empty");
    crispembed_diacritizer_result_free(&r);
    return out;
}

struct word {
    std::string input, output;
    float certainty;
    std::vector<std::string> readings;
};

std::vector<word> read_words(crispembed_diacritizer * model, const std::string & text, uint32_t flags = 0,
                             float doubtful = 2.0f, uint32_t max_readings = 3) {
    crispembed_diacritizer_words r;
    const int status =
        crispembed_diacritizer_read_words(model, text.data(), text.size(), flags, doubtful, max_readings, &r);
    check(status == CRISPEMBED_DIACRITIZER_OK, "read_words " + text);
    if (status != CRISPEMBED_DIACRITIZER_OK) return {};
    const std::string marked(r.marked.text, r.marked.text_length);
    std::vector<crispembed_diacritizer_letter> letters;
    check(marked == restore(model, text, flags, &letters), "read_words marks like restore");
    check(letters.size() == r.marked.letter_count, "read_words has the letters");
    std::vector<word> out;
    size_t from = 0, to = 0, others = 0;
    for (size_t i = 0; i < r.word_count; ++i) {
        const auto & w = r.words[i];
        check(w.input_offset >= from && w.output_offset >= to, "words are in order");
        // Between words nothing changes.
        check(text.substr(from, w.input_offset - from) == marked.substr(to, w.output_offset - to), "between words");
        from = w.input_offset + w.input_length;
        to = w.output_offset + w.output_length;
        check(w.certainty >= 0.0f && w.certainty <= 1.0f, "certainty of a word");
        check(w.reading_count <= (w.certainty < doubtful ? max_readings : 0), "how many readings");
        out.push_back({ text.substr(w.input_offset, w.input_length),
                        marked.substr(w.output_offset, w.output_length),
                        w.certainty,
                        {} });
        size_t at = w.reading_offset;
        for (uint32_t k = 0; k < w.reading_count; ++k) {
            const std::string other(r.readings + at);
            at += other.size() + 1;
            check(other != out.back().output, "another reading is another");
            check(std::find(out.back().readings.begin(), out.back().readings.end(), other) == out.back().readings.end(),
                  "a reading comes once");
            out.back().readings.push_back(other);
            ++others;
        }
        check(at <= r.readings_length || w.reading_count == 0, "readings are inside");
    }
    check(text.substr(from) == marked.substr(to), "after the last word");
    check(max_readings == 0 || r.word_count == 0 || doubtful < 1.0f || others > 0, "there are other readings");
    crispembed_diacritizer_words_free(&r);
    check(!r.marked.text && !r.words && !r.readings, "freed words are empty");
    crispembed_diacritizer_words_free(&r);
    return out;
}

void words(crispembed_diacritizer * m, const std::string & text, const std::string & label) {
    size_t count = 0;
    for (const word & w : read_words(m, text)) {
        ++count;
        check(w.input.find_first_of(" .\n") == std::string::npos, label + "a word has no spaces");
        for (const auto & other : w.readings)
            check(without_marks(other) == without_marks(w.input), label + "other readings have the same letters");
        // A marked word is still one word.
        if (!w.readings.empty() && !w.output.empty())
            check(read_words(m, w.output, 0, 2.0f, 0).size() == 1, label + "one word");
    }
    check(count > 3, label + "words of the text");
    check(read_words(m, text, 0, 0.0f).size() == count, label + "words without doubts");
    check(read_words(m, "").empty() && read_words(m, " . ").empty(), label + "no words");
    // A letter that the model has no labels for does not end a word, but a digit does.
    const auto mixed = read_words(m, "a\xCE\xB2"
                                     "b a1b \xCE\xB2");
    check(mixed.size() == 3 &&
              mixed[0].input == "a\xCE\xB2"
                                "b" &&
              mixed[1].input == "a",
          label + "foreign letters");
    crispembed_diacritizer_words r;
    check(crispembed_diacritizer_read_words(m, "\xFF", 1, 0, 0.8f, 2, &r) == CRISPEMBED_DIACRITIZER_INPUT_ERROR &&
              !r.words && !r.marked.text,
          label + "words of invalid text");
    check(crispembed_diacritizer_read_words(m, "a", 1, 0, 0.8f, 2, nullptr) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
          label + "no room for words");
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
    check(restore(m, text, CRISPEMBED_DIACRITIZER_GREEK_SPELLING) == marked, label + "other languages have no grave");
    words(m, text, label);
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
    check(crispembed_diacritizer_restore(m, "a", 1, 4, &r) == CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT,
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

std::vector<uint32_t> code_points(const std::string & s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        size_t length = 0;
        core_nfc::decompose(core_bpe::utf8_decode_at(s, i, length), out);
        i += length;
    }
    return out;
}

std::string utf8(const std::vector<uint32_t> & text) {
    std::string out;
    for (const uint32_t c : text) core_bpe::utf8_encode(c, out);
    return out;
}

// The acute of the tiny model on alpha, omicron and eta. It knows no other letters.
void greek() {
    const uint32_t flag = CRISPEMBED_DIACRITIZER_GREEK_SPELLING;
    std::vector<unsigned char> bytes(std::begin(lstm_model), std::end(lstm_model));
    bytes = changed(changed(changed(bytes, number('a'), number(0x3B1)), number('b'), number(0x3BF)), number('c'),
                    number(0x3B7));
    // Models for Greek do not see a grave; this one has the cedilla in its place.
    bytes = changed(bytes, number(0x327), number(0x300));
    // A longer name of the language, which leaves the tensors aligned.
    const std::string key = "diacritizer.language", more = "grc-x-for-the-test-of-diacritizer.";
    const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
    check(at != bytes.end() && more.size() == 34, "the fixture has a language");
    if (at == bytes.end()) return;
    const size_t length = static_cast<size_t>(at - bytes.begin()) + key.size() + 4;
    bytes[length] = 34;
    bytes.erase(bytes.begin() + length + 8, bytes.begin() + length + 10);
    bytes.insert(bytes.begin() + length + 8, more.begin(), more.end());
    std::string error;
    auto * m = open(bytes, error);
    check(m != nullptr, "opens with Greek letters: " + error);
    if (!m) return;

    // a, o and h are vowels; t, d and e have no marks in this model.
    const auto greek_text = [](const std::string & s) {
        std::vector<uint32_t> out;
        for (const char c : s)
            out.push_back(c == 'a'   ? 0x3B1
                          : c == 'o' ? 0x3BF
                          : c == 'h' ? 0x3B7
                          : c == 't' ? 0x3C4
                          : c == 'd' ? 0x3B4
                          : c == 'e' ? 0x3B5
                                     : static_cast<unsigned char>(c));
        return utf8(out);
    };
    const std::string words = "ao ha. ohao ato aah ahoo, hao  aoh toto. ahho a hao oha oao";
    const std::string text = greek_text(words);
    const auto plain = code_points(restore(m, text)), out = code_points(restore(m, text, flag));
    check(plain.size() == out.size(), "Greek has the same marks");
    if (plain.size() != out.size()) return;
    int graves = 0, acutes = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        // Marks may stand in another order.
        size_t k = i + 1;
        while (k < out.size() && core_nfc::combining_class(out[k])) ++k;
        if (core_nfc::combining_class(out[i])) continue;
        auto a = std::vector<uint32_t>(out.begin() + i, out.begin() + k),
             b = std::vector<uint32_t>(plain.begin() + i, plain.begin() + k);
        const bool grave = std::count(a.begin(), a.end(), core_greek::grave) != 0;
        std::replace(a.begin(), a.end(), core_greek::grave, core_greek::acute);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        check(a == b, "only acutes turn");
        if (!std::count(a.begin(), a.end(), core_greek::acute)) continue;
        // The last vowel of a word, with only spaces before the next one.
        bool last = true, space = false;
        for (; k < out.size() && (out[k] == ' ' || !space) && last; ++k) {
            space |= out[k] == ' ';
            last = !core_greek::is_vowel(out[k]) && (space || core_greek::beta(out[k]) || out[k] >= 0x300);
        }
        const bool turns = last && space && k < out.size() && core_greek::is_letter(out[k]);
        check(grave == turns, "a grave stands before another word");
        ++(grave ? graves : acutes);
    }
    check(graves > 0 && acutes > 0, "the fixture has both accents");

    const std::string composed = restore(m, text, flag);
    check(composed == core_nfc::normalize(composed), "Greek is composed");
    check(restore(m, composed, flag) == composed, "composed letters are read");
    check(restore(m, utf8(out), flag) == utf8(out), "letters and marks apart stay so");

    // Other readings are Greek as well, and an accent moves instead of being doubled.
    size_t several = 0;
    for (const word & w : read_words(m, text, flag)) {
        const auto tones = [](const std::string & s) {
            const auto all = code_points(s);
            return std::count_if(all.begin(), all.end(), core_greek::is_tone);
        };
        for (const auto & other : w.readings) {
            check(other == core_nfc::normalize(other), "another reading is composed");
            check(tones(other) <= std::max<std::ptrdiff_t>(1, tones(w.output)), "another reading has one accent");
            several += tones(other) == 1 && tones(w.output) == 1;
        }
    }
    check(several > 0, "the accent stands elsewhere in another reading");
    check(read_words(m, greek_text("te d ao"), flag).size() == 1, "words without vowels have no readings");

    // Before an enclitic without an accent the acute stays; what is left of de is none.
    size_t found = 0;
    for (size_t i = 0; i + 2 <= words.size(); ++i) {
        const std::string word = words.substr(i, 2);
        if (word.find_first_not_of("aoh") != std::string::npos) continue;
        const auto has = [&](const std::string & after, uint32_t mark) {
            auto all = code_points(restore(m, greek_text(word) + " " + after + " " + greek_text("ao"), flag));
            all.resize(std::find(all.begin(), all.end(), uint32_t(' ')) - all.begin());
            return std::count(all.begin(), all.end(), mark);
        };
        const std::string te = greek_text("te"), d = greek_text("d") + "\xE2\x80\x99";
        check(has(te, core_greek::grave) == 0, "an enclitic keeps the acute");
        found += has(d, core_greek::grave);
    }
    check(found > 0, "a word that lost its vowel is a word");

    // Alpha with an acute, in one character: no other letter gets one.
    for (const std::string rest : { "o", "oh", "tao", "hoa" }) {
        const auto all = code_points(restore(m, "\xCE\xAC" + greek_text(rest), flag));
        check(std::count_if(all.begin(), all.end(), core_greek::is_tone) == 1, "one accent in a word");
        const std::string marked = greek_text("ot") + "\xCE\xAC" + greek_text(rest) + ".";
        check(restore(m, marked, flag | CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS) == marked,
              "a consonant does not end a marked word");
    }
    set_gate("0", "CRISPEMBED_DIACRITIZER_GREEK");
    check(restore(m, text, flag) == restore(m, text), "Greek spelling turned off");
    set_gate("1", "CRISPEMBED_DIACRITIZER_GREEK");
    crispembed_diacritizer_close(m);

    check(core_greek::spell(0x3B1, { 0x345, 0x301, 0x313 }) == std::vector<uint32_t>{ 0x1F84 }, "marks in order");
    check(core_greek::spell(0x3B1, { 0x301, 0x313, 0x323 }) == std::vector<uint32_t>{ 0x1F04, 0x323 }, "a dot below");
    check(core_greek::spell(0x3B1, { 0x301, 0x304 }) == std::vector<uint32_t>{ 0x1FB1, 0x301 }, "a long alpha");
}

} // namespace

static int crispembed_test_main() {
    check(crispembed_diacritizer_abi_version() == CRISPEMBED_DIACRITIZER_ABI_VERSION, "ABI version");
    check(!crispembed_diacritizer_open("missing.gguf", 1, nullptr, 0), "a missing file");
    check(!crispembed_diacritizer_open(nullptr, 1, nullptr, 0), "no path");
    crispembed_diacritizer_close(nullptr);
    crispembed_diacritizer_result_free(nullptr);
    crispembed_diacritizer_words_free(nullptr);
    model("lstm", lstm_model, lstm_ids, lstm_scores, lstm_text, lstm_marked);
    model("gru", gru_model, gru_ids, gru_scores, gru_text, gru_marked);
    existing_marks();
    greek();
    if (failures == 0) std::puts("ok");
    return failures == 0 ? 0 : 1;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
