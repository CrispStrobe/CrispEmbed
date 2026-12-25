// diacritizer.h — adds vowel points and accents to unmarked text (C ABI).
//
// A character tagger: every letter gets one label per head, and a label stands
// for a set of combining marks. The letters are never generated, so they cannot
// change: removing the added marks gives back the input byte for byte. Marks
// that are already there stay, and predictions have to agree with them.
//
// The runtime knows no language. Vocabulary, normalisation, windows and labels
// come from the GGUF file (docs/diacritizer-format.md), written by
// models/convert-diacritizer-to-gguf.py for Nakdimon 2 (Hebrew) and Ichkil 0.3
// (Arabic).
#ifndef CRISPEMBED_DIACRITIZER_H
#define CRISPEMBED_DIACRITIZER_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(CRISPEMBED_SHARED)
#if defined(CRISPEMBED_BUILD)
#define CRISPEMBED_DIACRITIZER_API __declspec(dllexport)
#else
#define CRISPEMBED_DIACRITIZER_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define CRISPEMBED_DIACRITIZER_API __attribute__((visibility("default")))
#else
#define CRISPEMBED_DIACRITIZER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CRISPEMBED_DIACRITIZER_ABI_VERSION 1

typedef struct crispembed_diacritizer crispembed_diacritizer;

enum crispembed_diacritizer_status {
    CRISPEMBED_DIACRITIZER_OK = 0,
    CRISPEMBED_DIACRITIZER_INVALID_ARGUMENT = 1,
    // The text is not valid UTF-8.
    CRISPEMBED_DIACRITIZER_INPUT_ERROR = 2,
    CRISPEMBED_DIACRITIZER_RUNTIME_ERROR = 3
};

enum crispembed_diacritizer_flags {
    // Leaves words alone that already have a mark the model knows. Without it
    // such words are completed.
    CRISPEMBED_DIACRITIZER_SKIP_MARKED_WORDS = 1,
    // Models for Ancient Greek (language grc) only; others ignore it. Greek as
    // it is printed: an acute on the last syllable is a grave before another
    // word, letters that the text has with marks are read, a word gets no second
    // accent, and what changes is in composed form (NFC). Without it the
    // model's marks are only appended. CRISPEMBED_DIACRITIZER_GREEK=0 turns it off.
    CRISPEMBED_DIACRITIZER_GREEK_SPELLING = 2
};

// One letter that the model labelled. Offsets and lengths count bytes and cover
// the letter with the marks directly after it.
typedef struct crispembed_diacritizer_letter {
    uint32_t input_offset;
    uint32_t input_length;
    uint32_t output_offset;
    uint32_t output_length;
    // Probability of the chosen labels, multiplied over the heads. It has not
    // been calibrated.
    float probability;
    // How many marks were added. With GREEK_SPELLING, letter and marks may be one
    // character.
    uint32_t added;
} crispembed_diacritizer_letter;

typedef struct crispembed_diacritizer_result {
    char * text; // NUL-terminated UTF-8
    size_t text_length;
    crispembed_diacritizer_letter * letters;
    size_t letter_count;
} crispembed_diacritizer_result;

CRISPEMBED_DIACRITIZER_API uint32_t crispembed_diacritizer_abi_version(void);

// Opens a model. One thread is best for most uses: more save less than half of the
// time, and ggml waits busily, so on a computer that has other work they can take
// dozens of times as long. Returns null on failure, with a NUL-terminated reason in error
// when error_capacity is not zero. CRISPEMBED_DIACRITIZER=0 turns the service off.
CRISPEMBED_DIACRITIZER_API crispembed_diacritizer * crispembed_diacritizer_open(const char * model_path, int n_threads,
                                                                                char * error, size_t error_capacity);
CRISPEMBED_DIACRITIZER_API void crispembed_diacritizer_close(crispembed_diacritizer * model);

// ISO 639 code of the language, such as "he". Valid until the model is closed.
CRISPEMBED_DIACRITIZER_API const char * crispembed_diacritizer_language(const crispembed_diacritizer * model);

// Adds marks to length bytes of text. A context must not be used by two threads
// at once. Release the result with crispembed_diacritizer_result_free, also
// after an error.
CRISPEMBED_DIACRITIZER_API int crispembed_diacritizer_restore(crispembed_diacritizer * model, const char * text,
                                                              size_t length, uint32_t flags,
                                                              crispembed_diacritizer_result * result);
CRISPEMBED_DIACRITIZER_API void crispembed_diacritizer_result_free(crispembed_diacritizer_result * result);

// A word with a letter that the model has marks for. Offsets and lengths count
// bytes, and the output is marked.text below.
typedef struct crispembed_diacritizer_word {
    uint32_t input_offset;
    uint32_t input_length;
    uint32_t output_offset;
    uint32_t output_length;
    // Probability of the choice where the model is least sure, among the choices
    // that agree with the marks in the text. This tells wrong words better than
    // the product over the letters (docs/diacritics.md).
    float certainty;
    // Other readings of the word, the likeliest first: so many NUL-terminated
    // strings, one directly after the other, from readings + reading_offset.
    uint32_t reading_offset;
    uint32_t reading_count;
} crispembed_diacritizer_word;

typedef struct crispembed_diacritizer_words {
    crispembed_diacritizer_result marked;
    crispembed_diacritizer_word * words;
    size_t word_count;
    char * readings;
    size_t readings_length;
} crispembed_diacritizer_words;

// Like restore, and tells how sure the model is of each word. Words with a
// certainty below doubtful get up to max_readings other readings. In these, one
// letter has other marks, or in Greek the accent stands elsewhere. A good value
// for doubtful is 0.8. Release the result with crispembed_diacritizer_words_free,
// also after an error.
CRISPEMBED_DIACRITIZER_API int crispembed_diacritizer_read_words(crispembed_diacritizer * model, const char * text,
                                                                 size_t length, uint32_t flags, float doubtful,
                                                                 uint32_t max_readings,
                                                                 crispembed_diacritizer_words * result);
CRISPEMBED_DIACRITIZER_API void crispembed_diacritizer_words_free(crispembed_diacritizer_words * result);

// For comparisons with the original: number of labels of all heads together,
// and the raw scores of one sequence, row by row (count * labels values).
CRISPEMBED_DIACRITIZER_API size_t crispembed_diacritizer_label_count(const crispembed_diacritizer * model);
CRISPEMBED_DIACRITIZER_API int crispembed_diacritizer_scores(crispembed_diacritizer * model, const int32_t * ids,
                                                             size_t count, float * scores, size_t scores_capacity);

#ifdef __cplusplus
}
#endif

#endif // CRISPEMBED_DIACRITIZER_H
