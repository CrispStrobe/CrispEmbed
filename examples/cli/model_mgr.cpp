// model_mgr.cpp — Auto-download model manager for CrispEmbed.

#include "model_mgr.h"

#include "crispembed.h"    // crispembed_accept_biometric_use
#include "core/env_gate.h" // core_env::on
#include "core/env_value.h"
#include "core/license_gate.h"
#include "model_hashes.h" // model_pinned_sha256 (generated)

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <cctype>
#include <string>
#include <vector>
#include <sys/stat.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#define mkdir(p, m) _mkdir(p)
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

namespace crispembed_mgr {

namespace {

bool download_supported() {
#if defined(__EMSCRIPTEN__)
    return false;
#elif defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return false;
#else
    return true;
#endif
}

// --- SHA-256 -------------------------------------------------------------
//
// Self-contained rather than shelling out to shasum/sha256sum/certutil: the
// three disagree on flags and output format across the platforms we ship, and
// an integrity check that silently degrades to "tool not found" is worse than
// none. FIPS 180-4, streaming so a multi-GB GGUF never lands in memory.

struct sha256_state {
    uint32_t h[8] = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint64_t total_bits = 0;
    uint8_t buf[64] = {};
    size_t buf_len = 0;
};

inline uint32_t sha_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_compress(sha256_state & s, const uint8_t * block) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) | ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3];
    uint32_t e = s.h[4], f = s.h[5], g = s.h[6], hh = s.h[7];

    for (int i = 0; i < 64; i++) {
        const uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
        const uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        hh = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    s.h[0] += a;
    s.h[1] += b;
    s.h[2] += c;
    s.h[3] += d;
    s.h[4] += e;
    s.h[5] += f;
    s.h[6] += g;
    s.h[7] += hh;
}

void sha256_update(sha256_state & s, const uint8_t * data, size_t len) {
    s.total_bits += (uint64_t)len * 8;
    while (len > 0) {
        const size_t take = std::min(len, sizeof(s.buf) - s.buf_len);
        memcpy(s.buf + s.buf_len, data, take);
        s.buf_len += take;
        data += take;
        len -= take;
        if (s.buf_len == sizeof(s.buf)) {
            sha256_compress(s, s.buf);
            s.buf_len = 0;
        }
    }
}

std::string sha256_finish(sha256_state & s) {
    // Pad in place rather than via sha256_update(), which would fold the
    // padding into total_bits and corrupt the length field.
    const uint64_t bits = s.total_bits;

    s.buf[s.buf_len++] = 0x80;
    if (s.buf_len > 56) {
        memset(s.buf + s.buf_len, 0, 64 - s.buf_len);
        sha256_compress(s, s.buf);
        s.buf_len = 0;
    }
    memset(s.buf + s.buf_len, 0, 56 - s.buf_len);
    for (int i = 0; i < 8; i++) s.buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_compress(s, s.buf);

    char out[65];
    for (int i = 0; i < 8; i++) snprintf(out + i * 8, 9, "%08x", s.h[i]);
    return std::string(out, 64);
}

// Lowercase hex digest of a file, or "" when it cannot be read.
std::string sha256_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return "";

    sha256_state s;
    std::vector<uint8_t> chunk(1 << 20);
    for (;;) {
        const size_t n = fread(chunk.data(), 1, chunk.size(), f);
        if (n > 0) sha256_update(s, chunk.data(), n);
        if (n < chunk.size()) break;
    }
    const bool ok = ferror(f) == 0;
    fclose(f);
    if (!ok) return "";
    return sha256_finish(s);
}

bool url_is_https(const std::string & url) {
    return url.rfind("https://", 0) == 0;
}

bool unpinned_downloads_allowed() {
    const char * env = std::getenv("CRISPEMBED_ALLOW_UNPINNED_MODEL");
    return env && *env && strcmp(env, "0") != 0;
}

bool g_offline = false; // set_offline(); env gates are read on each query

// HF_HUB_OFFLINE follows huggingface_hub's own parsing (1/true/yes/on, any
// case), so a value that library treats as "off" ("false", "no") is off here
// too — core_env::on would read "false" as ON.
bool hf_hub_offline_env() {
    const char * e = std::getenv("HF_HUB_OFFLINE");
    if (!e || !*e) return false;
    std::string v(e);
    for (char & c : v) c = (char)std::tolower((unsigned char)c);
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

} // namespace

void set_offline(bool offline_mode) {
    g_offline = offline_mode;
}

bool offline() {
    return g_offline || core_env::on("CRISPEMBED_OFFLINE") || hf_hub_offline_env();
}

struct ModelEntry {
    const char * name;
    const char * filename;
    const char * url;
    const char * desc;
    const char * approx_size;
    const char * license;        // SPDX-style tag from the upstream model
                                 // card (NOT from the cstr/* re-host).
                                 // Verified by tests/check_registry_licenses.py.
    const char * model_card_url; // upstream HuggingFace model card
    // Scripts the model's recognition dictionary can actually emit, scanned
    // from the shipped GGUF by tools/scan_model_languages.py. Empty means
    // "not scanned", never "no coverage" — only OCR recognizers carry it.
    //
    // Coverage is NECESSARY BUT NOT SUFFICIENT for quality: kana in the dict
    // says the model CAN emit kana, not that it reads Japanese well. Zero
    // coverage is the sufficient direction, and that is what this field is
    // for: ppocrv6-tiny-rec has no kana at all and used to fail silently on
    // Japanese (issue #44). Evidence tiers live in docs/LANGUAGES.md.
    const char * languages;

    // Optional second file installed into the SAME cache directory as
    // `filename`. Vision-language backends keep the vision tower in an
    // `mmproj-*.gguf` sibling and find it by scanning the model's own
    // directory, so registering the LLM alone would install something that
    // cannot load. Both files are pinned: tools/fetch_model_hashes.py scans
    // every resolve-URL in this array, so a companion URL is covered without
    // any change to the generator.
    //
    // Names and order mirror CrispASR's `src/crispasr_model_registry.cpp`,
    // which has carried the same three fields for moonshine's tokenizer.bin,
    // kokoro's voice GGUF and the TTS codec companions — same concept, so the
    // two registries should read the same.
    //
    // Trailing fields, so the ~600 existing entries — which stop at `license`
    // or `model_card_url` — value-initialise these to nullptr and need no edit.
    const char * companion_file;
    const char * companion_url;
    const char * companion_size; // NULL falls back to approx_size
};

// Nomic Embed v1.5 and v2. The published v2 files are called "nomic-v2-moe-*.gguf", without the
// "embed", and a model passed as a file is looked up by that name.
// CRISPEMBED_NOMIC_V2_PREFIX=0 leaves those files without a prefix, as before.
static bool is_nomic_embed(const char * model) {
    if (strstr(model, "nomic-embed")) return true;
    return strstr(model, "nomic-v2") && !core_env::explicitly_off("CRISPEMBED_NOMIC_V2_PREFIX");
}

// Prompt prefixes for models that need them for optimal retrieval.
// query_prefix() returns the prefix to prepend to queries.
// passage_prefix() returns the prefix to prepend to passages/documents.
static const char * query_prefix(const char * model) {
    if (!model) return nullptr;
    // BGE models
    if (strstr(model, "bge-") && !strstr(model, "reranker") && !strstr(model, "m3"))
        return "Represent this sentence for searching relevant passages: ";
    // E5 models
    if (strstr(model, "-e5-")) return "query: ";
    // Snowflake Arctic Embed. v2.0 (l-v2 / m-v2) ships prompts.query = "query: ";
    // v1 (xs / m / l) ships the BGE-style instruction. Documents take no prefix
    // in either generation, so passage_prefix() stays silent for arctic.
    if (strstr(model, "arctic-embed")) {
        if (strstr(model, "-v2")) return "query: ";
        return "Represent this sentence for searching relevant passages: ";
    }
    // Nomic
    if (is_nomic_embed(model)) return "search_query: ";
    // Jina v5
    if (strstr(model, "jina-v5")) return "Query: ";
    // MOST Embed DE (SentenceTransformers prompts.query)
    if (strstr(model, "most-embed-de")) return "query: ";
    // F2LLM-v2 — instruction-style prompt, verbatim from the family's
    // config_sentence_transformers.json "query" prompt (the trailing newline
    // before "Query: " is load-bearing: it is a distinct token, and dropping
    // it measurably moves the embedding). Documents get NO prefix.
    if (strstr(model, "f2llm-v2"))
        return "Instruct: Given a question, retrieve passages that can help answer the question.\nQuery: ";
    // LFM2.5 Embedding / ColBERT
    if (strstr(model, "lfm2-embed") || strstr(model, "lfm2.5-embed") || strstr(model, "lfm2-colbert") ||
        strstr(model, "lfm2.5-colbert"))
        return "query: ";
    return nullptr;
}

static const char * passage_prefix(const char * model) {
    if (!model) return nullptr;
    // E5 models
    if (strstr(model, "-e5-")) return "passage: ";
    // MOST Embed DE (SentenceTransformers prompts.document)
    if (strstr(model, "most-embed-de")) return "passage: ";
    // Nomic
    if (is_nomic_embed(model)) return "search_document: ";
    // Jina v5
    if (strstr(model, "jina-v5")) return "Passage: ";
    // LFM2.5 Embedding / ColBERT
    if (strstr(model, "lfm2-embed") || strstr(model, "lfm2.5-embed") || strstr(model, "lfm2-colbert") ||
        strstr(model, "lfm2.5-colbert"))
        return "document: ";
    return nullptr;
}

static const ModelEntry k_registry[] = {
    // CrispNLP compact POS taggers. Use --nlp LANG with the matching language.
    { "nlp-ar-v3", "ar_v3_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "ar_v3_md-q8_0.gguf",
      "CrispNLP v3 compact Arabic POS, entities and parsing (Q8_0)", "10.1 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-ar-v3-tafsir", "ar_v3_tafsir-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/f6149b46a98e797c736fdaca165c133b1f2ba4a2/"
      "arabic-tafsir/ar_v3_tafsir-mixed.gguf",
      "CrispNLP v3 Quranic Arabic POS (mixed)", "14.0 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-ar-v3-tafsir-encoder", "ar_v3_tafsir-encoder-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/37aa8c6bb3e5b745f17bc8a626c0e55a4aced3a6/"
      "arabic-tafsir-encoder/ar_v3_tafsir-encoder-mixed.gguf",
      "CrispNLP v3 contextual Quranic Arabic POS (mixed)", "14.0 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-fa-v3", "fa_v3_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "fa_v3_md-q8_0.gguf",
      "CrispNLP v3 compact Persian POS, entities and parsing (Q8_0)", "9.4 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3-biblical", "he_v3_biblical-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/a63f88828904e1e6f10325caf844c6f6d5e92772/"
      "hebrew-biblical/he_v3_biblical-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew POS (Q8_0)", "9.3 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3-biblical-clitics", "he_v3_biblical-clitics-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/8e6f759c7c38dbd937db371765fded995a007165/"
      "hebrew-biblical-clitics/he_v3_biblical-clitics-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew clitics and STEPBible names (Q8_0)", "11 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-clitics" },
    { "nlp-he-v3-biblical-expanded", "he_v3_biblical-expanded-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/81ff1d3c7c0d7964764e12e9c94fc7b253d7240e/"
      "hebrew-biblical-expanded/he_v3_biblical-expanded-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew expanded POS and STEPBible names (Q8_0)", "11 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-expanded" },
    { "nlp-he-v3-biblical-library-names", "he_v3_biblical-library-names-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/411f3f9bb15480503872024e84037224106a1ba0/"
      "hebrew-biblical-library-names/he_v3_biblical-library-names-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew POS, 31 books with STEPBible names (Q8_0)", "11 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-library-names" },
    { "nlp-he-v3-biblical-library", "he_v3_biblical-library-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/e5bacdab0d2fed429e0c82daaf8306572384284b/"
      "hebrew-biblical-library/he_v3_biblical-library-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew POS, 31 books (Q8_0)", "10.9 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3-biblical-broader", "he_v3_biblical-broader-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/a650cade6273683fc816c88e1c17a358e48e4afc/"
      "hebrew-biblical-broader/he_v3_biblical-broader-q8_0.gguf",
      "CrispNLP v3 Biblical Hebrew POS, broader books (Q8_0)", "9.3 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3-distilled", "he_v3_distilled-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/"
      "distilled/he_v3_distilled-q8_0.gguf",
      "CrispNLP v3 Hebrew distilled POS (Q8_0)", "9.3 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-fa-v3-distilled", "fa_v3_distilled-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/"
      "distilled/fa_v3_distilled-q8_0.gguf",
      "CrispNLP v3 Persian distilled POS (Q8_0)", "9.4 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3-distilled", "la_v3_distilled-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/"
      "distilled/la_v3_distilled-q8_0.gguf",
      "CrispNLP v3 Latin distilled POS (Q8_0)", "6.1 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3-editions", "la_v3_editions-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/6f53dfbb99ba641626c99b7a3376b06e192d132a/"
      "latin-editions/la_v3_editions-q8_0.gguf",
      "CrispNLP v3 Latin charters and chronicles POS (Q8_0)", "6.1 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3-editions-mixed", "la_v3_editions-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/6f53dfbb99ba641626c99b7a3376b06e192d132a/"
      "latin-editions/la_v3_editions-mixed.gguf",
      "CrispNLP v3 Latin charters and chronicles POS (mixed Q8/F16)", "6.2 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-ar-v3-distilled", "ar_v3_distilled-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/"
      "distilled/ar_v3_distilled-q8_0.gguf",
      "CrispNLP v3 Arabic distilled POS (Q8_0)", "13.0 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3-distilled-mixed", "la_v3_distilled-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/"
      "distilled/la_v3_distilled-mixed.gguf",
      "CrispNLP v3 Latin distilled POS (mixed Q8/F16)", "6.2 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-ar-v3-continued", "ar_v3_continued-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/534282385c96b41eda3925255e86c92f7f6634fc/"
      "followup/ar_v3_continued-q8_0.gguf",
      "CrispNLP v3 Arabic continued POS training (Q8_0)", "13.0 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-grc-v3-weighted", "grc_v3_weighted-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/6690e0e112cf4228cfba96f6346f5df3ed1d8814/"
      "greek-loss/grc_v3_weighted-q8_0.gguf",
      "CrispNLP v3 Ancient Greek weighted POS (Q8_0)", "6.7 MB", "mit", "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-grc-v3-expanded", "grc_v3_expanded-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/b077e72a6a20e0814ed8a4982213e0e1cd4d6127/"
      "refinement/grc_v3_expanded-q8_0.gguf",
      "CrispNLP v3 Ancient Greek with expanded training (Q8_0)", "6.7 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-grc-v3-expanded-mixed", "grc_v3_expanded-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/b077e72a6a20e0814ed8a4982213e0e1cd4d6127/"
      "refinement/grc_v3_expanded-mixed.gguf",
      "CrispNLP v3 Ancient Greek with expanded training (mixed Q8/F16)", "6.8 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3-components", "he_v3_components-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/b077e72a6a20e0814ed8a4982213e0e1cd4d6127/"
      "refinement/he_v3_components-q8_0.gguf",
      "CrispNLP v3 Hebrew with component supervision (Q8_0)", "9.3 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-grc-v3", "grc_v3_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "grc_v3_md-q8_0.gguf",
      "CrispNLP v3 compact Ancient Greek POS, entities and parsing (Q8_0)", "5.6 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-he-v3", "he_v3_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "he_v3_md-q8_0.gguf",
      "CrispNLP v3 compact Hebrew POS, entities and parsing (Q8_0)", "9.3 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3-mixed", "la_v3_md-mixed.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "la_v3_md-mixed.gguf",
      "CrispNLP v3 compact Latin POS, entities and parsing (mixed Q8/F16)", "6.2 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    { "nlp-la-v3", "la_v3_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispNLP-GGUF/resolve/87678f0c067aca28ae0e8730777e9a775290ea35/"
      "la_v3_md-q8_0.gguf",
      "CrispNLP v3 compact Latin POS, entities and parsing (Q8_0)", "6.1 MB", "mit",
      "https://huggingface.co/cstr/CrispNLP-GGUF" },
    // Corpus-trained Arabic heads. See docs/arabic-training.md.
    { "ar-v2-sm-f32", "ar_v2_sm-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_sm-f32.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f32)", "4.0 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-sm-f16", "ar_v2_sm-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_sm-f16.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f16)", "2.0 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-sm-q8_0", "ar_v2_sm-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_sm-q8_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q8_0)", "1.1 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-sm-q4_0", "ar_v2_sm-q4_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_sm-q4_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q4_0)", "586 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-md-f32", "ar_v2_md-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_md-f32.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f32)", "12.2 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-md-f16", "ar_v2_md-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_md-f16.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f16)", "6.1 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-md-q8_0", "ar_v2_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_md-q8_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q8_0)", "3.2 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-md-q4_0", "ar_v2_md-q4_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_md-q4_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q4_0)", "1.8 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-lg-f32", "ar_v2_lg-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_lg-f32.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f32)", "24.6 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-lg-f16", "ar_v2_lg-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_lg-f16.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (f16)", "12.3 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-lg-q8_0", "ar_v2_lg-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_lg-q8_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q8_0)", "6.5 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-v2-lg-q4_0", "ar_v2_lg-q4_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/1d345ce2ce33caa2e0407d26381e6e536f4e35df/"
      "ar_v2_lg-q4_0.gguf",
      "CrispArabic v2 surface tagging, entities and parsing (q4_0)", "3.5 MB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    // Experimental Arabic NLP heads. See docs/arabic-nlp.md for accuracy limits.
    { "ar-core-sm-f32", "ar_core_sm-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_sm-f32.gguf",
      "CrispArabic experimental surface-token heads (f32)", "140 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-sm-f16", "ar_core_sm-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_sm-f16.gguf",
      "CrispArabic experimental surface-token heads (f16)", "70 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-sm-q8_0", "ar_core_sm-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_sm-q8_0.gguf",
      "CrispArabic experimental surface-token heads (q8_0)", "38 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-sm-q4_k", "ar_core_sm-q4_k.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_sm-q4_k.gguf",
      "CrispArabic experimental surface-token heads (q4_k)", "20 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-md-f32", "ar_core_md-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_md-f32.gguf",
      "CrispArabic experimental surface-token heads (f32)", "443 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-md-f16", "ar_core_md-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_md-f16.gguf",
      "CrispArabic experimental surface-token heads (f16)", "222 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-md-q8_0", "ar_core_md-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_md-q8_0.gguf",
      "CrispArabic experimental surface-token heads (q8_0)", "118 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-md-q4_k", "ar_core_md-q4_k.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_md-q4_k.gguf",
      "CrispArabic experimental surface-token heads (q4_k)", "72 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-lg-f32", "ar_core_lg-f32.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_lg-f32.gguf",
      "CrispArabic experimental surface-token heads (f32)", "960 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-lg-f16", "ar_core_lg-f16.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_lg-f16.gguf",
      "CrispArabic experimental surface-token heads (f16)", "480 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-lg-q8_0", "ar_core_lg-q8_0.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_lg-q8_0.gguf",
      "CrispArabic experimental surface-token heads (q8_0)", "256 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "ar-core-lg-q4_k", "ar_core_lg-q4_k.gguf",
      "https://huggingface.co/cstr/CrispArabic-GGUF/resolve/192061afe17e17893450e14dc17910299bd55737/"
      "ar_core_lg-q4_k.gguf",
      "CrispArabic experimental surface-token heads (q4_k)", "136 KB", "mit",
      "https://huggingface.co/cstr/CrispArabic-GGUF" },
    { "all-MiniLM-L6-v2", "all-MiniLM-L6-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" },
    { "all-MiniLM-L6-v2-q4k", "all-MiniLM-L6-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2-q4_k-imatrix.gguf",
      "BERT 384d English (Q4_K+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" },
    { "all-MiniLM-L6-v2-iq4xs", "all-MiniLM-L6-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" },
    { "all-MiniLM-L6-v2-q8", "all-MiniLM-L6-v2-q8_0.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2-q8_0.gguf",
      "BERT 384d English (Q8_0)", "25 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" },

    { "gte-small", "gte-small-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-small-GGUF/resolve/main/gte-small-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "mit", "https://huggingface.co/thenlper/gte-small" },
    { "gte-small-q4k", "gte-small-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/gte-small-GGUF/resolve/main/gte-small-q4_k-imatrix.gguf",
      "BERT 384d English (Q4_K+imatrix)", "25 MB", "mit", "https://huggingface.co/thenlper/gte-small" },
    { "gte-small-iq4xs", "gte-small-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-small-GGUF/resolve/main/gte-small-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "mit", "https://huggingface.co/thenlper/gte-small" },
    { "gte-small-q8", "gte-small-q8_0.gguf",
      "https://huggingface.co/cstr/gte-small-GGUF/resolve/main/gte-small-q8_0.gguf", "BERT 384d English (Q8_0)",
      "36 MB", "mit", "https://huggingface.co/thenlper/gte-small" },

    { "arctic-embed-xs", "arctic-embed-xs-iq4_xs.gguf",
      "https://huggingface.co/cstr/arctic-embed-xs-GGUF/resolve/main/arctic-embed-xs-iq4_xs.gguf",
      "BERT 384d CLS English (IQ4_XS+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-xs" },
    { "arctic-embed-xs-q4k", "arctic-embed-xs-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/arctic-embed-xs-GGUF/resolve/main/arctic-embed-xs-q4_k-imatrix.gguf",
      "BERT 384d CLS English (Q4_K+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-xs" },
    { "arctic-embed-xs-iq4xs", "arctic-embed-xs-iq4_xs.gguf",
      "https://huggingface.co/cstr/arctic-embed-xs-GGUF/resolve/main/arctic-embed-xs-iq4_xs.gguf",
      "BERT 384d CLS English (IQ4_XS+imatrix)", "19 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-xs" },
    { "arctic-embed-xs-q8", "arctic-embed-xs-q8_0.gguf",
      "https://huggingface.co/cstr/arctic-embed-xs-GGUF/resolve/main/arctic-embed-xs-q8_0.gguf",
      "BERT 384d CLS English (Q8_0)", "25 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-xs" },

    { "multilingual-e5-small", "multilingual-e5-small-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-iq4_xs.gguf",
      "XLM-R 384d multilingual (IQ4_XS+imatrix)", "121 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-small" },
    { "multilingual-e5-small-q4k", "multilingual-e5-small-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-q4_k-imatrix.gguf",
      "XLM-R 384d multilingual (Q4_K+imatrix)", "121 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-small" },
    { "multilingual-e5-small-iq4xs", "multilingual-e5-small-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-iq4_xs.gguf",
      "XLM-R 384d multilingual (IQ4_XS+imatrix)", "121 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-small" },
    { "multilingual-e5-small-q8", "multilingual-e5-small-q8_0.gguf",
      "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-q8_0.gguf",
      "XLM-R 384d multilingual (Q8_0)", "132 MB", "mit", "https://huggingface.co/intfloat/multilingual-e5-small" },

    { "pixie-rune-v1", "pixie-rune-v1-iq4_xs.gguf",
      "https://huggingface.co/cstr/pixie-rune-v1-GGUF/resolve/main/pixie-rune-v1-iq4_xs.gguf",
      "XLM-R 1024d 74-lang CLS (IQ4_XS+imatrix)", "449 MB", "apache-2.0",
      "https://huggingface.co/telepix/PIXIE-Rune-v1.0" },
    { "pixie-rune-v1-q4k", "pixie-rune-v1-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/pixie-rune-v1-GGUF/resolve/main/pixie-rune-v1-q4_k-imatrix.gguf",
      "XLM-R 1024d 74-lang CLS (Q4_K+imatrix)", "459 MB", "apache-2.0",
      "https://huggingface.co/telepix/PIXIE-Rune-v1.0" },
    { "pixie-rune-v1-iq4xs", "pixie-rune-v1-iq4_xs.gguf",
      "https://huggingface.co/cstr/pixie-rune-v1-GGUF/resolve/main/pixie-rune-v1-iq4_xs.gguf",
      "XLM-R 1024d 74-lang CLS (IQ4_XS+imatrix)", "449 MB", "apache-2.0",
      "https://huggingface.co/telepix/PIXIE-Rune-v1.0" },
    { "pixie-rune-v1-q8", "pixie-rune-v1-q8_0.gguf",
      "https://huggingface.co/cstr/pixie-rune-v1-GGUF/resolve/main/pixie-rune-v1-q8_0.gguf",
      "XLM-R 1024d 74-lang CLS (Q8_0)", "610 MB", "apache-2.0", "https://huggingface.co/telepix/PIXIE-Rune-v1.0" },

    { "arctic-embed-l-v2", "arctic-embed-l-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/arctic-embed-l-v2-GGUF/resolve/main/arctic-embed-l-v2-iq4_xs.gguf",
      "XLM-R 1024d CLS English (IQ4_XS+imatrix)", "449 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0" },
    { "arctic-embed-l-v2-q4k", "arctic-embed-l-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/arctic-embed-l-v2-GGUF/resolve/main/arctic-embed-l-v2-q4_k-imatrix.gguf",
      "XLM-R 1024d CLS English (Q4_K+imatrix)", "459 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0" },
    { "arctic-embed-l-v2-iq4xs", "arctic-embed-l-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/arctic-embed-l-v2-GGUF/resolve/main/arctic-embed-l-v2-iq4_xs.gguf",
      "XLM-R 1024d CLS English (IQ4_XS+imatrix)", "449 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0" },
    { "arctic-embed-l-v2-q8", "arctic-embed-l-v2-q8_0.gguf",
      "https://huggingface.co/cstr/arctic-embed-l-v2-GGUF/resolve/main/arctic-embed-l-v2-q8_0.gguf",
      "XLM-R 1024d CLS English (Q8_0)", "610 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0" },

    // Arctic Embed M v2.0 is GTE v1.5 (RoPE + GeGLU + post-LN), NOT the XLM-R
    // backbone its l-v2 sibling uses; only the SentencePiece vocab is shared.
    // Default stays Q8_0. An imatrix HAS now been calibrated (PLAN.md T19-E3,
    // 134 German/English/query-prompt/newline texts). Over 65 held-out texts vs
    // the F32 base: Q8_0 min 0.9994 / mean 0.9996; Q4_K 0.9466/0.9584, and
    // +imatrix only 0.9480/0.9614. **IQ4_XS+imatrix is the one to reach for
    // below Q8_0** — 0.9667/0.9757 AND smaller (270 vs 274 MB); -iq4xs serves
    // it. Q4_K's weak showing has a known cause: the imatrix reaches only 36 of
    // the 73 quantized tensors here, because the runtime pre-merges q/k/v into
    // one UNNAMED tensor (crispembed.cpp:799-832), so the collector files its
    // statistics under ggml's auto name and every attn.{q,k,v}.weight is
    // quantized without importance. Fixing that naming is the lever.
    { "arctic-embed-m-v2", "arctic-embed-m-v2-q8_0.gguf",
      "https://huggingface.co/cstr/arctic-embed-m-v2-GGUF/resolve/main/arctic-embed-m-v2-q8_0.gguf",
      "GTE-v1.5 768d CLS multilingual (Q8_0)", "315 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0" },
    { "arctic-embed-m-v2-q8", "arctic-embed-m-v2-q8_0.gguf",
      "https://huggingface.co/cstr/arctic-embed-m-v2-GGUF/resolve/main/arctic-embed-m-v2-q8_0.gguf",
      "GTE-v1.5 768d CLS multilingual (Q8_0)", "315 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0" },
    // G3 (post-F7b): both sub-Q8 aliases re-pinned to the -f7 re-quants built
    // with real q/k/v importance. Kaggle x86 A/B + local Metal/CPU cross-check
    // (2026-08-05): q4_k+imatrix mean .9614→.9937, iq4_xs .9757→.9867 vs
    // full-precision gold; backend delta ≤0.002. Old artifacts remain on HF.
    { "arctic-embed-m-v2-q4k", "arctic-embed-m-v2-q4_k-imatrix-f7.gguf",
      "https://huggingface.co/cstr/arctic-embed-m-v2-GGUF/resolve/main/arctic-embed-m-v2-q4_k-imatrix-f7.gguf",
      "GTE-v1.5 768d CLS multilingual (Q4_K+imatrix)", "261 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0" },
    { "arctic-embed-m-v2-iq4xs", "arctic-embed-m-v2-iq4_xs-f7.gguf",
      "https://huggingface.co/cstr/arctic-embed-m-v2-GGUF/resolve/main/arctic-embed-m-v2-iq4_xs-f7.gguf",
      "GTE-v1.5 768d CLS multilingual (IQ4_XS+imatrix)", "258 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0" },

    { "octen-0.6b", "octen-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-0.6b-GGUF/resolve/main/octen-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d multilingual (Q4_K+imatrix)", "419 MB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-0.6B" },
    { "octen-0.6b-q4k", "octen-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-0.6b-GGUF/resolve/main/octen-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d multilingual (Q4_K+imatrix)", "419 MB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-0.6B" },
    { "octen-0.6b-iq4xs", "octen-0.6b-iq4_xs.gguf",
      "https://huggingface.co/cstr/octen-0.6b-GGUF/resolve/main/octen-0.6b-iq4_xs.gguf",
      "Qwen3 1024d multilingual (IQ4_XS+imatrix)", "405 MB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-0.6B" },
    { "octen-0.6b-q8", "octen-0.6b-q8_0.gguf",
      "https://huggingface.co/cstr/octen-0.6b-GGUF/resolve/main/octen-0.6b-q8_0.gguf",
      "Qwen3 1024d multilingual (Q8_0)", "639 MB", "apache-2.0", "https://huggingface.co/Octen/Octen-Embedding-0.6B" },

    { "octen-4b", "octen-4b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-4b-GGUF/resolve/main/octen-4b-q4_k-imatrix.gguf",
      "Qwen3 2560d multilingual (Q4_K+imatrix)", "2.5 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-4B" },
    { "octen-4b-q4k", "octen-4b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-4b-GGUF/resolve/main/octen-4b-q4_k-imatrix.gguf",
      "Qwen3 2560d multilingual (Q4_K+imatrix)", "2.5 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-4B" },
    { "octen-4b-iq4xs", "octen-4b-iq4_xs.gguf",
      "https://huggingface.co/cstr/octen-4b-GGUF/resolve/main/octen-4b-iq4_xs.gguf",
      "Qwen3 2560d multilingual (IQ4_XS+imatrix)", "2.3 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-4B" },
    { "octen-4b-q8", "octen-4b-q8_0.gguf", "https://huggingface.co/cstr/octen-4b-GGUF/resolve/main/octen-4b-q8_0.gguf",
      "Qwen3 2560d multilingual (Q8_0)", "4.3 GB", "apache-2.0", "https://huggingface.co/Octen/Octen-Embedding-4B" },

    { "octen-8b", "octen-8b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-8b-GGUF/resolve/main/octen-8b-q4_k-imatrix.gguf",
      "Qwen3 4096d multilingual (Q4_K+imatrix)", "4.6 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-8B" },
    { "octen-8b-q4k", "octen-8b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/octen-8b-GGUF/resolve/main/octen-8b-q4_k-imatrix.gguf",
      "Qwen3 4096d multilingual (Q4_K+imatrix)", "4.6 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-8B" },
    { "octen-8b-iq4xs", "octen-8b-iq4_xs.gguf",
      "https://huggingface.co/cstr/octen-8b-GGUF/resolve/main/octen-8b-iq4_xs.gguf",
      "Qwen3 4096d multilingual (IQ4_XS+imatrix)", "4.4 GB", "apache-2.0",
      "https://huggingface.co/Octen/Octen-Embedding-8B" },
    { "octen-8b-q8", "octen-8b-q8_0.gguf", "https://huggingface.co/cstr/octen-8b-GGUF/resolve/main/octen-8b-q8_0.gguf",
      "Qwen3 4096d multilingual (Q8_0)", "8.0 GB", "apache-2.0", "https://huggingface.co/Octen/Octen-Embedding-8B" },

    // The 80M/160M/330M are all pruned from the 0.6B base. All three survive
    // Q8_0 far better than the 0.6B itself does (worst cosine vs the f32 HF
    // reference over 14 mixed German/English/code texts: 0.9996 / 0.9994 /
    // 0.9989, against 0.9909 for the 0.6B), so Q8_0 is the default for each.
    { "f2llm-v2-80m", "f2llm-v2-80m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-80m-GGUF/resolve/main/f2llm-v2-80m-q8_0.gguf",
      "Qwen3 320d multilingual (Q8_0)", "86 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-80M" },
    { "f2llm-v2-80m-q8", "f2llm-v2-80m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-80m-GGUF/resolve/main/f2llm-v2-80m-q8_0.gguf",
      "Qwen3 320d multilingual (Q8_0)", "86 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-80M" },
    { "f2llm-v2-80m-f16", "f2llm-v2-80m.gguf",
      "https://huggingface.co/cstr/f2llm-v2-80m-GGUF/resolve/main/f2llm-v2-80m.gguf", "Qwen3 320d multilingual (F16)",
      "250 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-80M" },
    // Sub-Q8 flavors, imatrix-calibrated (PLAN.md T19-E3). Over 65 held-out
    // texts vs the F16 base: Q4_K 0.9727 mean / 0.9499 min, +imatrix
    // 0.9767/0.9455 (mean up, min DOWN), IQ4_XS+imatrix 0.9812/0.9601 — better
    // on both and marginally smaller, so -iq4xs is the one to prefer here.
    { "f2llm-v2-80m-q4k", "f2llm-v2-80m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/f2llm-v2-80m-GGUF/resolve/main/f2llm-v2-80m-q4_k-imatrix.gguf",
      "Qwen3 320d multilingual (Q4_K+imatrix)", "71 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-80M" },
    { "f2llm-v2-80m-iq4xs", "f2llm-v2-80m-iq4_xs.gguf",
      "https://huggingface.co/cstr/f2llm-v2-80m-GGUF/resolve/main/f2llm-v2-80m-iq4_xs.gguf",
      "Qwen3 320d multilingual (IQ4_XS+imatrix)", "71 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-80M" },

    // Default = Q8_0. The 160M is pruned from the 0.6B base and is the best
    // sub-200M German embedder on MTEB(deu, v1); unlike the 0.6B it survives
    // Q8_0 essentially intact (worst cosine 0.9994 vs the f32 HF reference
    // over 14 mixed German/English/code texts, against 0.9909 for the 0.6B).
    { "f2llm-v2-160m", "f2llm-v2-160m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-160m-GGUF/resolve/main/f2llm-v2-160m-q8_0.gguf",
      "Qwen3 640d multilingual (Q8_0)", "166 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-160M" },
    { "f2llm-v2-160m-q8", "f2llm-v2-160m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-160m-GGUF/resolve/main/f2llm-v2-160m-q8_0.gguf",
      "Qwen3 640d multilingual (Q8_0)", "166 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-160M" },
    { "f2llm-v2-160m-f16", "f2llm-v2-160m.gguf",
      "https://huggingface.co/cstr/f2llm-v2-160m-GGUF/resolve/main/f2llm-v2-160m.gguf", "Qwen3 640d multilingual (F16)",
      "494 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-160M" },
    // imatrix-calibrated sub-Q8 flavors (PLAN.md T19-E3). Over 65 held-out
    // texts vs the F16 base, imatrix lifts Q4_K on BOTH tails here: mean
    // 0.9652 -> 0.9719, min 0.9331 -> 0.9495. IQ4_XS+imatrix is better again
    // (0.9766/0.9645) and slightly smaller. Q8_0's 0.9996 stays the default.
    { "f2llm-v2-160m-q4k", "f2llm-v2-160m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/f2llm-v2-160m-GGUF/resolve/main/f2llm-v2-160m-q4_k-imatrix.gguf",
      "Qwen3 640d multilingual (Q4_K+imatrix)", "137 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-160M" },
    { "f2llm-v2-160m-iq4xs", "f2llm-v2-160m-iq4_xs.gguf",
      "https://huggingface.co/cstr/f2llm-v2-160m-GGUF/resolve/main/f2llm-v2-160m-iq4_xs.gguf",
      "Qwen3 640d multilingual (IQ4_XS+imatrix)", "136 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-160M" },

    { "f2llm-v2-330m", "f2llm-v2-330m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-330m-GGUF/resolve/main/f2llm-v2-330m-q8_0.gguf",
      "Qwen3 896d multilingual (Q8_0)", "344 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-330M" },
    { "f2llm-v2-330m-q8", "f2llm-v2-330m-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-330m-GGUF/resolve/main/f2llm-v2-330m-q8_0.gguf",
      "Qwen3 896d multilingual (Q8_0)", "344 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-330M" },
    { "f2llm-v2-330m-f16", "f2llm-v2-330m.gguf",
      "https://huggingface.co/cstr/f2llm-v2-330m-GGUF/resolve/main/f2llm-v2-330m.gguf", "Qwen3 896d multilingual (F16)",
      "903 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-330M" },
    // imatrix-calibrated sub-Q8 flavors (PLAN.md T19-E3). This model degrades
    // fastest of the three pruned siblings at 4 bits and gains the most from
    // calibration: over 65 held-out texts vs the F16 base, Q4_K goes mean
    // 0.9230 -> 0.9501 and min 0.8840 -> 0.9179. IQ4_XS+imatrix is better still
    // (0.9619/0.9443) and smaller. Both stay well under Q8_0's 0.9992, default.
    { "f2llm-v2-330m-q4k", "f2llm-v2-330m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/f2llm-v2-330m-GGUF/resolve/main/f2llm-v2-330m-q4_k-imatrix.gguf",
      "Qwen3 896d multilingual (Q4_K+imatrix)", "250 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-330M" },
    { "f2llm-v2-330m-iq4xs", "f2llm-v2-330m-iq4_xs.gguf",
      "https://huggingface.co/cstr/f2llm-v2-330m-GGUF/resolve/main/f2llm-v2-330m-iq4_xs.gguf",
      "Qwen3 896d multilingual (IQ4_XS+imatrix)", "248 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-330M" },

    { "f2llm-v2-0.6b", "f2llm-v2-0.6b-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-0.6b-GGUF/resolve/main/f2llm-v2-0.6b-q8_0.gguf",
      "Qwen3 1024d multilingual (Q8_0)", "639 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B" },
    // Q4_K+imatrix alone is far below the Q4_K bar on this checkpoint (0.77 vs the
    // original; the same weights run as F16 matmuls score 0.78, so it is weight error,
    // not activation quantization). The mixed recipe keeps ffn_down at Q6_K and
    // attn_v plus blocks 25-27 at Q8_0: min cosine 0.9644 / mean 0.9762 against
    // sentence-transformers over the 78-text below-bar panel (tests/results/below-bar/).
    { "f2llm-v2-0.6b-q4k", "f2llm-v2-0.6b-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/f2llm-v2-0.6b-GGUF/resolve/c29299b73fe0e2135707e89c43badf3077cd38df/"
      "f2llm-v2-0.6b-q4_k-mixed.gguf",
      "Qwen3 1024d multilingual (Q4_K mixed: ffn_down Q6_K, attn_v + last 3 blocks Q8_0)", "454 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B" },
    // SUPERSEDED 2026-11-02 by f2llm-v2-0.6b-q4k (min cosine 0.769 vs the original, below
    // the 0.94 Q4_K bar). Kept downloadable and pinned for reproducibility only.
    { "f2llm-v2-0.6b-q4k-superseded", "f2llm-v2-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/f2llm-v2-0.6b-GGUF/resolve/main/f2llm-v2-0.6b-q4_k-imatrix.gguf",
      "SUPERSEDED: Qwen3 1024d multilingual (Q4_K+imatrix, below the Q4_K bar)", "419 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B" },
    { "f2llm-v2-0.6b-iq4xs", "f2llm-v2-0.6b-iq4_xs.gguf",
      "https://huggingface.co/cstr/f2llm-v2-0.6b-GGUF/resolve/main/f2llm-v2-0.6b-iq4_xs.gguf",
      "Qwen3 1024d multilingual (IQ4_XS+imatrix)", "405 MB", "apache-2.0",
      "https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B" },
    { "f2llm-v2-0.6b-q8", "f2llm-v2-0.6b-q8_0.gguf",
      "https://huggingface.co/cstr/f2llm-v2-0.6b-GGUF/resolve/main/f2llm-v2-0.6b-q8_0.gguf",
      "Qwen3 1024d multilingual (Q8_0)", "639 MB", "apache-2.0", "https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B" },

    // Ministral3 attention is especially quantization-sensitive here. The
    // compact default keeps q/k/v/o projections at Q8_0 and quantizes the
    // remaining eligible matrices to Q4_K; Q8_0 is available for maximum
    // parity. Both variants inherit the fine-tune's non-commercial license.
    { "most-embed-de", "most-embed-de-q4_k-attn-q8.gguf",
      "https://huggingface.co/cstr/most-embed-de-GGUF/resolve/main/most-embed-de-q4_k-attn-q8.gguf",
      "Ministral3 2048d German retrieval (Q4_K + Q8 attention)", "918 MB", "cc-by-nc-4.0",
      "https://huggingface.co/malteos/most-embed-de" },
    { "most-embed-de-q4k", "most-embed-de-q4_k-attn-q8.gguf",
      "https://huggingface.co/cstr/most-embed-de-GGUF/resolve/main/most-embed-de-q4_k-attn-q8.gguf",
      "Ministral3 2048d German retrieval (Q4_K + Q8 attention)", "918 MB", "cc-by-nc-4.0",
      "https://huggingface.co/malteos/most-embed-de" },
    { "most-embed-de-q8", "most-embed-de-q8_0.gguf",
      "https://huggingface.co/cstr/most-embed-de-GGUF/resolve/main/most-embed-de-q8_0.gguf",
      "Ministral3 2048d German retrieval (Q8_0)", "1.22 GB", "cc-by-nc-4.0",
      "https://huggingface.co/malteos/most-embed-de" },

    // Default = best flavor (Q4_K+imatrix, A/B winner). -q4k serves the imatrix
    // build (same size, strictly better); -iq4xs and -q8 select other flavors.
    { "jina-v5-nano", "jina-v5-nano-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/jina-v5-nano-GGUF/resolve/main/jina-v5-nano-q4_k-imatrix.gguf",
      "Qwen3 1024d compact (210M, Q4_K+imatrix)", "176 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-nano" },
    { "jina-v5-nano-q4k", "jina-v5-nano-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/jina-v5-nano-GGUF/resolve/main/jina-v5-nano-q4_k-imatrix.gguf",
      "Qwen3 1024d compact (210M, Q4_K+imatrix)", "176 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-nano" },
    { "jina-v5-nano-iq4xs", "jina-v5-nano-iq4_xs.gguf",
      "https://huggingface.co/cstr/jina-v5-nano-GGUF/resolve/main/jina-v5-nano-iq4_xs.gguf",
      "Qwen3 1024d compact (210M, IQ4_XS+imatrix)", "173 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-nano" },
    { "jina-v5-nano-q8", "jina-v5-nano-q8_0.gguf",
      "https://huggingface.co/cstr/jina-v5-nano-GGUF/resolve/main/jina-v5-nano-q8_0.gguf",
      "Qwen3 1024d compact (210M, Q8_0)", "233 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-nano" },

    { "jina-v5-small", "jina-v5-small-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/jina-v5-small-GGUF/resolve/main/jina-v5-small-q4_k-imatrix.gguf",
      "Qwen3 1024d multilingual (600M, Q4_K+imatrix)", "419 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-small" },
    { "jina-v5-small-q4k", "jina-v5-small-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/jina-v5-small-GGUF/resolve/main/jina-v5-small-q4_k-imatrix.gguf",
      "Qwen3 1024d multilingual (600M, Q4_K+imatrix)", "419 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-small" },
    { "jina-v5-small-iq4xs", "jina-v5-small-iq4_xs.gguf",
      "https://huggingface.co/cstr/jina-v5-small-GGUF/resolve/main/jina-v5-small-iq4_xs.gguf",
      "Qwen3 1024d multilingual (600M, IQ4_XS+imatrix)", "406 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-small" },
    { "jina-v5-small-q8", "jina-v5-small-q8_0.gguf",
      "https://huggingface.co/cstr/jina-v5-small-GGUF/resolve/main/jina-v5-small-q8_0.gguf",
      "Qwen3 1024d multilingual (600M, Q8_0)", "639 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-embeddings-v5-text-small" },

    { "harrier-0.6b", "harrier-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/harrier-0.6b-GGUF/resolve/main/harrier-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d SOTA (Q4_K+imatrix)", "419 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-0.6b" },
    { "harrier-0.6b-q4k", "harrier-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/harrier-0.6b-GGUF/resolve/main/harrier-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d SOTA (Q4_K+imatrix)", "419 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-0.6b" },
    { "harrier-0.6b-iq4xs", "harrier-0.6b-iq4_xs.gguf",
      "https://huggingface.co/cstr/harrier-0.6b-GGUF/resolve/main/harrier-0.6b-iq4_xs.gguf",
      "Qwen3 1024d SOTA (IQ4_XS+imatrix)", "405 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-0.6b" },
    { "harrier-0.6b-q8", "harrier-0.6b-q8_0.gguf",
      "https://huggingface.co/cstr/harrier-0.6b-GGUF/resolve/main/harrier-0.6b-q8_0.gguf", "Qwen3 1024d SOTA (Q8_0)",
      "639 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-0.6b" },

    { "harrier-270m", "harrier-270m-iq4_xs.gguf",
      "https://huggingface.co/cstr/harrier-270m-GGUF/resolve/main/harrier-270m-iq4_xs.gguf",
      "Gemma3 640d compact (IQ4_XS+imatrix)", "250 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-270m" },
    { "harrier-270m-q4k", "harrier-270m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/harrier-270m-GGUF/resolve/main/harrier-270m-q4_k-imatrix.gguf",
      "Gemma3 640d compact (Q4_K+imatrix)", "251 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-270m" },
    { "harrier-270m-iq4xs", "harrier-270m-iq4_xs.gguf",
      "https://huggingface.co/cstr/harrier-270m-GGUF/resolve/main/harrier-270m-iq4_xs.gguf",
      "Gemma3 640d compact (IQ4_XS+imatrix)", "250 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-270m" },
    { "harrier-270m-q8", "harrier-270m-q8_0.gguf",
      "https://huggingface.co/cstr/harrier-270m-GGUF/resolve/main/harrier-270m-q8_0.gguf", "Gemma3 640d compact (Q8_0)",
      "301 MB", "mit", "https://huggingface.co/microsoft/harrier-oss-v1-270m" },

    { "qwen3-embed-0.6b", "qwen3-embed-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-0.6b-GGUF/resolve/main/qwen3-embed-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d official (Q4_K+imatrix)", "419 MB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B" },
    { "qwen3-embed-0.6b-q4k", "qwen3-embed-0.6b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-0.6b-GGUF/resolve/main/qwen3-embed-0.6b-q4_k-imatrix.gguf",
      "Qwen3 1024d official (Q4_K+imatrix)", "419 MB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B" },
    { "qwen3-embed-0.6b-iq4xs", "qwen3-embed-0.6b-iq4_xs.gguf",
      "https://huggingface.co/cstr/qwen3-embed-0.6b-GGUF/resolve/main/qwen3-embed-0.6b-iq4_xs.gguf",
      "Qwen3 1024d official (IQ4_XS+imatrix)", "405 MB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B" },
    { "qwen3-embed-0.6b-q8", "qwen3-embed-0.6b-q8_0.gguf",
      "https://huggingface.co/cstr/qwen3-embed-0.6b-GGUF/resolve/main/qwen3-embed-0.6b-q8_0.gguf",
      "Qwen3 1024d official (Q8_0)", "639 MB", "apache-2.0", "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B" },

    { "qwen3-embed-4b", "qwen3-embed-4b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-4b-GGUF/resolve/main/qwen3-embed-4b-q4_k-imatrix.gguf",
      "Qwen3 2560d official (Q4_K+imatrix)", "2.5 GB", "apache-2.0", "https://huggingface.co/Qwen/Qwen3-Embedding-4B" },
    { "qwen3-embed-4b-q4k", "qwen3-embed-4b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-4b-GGUF/resolve/main/qwen3-embed-4b-q4_k-imatrix.gguf",
      "Qwen3 2560d official (Q4_K+imatrix)", "2.5 GB", "apache-2.0", "https://huggingface.co/Qwen/Qwen3-Embedding-4B" },
    { "qwen3-embed-4b-iq4xs", "qwen3-embed-4b-iq4_xs.gguf",
      "https://huggingface.co/cstr/qwen3-embed-4b-GGUF/resolve/main/qwen3-embed-4b-iq4_xs.gguf",
      "Qwen3 2560d official (IQ4_XS+imatrix)", "2.3 GB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-4B" },
    { "qwen3-embed-4b-q8", "qwen3-embed-4b-q8_0.gguf",
      "https://huggingface.co/cstr/qwen3-embed-4b-GGUF/resolve/main/qwen3-embed-4b-q8_0.gguf",
      "Qwen3 2560d official (Q8_0)", "4.3 GB", "apache-2.0", "https://huggingface.co/Qwen/Qwen3-Embedding-4B" },

    { "qwen3-embed-8b", "qwen3-embed-8b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-8b-GGUF/resolve/main/qwen3-embed-8b-q4_k-imatrix.gguf",
      "Qwen3 4096d official 8B (Q4_K+imatrix)", "4.6 GB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-8B" },
    { "qwen3-embed-8b-q4k", "qwen3-embed-8b-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/qwen3-embed-8b-GGUF/resolve/main/qwen3-embed-8b-q4_k-imatrix.gguf",
      "Qwen3 4096d official 8B (Q4_K+imatrix)", "4.6 GB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-8B" },
    { "qwen3-embed-8b-iq4xs", "qwen3-embed-8b-iq4_xs.gguf",
      "https://huggingface.co/cstr/qwen3-embed-8b-GGUF/resolve/main/qwen3-embed-8b-iq4_xs.gguf",
      "Qwen3 4096d official 8B (IQ4_XS+imatrix)", "4.4 GB", "apache-2.0",
      "https://huggingface.co/Qwen/Qwen3-Embedding-8B" },
    { "qwen3-embed-8b-q8", "qwen3-embed-8b-q8_0.gguf",
      "https://huggingface.co/cstr/qwen3-embed-8b-GGUF/resolve/main/qwen3-embed-8b-q8_0.gguf",
      "Qwen3 4096d official 8B (Q8_0)", "8.0 GB", "apache-2.0", "https://huggingface.co/Qwen/Qwen3-Embedding-8B" },

    // BidirLM-Omni — bidirectional Qwen3 (text) + Whisper-shape audio tower (cross-modal).
    // Two repos: -textonly is the smaller text-only variant; without suffix includes audio.
    { "bidirlm-omni-2.5b", "bidirlm-omni-2.5b-q8_0.gguf",
      "https://huggingface.co/cstr/bidirlm-omni-2.5b-GGUF/resolve/main/bidirlm-omni-2.5b-q8_0.gguf",
      "Qwen3-Bidirectional 2048d 90+langs text+audio (2.5B)", "3.1 GB", "apache-2.0",
      "https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding" },
    { "bidirlm-omni-2.5b-mm", "bidirlm-omni-2.5b-q4_k-imatrix-multimodal.gguf",
      "https://huggingface.co/cstr/bidirlm-omni-2.5b-GGUF/resolve/main/bidirlm-omni-2.5b-q4_k-imatrix-multimodal.gguf",
      "BidirLM-Omni 2.5B (Q4_K, MULTIMODAL imatrix: text +0.036 / image +0.007 / audio ~0 cos)", "1.6 GB", "apache-2.0",
      "https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding" },
    { "bidirlm-omni-2.5b-textonly", "bidirlm-omni-2.5b-textonly-q8_0.gguf",
      "https://huggingface.co/cstr/bidirlm-omni-2.5b-textonly-GGUF/resolve/main/bidirlm-omni-2.5b-textonly-q8_0.gguf",
      "Qwen3-Bidirectional 2048d text-only (2.5B)", "1834 MB", "apache-2.0",
      "https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding" },
    { "bidirlm-omni-2.5b-textonly-q4k", "bidirlm-omni-2.5b-textonly-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bidirlm-omni-2.5b-textonly-GGUF/resolve/main/"
      "bidirlm-omni-2.5b-textonly-q4_k-imatrix.gguf",
      "BidirLM-Omni 2.5B text-only (Q4_K+imatrix — cos 0.948, size option; q8 for quality)", "1.1 GB", "apache-2.0",
      "https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding" },

    // --- RAG-critical models (Phase 3) ---

    { "bge-small-en-v1.5", "bge-small-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/bge-small-en-v1.5-GGUF/resolve/main/bge-small-en-v1.5-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "mit", "https://huggingface.co/BAAI/bge-small-en-v1.5" },
    { "bge-small-en-v1.5-q4k", "bge-small-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bge-small-en-v1.5-GGUF/resolve/main/bge-small-en-v1.5-q4_k-imatrix.gguf",
      "BERT 384d English (Q4_K+imatrix)", "25 MB", "mit", "https://huggingface.co/BAAI/bge-small-en-v1.5" },
    { "bge-small-en-v1.5-iq4xs", "bge-small-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/bge-small-en-v1.5-GGUF/resolve/main/bge-small-en-v1.5-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "mit", "https://huggingface.co/BAAI/bge-small-en-v1.5" },
    { "bge-small-en-v1.5-q8", "bge-small-en-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/bge-small-en-v1.5-GGUF/resolve/main/bge-small-en-v1.5-q8_0.gguf",
      "BERT 384d English (Q8_0)", "36 MB", "mit", "https://huggingface.co/BAAI/bge-small-en-v1.5" },

    { "bge-base-en-v1.5", "bge-base-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/bge-base-en-v1.5-GGUF/resolve/main/bge-base-en-v1.5-iq4_xs.gguf",
      "BERT 768d English (IQ4_XS+imatrix)", "72 MB", "mit", "https://huggingface.co/BAAI/bge-base-en-v1.5" },
    { "bge-base-en-v1.5-q4k", "bge-base-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bge-base-en-v1.5-GGUF/resolve/main/bge-base-en-v1.5-q4_k-imatrix.gguf",
      "BERT 768d English (Q4_K+imatrix)", "74 MB", "mit", "https://huggingface.co/BAAI/bge-base-en-v1.5" },
    { "bge-base-en-v1.5-iq4xs", "bge-base-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/bge-base-en-v1.5-GGUF/resolve/main/bge-base-en-v1.5-iq4_xs.gguf",
      "BERT 768d English (IQ4_XS+imatrix)", "72 MB", "mit", "https://huggingface.co/BAAI/bge-base-en-v1.5" },
    { "bge-base-en-v1.5-q8", "bge-base-en-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/bge-base-en-v1.5-GGUF/resolve/main/bge-base-en-v1.5-q8_0.gguf",
      "BERT 768d English (Q8_0)", "117 MB", "mit", "https://huggingface.co/BAAI/bge-base-en-v1.5" },

    { "bge-large-en-v1.5", "bge-large-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bge-large-en-v1.5-GGUF/resolve/main/bge-large-en-v1.5-q4_k-imatrix.gguf",
      "BERT 1024d English (Q4_K+imatrix)", "206 MB", "mit", "https://huggingface.co/BAAI/bge-large-en-v1.5" },
    { "bge-large-en-v1.5-q4k", "bge-large-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bge-large-en-v1.5-GGUF/resolve/main/bge-large-en-v1.5-q4_k-imatrix.gguf",
      "BERT 1024d English (Q4_K+imatrix)", "206 MB", "mit", "https://huggingface.co/BAAI/bge-large-en-v1.5" },
    { "bge-large-en-v1.5-iq4xs", "bge-large-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/bge-large-en-v1.5-GGUF/resolve/main/bge-large-en-v1.5-iq4_xs.gguf",
      "BERT 1024d English (IQ4_XS+imatrix)", "196 MB", "mit", "https://huggingface.co/BAAI/bge-large-en-v1.5" },
    { "bge-large-en-v1.5-q8", "bge-large-en-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/bge-large-en-v1.5-GGUF/resolve/main/bge-large-en-v1.5-q8_0.gguf",
      "BERT 1024d English (Q8_0)", "358 MB", "mit", "https://huggingface.co/BAAI/bge-large-en-v1.5" },

    { "nomic-embed-text-v1.5", "nomic-embed-text-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5-q8_0.gguf",
      "BERT 768d 8K context Matryoshka (Q8_0)", "146 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5" },
    { "nomic-embed-text-v1.5-q4k", "nomic-embed-text-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5-q4_k-imatrix.gguf",
      "BERT 768d 8K context Matryoshka (Q4_K+imatrix)", "89 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5" },
    { "nomic-embed-text-v1.5-iq4xs", "nomic-embed-text-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5-iq4_xs.gguf",
      "BERT 768d 8K context Matryoshka (IQ4_XS+imatrix)", "86 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5" },
    { "nomic-embed-text-v1.5-q8", "nomic-embed-text-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5-q8_0.gguf",
      "BERT 768d 8K context Matryoshka (Q8_0)", "146 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5" },

    { "nomic-embed-text-v2-moe", "nomic-v2-moe-iq4_xs.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v2-moe-GGUF/resolve/main/nomic-v2-moe-iq4_xs.gguf",
      "NomicBERT MoE 768d 8-expert top-2 (IQ4_XS+imatrix)", "360 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe" },
    { "nomic-embed-text-v2-moe-q4k", "nomic-v2-moe-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v2-moe-GGUF/resolve/main/nomic-v2-moe-q4_k-imatrix.gguf",
      "NomicBERT MoE 768d 8-expert top-2 (Q4_K+imatrix)", "369 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe" },
    { "nomic-embed-text-v2-moe-iq4xs", "nomic-v2-moe-iq4_xs.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v2-moe-GGUF/resolve/main/nomic-v2-moe-iq4_xs.gguf",
      "NomicBERT MoE 768d 8-expert top-2 (IQ4_XS+imatrix)", "360 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe" },
    { "nomic-embed-text-v2-moe-q8", "nomic-v2-moe-q8_0.gguf",
      "https://huggingface.co/cstr/nomic-embed-text-v2-moe-GGUF/resolve/main/nomic-v2-moe-q8_0.gguf",
      "NomicBERT MoE 768d 8-expert top-2 (Q8_0)", "511 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe" },

    { "all-MiniLM-L12-v2", "all-MiniLM-L12-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L12-v2-GGUF/resolve/main/all-MiniLM-L12-v2-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2" },
    { "all-MiniLM-L12-v2-q4k", "all-MiniLM-L12-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L12-v2-GGUF/resolve/main/all-MiniLM-L12-v2-q4_k-imatrix.gguf",
      "BERT 384d English (Q4_K+imatrix)", "25 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2" },
    { "all-MiniLM-L12-v2-iq4xs", "all-MiniLM-L12-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L12-v2-GGUF/resolve/main/all-MiniLM-L12-v2-iq4_xs.gguf",
      "BERT 384d English (IQ4_XS+imatrix)", "25 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2" },
    { "all-MiniLM-L12-v2-q8", "all-MiniLM-L12-v2-q8_0.gguf",
      "https://huggingface.co/cstr/all-MiniLM-L12-v2-GGUF/resolve/main/all-MiniLM-L12-v2-q8_0.gguf",
      "BERT 384d English (Q8_0)", "36 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2" },

    { "paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-MiniLM-L12-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/paraphrase-multilingual-MiniLM-L12-v2-GGUF/resolve/main/"
      "paraphrase-multilingual-MiniLM-L12-v2-iq4_xs.gguf",
      "BERT 384d 50+ langs (118M, SentencePiece, mean-pool) (IQ4_XS+imatrix)", "120 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" },
    { "paraphrase-multilingual-MiniLM-L12-v2-iq4xs", "paraphrase-multilingual-MiniLM-L12-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/paraphrase-multilingual-MiniLM-L12-v2-GGUF/resolve/main/"
      "paraphrase-multilingual-MiniLM-L12-v2-iq4_xs.gguf",
      "BERT 384d 50+ langs (118M, SentencePiece, mean-pool) (IQ4_XS+imatrix)", "120 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" },
    { "paraphrase-multilingual-MiniLM-L12-v2-q4k", "paraphrase-multilingual-MiniLM-L12-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/paraphrase-multilingual-MiniLM-L12-v2-GGUF/resolve/main/"
      "paraphrase-multilingual-MiniLM-L12-v2-q4_k-imatrix.gguf",
      "BERT 384d 50+ langs (118M, SentencePiece, mean-pool) (Q4_K+imatrix)", "120 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" },
    { "paraphrase-multilingual-MiniLM-L12-v2-q8", "paraphrase-multilingual-MiniLM-L12-v2-q8_0.gguf",
      "https://huggingface.co/cstr/paraphrase-multilingual-MiniLM-L12-v2-GGUF/resolve/main/"
      "paraphrase-multilingual-MiniLM-L12-v2-q8_0.gguf",
      "BERT 384d 50+ langs (118M, SentencePiece, mean-pool) (Q8_0)", "131 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" },

    { "all-mpnet-base-v2", "all-mpnet-base-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/all-mpnet-base-v2-GGUF/resolve/main/all-mpnet-base-v2-q4_k-imatrix.gguf",
      "BERT 768d English (Q4_K+imatrix)", "74 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-mpnet-base-v2" },
    { "all-mpnet-base-v2-q4k", "all-mpnet-base-v2-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/all-mpnet-base-v2-GGUF/resolve/main/all-mpnet-base-v2-q4_k-imatrix.gguf",
      "BERT 768d English (Q4_K+imatrix)", "74 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-mpnet-base-v2" },
    { "all-mpnet-base-v2-iq4xs", "all-mpnet-base-v2-iq4_xs.gguf",
      "https://huggingface.co/cstr/all-mpnet-base-v2-GGUF/resolve/main/all-mpnet-base-v2-iq4_xs.gguf",
      "BERT 768d English (IQ4_XS+imatrix)", "72 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-mpnet-base-v2" },
    { "all-mpnet-base-v2-q8", "all-mpnet-base-v2-q8_0.gguf",
      "https://huggingface.co/cstr/all-mpnet-base-v2-GGUF/resolve/main/all-mpnet-base-v2-q8_0.gguf",
      "BERT 768d English (Q8_0)", "117 MB", "apache-2.0",
      "https://huggingface.co/sentence-transformers/all-mpnet-base-v2" },

    { "mxbai-embed-large-v1", "mxbai-embed-large-v1-iq4_xs.gguf",
      "https://huggingface.co/cstr/mxbai-embed-large-v1-GGUF/resolve/main/mxbai-embed-large-v1-iq4_xs.gguf",
      "BERT 1024d English (IQ4_XS+imatrix)", "196 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1" },
    { "mxbai-embed-large-v1-q4k", "mxbai-embed-large-v1-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/mxbai-embed-large-v1-GGUF/resolve/main/mxbai-embed-large-v1-q4_k-imatrix.gguf",
      "BERT 1024d English (Q4_K+imatrix)", "206 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1" },
    { "mxbai-embed-large-v1-iq4xs", "mxbai-embed-large-v1-iq4_xs.gguf",
      "https://huggingface.co/cstr/mxbai-embed-large-v1-GGUF/resolve/main/mxbai-embed-large-v1-iq4_xs.gguf",
      "BERT 1024d English (IQ4_XS+imatrix)", "196 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1" },
    { "mxbai-embed-large-v1-q8", "mxbai-embed-large-v1-q8_0.gguf",
      "https://huggingface.co/cstr/mxbai-embed-large-v1-GGUF/resolve/main/mxbai-embed-large-v1-q8_0.gguf",
      "BERT 1024d English (Q8_0)", "357 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1" },

    { "snowflake-arctic-embed-m", "snowflake-arctic-embed-m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-m-GGUF/resolve/main/"
      "snowflake-arctic-embed-m-q4_k-imatrix.gguf",
      "BERT 768d CLS English (Q4_K+imatrix)", "74 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m" },
    { "snowflake-arctic-embed-m-q4k", "snowflake-arctic-embed-m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-m-GGUF/resolve/main/"
      "snowflake-arctic-embed-m-q4_k-imatrix.gguf",
      "BERT 768d CLS English (Q4_K+imatrix)", "74 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m" },
    { "snowflake-arctic-embed-m-iq4xs", "snowflake-arctic-embed-m-iq4_xs.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-m-GGUF/resolve/main/snowflake-arctic-embed-m-iq4_xs.gguf",
      "BERT 768d CLS English (IQ4_XS+imatrix)", "72 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m" },
    { "snowflake-arctic-embed-m-q8", "snowflake-arctic-embed-m-q8_0.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-m-GGUF/resolve/main/snowflake-arctic-embed-m-q8_0.gguf",
      "BERT 768d CLS English (Q8_0)", "117 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-m" },

    { "snowflake-arctic-embed-l", "snowflake-arctic-embed-l-iq4_xs.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-l-GGUF/resolve/main/snowflake-arctic-embed-l-iq4_xs.gguf",
      "XLM-R 1024d CLS English (IQ4_XS+imatrix)", "196 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l" },
    { "snowflake-arctic-embed-l-q4k", "snowflake-arctic-embed-l-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-l-GGUF/resolve/main/"
      "snowflake-arctic-embed-l-q4_k-imatrix.gguf",
      "XLM-R 1024d CLS English (Q4_K+imatrix)", "206 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l" },
    { "snowflake-arctic-embed-l-iq4xs", "snowflake-arctic-embed-l-iq4_xs.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-l-GGUF/resolve/main/snowflake-arctic-embed-l-iq4_xs.gguf",
      "XLM-R 1024d CLS English (IQ4_XS+imatrix)", "196 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l" },
    { "snowflake-arctic-embed-l-q8", "snowflake-arctic-embed-l-q8_0.gguf",
      "https://huggingface.co/cstr/snowflake-arctic-embed-l-GGUF/resolve/main/snowflake-arctic-embed-l-q8_0.gguf",
      "XLM-R 1024d CLS English (Q8_0)", "357 MB", "apache-2.0",
      "https://huggingface.co/Snowflake/snowflake-arctic-embed-l" },

    // These files were converted in the Ollama layout, which drops the sparse and
    // ColBERT heads: dense only. bge-m3-heads* below carry both heads.
    // Default = best flavor (IQ4_XS+imatrix, A/B winner: smaller AND higher cos
    // than Q4_K here). -q4k serves the Q4_K+imatrix build; -iq4xs/-q8 explicit.
    { "bge-m3", "bge-m3-iq4_xs.gguf", "https://huggingface.co/cstr/bge-m3-GGUF/resolve/main/bge-m3-iq4_xs.gguf",
      "XLM-R 1024d dense-only multilingual (568M, IQ4_XS+imatrix)", "449 MB", "mit",
      "https://huggingface.co/BAAI/bge-m3" },
    { "bge-m3-iq4xs", "bge-m3-iq4_xs.gguf", "https://huggingface.co/cstr/bge-m3-GGUF/resolve/main/bge-m3-iq4_xs.gguf",
      "XLM-R 1024d dense-only multilingual (568M, IQ4_XS+imatrix)", "449 MB", "mit",
      "https://huggingface.co/BAAI/bge-m3" },
    { "bge-m3-q4k", "bge-m3-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/bge-m3-GGUF/resolve/main/bge-m3-q4_k-imatrix.gguf",
      "XLM-R 1024d dense-only multilingual (568M, Q4_K+imatrix)", "459 MB", "mit",
      "https://huggingface.co/BAAI/bge-m3" },
    { "bge-m3-q8", "bge-m3-q8_0.gguf", "https://huggingface.co/cstr/bge-m3-GGUF/resolve/main/bge-m3-q8_0.gguf",
      "XLM-R 1024d dense-only multilingual (568M, Q8_0)", "610 MB", "mit", "https://huggingface.co/BAAI/bge-m3" },

    // --crisp conversions with the sparse_linear/colbert_linear heads. Against FlagEmbedding
    // BGEM3FlagModel (fp32) on the 77-text below-bar panel, portable CPU build: F16
    // dense/sparse/ColBERT min cosine 1.0000/1.0000/1.0000; the Q8_0 mix with blocks 0-15 F16
    // 0.9996/0.9998/0.9911, and 0.9996/0.9999/0.9922 on CUDA (T4, vs CPU F16).
    // The older blocks 0-11 mix (0.9726 on CPU) is superseded: its ColBERT is 0.9667 on CUDA.
    // Uniform Q8_0 flips a few ColBERT token vectors (0.61) and is not published.
    { "bge-m3-heads", "bge-m3-heads-q8_0-enc0-15-f16.gguf",
      "https://huggingface.co/cstr/bge-m3-GGUF/resolve/283645d875308013cd80be7d30029715f5366752/"
      "bge-m3-heads-q8_0-enc0-15-f16.gguf",
      "XLM-R 1024d dense+sparse+ColBERT multilingual (568M, Q8_0, blocks 0-15 F16)", "763 MB", "mit",
      "https://huggingface.co/BAAI/bge-m3" },
    { "bge-m3-heads-q8-enc0-11", "bge-m3-heads-q8_0-mixed.gguf",
      "https://huggingface.co/cstr/bge-m3-GGUF/resolve/6016c35502f2d8419a593d545f91bc303bc5b261/"
      "bge-m3-heads-q8_0-mixed.gguf",
      "XLM-R 1024d dense+sparse+ColBERT (Q8_0, blocks 0-11 F16; superseded, CPU-only: ColBERT 0.9667 on CUDA)",
      "718 MB", "mit", "https://huggingface.co/BAAI/bge-m3" },
    { "bge-m3-heads-f16", "bge-m3-heads-f16.gguf",
      "https://huggingface.co/cstr/bge-m3-GGUF/resolve/6016c35502f2d8419a593d545f91bc303bc5b261/"
      "bge-m3-heads-f16.gguf",
      "XLM-R 1024d dense+sparse+ColBERT multilingual (568M, F16, heads F32)", "1599 MB", "mit",
      "https://huggingface.co/BAAI/bge-m3" },

    // --- Reranker models (Phase 4) ---

    // Reranker defaults: 4-bit imatrix only where Kendall-tau vs full precision
    // stays 1.0 (jina, ms-marco); the others keep q8_0 (tau<1.0 at 4-bit, and q8_0
    // is still smaller than the full-precision base) — see LEARNINGS.md → reranker A/B.
    { "bge-reranker-v2-m3", "bge-reranker-v2-m3-q8_0.gguf",
      "https://huggingface.co/cstr/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-q8_0.gguf",
      "XLM-R reranker multilingual 568M (Q8_0)", "613 MB", "apache-2.0",
      "https://huggingface.co/BAAI/bge-reranker-v2-m3" },
    // First sub-Q8 alias for this family, added with the -f7 imatrix re-pin
    // (F7b, 87e11a4e): tau vs f16 .920→.942 (CPU) / .920→.947 (Metal) and
    // |Δscore| −29/−33% over the leaf_N-defect imatrix quant; q8_0 stays default.
    { "bge-reranker-v2-m3-q4k", "bge-reranker-v2-m3-q4_k-imatrix-f7.gguf",
      "https://huggingface.co/cstr/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-q4_k-imatrix-f7.gguf",
      "XLM-R reranker multilingual 568M (Q4_K+imatrix, smaller)", "462 MB", "apache-2.0",
      "https://huggingface.co/BAAI/bge-reranker-v2-m3" },

    { "bge-reranker-base", "bge-reranker-base-q8_0.gguf",
      "https://huggingface.co/cstr/bge-reranker-base-GGUF/resolve/main/bge-reranker-base-q8_0.gguf",
      "BERT reranker EN+ZH 278M (Q8_0)", "304 MB", "mit", "https://huggingface.co/BAAI/bge-reranker-base" },

    // Reranker defaults are Q8_0: 4-bit keeps top-1 but reorders the tail (Kendall-τ
    // 0.92–0.96 vs f16 on a 16×6 corpus; imatrix doesn't help — the score head is
    // argmax-sensitive). The old iq4_xs/q4_k "τ=1.0" was a coarse-corpus artifact.
    { "ms-marco-MiniLM-L-6-v2", "ms-marco-MiniLM-L-6-v2-q8_0-g7c.gguf",
      "https://huggingface.co/cstr/ms-marco-MiniLM-L-6-v2-GGUF/resolve/main/ms-marco-MiniLM-L-6-v2-q8_0-g7c.gguf",
      "BERT reranker English fast 22M (Q8_0; g7c: HF-exact tanh-pooler head)", "24 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2" },
    { "ms-marco-MiniLM-L-6-v2-iq4xs", "ms-marco-MiniLM-L-6-v2-iq4_xs-g7c.gguf",
      "https://huggingface.co/cstr/ms-marco-MiniLM-L-6-v2-GGUF/resolve/main/ms-marco-MiniLM-L-6-v2-iq4_xs-g7c.gguf",
      "BERT reranker English fast 22M (IQ4_XS+imatrix, smaller)", "19 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2" },

    { "ms-marco-MiniLM-L-12-v2", "ms-marco-MiniLM-L-12-v2-q8_0-g7c.gguf",
      "https://huggingface.co/cstr/ms-marco-MiniLM-L-12-v2-GGUF/resolve/main/ms-marco-MiniLM-L-12-v2-q8_0-g7c.gguf",
      "BERT reranker English 33M (Q8_0; g7c: HF-exact tanh-pooler head)", "36 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2" },
    { "ms-marco-MiniLM-L-12-v2-iq4xs", "ms-marco-MiniLM-L-12-v2-iq4_xs-g7c.gguf",
      "https://huggingface.co/cstr/ms-marco-MiniLM-L-12-v2-GGUF/resolve/main/ms-marco-MiniLM-L-12-v2-iq4_xs-g7c.gguf",
      "BERT reranker English 33M (IQ4_XS+imatrix, smaller)", "25 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2" },

    { "jina-reranker-v2-base-multilingual", "jina-reranker-v2-base-multilingual-q8_0.gguf",
      "https://huggingface.co/cstr/jina-reranker-v2-base-multilingual-GGUF/resolve/main/"
      "jina-reranker-v2-base-multilingual-q8_0.gguf",
      "XLM-R reranker multilingual 278M (Q8_0 — exact ranking; q4_k+im τ≈0.93)", "302 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual" },
    // -f7 imatrix (F7b re-collection, 87e11a4e): attn q/k/v now covered; local
    // Metal+CPU cross-check reproduced the Kaggle dscore to 4dp — |Δscore| vs
    // f16 drops ~25% on both backends, tau within the backend near-tie band.
    { "jina-reranker-v2-base-multilingual-q4k", "jina-reranker-v2-base-multilingual-q4_k-imatrix-f7.gguf",
      "https://huggingface.co/cstr/jina-reranker-v2-base-multilingual-GGUF/resolve/main/"
      "jina-reranker-v2-base-multilingual-q4_k-imatrix-f7.gguf",
      "XLM-R reranker multilingual 278M (Q4_K+imatrix, smaller)", "261 MB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual" },

    { "mxbai-rerank-xsmall-v1", "mxbai-rerank-xsmall-v1-q8_0-g7c.gguf",
      "https://huggingface.co/cstr/mxbai-rerank-xsmall-v1-GGUF/resolve/main/mxbai-rerank-xsmall-v1-q8_0-g7c.gguf",
      "DeBERTa-v2 reranker English fast 33M (Q8_0)", "78 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1" },

    { "mxbai-rerank-base-v1", "mxbai-rerank-base-v1-q8_0-g7c.gguf",
      "https://huggingface.co/cstr/mxbai-rerank-base-v1-GGUF/resolve/main/mxbai-rerank-base-v1-q8_0-g7c.gguf",
      "DeBERTa-v2 reranker English 86M (Q8_0)", "199 MB", "apache-2.0",
      "https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1" },

    { "ettin-reranker-17m", "ettin-reranker-17m-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-17m-v1-GGUF/resolve/main/ettin-reranker-17m-v1-q8_0.gguf",
      "ModernBERT reranker 17M (Q8_0, fastest)", "19 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-17m-v1" },
    { "ettin-reranker-32m", "ettin-reranker-32m-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-32m-v1-GGUF/resolve/main/ettin-reranker-32m-v1-q8_0.gguf",
      "ModernBERT reranker 32M (Q8_0)", "34 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-32m-v1" },
    { "ettin-reranker-68m", "ettin-reranker-68m-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-68m-v1-GGUF/resolve/main/ettin-reranker-68m-v1-q8_0.gguf",
      "ModernBERT reranker 68M (Q8_0)", "71 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-68m-v1" },
    { "ettin-reranker-150m", "ettin-reranker-150m-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-150m-v1-GGUF/resolve/main/ettin-reranker-150m-v1-q8_0.gguf",
      "ModernBERT reranker 150M (Q8_0)", "155 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-150m-v1" },
    { "ettin-reranker-150m-q6k", "ettin-reranker-150m-v1-q6_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-150m-v1-GGUF/resolve/main/ettin-reranker-150m-v1-q6_k.gguf",
      "ModernBERT reranker 150M (Q6_K)", "133 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-150m-v1" },
    { "ettin-reranker-150m-q4k", "ettin-reranker-150m-v1-q4_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-150m-v1-GGUF/resolve/main/ettin-reranker-150m-v1-q4_k.gguf",
      "ModernBERT reranker 150M (Q4_K, smaller)", "102 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-150m-v1" },
    { "ettin-reranker-400m", "ettin-reranker-400m-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-400m-v1-GGUF/resolve/main/ettin-reranker-400m-v1-q8_0.gguf",
      "ModernBERT reranker 400M (Q8_0)", "405 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-400m-v1" },
    { "ettin-reranker-400m-q6k", "ettin-reranker-400m-v1-q6_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-400m-v1-GGUF/resolve/main/ettin-reranker-400m-v1-q6_k.gguf",
      "ModernBERT reranker 400M (Q6_K)", "343 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-400m-v1" },
    { "ettin-reranker-400m-q4k", "ettin-reranker-400m-v1-q4_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-400m-v1-GGUF/resolve/main/ettin-reranker-400m-v1-q4_k.gguf",
      "ModernBERT reranker 400M (Q4_K, smaller)", "241 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-400m-v1" },
    { "ettin-reranker-1b", "ettin-reranker-1b-v1-q8_0.gguf",
      "https://huggingface.co/cstr/ettin-reranker-1b-v1-GGUF/resolve/main/ettin-reranker-1b-v1-q8_0.gguf",
      "ModernBERT reranker 1B (Q8_0)", "1055 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-1b-v1" },
    { "ettin-reranker-1b-q6k", "ettin-reranker-1b-v1-q6_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-1b-v1-GGUF/resolve/main/ettin-reranker-1b-v1-q6_k.gguf",
      "ModernBERT reranker 1B (Q6_K)", "838 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-1b-v1" },
    { "ettin-reranker-1b-q4k", "ettin-reranker-1b-v1-q4_k.gguf",
      "https://huggingface.co/cstr/ettin-reranker-1b-v1-GGUF/resolve/main/ettin-reranker-1b-v1-q4_k.gguf",
      "ModernBERT reranker 1B (Q4_K, smaller)", "608 MB", "apache-2.0",
      "https://huggingface.co/cross-encoder/ettin-reranker-1b-v1" },

    // --- MTEB top multilingual models ---

    { "multilingual-e5-base", "multilingual-e5-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-base-GGUF/resolve/main/multilingual-e5-base-iq4_xs.gguf",
      "XLM-R 768d 100+ languages (IQ4_XS+imatrix)", "257 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-base" },
    { "multilingual-e5-base-q4k", "multilingual-e5-base-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/multilingual-e5-base-GGUF/resolve/main/multilingual-e5-base-q4_k-imatrix.gguf",
      "XLM-R 768d 100+ languages (Q4_K+imatrix)", "259 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-base" },
    { "multilingual-e5-base-iq4xs", "multilingual-e5-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-base-GGUF/resolve/main/multilingual-e5-base-iq4_xs.gguf",
      "XLM-R 768d 100+ languages (IQ4_XS+imatrix)", "257 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-base" },
    { "multilingual-e5-base-q8", "multilingual-e5-base-q8_0.gguf",
      "https://huggingface.co/cstr/multilingual-e5-base-GGUF/resolve/main/multilingual-e5-base-q8_0.gguf",
      "XLM-R 768d 100+ languages (Q8_0)", "302 MB", "mit", "https://huggingface.co/intfloat/multilingual-e5-base" },

    // Default = best flavor (IQ4_XS+imatrix, A/B winner) — was defaulting to the
    // 2.2 GB F32 (now the -f32 variant). -q4k/-iq4xs/-q8 select flavors.
    { "multilingual-e5-large", "multilingual-e5-large-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-large-GGUF/resolve/main/multilingual-e5-large-iq4_xs.gguf",
      "XLM-R 1024d 100+ languages (560M, IQ4_XS+imatrix)", "441 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-large" },
    { "multilingual-e5-large-iq4xs", "multilingual-e5-large-iq4_xs.gguf",
      "https://huggingface.co/cstr/multilingual-e5-large-GGUF/resolve/main/multilingual-e5-large-iq4_xs.gguf",
      "XLM-R 1024d 100+ languages (560M, IQ4_XS+imatrix)", "441 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-large" },
    { "multilingual-e5-large-q4k", "multilingual-e5-large-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/multilingual-e5-large-GGUF/resolve/main/multilingual-e5-large-q4_k-imatrix.gguf",
      "XLM-R 1024d 100+ languages (560M, Q4_K+imatrix)", "450 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-large" },
    { "multilingual-e5-large-q8", "multilingual-e5-large-q8_0.gguf",
      "https://huggingface.co/cstr/multilingual-e5-large-GGUF/resolve/main/multilingual-e5-large-q8_0.gguf",
      "XLM-R 1024d 100+ languages (560M, Q8_0)", "601 MB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-large" },
    { "multilingual-e5-large-f32", "multilingual-e5-large.gguf",
      "https://huggingface.co/cstr/multilingual-e5-large-GGUF/resolve/main/multilingual-e5-large.gguf",
      "XLM-R 1024d 100+ languages (560M, F32)", "2.2 GB", "mit",
      "https://huggingface.co/intfloat/multilingual-e5-large" },

    { "granite-embedding-278m", "granite-embedding-278m-multilingual-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/granite-embedding-278m-multilingual-GGUF/resolve/main/"
      "granite-embedding-278m-multilingual-q4_k-imatrix.gguf",
      "XLM-R 768d IBM multilingual 278M (Q4_K+imatrix)", "259 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-278m-multilingual" },

    { "granite-embedding-107m", "granite-embedding-107m-multilingual-iq4_xs.gguf",
      "https://huggingface.co/cstr/granite-embedding-107m-multilingual-GGUF/resolve/main/"
      "granite-embedding-107m-multilingual-iq4_xs.gguf",
      "XLM-R 384d IBM multilingual 107M (IQ4_XS+imatrix)", "115 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual" },

    // granite-embedding-r2: ModernBERT backbone (RoPE, alternating local/global
    // attention, 8192 ctx), CLS pooling, no query/document prefix. The 97m uses
    // the o200k BPE split, the 311m a SentencePiece BPE — see
    // tokenizer.ggml.pre / tokenizer.ggml.is_spm_bpe. Q8_0 is the default
    // because no imatrix has been calibrated for either yet.
    { "granite-embedding-97m-r2", "granite-embedding-97m-multilingual-r2-q8_0.gguf",
      "https://huggingface.co/cstr/granite-embedding-97m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-97m-multilingual-r2-q8_0.gguf",
      "ModernBERT 384d IBM multilingual r2 97M, 8k ctx (Q8_0, cos 0.9996)", "106 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2" },

    { "granite-embedding-97m-r2-q8", "granite-embedding-97m-multilingual-r2-q8_0.gguf",
      "https://huggingface.co/cstr/granite-embedding-97m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-97m-multilingual-r2-q8_0.gguf",
      "ModernBERT 384d IBM multilingual r2 97M, 8k ctx (Q8_0)", "106 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2" },

    { "granite-embedding-97m-r2-f16", "granite-embedding-97m-multilingual-r2-f16.gguf",
      "https://huggingface.co/cstr/granite-embedding-97m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-97m-multilingual-r2-f16.gguf",
      "ModernBERT 384d IBM multilingual r2 97M, 8k ctx (F16, cos 1.0000)", "362 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2" },

    { "granite-embedding-311m-r2", "granite-embedding-311m-multilingual-r2-q8_0.gguf",
      "https://huggingface.co/cstr/granite-embedding-311m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-311m-multilingual-r2-q8_0.gguf",
      "ModernBERT 768d IBM multilingual r2 311M, 8k ctx (Q8_0, cos 0.9998)", "331 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2" },

    { "granite-embedding-311m-r2-q8", "granite-embedding-311m-multilingual-r2-q8_0.gguf",
      "https://huggingface.co/cstr/granite-embedding-311m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-311m-multilingual-r2-q8_0.gguf",
      "ModernBERT 768d IBM multilingual r2 311M, 8k ctx (Q8_0)", "331 MB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2" },

    { "granite-embedding-311m-r2-f16", "granite-embedding-311m-multilingual-r2-f16.gguf",
      "https://huggingface.co/cstr/granite-embedding-311m-multilingual-r2-GGUF/resolve/main/"
      "granite-embedding-311m-multilingual-r2-f16.gguf",
      "ModernBERT 768d IBM multilingual r2 311M, 8k ctx (F16, cos 1.0000)", "1.1 GB", "apache-2.0",
      "https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2" },

    // --- Sparse models ---

    { "splade-pp-en-v1", "splade-pp-en-v1-iq4_xs.gguf",
      "https://huggingface.co/cstr/splade-pp-en-v1-GGUF/resolve/main/splade-pp-en-v1-iq4_xs.gguf",
      "BERT sparse SPLADE English 109M (IQ4_XS+imatrix, sparse-cos 0.996)", "72 MB", "apache-2.0",
      "https://huggingface.co/prithivida/Splade_PP_en_v1" },
    { "splade-v3", "splade-v3-iq4_xs.gguf",
      "https://huggingface.co/cstr/splade-v3-GGUF/resolve/main/splade-v3-iq4_xs.gguf",
      "BERT sparse SPLADE v3 English 110M (IQ4_XS+imatrix, sparse-cos 0.997)", "68 MB", "cc-by-nc-sa-4.0",
      "https://huggingface.co/naver/splade-v3" },
    { "splade-v3-q8", "splade-v3-q8_0.gguf",
      "https://huggingface.co/cstr/splade-v3-GGUF/resolve/main/splade-v3-q8_0.gguf",
      "BERT sparse SPLADE v3 English 110M (Q8_0, sparse-cos 1.000)", "111 MB", "cc-by-nc-sa-4.0",
      "https://huggingface.co/naver/splade-v3" },

    // --- GTE v1.5 (new BERT) ---

    { "gte-base-en-v1.5", "gte-base-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-base-en-v1.5-GGUF/resolve/main/gte-base-en-v1.5-iq4_xs.gguf",
      "GTE 768d English pre-LN+RoPE+GeGLU (IQ4_XS+imatrix)", "86 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5" },
    { "gte-base-en-v1.5-q4k", "gte-base-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/gte-base-en-v1.5-GGUF/resolve/main/gte-base-en-v1.5-q4_k-imatrix.gguf",
      "GTE 768d English pre-LN+RoPE+GeGLU (Q4_K+imatrix)", "90 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5" },
    { "gte-base-en-v1.5-iq4xs", "gte-base-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-base-en-v1.5-GGUF/resolve/main/gte-base-en-v1.5-iq4_xs.gguf",
      "GTE 768d English pre-LN+RoPE+GeGLU (IQ4_XS+imatrix)", "86 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5" },
    { "gte-base-en-v1.5-q8", "gte-base-en-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/gte-base-en-v1.5-GGUF/resolve/main/gte-base-en-v1.5-q8_0.gguf",
      "GTE 768d English pre-LN+RoPE+GeGLU (Q8_0)", "146 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5" },

    { "gte-large-en-v1.5", "gte-large-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-large-en-v1.5-GGUF/resolve/main/gte-large-en-v1.5-iq4_xs.gguf",
      "GTE 1024d English pre-LN+RoPE+GeGLU (IQ4_XS+imatrix)", "249 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5" },
    { "gte-large-en-v1.5-q4k", "gte-large-en-v1.5-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/gte-large-en-v1.5-GGUF/resolve/main/gte-large-en-v1.5-q4_k-imatrix.gguf",
      "GTE 1024d English pre-LN+RoPE+GeGLU (Q4_K+imatrix)", "261 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5" },
    { "gte-large-en-v1.5-iq4xs", "gte-large-en-v1.5-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-large-en-v1.5-GGUF/resolve/main/gte-large-en-v1.5-iq4_xs.gguf",
      "GTE 1024d English pre-LN+RoPE+GeGLU (IQ4_XS+imatrix)", "249 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5" },
    { "gte-large-en-v1.5-q8", "gte-large-en-v1.5-q8_0.gguf",
      "https://huggingface.co/cstr/gte-large-en-v1.5-GGUF/resolve/main/gte-large-en-v1.5-q8_0.gguf",
      "GTE 1024d English pre-LN+RoPE+GeGLU (Q8_0)", "463 MB", "apache-2.0",
      "https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5" },

    { "gte-modernbert-base", "gte-modernbert-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/gte-modernbert-base-GGUF/resolve/main/gte-modernbert-base-iq4_xs.gguf",
      "ModernBERT 768d English CLS, alternating global/local SWA + per-layer RoPE 149M (IQ4_XS+imatrix)", "102 MB",
      "apache-2.0", "https://huggingface.co/Alibaba-NLP/gte-modernbert-base" },

    { "embeddinggemma-2-ft-typed-decision", "embeddinggemma-2-ft-typed-decision-f32.gguf",
      "https://huggingface.co/cstr/embeddinggemma-2-ft-typed-decision-GGUF/resolve/main/"
      "embeddinggemma-2-ft-typed-decision-f32.gguf",
      "EmbeddingGemma2 768d + calibrated typed head (FP32, CPU opt-in)", "1102 MB", "apache-2.0",
      "https://huggingface.co/mrm8488/embeddinggemma-2-ft-typed-decision" },

    { "embeddinggemma-2-ft-typed-decision-q8", "embeddinggemma-2-ft-typed-decision-q8_0.gguf",
      "https://huggingface.co/cstr/embeddinggemma-2-ft-typed-decision-GGUF/resolve/main/"
      "embeddinggemma-2-ft-typed-decision-q8_0.gguf",
      "EmbeddingGemma2 768d + calibrated typed head (Q8_0, CPU opt-in)", "307 MB", "apache-2.0",
      "https://huggingface.co/mrm8488/embeddinggemma-2-ft-typed-decision" },

    { "embeddinggemma-300m", "embeddinggemma-300m-iq4_xs.gguf",
      "https://huggingface.co/cstr/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-iq4_xs.gguf",
      "Gemma3 768d 24-layer mean-pool (IQ4_XS+imatrix)", "303 MB", "gemma",
      "https://huggingface.co/google/embeddinggemma-300m" },
    { "embeddinggemma-300m-q4k", "embeddinggemma-300m-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-q4_k-imatrix.gguf",
      "Gemma3 768d 24-layer mean-pool (Q4_K+imatrix)", "306 MB", "gemma",
      "https://huggingface.co/google/embeddinggemma-300m" },
    { "embeddinggemma-300m-iq4xs", "embeddinggemma-300m-iq4_xs.gguf",
      "https://huggingface.co/cstr/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-iq4_xs.gguf",
      "Gemma3 768d 24-layer mean-pool (IQ4_XS+imatrix)", "303 MB", "gemma",
      "https://huggingface.co/google/embeddinggemma-300m" },
    { "embeddinggemma-300m-q8", "embeddinggemma-300m-q8_0.gguf",
      "https://huggingface.co/cstr/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-q8_0.gguf",
      "Gemma3 768d 24-layer mean-pool (Q8_0)", "357 MB", "gemma", "https://huggingface.co/google/embeddinggemma-300m" },
    { "embeddinggemma-300m-qat", "embeddinggemma-300m-qat-q8_0-dense.gguf",
      "https://huggingface.co/cstr/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-qat-q8_0-dense.gguf",
      "Gemma3 768d 24-layer mean-pool, community gemma-embedding arch (QAT Q8_0 + baked Dense)", "347 MB", "gemma",
      "https://huggingface.co/google/embeddinggemma-300m" },

    { "yunet", "yunet.gguf", "https://huggingface.co/cstr/yunet-GGUF/resolve/main/yunet.gguf",
      "YuNet face detection (ShuffleNetV2 640x640, 75K)", "0.2 MB", "apache-2.0",
      "https://huggingface.co/cstr/yunet-GGUF" },

    { "clip-vit-base-patch16", "clip-vit-base-patch16.gguf",
      "https://huggingface.co/cstr/clip-vit-base-patch16-GGUF/resolve/main/clip-vit-base-patch16.gguf",
      "CLIP ViT-B/16 vision encoder (86M)", "329 MB", "mit", "https://huggingface.co/openai/clip-vit-base-patch16" },

    { "clip-vit-large-patch14", "clip-vit-large-patch14.gguf",
      "https://huggingface.co/cstr/clip-vit-large-patch14-GGUF/resolve/main/clip-vit-large-patch14.gguf",
      "CLIP ViT-L/14 vision encoder (304M)", "1.2 GB", "mit", "https://huggingface.co/openai/clip-vit-large-patch14" },

    { "nomic-embed-vision-v1.5", "nomic-embed-vision-v1.5-f16.gguf",
      "https://huggingface.co/cstr/nomic-embed-vision-v1.5-GGUF/resolve/33579f20a5d69eaecebc6f5e56175af6b2594b67/"
      "nomic-embed-vision-v1.5-f16.gguf",
      "Nomic Embed Vision v1.5 (ViT-B/16, 92M; same space as nomic-embed-text-v1.5)", "188 MB", "apache-2.0",
      "https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5" },

    // Q4_K+imatrix with attn.v and block 0 at Q8_0: min cosine 0.9878 / mean 0.9953
    // against CLIPModel.get_text_features over the 78-text below-bar panel
    // (tests/results/below-bar/). Supersedes clip-text-base-q4_k.gguf (audit 0.933).
    { "clip-text-base", "clip-text-base-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/3d52b12727aaf324445fe22a543f954ee4f0b419/"
      "clip-text-base-q4_k-mixed.gguf",
      "CLIP text encoder base (63M, 512d, Q4_K mixed: attn.v + block 0 Q8_0)", "51 MB", "mit",
      "https://huggingface.co/openai/clip-vit-base-patch16" },
    { "clip-text-base-q4k", "clip-text-base-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/3d52b12727aaf324445fe22a543f954ee4f0b419/"
      "clip-text-base-q4_k-mixed.gguf",
      "CLIP text encoder base (Q4_K mixed: attn.v + block 0 Q8_0)", "51 MB", "mit",
      "https://huggingface.co/openai/clip-vit-base-patch16" },
    // Previous default, kept pinned: 0.963 vs the original after the EOS truncation fix.
    { "clip-text-base-q4k-imatrix", "clip-text-base-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/main/clip-text-base-q4_k-imatrix.gguf",
      "CLIP text encoder base (Q4_K+imatrix, previous default)", "50 MB", "mit",
      "https://huggingface.co/openai/clip-vit-base-patch16" },
    { "clip-text-base-iq4xs", "clip-text-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/main/clip-text-base-iq4_xs.gguf",
      "CLIP text encoder base (IQ4_XS+imatrix)", "49 MB", "mit",
      "https://huggingface.co/openai/clip-vit-base-patch16" },
    { "clip-text-base-q8", "clip-text-base-q8_0.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/main/clip-text-base-q8_0.gguf",
      "CLIP text encoder base (Q8_0)", "70 MB", "mit", "https://huggingface.co/openai/clip-vit-base-patch16" },
    { "clip-text-base-f32", "clip-text-base.gguf",
      "https://huggingface.co/cstr/clip-text-base-GGUF/resolve/main/clip-text-base.gguf",
      "CLIP text encoder base (F32)", "244 MB", "mit", "https://huggingface.co/openai/clip-vit-base-patch16" },

    { "clip-text-large", "clip-text-large-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/clip-text-large-GGUF/resolve/main/clip-text-large-q4_k-imatrix.gguf",
      "CLIP text encoder large (124M, 768d, Q4_K+imatrix)", "91 MB", "mit",
      "https://huggingface.co/openai/clip-vit-large-patch14" },
    { "clip-text-large-iq4xs", "clip-text-large-iq4_xs.gguf",
      "https://huggingface.co/cstr/clip-text-large-GGUF/resolve/main/clip-text-large-iq4_xs.gguf",
      "CLIP text encoder large (IQ4_XS+imatrix)", "88 MB", "mit",
      "https://huggingface.co/openai/clip-vit-large-patch14" },
    { "clip-text-large-q8", "clip-text-large-q8_0.gguf",
      "https://huggingface.co/cstr/clip-text-large-GGUF/resolve/main/clip-text-large-q8_0.gguf",
      "CLIP text encoder large (Q8_0)", "134 MB", "mit", "https://huggingface.co/openai/clip-vit-large-patch14" },
    { "clip-text-large-f32", "clip-text-large.gguf",
      "https://huggingface.co/cstr/clip-text-large-GGUF/resolve/main/clip-text-large.gguf",
      "CLIP text encoder large (F32)", "480 MB", "mit", "https://huggingface.co/openai/clip-vit-large-patch14" },

    { "siglip-large-256", "siglip-large-256.gguf",
      "https://huggingface.co/cstr/siglip-large-256-GGUF/resolve/main/siglip-large-256.gguf",
      "SigLIP ViT-L/16 vision encoder 256x256 (304M)", "1.2 GB", "apache-2.0",
      "https://huggingface.co/google/siglip-large-patch16-256" },

    { "siglip-so400m-patch14-384", "siglip-so400m-patch14-384.gguf",
      "https://huggingface.co/cstr/siglip-so400m-patch14-384-GGUF/resolve/main/siglip-so400m-patch14-384.gguf",
      "SigLIP SoViT-400M/14 vision encoder 384x384 (428M)", "1.6 GB", "apache-2.0",
      "https://huggingface.co/google/siglip-so400m-patch14-384" },

    { "clip-vit-large-patch14-336", "clip-vit-large-patch14-336.gguf",
      "https://huggingface.co/cstr/clip-vit-large-patch14-336-GGUF/resolve/main/clip-vit-large-patch14-336.gguf",
      "CLIP ViT-L/14@336px vision encoder (304M)", "1.2 GB", "mit",
      "https://huggingface.co/openai/clip-vit-large-patch14-336" },

    { "siglip-base", "siglip-base.gguf", "https://huggingface.co/cstr/siglip-base-GGUF/resolve/main/siglip-base.gguf",
      "SigLIP ViT-B/16 vision encoder 384x384 (93M)", "354 MB", "apache-2.0",
      "https://huggingface.co/google/siglip-base-patch16-384" },

    { "siglip-text-base", "siglip-text-base-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/siglip-text-base-GGUF/resolve/main/siglip-text-base-q4_k-imatrix.gguf",
      "SigLIP text encoder base (93M, 768d, Q4_K+imatrix; cos 0.962 — q8 for max fidelity)", "75 MB", "apache-2.0",
      "https://huggingface.co/google/siglip-base-patch16-224" },
    { "siglip-text-base-iq4xs", "siglip-text-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/siglip-text-base-GGUF/resolve/main/siglip-text-base-iq4_xs.gguf",
      "SigLIP text encoder base (IQ4_XS+imatrix)", "73 MB", "apache-2.0",
      "https://huggingface.co/google/siglip-base-patch16-224" },
    { "siglip-text-base-q8", "siglip-text-base-q8_0.gguf",
      "https://huggingface.co/cstr/siglip-text-base-GGUF/resolve/main/siglip-text-base-q8_0.gguf",
      "SigLIP text encoder base (Q8_0, cos 0.9995)", "118 MB", "apache-2.0",
      "https://huggingface.co/google/siglip-base-patch16-224" },
    { "siglip-text-base-f32", "siglip-text-base.gguf",
      "https://huggingface.co/cstr/siglip-text-base-GGUF/resolve/main/siglip-text-base.gguf",
      "SigLIP text encoder base (F32)", "421 MB", "apache-2.0",
      "https://huggingface.co/google/siglip-base-patch16-224" },

    { "scrfd-det-10g", "scrfd-det-10g.gguf",
      "https://huggingface.co/cstr/scrfd-det-10g-GGUF/resolve/main/scrfd-det-10g.gguf",
      "SCRFD face detection (ResNet-50 FPN, 640x640)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/scrfd-det-10g-GGUF" },

    { "auraface-v1", "auraface-v1.gguf", "https://huggingface.co/cstr/auraface-v1-GGUF/resolve/main/auraface-v1.gguf",
      "AuraFace face recognition (ResNet-100, 512d)", "249 MB", "apache-2.0",
      "https://huggingface.co/cstr/auraface-v1-GGUF" },

    { "sface", "sface.gguf", "https://huggingface.co/cstr/sface-GGUF/resolve/main/sface.gguf",
      "SFace face recognition (MobileFaceNet, 128d)", "37 MB", "apache-2.0", "https://huggingface.co/cstr/sface-GGUF" },

    { "hmer-hw", "hmer-hw-q4_k.gguf",
      "https://huggingface.co/cstr/hmer-handwritten-math-gguf/resolve/main/hmer-hw-q4_k.gguf",
      "HMER handwritten math OCR (DenseNet-121+GRU, 112 tokens; CROHME weights, non-commercial)", "5 MB",
      "cc-by-nc-sa-3.0", "https://huggingface.co/cstr/hmer-handwritten-math-gguf" },

    { "bttr-hw", "bttr-hw-q4_k.gguf",
      "https://huggingface.co/cstr/bttr-handwritten-math-gguf/resolve/main/bttr-hw-q4_k.gguf",
      "BTTR handwritten math OCR (DenseNet+Transformer, 113 tokens; CROHME weights, non-commercial)", "11 MB",
      "cc-by-nc-sa-3.0", "https://huggingface.co/cstr/bttr-handwritten-math-gguf" },

    { "ppformulanet-l", "ppformulanet-l-q8_0.gguf",
      "https://huggingface.co/cstr/ppformulanet-l-gguf/resolve/main/ppformulanet-l-q8_0.gguf",
      "PP-FormulaNet-L printed math OCR (SAM-ViT+MBart, 181M)", "252 MB", "apache-2.0",
      "https://huggingface.co/cstr/ppformulanet-l-gguf" },

    { "posformer-crohme", "posformer-crohme-q8_0.gguf",
      "https://huggingface.co/cstr/posformer-crohme-GGUF/resolve/main/posformer-crohme-q8_0.gguf",
      "PosFormer handwritten math OCR (DenseNet+Transformer+ARM, 57% CROHME)", "12 MB", "cc-by-nc-sa-3.0",
      "https://huggingface.co/cstr/posformer-crohme-GGUF" },

    { "pix2tex-mfr", "pix2tex-mfr-q4_k.gguf",
      "https://huggingface.co/cstr/pix2tex-mfr-gguf/resolve/main/pix2tex-mfr-q4_k.gguf",
      "pix2tex printed math OCR (DeiT+TrOCR, 28M)", "17 MB", "mit", "https://huggingface.co/cstr/pix2tex-mfr-gguf" },

    { "texo-distill", "texo-distill-q8_0.gguf",
      "https://huggingface.co/cstr/texo-distill-gguf/resolve/main/texo-distill-q8_0.gguf",
      "Texo-Distill printed math OCR (HGNetv2+MBart, 20M, BLEU 0.90)", "22 MB", "agpl-3.0",
      "https://huggingface.co/cstr/texo-distill-gguf" },

    { "parseq", "parseq-q8_0.gguf", "https://huggingface.co/cstr/parseq-GGUF/resolve/main/parseq-q8_0.gguf",
      "PARSeq scene text OCR (ViT+Transformer, 24M, ECCV 2022)", "24 MB", "apache-2.0",
      "https://huggingface.co/cstr/parseq-GGUF" },

    { "parseq-tiny", "parseq-tiny-q8_0.gguf",
      "https://huggingface.co/cstr/parseq-GGUF/resolve/main/parseq-tiny-q8_0.gguf",
      "PARSeq-tiny scene text OCR (ViT+Transformer, 6M, ECCV 2022)", "6 MB", "apache-2.0",
      "https://huggingface.co/cstr/parseq-GGUF" },

    { "dbnet-det", "dbnet-ic15-q8_0.gguf",
      "https://huggingface.co/cstr/dbnet-ic15-GGUF/resolve/main/dbnet-ic15-q8_0.gguf",
      "DBNet text detection (ResNet-18+FPNC, ICDAR2015)", "13 MB", "apache-2.0",
      "https://huggingface.co/cstr/dbnet-ic15-GGUF" },

    { "ppocrv6-tiny-det", "PP-OCRv6_tiny_det-f16.gguf",
      "https://huggingface.co/cstr/PP-OCRv6-tiny-det-GGUF/resolve/main/PP-OCRv6_tiny_det-f16.gguf",
      "PP-OCRv6 tiny text detector (DB++ neck)", "1 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6-tiny-det-GGUF" },
    { "ppocrv6-small-det", "PP-OCRv6_small_det-f16.gguf",
      "https://huggingface.co/cstr/PP-OCRv6-small-det-GGUF/resolve/main/PP-OCRv6_small_det-f16.gguf",
      "PP-OCRv6 small text detector (DB++ neck)", "5 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6-small-det-GGUF" },
    { "ppocrv6-medium-det", "PP-OCRv6_medium_det-f16.gguf",
      "https://huggingface.co/cstr/PP-OCRv6-medium-det-GGUF/resolve/main/PP-OCRv6_medium_det-f16.gguf",
      "PP-OCRv6 medium text detector (DB++ neck)", "42 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6-medium-det-GGUF" },
    { "ppocrv6-tiny-rec", "PP-OCRv6_tiny_rec-q8-head.gguf",
      "https://huggingface.co/cstr/PP-OCRv6_tiny_rec-GGUF/resolve/main/PP-OCRv6_tiny_rec-q8-head.gguf",
      "PP-OCRv6 tiny CTC recognizer (F32 backbone, head-only Q8)", "5 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6_tiny_rec-GGUF", "latin+cjk+greek" },
    { "ppocrv6-small-rec", "PP-OCRv6_small_rec-q8-head.gguf",
      "https://huggingface.co/cstr/PP-OCRv6_small_rec-GGUF/resolve/main/PP-OCRv6_small_rec-q8-head.gguf",
      "PP-OCRv6 small CTC recognizer (F32 backbone, head-only Q8)", "20 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6_small_rec-GGUF", "latin+cjk+kana+greek" },
    { "ppocrv6-medium-rec", "PP-OCRv6_medium_rec-q8-head.gguf",
      "https://huggingface.co/cstr/PP-OCRv6_medium_rec-GGUF/resolve/main/PP-OCRv6_medium_rec-q8-head.gguf",
      "PP-OCRv6 medium CTC recognizer (F32 backbone, head-only Q8)", "63 MB", "apache-2.0",
      "https://huggingface.co/cstr/PP-OCRv6_medium_rec-GGUF", "latin+cjk+kana+greek" },
    // Kraken PP-OCRv6 multilingual handwritten+printed line recognizers
    // (small-models-for-glam/kraken-ppocrv6-{tiny,small,medium}, Apache-2.0,
    // Benjamin Kiessling, Inria; Zenodo 21788403/21788405/21788410), converted by
    // models/convert-ppocrv6-to-gguf.py (H=96, 1623 classes) and published on the
    // Hub. Real-handwriting evidence: tests/results/htr/kraken/20261231/.
    { "kraken-ppocrv6-tiny", "kraken-ppocrv6-tiny-f16.gguf",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF/resolve/5da1fff78ab01a0ef0a16e01108d9364b582f7a2/"
      "kraken-ppocrv6-tiny-f16.gguf",
      "Kraken PP-OCRv6 tiny multilingual HTR/OCR line recognizer (H=96, 1623 classes)", "1.7 MB", "apache-2.0",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF", "latin+hebrew+arabic+greek+syriac" },
    { "kraken-ppocrv6-small", "kraken-ppocrv6-small-f16.gguf",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF/resolve/5da1fff78ab01a0ef0a16e01108d9364b582f7a2/"
      "kraken-ppocrv6-small-f16.gguf",
      "Kraken PP-OCRv6 small multilingual HTR/OCR line recognizer (H=96, 1623 classes)", "7.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF", "latin+hebrew+arabic+greek+syriac" },
    { "kraken-ppocrv6-medium", "kraken-ppocrv6-medium-f16.gguf",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF/resolve/5da1fff78ab01a0ef0a16e01108d9364b582f7a2/"
      "kraken-ppocrv6-medium-f16.gguf",
      "Kraken PP-OCRv6 medium multilingual HTR/OCR line recognizer (H=96, 1623 classes)", "34.7 MB", "apache-2.0",
      "https://huggingface.co/cstr/kraken-ppocrv6-GGUF", "latin+hebrew+arabic+greek+syriac" },

    // EasyOCR CRNN recognizers are produced locally by
    // models/convert-easyocr-to-gguf.py; no GGUF is published yet, so these
    // entries name the artifact for --ocr-rec resolution without promising a
    // download (same pattern as mixtex-zhen).
    { "easyocr-english-g2", "easyocr-english-g2-f16.gguf", "",
      "EasyOCR English Gen2 CRNN recognizer (local conversion)", "16 MB", "apache-2.0",
      "https://github.com/JaidedAI/EasyOCR" },
    { "easyocr-latin-g2", "easyocr-latin-g2-f16.gguf", "", "EasyOCR Latin Gen2 CRNN recognizer (local conversion)",
      "16 MB", "apache-2.0", "https://github.com/JaidedAI/EasyOCR" },
    // Waraqa v1 Arabic printed-line CTC recognizer (11.78M, Apache-2.0):
    // upstream ieasybooks-org/waraqa @e4832897 converted by
    // models/convert-waraqa-to-gguf.py and quantized with crispembed-quantize.
    // F16 is the reference; Q6_K is the smallest safe default (0/844 argmax
    // mismatches on the 9-line sweep); Q8_0 is the conservative quant.
    // `waraqa-v1` is the engine's default recognizer alias and resolves to F16.
    { "waraqa-v1", "waraqa-v1-f16.gguf",
      "https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/4576dd702241ac12a2798625b6d1be7d503b165a/"
      "waraqa-v1-f16.gguf",
      "Waraqa v1 F16 Arabic printed-line CTC recognizer (default, --ocr-engine waraqa)", "24 MB", "apache-2.0",
      "https://huggingface.co/cstr/waraqa-v1-GGUF" },
    { "waraqa-v1-f16", "waraqa-v1-f16.gguf",
      "https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/4576dd702241ac12a2798625b6d1be7d503b165a/"
      "waraqa-v1-f16.gguf",
      "Waraqa v1 F16 Arabic printed-line CTC recognizer (--ocr-engine waraqa)", "24 MB", "apache-2.0",
      "https://huggingface.co/cstr/waraqa-v1-GGUF" },
    { "waraqa-v1-q6_k", "waraqa-v1-q6_k.gguf",
      "https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/4576dd702241ac12a2798625b6d1be7d503b165a/"
      "waraqa-v1-q6_k.gguf",
      "Waraqa v1 Q6_K Arabic printed-line CTC recognizer (--ocr-engine waraqa)", "12.3 MB", "apache-2.0",
      "https://huggingface.co/cstr/waraqa-v1-GGUF" },
    { "waraqa-v1-q8_0", "waraqa-v1-q8_0.gguf",
      "https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/4576dd702241ac12a2798625b6d1be7d503b165a/"
      "waraqa-v1-q8_0.gguf",
      "Waraqa v1 Q8_0 Arabic printed-line CTC recognizer (--ocr-engine waraqa)", "13.2 MB", "apache-2.0",
      "https://huggingface.co/cstr/waraqa-v1-GGUF" },
    { "waraqa-v1-q4_k", "waraqa-v1-q4_k.gguf",
      "https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/396c526824f4e2b4c202c8ed1a35a2a766577039/"
      "waraqa-v1-q4_k.gguf",
      "Waraqa v1 Q4_K Arabic printed-line CTC recognizer (--ocr-engine waraqa)", "7.9 MB", "apache-2.0",
      "https://huggingface.co/cstr/waraqa-v1-GGUF" },
    // HeOCR Hebrew line reader (HeOCR/heocr-reader-handwriting v1.4, 31.17M,
    // Apache-2.0, HTR-VT + CTC): converted by models/convert-heocr-to-gguf.py
    // and quantized with crispembed-quantize; F16 and Q8_0 published on the Hub
    // (cstr/heocr-handwriting-v1.4-GGUF rev b247c2fe).
    // `heocr-handwriting-v1.4` is the engine's default recognizer alias and
    // resolves to F16; Q8_0 is the conservative quant (2/2274 argmax mismatches,
    // the differing stress line reads as the published int8 ONNX).
    { "heocr-handwriting-v1.4", "heocr-handwriting-v1.4-f16.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF/resolve/b247c2fe613b877c5be8bbd4a3c5eb5983c85cb9/"
      "heocr-handwriting-v1.4-f16.gguf",
      "HeOCR Hebrew handwriting line reader v1.4 F16 (default, --ocr-engine heocr)", "63 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF" },
    { "heocr-handwriting-v1.4-f16", "heocr-handwriting-v1.4-f16.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF/resolve/b247c2fe613b877c5be8bbd4a3c5eb5983c85cb9/"
      "heocr-handwriting-v1.4-f16.gguf",
      "HeOCR Hebrew handwriting line reader v1.4 F16 (--ocr-engine heocr)", "63 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF" },
    { "heocr-handwriting-v1.4-q8_0", "heocr-handwriting-v1.4-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF/resolve/b247c2fe613b877c5be8bbd4a3c5eb5983c85cb9/"
      "heocr-handwriting-v1.4-q8_0.gguf",
      "HeOCR Hebrew handwriting line reader v1.4 Q8_0 (--ocr-engine heocr)", "41 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF" },
    // HeOCR 48 px CRNN print family (heocr.crnn.line.v1; Apache-2.0), converted by
    // models/convert-heocr-crnn-to-gguf.py (print v1.1 / modern v1.1 / literature v1.0 /
    // pointed v2.0 / fullypointed v1.0 / table v1.2). Engine 32, gate CRISPEMBED_HEOCR_CRNN_OCR;
    // unified -m arch heocr_crnn. F16 is the default alias, Q8_0 the conservative quant
    // (tests/results/heocr-crnn/20270101/quant-sweep.json).
    { "heocr-print", "heocr-print-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-print-v1.1", "heocr-print-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-print-f16", "heocr-print-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-print-v1.1-f16", "heocr-print-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-print-q8_0", "heocr-print-v1.1-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.1 Q8_0 (--ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-print-v1.1-q8_0", "heocr-print-v1.1-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF/resolve/e1492d4e7881f4eb666a6552d0c2b5470f6a0dce/"
      "heocr-print-v1.1-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.1 Q8_0 (--ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-print-v1.1-GGUF" },
    { "heocr-modern", "heocr-modern-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-modern-v1.1", "heocr-modern-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-modern-f16", "heocr-modern-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-modern-v1.1-f16", "heocr-modern-v1.1-f16.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.1 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-modern-q8_0", "heocr-modern-v1.1-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.1 Q8_0 (--ocr-engine heocr-crnn)", "9 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-modern-v1.1-q8_0", "heocr-modern-v1.1-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF/resolve/ad4de4cdde2dfd1dc02f9d60369b66fa78451e05/"
      "heocr-modern-v1.1-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.1 Q8_0 (--ocr-engine heocr-crnn)", "9 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-modern-v1.1-GGUF" },
    { "heocr-literature", "heocr-literature-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-literature-v1.0", "heocr-literature-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-literature-f16", "heocr-literature-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-literature-v1.0-f16", "heocr-literature-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "29 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-literature-q8_0", "heocr-literature-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.0 Q8_0 (--ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-literature-v1.0-q8_0", "heocr-literature-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF/resolve/3f816680ffa652e74a83984874a22038ab1dec1d/"
      "heocr-literature-v1.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.0 Q8_0 (--ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-literature-v1.0-GGUF" },
    { "heocr-pointed", "heocr-pointed-v2.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v2.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-pointed-v2.0", "heocr-pointed-v2.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v2.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-pointed-f16", "heocr-pointed-v2.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v2.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-pointed-v2.0-f16", "heocr-pointed-v2.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v2.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-pointed-q8_0", "heocr-pointed-v2.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v2.0 Q8_0 (--ocr-engine heocr-crnn)", "18 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-pointed-v2.0-q8_0", "heocr-pointed-v2.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF/resolve/dcdcf897573565b4cba90847afed2e8f6611a1cf/"
      "heocr-pointed-v2.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v2.0 Q8_0 (--ocr-engine heocr-crnn)", "18 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-pointed-v2.0-GGUF" },
    { "heocr-fullypointed", "heocr-fullypointed-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-fullypointed-v1.0", "heocr-fullypointed-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-fullypointed-f16", "heocr-fullypointed-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-fullypointed-v1.0-f16", "heocr-fullypointed-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.0 F16 (default, --ocr-engine heocr-crnn)", "30 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-fullypointed-q8_0", "heocr-fullypointed-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.0 Q8_0 (--ocr-engine heocr-crnn)", "18 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-fullypointed-v1.0-q8_0", "heocr-fullypointed-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF/resolve/b541b51062848132fac64fc8ea5af867978c0541/"
      "heocr-fullypointed-v1.0-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.0 Q8_0 (--ocr-engine heocr-crnn)", "18 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-fullypointed-v1.0-GGUF" },
    { "heocr-table", "heocr-table-v1.2-f16.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.2 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    { "heocr-table-v1.2", "heocr-table-v1.2-f16.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.2 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    { "heocr-table-f16", "heocr-table-v1.2-f16.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.2 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    { "heocr-table-v1.2-f16", "heocr-table-v1.2-f16.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-f16.gguf",
      "HeOCR 48 px CRNN line reader v1.2 F16 (default, --ocr-engine heocr-crnn)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    { "heocr-table-q8_0", "heocr-table-v1.2-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.2 Q8_0 (--ocr-engine heocr-crnn)", "9 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    { "heocr-table-v1.2-q8_0", "heocr-table-v1.2-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF/resolve/7b8800ac1618a55a36a43355a1a3aefdf2192e91/"
      "heocr-table-v1.2-q8_0.gguf",
      "HeOCR 48 px CRNN line reader v1.2 Q8_0 (--ocr-engine heocr-crnn)", "9 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-table-v1.2-GGUF" },
    // HeOCR Hebrew handwriting mobile line reader (HeOCR/heocr-reader-handwriting-mobile
    // v1.0, 7.32M, Apache-2.0, HTR-VT + CTC, 4 layers 256d): converted by the
    // generalised models/convert-heocr-to-gguf.py (per-channel int8 DequantizeLinear
    // conv weights + per-column MatMulInteger, topology read from the graph) and
    // quantized with crispembed-quantize; F16 and Q8_0 published on the Hub
    // (cstr/heocr-handwriting-mobile-v1.0-GGUF rev 5965a41f).
    // `heocr-handwriting-mobile` resolves to F16; Q8_0 is the conservative quant
    // (8/9 stress lines, 0/2274 argmax mismatches).
    { "heocr-handwriting-mobile", "heocr-handwriting-mobile-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF/resolve/5965a41fb7a418ec125d8bb69778b87dd764cd83/"
      "heocr-handwriting-mobile-v1.0-f16.gguf",
      "HeOCR Hebrew handwriting mobile line reader v1.0 F16 (default, --ocr-engine heocr)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF" },
    { "heocr-handwriting-mobile-f16", "heocr-handwriting-mobile-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF/resolve/5965a41fb7a418ec125d8bb69778b87dd764cd83/"
      "heocr-handwriting-mobile-v1.0-f16.gguf",
      "HeOCR Hebrew handwriting mobile line reader v1.0 F16 (--ocr-engine heocr)", "16 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF" },
    { "heocr-handwriting-mobile-q8_0", "heocr-handwriting-mobile-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF/resolve/5965a41fb7a418ec125d8bb69778b87dd764cd83/"
      "heocr-handwriting-mobile-v1.0-q8_0.gguf",
      "HeOCR Hebrew handwriting mobile line reader v1.0 Q8_0 (--ocr-engine heocr)", "13 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF" },
    // PyLaia HOME-Alcar medieval Latin line recognizer (Teklia/pylaia-home-alcar,
    // MIT, 5.36M, CNN + 3x BiLSTM + CTC, H=128): converted by
    // models/convert-pylaia-to-gguf.py and quantized with crispembed-quantize;
    // F16 and Q8_0 published on the Hub (cstr/pylaia-home-alcar-GGUF rev
    // 7d5bf46b). `pylaia-home-alcar` is the engine's default recognizer alias
    // and resolves to F16; Q8_0 is the conservative quant (9/9 stress lines
    // decoded equal to the reference).
    { "pylaia-home-alcar", "pylaia-home-alcar-f16.gguf",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF/resolve/7d5bf46b4643ad32b74c01bd2395790d627f7a4b/"
      "pylaia-home-alcar-f16.gguf",
      "PyLaia HOME-Alcar medieval Latin line OCR F16 (default, --ocr-engine pylaia)", "10.7 MB", "mit",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF" },
    { "pylaia-home-alcar-f16", "pylaia-home-alcar-f16.gguf",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF/resolve/7d5bf46b4643ad32b74c01bd2395790d627f7a4b/"
      "pylaia-home-alcar-f16.gguf",
      "PyLaia HOME-Alcar medieval Latin line OCR F16 (--ocr-engine pylaia)", "10.7 MB", "mit",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF" },
    { "pylaia-home-alcar-q8_0", "pylaia-home-alcar-q8_0.gguf",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF/resolve/7d5bf46b4643ad32b74c01bd2395790d627f7a4b/"
      "pylaia-home-alcar-q8_0.gguf",
      "PyLaia HOME-Alcar medieval Latin line OCR Q8_0 (--ocr-engine pylaia)", "5.8 MB", "mit",
      "https://huggingface.co/cstr/pylaia-home-alcar-GGUF" },
    // Muharaf Arabic handwriting line CTC (sdkv2/muharaf-arabic-ocr, MIT, 4.25M
    // params, CNN + attention height pooling + 4L Transformer + CTC): converted
    // by models/convert-muharaf-to-gguf.py and quantized with crispembed-quantize
    // (cstr/muharaf-arabic-ocr-GGUF rev 6f9554db). `muharaf-arabic-ocr` is the
    // engine's default recognizer alias and resolves to F16; Q8_0 keeps all
    // 11 stress lines and the 100-line panel CER identical to F16.
    { "muharaf-arabic-ocr", "muharaf-arabic-ocr-f16.gguf",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF/resolve/6f9554db6a931df8364c0d85fbfa941854638366/"
      "muharaf-arabic-ocr-f16.gguf",
      "Muharaf Arabic handwriting line CTC F16 (default, --ocr-engine muharaf)", "10.5 MB", "mit",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF" },
    { "muharaf-arabic-ocr-f16", "muharaf-arabic-ocr-f16.gguf",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF/resolve/6f9554db6a931df8364c0d85fbfa941854638366/"
      "muharaf-arabic-ocr-f16.gguf",
      "Muharaf Arabic handwriting line CTC F16 (--ocr-engine muharaf)", "10.5 MB", "mit",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF" },
    { "muharaf-arabic-ocr-q8_0", "muharaf-arabic-ocr-q8_0.gguf",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF/resolve/6f9554db6a931df8364c0d85fbfa941854638366/"
      "muharaf-arabic-ocr-q8_0.gguf",
      "Muharaf Arabic handwriting line CTC Q8_0 (--ocr-engine muharaf)", "7.4 MB", "mit",
      "https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF" },
    // medieval-data TrOCR medieval-script recognizers (trocr-medieval-{base,print,textualis},
    // MIT; base microsoft/trocr-base-handwritten MIT; CATMuS/medieval fine-tunes),
    // converted by models/convert-trocr-to-gguf.py and quantized with
    // crispembed-quantize. F16 and Q8_0 published on the Hub; aliases resolve F16.
    { "trocr-medieval-base", "trocr-medieval-base-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-f16.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) F16 (default)", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-base-f16", "trocr-medieval-base-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-f16.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-base-q8_0", "trocr-medieval-base-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-q8_0.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-print", "trocr-medieval-print-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-f16.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) F16 (default)", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-print-f16", "trocr-medieval-print-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-f16.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-print-q8_0", "trocr-medieval-print-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-q8_0.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-textualis", "trocr-medieval-textualis-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-f16.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) F16 (default)", "669.3 MB",
      "mit", "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    { "trocr-medieval-textualis-f16", "trocr-medieval-textualis-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-f16.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    { "trocr-medieval-textualis-q8_0", "trocr-medieval-textualis-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-q8_0.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    // PP-LCNet text-line orientation: PaddlePaddle/PP-LCNet_x1_0_textline_ori
    // @cd237a44 via models/convert-pplcnet-orientation-to-gguf.py, checked
    // against Paddle's predictor by tools/ci-heavy/pplcnet_orientation.sh.
    { "pplcnet-textline-ori", "PP-LCNet_x1_0_textline_ori-f16.gguf",
      "https://huggingface.co/cstr/PP-LCNet_x1_0_textline_ori-GGUF/resolve/main/PP-LCNet_x1_0_textline_ori-f16.gguf",
      "PP-LCNet x1.0 text-line 0/180 orientation classifier (F16 pointwise, F32 BN/depthwise/head)", "4.7 MB",
      "apache-2.0", "https://huggingface.co/cstr/PP-LCNet_x1_0_textline_ori-GGUF" },
    // medieval-data TrOCR medieval-script recognizers (trocr-medieval-{base,print,textualis},
    // MIT; base microsoft/trocr-base-handwritten MIT; CATMuS/medieval fine-tunes),
    // converted by models/convert-trocr-to-gguf.py and quantized with
    // crispembed-quantize. F16 and Q8_0 published on the Hub; aliases resolve F16.
    { "trocr-medieval-base", "trocr-medieval-base-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-f16.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) F16 (default)", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-base-f16", "trocr-medieval-base-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-f16.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-base-q8_0", "trocr-medieval-base-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF/resolve/5e3e90c7fcad2a62570e10f7b253aa94c1b23efe/"
      "trocr-medieval-base-q8_0.gguf",
      "TrOCR medieval base line OCR (medieval-data/trocr-medieval-base, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-base-GGUF" },
    { "trocr-medieval-print", "trocr-medieval-print-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-f16.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) F16 (default)", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-print-f16", "trocr-medieval-print-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-f16.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-print-q8_0", "trocr-medieval-print-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF/resolve/50ec3edbc4d76fbce3eac112f92f7d8badb7e611/"
      "trocr-medieval-print-q8_0.gguf",
      "TrOCR medieval print line OCR (medieval-data/trocr-medieval-print, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-print-GGUF" },
    { "trocr-medieval-textualis", "trocr-medieval-textualis-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-f16.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) F16 (default)", "669.3 MB",
      "mit", "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    { "trocr-medieval-textualis-f16", "trocr-medieval-textualis-f16.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-f16.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) F16", "669.3 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    { "trocr-medieval-textualis-q8_0", "trocr-medieval-textualis-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF/resolve/611db8a96acd440be297b1f660ec675c0808f9cf/"
      "trocr-medieval-textualis-q8_0.gguf",
      "TrOCR medieval textualis line OCR (medieval-data/trocr-medieval-textualis, MIT) Q8_0", "417.8 MB", "mit",
      "https://huggingface.co/cstr/trocr-medieval-textualis-GGUF" },
    // PP-LCNet text-line orientation: PaddlePaddle/PP-LCNet_x1_0_textline_ori
    // @cd237a44 via models/convert-pplcnet-orientation-to-gguf.py, checked
    // against Paddle's predictor by tools/ci-heavy/pplcnet_orientation.sh.
    { "pplcnet-textline-ori", "PP-LCNet_x1_0_textline_ori-f16.gguf",
      "https://huggingface.co/cstr/PP-LCNet_x1_0_textline_ori-GGUF/resolve/main/PP-LCNet_x1_0_textline_ori-f16.gguf",
      "PP-LCNet x1.0 text-line 0/180 orientation classifier (F16 pointwise, F32 BN/depthwise/head)", "4.7 MB",
      "apache-2.0", "https://huggingface.co/cstr/PP-LCNet_x1_0_textline_ori-GGUF" },

    { "surya-det", "surya-det-f16.gguf", "https://huggingface.co/cstr/surya-det-GGUF/resolve/main/surya-det-f16.gguf",
      "surya-ocr-2 text detection (EfficientViT segformer, 38M, 91 langs; commercial use limited)", "73 MB",
      "openrail-m", "https://huggingface.co/cstr/surya-det-GGUF" },

    { "mixtex-zhen", "mixtex-zhen-f16.gguf", "", "MixTex Chinese+English LaTeX OCR (Swin-Tiny+RoBERTa, 86M)", "165 MB",
      "apache-2.0", "" },

    { "trocr-printed", "trocr-small-printed-q8_0.gguf",
      "https://huggingface.co/cstr/trocr-small-printed-GGUF/resolve/main/trocr-small-printed-q8_0.gguf",
      "TrOCR text recognition (DeiT+Transformer, printed)", "63 MB", "mit",
      "https://huggingface.co/cstr/trocr-small-printed-GGUF" },

    { "layout-heron", "layout-heron-f32.gguf",
      "https://huggingface.co/cstr/layout-heron-gguf/resolve/main/layout-heron-f32.gguf",
      "RT-DETRv2 document layout detection (ResNet-50+Transformer, 17 classes)", "161 MB", "apache-2.0",
      "https://huggingface.co/cstr/layout-heron-gguf" },

    { "qari-ocr", "qari-ocr-2b-q4_k.gguf",
      "https://huggingface.co/cstr/qari-ocr-crispembed-GGUF/resolve/main/qari-ocr-2b-q4_k.gguf",
      "Qari Arabic OCR with diacritics (Qwen2-VL-2B fine-tune)", "1300 MB", "apache-2.0",
      "https://huggingface.co/cstr/qari-ocr-crispembed-GGUF" },

    { "granite-vision", "granite-vision-3.3-2b-q8_0-vis-f16.gguf",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF/resolve/1f751fe8a902bf6dd632ed967cfc80dd9114e7f5/"
      "granite-vision-3.3-2b-q8_0-vis-f16.gguf",
      "Granite Vision 3.3-2B OCR Q8_0, F16 vision and projector", "3474 MB", "apache-2.0",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF" },

    { "granite-vision-q4k", "granite-vision-3.3-2b-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF/resolve/1f751fe8a902bf6dd632ed967cfc80dd9114e7f5/"
      "granite-vision-3.3-2b-q4_k-mixed.gguf",
      "Granite Vision 3.3-2B mixed Q4_K, F16 vision, Q8 attention and Q6 down projections (experimental)", "2699 MB",
      "apache-2.0", "https://huggingface.co/cstr/granite-vision-crispembed-GGUF" },

    { "granite-vision-f16", "granite-vision-3.3-2b-f16.gguf",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF/resolve/64c137eab189a949d5cb759daec363fc43807938/"
      "granite-vision-3.3-2b-f16.gguf",
      "Granite Vision 3.3-2B OCR F16", "5649 MB", "apache-2.0",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF" },

    { "granite-vision-q8-legacy", "granite-vision-3.3-2b-q8_0.gguf",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF/resolve/64c137eab189a949d5cb759daec363fc43807938/"
      "granite-vision-3.3-2b-q8_0.gguf",
      "Granite Vision 3.3-2B legacy Q8_0", "3214 MB", "apache-2.0",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF" },

    { "granite-vision-q4k-legacy", "granite-vision-3.3-2b-q4_k.gguf",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF/resolve/64c137eab189a949d5cb759daec363fc43807938/"
      "granite-vision-3.3-2b-q4_k.gguf",
      "Granite Vision 3.3-2B legacy Q4_K with Q4_0 vision matrices", "1915 MB", "apache-2.0",
      "https://huggingface.co/cstr/granite-vision-crispembed-GGUF" },

    // dots.ocr removed — license is NOT pure MIT (supplemental PRC agreement
    // with unilateral amendment clause, mandatory attribution, use restrictions).
    // Code kept in feat/dots-ocr branch only.

    { "firered-ocr", "firered-ocr-q8_0-54066dbb0feb.gguf",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/resolve/"
      "fa262802ee549d598838a76f3f029906977b0404/firered-ocr-q8_0-54066dbb0feb.gguf",
      "FireRed-OCR Q8_0 (Qwen3-VL 2B, BPE, tables and LaTeX)", "2292 MB", "apache-2.0",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF" },

    { "firered-ocr-f16", "firered-ocr-f16-a1063df80809.gguf",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/resolve/"
      "21921fd09819a1c0d1f71b2d9e185d4efeed4799/firered-ocr-f16-a1063df80809.gguf",
      "FireRed-OCR F16 (Qwen3-VL 2B, BPE, tables and LaTeX)", "4888 MB", "apache-2.0",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF" },

    { "firered-ocr-q4k", "firered-ocr-q4_k.gguf",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/resolve/main/firered-ocr-q4_k.gguf",
      "FireRed-OCR Q4_K (legacy, no tokenizer, emits token IDs, use firered-ocr)", "1577 MB", "apache-2.0",
      "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF" },

    { "nafnet-denoise", "nafnet-sidd-w32-q8_0.gguf",
      "https://huggingface.co/cstr/nafnet-sidd-GGUF/resolve/main/nafnet-sidd-w32-q8_0.gguf",
      "NAFNet image denoising (U-Net, 29M params, SIDD-trained)", "30 MB", "mit",
      "https://huggingface.co/cstr/nafnet-sidd-GGUF" },

    { "safmn-x4", "safmn-x4-f32.gguf", "https://huggingface.co/cstr/safmn-sr-GGUF/resolve/main/safmn-x4-f32.gguf",
      "SAFMN 4x super-resolution (228K params, ICCV 2023)", "0.9 MB", "apache-2.0",
      "https://huggingface.co/cstr/safmn-sr-GGUF" },

    { "esrgan-x4", "esrgan-x4-f32.gguf", "https://huggingface.co/cstr/esrgan-sr-GGUF/resolve/main/esrgan-x4-f32.gguf",
      "Real-ESRGAN 4x SR (SRVGGNetCompact, 620K params, BSD-3)", "2.4 MB", "bsd-3-clause",
      "https://huggingface.co/cstr/esrgan-sr-GGUF" },

    // --- Image segmentation ---

    // F16 matches F32 at every stage (docs/sam2.md); Q8_0 is not published (mask IoU down to 0.9895).
    { "sam2.1-hiera-tiny", "sam2.1-hiera-tiny-f16.gguf",
      "https://huggingface.co/cstr/sam2.1-hiera-tiny-GGUF/resolve/main/sam2.1-hiera-tiny-f16.gguf",
      "SAM 2.1 Hiera-tiny image segmentation with point/box prompts (31M params, image mode, F16)", "63 MB",
      "apache-2.0", "https://huggingface.co/cstr/sam2.1-hiera-tiny-GGUF" },

    { "sam2.1-hiera-tiny-f32", "sam2.1-hiera-tiny-f32.gguf",
      "https://huggingface.co/cstr/sam2.1-hiera-tiny-GGUF/resolve/main/sam2.1-hiera-tiny-f32.gguf",
      "SAM 2.1 Hiera-tiny image segmentation, F32 reference weights (31M params, image mode)", "125 MB", "apache-2.0",
      "https://huggingface.co/cstr/sam2.1-hiera-tiny-GGUF" },

    { "tps-loc", "tps-loc-f32.gguf", "https://huggingface.co/cstr/tps-loc-GGUF/resolve/main/tps-loc-f32.gguf",
      "TPS localization CNN for document dewarping (108K params, 20 control points)", "0.4 MB", "apache-2.0",
      "https://huggingface.co/cstr/tps-loc-GGUF" },

    // HeOCR page-level helpers (no text output): UVDoc flattening (MIT) and
    // scan-table detector + continuation head (Apache-2.0). Converted by
    // models/convert-uvdoc-to-gguf.py and models/convert-heocr-table-det-to-gguf.py;
    // C ABI crispembed_{uvdoc,heocr_table_det}_*, CLI --flatten-page / --table-detect,
    // env gates CRISPEMBED_UVDOC / CRISPEMBED_HEOCR_TABLE_DET (default-off).
    { "uvdoc", "heocr-flatten-uvdoc-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF/resolve/687399ded7eb5808011386ef4d7a60d24adfeab0/"
      "heocr-flatten-uvdoc-v1.0-f16.gguf",
      "UVDoc page flattening helper v1.0 F16 (--flatten-page, CRISPEMBED_UVDOC=1)", "16 MB", "mit",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF" },
    { "uvdoc-q8_0", "heocr-flatten-uvdoc-v1.0-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF/resolve/687399ded7eb5808011386ef4d7a60d24adfeab0/"
      "heocr-flatten-uvdoc-v1.0-q8_0.gguf",
      "UVDoc page flattening helper v1.0 Q8_0 (--flatten-page, CRISPEMBED_UVDOC=1)", "9 MB", "mit",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF" },
    { "heocr-flatten-uvdoc", "heocr-flatten-uvdoc-v1.0-f16.gguf",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF/resolve/687399ded7eb5808011386ef4d7a60d24adfeab0/"
      "heocr-flatten-uvdoc-v1.0-f16.gguf",
      "UVDoc page flattening helper v1.0 F16 (--flatten-page, CRISPEMBED_UVDOC=1)", "16 MB", "mit",
      "https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF" },
    { "heocr-table-det", "heocr-scan-table-detector-v1.3-f16.gguf",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF/resolve/"
      "7c2eed40b077eeeaa3b51e09381527b7f0900a01/"
      "heocr-scan-table-detector-v1.3-f16.gguf",
      "HeOCR scan-table detector v1.3 F16 (--table-detect, CRISPEMBED_HEOCR_TABLE_DET=1)", "0.4 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF" },
    { "heocr-table-det-q8_0", "heocr-scan-table-detector-v1.3-q8_0.gguf",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF/resolve/"
      "7c2eed40b077eeeaa3b51e09381527b7f0900a01/"
      "heocr-scan-table-detector-v1.3-q8_0.gguf",
      "HeOCR scan-table detector v1.3 Q8_0 (--table-detect, CRISPEMBED_HEOCR_TABLE_DET=1)", "0.3 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF" },
    { "heocr-table-detector", "heocr-scan-table-detector-v1.3-f16.gguf",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF/resolve/"
      "7c2eed40b077eeeaa3b51e09381527b7f0900a01/"
      "heocr-scan-table-detector-v1.3-f16.gguf",
      "HeOCR scan-table detector v1.3 F16 (--table-detect, CRISPEMBED_HEOCR_TABLE_DET=1)", "0.4 MB", "apache-2.0",
      "https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF" },

    // --- Text super-resolution ---

    { "tbsrn-telescope", "tbsrn-telescope-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/tbsrn-telescope-f16.gguf",
      "TBSRN text-line SR (1.1M params, PaddleOCR Telescope)", "2.2 MB", "Apache-2.0",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "pan-x4", "pan-x4-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/pan-x4-f16.gguf",
      "PAN 4x image SR (272K params, PaddleGAN)", "0.5 MB", "Apache-2.0",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "hat-sr-x4", "hat-sr-x4-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/hat-sr-x4-f16.gguf",
      "HAT 4x SR (21M params, CVPR 2023 SOTA)", "40 MB", "apache-2.0",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "swinir-sr-x4", "swinir-light-x4-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/swinir-light-x4-f16.gguf",
      "SwinIR-light 4x SR (930K params)", "15 MB", "Apache-2.0",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "dat-sr-x2", "dat-light-x2-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/dat-light-x2-f16.gguf",
      "DAT-light 2x SR (830K params, ICCV 2023, dual attention)", "38 MB", "Apache-2.0",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "restormer-denoise", "restormer-denoise-f16.gguf",
      "https://huggingface.co/cstr/text-super-resolution-gguf/resolve/main/restormer-denoise-f16.gguf",
      "Restormer image restoration (26M params, CVPR 2022)", "50 MB", "mit",
      "https://huggingface.co/cstr/text-super-resolution-gguf" },

    { "scunet-color", "scunet-color-f32.gguf",
      "https://huggingface.co/cstr/scunet-GGUF/resolve/main/scunet-color-f32.gguf",
      "SCUNet color denoising (Swin-Conv-UNet, 18M params, SIDD)", "69 MB", "apache-2.0",
      "https://huggingface.co/cstr/scunet-GGUF" },

    // Canonical lowercase repo id; cstr/InstructIR-GGUF only worked via
    // HuggingFace's case redirect.
    { "instructir", "instructir-f16.gguf",
      "https://huggingface.co/cstr/instructir-GGUF/resolve/main/instructir-f16.gguf",
      "InstructIR all-in-one restoration (NAFNet+ICB, 16M params, 7 tasks)", "32 MB", "MIT",
      "https://huggingface.co/cstr/instructir-GGUF" },

    // Back on f16, halving the download. The F16 defect was a shape bug in this
    // repo — the quantizer flattens 4-D conv weights to 2-D and three hidden
    // widths were read off ne[3] — fixed in src/adair.cpp (67ec560c). The f16 is
    // now uploaded and pinned; against the f32 on the same input it is
    // cos 0.99999994, max 1 LSB, mean 115.369 vs 115.370.
    // Repo id is the canonical lowercase one — cstr/AdaIR-GGUF only worked via
    // HuggingFace's case redirect.
    { "adair-5d", "adair-5d-f16.gguf", "https://huggingface.co/cstr/adair-GGUF/resolve/main/adair-5d-f16.gguf",
      "AdaIR all-in-one restoration (Restormer+AFLB+FFT, 28.8M params, 5 tasks)", "59 MB", "MIT",
      "https://huggingface.co/cstr/adair-GGUF" },

    // text-sr: NAFNet-SR engine — no default model; supply a custom trained GGUF.
    { "text-sr", "text-sr-nafnet.gguf", "", "NAFNet-SR text super-resolution engine (custom trained model required)",
      "", "apache-2.0", "" },

    // License: weights inherit the Qwen RESEARCH LICENSE of Qwen2.5-VL-3B (non-commercial);
    // engine gate CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1. tests/results/licenses/registry-qwen-audit.json
    { "qwen2vl-3b", "qwen2.5-vl-3b-q4_k.gguf",
      "https://huggingface.co/cstr/qwen2.5-vl-3b-crispembed-GGUF/resolve/main/qwen2.5-vl-3b-q4_k.gguf",
      "Qwen2.5-VL-3B VLM OCR (32-layer ViT + 36-layer Qwen2.5, German docs; non-commercial)", "2610 MB",
      "qwen-research", "https://huggingface.co/cstr/qwen2.5-vl-3b-crispembed-GGUF" },

    { "olmocr-2-7b", "olmocr-2-7b-q4_k.gguf",
      "https://huggingface.co/cstr/olmOCR-2-7B-1025-GGUF/resolve/main/olmocr-2-7b-q4_k.gguf",
      "olmOCR-2-7B document OCR (Qwen2.5-VL-7B fine-tune, markdown+front-matter output)", "5468 MB", "apache-2.0",
      "https://huggingface.co/allenai/olmOCR-2-7B-1025" },

    { "smoldocling", "smoldocling-q8_0.gguf",
      "https://huggingface.co/cstr/smoldocling-GGUF/resolve/main/smoldocling-q8_0.gguf",
      "SmolDocling-256M Q8_0 DocTags (experimental-only for general page OCR; can repeat on degraded scans)", "261 MB",
      "cdla-permissive-2.0", "https://huggingface.co/ds4sd/SmolDocling-256M-preview" },

    { "qwen3vl-2b", "qwen3-vl-2b-q4_k.gguf",
      "https://huggingface.co/cstr/qwen3-vl-2b-crispembed-gguf/resolve/main/qwen3-vl-2b-q4_k.gguf",
      "Qwen3-VL-2B Q4_K (experimental-only for general page OCR; forms, degraded scans and tables exceeded 3% CER)",
      "1590 MB", "apache-2.0", "https://huggingface.co/cstr/qwen3-vl-2b-crispembed-gguf" },

    { "german-ocr-3.1", "german-ocr-3.1-q4_k.gguf",
      "https://huggingface.co/cstr/german-ocr-3.1-crispembed-GGUF/resolve/main/german-ocr-3.1-q4_k.gguf",
      "German-OCR-3.1 VLM (Qwen2-VL-2B fine-tune, German invoices/forms/receipts)", "1684 MB", "apache-2.0",
      "https://huggingface.co/keyvan-ai/german-ocr-3.1" },

    // License: weights inherit the Qwen RESEARCH LICENSE of Qwen2.5-VL-3B (non-commercial);
    // engine gate CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1. tests/results/licenses/registry-qwen-audit.json
    { "nanonets-ocr-s", "nanonets-ocr-s-q4_k.gguf",
      "https://huggingface.co/cstr/nanonets-ocr-s-crispembed-GGUF/resolve/main/nanonets-ocr-s-q4_k.gguf",
      "Nanonets-OCR-s VLM OCR (Qwen2.5-VL-3B fine-tune, 12+ languages; non-commercial)", "2610 MB", "qwen-research",
      "https://huggingface.co/cstr/nanonets-ocr-s-crispembed-GGUF" },

    { "nanonets-ocr2-1.5b", "nanonets-ocr2-1.5b-q4_k.gguf",
      "https://huggingface.co/cstr/nanonets-ocr2-1.5b-crispembed-GGUF/resolve/main/nanonets-ocr2-1.5b-q4_k.gguf",
      "Nanonets-OCR2-1.5B VLM OCR (Qwen2-VL pruned 16L, 12+ languages incl. German)", "1346 MB", "apache-2.0",
      "https://huggingface.co/cstr/nanonets-ocr2-1.5b-crispembed-GGUF" },

    // q8_0, NOT q4_k: q4_k was measured broken for this checkpoint and withdrawn
    // from the repo (llm_layer_0 cos 0.594995, anti-correlated by layer 2 — it
    // loads and emits confident text that is not on the page). q8_0 is
    // 0.998033/0.995498 against the blueprint reference and transcribes.
    // Needs MSAC two-scale tiling AND the h2ogpt2 prompt template with no BOS;
    // all three are runtime-side and were the reason this model looked broken.
    // See PERFORMANCE.md "h2ovl-2b — resolved, and the quant ladder".
    { "h2ovl-mississippi-2b", "h2ovl-mississippi-2b-q8_0.gguf",
      "https://huggingface.co/cstr/h2ovl-mississippi-2b-crispembed-GGUF/resolve/main/h2ovl-mississippi-2b-q8_0.gguf",
      "H2OVL-Mississippi-2B VLM OCR (InternViT-300M + Danube-2-1.8B, OCRBench 782)", "2592 MB", "apache-2.0",
      "https://huggingface.co/cstr/h2ovl-mississippi-2b-crispembed-GGUF" },

    { "h2ovl-mississippi-800m", "h2ovl-800m-q4_k.gguf",
      "https://huggingface.co/cstr/h2ovl-800m-crispembed-GGUF/resolve/main/h2ovl-800m-q4_k.gguf",
      "H2OVL-Mississippi-0.8B VLM OCR (InternViT-300M + Danube-3-0.5B, OCRBench 751, edge)", "644 MB", "apache-2.0",
      "https://huggingface.co/cstr/h2ovl-800m-crispembed-GGUF" },

    { "internvl2-2b", "internvl2.5-2b-q8_0.gguf",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/resolve/f57a449655f31262a83db61ca62be7f69d118502/"
      "internvl2.5-2b-q8_0.gguf",
      "InternVL2.5-2B OCR Q8_0, recommended for pages", "2242 MB", "mit",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF" },

    { "internvl2-2b-f16", "internvl2.5-2b-f16.gguf",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/resolve/f57a449655f31262a83db61ca62be7f69d118502/"
      "internvl2.5-2b-f16.gguf",
      "InternVL2.5-2B OCR F16, reference CPU profile", "4935 MB", "mit",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF" },

    { "internvl2-2b-q4k-legacy", "internvl2.5-2b-q4_k.gguf",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/resolve/f57a449655f31262a83db61ca62be7f69d118502/"
      "internvl2.5-2b-q4_k.gguf",
      "InternVL2.5-2B legacy Q4_K, may repeat long form text", "1432 MB", "mit",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF" },

    { "internvl2-2b-q4k", "internvl2.5-2b-q4_k-vis-f16.gguf",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/resolve/cb71d28e4f57b22468506ff99e11b5193b17891e/"
      "internvl2.5-2b-q4_k-vis-f16.gguf",
      "InternVL2.5-2B Q4_K decoder with restored F16 vision (experimental)", "1713 MB", "mit",
      "https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF" },

    { "internvl2-1b", "internvl2-1b-q8_0.gguf",
      "https://huggingface.co/cstr/internvl2-1b-crispembed-GGUF/resolve/3c5ec35f4d92b2a9f26c65139b31ea08dfd62dc1/"
      "internvl2-1b-q8_0.gguf",
      "InternVL2-1B Q8_0 (experimental-only for general page OCR; 11.43% mean CER on the six-page panel)", "1005 MB",
      "mit", "https://huggingface.co/cstr/internvl2-1b-crispembed-GGUF" },

    { "internvl2-1b-q4_k", "internvl2-1b-q4_k.gguf",
      "https://huggingface.co/cstr/internvl2-1b-crispembed-GGUF/resolve/main/internvl2-1b-q4_k.gguf",
      "InternVL2-1B Q4_K (experimental-only for general page OCR; 39.95% mean CER with the legacy runtime settings)",
      "758 MB", "mit", "https://huggingface.co/cstr/internvl2-1b-crispembed-GGUF" },

    { "glm-ocr", "glm-ocr-q8_0.gguf",
      "https://huggingface.co/cstr/glm-ocr-crispembed-GGUF/resolve/main/glm-ocr-q8_0.gguf",
      "GLM-OCR Q8_0 (clean-page OCR; experimental-only on forms and degraded scans)", "1.18 GB", "mit",
      "https://huggingface.co/cstr/glm-ocr-crispembed-GGUF" },

    // Qualified experimental format-2 CPU reader; requires all three Ovis gates
    // and the independently audited vision precision settings documented in docs/ovisocr2.md.
    { "josev2b-systemone", "josev2b-systemone-f32.gguf",
      "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF/resolve/bffe62522f826b4c33f2e731d5b870ced5150a17/"
      "josev2b-systemone-f32.gguf",
      "Josev-2B SystemOne joint-schema decisions (f32 packed; --systemone / POST /systemone; gated)", "7.66 GB",
      "apache-2.0", "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF" },
    { "moedern-1.5m", "moedern-1.5m-text-f32.gguf",
      "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-1.5M-CrispEmbed-GGUF/resolve/"
      "6f3b35143b3afdeeded7f77216b1ec072028fd5f/moedern-1.5m-text-f32.gguf",
      "MoEdernColBERT 1.5M raw-text query/document multivectors (f32 packed; gated CRISPEMBED_MOEDERN_*)", "7.0 MB",
      "apache-2.0", "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-1.5M-CrispEmbed-GGUF" },
    { "moedern-27m", "moedern-27m-text-f32.gguf",
      "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-27M-CrispEmbed-GGUF/resolve/"
      "351adfad4a52edf9e66baceb244e46d12856ca69/moedern-27m-text-f32.gguf",
      "MoEdernColBERT 27M raw-text query/document multivectors (f32 packed; gated CRISPEMBED_MOEDERN_* incl. _FAMILY)",
      "110 MB", "apache-2.0", "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-27M-CrispEmbed-GGUF" },
    { "moedern-115m", "moedern-115m-text-f32.gguf",
      "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-115M-CrispEmbed-GGUF/resolve/"
      "9c5bcf770287026b8e2a0b5e0f5187282b60711b/moedern-115m-text-f32.gguf",
      "MoEdernColBERT 115M raw-text query/document multivectors (f32 packed; gated CRISPEMBED_MOEDERN_* incl. _FAMILY)",
      "460 MB", "apache-2.0", "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-115M-CrispEmbed-GGUF" },
    // Nuqta native OCR uses a pinned tokenizer companion and bounded RGB input.
    { "nuqta-08b-q4k-experimental", "nuqta-08b-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf/resolve/"
      "727e469a9f6b203221a9c148e624b5101e6ee532/nuqta-08b-q4_k-mixed.gguf",
      "Nuqta Arabic OCR 0.8B mixed Q4_K (experimental, CPU, up to 1024 patches)", "731 MB", "apache-2.0",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf", nullptr, "nuqta-08b-tokenizer.json",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf/resolve/"
      "727e469a9f6b203221a9c148e624b5101e6ee532/nuqta-08b-tokenizer.json",
      "20 MB" },
    { "nuqta-08b-q4k-out8-experimental", "nuqta-08b-q4_k-mixed-out8.gguf",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf/resolve/"
      "727e469a9f6b203221a9c148e624b5101e6ee532/nuqta-08b-q4_k-mixed-out8.gguf",
      "Nuqta Arabic OCR 0.8B mixed Q4_K with Q8 layer 0 output (experimental, CPU, up to 1024 patches)", "732 MB",
      "apache-2.0", "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf", nullptr,
      "nuqta-08b-tokenizer.json",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf/resolve/"
      "727e469a9f6b203221a9c148e624b5101e6ee532/nuqta-08b-tokenizer.json",
      "20 MB" },
    { "nuqta-4b-q4k-experimental", "nuqta-4b-q4_k-position-f16.gguf",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf/resolve/"
      "ab8df11965a6b564247cca4dea6f51e7e8546e79/nuqta-4b-q4_k-position-f16.gguf",
      "Nuqta Arabic OCR 4B Q4_K with F16 vision position embedding (experimental, CPU, up to 1024 patches)", "3192 MB",
      "apache-2.0", "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf", nullptr,
      "nuqta-4b-tokenizer.json",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf/resolve/"
      "ab8df11965a6b564247cca4dea6f51e7e8546e79/nuqta-4b-tokenizer.json",
      "20 MB" },
    { "nuqta-4b-q4k-mix-experimental", "nuqta-4b-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf/resolve/"
      "ab8df11965a6b564247cca4dea6f51e7e8546e79/nuqta-4b-q4_k-mixed.gguf",
      "Nuqta Arabic OCR 4B mixed Q4_K with Q8 attention (experimental, CPU, up to 1024 patches)", "3404 MB",
      "apache-2.0", "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf", nullptr,
      "nuqta-4b-tokenizer.json",
      "https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf/resolve/"
      "ab8df11965a6b564247cca4dea6f51e7e8546e79/nuqta-4b-tokenizer.json",
      "20 MB" },
    // Experimental quantized publications (owner decision 7 November 2026). Quality per model and
    // variant: docs/quantized-models.md. Do not mix quantized vectors into an index built with F32.
    { "ultrabert-q4k-experimental", "ultrabert-embed-150m-q4_k-last-four-ffn.gguf",
      "https://huggingface.co/cstr/UltraBERT-Embed-150M-CrispEmbed-GGUF/resolve/"
      "5105fa99950961e1bfd82b7fd300b9912c5be0dc/"
      "ultrabert-embed-150m-q4_k-last-four-ffn.gguf",
      "UltraBERT-Embed-150M EXPERIMENTAL Q4_K (last-four FFN; min cos 0.9779, SciFact nDCG@10 -0.0018; do not mix with "
      "F32 index; gated CRISPEMBED_ULTRABERT=1 CRISPEMBED_ULTRABERT_QUANT=1 CRISPEMBED_ULTRABERT_UNICODE_PRETOKEN=1 "
      "CRISPEMBED_ULTRABERT_TRUNCATE=1, CPU)",
      "550 MB", "apache-2.0", "https://huggingface.co/cstr/UltraBERT-Embed-150M-CrispEmbed-GGUF" },
    { "moedern-27m-q4k-experimental", "moedern-27m-text-q4_k-mix.gguf",
      "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-27M-CrispEmbed-GGUF/resolve/"
      "5db7ae22876da3d2b1557ffb6a0180e05c3e6994/moedern-27m-text-q4_k-mix.gguf",
      "EXPERIMENTAL MoEdernColBERT 27M Q4_K_MIX (min token cos 0.9685; retrieval not measured; gated "
      "CRISPEMBED_MOEDERN_* incl. _FAMILY/_FAST/_QUANT/_Q4_K_PADDED/_Q4_K_MIXED)",
      "30.5 MB", "apache-2.0", "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-27M-CrispEmbed-GGUF" },
    { "moedern-115m-q4k-experimental", "moedern-115m-text-q4_k-mix.gguf",
      "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-115M-CrispEmbed-GGUF/resolve/"
      "8e14d8bbf5637c9823539d31ba1ff5a25e9acf69/moedern-115m-text-q4_k-mix.gguf",
      "EXPERIMENTAL MoEdernColBERT 115M Q4_K_MIX (min token cos 0.9793; retrieval not measured; gated "
      "CRISPEMBED_MOEDERN_* incl. _FAMILY/_FAST/_QUANT/_Q4_K_PADDED/_Q4_K_MIXED)",
      "85.3 MB", "apache-2.0", "https://huggingface.co/cstr/SauerkrautLM-MoEdernColBERT-115M-CrispEmbed-GGUF" },
    // Josev-2B quantized: option argmax 4/4 but typed JSON not exact (Q8_0 1/4, Q4_K_MIX 0/4).
    // Gates as F32 plus CRISPEMBED_JOSEV_QUANT=1 CRISPEMBED_QWEN35_QUANT=1.
    { "josev2b-systemone-q8_0-experimental", "josev2b-systemone-q8_0.gguf",
      "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF/resolve/7bc8a7aeb6c6d862fc3e0cf55bee49afd79dccc2/"
      "josev2b-systemone-q8_0.gguf",
      "Josev-2B SystemOne EXPERIMENTAL q8_0 (typed JSON not exact; --systemone; gated incl. CRISPEMBED_JOSEV_QUANT)",
      "3.63 GB", "apache-2.0", "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF" },
    { "josev2b-systemone-q4k-mix-experimental", "josev2b-systemone-q4_k-down8.gguf",
      "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF/resolve/7bc8a7aeb6c6d862fc3e0cf55bee49afd79dccc2/"
      "josev2b-systemone-q4_k-down8.gguf",
      "Josev-2B SystemOne EXPERIMENTAL q4_k mix josev_q4k_down8_v1 (typed JSON not exact; gated incl. "
      "CRISPEMBED_JOSEV_QUANT)",
      "3.10 GB", "apache-2.0", "https://huggingface.co/cstr/Josev-2B-SystemOne-GGUF" },
    { "minicpm-ocr-q4_k-mix-experimental", "minicpm-ocr-1.0-q4_k-mix.gguf",
      "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF/resolve/"
      "195ba6b111e8d2455fcde9c09903679317ce4e4b/minicpm-ocr-1.0-q4_k-mix.gguf",
      "MiniCPM-OCR-1.0 (OpenBMB; EXPERIMENTAL mixed 4-bit policy minicpm_q4k_v1, final-logit cos 0.9671, 4/5 "
      "token-exact; gated CRISPEMBED_MINICPM_OCR + CRISPEMBED_QWEN35_OCR)",
      "1.0 GB", "apache-2.0", "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF" },
    { "unlimited-ocr2-q4_k-mix-experimental", "unlimited-ocr-2-q4_k-mix.gguf",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF/resolve/"
      "7f5f82c43a38054d8f7929029c14d35e3943ea5c/unlimited-ocr-2-q4_k-mix.gguf",
      "Unlimited-OCR-2 (Baidu; EXPERIMENTAL mixed 4-bit policy unlimited_ocr2_q4k_shared8_v1, final-logit cos "
      "0.9634 CPU / 0.9540 CUDA, box coordinates differ; gated CRISPEMBED_UNLIMITED_OCR2)",
      "2.3 GB", "mit", "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF" },
    { "unlimited-ocr2-q8_0-experimental", "unlimited-ocr-2-q8_0-sh16.gguf",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF/resolve/"
      "238d25ee2f87c6587bc285c1548d77fe2edcb407/unlimited-ocr-2-q8_0-sh16.gguf",
      "Unlimited-OCR-2 (Baidu; EXPERIMENTAL Q8_0 with F16 shared experts, recipe q8sh16, final-output cos "
      "0.9728 CPU / 0.9762 CUDA, box coordinates can differ; gated CRISPEMBED_UNLIMITED_OCR2)",
      "3.6 GB", "mit", "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF" },
    { "got-ocr2-q4_k-experimental", "got-ocr2-q4_k.gguf",
      "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF/resolve/f557899a7dc82b979d335406d64d9d44e54b8fbe/"
      "got-ocr2-q4_k.gguf",
      "GOT-OCR2 document OCR, Q4_K EXPERIMENTAL (SUPERSEDED by got-ocr2-q8-q4k-mix-experimental; diverges from the "
      "original at token 83/20 on 2 of 3 cases; "
      "use got-ocr2-f16; research-only Tongyi Qianwen license)",
      "445 MB", "tongyi-qianwen-research", "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF" },
    { "got-ocr2-q8_0-experimental", "got-ocr2-q8_0-r2.gguf",
      "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF/resolve/fcd5c99c58186cf4e24e3345896e5eac12c83fdc/"
      "got-ocr2-q8_0-r2.gguf",
      "GOT-OCR2 document OCR, Q8_0 EXPERIMENTAL (gold-corpus mean CER 0.357 vs F16 0.363, token-exact vs F16 "
      "on 17/55 pages; use got-ocr2-f16 for exact output; research-only Tongyi Qianwen license)",
      "600 MB", "tongyi-qianwen-research", "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF" },
    { "got-ocr2-q8-q4k-mix-experimental", "got-ocr2-q8-q4k-mix.gguf",
      "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF/resolve/fcd5c99c58186cf4e24e3345896e5eac12c83fdc/"
      "got-ocr2-q8-q4k-mix.gguf",
      "GOT-OCR2 document OCR, Q8_0 + Q4_K FFN gate/up EXPERIMENTAL (gold-corpus mean CER 0.345 vs F16 0.363, "
      "~3x faster decode, token-exact vs F16 on 11/55 pages; research-only Tongyi Qianwen license)",
      "530 MB", "tongyi-qianwen-research", "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF" },
    { "ovisocr2-f16", "ovisocr2-f16.gguf",
      "https://huggingface.co/cstr/OvisOCR2-GGUF/resolve/b7229e46f31bcf342d0999966bae8a03bf02bb07/ovisocr2-f16.gguf",
      "OvisOCR2 F16 (gated CPU crops up to 1024 patches; experimental-only for full-page OCR)", "1.717 GB",
      "apache-2.0", "https://huggingface.co/cstr/OvisOCR2-GGUF" },
    // TeleOCR: vision tower derives from Qwen2.5-VL-3B-Instruct, so the Qwen RESEARCH
    // LICENSE (non-commercial) governs these weights despite the upstream card's
    // apache-2.0 tag (tests/results/licenses/qwen-vision-lineage.json). The engine also
    // requires CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1.
    { "teleocr-f16", "teleocr-f16.gguf",
      "https://huggingface.co/cstr/TeleOCR-GGUF/resolve/1de0119f27f470cfc7ef0be14327f5953730c7e8/teleocr-f16.gguf",
      "TeleOCR experimental document OCR (Qwen2.5-VL vision + Qwen3-style decoder, f16; non-commercial Qwen Research "
      "License vision tower; gated CRISPEMBED_TELEOCR, CPU)",
      "2.526 GB", "qwen-research", "https://huggingface.co/cstr/TeleOCR-GGUF" },
    { "teleocr-q8_0", "teleocr-q8_0.gguf",
      "https://huggingface.co/cstr/TeleOCR-GGUF/resolve/1de0119f27f470cfc7ef0be14327f5953730c7e8/teleocr-q8_0.gguf",
      "TeleOCR experimental document OCR (Qwen2.5-VL vision + Qwen3-style decoder, q8_0 decoder, f16 vision; "
      "non-commercial Qwen Research License vision tower; gated CRISPEMBED_TELEOCR, CPU)",
      "2.113 GB", "qwen-research", "https://huggingface.co/cstr/TeleOCR-GGUF" },
    { "teleocr-q4_k-m", "teleocr-q4_k-m.gguf",
      "https://huggingface.co/cstr/TeleOCR-GGUF/resolve/1de0119f27f470cfc7ef0be14327f5953730c7e8/teleocr-q4_k-m.gguf",
      "TeleOCR experimental document OCR (Qwen2.5-VL vision + Qwen3-style decoder, q4_k-m decoder, f16 vision; "
      "non-commercial Qwen Research License vision tower; gated CRISPEMBED_TELEOCR, CPU)",
      "1.923 GB", "qwen-research", "https://huggingface.co/cstr/TeleOCR-GGUF" },
    // Policy teleocr_q4k_v1 (docs/qwen2vl-q4k-recipes.md): clears the Q4_K bar (worst final-logit
    // cosine 0.957 CUDA / 0.968 CPU, Metal) on all six cases; not token-exact (table differs).
    { "teleocr-q4_k-mix", "teleocr-q4_k-mix.gguf",
      "https://huggingface.co/cstr/TeleOCR-GGUF/resolve/68a65df9c3035cdab6d01e59980edf0ec2b421ee/teleocr-q4_k-mix.gguf",
      "TeleOCR experimental document OCR (mixed 4-bit policy teleocr_q4k_v1; non-commercial Qwen Research "
      "License vision tower; gated CRISPEMBED_TELEOCR)",
      "1.195 GB", "qwen-research", "https://huggingface.co/cstr/TeleOCR-GGUF" },
    // MinerU2.5-Pro-2604 (apache-2.0): F16 matches the pinned Python reference
    // on the 8-case protocol (tests/results/mineru25/). Gated
    // CRISPEMBED_MINERU25_PRO=1; run as --ocr-engine mineru25-pro --ocr-rec FILE.
    { "mineru25-pro-f16", "mineru25-pro-2604-f16.gguf",
      "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF/resolve/e63c95cfd4e9f753783f588a187b9a3b89a7c201/"
      "mineru25-pro-2604-f16.gguf",
      "MinerU2.5-Pro-2604 F16 (experimental-only for forms and degraded scans; gated CRISPEMBED_MINERU25_PRO)",
      "2.592 GB", "apache-2.0", "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF" },
    { "mineru25-pro-q8_0", "mineru25-pro-2604-q8_0.gguf",
      "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF/resolve/e63c95cfd4e9f753783f588a187b9a3b89a7c201/"
      "mineru25-pro-2604-q8_0.gguf",
      "MinerU2.5-Pro-2604 Q8_0 (experimental-only for general document parsing; gated CRISPEMBED_MINERU25_PRO)",
      "1.921 GB", "apache-2.0", "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF" },
    // Policy mineru_q4k_v1 (docs/qwen2vl-q4k-recipes.md): every quantized matrix 4-bit (Q4_K, IQ4_NL
    // for 896-wide rows); clears the Q4_K bar (worst 0.952-0.967 CPU, 0.960 Metal, 0.961 CUDA) on all
    // eight cases; not token-exact (german, layout-page differ).
    { "mineru25-pro-q4_k-mix", "mineru25-pro-2604-q4_k-mix.gguf",
      "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF/resolve/a5d0508061d28ad8e6fffe15f925856da4e4d63f/"
      "mineru25-pro-2604-q4_k-mix.gguf",
      "MinerU2.5-Pro-2604 mixed Q4_K (experimental-only for general document parsing; gated CRISPEMBED_MINERU25_PRO)",
      "769 MB", "apache-2.0", "https://huggingface.co/cstr/MinerU2.5-Pro-2604-1.2B-GGUF" },

    // OXR-1.0 (SoMark): OXR License = Apache-2.0 + USD 2M commercial thresholds, SoMark
    // attribution for online services, no competing hosted API (licenses/oxr-LICENSE).
    // Downloads need --accept-license oxr; loading needs CRISPEMBED_OXR=1 and
    // CRISPEMBED_ACCEPT_OXR_LICENSE=1. F16 token-exact on five cases (tests/results/oxr/).
    { "oxr-1.0-f16", "oxr-1.0-f16.gguf",
      "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/f1e262e276349aa2647a85da6fc6326dd6aaf271/oxr-1.0-f16.gguf",
      "OXR-1.0 document OCR / reading order (SigLIP2 + Qwen3 decoder, 1.4B, f16; OXR License; gated CRISPEMBED_OXR, "
      "CPU)",
      "4.441 GB", "oxr", "https://huggingface.co/cstr/OXR-1.0-GGUF" },
    // Quantized OXR recipes (docs/oxr-publication-v1.json), same license and gates. Both keep the
    // SigLIP2 tower F16 and clear the owner's final-logit cosine bars on all five cases
    // (tests/results/oxr/precision-cosine.json; worst 0.9977 / 0.9980); the German page differs late.
    { "oxr-1.0-q8_0", "oxr-1.0-q8_0.gguf",
      "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/1fb6277433f0be816b2be1c165e23e0ac2ce3491/oxr-1.0-q8_0.gguf",
      "OXR-1.0 document OCR (q8_0, vision f16; OXR License; gated CRISPEMBED_OXR)", "2.03 GB", "oxr",
      "https://huggingface.co/cstr/OXR-1.0-GGUF" },
    { "oxr-1.0-q4_k-head", "oxr-1.0-q4_k-head.gguf",
      "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/1fb6277433f0be816b2be1c165e23e0ac2ce3491/"
      "oxr-1.0-q4_k-head.gguf",
      "OXR-1.0 document OCR (q4_k visual head, q8_0 rest, vision f16; OXR License; gated CRISPEMBED_OXR)", "1.88 GB",
      "oxr", "https://huggingface.co/cstr/OXR-1.0-GGUF" },
    // OXR's D-FINE layout detector for layout_detect (layout.arch=dfine); same license and
    // gates. F32 region-exact on five pages (tests/results/oxr-dfine/); F16 not published.
    { "oxr-1.0-dfine-layout", "oxr-1.0-dfine-layout-f32.gguf",
      "https://huggingface.co/cstr/OXR-1.0-DFINE-layout-GGUF/resolve/2f71550fab18580c09b2c48084922212343e3ebe/"
      "oxr-1.0-dfine-layout-f32.gguf",
      "OXR-1.0 D-FINE document layout detector (HGNetv2-B2, f32; OXR License; gated CRISPEMBED_OXR)", "78 MB", "oxr",
      "https://huggingface.co/cstr/OXR-1.0-DFINE-layout-GGUF" },

    // Issue-71 inpainting engines (docs/inpaint-publication-v1.json; owner-approved 2026-11-02,
    // published by inpaint-gguf-publish runs 41467884047/41467897168/41467910374/41467923288 and
    // re-read from an empty cache). Experimental and default-off; non-F32 files also need
    // CRISPEMBED_INPAINT_QUANT=1. Minimum cosine vs the bars is in docs/inpainting-precision.md.
    // MI-GAN512 q4_k: 0.9019 on the DBNet-mask street crop (below 0.94 there). Moebius ships only the
    // q4_k-mix recipe (plain q4_k fails on photos). Moebius weights: README says Apache-2.0, the author
    // HF card says MIT (tag below follows the card); both records are in the re-host, no dual licence.
    { "migan512-f32", "migan-512-places2-f32.gguf",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF/resolve/e1481f21784f99ec9d53ee935b978264be36abbb/"
      "migan-512-places2-f32.gguf",
      "MI-GAN 512 inpainting, Places2 (f32; MIT; gated CRISPEMBED_MIGAN + CRISPEMBED_MIGAN512)", "30 MB", "mit",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF" },
    { "migan512-f16", "migan-512-places2-f16.gguf",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF/resolve/e1481f21784f99ec9d53ee935b978264be36abbb/"
      "migan-512-places2-f16.gguf",
      "MI-GAN 512 inpainting, Places2 (f16, recommended; MIT; gated CRISPEMBED_MIGAN + CRISPEMBED_MIGAN512)", "18 MB",
      "mit", "https://huggingface.co/cstr/MI-GAN-512-GGUF" },
    { "migan512-q8_0", "migan-512-places2-q8_0.gguf",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF/resolve/e1481f21784f99ec9d53ee935b978264be36abbb/"
      "migan-512-places2-q8_0.gguf",
      "MI-GAN 512 inpainting, Places2 (q8_0; MIT; gated CRISPEMBED_MIGAN + CRISPEMBED_MIGAN512)", "13 MB", "mit",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF" },
    { "migan512-q4_k", "migan-512-places2-q4_k.gguf",
      "https://huggingface.co/cstr/MI-GAN-512-GGUF/resolve/e1481f21784f99ec9d53ee935b978264be36abbb/"
      "migan-512-places2-q4_k.gguf",
      "MI-GAN 512 inpainting, Places2 (q4_k EXPERIMENTAL; 0.9019 DBNet street crop; MIT; gated CRISPEMBED_MIGAN + "
      "CRISPEMBED_MIGAN512)",
      "11 MB", "mit", "https://huggingface.co/cstr/MI-GAN-512-GGUF" },
    { "moebius-f32", "moebius-f32.gguf",
      "https://huggingface.co/cstr/Moebius-inpaint-GGUF/resolve/1b2d16923233a71d59b494d4a74b5d12067acfa5/"
      "moebius-f32.gguf",
      "Moebius latent inpainting denoiser (f32; pair with sdxl-vae-inpaint-f32; weights MIT per HF card, Apache-2.0 "
      "per README; gated CRISPEMBED_MOEBIUS)",
      "905 MB", "mit", "https://huggingface.co/hustvl/Moebius/tree/cd01f47fb648219d3fa605806c5ce00b713faa5e" },
    { "moebius-f16", "moebius-f16.gguf",
      "https://huggingface.co/cstr/Moebius-inpaint-GGUF/resolve/1b2d16923233a71d59b494d4a74b5d12067acfa5/"
      "moebius-f16.gguf",
      "Moebius latent inpainting denoiser (f16; pair with sdxl-vae-inpaint-f16; weights MIT per HF card, Apache-2.0 "
      "per README; gated CRISPEMBED_MOEBIUS)",
      "485 MB", "mit", "https://huggingface.co/hustvl/Moebius/tree/cd01f47fb648219d3fa605806c5ce00b713faa5e" },
    { "moebius-q8_0", "moebius-q8_0.gguf",
      "https://huggingface.co/cstr/Moebius-inpaint-GGUF/resolve/1b2d16923233a71d59b494d4a74b5d12067acfa5/"
      "moebius-q8_0.gguf",
      "Moebius latent inpainting denoiser (q8_0; pair with sdxl-vae-inpaint-q8_0; weights MIT per HF card, Apache-2.0 "
      "per README; gated CRISPEMBED_MOEBIUS)",
      "288 MB", "mit", "https://huggingface.co/hustvl/Moebius/tree/cd01f47fb648219d3fa605806c5ce00b713faa5e" },
    { "moebius-q4_k-mix", "moebius-q4_k-mix.gguf",
      "https://huggingface.co/cstr/Moebius-inpaint-GGUF/resolve/1b2d16923233a71d59b494d4a74b5d12067acfa5/"
      "moebius-q4_k-mix.gguf",
      "Moebius latent inpainting denoiser (q4_k-mix; pair with sdxl-vae-inpaint-q8_0; weights MIT per HF card, "
      "Apache-2.0 per README; gated CRISPEMBED_MOEBIUS)",
      "247 MB", "mit", "https://huggingface.co/hustvl/Moebius/tree/cd01f47fb648219d3fa605806c5ce00b713faa5e" },
    { "pixelhacker-f32", "pixelhacker-f32.gguf",
      "https://huggingface.co/cstr/PixelHacker-GGUF/resolve/c93816db102ab6ee037ff7314a4b7be3474baadb/"
      "pixelhacker-f32.gguf",
      "PixelHacker latent inpainting denoiser (f32; pair with sdxl-vae-inpaint-f32; MIT weights; gated "
      "CRISPEMBED_PIXELHACKER)",
      "3.45 GB", "mit", "https://huggingface.co/hustvl/PixelHacker/tree/012fd343158936a265b8a0ee38a791a7a2841f45" },
    { "pixelhacker-f16", "pixelhacker-f16.gguf",
      "https://huggingface.co/cstr/PixelHacker-GGUF/resolve/c93816db102ab6ee037ff7314a4b7be3474baadb/"
      "pixelhacker-f16.gguf",
      "PixelHacker latent inpainting denoiser (f16; pair with sdxl-vae-inpaint-f16; MIT weights; gated "
      "CRISPEMBED_PIXELHACKER)",
      "1.73 GB", "mit", "https://huggingface.co/hustvl/PixelHacker/tree/012fd343158936a265b8a0ee38a791a7a2841f45" },
    { "pixelhacker-q8_0", "pixelhacker-q8_0.gguf",
      "https://huggingface.co/cstr/PixelHacker-GGUF/resolve/c93816db102ab6ee037ff7314a4b7be3474baadb/"
      "pixelhacker-q8_0.gguf",
      "PixelHacker latent inpainting denoiser (q8_0; pair with sdxl-vae-inpaint-q8_0; MIT weights; gated "
      "CRISPEMBED_PIXELHACKER)",
      "918 MB", "mit", "https://huggingface.co/hustvl/PixelHacker/tree/012fd343158936a265b8a0ee38a791a7a2841f45" },
    { "pixelhacker-q4_k", "pixelhacker-q4_k.gguf",
      "https://huggingface.co/cstr/PixelHacker-GGUF/resolve/c93816db102ab6ee037ff7314a4b7be3474baadb/"
      "pixelhacker-q4_k.gguf",
      "PixelHacker latent inpainting denoiser (q4_k; pair with sdxl-vae-inpaint-q4_k; MIT weights; gated "
      "CRISPEMBED_PIXELHACKER)",
      "487 MB", "mit", "https://huggingface.co/hustvl/PixelHacker/tree/012fd343158936a265b8a0ee38a791a7a2841f45" },
    { "sdxl-vae-inpaint-f32", "sdxl-vae-f32.gguf",
      "https://huggingface.co/cstr/SDXL-VAE-inpaint-GGUF/resolve/ea6a2363528798c1da19e549f7cdf2b93d9a9525/"
      "sdxl-vae-f32.gguf",
      "SDXL VAE for Moebius/PixelHacker inpainting (f32; MIT; used with CRISPEMBED_MOEBIUS/PIXELHACKER)", "335 MB",
      "mit", "https://huggingface.co/stabilityai/sdxl-vae" },
    { "sdxl-vae-inpaint-f16", "sdxl-vae-f16.gguf",
      "https://huggingface.co/cstr/SDXL-VAE-inpaint-GGUF/resolve/ea6a2363528798c1da19e549f7cdf2b93d9a9525/"
      "sdxl-vae-f16.gguf",
      "SDXL VAE for Moebius/PixelHacker inpainting (f16; MIT; used with CRISPEMBED_MOEBIUS/PIXELHACKER)", "168 MB",
      "mit", "https://huggingface.co/stabilityai/sdxl-vae" },
    { "sdxl-vae-inpaint-q8_0", "sdxl-vae-q8_0.gguf",
      "https://huggingface.co/cstr/SDXL-VAE-inpaint-GGUF/resolve/ea6a2363528798c1da19e549f7cdf2b93d9a9525/"
      "sdxl-vae-q8_0.gguf",
      "SDXL VAE for Moebius/PixelHacker inpainting (q8_0; MIT; used with CRISPEMBED_MOEBIUS/PIXELHACKER)", "89 MB",
      "mit", "https://huggingface.co/stabilityai/sdxl-vae" },
    { "sdxl-vae-inpaint-q4_k", "sdxl-vae-q4_k.gguf",
      "https://huggingface.co/cstr/SDXL-VAE-inpaint-GGUF/resolve/ea6a2363528798c1da19e549f7cdf2b93d9a9525/"
      "sdxl-vae-q4_k.gguf",
      "SDXL VAE for Moebius/PixelHacker inpainting (q4_k; MIT; used with CRISPEMBED_MOEBIUS/PIXELHACKER)", "48 MB",
      "mit", "https://huggingface.co/stabilityai/sdxl-vae" },

    // License: GOT-OCR2's decoder is Qwen1.5-0.5B (config + weight lineage), so the Tongyi Qianwen
    // RESEARCH LICENSE applies: non-commercial, and no use of the model or its outputs to improve
    // other LLMs. Engine gate CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE=1.
    // Default alias = the original-exact F16-r2 (owner decision 2026-11-07); the smaller Q4_K
    // stays available as got-ocr2-q4_k-experimental.
    { "got-ocr2", "got-ocr2-f16-r2.gguf",
      "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF/resolve/c0f1aa7b5b52c15002e911d5d630e6d0dcb3ba8f/"
      "got-ocr2-f16-r2.gguf",
      "GOT-OCR2 document OCR, F16 token-exact (SAM-ViT-B + Qwen1.5-0.5B, 0.7B, text/LaTeX/tables; research/evaluation "
      "only)",
      "1.44 GB", "tongyi-qianwen-research", "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF" },
    // F16: the first upload (got-ocr2-f16.gguf, Hub 5a0b0a1adc) has an 8 MiB block of zero bytes
    // inside l.embed_tokens.weight and decodes "colorcolor..." on every backend; it is kept on the
    // Hub for provenance and superseded by this verified reconversion (stage cos 1.000000 x19 vs
    // the original, fox token-exact; tests/results/got-ocr2-f16/). Same license and engine gate.
    { "got-ocr2-f16", "got-ocr2-f16-r2.gguf",
      "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF/resolve/c0f1aa7b5b52c15002e911d5d630e6d0dcb3ba8f/"
      "got-ocr2-f16-r2.gguf",
      "GOT-OCR2 document OCR, F16 (SAM-ViT-B + Qwen1.5-0.5B, 0.7B, text/LaTeX/tables; non-commercial)", "1.44 GB",
      "tongyi-qianwen-research", "https://huggingface.co/cstr/got-ocr2-crispembed-GGUF" },

    // LFM2.5-VL-3B — LiquidAI's own GGUF export, used directly rather than
    // re-hosted: our loader reads it unchanged, so a cstr/* mirror would add a
    // copy to keep in sync for nothing. Two files — the LLM and the SigLIP2
    // vision tower — and lfm2_vl_ocr_init() finds the tower by scanning the
    // model's directory for mmproj-<base>-{F16,Q8_0,BF16}.gguf, hence the
    // companion fields. LFM-1.0 is revenue-capped, so this is a restricted
    // entry: --accept-license lfm1.0 (or CRISPEMBED_ACCEPT_LICENSE) gates the
    // download, and the engine separately requires CRISPEMBED_ACCEPT_LFM_LICENSE=1
    // to load.
    { "lfm2-vl", "LFM2.5-VL-3B-Q4_K_M.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/"
      "LFM2.5-VL-3B-Q4_K_M.gguf",
      "LFM2.5-VL document OCR (SigLIP2 NaFlex + LFM2 hybrid conv/attn, 3.4B, Q4_K_M)", "1.67 GB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-VL-3B", nullptr, "mmproj-LFM2.5-VL-3B-F16.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/"
      "mmproj-LFM2.5-VL-3B-F16.gguf",
      "854 MB" },

    { "pix2struct-base", "pix2struct-base-q8_0.gguf",
      "https://huggingface.co/cstr/pix2struct-GGUF/resolve/main/pix2struct-base-q8_0.gguf",
      "Pix2Struct document understanding (ViT + T5 decoder, 282M, image-to-text)", "467 MB", "apache-2.0",
      "https://huggingface.co/cstr/pix2struct-GGUF" },

    // The base checkpoint is pretraining-only (screenshot pseudo-HTML) and
    // babbles on natural documents (HF-verified); textcaps is the promptless
    // finetuned variant that produces real text (the docvqa variants need a
    // question rendered into the image, which the engine does not do yet).
    { "pix2struct-textcaps", "pix2struct-textcaps-q8_0.gguf",
      "https://huggingface.co/cstr/pix2struct-GGUF/resolve/main/pix2struct-textcaps-q8_0.gguf",
      "Pix2Struct TextCaps captioning (finetuned, promptless; ViT + T5 decoder, 282M)", "354 MB", "apache-2.0",
      "https://huggingface.co/cstr/pix2struct-GGUF" },

    // Stacked MoE experts (converter #4): ~1.3 GB lower resident footprint than the
    // per-expert layout; the loader falls back to per-expert for older GGUFs. Distinct
    // cache filename so an existing per-expert cache re-downloads the stacked file.
    { "deepseek-ocr2", "deepseek-ocr2-q4_k-stacked.gguf",
      "https://huggingface.co/cstr/deepseek-ocr2-crispembed-GGUF/resolve/main/deepseek-ocr2-q4_k-stacked.gguf",
      "DeepSeek-OCR-2 (SAM + Qwen2-enc + MoE decoder, 3.4B, grounding; stacked experts)", "2.3 GB", "apache-2.0",
      "https://huggingface.co/cstr/deepseek-ocr2-crispembed-GGUF" },

    // Stacked MoE experts: ~1.2 GB lower resident footprint than the per-expert
    // layout; the loader falls back to per-expert for older GGUFs. Distinct cache
    // filename so an existing per-expert cache re-downloads the stacked file.
    { "unlimited-ocr", "unlimited-ocr-q4_k-stacked.gguf",
      "https://huggingface.co/cstr/unlimited-ocr-crispembed-GGUF/resolve/79d6658f26712df9479a77d0f0a5aaf8f807b6b5/"
      "unlimited-ocr-q4_k-stacked.gguf",
      "Unlimited-OCR (SAM + CLIP + MoE decoder, 3.3B, full-page OCR; stacked experts)", "2.1 GB", "mit",
      "https://huggingface.co/cstr/unlimited-ocr-crispembed-GGUF" },

    { "minicpm-ocr", "minicpm-ocr-1.0-f16.gguf",
      "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF/resolve/"
      "6705b0652744a880e79c8ec856fac73ce56e1105/minicpm-ocr-1.0-f16.gguf",
      "MiniCPM-OCR-1.0 F16 (experimental-only on degraded scans; gated CRISPEMBED_MINICPM_OCR + CRISPEMBED_QWEN35_OCR)",
      "2.6 GB", "apache-2.0", "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF" },
    { "minicpm-ocr-q8", "minicpm-ocr-1.0-q8_0.gguf",
      "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF/resolve/"
      "e7d49f3188e00d89b4058d0c0b12ef928a772aba/minicpm-ocr-1.0-q8_0.gguf",
      "MiniCPM-OCR-1.0 Q8_0 (experimental-only on degraded scans; requires CRISPEMBED_MINICPM_OCR, "
      "CRISPEMBED_QWEN35_OCR and CRISPEMBED_QWEN35_QUANT)",
      "1.5 GB", "apache-2.0", "https://huggingface.co/cstr/MiniCPM-OCR-1.0-GGUF" },
    { "unlimited-ocr2", "unlimited-ocr-2-f16.gguf",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF/resolve/"
      "e3af0c0c4bfa241c161db64ca36f3c63d3ca8378/unlimited-ocr-2-f16.gguf",
      "Unlimited-OCR-2 F16 (experimental-only for general page OCR; gated CRISPEMBED_UNLIMITED_OCR2)", "6.7 GB", "mit",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF" },
    { "unlimited-ocr2-q8", "unlimited-ocr-2-q8_0.gguf",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF/resolve/"
      "e3af0c0c4bfa241c161db64ca36f3c63d3ca8378/unlimited-ocr-2-q8_0.gguf",
      "Unlimited-OCR-2 Q8_0 (experimental-only for general page OCR; gated CRISPEMBED_UNLIMITED_OCR2)", "3.6 GB", "mit",
      "https://huggingface.co/cstr/Unlimited-OCR-2-GGUF" },

    // jina-ocr-v1 — DeepSeek-OCR fine-tune (same engine as Unlimited-OCR); the GGUF
    // carries its own prompt layout, rope base 1e6 and plain-greedy decode.
    // CC BY-NC 4.0: flagged, needs --accept-license to auto-download.
    { "jina-ocr-v1", "jina-ocr-v1-q4_k.gguf",
      "https://huggingface.co/cstr/jina-ocr-v1-GGUF/resolve/b27a3836fdab18dd3f1c51e1d41a5038b406a000/"
      "jina-ocr-v1-q4_k.gguf",
      "jina-ocr-v1 (DeepSeek-OCR MoE 3.4B / 570M active, doc OCR -> Markdown, Q4_K)", "2.3 GB", "cc-by-nc-4.0",
      "https://huggingface.co/jinaai/jina-ocr-v1" },
    { "jina-ocr-v1-q8", "jina-ocr-v1-q8_0.gguf",
      "https://huggingface.co/cstr/jina-ocr-v1-GGUF/resolve/b27a3836fdab18dd3f1c51e1d41a5038b406a000/"
      "jina-ocr-v1-q8_0.gguf",
      "jina-ocr-v1 (Q8_0)", "3.6 GB", "cc-by-nc-4.0", "https://huggingface.co/jinaai/jina-ocr-v1" },

    // PaddleOCR-VL-0.9B — NaViT ViT + ERNIE-4.5 LLM, 109 languages
    // License: Apache-2.0
    { "paddleocr-vl", "paddleocr-vl-0.9b-q8_0.gguf",
      "https://huggingface.co/cstr/paddleocr-vl-0.9b-GGUF/resolve/b009ad150a651289c55c455bd10aa3767c93e949/"
      "paddleocr-vl-0.9b-q8_0.gguf",
      "PaddleOCR-VL 0.9B NaViT+ERNIE-4.5 109-lang OCR", "1.4 GB", "apache-2.0",
      "https://huggingface.co/PaddlePaddle/PaddleOCR-VL" },

    { "paddleocr-vl-q4k", "paddleocr-vl-0.9b-q4_k.gguf",
      "https://huggingface.co/cstr/paddleocr-vl-0.9b-GGUF/resolve/b009ad150a651289c55c455bd10aa3767c93e949/"
      "paddleocr-vl-0.9b-q4_k.gguf",
      "PaddleOCR-VL 0.9B NaViT+ERNIE-4.5 Q4_K 109-lang OCR", "1.3 GB", "apache-2.0",
      "https://huggingface.co/PaddlePaddle/PaddleOCR-VL" },

    // PaddleOCR-VL-1.6 — same arch as 0.9B, improved training (96.3% OmniDocBench)
    { "paddleocr-vl-1.6", "paddleocr-vl-1.6-q8_0.gguf",
      "https://huggingface.co/cstr/paddleocr-vl-1.6-GGUF/resolve/559be8dd7e4139ab1afe071a0ff24cadfc8e53a7/"
      "paddleocr-vl-1.6-q8_0.gguf",
      "PaddleOCR-VL 1.6 NaViT+ERNIE-4.5 SOTA 109-lang OCR", "1.4 GB", "apache-2.0",
      "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6" },

    { "paddleocr-vl-1.6-q4k", "paddleocr-vl-1.6-q4_k.gguf",
      "https://huggingface.co/cstr/paddleocr-vl-1.6-GGUF/resolve/559be8dd7e4139ab1afe071a0ff24cadfc8e53a7/"
      "paddleocr-vl-1.6-q4_k.gguf",
      "PaddleOCR-VL 1.6 NaViT+ERNIE-4.5 SOTA Q4_K 109-lang OCR", "1.3 GB", "apache-2.0",
      "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6" },

    // PaddleOCR-VL-1.8 (same 0.9B recognizer, new weights). F16 converted with the
    // upstream-1.5 runtime profile: token-ID exact vs the original remote code on all
    // five suite cases (docs/paddleocr-vl.md). Immutable Hub commit.
    { "paddleocr-vl-1.8", "paddleocr-vl-1.8-f16.gguf",
      "https://huggingface.co/cstr/paddleocr-vl-1.8-GGUF/resolve/b922e8c1af97c449479d30786096c5d1362b0c13/"
      "paddleocr-vl-1.8-f16.gguf",
      "PaddleOCR-VL 1.8 F16 (recommended CPU page OCR; all six reference pages below 3% CER)", "2.39 GB", "apache-2.0",
      "https://huggingface.co/cstr/paddleocr-vl-1.8-GGUF" },

    // General-purpose masked encoder; raw features + tied LM head, no trained
    // retrieval projection or query/document prefixes.
    // F16 is the default: quantized variants can change masked predictions and
    // fragile per-token features even where their aggregate cosine stays high.
    { "lfm2-encoder-230m", "LFM2.5-Encoder-230M-F16.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-F16.gguf",
      "LFM2.5 Encoder 230M 1024d 15-language masked LM (F16)", "462 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M" },
    { "lfm2-encoder-230m-q8", "LFM2.5-Encoder-230M-Q8_0.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-Q8_0.gguf",
      "LFM2.5 Encoder 230M masked LM (Q8_0)", "247 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M" },
    { "lfm2-encoder-230m-f16", "LFM2.5-Encoder-230M-F16.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-F16.gguf",
      "LFM2.5 Encoder 230M masked LM (F16)", "462 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M" },
    { "lfm2-encoder-230m-q4", "LFM2.5-Encoder-230M-Q4_0.gguf",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-Q4_0.gguf",
      "LFM2.5 Encoder 230M masked LM (Q4_0)", "149 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M" },

    // Calibrated profiles: opt into CRISPEMBED_LFM2_F32_DOT=1 for mixed
    // models, or CRISPEMBED_LFM2_F32_MATMUL=1 for the Q4_K audit control.
    { "lfm2-encoder-230m-mixed330", "LFM2.5-Encoder-230M-q8_ops_down_f16.gguf",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-q8_ops_down_f16.gguf",
      "LFM2.5 Encoder 230M Q8+F16 critical matrices (FP32-dot opt-in)", "330 MB", "lfm1.0",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF" },
    { "lfm2-encoder-230m-mixed210", "LFM2.5-Encoder-230M-q4_ops_down_q8.gguf",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-q4_ops_down_q8.gguf",
      "LFM2.5 Encoder 230M calibrated Q4_K+Q8 critical matrices (FP32-dot opt-in)", "210 MB", "lfm1.0",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF" },
    { "lfm2-encoder-230m-q4k", "LFM2.5-Encoder-230M-crisp-Q4_K-imatrix.gguf",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF/resolve/main/LFM2.5-Encoder-230M-crisp-Q4_K-imatrix.gguf",
      "LFM2.5 Encoder 230M calibrated Q4_K (approximate)", "165 MB", "lfm1.0",
      "https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF" },

    // LFM2.5-Embedding-350M — LiquidAI bidirectional hybrid (10 ShortConv + 6 GQA)
    // 1024-dim CLS pooling, 11 languages (EN/ES/DE/FR/IT/PT/AR/SV/NO/JA/KO)
    // License: LFM Open License v1.0 (commercial use requires separate agreement)
    // Default = best flavor (Q4_K+imatrix, A/B winner). -q4k now serves the
    // imatrix build (same size, strictly better than the old plain Q4_K).
    { "lfm2-embed", "lfm2-embed-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/lfm2-embed-GGUF/resolve/main/lfm2-embed-q4_k-imatrix.gguf",
      "LFM2.5 1024d 11-lang CLS hybrid (350M, Q4_K+imatrix)", "235 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M" },

    { "lfm2-embed-q4k", "lfm2-embed-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/lfm2-embed-GGUF/resolve/main/lfm2-embed-q4_k-imatrix.gguf",
      "LFM2.5 1024d 11-lang CLS hybrid Q4_K+imatrix (350M)", "235 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M" },

    { "lfm2-embed-iq4xs", "lfm2-embed-iq4_xs.gguf",
      "https://huggingface.co/cstr/lfm2-embed-GGUF/resolve/main/lfm2-embed-iq4_xs.gguf",
      "LFM2.5 1024d 11-lang CLS hybrid IQ4_XS+imatrix (350M)", "226 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M" },

    { "lfm2-embed-q8", "lfm2-embed-q8_0.gguf",
      "https://huggingface.co/cstr/lfm2-embed-GGUF/resolve/main/lfm2-embed-q8_0.gguf",
      "LFM2.5 1024d 11-lang CLS hybrid Q8_0 (350M)", "379 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M" },

    // LFM2.5-ColBERT-350M — LiquidAI ColBERT multi-vector (per-token 128d)
    // Same backbone as LFM2.5-Embedding + Dense projection head
    // License: LFM Open License v1.0
    { "lfm2-colbert", "lfm2-colbert-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/lfm2-colbert-GGUF/resolve/main/lfm2-colbert-q4_k-imatrix.gguf",
      "LFM2.5 ColBERT 128d multi-vector hybrid 350M (Q4_K+imatrix, per-token cos 0.9975)", "234 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-ColBERT-350M" },

    { "lfm2-colbert-q4k", "lfm2-colbert-q4_k.gguf",
      "https://huggingface.co/cstr/lfm2-colbert-GGUF/resolve/main/lfm2-colbert-q4_k.gguf",
      "LFM2.5 ColBERT 128d multi-vector Q4_K (350M)", "254 MB", "lfm1.0",
      "https://huggingface.co/LiquidAI/LFM2.5-ColBERT-350M" },

    { "gliner-lfm", "gliner-lfm-q8_0.gguf",
      "https://huggingface.co/cstr/sauerkraut-gliner-lfm-GGUF/resolve/main/gliner-lfm-q8_0.gguf",
      "GLiNER zero-shot NER (LFM2.5-350M bidirectional, 5 languages)", "419 MB", "lfm1.0",
      "https://huggingface.co/cstr/sauerkraut-gliner-lfm-GGUF" },

    { "gliner-lfm-q4k", "gliner-lfm-q4_k.gguf",
      "https://huggingface.co/cstr/sauerkraut-gliner-lfm-GGUF/resolve/main/gliner-lfm-q4_k.gguf",
      "GLiNER zero-shot NER (LFM2.5-350M, Q4_K compact)", "254 MB", "lfm1.0",
      "https://huggingface.co/cstr/sauerkraut-gliner-lfm-GGUF" },

    { "gliner-deberta", "gliner-deberta-iq4_xs.gguf",
      "https://huggingface.co/cstr/gliner-deberta-GGUF/resolve/main/gliner-deberta-iq4_xs.gguf",
      "GLiNER zero-shot NER DeBERTa-v3-base 209M (IQ4_XS+imatrix, span-F1 1.0)", "159 MB", "apache-2.0",
      "https://huggingface.co/cstr/gliner-deberta-GGUF" },

    { "gliner-deberta-q4k", "gliner-deberta-q4_k.gguf",
      "https://huggingface.co/cstr/gliner-deberta-GGUF/resolve/main/gliner-deberta-q4_k.gguf",
      "GLiNER zero-shot NER (DeBERTa-v3-base, Q4_K compact)", "152 MB", "apache-2.0",
      "https://huggingface.co/cstr/gliner-deberta-GGUF" },

    { "lilt-funsd", "lilt-funsd-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/lilt-funsd-GGUF/resolve/main/lilt-funsd-q4_k-imatrix.gguf",
      "LiLT FUNSD form understanding (130M, Q4_K+imatrix — 16/16 KIE labels vs f32)", "94 MB", "mit",
      "https://huggingface.co/cstr/lilt-funsd-GGUF" },
    { "lilt-funsd-iq4xs", "lilt-funsd-iq4_xs.gguf",
      "https://huggingface.co/cstr/lilt-funsd-GGUF/resolve/main/lilt-funsd-iq4_xs.gguf", "LiLT FUNSD (IQ4_XS+imatrix)",
      "92 MB", "mit", "https://huggingface.co/cstr/lilt-funsd-GGUF" },
    { "lilt-funsd-q8", "lilt-funsd-q8_0.gguf",
      "https://huggingface.co/cstr/lilt-funsd-GGUF/resolve/main/lilt-funsd-q8_0.gguf", "LiLT FUNSD (Q8_0)", "140 MB",
      "mit", "https://huggingface.co/cstr/lilt-funsd-GGUF" },
    { "lilt-funsd-f32", "lilt-funsd-f32.gguf",
      "https://huggingface.co/cstr/lilt-funsd-GGUF/resolve/main/lilt-funsd-f32.gguf", "LiLT FUNSD (F32)", "497 MB",
      "mit", "https://huggingface.co/cstr/lilt-funsd-GGUF" },

    { "lilt-base", "lilt-base-f32.gguf", "https://huggingface.co/cstr/lilt-base-GGUF/resolve/main/lilt-base-f32.gguf",
      "LiLT base encoder (130M params, MIT)", "497 MB", "mit", "https://huggingface.co/cstr/lilt-base-GGUF" },

    // BERT fixed-label NER (CoNLL-03: PER/LOC/ORG/MISC)
    { "bert-base-ner", "bert-base-ner-iq4_xs.gguf",
      "https://huggingface.co/cstr/bert-base-NER-GGUF/resolve/main/bert-base-ner-iq4_xs.gguf",
      "BERT NER 110M CoNLL-03 9 labels (IQ4_XS+imatrix, span-F1 1.0)", "70 MB", "mit",
      "https://huggingface.co/cstr/bert-base-NER-GGUF" },

    { "xlmr-ner-hrl", "xlmr-ner-hrl-iq4_xs.gguf",
      "https://huggingface.co/cstr/xlmr-ner-hrl-GGUF/resolve/main/xlmr-ner-hrl-iq4_xs.gguf",
      "XLM-R multilingual NER 278M 10 langs 9 labels (IQ4_XS+imatrix, span-F1 1.0)", "256 MB", "afl-3.0",
      "https://huggingface.co/cstr/xlmr-ner-hrl-GGUF" },

    // Text language identification
    { "cld3", "cld3-f16.gguf", "https://huggingface.co/cstr/cld3-GGUF/resolve/main/cld3-f16.gguf",
      "Google CLD3 text LID (109 languages, Apache-2.0)", "1.2 MB", "apache-2.0",
      "https://huggingface.co/cstr/cld3-GGUF" },

    // Two bugs were fixed here. The `lid-` prefix is CrispASR's naming
    // convention and never existed in this repo (published files are
    // glotlid-{f16,q8_0,q5_k,q4_k}.gguf), and the old "3.3 MB" was wrong by
    // ~250x — GlotLID-V3 is a 2102-language FastText model whose f16 is
    // 848 MB. The default keeps the f16 the entry always named rather than
    // silently switching precision; the quants are registered so 848 MB is
    // not the only option. Quant accuracy for LID is unmeasured here: this
    // repo has no LID engine (text_lid_dispatch.h is an optional CrispASR
    // header behind __has_include), so none of these was run.
    { "glotlid", "glotlid-f16.gguf", "https://huggingface.co/cstr/glotlid-GGUF/resolve/main/glotlid-f16.gguf",
      "GlotLID-V3 text LID (2102 ISO 639-3 languages, F16)", "848 MB", "apache-2.0",
      "https://huggingface.co/cstr/glotlid-GGUF" },
    { "glotlid-q8", "glotlid-q8_0.gguf", "https://huggingface.co/cstr/glotlid-GGUF/resolve/main/glotlid-q8_0.gguf",
      "GlotLID-V3 text LID (2102 ISO 639-3 languages, Q8_0)", "455 MB", "apache-2.0",
      "https://huggingface.co/cstr/glotlid-GGUF" },
    { "glotlid-q4k", "glotlid-q4_k.gguf", "https://huggingface.co/cstr/glotlid-GGUF/resolve/main/glotlid-q4_k.gguf",
      "GlotLID-V3 text LID (2102 ISO 639-3 languages, Q4_K)", "246 MB", "apache-2.0",
      "https://huggingface.co/cstr/glotlid-GGUF" },

    // LightOnOCR-2-1B — Pixtral ViT + Qwen3 decoder (OCR Arena #2)
    { "lightonocr", "lightonocr-1b-q4_k.gguf",
      "https://huggingface.co/cstr/lightonocr-GGUF/resolve/main/lightonocr-1b-q4_k.gguf",
      "LightOnOCR-2-1B Q4_K (clean pages and tables; experimental-only for degraded scans and form completion)",
      "655 MB", "apache-2.0", "https://huggingface.co/cstr/lightonocr-GGUF" },

    // Tesseract LSTM line OCR — lightweight multilingual (from tessdata_best)
    { "tesseract-eng", "tesseract-eng-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-eng-q8_0.gguf",
      "Tesseract LSTM English line OCR (1.5M, CTC, 126-lang family)", "1.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-pol", "tesseract-pol-f16.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/"
      "1966abe3bd4d3e33cd7652fe8f43ab634cbab444/tesseract-pol-f16.gguf",
      "Tesseract LSTM Polish line OCR (tessdata_best, F16, CTC)", "7.8 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-pol-f32", "tesseract-pol-f32.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/"
      "1966abe3bd4d3e33cd7652fe8f43ab634cbab444/tesseract-pol-f32.gguf",
      "Tesseract LSTM Polish line OCR (tessdata_best, F32, CTC)", "9.7 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-deu", "tesseract-deu-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-deu-q8_0.gguf",
      "Tesseract LSTM German line OCR (940K, CTC)", "976 KB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-fra", "tesseract-fra-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-fra-q8_0.gguf",
      "Tesseract LSTM French line OCR (391K, CTC)", "435 KB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-spa", "tesseract-spa-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-spa-q8_0.gguf",
      "Tesseract LSTM Spanish line OCR (1.5M, CTC)", "1.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-ita", "tesseract-ita-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-ita-q8_0.gguf",
      "Tesseract LSTM Italian line OCR (822K, CTC)", "860 KB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-por", "tesseract-por-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-por-q8_0.gguf",
      "Tesseract LSTM Portuguese line OCR (822K, CTC)", "860 KB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-nld", "tesseract-nld-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-nld-q8_0.gguf",
      "Tesseract LSTM Dutch line OCR (408K, CTC)", "449 KB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin" },

    { "tesseract-rus", "tesseract-rus-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-rus-q8_0.gguf",
      "Tesseract LSTM Russian line OCR (1.5M, CTC, Cyrillic)", "1.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin+cyrillic" },

    { "tesseract-ara", "tesseract-ara-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-ara-q8_0.gguf",
      "Tesseract LSTM Arabic line OCR (1.4M, CTC, RTL)", "1.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin+arabic" },

    { "tesseract-chi-sim", "tesseract-chi_sim-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-chi_sim-q8_0.gguf",
      "Tesseract LSTM Chinese Simplified line OCR (1.5M, CTC, CJK)", "1.6 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin+cjk" },

    { "tesseract-jpn", "tesseract-jpn-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-jpn-q8_0.gguf",
      "Tesseract LSTM Japanese line OCR (1.6M, CTC, CJK+Kana)", "1.7 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin+cjk+kana" },

    { "tesseract-kor", "tesseract-kor-q8_0.gguf",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF/resolve/main/tesseract-kor-q8_0.gguf",
      "Tesseract LSTM Korean line OCR (1.5M, CTC, Hangul)", "1.5 MB", "apache-2.0",
      "https://huggingface.co/cstr/tesseract-lstm-GGUF", "latin+hangul" },

    // Punctuation restoration models
    { "fireredpunc", "fireredpunc-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/fireredpunc-GGUF/resolve/main/fireredpunc-q4_k-imatrix.gguf",
      "FireRedPunc punctuation (chinese-bert-wwm-ext, 5 classes, Q4_K+imatrix — 2.8x lower KL vs f16)", "58 MB",
      "apache-2.0", "https://huggingface.co/cstr/fireredpunc-GGUF" },
    { "fireredpunc-iq4xs", "fireredpunc-iq4_xs.gguf",
      "https://huggingface.co/cstr/fireredpunc-GGUF/resolve/main/fireredpunc-iq4_xs.gguf",
      "FireRedPunc punctuation (IQ4_XS+imatrix)", "43 MB", "apache-2.0",
      "https://huggingface.co/cstr/fireredpunc-GGUF" },
    { "fireredpunc-q4k", "fireredpunc-q4_k.gguf",
      "https://huggingface.co/cstr/fireredpunc-GGUF/resolve/main/fireredpunc-q4_k.gguf",
      "FireRedPunc punctuation (Q4_K, no imatrix)", "58 MB", "apache-2.0",
      "https://huggingface.co/cstr/fireredpunc-GGUF" },
    { "fireredpunc-q8", "fireredpunc-q8_0.gguf",
      "https://huggingface.co/cstr/fireredpunc-GGUF/resolve/main/fireredpunc-q8_0.gguf",
      "FireRedPunc punctuation (Q8_0)", "109 MB", "apache-2.0", "https://huggingface.co/cstr/fireredpunc-GGUF" },

    { "fullstop-punc", "fullstop-punc-q4_k.gguf",
      "https://huggingface.co/cstr/fullstop-punc-multilang-GGUF/resolve/main/fullstop-punc-q4_k.gguf",
      "Fullstop punctuation restoration (XLM-R-large, multilingual)", "321 MB", "mit",
      "https://huggingface.co/cstr/fullstop-punc-multilang-GGUF" },

    { "fullstop-punc-q8", "fullstop-punc-q8_0.gguf",
      "https://huggingface.co/cstr/fullstop-punc-multilang-GGUF/resolve/main/fullstop-punc-q8_0.gguf",
      "Fullstop punctuation restoration (XLM-R-large, q8_0 — exact HF parity)", "567 MB", "mit",
      "https://huggingface.co/cstr/fullstop-punc-multilang-GGUF" },

    // Default: Q4_K+imatrix with enc.0 and the truecase head at Q8_0. The all-4-bit
    // q4_k-imatrix file (pcs-q4k-imatrix, the previous default) loses `I'm OK` -> `I'm oK`
    // in exact arithmetic; this one keeps it (+0.688 vs -0.238, F32 +1.083) for +3.5 MB.
    // See docs/pcs-quality-root-cause.md.
    { "pcs", "pcs-xlmr-base-q4_k-mixed.gguf",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/a685c2ead4c14a590ba657c1ea5eaa1b7da7f955/"
      "pcs-xlmr-base-q4_k-mixed.gguf",
      "PCS punct+caps+segmentation (XLM-R-base, Q4_K+imatrix, enc.0+truecase head Q8_0)", "167 MB", "apache-2.0",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF" },
    { "pcs-q4k-imatrix", "pcs-xlmr-base-q4_k-imatrix.gguf",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/main/pcs-xlmr-base-q4_k-imatrix.gguf",
      "PCS punct+caps+segmentation (Q4_K+imatrix, previous default; one recorded casing loss)", "163 MB", "apache-2.0",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF" },
    { "pcs-iq4xs", "pcs-xlmr-base-iq4_xs.gguf",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/main/pcs-xlmr-base-iq4_xs.gguf",
      "PCS punct+caps+segmentation (IQ4_XS+imatrix)", "154 MB", "apache-2.0",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF" },
    { "pcs-q4k", "pcs-xlmr-base-q4_k.gguf",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/main/pcs-xlmr-base-q4_k.gguf",
      "PCS punct+caps+segmentation (Q4_K, no imatrix)", "163 MB", "apache-2.0",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF" },

    { "pcs-q8", "pcs-xlmr-base-q8_0.gguf",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/main/pcs-xlmr-base-q8_0.gguf",
      "PCS punct+caps+segmentation (XLM-R-base, q8_0 — exact ONNX parity)", "287 MB", "apache-2.0",
      "https://huggingface.co/cstr/pcs-xlmr-base-GGUF" },

    // PageCleave: gradient-boosted trees that split a page stack into documents.
    // Upstream's own file at an immutable commit; the engine reads this JSON directly.
    { "pagecleave", "pagecleave-tiny.json",
      "https://huggingface.co/arbazsiddiqui/pagecleave/resolve/3173beba45314580c3bce99f68b28a13c66bd455/tiny.json",
      "PageCleave 1.0.2 document splitting (300 trees, page text + thumbnail)", "1.4 MB", "apache-2.0",
      "https://huggingface.co/arbazsiddiqui/pagecleave" },

    // Uni-MuMER handwritten math OCR (Qwen3-VL / Qwen2.5-VL fine-tunes)
    { "uni-mumer-qwen3-vl-2b", "uni-mumer-qwen3-vl-2b-q4_k.gguf",
      "https://huggingface.co/cstr/uni-mumer-qwen3-vl-2b-GGUF/resolve/07f9ae65073bcee635c563d18c694ee4d7d4dfc6/"
      "uni-mumer-qwen3-vl-2b-q4_k.gguf",
      "Uni-MuMER handwritten math→LaTeX (Qwen3-VL-2B, 82% CROHME)", "1509 MB", "apache-2.0",
      "https://huggingface.co/cstr/uni-mumer-qwen3-vl-2b-GGUF" },

    // License: weights inherit the Qwen RESEARCH LICENSE of Qwen2.5-VL-3B (non-commercial);
    // engine gate CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1. tests/results/licenses/registry-qwen-audit.json
    { "uni-mumer-qwen2.5-vl-3b", "uni-mumer-qwen2.5-vl-3b-q4_k.gguf",
      "https://huggingface.co/cstr/uni-mumer-qwen2.5-vl-3b-GGUF/resolve/main/uni-mumer-qwen2.5-vl-3b-q4_k.gguf",
      "Uni-MuMER handwritten math→LaTeX (Qwen2.5-VL-3B, 82.25% CROHME; non-commercial)", "2614 MB", "qwen-research",
      "https://huggingface.co/cstr/uni-mumer-qwen2.5-vl-3b-GGUF" },

    // TexTeller 3.0 math OCR (ViT + TrOCR, 310M, printed + handwritten)
    { "texteller-3", "texteller-3-q8_0.gguf",
      "https://huggingface.co/cstr/texteller-3-GGUF/resolve/main/texteller-3-q8_0.gguf",
      "TexTeller 3.0 math→LaTeX (ViT+TrOCR, 310M, EN+CN)", "302 MB", "apache-2.0",
      "https://huggingface.co/cstr/texteller-3-GGUF" },

    // Sheet Music Transformer — Optical Music Recognition (ConvNext + transformer,
    // 21.4M). q8_0 decodes identically to HF; q4_k is too lossy for the AR decode.
    { "smt-grandstaff", "smt-grandstaff-q8_0.gguf",
      "https://huggingface.co/cstr/smt-grandstaff-GGUF/resolve/main/smt-grandstaff-q8_0.gguf",
      "Sheet Music Transformer OMR: staff notation→bekern (pianoform, 21.4M)", "24 MB", "mit",
      "https://huggingface.co/antoniorv6/smt-grandstaff" },

    // SMT++ full-page pianoform OMR (antoniorv6/SMT rewrite, 10.9M). Same engine
    // as smt-grandstaff but scaled config (maxlen 4353, 181-token vocab) + smt-main
    // forward (scaled attn, no pre-head ReLU) + reduce_ratio=1.0/invert preproc.
    // q8_0 per-stage cos ≥0.9998; greedy decode byte-identical to HF at f32/q8_0.
    { "smt-fp", "smt-fp-grandstaff-q8_0.gguf",
      "https://huggingface.co/cstr/smt-fp-grandstaff-GGUF/resolve/main/smt-fp-grandstaff-q8_0.gguf",
      "SMT++ full-page OMR: whole pianoform page→bekern (10.9M)", "16 MB", "mit",
      "https://huggingface.co/PRAIG/smt-fp-grandstaff" },

    // Polyphonic-TrOMR — Optical Music Recognition (ResNetV2+ViT encoder +
    // x-transformers decoder, ~22M). q8_0 decodes byte-identically to the
    // reference; camera/photo-robust. rhythm/pitch/lift streams merged to notation.
    { "tromr", "tromr-q8_0.gguf", "https://huggingface.co/cstr/tromr-GGUF/resolve/main/tromr-q8_0.gguf",
      "Polyphonic-TrOMR OMR: staff image→rhythm/pitch/lift notation (~22M, camera-robust)", "31 MB", "apache-2.0",
      "https://github.com/NetEase/Polyphonic-TrOMR" },

    // Flova/omr_transformer — handwritten/whiteboard OMR (DonutSwin + 4L mBART VED,
    // 143M). q8_0 decodes byte-identically to HF. Only permissive handwritten-music
    // OMR model; "simple notes" → LilyPond.
    { "flova", "flova-q8_0.gguf", "https://huggingface.co/cstr/flova-omr-GGUF/resolve/main/flova-q8_0.gguf",
      "Flova/omr_transformer OMR: handwritten/whiteboard music→LilyPond (143M)", "162 MB", "apache-2.0",
      "https://huggingface.co/Flova/omr_transformer" },
    // q4_k is half the size and decoded byte-exact on all three sample images
    // (the encoder's per-token cosine drifts but the greedy decode never flips).
    // q8_0 stays the default; q4_k is the smaller-download option (e.g. browser).
    { "flova-q4k", "flova-q4_k.gguf", "https://huggingface.co/cstr/flova-omr-GGUF/resolve/main/flova-q4_k.gguf",
      "Flova/omr_transformer OMR: handwritten music→LilyPond (Q4_K, byte-exact on samples)", "88 MB", "apache-2.0",
      "https://huggingface.co/Flova/omr_transformer" },
    { "flova-q8", "flova-q8_0.gguf", "https://huggingface.co/cstr/flova-omr-GGUF/resolve/main/flova-q8_0.gguf",
      "Flova/omr_transformer OMR: handwritten music→LilyPond (Q8_0)", "162 MB", "apache-2.0",
      "https://huggingface.co/Flova/omr_transformer" },

    // Transcoda-59M — zero-shot full-page OMR (ConvNeXt-V2 enc + 8L RoPE cross-attn
    // decoder, 59M). Score image→Humdrum **kern. OMR-NED SOTA on real historical
    // scans. Weights cc-by-4.0 (attribution required).
    // License: the encoder is fine-tuned from facebook/convnextv2-tiny-22k-224 (stage cosines
    // 0.95-0.99), whose ImageNet pre-trained weights Meta licenses CC-BY-NC; the upstream
    // cc-by-4.0 tag and "trained from scratch" note do not match the weights.
    { "transcoda", "transcoda-q8_0.gguf",
      "https://huggingface.co/cstr/transcoda-omr-GGUF/resolve/main/transcoda-q8_0.gguf",
      "Transcoda-59M zero-shot OMR: full-page score→Humdrum **kern (59M; non-commercial)", "69 MB", "cc-by-nc-4.0",
      "https://huggingface.co/btrkeks/transcoda-59M-zeroshot-v1" },

    // Vowel points and signs for --diacritize. The letters stay as they are.
    { "nakdimon", "nakdimon-f16.gguf",
      "https://huggingface.co/cstr/nakdimon-GGUF/resolve/0d2ec27da3e5bf3d6d089677f47b925c7dcab85e/nakdimon-f16.gguf",
      "Nakdimon 2.0.0: vowel points for modern Hebrew (--diacritize)", "16 MB", "mit",
      "https://github.com/elazarg/nakdimon" },
    { "crisp-tashkeel", "arabic-q8_0.gguf",
      "https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/"
      "arabic-q8_0.gguf",
      "Crisp Tashkeel pilot for classical Arabic (--diacritize)", "3 MB", "cc-by-4.0",
      "https://huggingface.co/cstr/CrispTashkeel-GGUF" },
    { "ichkil", "ichkil-q8_0.gguf",
      "https://huggingface.co/cstr/ichkil-GGUF/resolve/e34a516ccb4105939ac611bb1b665117f8563358/ichkil-q8_0.gguf",
      "Ichkil 0.3.0: vowel signs for Arabic (--diacritize)", "8 MB", "mit", "https://huggingface.co/ichkil/ichkil" },
    { "older-hebrew-points", "older-hebrew-points-q8_0.gguf",
      "https://huggingface.co/cstr/older-hebrew-points-GGUF/resolve/f44e8a5d7c8bd292678ea368f148bf9b946cb379/"
      "older-hebrew-points-q8_0.gguf",
      "Vowel points for the Hebrew of the Bible and the Mishnah (--diacritize)", "12 MB", "mit",
      "https://huggingface.co/cstr/older-hebrew-points-GGUF" },
    { "rabbinic-hebrew-points", "rabbinic-hebrew-points-q8_0.gguf",
      "https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF/resolve/97ed83be54c3f01ae33c7033c04687f899fcc6aa/"
      "rabbinic-hebrew-points-q8_0.gguf",
      "Vowel points for the Talmud and rabbinic Hebrew (--diacritize)", "12 MB", "cc-by-4.0",
      "https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF" },
    { "ancient-greek-accents", "ancient-greek-accents-q8_0.gguf",
      "https://huggingface.co/cstr/ancient-greek-accents-GGUF/resolve/9a29d948430c5230a50f5dfeb956c0ff7f11bdea/"
      "ancient-greek-accents-q8_0.gguf",
      "Accents and breathings for Ancient Greek, every grave as an acute (--diacritize)", "12 MB", "cc-by-sa-4.0",
      "https://huggingface.co/cstr/ancient-greek-accents-GGUF" },
    { "awesome-align-co", "awesome-align-co-q8_0.gguf",
      "https://huggingface.co/cstr/awesome-align-co-GGUF/resolve/6cba192511c60c3299235ea8767c23cc87efeb61/"
      "awesome-align-co-q8_0.gguf",
      "awesome-align: word alignment of German, French, Romanian and Chinese with English (--align)", "160 MB",
      "bsd-3-clause", "https://huggingface.co/aneuraz/awesome-align-with-co" },
    { "awesome-align-co-q4_k", "awesome-align-co-q4_k.gguf",
      "https://huggingface.co/cstr/awesome-align-co-GGUF/resolve/6cba192511c60c3299235ea8767c23cc87efeb61/"
      "awesome-align-co-q4_k.gguf",
      "awesome-align: word alignment of German, French, Romanian and Chinese with English, Q4_K (--align)", "132 MB",
      "bsd-3-clause", "https://huggingface.co/aneuraz/awesome-align-with-co" },
    { "philberta-word-alignment", "philberta-word-alignment-q8_0.gguf",
      "https://huggingface.co/cstr/philberta-word-alignment-GGUF/resolve/26539443cd8dd5b0129656a319282e1a05446668/"
      "philberta-word-alignment-q8_0.gguf",
      "PhilBerta: word alignment of Ancient Greek with English and Latin (--align)", "116 MB", "apache-2.0",
      "https://huggingface.co/glaux-nlp/PhilBerta-WordAlignment" },
    { "philberta-word-alignment-q4_k", "philberta-word-alignment-q4_k.gguf",
      "https://huggingface.co/cstr/philberta-word-alignment-GGUF/resolve/26539443cd8dd5b0129656a319282e1a05446668/"
      "philberta-word-alignment-q4_k.gguf",
      "PhilBerta: word alignment of Ancient Greek with English and Latin, Q4_K (--align)", "87 MB", "apache-2.0",
      "https://huggingface.co/glaux-nlp/PhilBerta-WordAlignment" },
    { "ugarit-grc-alignment", "ugarit-grc-alignment-q8_0.gguf",
      "https://huggingface.co/cstr/ugarit-grc-alignment-GGUF/resolve/e864213737ddabf964d75f20ede080ee8ef9ee5b/"
      "ugarit-grc-alignment-q8_0.gguf",
      "Ugarit: word alignment of Ancient Greek with many languages (--align)", "272 MB", "cc-by-4.0",
      "https://huggingface.co/UGARIT/grc-alignment" },
    { "ugarit-grc-alignment-q4_k", "ugarit-grc-alignment-q4_k.gguf",
      "https://huggingface.co/cstr/ugarit-grc-alignment-GGUF/resolve/e864213737ddabf964d75f20ede080ee8ef9ee5b/"
      "ugarit-grc-alignment-q4_k.gguf",
      "Ugarit: word alignment of Ancient Greek with many languages, Q4_K (--align)", "242 MB", "cc-by-4.0",
      "https://huggingface.co/UGARIT/grc-alignment" },

    { "lector-2b-v1-f16", "lector-2b-v1-f16.gguf",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF/resolve/56f7ad470f46edc6b16382bdd7317a7f28df2129/"
      "lector-2b-v1-f16.gguf",
      "Lector 2B-V1 F16 Latin print (experimental, --ocr-engine lector)", "4.44 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF" },
    { "lector-2b-v1-q8_0", "lector-2b-v1-q8_0.gguf",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF/resolve/56f7ad470f46edc6b16382bdd7317a7f28df2129/"
      "lector-2b-v1-q8_0.gguf",
      "Lector 2B-V1 Q8_0 Latin print (experimental, --ocr-engine lector)", "2.39 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF" },
    { "lector-2b-v1-q4_k", "lector-2b-v1-q4_k.gguf",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF/resolve/56f7ad470f46edc6b16382bdd7317a7f28df2129/"
      "lector-2b-v1-q4_k.gguf",
      "Lector 2B-V1 Q4_K Latin print (experimental, --ocr-engine lector)", "1.45 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-2b-v1-GGUF" },
    { "lector-4b-v2-f16", "lector-4b-v2-f16.gguf",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF/resolve/581c2ec364a32b1a98cd2e459a415a77734e10cf/"
      "lector-4b-v2-f16.gguf",
      "Lector 4B-V2 F16 Latin print (experimental, --ocr-engine lector)", "9.09 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF" },
    { "lector-4b-v2-q8_0", "lector-4b-v2-q8_0.gguf",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF/resolve/581c2ec364a32b1a98cd2e459a415a77734e10cf/"
      "lector-4b-v2-q8_0.gguf",
      "Lector 4B-V2 Q8_0 Latin print (experimental, --ocr-engine lector)", "4.86 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF" },
    { "lector-4b-v2-q4_k", "lector-4b-v2-q4_k.gguf",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF/resolve/581c2ec364a32b1a98cd2e459a415a77734e10cf/"
      "lector-4b-v2-q4_k.gguf",
      "Lector 4B-V2 Q4_K Latin print (experimental, --ocr-engine lector)", "2.76 GB", "apache-2.0",
      "https://huggingface.co/cstr/lector-4b-v2-GGUF" },

    { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr }
};

std::string cache_dir() {
    // Check env override
    const char * env = std::getenv("CRISPEMBED_CACHE_DIR");
    if (env && env[0]) {
        std::string value = env;
        size_t start = 0;
        while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start]))) {
            start++;
        }
        size_t end = value.size();
        while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
            end--;
        }
        value = value.substr(start, end - start);
        if (!value.empty()) return value;
    }

    // Default: per-user cache dir unless CRISPEMBED_CACHE_DIR is set.
    std::string home;
#ifdef _WIN32
    const char * h = std::getenv("USERPROFILE");
    if (!h) h = std::getenv("HOME");
    if (h) home = h;
#else
    const char * h = std::getenv("HOME");
    if (h) home = h;
#endif
    if (home.empty()) home = "/tmp";
    return (std::filesystem::path(home) / ".cache" / "crispembed").string();
}

static bool file_exists(const std::string & path) {
    // Use _stat64 on Windows: regular stat() has 32-bit st_size which overflows for files > 2 GB
#ifdef _WIN32
    struct __stat64 st;
    return _stat64(path.c_str(), &st) == 0 && st.st_size > 0;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && st.st_size > 0;
#endif
}

static void mkdirs(const std::string & path) {
    std::error_code ec;
    const std::filesystem::path requested(path);
    const std::filesystem::file_status link_status = std::filesystem::symlink_status(requested, ec);
    if (!ec && std::filesystem::is_symlink(link_status)) {
        const std::filesystem::path target = std::filesystem::read_symlink(requested, ec);
        if (!ec) {
            const std::filesystem::path resolved = target.is_absolute() ? target : requested.parent_path() / target;
            std::filesystem::create_directories(resolved, ec);
            return;
        }
    }
    std::filesystem::create_directories(requested, ec);
}

static long long file_size(const std::string & path) {
#ifdef _WIN32
    struct __stat64 st;
    if (_stat64(path.c_str(), &st) != 0) return -1;
#else
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return -1;
#endif
    return static_cast<long long>(st.st_size);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
// Accepts the payload only when its SHA-256 matches the pin for `source_url`
// in the generated model_hashes.h. A download that "succeeded" says nothing
// about what arrived; a GGUF is a graph this process then executes, so an
// unverified swap at the re-host is a code-execution path, not a data bug.
static bool download_file(const std::string & source_url, const std::string & dest_path) {
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    (void)source_url;
    (void)dest_path;
    return false;
#else
    // The single choke point every network fetch goes through (models and
    // their companions alike), so offline mode is enforced here rather than
    // trusted to each caller.
    if (offline()) {
        fprintf(stderr,
                "crispembed: offline mode — not downloading\n  %s\n"
                "Pre-populate the cache (%s) or pass a local .gguf path.\n",
                source_url.c_str(), cache_dir().c_str());
        return false;
    }
    if (!url_is_https(source_url)) {
        fprintf(stderr,
                "crispembed: refusing to download over a non-HTTPS URL:\n  %s\n"
                "Model payloads are executed as ggml graphs; plaintext transport is not\n"
                "an acceptable channel for them.\n",
                source_url.c_str());
        return false;
    }

    const char * expected_sha = model_pinned_sha256(source_url.c_str());
    if (!expected_sha && !unpinned_downloads_allowed()) {
        fprintf(stderr,
                "crispembed: no SHA-256 pin for\n  %s\n"
                "Refusing to install an unverified model payload. If this URL was just\n"
                "added to the registry, regenerate the pins:\n"
                "    python tools/fetch_model_hashes.py\n"
                "To override for a one-off, set CRISPEMBED_ALLOW_UNPINNED_MODEL=1.\n",
                source_url.c_str());
        return false;
    }

    std::string tmp = dest_path + ".tmp";

    // Ensure the destination directory exists — curl/wget will not create it,
    // and a missing cache dir otherwise fails with an opaque "No such file or
    // directory" while writing the .tmp.
    {
        std::filesystem::path parent = std::filesystem::path(dest_path).parent_path();
        if (!parent.empty()) mkdirs(parent.string());
    }

    // Resume-aware: if a previous attempt left a partial .tmp, log the
    // recovery and pass `-C -` / `-c` to curl / wget so we resume from
    // there instead of starting over. Hours of bandwidth saved on flaky
    // links. On success the .tmp is renamed; on failure we deliberately
    // KEEP the .tmp so the next attempt can resume rather than redo.
    long long resume_from = file_size(tmp);
    if (resume_from > 0) {
        fprintf(stderr, "Resuming download from %.1f MB...\n", resume_from / (1024.0 * 1024.0));
    }

    // `-C -` (curl) and `-c` (wget) tell the client to ask for HTTP Range
    // bytes=N- where N is the existing local size. Both handle the
    // already-complete case (HTTP 416) gracefully.
#ifdef _WIN32
    // Windows 10+ bundles curl.exe — supports -C -.
    std::string cmd = "curl.exe -fL -C - --progress-bar -o \"" + tmp + "\" \"" + source_url + "\"";
#else
    std::string cmd = "curl -fL -C - --progress-bar -o \"" + tmp + "\" \"" + source_url + "\"";
#endif
    // Hash the .tmp before it is renamed into the cache, so a payload that
    // fails the pin never occupies the path a later run would treat as a
    // valid cache hit. On a clean exit a mismatch deletes the .tmp rather than keeping it for
    // resume: resuming onto wrong bytes only produces more wrong bytes.
    // An embedding host (e.g. the Dart VM in CrispFolio) can reap the
    // shell before system() waits for it. Only a pinned digest can prove
    // completion in that case. Never override an observed nonzero exit.
    auto install_if_verified = [&](int status) -> bool {
        if (status != 0) {
#ifdef _WIN32
            return false;
#else
            if (status != -1 || errno != ECHILD || !expected_sha) return false;
#endif
        }
        if (!file_exists(tmp)) return false;
        if (!expected_sha) { // only reachable with CRISPEMBED_ALLOW_UNPINNED_MODEL=1
            fprintf(stderr, "crispembed: WARNING — installing UNVERIFIED model payload from %s\n", source_url.c_str());
            rename(tmp.c_str(), dest_path.c_str());
            return true;
        }
        fprintf(stderr, "Verifying SHA-256...\n");
        const std::string actual = sha256_file(tmp);
        if (actual.empty()) {
            fprintf(stderr, "crispembed: could not read %s to verify it.\n", tmp.c_str());
            return false;
        }
        if (actual != expected_sha) {
            if (status != 0) {
                // With no exit status the transfer may be partial. Keep it
                // outside the cache entry for the usual resume path.
                fprintf(stderr, "crispembed: missing child status and incomplete or invalid payload.\n");
                return false;
            }
            fprintf(stderr,
                    "crispembed: SHA-256 MISMATCH for\n  %s\n"
                    "  expected %s\n"
                    "  actual   %s\n"
                    "Discarding the download. The re-host content changed, the transfer was\n"
                    "corrupted, or a stale partial was resumed onto. If the model was\n"
                    "legitimately re-uploaded, re-run tools/fetch_model_hashes.py.\n",
                    source_url.c_str(), expected_sha, actual.c_str());
            std::remove(tmp.c_str());
            return false;
        }
        return rename(tmp.c_str(), dest_path.c_str()) == 0;
    };

    // NOLINTNEXTLINE(bugprone-command-processor)
    int ret = system(cmd.c_str());
    if (install_if_verified(ret)) return true;

#ifndef _WIN32
    // wget fallback (Linux/macOS only). `-c` resumes the partial .tmp.
    cmd = "wget -c -q --show-progress -O \"" + tmp + "\" \"" + source_url + "\"";
    // NOLINTNEXTLINE(bugprone-command-processor)
    ret = system(cmd.c_str());
    if (install_if_verified(ret)) return true;
#endif

    // Both attempts failed. Keep the .tmp so the next invocation can
    // resume from wherever curl/wget reached. If the partial is corrupt
    // (server changed, mid-byte error) the caller can `rm <cache>/*.tmp`
    // manually — bandwidth-cheap to lose, expensive to redo from zero.
    long long partial = file_size(tmp);
    if (partial > 0) {
        fprintf(stderr, "Download failed; partial %.1f MB kept at %s — re-run to resume.\n",
                partial / (1024.0 * 1024.0), tmp.c_str());
    }
    return false;
#endif
}

bool license_requires_acceptance(const char * spdx) {
    if (!spdx || !*spdx) return false;
    // cc-by-nc-* (and friends)
    if (strncmp(spdx, "cc-by-nc", 8) == 0) return true;
    // Vendor licenses with use-restriction policies the user must accept.
    static const char * restricted[] = {
        "gemma",
        "llama2",
        "llama3",
        "llama3.1",
        "llama3.2",
        "llama3.3",
        "llama4",
        "qwen-research",
        "mistral-ai-research",
        "tongyi-qianwen-research",
        "tongyi-qianwen",
        "lfm1.0",
        // OXR License: Apache-2.0 plus USD 2M commercial thresholds, SoMark attribution
        // for online services, no competing hosted API (licenses/oxr-LICENSE).
        "oxr",
        // Modified AI Pubs OpenRAIL-M of Datalab (Surya): no use by companies with more than
        // USD 5M revenue or funding, nor for products that compete with theirs.
        "openrail-m",
        "other",
        nullptr,
    };
    for (const char ** p = restricted; *p; ++p) {
        if (strcmp(spdx, *p) == 0) return true;
    }
    return false;
}

bool accept_biometric_use(const char * model_label, bool accepted_flag) {
    // Every success path also arms the library-level gate in
    // crispembed_face_init(), so the acknowledgement is made once and honoured
    // by both the CLI's own cnn_embed calls and the public C ABI.
    if (accepted_flag) {
        crispembed_accept_biometric_use();
        return true;
    }
    const char * env = std::getenv("CRISPEMBED_ACCEPT_BIOMETRIC");
    if (env && *env && strcmp(env, "0") != 0) {
        crispembed_accept_biometric_use();
        return true;
    }

    const char * label = (model_label && *model_label) ? model_label : "this model";
    fprintf(stderr, "\n'%s' is a FACE RECOGNITION model.\n", label);
    fprintf(stderr, "Its output is a biometric template — special-category personal data under\n");
    fprintf(stderr, "GDPR Art. 9, which generally needs an Art. 9(2) basis (e.g. explicit consent)\n");
    fprintf(stderr, "before you process it.\n");
    fprintf(stderr, "Using it to search a gallery (1:N identification) builds a biometric\n");
    fprintf(stderr, "identification system: high-risk under EU AI Act Annex III §1 from\n");
    fprintf(stderr, "2 December 2027, and prohibited outright in some settings (Art. 5).\n");
    fprintf(stderr, "See POLICY.md.\n\n");

    if (isatty(fileno(stdin))) {
        fprintf(stderr, "Acknowledge and continue? [y/N] ");
        char c = 0;
        if (scanf(" %c", &c) != 1 || (c != 'y' && c != 'Y')) return false;
        crispembed_accept_biometric_use();
        return true;
    }

    fprintf(stderr, "error: refusing to run a face recognition model without acknowledgement.\n");
    fprintf(stderr, "       Pass --accept-biometric (or set CRISPEMBED_ACCEPT_BIOMETRIC=1).\n");
    return false;
}

static bool license_accepted(const char * spdx, const std::string & accepted_arg, bool allow_blanket_arg) {
    return core_license::accepted(spdx, accepted_arg, allow_blanket_arg, core_env::value("CRISPEMBED_ACCEPT_LICENSE"));
}

// ── Load-time licence check for embedders, rerankers and GLiNER ─────────────
// Same acceptance rule as the restricted OCR engines (core/license_gate.h):
// crispembed_accept_model_license(tag) or the per-licence variable. Download
// acceptance (--accept-license, CRISPEMBED_ACCEPT_LICENSE) does not count.
// These loaders refused nothing before, so for one release an unacknowledged
// load only warns; CRISPEMBED_ENFORCE_LICENSE_GATE=1 refuses it already.

static const char * license_notice(const std::string & spdx) {
    if (spdx.rfind("cc-by-nc", 0) == 0) return "non-commercial use only";
    if (spdx == "gemma") return "Gemma Terms of Use and Prohibited Use Policy";
    if (spdx == "lfm1.0") return "LFM Open License v1.0";
    return nullptr;
}

bool require_license_for_load(const char * path, const char * gguf_license, const char * what) {
    if (!path || !*path) return true;
    const std::string base = std::filesystem::path(path).filename().string();

    // A registry entry, matched by file name, is authoritative; otherwise a
    // restricted general.license in the file itself decides.
    const ModelEntry * entry = nullptr;
    for (const ModelEntry * e = k_registry; e->name; e++) {
        if (base == e->filename) {
            entry = e;
            break;
        }
    }
    std::string spdx;
    if (entry) {
        if (license_requires_acceptance(entry->license)) spdx = entry->license;
    } else if (gguf_license && *gguf_license) {
        for (const char * c = gguf_license; *c; ++c) spdx.push_back((char)std::tolower((unsigned char)*c));
        // "other" is too vague to name a licence the caller could accept.
        if (spdx == "other" || !license_requires_acceptance(spdx.c_str())) spdx.clear();
    }
    if (spdx.empty() || core_license::load_accepted(spdx.c_str())) return true;

    std::string label = what && *what ? what : "this model";
    if (entry) label += std::string(" (") + entry->name + ")";
    const char * notice = license_notice(spdx);
    return core_license::warn_or_require_load(spdx.c_str(), label.c_str(), notice);
}

// Install an entry's companion file (an mmproj vision tower, say) next to the
// main GGUF. The engine finds it by scanning the model's own directory, so the
// two must land in the same place. Returns false only when the companion was
// wanted and could not be installed; the caller warns rather than failing the
// main resolve, so the engine reports the specific missing piece.
static bool ensure_companion(const ModelEntry * entry, const std::string & dir) {
    if (!entry->companion_url || !entry->companion_file) return true;

    const std::string path = dir + "/" + entry->companion_file;
    if (file_exists(path)) return true;

    if (!download_supported() || offline()) {
        fprintf(stderr, "Model '%s' needs companion file %s, and %s.\n", entry->name, entry->companion_file,
                offline() ? "offline mode forbids downloading it" : "auto-download is unavailable");
        return false;
    }

    // No second license prompt: the companion ships under the same terms as
    // the model it belongs to, and the main file's gate has already run.
    fprintf(stderr, "Downloading companion %s (%s)...\n", entry->companion_file,
            entry->companion_size ? entry->companion_size : entry->approx_size);
    if (!download_file(entry->companion_url, path)) {
        fprintf(stderr, "Companion download failed (%s).\n", entry->companion_file);
        return false;
    }
    fprintf(stderr, "Downloaded to %s\n", path.c_str());
    return true;
}

// Registry lookup shared by resolve_model and model_license_info, so the
// licence an app shows is the licence of the entry resolve_model will fetch:
// exact name or filename first, then the first substring match.
static const ModelEntry * find_entry(const std::string & arg) {
    for (const ModelEntry * e = k_registry; e->name; e++) {
        if (arg == e->name || arg == e->filename) return e;
    }
    for (const ModelEntry * e = k_registry; e->name; e++) {
        if (strstr(e->name, arg.c_str()) || strstr(e->filename, arg.c_str())) return e;
    }
    return nullptr;
}

static std::string resolve_model_impl(const std::string & arg, bool auto_download, const std::string & accepted_license,
                                      bool allow_blanket);

std::string resolve_model(const std::string & arg, bool auto_download, const std::string & accepted_license) {
    return resolve_model_impl(arg, auto_download, accepted_license, true);
}

std::string resolve_model_accepting(const std::string & arg, bool auto_download, const std::string & accepted_spdx) {
    if (accepted_spdx.empty() || core_license::is_blanket(accepted_spdx)) {
        fprintf(stderr,
                "error: crispembed_resolve_model_accepting needs one exact license tag, got '%s'.\n"
                "       Blanket acceptance (\"all\", \"*\") is only available via --accept-license or\n"
                "       CRISPEMBED_ACCEPT_LICENSE.\n",
                accepted_spdx.c_str());
        return "";
    }
    return resolve_model_impl(arg, auto_download, accepted_spdx, false);
}

int model_license_info(const std::string & arg, const char ** out_name, const char ** out_spdx,
                       const char ** out_card_url, const char ** out_display_name) {
    const ModelEntry * entry = arg.empty() ? nullptr : find_entry(arg);
    if (out_name) *out_name = entry ? entry->name : nullptr;
    if (out_spdx) *out_spdx = entry ? entry->license : nullptr;
    if (out_card_url) *out_card_url = entry ? entry->model_card_url : nullptr;
    if (out_display_name) *out_display_name = entry ? entry->desc : nullptr;
    if (!entry) return -1;
    return license_requires_acceptance(entry->license) ? 1 : 0;
}

static std::string resolve_model_impl(const std::string & arg, bool auto_download, const std::string & accepted_license,
                                      bool allow_blanket) {
    // If it's already a file path, use it directly
    if (file_exists(arg)) return arg;

    const ModelEntry * entry = find_entry(arg);

    if (!entry) {
        fprintf(stderr, "Unknown model: '%s'\n", arg.c_str());
        fprintf(stderr, "Use --list-models to see available models.\n");
        return "";
    }

    // Check cache
    std::string dir = cache_dir();
    std::string cached = dir + "/" + entry->filename;

    if (file_exists(cached)) {
        // The model is cached but a companion may not be — a cache populated
        // before the companion was registered, or an interrupted install.
        ensure_companion(entry, dir);
        return cached;
    }

    // Offline: fail before any license/download prompt, naming where the
    // file was expected so it can be staged there ahead of time.
    if (offline()) {
        fprintf(stderr,
                "Model '%s' is not cached and offline mode is on (--offline / CRISPEMBED_OFFLINE / "
                "HF_HUB_OFFLINE).\n  expected: %s\n  source:   %s\n",
                entry->name, cached.c_str(), entry->url);
        return "";
    }

    const bool restricted = license_requires_acceptance(entry->license);
    const bool accepted = license_accepted(entry->license, accepted_license, allow_blanket);
    // The per-call acceptance API (allow_blanket == false) never prompts: an
    // app has already asked its user, and a mismatched tag must be refused
    // the same way whether or not the host process happens to own a TTY.
    const bool is_tty = allow_blanket && isatty(fileno(stdin));

    // Download flow:
    //   - For permissive licenses: existing behaviour (auto_download or
    //     interactive [y/N]).
    //   - For restricted licenses (cc-by-nc-*, gemma, other): require
    //     explicit acceptance via --accept-license <spdx>,
    //     CRISPEMBED_ACCEPT_LICENSE=<spdx>, or an interactive prompt that
    //     shows the license + model card URL. `auto_download` alone is NOT
    //     sufficient.
    if (restricted) {
        if (!accepted) {
            if (is_tty) {
                fprintf(stderr, "Model '%s' is released under a restricted license:\n", entry->name);
                fprintf(stderr, "  License:    %s\n", entry->license);
                fprintf(stderr, "  Model card: %s\n", entry->model_card_url ? entry->model_card_url : "(unknown)");
                if (strncmp(entry->license, "cc-by-nc", 8) == 0) {
                    fprintf(stderr, "  Notice:     non-commercial use only — see upstream model card for terms.\n");
                } else if (strcmp(entry->license, "gemma") == 0) {
                    fprintf(stderr, "  Notice:     governed by Google's Gemma Terms of Use & Prohibited Use Policy.\n");
                } else {
                    fprintf(stderr, "  Notice:     review the upstream model card for the full license terms.\n");
                }
                fprintf(stderr, "Download %s (%s) and accept this license? [y/N] ", entry->filename,
                        entry->approx_size);
                char c = 0;
                if (scanf(" %c", &c) != 1 || (c != 'y' && c != 'Y')) {
                    return "";
                }
            } else {
                fprintf(stderr, "error: model '%s' is released under '%s' (restricted).\n", entry->name,
                        entry->license);
                fprintf(stderr,
                        "       Pass --accept-license %s (or set "
                        "CRISPEMBED_ACCEPT_LICENSE=%s) to acknowledge.\n",
                        entry->license, entry->license);
                if (entry->model_card_url) {
                    fprintf(stderr, "       Model card: %s\n", entry->model_card_url);
                }
                return "";
            }
        }
    } else if (!auto_download) {
        if (is_tty) {
            fprintf(stderr, "Model '%s' not found locally.\n", entry->name);
            fprintf(stderr, "  License: %s   (%s)\n", entry->license ? entry->license : "?",
                    entry->model_card_url ? entry->model_card_url : "");
            fprintf(stderr, "Download %s (%s) from HuggingFace? [y/N] ", entry->filename, entry->approx_size);
            char c = 0;
            if (scanf(" %c", &c) != 1 || (c != 'y' && c != 'Y')) {
                return "";
            }
        } else {
            fprintf(stderr, "Model '%s' not found. Use --auto-download to download automatically.\n", entry->name);
            return "";
        }
    }

    if (!download_supported()) {
        fprintf(stderr, "Model '%s' is not cached, and auto-download is unavailable on iOS builds.\n", entry->name);
        return "";
    }

    mkdirs(dir);
    fprintf(stderr, "Downloading %s (%s, license: %s)...\n", entry->filename, entry->approx_size,
            entry->license ? entry->license : "?");
    if (download_file(entry->url, cached)) {
        fprintf(stderr, "Downloaded to %s\n", cached.c_str());
        ensure_companion(entry, dir);
        return cached;
    } else {
        fprintf(stderr, "Download failed.\n");
        return "";
    }
}

void list_models() {
    fprintf(stderr, "Available models:\n");
    fprintf(stderr, "  %-40s %-14s %-9s %-22s %s\n", "Name", "License", "Size", "Scripts", "Description");
    fprintf(stderr, "  %-40s %-14s %-9s %-22s %s\n", "----", "-------", "----", "-------", "-----------");
    for (const ModelEntry * e = k_registry; e->name; e++) {
        std::string cached = cache_dir() + "/" + e->filename;
        const char * status = file_exists(cached) ? " [cached]" : "";
        const char * license = e->license ? e->license : "?";
        const char * marker = license_requires_acceptance(e->license) ? "*" : " ";
        // Blank for every non-OCR-recognizer row: the column states scanned
        // dictionary coverage, and an unscanned model must not read as one
        // with no coverage.
        const char * scripts = (e->languages && *e->languages) ? e->languages : "";
        fprintf(stderr, " %s%-40s %-14s %-9s %-22s %s%s\n", marker, e->name, license, e->approx_size, scripts, e->desc,
                status);
    }
    fprintf(stderr, "\n  * = restricted license (non-commercial or vendor terms); "
                    "requires --accept-license <spdx> or interactive consent.\n");
    fprintf(stderr, "  Scripts = characters the recognizer's dictionary can emit, scanned from the shipped\n"
                    "  GGUF (tools/scan_model_languages.py). Coverage is necessary, NOT sufficient, for\n"
                    "  quality; a blank means not scanned, not \"none\". See docs/LANGUAGES.md.\n");
}

int n_models() {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++) n++;
    return n;
}

const char * model_name(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->name;
    return nullptr;
}

const char * model_desc(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->desc;
    return nullptr;
}

const char * model_filename(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->filename;
    return nullptr;
}

const char * model_size(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->approx_size;
    return nullptr;
}

const char * model_license(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->license;
    return nullptr;
}

const char * model_card_url(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->model_card_url;
    return nullptr;
}

const char * model_languages(int i) {
    int n = 0;
    for (const ModelEntry * e = k_registry; e->name; e++, n++)
        if (n == i) return e->languages;
    return nullptr;
}

const char * get_query_prefix(const char * model) {
    return query_prefix(model);
}
const char * get_passage_prefix(const char * model) {
    return passage_prefix(model);
}

} // namespace crispembed_mgr

extern "C" int crispembed_get_model_download_info_v1(const char * exact_name, crispembed_model_download_info_v1 * out) {
    if (!out) return -1;
    *out = {};
    if (!exact_name) return -1;

    // This lookup only borrows static registry/hash entries. It deliberately
    // does not call resolve_model(), which can use fuzzy matching, cache paths,
    // license prompts and platform-specific download subprocesses.
    for (const auto * entry = crispembed_mgr::k_registry; entry->name; ++entry) {
        if (std::strcmp(exact_name, entry->name) != 0) continue;
        out->name = entry->name;
        out->license = entry->license;
        out->model_card_url = entry->model_card_url;
        out->requires_license_acceptance = crispembed_mgr::license_requires_acceptance(entry->license) ? 1 : 0;
        out->primary.filename = entry->filename;
        out->primary.url = entry->url;
        if (entry->url) out->primary.sha256 = crispembed_mgr::model_pinned_sha256(entry->url);
        if (entry->companion_file || entry->companion_url) {
            out->has_companion = 1;
            out->companion.filename = entry->companion_file;
            out->companion.url = entry->companion_url;
            if (entry->companion_url) {
                out->companion.sha256 = crispembed_mgr::model_pinned_sha256(entry->companion_url);
            }
        }
        return 1;
    }
    return 0;
}
