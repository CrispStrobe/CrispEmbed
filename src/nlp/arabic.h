#pragma once
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace crisparabic {
using Analysis = std::map<std::string, std::string>;
struct Token {
    size_t start = 0, end = 0; // half-open UTF-8 bytes
    std::string text, norm, pos, lemma, root, pattern, dep;
    int head = -1; // document token index, root points to itself
    bool arabic = false;
    std::vector<Analysis> analyses;
    std::vector<std::string> segments;
    int selected = -1;
    std::vector<std::string> segment_pos; // parallel to literal segments when exposed by the tagger
    std::string classical_rule;
};
struct Sentence {
    size_t begin, end;
}; // token indices
struct Entity {
    size_t start, end;
    std::string label;
}; // bytes
struct Doc {
    std::string text, diacritized;
    std::vector<Token> tokens;
    std::vector<Sentence> sentences;
    std::vector<Entity> entities;
    std::vector<float> embedding;
    auto begin() const { return tokens.begin(); }
    auto end() const { return tokens.end(); }
    std::string json() const;
};
bool supported_language(const std::string & language);
std::string normalize(const std::string & text, const std::string & language = "ar");
Doc tokenize(const std::string & text, const std::string & language = "ar");
double similarity(const Doc & a, const Doc & b);
struct Options {
    std::string model, manifest, sha256, diacritizer, encoder, ner;
    int threads = 1;
    std::string language = "ar";
    bool classical = false;
};
// Contexts own their weights. Use one instance per concurrent caller.
class Arabic {
    struct Impl;
    std::shared_ptr<Impl> impl;

public:
    explicit Arabic(const Options & options = {});
    Arabic(const Arabic &) = delete;
    Arabic & operator=(const Arabic &) = delete;
    Doc process(const std::string & text);
};
} // namespace crisparabic
