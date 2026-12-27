#pragma once
#include "arabic.h"
namespace crisparabic {
struct Scores {
    std::vector<float> hidden, labels, arcs, pos_logits;
    std::vector<std::string> pos_tags;
    std::vector<std::vector<std::string>> segments;
};
class Context {
    struct State;
    std::shared_ptr<State> state;

public:
    explicit Context(const std::string & path, const std::string & language = "ar");
    Scores predict(const Doc & doc, Sentence sentence, int threads) const;
    void decode(Doc & doc, Sentence sentence, const Scores & scores, bool entities) const;
    // Keep the original decisions available for paired decoder evaluation.
    void decode(Doc & doc, Sentence sentence, const Scores & scores, bool entities, bool legacy) const;
};
} // namespace crisparabic
