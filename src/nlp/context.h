#pragma once
#include "arabic.h"
namespace crisparabic {
struct PosSpan {
    size_t start, end; // original UTF-8 bytes
    std::string pos;
};
struct PosTrace {
    PosSpan surface;
    size_t representative;
    bool literal;
    std::vector<std::string> forms, tags;
};
// A restored letter cannot be assigned a byte range in the original text.
bool literal_split(const Token & token, const std::vector<std::string> & parts);

struct PosActivations {
    std::vector<size_t> representatives;
    std::vector<float> hidden, logits;
};

struct Scores {
    std::vector<float> hidden, labels, arcs, pos_logits;
    std::vector<std::string> pos_tags;
    std::vector<std::vector<std::string>> segments;
    std::vector<std::vector<std::string>> segment_pos;
};
class Context {
    friend class PairedPosContext;
    struct State;
    std::shared_ptr<State> state;

public:
    explicit Context(const std::string & path, const std::string & language = "ar");
    std::vector<PosSpan> component_spans(const Doc & doc, Sentence sentence) const;
    std::vector<PosTrace> component_trace(const Doc & doc, Sentence sentence, bool compatible_only = false) const;
    PosActivations pos_activations(const Doc & doc, Sentence sentence) const;
    Scores predict(const Doc & doc, Sentence sentence, int threads) const;
    void decode(Doc & doc, Sentence sentence, const Scores & scores, bool entities) const;
    // Keep the original decisions available for paired decoder evaluation.
    void decode(Doc & doc, Sentence sentence, const Scores & scores, bool entities, bool legacy) const;
};
struct PairedPosTrace {
    std::vector<PosTrace> primary, alternate;
    size_t passes;
};

// Standalone evaluator diagnostic for two taggers that differ only at the splitter.
class PairedPosContext {
    Context primary, alternate;
    bool reuse;

public:
    PairedPosContext(Context primary, Context alternate, bool reuse);
    PairedPosTrace trace(const Doc & doc, Sentence sentence) const;
};
} // namespace crisparabic
