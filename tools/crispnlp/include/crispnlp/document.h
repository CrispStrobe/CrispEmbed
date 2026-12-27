#pragma once
#include "nlp/pipeline.h"
#include <iosfwd>
#include <memory>

namespace crispnlp {
struct Reading {
    std::string lemma, feats, source;
    std::vector<std::string> candidates;
};

struct Span {
    size_t begin, end; // half-open token indices
    std::string label;
};

struct Document {
    Doc native;
    std::vector<Reading> readings;
    std::vector<Span> entities, noun_chunks;
    std::vector<std::vector<size_t>> children;
    std::string json() const;
    std::string conllu() const;
};

struct Config {
    Options runtime;
    std::string morphology, inflections, entities;
};

class Analyzer {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit Analyzer(const Config &);
    ~Analyzer();
    Document process(const std::string & text);
};

// Count contextual readings from CoNLL-U. Multiword ranges and their
// component words are excluded because they have different boundaries.
void train(const std::string & language, std::istream & input, std::ostream & model);
void evaluate(const std::string & language, std::istream & model, std::istream & gold, std::ostream & report);
} // namespace crispnlp
