// Internal C++ API for the reconstructed Muharaf calibrated CTC beam decoder
// with the upstream character 5-gram LM (models/char_ngram_lm/char_lm.json).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace muharaf_lm {

struct config {
    double lm_weight = 0.2;
    double length_bonus = 0.1;
    double blank_penalty = 0.6;
    double word_boundary_bonus = 0.0;
    int beam_width = 25;
    int top_k = 40;
};

struct result {
    std::string text;
    double score = 0.0;
};

class decoder {
public:
    // Loads upstream char_lm.json. Returns false and fills error on failure.
    bool load(const std::string & path, std::string * error = nullptr);

    // Decode raw logits [time_steps, num_classes] (row-major, class 0 = blank,
    // classes 1..num_classes-1 map to alphabet[c-1]).
    result decode(const float * logits, int time_steps, int num_classes, const std::vector<std::string> & alphabet,
                  const config & cfg) const;

    // Character log-probability with start padding already in context.
    double logprob(const std::string & context, const std::string & ch) const;
    std::string next_context(const std::string & context, const std::string & ch) const;
    bool has_vocabulary_char(const std::string & ch) const;
    const std::string & start_context() const { return start_context_; }
    int order() const { return order_; }
    double smoothing() const { return smoothing_; }
    size_t vocabulary_size() const { return vocabulary_.size(); }

private:
    int order_ = 5;
    double smoothing_ = 0.1;
    std::vector<std::string> vocabulary_;
    std::unordered_map<std::string, bool> vocab_present_;
    std::unordered_map<std::string, int64_t> context_counts_;
    std::unordered_map<std::string, int64_t> ngram_counts_;
    std::string start_context_;
};

} // namespace muharaf_lm
