#pragma once

#include <cmath>
#include <cstddef>

namespace core_ctc {
// Paddle CTCLabelDecode's mean selected softmax probability. This observes the
// existing decoder's decisions; it never chooses IDs or changes text/logits.
// A null destination disables all row scans and probability work.
class probability_mean {
public:
    probability_mean(float * destination, int classes, std::size_t vocabulary_size)
        : destination_(destination), classes_(classes),
          valid_(classes > 0 && std::size_t(classes) == vocabulary_size + 1) {
        if (destination_) *destination_ = -1.0f;
    }

    void observe(const float * row, int best, bool emitted) {
        last_probability_ = -1.0f;
        if (!destination_ || !valid_) return;
        if (!row || best < 0 || best >= classes_) {
            valid_ = false;
            return;
        }
        // Validate even ignored/blank rows: unavailable must not look like a
        // plausible probability when the inference contains nonfinite logits.
        for (int k = 0; k < classes_; ++k)
            if (!std::isfinite(row[k])) {
                valid_ = false;
                return;
            }
        if (!emitted) return;
        double denominator = 0.0;
        for (int k = 0; k < classes_; ++k) denominator += std::exp(double(row[k]) - double(row[best]));
        if (!std::isfinite(denominator) || denominator < 1.0) {
            valid_ = false;
            return;
        }
        const double probability = 1.0 / denominator;
        last_probability_ = float(probability);
        sum_ += probability;
        ++count_;
    }

    void finish() const {
        if (destination_ && valid_) *destination_ = count_ ? float(sum_ / double(count_)) : 0.0f;
    }

    float last_probability() const { return last_probability_; }

private:
    float * destination_;
    int classes_;
    bool valid_;
    double sum_ = 0.0;
    std::size_t count_ = 0;
    float last_probability_ = -1.0f;
};
} // namespace core_ctc
