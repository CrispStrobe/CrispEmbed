#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace salamanca_canine {
constexpr int sequence = 128;
constexpr int max_batch = 4;
constexpr double threshold = 0.0016470615519210696;
using ids = std::array<int32_t, sequence>;
using activations = std::map<std::string, std::vector<float>>;

struct frame {
    ids tokens;
    ids attention;
};

struct model;
model * load(const char * path, int threads, bool compact = false);
void free(model * context);
bool encode(const std::string & left, const std::string & right, ids & tokens, ids & attention);
bool infer(model * context, const ids & tokens, const ids & attention, float & logit, activations * trace = nullptr);
// Each frame retains its original attention mask and independent convolution context.
bool infer_batch(model * context, const frame * frames, size_t count, float * logits, activations * trace = nullptr);
double probability(float logit);
} // namespace salamanca_canine
