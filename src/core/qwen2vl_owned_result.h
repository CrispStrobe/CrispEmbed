// Qwen2-VL family output state. Unlike an engine context or its borrowed C
// buffers, this plain value can outlive a request, subsequent calls, and model
// teardown. Copy it under the caller's existing exclusive model ownership.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen2vl_ocr {

struct owned_result {
    std::string text;
    std::string raw_text;
    std::vector<float> confidences;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> completion_ids;
    int32_t grid[3] = { 0, 0, 0 };
    int max_tokens = 0;
    bool ok = false;
    bool eos = false;
    bool capped = false;

    void clear() {
        text.clear();
        raw_text.clear();
        confidences.clear();
        prompt_ids.clear();
        completion_ids.clear();
        grid[0] = grid[1] = grid[2] = 0;
        max_tokens = 0;
        ok = eos = capped = false;
    }

    float mean_confidence() const {
        if (confidences.empty()) return 0.0f;
        double sum = 0;
        for (float c : confidences) sum += c;
        return (float)(sum / confidences.size());
    }
};

// A failed request never exports partial or stale data into a completed
// result. A genuinely empty successful recognition is distinguishable by ok.
inline bool copy_owned_result(const owned_result * source, owned_result & dest) {
    if (!source || !source->ok) {
        dest.clear();
        return false;
    }
    dest = *source;
    return true;
}

} // namespace qwen2vl_ocr
