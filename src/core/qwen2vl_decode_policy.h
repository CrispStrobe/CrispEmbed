// Qwen2-VL family decode policy. The upstream-profile PaddleOCR-VL checkpoints
// use unconstrained greedy decoding; older GGUFs retain the legacy behavior.
#pragma once

#include <cstdlib>

namespace qwen2vl_decode_policy {

inline int no_repeat_ngram(int existing_default, bool paddle_upstream_profile, const char * override_value) {
    if (override_value && *override_value) return std::atoi(override_value);
    return paddle_upstream_profile ? 0 : existing_default;
}

} // namespace qwen2vl_decode_policy
