// Qwen2-VL family decode policy. The upstream-profile PaddleOCR-VL checkpoints
// use unconstrained greedy decoding; older GGUFs retain the legacy behavior.
#pragma once

#include <cstdlib>

namespace qwen2vl_decode_policy {

inline int no_repeat_ngram(int existing_default, bool paddle_upstream_profile, const char * override_value) {
    if (override_value && *override_value) return std::atoi(override_value);
    return paddle_upstream_profile ? 0 : existing_default;
}

// Only the upstream Paddle profile with an ordinary F16 KV cache is a
// candidate for the opt-in persistent graph. Other cache types and legacy
// checkpoints keep their current decode path until separately qualified.
inline bool paddle_reuse_decode_graph(bool upstream_profile, bool f16_backend_cache, bool opt_in) {
    return upstream_profile && f16_backend_cache && opt_in;
}

} // namespace qwen2vl_decode_policy
