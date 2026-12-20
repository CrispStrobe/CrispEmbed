// generation_bounds.h — keep autoregressive OCR decoding inside its context
// and stop runaway repetition.
//
// Two shared pieces for every VLM / seq2seq decode loop:
//
//  * clamp_new_tokens(): the number of new tokens that still fits. A request
//    for more new tokens than the context (or the allocated KV cache) holds
//    used to run past the cache and abort inside ggml (a ggml.c size assert
//    took the process down at ~2064 tokens of a LightOnOCR loop). The caller
//    now generates the clamped count and reports the output as truncated.
//
//  * repetition_guard: stops a greedy loop that has degenerated into
//    repeating one token or one short token cycle. The reference generation
//    configs of these OCR models set no repetition_penalty and no
//    no_repeat_ngram_size (LightOnOCR samples with temperature 0.2/top_p 0.9;
//    engines whose reference does set a no-repeat n-gram use
//    core/no_repeat_ngram.h). The guard never changes a token: it only ends
//    generation once the tail is periodic (period <= 32 tokens) for at least
//    CRISPEMBED_VLM_REPEAT_STOP tokens (default 200; 0 disables) and at least
//    eight periods, so text that does not loop is byte-identical with and
//    without it. The tail that triggered the stop is kept (one copy of the
//    loop is useful text more often than not); callers that want it trimmed
//    can use loop_start().
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace core_decode {

// New tokens that fit: min(requested, capacity - used), never negative.
// capacity is the model context (max positions) or the allocated KV length,
// whichever is smaller; used counts every position already taken (prompt,
// image tokens, special tokens). Sets *truncated and warns once per call site
// when the request was reduced.
// CRISPEMBED_VLM_MAX_NEW_TOKENS caps every request that goes through
// clamp_new_tokens (0 or unset = no cap). It bounds the KV cache, which is
// sized for prompt + new tokens: 4096 new tokens cost ~470 MiB of F16 cache on
// Qwen3-VL-2B whatever the page.
inline int env_max_new_tokens() {
    static const int v = [] {
        const char * e = std::getenv("CRISPEMBED_VLM_MAX_NEW_TOKENS");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}

inline int clamp_new_tokens(int requested, int capacity, int used, const char * engine, bool * truncated = nullptr) {
    if (env_max_new_tokens() > 0) requested = std::min(requested, env_max_new_tokens());
    const int room = std::max(0, capacity - used);
    const int n = std::max(0, std::min(requested, room));
    if (truncated) *truncated = n < requested;
    if (n < requested && engine)
        std::fprintf(stderr,
                     "%s: requested %d new tokens but only %d fit (context %d, %d used); "
                     "output may be truncated\n",
                     engine, requested, n, capacity, used);
    return n;
}

// Minimum periodic tail (tokens) before the guard stops; 0 = off.
inline int repetition_stop_tokens() {
    static const int n = [] {
        const char * v = std::getenv("CRISPEMBED_VLM_REPEAT_STOP");
        if (!v || !*v) return 200;
        const int x = std::atoi(v);
        if (x <= 0) return 0;
        return std::max(16, x);
    }();
    return n;
}

class repetition_guard {
public:
    static constexpr int kMaxPeriod = 32;
    static constexpr int kMinPeriods = 8;

    explicit repetition_guard(int min_tokens = repetition_stop_tokens()) : min_tokens_(min_tokens) {
        run_.assign(kMaxPeriod + 1, 0);
    }

    bool enabled() const { return min_tokens_ > 0; }

    // Feed the token just generated. Returns true once the tail repeats.
    bool push(int token) {
        hist_.push_back(token);
        if (!enabled()) return false;
        const int n = (int)hist_.size();
        for (int p = 1; p <= kMaxPeriod; ++p) {
            run_[p] = (n > p && hist_[n - 1] == hist_[n - 1 - p]) ? run_[p] + 1 : 0;
            const int tail = run_[p] + p; // tokens in the periodic tail
            if (tail >= min_tokens_ && tail >= kMinPeriods * p) {
                period_ = p;
                tail_ = tail;
                stopped_ = true;
                return true;
            }
        }
        return false;
    }

    bool stopped() const { return stopped_; }
    int period() const { return period_; }
    int tail() const { return tail_; }
    // Index in the pushed sequence where the loop starts after its first period.
    int loop_start() const { return stopped_ ? (int)hist_.size() - tail_ + period_ : (int)hist_.size(); }

private:
    int min_tokens_;
    std::vector<int> hist_;
    std::vector<int> run_;
    int period_ = 0, tail_ = 0;
    bool stopped_ = false;
};

// One-line warning when a guard fires; engines call it once.
inline void report_repetition_stop(const char * engine, const repetition_guard & g, int generated) {
    std::fprintf(stderr,
                 "%s: stopped after %d tokens: the last %d repeat a %d-token cycle "
                 "(CRISPEMBED_VLM_REPEAT_STOP=0 disables)\n",
                 engine, generated, g.tail(), g.period());
}

} // namespace core_decode
