// test_generation_bounds.cpp — hermetic guard for core/generation_bounds.h.
// No weights, no GGUF, no network.
//
// A LightOnOCR request for 4096 new tokens looped on one token of a Fraktur
// page and overran the 2048-token KV cache, so ggml aborted the process. These
// cases pin the two shared defences: a request larger than the context is
// clamped (and reported), and a degenerate loop stops while ordinary text,
// including short legitimate repetition, is never cut.
#include "core/clean_exit.h"
#include "core/generation_bounds.h"

#include <cstdio>
#include <vector>

static int g_checks = 0, g_failures = 0;

static void expect(bool ok, const char * what) {
    g_checks++;
    if (!ok) {
        g_failures++;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

// Feeds tokens until the guard stops; returns how many were accepted.
static int run_guard(core_decode::repetition_guard & g, const std::vector<int> & toks) {
    for (size_t i = 0; i < toks.size(); ++i)
        if (g.push(toks[i])) return (int)i + 1;
    return -1;
}

static int run(int, char **) {
    using core_decode::clamp_new_tokens;
    bool truncated = false;

    // More new tokens than the context allows: 600 prompt positions in a
    // 2048-position context leave room for 1448.
    expect(clamp_new_tokens(4096, 2048, 600, "test", &truncated) == 1448, "clamp to context");
    expect(truncated, "clamp reports truncation");
    expect(clamp_new_tokens(512, 2048, 600, "test", &truncated) == 512, "request that fits is unchanged");
    expect(!truncated, "no truncation when it fits");
    expect(clamp_new_tokens(100, 600, 600, "test", &truncated) == 0, "full context leaves no room");
    expect(truncated, "full context reports truncation");
    expect(clamp_new_tokens(100, 500, 600, nullptr, &truncated) == 0, "prompt beyond context never goes negative");

    // A single token repeated: stops once the run reaches 200 tokens.
    {
        core_decode::repetition_guard g(200);
        std::vector<int> toks = { 5, 9, 12 };
        toks.insert(toks.end(), 4000, 77);
        const int n = run_guard(g, toks);
        expect(n == 3 + 200, "single-token loop stops at 200 repeated tokens");
        expect(g.period() == 1 && g.stopped(), "single-token loop has period 1");
    }
    // A 3-token cycle ("ab c ab c ..."): stops after 200 periodic tokens.
    {
        core_decode::repetition_guard g(200);
        std::vector<int> toks = { 1, 2 };
        for (int i = 0; i < 1000; ++i) toks.insert(toks.end(), { 40, 41, 42 });
        const int n = run_guard(g, toks);
        expect(n > 0 && n <= 2 + 200 + 3, "3-token cycle stops near 200 tokens");
        expect(g.period() == 3, "3-token cycle has period 3");
    }
    // Ordinary text with short legitimate repetition never stops: a dot leader
    // of 40 dots, then a table of 12 identical 10-token rows separated by a
    // row number (the rows differ), then 3000 distinct tokens.
    {
        core_decode::repetition_guard g(200);
        std::vector<int> toks(40, 13);
        for (int row = 0; row < 12; ++row) {
            toks.push_back(1000 + row);
            for (int c = 0; c < 10; ++c) toks.push_back(c % 2 ? 124 : 220);
        }
        for (int i = 0; i < 3000; ++i) toks.push_back(2000 + i);
        expect(run_guard(g, toks) == -1, "text with short repetition is not cut");
    }
    // A long cycle (period 40 > 32) is outside the guard's scope.
    {
        core_decode::repetition_guard g(200);
        std::vector<int> toks;
        for (int r = 0; r < 20; ++r)
            for (int i = 0; i < 40; ++i) toks.push_back(300 + i);
        expect(run_guard(g, toks) == -1, "period above 32 is not handled");
    }
    // Disabled guard never stops.
    {
        core_decode::repetition_guard g(0);
        expect(!g.enabled() && run_guard(g, std::vector<int>(5000, 7)) == -1, "disabled guard never stops");
    }

    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
