// pplx_decider.h — Perplexity PPLX Decider (protocol v4, "joint-chunked-readout-v1")
// served from a llama.cpp-style qwen35 GGUF, for the System One API.
//
// The decider is a Qwen3.5-4B backbone (Gated DeltaNet linear-attention layers
// plus NONCAUSAL full-attention layers) whose language-model head is read at
// the <|fim_suffix|> marker over the answer-code tokens (A..Z, AA..). Each
// question runs as its own sequence ("separate" mode): context + question.
//
// Gated by CRISPEMBED_PPLX_DECIDER (core_env::on). With the gate off, nothing
// here is reachable and System One keeps serving Josev-2B only.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace pplx_decider {

// The CRISPEMBED_PPLX_DECIDER gate.
bool enabled();

// True when `path` is a GGUF whose metadata declares the PPLX Decider runtime
// this module implements (qwen35 + pplx-decider + joint-chunked-readout-v1 +
// separate mode + noncausal attention). Reads metadata only.
bool is_model(const char * path);

struct sequence {
    std::string key;         // question ID
    std::vector<int> tokens; // context + separator + question + marker
};

class context {
public:
    static std::unique_ptr<context> load(const char * path, int threads, std::string & error);
    ~context();

    // Decisions-API request JSON -> response JSON ({"answers":...,"usage":...}).
    bool decide(const std::string & request, std::string & response, std::string & error);

    // Prompt planning only (validation + tokenization), for tests.
    bool plan(const std::string & request, std::vector<sequence> & out, std::string & error) const;

    // Raw readout logits (valid options only, before temperature) per sequence.
    bool logits(const std::vector<int> & tokens, int n_options, std::vector<float> & out, std::string & error);

    const std::vector<std::string> & codes() const;
    const char * profile() const;

    struct impl;

private:
    context();
    std::unique_ptr<impl> p_;
};

} // namespace pplx_decider
