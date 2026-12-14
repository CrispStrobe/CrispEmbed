// check_reference — A/B the PPLX Decider runtime against a reference file.
//
//   CRISPEMBED_PPLX_DECIDER=1 test-pplx-decider MODEL.gguf reference.json [threads] [--tokens-only]
//
// reference.json is a list of {"request", "response", "tokens": {question: [ids]}},
// as published with community PPLX Decider GGUFs (validation/reference.json,
// written by the official pplx_decider package in FP32). Token IDs must match
// exactly; probabilities are reported against the reference (quantized weights
// are not expected to reproduce them bit for bit), and the run fails only when
// the mean of the per-question maximum absolute probability error exceeds
// CRISPEMBED_PPLX_DECIDER_CHECK_TOL (default 0.02).
#include "core/clean_exit.h"
#include "core/env_value.h"
#include "core/json_value.h"
#include "pplx_decider.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

using json = core_json_value::value;

namespace {
std::string dump(const json & v) {
    std::ostringstream o;
    switch (v.kind) {
    case json::null_t:
        return "null";
    case json::bool_t:
        return v.b ? "true" : "false";
    case json::int_t:
        return std::to_string(v.i);
    case json::float_t: {
        char buf[40];
        snprintf(buf, sizeof buf, "%.17g", v.f);
        return buf;
    }
    case json::string_t: {
        std::string s = "\"";
        for (unsigned char c : v.s) {
            if (c == '"' || c == '\\') {
                s += '\\';
                s += (char)c;
            } else if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof buf, "\\u%04x", c);
                s += buf;
            } else
                s += (char)c;
        }
        return s + "\"";
    }
    case json::array_t: {
        std::string s = "[";
        for (size_t i = 0; i < v.a.size(); ++i) s += (i ? "," : "") + dump(v.a[i]);
        return s + "]";
    }
    case json::object_t: {
        std::string s = "{";
        for (size_t i = 0; i < v.o.size(); ++i)
            s += (i ? "," : "") + dump(json{ json::string_t, false, 0, 0, v.o[i].first }) + ":" + dump(v.o[i].second);
        return s + "}";
    }
    }
    return "null";
}

std::map<std::string, double> probabilities(const json & answer) {
    std::map<std::string, double> out;
    const json * type = answer.get("type");
    if (type && type->s == "noul") {
        const double p = answer.get("noul")->number();
        out["false"] = 1 - p;
        out["true"] = p;
        return out;
    }
    for (const auto & kv : answer.get("probabilities")->o) out[kv.first] = kv.second.number();
    return out;
}

std::string top(const std::map<std::string, double> & p) {
    return std::max_element(p.begin(), p.end(), [](const auto & a, const auto & b) { return a.second < b.second; })
        ->first;
}
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf reference.json [threads] [--tokens-only]\n", argv[0]);
        return 2;
    }
    bool tokens_only = false;
    int threads = 0;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--tokens-only")
            tokens_only = true;
        else
            threads = std::atoi(argv[i]);
    }
    std::ifstream in(argv[2]);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const json reference = core_json_value::parse(buffer.str());
    std::string error;
    auto ctx = pplx_decider::context::load(argv[1], threads, error);
    if (!ctx) {
        std::fprintf(stderr, "load failed: %s\n", error.c_str());
        return 1;
    }
    double tol = 0.02;
    if (const char * t = core_env::value("CRISPEMBED_PPLX_DECIDER_CHECK_TOL")) tol = std::atof(t);
    int token_ok = 0, token_total = 0, questions = 0, same_top = 0, usage_ok = 0;
    double sum_err = 0, max_err = 0;
    for (size_t i = 0; i < reference.a.size(); ++i) {
        const json & item = reference.a[i];
        const std::string request = dump(*item.get("request"));
        std::vector<pplx_decider::sequence> seqs;
        if (!ctx->plan(request, seqs, error)) {
            std::fprintf(stderr, "case %zu: plan failed: %s\n", i, error.c_str());
            return 1;
        }
        for (const auto & s : seqs) {
            ++token_total;
            const json * expected = item.get("tokens")->get(s.key);
            bool same = expected && expected->a.size() == s.tokens.size();
            for (size_t k = 0; same && k < s.tokens.size(); ++k) same = expected->a[k].i == s.tokens[k];
            token_ok += same;
            if (!same) std::printf("case %zu question %s: token IDs differ\n", i, s.key.c_str());
        }
        if (tokens_only) continue;
        std::string response;
        if (!ctx->decide(request, response, error)) {
            std::fprintf(stderr, "case %zu: decide failed: %s\n", i, error.c_str());
            return 1;
        }
        const json got = core_json_value::parse(response);
        const json & want = *item.get("response");
        usage_ok += dump(*got.get("usage")) == dump(*want.get("usage"));
        for (const auto & kv : want.get("answers")->o) {
            const auto pw = probabilities(kv.second);
            const auto pg = probabilities(*got.get("answers")->get(kv.first));
            double err = 0;
            for (const auto & p : pw) err = std::max(err, std::fabs(p.second - pg.at(p.first)));
            ++questions;
            same_top += top(pw) == top(pg);
            sum_err += err;
            max_err = std::max(max_err, err);
            std::printf("case %zu %-12s reference %-10s got %-10s max |dp| %.4f\n", i, kv.first.c_str(),
                        top(pw).c_str(), top(pg).c_str(), err);
        }
    }
    std::printf("token IDs: %d/%d sequences identical\n", token_ok, token_total);
    if (!tokens_only) {
        std::printf("top answer agreement: %d/%d; usage identical: %d/%zu\n", same_top, questions, usage_ok,
                    reference.a.size());
        std::printf("max |dp| per question: mean %.4f, max %.4f (tolerance on mean %.4f)\n", sum_err / questions,
                    max_err, tol);
    }
    const bool ok = token_ok == token_total &&
                    (tokens_only || (usage_ok == (int)reference.a.size() && sum_err / std::max(1, questions) <= tol));
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
