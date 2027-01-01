#include "crispembed_diff.h"
#include "salamanca_canine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
struct Options {
    std::string reference;
    int threads = 2;
    float final_cosine = 0.99f;
    float max_logit_error = 2e-4f;
};

Options parse(int argc, char ** argv) {
    Options result;
    for (int i = 3; i < argc; ++i) {
        std::string option = argv[i];
        if (++i == argc) throw std::runtime_error("Missing option value");
        const std::string value = argv[i];
        if (option == "--reference")
            result.reference = value;
        else if (option == "--threads")
            result.threads = std::stoi(value);
        else if (option == "--final-cosine")
            result.final_cosine = std::stof(value);
        else if (option == "--max-logit-error")
            result.max_logit_error = std::stof(value);
        else
            throw std::runtime_error("Unknown option " + option);
    }
    if (result.threads < 1 || !(result.final_cosine > 0 && result.final_cosine <= 1) ||
        !(std::isfinite(result.max_logit_error) && result.max_logit_error > 0)) {
        throw std::runtime_error("Invalid thread or numeric gate");
    }
    return result;
}

int run(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <pairs.tsv> [--threads N] [--reference ref.gguf] "
                     "[--final-cosine X] [--max-logit-error X]\n",
                     argv[0]);
        return 2;
    }
    const Options options = parse(argc, argv);
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("Unable to read input pairs");
    std::unique_ptr<salamanca_canine::model, decltype(&salamanca_canine::free)> model(
        salamanca_canine::load(argv[1], options.threads), salamanca_canine::free);
    if (!model) return 3;
    const bool compare = !options.reference.empty();
    crispembed_diff::Ref reference;
    if (compare && !reference.load(options.reference)) throw std::runtime_error("Unable to read source reference");
    const auto source_ids = reference.get_f32("input_ids");
    const auto source_mask = reference.get_f32("attention_mask");
    const auto source_joins = reference.get_f32("joins");
    const auto source_logits = reference.get_f32("logits");
    salamanca_canine::activations trace;
    size_t pairs = 0;
    size_t mismatches = 0;
    size_t sign_mismatches = 0;
    std::string line;
    const auto start = std::chrono::steady_clock::now();
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? std::string::npos : line.find('\t', first + 1);
        if (first == 0 || second == std::string::npos || line.find('\t', second + 1) != std::string::npos) {
            throw std::runtime_error("Expected TSV rows with id, left, and right");
        }
        const auto id = line.substr(0, first);
        salamanca_canine::ids tokens;
        salamanca_canine::ids attention;
        if (!salamanca_canine::encode(line.substr(first + 1, second - first - 1), line.substr(second + 1), tokens,
                                      attention)) {
            throw std::runtime_error("Invalid tokenizer input " + id);
        }
        if (compare) {
            const auto offset = pairs * salamanca_canine::sequence;
            if (source_ids.second < offset + tokens.size() || source_mask.second < offset + attention.size() ||
                source_joins.second <= pairs || source_logits.second <= pairs) {
                throw std::runtime_error("Missing source inputs " + id);
            }
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (tokens[i] != source_ids.first[offset + i] || attention[i] != source_mask.first[offset + i]) {
                    throw std::runtime_error("Source token or mask mismatch " + id);
                }
            }
        }
        float logit;
        if (!salamanca_canine::infer(model.get(), tokens, attention, logit, compare ? &trace : nullptr)) return 4;
        const double probability = salamanca_canine::probability(logit);
        const bool join = probability >= salamanca_canine::threshold;
        if (compare && std::signbit(logit) != std::signbit(source_logits.first[pairs])) ++sign_mismatches;
        if (compare && join != (source_joins.first[pairs] == 1)) {
            ++mismatches;
            std::fprintf(stderr, "CANINE decision mismatch %s, threshold margins native=%.9g source=%.9g\n", id.c_str(),
                         probability - salamanca_canine::threshold,
                         salamanca_canine::probability(source_logits.first[pairs]) - salamanca_canine::threshold);
        }
        std::printf("%s\t%.9g\t%.9g\t%d\n", id.c_str(), double(logit), probability, int(join));
        ++pairs;
    }
    if (pairs == 0) throw std::runtime_error("No input pairs");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "CANINE pairs=%zu threads=%d seconds=%.5f pairs_per_second=%.4f\n", pairs, options.threads,
                 seconds, pairs / seconds);
    if (!compare) return 0;
    if (source_joins.second != pairs || source_logits.second != pairs ||
        source_ids.second != pairs * salamanca_canine::sequence ||
        source_mask.second != pairs * salamanca_canine::sequence || trace.size() != 18) {
        throw std::runtime_error("Incomplete source comparison");
    }
    float minimum_stage = 1.0f;
    for (const auto & [stage, values] : trace) {
        const int row = stage == "logits" ? int(values.size()) : 768;
        const auto metrics = reference.compare(stage, values.data(), values.size(), row);
        if (!metrics.found || !std::isfinite(metrics.cos_min) || !std::isfinite(metrics.max_abs)) {
            throw std::runtime_error("Missing or non-finite parity stage " + stage);
        }
        if (stage != "logits") minimum_stage = std::min(minimum_stage, metrics.cos_min);
        std::fprintf(stderr, "CANINE %s cos_min=%.9g cos_global=%.9g max_abs=%.9g rms=%.9g norms=%.9g/%.9g\n",
                     stage.c_str(), double(metrics.cos_min), double(metrics.cos_global), double(metrics.max_abs),
                     double(metrics.rms), double(metrics.mine_norm), double(metrics.ref_norm));
    }
    const auto & logits = trace.at("logits");
    const auto final = reference.compare("logits", logits.data(), logits.size(), int(logits.size()));
    const bool passed =
        final.cos_global > options.final_cosine && final.max_abs <= options.max_logit_error && mismatches == 0;
    std::fprintf(stderr,
                 "CANINE parity stages=%zu minimum_stage_cosine=%.9g final_cosine=%.9g "
                 "maximum_logit_error=%.9g sign_mismatches=%zu decision_mismatches=%zu %s\n",
                 trace.size(), double(minimum_stage), double(final.cos_global), double(final.max_abs), sign_mismatches,
                 mismatches, passed ? "PASS" : "FAIL");
    return passed ? 0 : 5;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CANINE: %s\n", error.what());
        return 1;
    }
}
