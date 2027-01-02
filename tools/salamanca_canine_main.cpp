#include "crispembed_diff.h"
#include "salamanca_canine.h"

#include <algorithm>
#include <array>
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
    int batch_size = 1;
    bool compact = false;
    float final_cosine = 0.99f;
    float max_logit_error = 2e-4f;
};

Options parse(int argc, char ** argv) {
    Options result;
    for (int i = 3; i < argc; ++i) {
        std::string option = argv[i];
        if (option == "--compact-padding") {
            result.compact = true;
            continue;
        }
        if (++i == argc) throw std::runtime_error("Missing option value");
        const std::string value = argv[i];
        if (option == "--reference")
            result.reference = value;
        else if (option == "--threads")
            result.threads = std::stoi(value);
        else if (option == "--batch-size")
            result.batch_size = std::stoi(value);
        else if (option == "--final-cosine")
            result.final_cosine = std::stof(value);
        else if (option == "--max-logit-error")
            result.max_logit_error = std::stof(value);
        else
            throw std::runtime_error("Unknown option " + option);
    }
    if (result.threads < 1 || result.batch_size < 1 || result.batch_size > salamanca_canine::max_batch ||
        !(result.final_cosine > 0 && result.final_cosine <= 1) ||
        !(std::isfinite(result.max_logit_error) && result.max_logit_error > 0)) {
        throw std::runtime_error("Invalid thread or numeric gate");
    }
    return result;
}

int run(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <pairs.tsv> [--threads N] [--batch-size N] [--compact-padding] "
                     "[--reference ref.gguf] [--final-cosine X] [--max-logit-error X]\n",
                     argv[0]);
        return 2;
    }
    const Options options = parse(argc, argv);
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("Unable to read input pairs");
    std::unique_ptr<salamanca_canine::model, decltype(&salamanca_canine::free)> model(
        salamanca_canine::load(argv[1], options.threads, options.compact), salamanca_canine::free);
    if (!model) return 3;
    const bool compare = !options.reference.empty();
    crispembed_diff::Ref reference;
    if (compare && !reference.load(options.reference)) throw std::runtime_error("Unable to read source reference");
    if (compare && reference.meta("salamanca_canine.trace") != (options.compact ? "dependency-prefix-v1" : "")) {
        throw std::runtime_error("Reference trace layout does not match the requested padding");
    }
    const auto source_ids = reference.get_f32("input_ids");
    const auto source_mask = reference.get_f32("attention_mask");
    const auto source_joins = reference.get_f32("joins");
    const auto source_logits = reference.get_f32("logits");
    salamanca_canine::activations trace;
    size_t pairs = 0;
    size_t mismatches = 0;
    size_t sign_mismatches = 0;
    std::array<salamanca_canine::frame, salamanca_canine::max_batch> frames;
    std::array<std::string, salamanca_canine::max_batch> labels;
    size_t pending = 0;
    auto score_batch = [&]() {
        std::array<float, salamanca_canine::max_batch> logits;
        if (!salamanca_canine::infer_batch(model.get(), frames.data(), pending, logits.data(),
                                           compare ? &trace : nullptr))
            return false;
        for (size_t i = 0; i < pending; ++i, ++pairs) {
            const float logit = logits[i];
            const double probability = salamanca_canine::probability(logit);
            const bool join = probability >= salamanca_canine::threshold;
            if (compare && std::signbit(logit) != std::signbit(source_logits.first[pairs])) ++sign_mismatches;
            if (compare && join != (source_joins.first[pairs] == 1)) {
                ++mismatches;
                std::fprintf(stderr, "CANINE decision mismatch %s, threshold margins native=%.9g source=%.9g\n",
                             labels[i].c_str(), probability - salamanca_canine::threshold,
                             salamanca_canine::probability(source_logits.first[pairs]) - salamanca_canine::threshold);
            }
            std::printf("%s\t%.9g\t%.9g\t%d\n", labels[i].c_str(), double(logit), probability, int(join));
        }
        pending = 0;
        return true;
    };
    std::string line;
    const auto start = std::chrono::steady_clock::now();
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? std::string::npos : line.find('\t', first + 1);
        if (first == 0 || second == std::string::npos || line.find('\t', second + 1) != std::string::npos) {
            throw std::runtime_error("Expected TSV rows with id, left, and right");
        }
        labels[pending] = line.substr(0, first);
        auto & pair = frames[pending];
        if (!salamanca_canine::encode(line.substr(first + 1, second - first - 1), line.substr(second + 1), pair.tokens,
                                      pair.attention)) {
            throw std::runtime_error("Invalid tokenizer input " + labels[pending]);
        }
        if (compare) {
            const size_t index = pairs + pending;
            const size_t offset = index * salamanca_canine::sequence;
            if (source_ids.second < offset + pair.tokens.size() ||
                source_mask.second < offset + pair.attention.size() || source_joins.second <= index ||
                source_logits.second <= index) {
                throw std::runtime_error("Missing source inputs " + labels[pending]);
            }
            for (size_t i = 0; i < pair.tokens.size(); ++i) {
                if (pair.tokens[i] != source_ids.first[offset + i] ||
                    pair.attention[i] != source_mask.first[offset + i]) {
                    throw std::runtime_error("Source token or mask mismatch " + labels[pending]);
                }
            }
        }
        ++pending;
        if (pending == size_t(options.batch_size) && !score_batch()) return 4;
    }
    if (pending && !score_batch()) return 4;
    if (pairs == 0) throw std::runtime_error("No input pairs");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "CANINE pairs=%zu threads=%d seconds=%.5f pairs_per_second=%.4f batch_size=%d padding=%s\n",
                 pairs, options.threads, seconds, pairs / seconds, options.batch_size,
                 options.compact ? "compact" : "full");
    if (!compare) return 0;
    if (source_joins.second != pairs || source_logits.second != pairs ||
        source_ids.second != pairs * salamanca_canine::sequence ||
        source_mask.second != pairs * salamanca_canine::sequence || trace.size() != 18) {
        throw std::runtime_error("Incomplete source comparison");
    }
    float minimum_stage = 1.0f;
    for (const auto & [stage, values] : trace) {
        if (reference.get_f32(stage).second != values.size()) {
            throw std::runtime_error("Reference tensor size differs for " + stage);
        }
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
