// Pretokenized by default. Span modes tokenize raw lines.
#include "nlp/context.h"
#include "nlp/arborescence.h"
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>

using namespace crisparabic;

void print_trace(const std::vector<PosTrace> & trace) {
    for (const auto & row : trace) {
        std::cout << row.surface.start << ':' << row.surface.end << ':' << row.surface.pos << ':' << row.literal << ':'
                  << row.representative << ':' << row.forms.size() << ' ';
        for (size_t k = 0; k < row.forms.size(); ++k)
            std::cout << std::quoted(row.forms[k]) << ' ' << row.tags[k] << ' ';
    }
}

void print_trace(const Context & model, const Doc & doc, Sentence s, bool compatible_only) {
    print_trace(model.component_trace(doc, s, compatible_only));
}

void print_paired(const PairedPosContext & pair, const Doc & doc, const std::vector<Sentence> & sentences) {
    std::vector<PairedPosTrace> traces;
    size_t passes = 0;
    for (auto sentence : sentences) {
        traces.push_back(pair.trace(doc, sentence));
        passes += traces.back().passes;
    }
    std::cout << sentences.size() << ':' << passes << '\t';
    for (const auto & row : traces) print_trace(row.primary);
    std::cout << '\t';
    for (const auto & row : traces) print_trace(row.alternate);
    std::cout << '\n';
}

void print_name_evidence(const Scores & scores, const Doc & doc, Sentence s) {
    const size_t count = s.end - s.begin;
    const size_t width = scores.pos_logits.size() / count;
    if (!width || scores.pos_logits.size() != count * width || scores.pos_tags.size() != count ||
        scores.labels.size() != count * 32)
        throw std::runtime_error("missing or unaligned v3 name evidence");
    std::cout.precision(9);
    for (size_t j = 0; j < count; ++j) {
        const auto & token = doc.tokens[s.begin + j];
        const auto * entity = scores.labels.data() + j * 32 + 28;
        std::cout << token.start << ':' << token.end << ':' << scores.pos_tags[j];
        for (size_t col = 1; col <= 3; ++col) std::cout << ':' << entity[col] - entity[0];
        std::cout << ':';
        for (size_t col = 0; col < width; ++col) {
            if (col) std::cout << ',';
            std::cout << scores.pos_logits[j * width + col];
        }
        std::cout << ' ';
    }
}

int main(int argc, char ** argv) {
    bool logits = argc == 4 && std::string(argv[3]) == "--logits";
    const bool spans = argc == 4 && std::string(argv[3]) == "--spans";
    const bool sentence_logits = argc == 4 && std::string(argv[3]) == "--sentence-logits";
    const bool span_logits = sentence_logits || (argc == 4 && std::string(argv[3]) == "--span-logits");
    const bool components = argc == 4 && std::string(argv[3]) == "--component-spans";
    const bool compatible_raw = argc == 4 && std::string(argv[3]) == "--compatible-component-trace";
    const bool compatible_supplied = argc == 4 && std::string(argv[3]) == "--compatible-supplied-component-trace";
    const bool trace = compatible_raw || (argc == 4 && std::string(argv[3]) == "--component-trace");
    const bool supplied_trace =
        compatible_supplied || (argc == 4 && std::string(argv[3]) == "--supplied-component-trace");
    const bool activations = argc == 4 && std::string(argv[3]) == "--pos-activations";
    const bool audit = argc == 4 && std::string(argv[3]) == "--audit";
    const bool names = argc == 4 && std::string(argv[3]) == "--name-evidence";
    const bool span_names = argc == 4 && std::string(argv[3]) == "--span-name-evidence";
    const bool paired_args = argc == 5 || (argc == 6 && std::string(argv[5]) == "--force-two-passes");
    const bool paired_raw = paired_args && std::string(argv[3]) == "--paired-component-trace";
    const bool paired_supplied = paired_args && std::string(argv[3]) == "--paired-supplied-component-trace";
    if (!logits && !spans && !span_logits && !components && !trace && !supplied_trace && !audit && !names &&
        !span_names && !activations && !paired_raw && !paired_supplied && argc != 2 && argc != 3)
        return 2;
    const std::string language = argc >= 3 ? argv[2] : "ar";
    if ((paired_raw || paired_supplied || compatible_raw || compatible_supplied) && language != "ar") return 2;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t number = 0;
    try {
        Context model(argv[1], language);
        std::optional<PairedPosContext> pair;
        if (paired_raw || paired_supplied) pair.emplace(model, Context(argv[4], language), argc == 5);
        std::string line;
        while (std::getline(std::cin, line)) {
            ++number;
            if (paired_raw) {
                auto raw = tokenize(line, language);
                print_paired(*pair, raw, raw.sentences);
                continue;
            }
            if (components || trace) {
                Doc raw = tokenize(line, language);
                for (auto s : raw.sentences) {
                    if (trace)
                        print_trace(model, raw, s, compatible_raw);
                    else
                        for (const auto & t : model.component_spans(raw, s))
                            std::cout << t.start << ':' << t.end << ':' << t.pos << ' ';
                }
                std::cout << '\n';
                continue;
            }
            if (spans || span_logits || span_names) {
                Doc raw = tokenize(line, language);
                for (auto s : raw.sentences) {
                    if (sentence_logits && s.begin) std::cout << "| ";
                    auto scores = model.predict(raw, s, 1);
                    if (span_names) {
                        print_name_evidence(scores, raw, s);
                        continue;
                    }
                    model.decode(raw, s, scores, false);
                    const size_t width = scores.pos_logits.size() / (s.end - s.begin);
                    if (span_logits && (!width || width * (s.end - s.begin) != scores.pos_logits.size()))
                        throw std::runtime_error("missing or unaligned v3 logits");
                    if (span_logits) std::cout.precision(9);
                    for (size_t i = s.begin; i < s.end; ++i) {
                        const auto & t = raw.tokens[i];
                        std::cout << t.start << ':' << t.end << ':' << t.pos;
                        if (span_logits) {
                            std::cout << ':';
                            for (size_t col = 0; col < width; ++col) {
                                if (col) std::cout << ',';
                                std::cout << scores.pos_logits[(i - s.begin) * width + col];
                            }
                        }
                        std::cout << ' ';
                    }
                }
                std::cout << '\n';
                continue;
            }
            Doc doc;
            doc.text = line;
            std::istringstream input(line);
            std::string word;
            size_t offset = 0;
            while (input >> word) {
                if (doc.tokens.size() == 512) throw std::length_error("sentence exceeds 512 tokens");
                auto & t = doc.tokens.emplace_back();
                t.text = word;
                t.norm = normalize(word, language);
                t.start = line.find(word, offset);
                t.end = offset = t.start + word.size();
            }
            Sentence sentence{ 0, doc.tokens.size() };
            if (paired_supplied) {
                print_paired(*pair, doc, { sentence });
                continue;
            }
            if (supplied_trace) {
                print_trace(model, doc, sentence, compatible_supplied);
                std::cout << '\n';
                continue;
            }
            if (activations) {
                const auto readout = model.pos_activations(doc, sentence);
                std::cout.precision(9);
                for (auto index : readout.representatives) std::cout << index << ' ';
                std::cout << "| ";
                for (float value : readout.hidden) std::cout << value << ' ';
                std::cout << "| ";
                for (float value : readout.logits) std::cout << value << ' ';
                std::cout << '\n';
                continue;
            }
            auto scores = model.predict(doc, sentence, 1);
            if (names) {
                print_name_evidence(scores, doc, sentence);
                std::cout << '\n';
                continue;
            }
            if (logits) {
                if (scores.pos_logits.empty()) throw std::runtime_error("missing v3 logits");
                std::cout.precision(9);
                for (float x : scores.pos_logits) std::cout << x << ' ';
                std::cout << '\n';
                continue;
            }
            if (audit)
                model.decode(doc, sentence, scores, true, true);
            else
                model.decode(doc, sentence, scores, true);
            std::vector<size_t> heads;
            if (audit) {
                const auto rt =
                    std::find_if(doc.tokens.begin(), doc.tokens.end(), [](const Token & t) { return t.dep == "root"; });
                heads = maximum_tree(scores.arcs, doc.tokens.size(), rt - doc.tokens.begin());
                std::cout.precision(9);
            }
            auto it = doc.entities.begin();
            for (const auto & t : doc.tokens) {
                if (t.start) std::cout << ' ';
                std::cout << t.pos << '/' << t.dep << '/';
                if (it != doc.entities.end() && it->start == t.start) {
                    std::cout << it->label;
                    ++it;
                } else {
                    std::cout << 'O';
                }
                std::cout << '/' << t.head;
                if (audit) {
                    const size_t i = &t - doc.tokens.data();
                    const auto * y = scores.labels.data() + i * 32 + 28;
                    const auto * entity = std::max_element(y + 1, y + 4);
                    std::cout << '/' << heads[i] << '/' << (entity - y) << '/' << (*entity - y[0]);
                }
            }
            std::cout << '\n';
        }
        return std::cin.bad() || !std::cout ? 1 : 0;
    } catch (const std::exception & e) {
        std::cerr << "eval-crisp-ar line " << number << ": " << e.what() << '\n';
        return 1;
    }
}
