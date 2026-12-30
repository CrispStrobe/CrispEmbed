// Pretokenized by default. Span modes tokenize raw lines.
#include "nlp/context.h"
#include "nlp/arborescence.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace crisparabic;

int main(int argc, char ** argv) {
    bool logits = argc == 4 && std::string(argv[3]) == "--logits";
    const bool spans = argc == 4 && std::string(argv[3]) == "--spans";
    const bool sentence_logits = argc == 4 && std::string(argv[3]) == "--sentence-logits";
    const bool span_logits = sentence_logits || (argc == 4 && std::string(argv[3]) == "--span-logits");
    const bool components = argc == 4 && std::string(argv[3]) == "--component-spans";
    const bool audit = argc == 4 && std::string(argv[3]) == "--audit";
    if (!logits && !spans && !span_logits && !components && !audit && argc != 2 && argc != 3) return 2;
    const std::string language = argc >= 3 ? argv[2] : "ar";
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t number = 0;
    try {
        Context model(argv[1], language);
        std::string line;
        while (std::getline(std::cin, line)) {
            ++number;
            if (components) {
                Doc raw = tokenize(line, language);
                for (auto s : raw.sentences)
                    for (const auto & t : model.component_spans(raw, s))
                        std::cout << t.start << ':' << t.end << ':' << t.pos << ' ';
                std::cout << '\n';
                continue;
            }
            if (spans || span_logits) {
                Doc raw = tokenize(line, language);
                for (auto s : raw.sentences) {
                    if (sentence_logits && s.begin) std::cout << "| ";
                    auto scores = model.predict(raw, s, 1);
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
            auto scores = model.predict(doc, sentence, 1);
            if (logits) {
                if (scores.pos_logits.empty()) throw std::runtime_error("missing v3 logits");
                std::cout.precision(9);
                for (float x : scores.pos_logits) std::cout << x << ' ';
                std::cout << '\n';
                continue;
            }
            if (audit) model.decode(doc, sentence, scores, true, true);
            else model.decode(doc, sentence, scores, true);
            std::vector<size_t> heads;
            if (audit) {
                const auto rt = std::find_if(doc.tokens.begin(), doc.tokens.end(),
                                             [](const Token & t) { return t.dep == "root"; });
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
