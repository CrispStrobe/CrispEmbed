// Decode pretokenized sentences without tokenizer POS overrides or morphology.
#include "nlp/context.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace crisparabic;

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) return 2;
    const std::string language = argc == 3 ? argv[2] : "ar";
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t number = 0;
    try {
        Context model(argv[1], language);
        std::string line;
        while (std::getline(std::cin, line)) {
            ++number;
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
            model.decode(doc, sentence, model.predict(doc, sentence, 1), true);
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
            }
            std::cout << '\n';
        }
        return std::cin.bad() || !std::cout ? 1 : 0;
    } catch (const std::exception & e) {
        std::cerr << "eval-crisp-ar line " << number << ": " << e.what() << '\n';
        return 1;
    }
}
