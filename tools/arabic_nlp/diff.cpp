#include "nlp/context.h"
#include "crispembed_diff.h"
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace crisparabic;
int main(int argc, char ** argv) {
    bool upos = argc == 5 && std::string(argv[4]) == "--upos";
    if (!upos && argc != 3 && argc != 4) return 2;
    const std::string language = argc >= 4 ? argv[3] : "ar";
    Context model(argv[1], language);
    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) return 3;
    std::string line;
    int id = 0;
    std::cout.precision(10);
    while (std::getline(std::cin, line)) {
        Doc doc;
        if (upos) {
            std::istringstream input(line);
            std::string word;
            while (input >> word) {
                auto & t = doc.tokens.emplace_back();
                t.text = word;
                t.norm = normalize(word, language);
            }
            doc.sentences.push_back({ 0, doc.tokens.size() });
        } else
            doc = tokenize(line, language);
        if (doc.sentences.size() != 1) return 4;
        auto s = doc.sentences.front();
        auto r = model.predict(doc, s, 1);
        auto compare = [&](std::string key, const std::vector<float> & v) {
            auto a = ref.compare(std::to_string(id) + "." + key, v.data(), v.size(), int(v.size() / doc.tokens.size()));
            if (!a.found || a.n_elem != v.size()) throw std::runtime_error("reference dimension mismatch");
            std::cout << id << " " << key << " " << a.cos_min << " " << a.max_abs << " " << a.ref_norm << " "
                      << a.mine_norm << "\n";
        };
        if (upos) {
            if (r.pos_logits.empty()) return 6;
            compare("upos", r.pos_logits);
            ++id;
            continue;
        }
        compare("hidden", r.hidden);
        compare("arcs", r.arcs);
        auto split = [&](const char * key, int start, int width) {
            std::vector<float> out;
            for (size_t i = 0; i < doc.tokens.size(); ++i) {
                auto p = r.labels.begin() + i * 32 + start;
                out.insert(out.end(), p, p + width);
            }
            compare(key, out);
        };
        split("pos", 0, 16);
        split("relation", 16, 12);
        split("ner", 28, 4);
        model.decode(doc, s, r, true);
        std::cout << doc.json() << "\n";
        ++id;
    }
    return id ? 0 : 5;
}
