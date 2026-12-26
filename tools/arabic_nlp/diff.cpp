#include "nlp/context.h"
#include "crispembed_diff.h"
#include <iostream>
#include <stdexcept>
using namespace crisparabic;
int main(int argc, char ** argv) {
    if (argc != 3 && argc != 4) return 2;
    const std::string language = argc == 4 ? argv[3] : "ar";
    Context model(argv[1], language);
    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) return 3;
    std::string line;
    int id = 0;
    std::cout.precision(10);
    while (std::getline(std::cin, line)) {
        Doc doc = tokenize(line, language);
        if (doc.sentences.size() != 1) return 4;
        auto s = doc.sentences.front();
        auto r = model.predict(doc, s, 1);
        auto compare = [&](std::string key, const std::vector<float> & v) {
            auto a = ref.compare(std::to_string(id) + "." + key, v.data(), v.size(), int(v.size() / doc.tokens.size()));
            if (!a.found || a.n_elem != v.size()) throw std::runtime_error("reference dimension mismatch");
            std::cout << id << " " << key << " " << a.cos_min << " " << a.max_abs << " " << a.ref_norm << " "
                      << a.mine_norm << "\n";
        };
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
