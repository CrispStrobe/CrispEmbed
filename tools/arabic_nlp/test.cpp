#include "nlp/context.h"
#include "core/json_value.h"
#include <iostream>
#include <stdexcept>
#include <cmath>
using namespace crisparabic;
void check(bool b) {
    if (!b) throw std::runtime_error("contract failed");
}
int main(int argc, char ** argv) {
    Arabic lite;
    Doc d = lite.process("  «أَيْنَ أحمد؟»\nفي القـاهرة ١٢٫٥٠. ");
    check(d.sentences.size() == 2 && d.tokens.size() == 9);
    check(d.tokens[1].norm == "اين" && d.tokens[6].norm == "القاهرة" && d.tokens[7].norm == "12٫50");
    for (auto & t : d) check(t.text == d.text.substr(t.start, t.end - t.start));
    check(core_json_value::parse(d.json()).get("text")->s == d.text);
    check(lite.process("  ").tokens.empty());
    bool rejected = false;
    try {
        lite.process("\xff");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected);
    d.embedding = { 1, 2 };
    check(std::abs(similarity(d, d) - 1) < 1e-6);
    if (argc == 3) {
        Context net(argv[1]);
        auto input = tokenize(argv[2]);
        auto s = input.sentences.at(0);
        auto r = net.predict(input, s, 1);
        std::cout.precision(9);
        for (auto * list : { &r.hidden, &r.labels, &r.arcs }) {
            for (float f : *list) std::cout << f << " ";
            std::cout << "\n";
        }
    }
}
