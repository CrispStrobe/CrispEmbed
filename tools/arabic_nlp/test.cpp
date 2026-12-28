#include "nlp/context.h"
#include "crispembed.h"
#include "core/json_value.h"
#include <iostream>
#include <stdexcept>
#include <cmath>
using namespace crisparabic;
void check(bool b) {
    if (!b) throw std::runtime_error("contract failed");
}
int main(int argc, char ** argv) {
    check(tokenize("λόγος; τίς;", "grc").sentences.size() == 2);
    check(tokenize("בְּרֵאשִׁית־בָּרָא׃ אָמַר", "he").sentences.size() == 2);
    check(tokenize("مي‌كنم", "fa").tokens.at(0).norm == "می‌کنم");
    check(tokenize("Ārma virumque.", "la").tokens.size() == 3);
    check(normalize("A\u0304", "la") == "A");
    auto latin = tokenize("Jūlĭæ Vœ uirumque Itaque atque", "la");
    check(latin.tokens[0].norm == "Iuliae" && latin.tokens[1].norm == "Uoe");
    check(latin.tokens[2].segments == std::vector<std::string>({ "uirum", "que" }));
    check(latin.tokens[3].segments.empty() && latin.tokens[4].segments.empty());
    const auto joined = tokenize("قال وبهم", "ar").tokens.at(1);
    check(literal_split(joined, { "و", "ب", "هم" }));
    check(!literal_split(joined, { "و", "ب", "هما" }));
    check(!literal_split(joined, { "و", "ب" }));
    check(!literal_split(joined, { "و", "", "بهم" }));
    check(!literal_split(joined, { joined.text.substr(0, 1), joined.text.substr(1) }));
    check(!literal_split(tokenize("للبيت", "ar").tokens.at(0), { "ل", "البيت" }));
    char error[128] = {};
    auto init = [&](const char * lang) {
        return crispembed_nlp_init(lang, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, error, sizeof(error));
    };
    check(!init(nullptr) && error[0]);
    check(!init("unknown") && error[0]);
    for (auto lang : { "he", "ar", "fa", "la", "grc" }) {
        auto ctx = init(lang);
        check(ctx && !error[0]);
        const char * doc = crispembed_arabic_process(ctx, "λόγος; τίς;", error, sizeof(error));
        check(doc && !error[0]);
        check(std::string(doc) == tokenize("λόγος; τίς;", lang).json());
        check(!crispembed_arabic_process(ctx, nullptr, error, sizeof(error)) && error[0]);
        crispembed_arabic_free(ctx);
    }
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
