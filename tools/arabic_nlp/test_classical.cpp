#include "nlp/classical_json.h"
#include "crispembed.h"
#include <iostream>

int main() {
    using namespace crisparabic::classical;
    const S place =
        R"([{"text":"جهة","analyses":[]},{"text":"القبلة","analyses":[{"pos":"noun_prop","lex":"قبلة","diac":"القبلَةِ","cas":"g"},{"pos":"noun","lex":"قُبْلَة","diac":"القُبْلَةِ","cas":"g"},{"pos":"noun","lex":"قِبْلَة","diac":"القِبْلَةِ","cas":"g"}]}])";
    const S expected = R"([[-1,""],[2,"prayer-direction"]])";
    char error[128] = {};
    auto result = crispembed_nlp_rank_classical(place.c_str(), error, sizeof(error));
    if (!result || result != expected) {
        std::cerr << error;
        return 1;
    }
    crispembed_nlp_rank_free(result);
    if (crispembed_nlp_rank_classical("{}", error, sizeof(error)) || !error[0]) return 2;
    auto marked = place;
    marked.replace(marked.find("القبلة"), S("القبلة").size(), "القُبلة");
    if (rank_json(marked) != R"([[-1,""],[-1,""]])") return 3;
    const S nested = R"([{"text":"عن","analyses":[{"pos":"prep","diac":"عَنْ"}]},
 {"text":"عقيدة","analyses":[{"pos":"noun","lex":"عَقِيدَة","cas":"g","diac":"عَقِيدَةٍ"},{"pos":"noun","lex":"عَقِيدَة","cas":"g","diac":"عَقِيدَةِ"}]},
 {"text":"كل","analyses":[{"pos":"noun_quant","lex":"كُلّ","cas":"g","diac":"كُلِّ"}]},
 {"text":"فرقة","analyses":[{"pos":"noun","lex":"فِرْقَة","cas":"n","diac":"فِرْقَةٌ"},{"pos":"noun","lex":"فِرْقَة","cas":"g","diac":"فِرْقَةٍ"}]}])";
    if (rank_json(nested) !=
        R"([[0,"governing-preposition"],[1,"nested-construct"],[0,"construct-head"],[1,"construct-complement"]])")
        return 4;
    try {
        rank_json(R"([{"text":"x","analyses":[],"selected":0}])");
        return 5;
    } catch (const std::invalid_argument &) {
    }
    const S mood = R"([{"text":"لم","analyses":[{"diac":"لَمْ","pos":"part_neg"}]},
    {"text":"يحصل","analyses":[{"lex":"حَصَل","pos":"verb","mod":"i","diac":"يَحْصُلُ"},{"lex":"حَصَل","pos":"verb","mod":"j","diac":"يَحْصُلْ"}]}])";
    if (rank_json(mood) != R"([[0,"mood-governor"],[1,"jussive"]])") return 6;
    const S question =
        R"([{"text":"من","analyses":[{"diac":"مَنْ","lex":"مَنْ","pos":"pron_rel"}]},{"text":"قال","analyses":[{"diac":"قَالَ","pos":"verb"}]}])";
    if (rank_json(question) != R"([[-1,""],[-1,""]])") return 7;
    const S demonstrative = R"([{"text":"في","analyses":[{"pos":"prep","diac":"فِي"}]},
    {"text":"هذه","analyses":[{"pos":"pron_dem","cas":"u","diac":"هَٰذِهِ","num":"s","gen":"f"}]},
    {"text":"العلوم","analyses":[{"pos":"noun","cas":"n","lex":"عِلْم","diac":"العُلُومُ","num":"p"},{"pos":"noun","cas":"g","lex":"عِلْم","diac":"العُلُومِ","num":"p"}]}])";
    if (rank_json(demonstrative) !=
        R"([[0,"demonstrative-preposition"],[0,"demonstrative"],[1,"demonstrative-agreement"]])")
        return 8;
    const S adverb = R"([{"text":"بعد","analyses":[{"pos":"noun","cas":"a","diac":"بَعْدَ"}]},
    {"text":"الفجر","analyses":[{"pos":"noun","cas":"n","lex":"فَجْر","diac":"الفَجْرُ"},{"pos":"noun","cas":"g","lex":"فَجْر","diac":"الفَجْرِ"}]}])";
    if (rank_json(adverb) != R"([[0,"adverbial"],[1,"adverbial-complement"]])") return 9;
    return 0;
}
