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
    const S what =
        R"([{"text":"ما","analyses":[{"diac":"مَا","pos":"noun_prop"},{"diac":"مَا","pos":"part_interrog"}]},{"text":"هو","analyses":[],"after":")";
    if (rank_json(what + R"(؟"}])") != R"([[1,"interrogative"],[-1,""]])") return 10;
    if (rank_json(what + R"(."}])") != R"([[-1,""],[-1,""]])") return 11;
    const S governed = R"([{"text":"أن","analyses":[{"diac":"أَنَّ","pos":"conj_sub"}]},
    {"text":"العلم","analyses":[{"pos":"noun","lex":"عِلْم","cas":"n","diac":"العِلْمُ"},{"pos":"noun","lex":"عِلْم","cas":"a","diac":"العِلْمَ"}]}])";
    if (rank_json(governed) != R"([[-1,""],[1,"accusative-subject"]])") return 12;
    const S provision = R"({"text":"لم","analyses":[{"diac":"لَمْ","pos":"part_neg"}]},
    {"text":"يرزق","analyses":[{"pos":"verb","root":"ر.ز.ق","lex":"رَزَق","mod":"j","vox":"a","diac":"يَرْزُقْ"},{"pos":"verb","root":"ر.ز.ق","lex":"رَزَق","mod":"j","vox":"p","diac":"يُرْزَقْ"}]},
    {"text":"العلم","analyses":[]}])";
    if (rank_json(R"([{"text":"من","analyses":[]},)" + provision).find(R"([1,"jussive"])") == S::npos) return 13;
    if (rank_json("[" + provision).find(R"([0,"jussive"])") == S::npos) return 14;
    const S each =
        R"([{"text":"وكل","analyses":[{"pos":"verb","lex":"وَكَل","diac":"وَكَلَ"},{"pos":"noun_quant","lex":"كُلّ","cas":"n","diac":"وَكُلُّ"}]},
    {"text":"فريق","analyses":[{"pos":"noun","lex":"فَرِيق","cas":"n","diac":"فَرِيقٌ"},{"pos":"noun","lex":"فَرِيق","cas":"g","diac":"فَرِيقٍ"}]})";
    if (rank_json(each + "]") != R"([[-1,""],[-1,""]])") return 15;
    if (rank_json(each + R"(,{"text":"يزعم","analyses":[{"pos":"verb","diac":"يَزْعُمُ"}]}])") !=
        R"([[1,"construct-head"],[1,"construct-complement"],[-1,""]])")
        return 16;
    const S garden =
        R"({"text":"الجنة","upos":"NOUN","analyses":[{"pos":"noun","lex":"جَنَّة","cas":"n","diac":"الجَنَّةُ"},{"pos":"noun","lex":"جِنَّة","cas":"g","diac":"الجِنَّةِ"},{"pos":"noun","lex":"جَنَّة","cas":"g","diac":"الجَنَّةِ"}]})";
    const S in = R"([{"text":"في","upos":"ADP","analyses":[{"pos":"prep","diac":"فِي"}]},)";
    if (rank_json(in + garden + "]") != R"([[-1,""],[2,"prepositional-case"]])") return 17;
    if (rank_json(R"([{"text":"في","analyses":[{"pos":"prep","diac":"فِي"}]},)" + garden + "]") !=
        R"([[-1,""],[-1,""]])")
        return 18;
    const S day =
        R"({"text":"يوم","upos":"NOUN","analyses":[{"pos":"noun","lex":"يَوْم","cas":"n","diac":"يَوْمٌ"},{"pos":"noun","lex":"يَوْم","cas":"g","diac":"يَوْمٍ"}]})";
    if (rank_json(in + day + "]") != R"([[-1,""],[1,"prepositional-case"]])") return 19;
    if (rank_json(in + day + "," + garden + "]") != R"([[-1,""],[-1,""],[-1,""]])") return 20;
    const S qad =
        R"([{"text":"قد","upos":"AUX","analyses":[{"pos":"noun","diac":"قَدٌّ"},{"pos":"part_verb","diac":"قَدْ"}]},)";
    if (rank_json(qad + garden + "]") != R"([[-1,""],[-1,""]])") return 21;
    if (rank_json(qad + R"({"text":"قام","upos":"VERB","analyses":[]}])") != R"([[1,"verbal-particle"],[-1,""]])")
        return 22;
    const S joined =
        R"([{"text":"فلم","upos":"CCONJ","analyses":[{"pos":"noun","diac":"فَلَمٌّ"},{"pos":"part_neg","diac":"فَلَمْ"}]},
    {"text":"يحصل","upos":"VERB","analyses":[{"lex":"حَصَل","pos":"verb","mod":"i","diac":"يَحْصُلُ"},{"lex":"حَصَل","pos":"verb","mod":"j","diac":"يَحْصُلْ"}]}])";
    if (rank_json(joined) != R"([[1,"mood-governor"],[1,"jussive"]])") return 23;
    const S vocative =
        R"([{"text":"يا","upos":"X","analyses":[{"pos":"noun_prop","diac":"ياً"},{"pos":"part_voc","diac":"يَا"}]},
        {"text":"أهل","upos":"NOUN","analyses":[{"pos":"noun","diac":"أَهْلٌ"},{"pos":"noun","diac":"أَهْلَ"}]},)";
    if (rank_json(vocative + garden + "]") != R"([[1,"vocative"],[1,"vocative-construct"],[2,"vocative-complement"]])")
        return 24;
    if (rank_json(vocative + day + "]") != R"([[-1,""],[-1,""],[-1,""]])") return 25;
    const S emphatic =
        R"([{"text":"إن","upos":"PART","analyses":[{"pos":"verb","diac":"إِنَّ"},{"pos":"verb_pseudo","diac":"إِنَّ"}]},)";
    if (rank_json(emphatic + garden + "]") != R"([[-1,""],[-1,""]])") return 26;
    if (rank_json(
            emphatic +
            R"({"text":"الجنة","upos":"NOUN","analyses":[{"pos":"noun","lex":"جَنَّة","cas":"n","diac":"الجَنَّةُ"},{"pos":"noun","lex":"جَنَّة","cas":"a","diac":"الجَنَّةَ"}]}])") !=
        R"([[1,"emphatic-particle"],[1,"accusative-subject"]])")
        return 27;
    const S before =
        R"([{"text":"قبل","upos":"ADP","analyses":[{"pos":"noun","diac":"قِبَلٌ"},{"pos":"noun","cas":"a","diac":"قَبْلَ"}]},)";
    if (rank_json(before + garden + "]").find(R"([1,"adverbial"])") == S::npos) return 28;
    if (rank_json(before + R"({"text":"أن","upos":"SCONJ","analyses":[]},{"text":"يخرج","upos":"VERB","analyses":[]}])")
            .find(R"([1,"adverbial"])") == S::npos)
        return 29;
    if (rank_json(
            R"([{"text":"بها","upos":"PRON","analyses":[{"pos":"verb","diac":"بَهَا"},{"pos":"prep","diac":"بِهَا"}]}])") !=
        R"([[1,"attached-preposition"]])")
        return 30;
    const S head =
        R"({"text":"باب","upos":"NOUN","analyses":[{"pos":"noun","lex":"بَاب","cas":"n","diac":"بَابٌ","prc0":"0","enc0":"0","stt":"i"},{"pos":"noun","lex":"بَاب","cas":"g","diac":"بَابِ","stt":"c"}]},)";
    const S house =
        R"({"text":"البيت","upos":"NOUN","analyses":[{"pos":"noun","lex":"بَيْت","cas":"n","diac":"البَيْتُ","prc0":"Al_det","enc0":"0","stt":"d"},{"pos":"noun","lex":"بَيْت","cas":"g","diac":"البَيْتِ","stt":"d"}]})";
    if (rank_json(in + head + house + "]") !=
        R"([[-1,""],[1,"prepositional-construct"],[1,"prepositional-construct"]])")
        return 31;
    if (rank_json(in + head + head + house + "]") !=
        R"([[-1,""],[1,"prepositional-construct"],[1,"prepositional-construct"],[1,"prepositional-construct"]])")
        return 32;
    if (rank_json(in + head + garden + "]") != R"([[-1,""],[-1,""],[-1,""]])") return 33;
    const S revelation = R"([{"text":"قد","analyses":[]},
    {"text":"أوحي","selected":0,"analyses":[{"pos":"adj","prc3":">a_ques","prc2":"wa_conj","diac":"أَوَحَيَّ"},
    {"pos":"verb","lex":"أَوْحَى","diac":"أُوْحِيَ","root":"و.ح.ي","asp":"p","vox":"p"}]},
    {"text":"إليك","analyses":[{"pos":"prep","diac":"إِلَيْكَ"}])";
    if (rank_json(revelation + "}]").find(R"([1,"passive-revelation"])") == S::npos) return 34;
    if (rank_json(revelation + R"(,"after":"؟"}])").find("passive-revelation") != S::npos) return 35;
    const S residence = R"([{"text":"الذي","analyses":[{"pos":"pron_rel","diac":"الَّذِي"}]},
    {"text":"مسكنه","analyses":[{"pos":"verb","diac":"مَسِّكَنْهُ","asp":"c","enc0":"3ms_dobj"},
    {"pos":"noun","lex":"مَسْكَن","diac":"مَسْكَنُهُ","root":"س.ك.ن","stt":"c","cas":"n","enc0":"3ms_poss"}]},
    {"text":"البيت","analyses":[{"pos":"noun","diac":"البَيْتُ","stt":"d","cas":")";
    if (rank_json(residence + R"(n"}]}])").find(R"([1,"relative-residence"])") == S::npos) return 36;
    if (rank_json(residence + R"(g"}]}])").find("relative-residence") != S::npos) return 37;
    const S contrast = R"([{"text":"إما","analyses":[]},{"text":"منعمة","analyses":[
    {"pos":"noun","diac":"مُنْعِمَةٌ","lex":"مُنْعِم"},
    {"pos":"adj","diac":"مُنَعَّمَةٌ","lex":"مُنَعَّم","root":"ن.ع.م","gen":"f","num":"s","stt":"i","cas":"n","enc0":"0"}]},
    {"text":"وإما","analyses":[]},{"text":"معذبة","analyses":[
    {"pos":"adj","diac":"مُعَذَّبَةٌ","lex":"مُعَذَّب","gen":"f","num":"s","stt":"i","cas":")";
    if (rank_json(contrast + R"(n"}]}])").find(R"([1,"opposed-participles"])") == S::npos) return 38;
    if (rank_json(contrast + R"(a"}]}])").find("opposed-participles") != S::npos) return 39;
    auto supplied = contrast;
    supplied.replace(supplied.find("منعمة"), S("منعمة").size(), "مُنْعِمة");
    if (rank_json(supplied + R"(n"}]}])").find("opposed-participles") != S::npos) return 40;
    auto command = revelation;
    const auto at = command.find(R"({"pos":"adj")");
    command.replace(at, command.find("}", at) - at + 1, R"({"pos":"verb","asp":"c","lex":"أَوْحَى","diac":"أَوْحِي"})");
    if (rank_json(command + "}]").find("passive-revelation") == S::npos) return 41;
    auto ambiguous = command;
    ambiguous.insert(ambiguous.find(R"({"pos":"prep")"), R"({"pos":"interj","diac":"إِلَيْكَ"},)");
    if (rank_json(ambiguous + "}]").find("passive-revelation") == S::npos) return 44;
    auto no_prep = command;
    no_prep.replace(no_prep.find("prep"), 4, "interj");
    if (rank_json(no_prep + "}]").find("passive-revelation") != S::npos) return 45;
    auto first_person = command;
    first_person.replace(first_person.find(R"("asp":"c")"), 9, R"("asp":"i")");
    if (rank_json(first_person + "}]").find("passive-revelation") != S::npos) return 42;
    command.replace(command.find("قد"), S("قد").size(), "أنت");
    if (rank_json(command + "}]").find("passive-revelation") != S::npos) return 43;
    return 0;
}
