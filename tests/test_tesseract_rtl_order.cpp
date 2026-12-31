#include "tesseract_rtl_order.h"
#include "core/clean_exit.h"

using tesseract_rtl::script;
using tesseract_rtl::to_logical;

static int test_main() {
    std::string hebrew = "123 רפסמ";
    std::vector<float> scores = { 1, 2, 3, 4, 5, 6, 7, 8 };
    if (!to_logical(script::hebrew, hebrew, scores) || hebrew != "מספר 123" ||
        scores != std::vector<float>({ 8, 7, 6, 5, 4, 1, 2, 3 }))
        return 1;
    for (const std::string number : { "0123", "۰۱۲۳", "٠١٢٣" }) {
        std::string text = number + " هرامش";
        std::vector<float> empty;
        if (!to_logical(script::persian, text, empty) || text != "شماره " + number || !empty.empty()) return 2;
    }
    for (const char * raw :
         { "",       " ",   "123",  "123 456 םש", "1۲ רפסמ",  "a םש",    "םש  12", "םש ",  "123םש",    "םֵש",
           "?12 םש", "םש(", "םש\n", "םש\u200f",   "םש\u200c", "<class>", "مالس",   "\xd7", "\xd7\x41", "\xc0\xa0" }) {
        std::string text = raw;
        std::vector<float> empty;
        if (to_logical(script::hebrew, text, empty) || text != raw || !empty.empty()) return 3;
    }
    std::string text = "םלוע םולש";
    const auto old = scores;
    if (to_logical(script::hebrew, text, scores) || scores != old || text != "םלוע םולש") return 4;
    scores.clear();
    if (to_logical(script::unknown, text, scores) || text != "םלוע םולש") return 5;
    if (!to_logical(script::hebrew, text, scores) || text != "שלום עולם") return 6;
    if (tesseract_rtl::source_script("heb") != script::unknown) return 7;
    struct example {
        script lang;
        const char * visual;
        const char * logical;
    };
    const example cases[] = {
        { script::persian, "ایند مالس", "سلام دنیا" }, { script::persian, "۱۲۳ هرامش", "شماره ۱۲۳" },
        { script::persian, "نارهت رهش", "شهر تهران" }, { script::persian, "2026 لاس", "سال 2026" },
        { script::hebrew, "ביבא לת", "תל אביב" },      { script::hebrew, "םש 123 רפסמ", "מספר 123 שם" },
        { script::hebrew, "םש 012", "012 שם" },
    };
    for (const auto & item : cases) {
        text = item.visual;
        if (!to_logical(item.lang, text, scores) || text != item.logical) return 8;
    }
    for (const char * visual : { "םש, ABC", R"(םלוע \םולש)", ".2026 תנש" }) {
        text = visual;
        if (to_logical(script::hebrew, text, scores) || text != visual) return 9;
    }
    for (const std::string number : { "12.50", "10:25", "12/03", "۱۲.۵۰", "١٢/٠٣" }) {
        text = number + " םש";
        scores = { 1, 2, 3, 4, 5, 6, 7, 8 };
        if (!to_logical(script::hebrew, text, scores) || text != "שם " + number ||
            scores != std::vector<float>({ 8, 7, 6, 1, 2, 3, 4, 5 }))
            return 10;
    }
    for (const char * visual : { "12. םש", ".12 םש", "1..2 םש", "1/2:3 םש", "םש 12:", "1.۲ םש", "12.30", "1:2 3 םש",
                                 "םש 12.30םש", "1. 2 םש" }) {
        text = visual;
        scores.assign(text.size(), 0.5f);
        const auto before = scores;
        if (to_logical(script::hebrew, text, scores) || text != visual || scores != before) return 11;
        scores.clear();
        if (to_logical(script::hebrew, text, scores) || text != visual) return 12;
    }
    text = ".םש  ,בא?";
    scores = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    if (!to_logical(script::hebrew, text, scores) || text != "?אב,  שם." ||
        scores != std::vector<float>({ 9, 8, 7, 6, 5, 4, 3, 2, 1 }))
        return 13;
    for (const char * raw : { "םש  1", "1 םש.", "םש, 2", "??", " םש", "םש  ", "םש, ۱", "א?A" }) {
        text = raw;
        scores.clear();
        if (to_logical(script::hebrew, text, scores) || text != raw) return 14;
    }
    text = ".مالس";
    if (to_logical(script::persian, text, scores) || text != ".مالس") return 15;
    text = "!םש :בא; גד";
    if (!to_logical(script::hebrew, text, scores) || text != "דג ;אב: שם!") return 16;
    for (const char * raw : { "םש: 12", "1 םש!", "םש; ۱", "םש 12:34!", ":12 םש", "םש (בא)" }) {
        text = raw;
        if (to_logical(script::hebrew, text, scores) || text != raw) return 17;
    }
    return 0;
}

int main() {
    core_util::clean_exit(test_main());
}
