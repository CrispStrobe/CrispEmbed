// Reading order for columns and the PAGE XML export, without a model.
#include "core/clean_exit.h"
#include "eynollah_seg_json.h"
#include "ocr_reading_order.h"
#include "page_xml.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <locale>
#include <string>

struct comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

static int failures = 0;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x);                                                    \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static void add(ocr_orchestrator::result & page, float x, float y, float w, float h, const char * text) {
    ocr_pipeline::ocr_result r;
    r.box = { x, y, w, h, 0.9f };
    r.text = text;
    r.confidence = r.rec_confidence = 0.9876f;
    page.regions.push_back(r);
}

static std::string read(const ocr_orchestrator::result & page) {
    std::string out;
    for (int i : ocr_reading_order::columns(page.regions)) out += page.regions[(size_t)i].text;
    return out;
}

static int crispembed_test_main() {
    CHECK(ocr_reading_order::columns(std::vector<ocr_pipeline::ocr_result>()).empty());

    // Header and page number, two columns, a heading across both, two columns.
    ocr_orchestrator::result page;
    add(page, 300, 10, 400, 30, "a");
    add(page, 900, 10, 60, 30, "f");
    for (int k = 0; k < 4; ++k) {
        const char left[] = { (char)('b' + k), 0 }, right[] = { (char)('g' + k), 0 };
        add(page, 0, 60.0f + 40 * k, 480, 34, left);
        add(page, 520, 58.0f + 40 * k, 480, 34, right);
        const char low_left[] = { (char)('l' + k), 0 }, low_right[] = { (char)('p' + k), 0 };
        add(page, 0, 300.0f + 40 * k, 480, 34, low_left);
        add(page, 520, 302.0f + 40 * k, 480, 34, low_right);
    }
    add(page, 200, 240, 600, 40, "k");
    CHECK(read(page) == "abcdefghijklmnopqrs");

    // A large initial comes before the first of the lines beside it.
    ocr_orchestrator::result initial;
    add(initial, 100, 0, 900, 40, "b");
    add(initial, 100, 50, 900, 40, "c");
    add(initial, 0, 5, 90, 100, "a");
    add(initial, 0, 110, 1000, 40, "d");
    CHECK(read(initial) == "abcd");

    page.reading_order = ocr_reading_order::columns(page.regions);
    page.input_width = 1000;
    page.input_height = 500;
    CHECK(page_xml::render(page, "x.png").empty()); // coordinates not known to fit the image
    page.coordinates_valid_for_input = true;
    page.regions[0].text = "a<&\"";
    page.regions[0].polygon = { 0, 10, 700, 10, 700, 40, 400, 40, 400, 15, 300, 15, 300, 40, 0, 40 };
    page.regions[0].baseline = { 0, 20, 700, 20 };
    page.regions[1].polygon = { 900, 10, 903, 10, 903, 40, 900, 40 };
    page.regions[1].baseline = { 900, 30, 903, 30 };
    const std::string xml = page_xml::render(page, "scan & page.png");
    const auto has = [&](const char * s) { return xml.find(s) != std::string::npos; };
    CHECK(has("imageFilename=\"scan &amp; page.png\" imageWidth=\"1000\" imageHeight=\"500\""));
    CHECK(has("<Coords points=\"0,10 700,10 700,40 400,40 400,15 300,15 300,40 0,40\"/>\n        <Baseline "
              "points=\"1,20 300,20 301,15 400,15 401,20 700,20\"/>\n"));
    CHECK(has("<TextEquiv conf=\"0.988\"><Unicode>a&lt;&amp;&quot;</Unicode></TextEquiv>"));
    {
        // A hook in the outline is no way through, and a round end is left out.
        ocr_orchestrator::result hook;
        hook.input_width = hook.input_height = 200;
        hook.coordinates_valid_for_input = true;
        add(hook, 0, 0, 120, 40, "hook");
        hook.reading_order = { 0 };
        hook.regions[0].polygon = { 0,  0,  100, 0,  120, 30, 100, 40, 60, 40, 60,
                                    38, 70, 38,  70, 25,  50, 25,  50, 40, 0,  40 };
        hook.regions[0].baseline = { 0, 36, 120, 36 };
        const std::string page = page_xml::render(hook, "hook.png");
        const size_t at = page.find("<Baseline points=\"");
        CHECK(at != std::string::npos);
        const std::string points = page.substr(at + 18, page.find('"', at + 18) - at - 18);
        CHECK(points.substr(0, 5) == "1,36 ");
        CHECK(std::atoi(points.substr(points.rfind(' ') + 1).c_str()) >= 105);
    }
    {
        // Two columns of two lines, then a line far below the second column.
        const std::vector<ocr_reading_order::extent> b = {
            { 0, 0, 100, 10 }, { 0, 12, 100, 22 }, { 120, 0, 220, 10 }, { 120, 12, 220, 22 }, { 120, 90, 220, 100 }
        };
        const auto regions = ocr_reading_order::line_regions({ 0, 1, 2, 3, 4 }, b);
        CHECK(regions.size() == 3 && regions[0].lines == std::vector<int>({ 0, 1 }) && regions[1].lines.size() == 2);
        // Coordinates survive the JSON exactly, also where the desktop writes 0,5.
        const float outline[] = { 0.5f, 466.963f, 9.25f, 467.0f, 9.25f, 480.0f };
        const eynollah_seg_line line = { outline, 3, 0.5f, 466.963f, 9.25f, 480.0f, 0.75f };
        std::setlocale(LC_ALL, "de_DE.UTF-8");
        std::locale::global(std::locale(std::locale::classic(), new comma));
        const std::string json = eynollah_seg_json(&line, { { { 0.5f, 466.963f, 9.25f, 480.0f }, { 0 } } }, 10, 500);
        std::locale::global(std::locale::classic());
        std::setlocale(LC_ALL, "C");
        CHECK(json.find("\"boundary\":[[0.5,466.963") != std::string::npos);
        CHECK(json.find("\"score\":0.75,") != std::string::npos);
        CHECK(std::strtof(json.c_str() + json.find("[[0.5,", json.find("boundary")) + 6, nullptr) == 466.963f);
        CHECK(regions[1].box == (ocr_reading_order::extent{ 120, 0, 220, 22 }));
    }
    CHECK(xml.find("<Baseline") == xml.rfind("<Baseline")); // three pixels are too short for one
    CHECK(has("<Coords points=\"0,60 480,60 480,94 0,94\"/>"));
    CHECK(xml.find("<Unicode>e</Unicode>") < xml.find("<Unicode>g</Unicode>"));
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures != 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
