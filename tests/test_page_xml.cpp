// Reading order for columns and the PAGE XML export, without a model.
#include "ocr_reading_order.h"
#include "page_xml.h"

#include <cstdio>
#include <string>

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

int main() {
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
    CHECK(xml.find("<Baseline") == xml.rfind("<Baseline")); // three pixels are too short for one
    CHECK(has("<Coords points=\"0,60 480,60 480,94 0,94\"/>"));
    CHECK(xml.find("<Unicode>e</Unicode>") < xml.find("<Unicode>g</Unicode>"));
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures != 0;
}
