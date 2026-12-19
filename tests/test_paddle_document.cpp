// SPDX-License-Identifier: Apache-2.0
#include "paddle_document.h"
#include "paddle_document_api.h"
#include "core/json_value.h"
#include "core/clean_exit.h"
#include "core/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace paddle_document;
using core_json_value::value;
constexpr int width = 16, height = 8;
std::vector<uint8_t> rgb(width * height * 3);
int checks = 0;
void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
    ++checks;
}
const value & field(const value & v, const char * key) {
    const auto * f = v.get(key);
    if (!f) throw std::runtime_error(std::string("missing field ") + key);
    return *f;
}

pp_doclayout_v4::page_output fixture(std::vector<int> labels) {
    pp_doclayout_v4::page_output p;
    const int n = int(labels.size());
    p.queries = n;
    p.logits.assign(n * 25, -100);
    p.relative_logits.assign(n * n, 0);
    p.successor_logits.assign(n * n, -10);
    for (int i = 0; i < n; ++i) {
        p.logits[i * 25 + labels[i]] = 5;
        p.pred_boxes.insert(p.pred_boxes.end(), { 0.5f, 0.5f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 1.f });
    }
    return p;
}

recognition done(std::string s) {
    return { CRISPEMBED_PADDLE_EOS, 2, std::move(s), { 42, 2 }, 0.87f };
}

void gate(const char * value) {
#ifdef _WIN32
    _putenv_s("CRISPEMBED_PADDLE_RECTIFY", value);
#else
    setenv("CRISPEMBED_PADDLE_RECTIFY", value, 1);
#endif
}

void rectification_tests() {
    options opts;
    opts.rectify = true;
    auto raw = fixture({ 22 });
    std::vector<crop> samples;
    auto capture = [&](const std::vector<crop> & crops, int) {
        samples = crops;
        return std::vector<recognition>(crops.size(), done("ok"));
    };
    auto parse_page = [&]() { return parse_layout(raw, capture, rgb.data(), width, height, opts); };
    gate("off");
    try {
        parse_page();
        check(false, "accepted disabled page rectification");
    } catch (const std::invalid_argument & e) {
        check(std::string(e.what()).find("CRISPEMBED_PADDLE_RECTIFY") != std::string::npos, "rectification gate");
    }
    gate("1");
    auto p = parse_page();
    check(p.complete() && !p.page_homography && !p.blocks.at(0).crop_matrix && samples.at(0).rgb == rgb,
          "plain page without warp prediction");

    raw.warp_params = { 93.f, 0.8f, -3.f, 0.125f, -0.125f };
    auto plain = core_json_value::parse(to_json(parse_page()));
    check(field(plain, "page_correction").s == "plain" && field(plain, "page_homography").kind == value::null_t &&
              field(field(plain, "blocks").a.at(0), "crop_matrix").kind == value::null_t && samples.at(0).rgb == rgb,
          "low confidence bypasses both quarter turn and fine warp");

    using warp = std::array<float, 5>;
    auto plan = [](const warp & w) { return plan_correction(width, height, w); };
    check(!plan({ 1.99f, 1, -1.99f, 0.13f, 0.03f }).homography && plan({ 2, 1, 0, 0, 0 }).homography &&
              plan({ 0, 1, -2, 0, 0 }).homography && plan({ 0, 1, 0, 0.15f, 0 }).homography &&
              plan({ 0, 1, 0, 0, 0.04f }).homography,
          "two-degree gates and aspect-dependent keystone");
    const auto extreme = plan({ 0, 1, 0, -1.5f, -1.5f });
    check(extreme.homography && std::abs((*extreme.homography)[6] * width + (*extreme.homography)[7] * height +
                                         (*extreme.homography)[8] - 0.15) < 1e-12,
          "minimum projective denominator");

    raw.warp_params = { 91.f, 0.95f, 0, 0, 0 };
    p = parse_page();
    auto turn = core_json_value::parse(to_json(p));
    const auto & rotated = samples.at(0);
    std::vector<uint8_t> expected;
    for (int x = 0; x < width; ++x)
        for (int y = height - 1; y >= 0; --y) {
            const auto offset = rgb.begin() + 3 * (y * width + x);
            expected.insert(expected.end(), offset, offset + 3);
        }
    check(rotated.width == height && rotated.height == width && rotated.rgb == expected,
          "quarter turn is an exact RGB permutation");
    check(field(turn, "page_correction").s == "quarter_turn" && p.clockwise_quarter_turns == 1 && !p.page_homography &&
              p.blocks.at(0).crop_matrix == matrix3{ 0, -1, 7, 1, 0, 0, 0, 0, 1 } &&
              p.blocks.at(0).crop_quad == std::array<float, 8>{ 0, 7, 0, 0, 15, 0, 15, 7 },
          "quarter turn and inverse crop corners");

    // Two different positions on one page. RGB digests, matrix entries and
    // corners from PaddleX 42321d9c436de6ed7f4df34ae84c472eba54da00, OpenCV 4.12.
    raw = fixture({ 22, 14, 22 });
    raw.warp_params = { 93.f, 0.95f, -3.f, 0.125f, -0.125f };
    const std::array<float, 8> left{ 1, 1, 9, 0, 11, 7, 0, 6 }, right{ 10, 1, 14, 2, 15, 7, 9, 6 };
    for (int i = 0; i < 8; ++i) {
        raw.pred_boxes[2 + i] = left[i] / (i % 2 ? height : width);
        raw.pred_boxes[22 + i] = right[i] / (i % 2 ? height : width);
    }
    p = parse_page();
    const auto json = core_json_value::parse(to_json(p));
    const auto & blocks = field(json, "blocks").a;
    check(p.complete() && field(json, "crop_method").s == "paddlex_page" &&
              field(json, "page_correction").s == "homography" && p.clockwise_quarter_turns == 0 &&
              std::abs(field(json, "page_homography").a.at(2).number() - 8.402234543988458) < 1e-12,
          "full homography includes the rotation and preserves matrix precision");
    check(samples.size() == 2 && samples.at(0).width == 7 && samples.at(0).height == 12 &&
              core_sha256::bytes(samples[0].rgb.data(), samples[0].rgb.size()) ==
                  "8644e7d9358e3ae9ad54dd305ed296a76a1c6a456557874fe3ad916bb8bd1004" &&
              samples.at(1).width == 6 && samples.at(1).height == 6 &&
              core_sha256::bytes(samples[1].rgb.data(), samples[1].rgb.size()) ==
                  "0550e97241db14b0b7ea44b6edab5a64060ea4568abdb35b34e43108eae541cd",
          "position-dependent equal-area crops match PaddleX including white borders and masks");
    check(p.blocks.at(0).layout.quad == left && p.blocks.at(2).layout.quad == right &&
              p.blocks.at(0).layout.box == std::array<float, 4>{ 0, 0, 11, 7 } && field(blocks.at(2), "rank").i == 2 &&
              !blocks.at(1).get("crop_matrix"),
          "rectification preserves original coordinates and layout-only blocks");
    check(std::abs(field(blocks.at(0), "crop_matrix").a.at(2).number() - 7.4386247813511455) < 1e-12 &&
              std::abs(field(blocks.at(2), "crop_matrix").a.at(5).number() + 8.725502217023143) < 1e-12 &&
              std::abs(field(blocks.at(0), "crop_quad").a.at(2).number() + 1.0051871284072182) < 1e-6,
          "per-block transforms and inverse-mapped crop outside input page");

    raw = fixture({ 22 });
    raw.pred_boxes[2] = 0.25f;
    raw.pred_boxes[6] = 0.75f;
    p = parse_page();
    check(p.complete() && samples.at(0).rgb.front() == 255 && samples.at(0).rgb.at(12) == rgb.at(12),
          "plain crop masks the quad exterior in white");
    std::fill(raw.pred_boxes.begin(), raw.pred_boxes.end(), 0.5f);
    raw.warp_params = { 5, 1, 0, 0, 0 };
    samples.clear();
    p = parse_page();
    check(samples.empty() && !p.complete() && !p.blocks.at(0).output && !p.blocks.at(0).crop_matrix,
          "degenerate rectified crop remains incomplete");
    opts.rectify = false;
    auto legacy = core_json_value::parse(to_json(parse_page()));
    check(field(legacy, "crop_method").s == "clipped_projective_quad" && !legacy.get("page_correction") &&
              !legacy.get("page_homography") && !field(legacy, "blocks").a.at(0).get("crop_matrix"),
          "gate alone leaves default parser schema unchanged");
}

void tests() {
    check(crispembed_paddle_document_abi() == 1, "C ABI version");
    check(!crispembed_paddle_document_init(nullptr, nullptr, 2, 4, 256, 0.5f, 0, 0), "null model");
    check(!crispembed_paddle_document_init("layout", "model", 2, 17, 256, 0.5f, 0, 0), "invalid slots");
    size_t size = 123;
    check(!crispembed_paddle_document_parse(nullptr, rgb.data(), rgb.size(), width, height, &size) && size == 0,
          "invalid context clears result size");
    check(!crispembed_paddle_document_parse(nullptr, nullptr, 0, 0, 0, nullptr), "null output");
    crispembed_paddle_document_free(nullptr);
    crispembed_paddle_document_json_free(nullptr);

    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t(i);
    auto raw = fixture({ 21, 14, 5, 6, 11, 3, 20, 15, 23 });
    // Move the document title before the table. Preserve image positions
    // without assigning a neighbor's text, even over multiple work windows.
    const std::vector<int> chain = { 3, 0, 1, 2, 4, 5, 6, 7, 8 };
    for (size_t i = 1; i < chain.size(); ++i) raw.successor_logits[chain[i - 1] * raw.queries + chain[i]] = 7;
    const std::string title = "Über \"α\"\nβ";
    const std::string table = "<ched>Head & Co<lcel><nl><rhed>1<fcel>2<nl>";
    const std::string formula = "E=mc^2";
    options opts;
    opts.slots = 1;
    opts.max_tokens = 128;
    int calls = 0;
    auto read = [&](const std::vector<crop> & crops, int limit) {
        ++calls;
        check(crops.size() <= 2 && limit == 128, "staging or token limit");
        std::vector<recognition> output;
        for (const auto & c : crops) {
            check(c.width == width && c.height == height && c.rgb == rgb, "pixel-exact projective identity");
            if (c.route == task::table)
                output.push_back(done(table));
            else if (c.route == task::formula)
                output.push_back(done(formula));
            else
                output.push_back(done(c.block_index == 0 ? title : std::to_string(c.block_index)));
        }
        return output;
    };
    auto p = parse_layout(raw, read, rgb.data(), width, height, opts);
    check(calls == 3 && p.complete() && p.blocks.size() == chain.size(), "complete page and three windows");
    const auto parsed = core_json_value::parse(to_json(p));
    check(field(parsed, "complete").b && field(parsed, "layout_only_blocks").i == 3, "page completion");
    const auto & b = field(parsed, "blocks").a;
    for (size_t i = 0; i < chain.size(); ++i)
        check(field(b.at(i), "query").i == chain[i] && field(b.at(i), "rank").i == int(i), "ordered query");
    check(field(b[0], "text").s == title && field(b[0], "label").s == "doc_title", "title and JSON escapes");
    check(field(b[0], "quad").a.at(2).number() == width && field(b[0], "crop_quad").a.at(2).number() == width - 1,
          "raw coordinates and sampled coordinates");
    check(field(b[1], "text").s == table && field(b[1], "prompt").s == "Table Recognition:", "raw OTSL");
    check(field(b[1], "table_html").s ==
              "<table><tr><td colspan=\"2\">Head &amp; Co</td></tr><tr><td>1</td><td>2</td></tr></table>",
          "escaped and validated table span");
    check(field(b[2], "status").s == "layout_only" && !b[2].get("text"), "image is retained without OCR");
    check(field(b[3], "prompt").s == "Formula Recognition:" && field(b[3], "text").s == formula &&
              field(b[7], "text").s == formula,
          "display and inline formulas");
    check(field(b[4], "prompt").s == "OCR:" && field(b[4], "text").s == "4", "equation number");
    check(field(b[8], "label").s == "vertical_text" && field(b[8], "terminal_token").i == 2 &&
              field(b[8], "token_ids").a.at(1).i == 2,
          "text direction and EOS evidence");

    opts.charts = opts.seals = true;
    p = parse_layout(fixture({ 3, 20 }), read, rgb.data(), width, height, opts);
    check(p.blocks[0].route == task::chart && p.blocks[1].route == task::seal, "opt-in chart and seal");
    auto rotated = fixture({ 22 });
    rotated.warp_params = { 90.f, 0.96f, 0.f, 0.f, 0.f };
    p = parse_layout(
        rotated,
        [&](const std::vector<crop> & crops, int) {
            const auto & c = crops.at(0);
            check(c.height == width && c.width == height && c.rgb[0] == rgb[(height - 1) * width * 3],
                  "clockwise page rotation in one projective sample");
            return std::vector<recognition>{ done("ok") };
        },
        rgb.data(), width, height);
    check(p.complete() && p.clockwise_quarter_turns == 1 && p.warp_params == rotated.warp_params, "warp provenance");
    (*rotated.warp_params)[1] = 0.4f;
    p = parse_layout(rotated, read, rgb.data(), width, height, opts);
    check(p.clockwise_quarter_turns == 0, "low-confidence turn ignored");

    auto bad = fixture({ 22, 21, 22, 22, 22, 22, 22, 22 });
    std::fill_n(bad.pred_boxes.begin(), 10, 0.5f);
    p = parse_layout(
        bad,
        [](const std::vector<crop> & crops, int) {
            check(crops.size() == 7, "degenerate crop omitted from recognition only");
            auto short_text = done("partial");
            short_text.status = CRISPEMBED_PADDLE_LIMIT;
            short_text.terminal_token = -1;
            short_text.token_ids.pop_back();
            auto cancelled = recognition{};
            cancelled.status = CRISPEMBED_PADDLE_CANCELLED;
            auto missing_eos = done("missing EOS");
            missing_eos.token_ids.pop_back();
            return std::vector<recognition>{ done("<lcel><nl>"),   short_text, cancelled,
                                             recognition{},        done("  "), missing_eos,
                                             done("later success") };
        },
        rgb.data(), width, height);
    auto fail = core_json_value::parse(to_json(p));
    check(!p.complete() && field(fail, "incomplete_blocks").i == 7 && field(fail, "truncated_blocks").i == 1,
          "failures and truncations count");
    const auto & f = field(fail, "blocks").a;
    check(field(f[0], "status").s == "invalid_crop" && !f[1].get("table_html"), "invalid quad and table");
    check(field(f[2], "text").s == "partial" && field(f[2], "status").s == "length" &&
              field(f[3], "status").s == "cancelled" && field(f[4], "status").s == "error",
          "termination statuses");
    check(!field(f[5], "complete").b && !field(f[6], "complete").b && field(f[7], "complete").b,
          "empty and missing EOS rejected, later successes retained");
    check(!parse_layout(fixture({}), {}, rgb.data(), width, height).complete(), "zero detections are explicit");
    try {
        parse_layout(
            fixture({ 22 }), [](const std::vector<crop> &, int) { return std::vector<recognition>{}; }, rgb.data(),
            width, height);
        check(false, "accepted dropped output");
    } catch (const std::runtime_error & e) {
        check(std::string(e.what()) == "recognition result count mismatch", "reject mismatched batch");
    }
}
} // namespace

static int crispembed_test_main() {
    try {
        tests();
        rectification_tests();
        std::cout << checks << " document checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
