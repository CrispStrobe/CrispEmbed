// PageCleave port against the upstream Python package.
//
//   test-pagecleave tests/fixtures/pagecleave/reference.json [MODEL ...]
//
// The reference (tools/dump_pagecleave_reference.py) holds upstream's prepared
// page squares, 401 features per join and start probabilities. Features must be
// bit-identical, probabilities within 1e-12 (libm's exp). Without MODEL the
// probability check is skipped; loader and grouping checks need no download.
#include "core/clean_exit.h"
#include "core/json_value.h"
#include "core/sha256.h"
#include "pagecleave.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using core_json_value::value;
int failures = 0;
void check(bool ok, const std::string & what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
bool throws(const std::function<void()> & f) {
    try {
        f();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

std::vector<uint8_t> decode64(const std::string & s) {
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : s) {
        const int v = c >= 'A' && c <= 'Z'   ? c - 'A'
                      : c >= 'a' && c <= 'z' ? c - 'a' + 26
                      : c >= '0' && c <= '9' ? c - '0' + 52
                      : c == '+'             ? 62
                      : c == '/'             ? 63
                                             : -1;
        if (v < 0) break;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) out.push_back(uint8_t(acc >> (bits -= 8)));
    }
    return out;
}

// synthetic_page() of the dumper.
std::vector<uint8_t> synthetic_page(uint32_t seed, int width, int height, int paper) {
    uint64_t state = seed;
    const auto step = [&](int n) {
        state = (state * 1103515245u + 12345u) & 0x7FFFFFFFu;
        return int((state >> 8) % uint64_t(n));
    };
    std::vector<int> grey(size_t(width) * size_t(height), paper);
    int y = 10 + step(40);
    while (y + 10 < height && paper) {
        if (step(5)) {
            const int left = 10 + step(30), right = width - 10 - step(width / 2), tall = 3 + step(6), ink = step(90);
            for (int x = left; x < right; ++x)
                if ((x * 7 + y * 3) % 11 > 3)
                    for (int r = 0; r < tall; ++r) grey[size_t(y + r) * size_t(width) + size_t(x)] = ink;
        }
        y += 8 + step(14);
    }
    std::vector<uint8_t> rgb;
    for (int v : grey)
        for (int d : { 0, 5, 20 }) rgb.push_back(uint8_t(std::max(v - d, 0)));
    return rgb;
}

struct stats {
    size_t pages = 0, joins = 0, wrong_columns = 0;
    double max_probability = 0;
};
void run_case(const value & c, const std::vector<pagecleave::model> & models, stats & total) {
    const std::string name = c.get("name")->s;
    std::vector<std::string> texts;
    for (const value & t : c.get("texts")->a) texts.push_back(t.s);
    std::vector<uint8_t> squares;
    if (const value * raw = c.get("squares")) squares = decode64(raw->s);
    if (const value * pages = c.get("pages")) {
        squares.resize(texts.size() * pagecleave::square_bytes);
        for (size_t i = 0; i < pages->a.size(); ++i) {
            const value & p = pages->a[i];
            const int w = int(p.get("width")->i), h = int(p.get("height")->i);
            const auto rgb = synthetic_page(uint32_t(p.get("seed")->i), w, h, int(p.get("paper")->i));
            uint8_t * out = squares.data() + i * pagecleave::square_bytes;
            check(pagecleave::prepare(rgb.data(), w, h, 3, out), name + ": prepare");
            check(core_sha256::bytes(out, pagecleave::square_bytes) == p.get("sha256")->s,
                  name + ": prepared square of page " + std::to_string(i + 1));
        }
    }
    const uint8_t * images = squares.empty() ? nullptr : squares.data();
    const std::vector<float> got = pagecleave::features(texts, images);
    const std::vector<uint8_t> want_bytes = decode64(c.get("features")->s);
    std::vector<float> want(want_bytes.size() / sizeof(float));
    std::memcpy(want.data(), want_bytes.data(), want.size() * sizeof(float));
    check(got.size() == want.size(), name + ": feature count");
    if (got.size() != want.size()) return;
    int shown = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const bool same = std::isnan(want[i]) ? std::isnan(got[i]) : got[i] == want[i];
        if (same) continue;
        ++total.wrong_columns;
        if (shown++ < 5)
            std::fprintf(stderr, "%s: join %zu column %zu: %.9g, upstream %.9g\n", name.c_str(),
                         i / pagecleave::n_features, i % pagecleave::n_features, double(got[i]), double(want[i]));
    }
    check(shown == 0, name + ": features");
    total.pages += texts.size();
    total.joins += texts.size() - 1;
    for (const pagecleave::model & m : models) {
        const std::vector<double> p = pagecleave::start_probabilities(m, texts, images);
        const std::vector<value> & q = c.get("probabilities")->a;
        check(p.size() == q.size(), name + ": probability count");
        for (size_t i = 0; i < std::min(p.size(), q.size()); ++i) {
            const double d = std::fabs(p[i] - q[i].number());
            total.max_probability = std::max(total.max_probability, d);
            check(d <= 1e-12, name + ": probability of page " + std::to_string(i + 1));
            check((p[i] >= m.cut) == (q[i].number() >= m.cut), name + ": decision on page " + std::to_string(i + 1));
        }
    }
}

void model_free_checks() {
    // One split on ctx_log_pages (379), one leaf-only tree, NaN routing on 277.
    const std::string good =
        "{\"format\":\"pagecleave-trees-2\",\"n_features\":401,\"baseline\":0.5,\"decision_cut\":0.48,\"trees\":["
        "{\"feature\":[379,-1,-1],\"threshold\":[1.0,0,0],\"missing_left\":[0,0,0],\"left\":[1,-1,-1],\"right\":[2,-1,-"
        "1],"
        "\"value\":[0,1.0,-3.0]},"
        "{\"feature\":[277,-1,-1],\"threshold\":[0.5,0,0],\"missing_left\":[1,0,0],\"left\":[1,-1,-1],\"right\":[2,-1,-"
        "1],"
        "\"value\":[0,0.25,9.0]}]}";
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "crispembed-test-pagecleave.json";
    const auto load = [&](const std::string & text) {
        std::ofstream(path, std::ios::binary) << text;
        return pagecleave::load(path.string());
    };
    const auto edited = [&](const std::string & from, const std::string & to) {
        std::string s = good;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    const pagecleave::model m = load(good);
    check(m.roots.size() == 2 && m.feature.size() == 6 && m.cut == 0.48, "toy model");
    std::vector<float> row(pagecleave::n_features, 0.0f);
    row[277] = std::nanf("");
    check(std::fabs(pagecleave::predict(m, row.data()) - 1 / (1 + std::exp(-1.75))) < 1e-15, "toy: left, missing left");
    row[379] = 2;
    row[277] = 1;
    check(std::fabs(pagecleave::predict(m, row.data()) - 1 / (1 + std::exp(-6.5))) < 1e-15, "toy: right, right");
    check(throws([&] { load(edited("trees-2", "trees-9")); }), "unknown format");
    check(throws([&] { load(edited("\"left\":[1,", "\"left\":[0,")); }), "cyclic tree");
    check(throws([&] { load(edited("\"right\":[2,", "\"right\":[3,")); }), "child outside its tree");
    check(throws([&] { load(edited("[379,", "[401,")); }), "feature out of range");
    check(throws([&] { load(edited("[1.0,0,0]", "[1.0,0]")); }), "short array");
    check(throws([&] { load("GGUF"); }), "truncated GGUF");
    check(throws([&] { load("{"); }), "truncated JSON");
    std::filesystem::remove(path);
    check(throws([&] { pagecleave::load(path.string()); }), "missing file");

    const auto docs = pagecleave::documents({ 1.0, 0.1, 0.48, 0.479, 0.9 }, 0.48);
    check(docs.size() == 3 && docs[0].first_page == 1 && docs[0].last_page == 2 && docs[1].first_page == 3 &&
              docs[1].last_page == 4 && docs[2].first_page == 5 && docs[2].last_page == 5,
          "documents");
    check(pagecleave::documents({}, 0.5).empty(), "no pages");
    check(pagecleave::start_probabilities(m, {}, nullptr).empty(), "no probabilities");
    check(pagecleave::start_probabilities(m, { "only" }, nullptr) == std::vector<double>{ 1.0 }, "one page");
    check(pagecleave::start_probabilities(m, { "bad \xff utf-8", "" }, nullptr).size() == 2, "invalid UTF-8");

    std::vector<uint8_t> square(pagecleave::square_bytes, 7), grey(100 * 60, 200), rgba;
    check(!pagecleave::prepare(nullptr, 10, 10, 1, square.data()), "null pixels");
    check(!pagecleave::prepare(grey.data(), 0, 10, 1, square.data()), "zero width");
    check(!pagecleave::prepare(grey.data(), 10, 10, 5, square.data()), "five channels");
    for (uint8_t v : grey) rgba.insert(rgba.end(), { v, v, v, 9 });
    std::vector<uint8_t> other(pagecleave::square_bytes);
    check(pagecleave::prepare(grey.data(), 100, 60, 1, square.data()) &&
              pagecleave::prepare(rgba.data(), 100, 60, 4, other.data()) && square == other,
          "grey and RGBA agree");
}
} // namespace

static int crispembed_test_main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s REFERENCE.json [MODEL ...]\n", argv[0]);
        return 2;
    }
    try {
        model_free_checks();
        std::vector<pagecleave::model> models;
        for (int i = 2; i < argc; ++i) models.push_back(pagecleave::load(argv[i]));
        std::ifstream in(argv[1], std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        const std::string json = text.str();
        const value root = core_json_value::parser(json).parse();
        stats total;
        for (const value & c : root.get("cases")->a) run_case(c, models, total);
        check(total.joins > 0, "reference has joins");
        std::printf("%zu pages, %zu joins, %zu of %zu feature values differ; %zu model(s), max probability "
                    "difference %.3g\n",
                    total.pages, total.joins, total.wrong_columns, total.joins * pagecleave::n_features, models.size(),
                    total.max_probability);
    } catch (const std::exception & e) {
        check(false, e.what());
    }
    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
