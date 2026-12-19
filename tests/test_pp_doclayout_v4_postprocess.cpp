#include "../src/pp_doclayout_v4_postprocess.h"
#include "../src/core/clean_exit.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace pp_doclayout_v4;

namespace {

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

page_output make_page(int n) {
    page_output page;
    page.queries = n;
    page.logits.assign(n * num_classes, -100.0f);
    page.relative_logits.assign(n * n, 0.0f);
    page.successor_logits.assign(n * n, -10000.0f);
    for (int q = 0; q < n; ++q) {
        const float quad[] = { 0.5f, 0.5f, 0.25f, 0.25f, 0.75f, 0.3f, 0.8f, 0.75f, 0.2f, 0.7f };
        page.pred_boxes.insert(page.pred_boxes.end(), std::begin(quad), std::end(quad));
        page.logits[q * num_classes + 22] = 4.0f + q;
    }
    return page;
}

void reading_edges(page_output & p, int a, int b, float weight = 1.0f) {
    p.successor_logits[a * p.queries + b] = weight;
}

void relative(page_output & p, int a, int b, float weight = 3.0f) {
    p.relative_logits[a * p.queries + b] = weight;
    p.relative_logits[b * p.queries + a] = -weight;
}

template <typename F> void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void tests() {
    // Quad geometry is expressed in source-page pixels; no clipping/rectification.
    auto p = make_page(1);
    auto r = postprocess(p, 200, 400);
    require(r.regions.size() == 1, "one region");
    const auto & b = r.regions[0];
    const float expected[] = { 50, 100, 150, 120, 160, 300, 40, 280 };
    for (int i = 0; i < 8; ++i) require(std::abs(b.quad[i] - expected[i]) < 0.0001f, "quad scale/corner order");
    require(std::abs(b.box[0] - 40) < 0.0001f && std::abs(b.box[1] - 100) < 0.0001f &&
                std::abs(b.box[2] - 160) < 0.0001f && std::abs(b.box[3] - 300) < 0.0001f,
            "quad enclosure");
    require(b.rank == 0 && b.query == 0 && std::string(label_name(b.label)) == "text", "raw label/rank");
    p.pred_boxes[0] = 0.0f;
    require(postprocess(p, 200, 400).regions[0].box[0] < 0.0f, "no hidden clipping");

    // Flattened top-k contains two labels of query 0, not two unique queries.
    p = make_page(3);
    p.logits[0 * num_classes + 22] = 10.0f;
    p.logits[0 * num_classes + 21] = 9.0f;
    p.logits[1 * num_classes + 22] = 8.0f;
    p.logits[2 * num_classes + 22] = -20.0f;
    reading_edges(p, 1, 0);
    r = postprocess(p, 200, 400);
    require(r.regions.size() == 3 && r.regions[0].query == 1 && r.regions[1].query == 0 && r.regions[2].query == 0 &&
                r.regions[1].label == 22 && r.regions[2].label == 21,
            "multilabel top-k, ordered regions, stable score order");
    require(r.regions[0].rank == 0 && r.regions[1].rank == 1 && r.regions[2].rank == 1, "shared query rank");

    // Successor cycles must remove the weakest edge of the first cycle.
    p = make_page(3);
    reading_edges(p, 0, 1, 3.0f);
    reading_edges(p, 1, 2, 2.0f);
    reading_edges(p, 2, 0, 1.0f);
    r = postprocess(p, 200, 400);
    for (int i = 0; i < 3; ++i) require(r.regions[i].query == i, "cycle removed weakest edge");

    // Components are ordered by global votes; roots in a connected component
    // are ordered by local votes, not by class score or screen geometry.
    p = make_page(5);
    reading_edges(p, 0, 2);
    reading_edges(p, 1, 2);
    reading_edges(p, 4, 3);
    relative(p, 1, 0);
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 5; ++j) relative(p, j, i);
    r = postprocess(p, 200, 400);
    int order[] = { 4, 3, 1, 0, 2 };
    for (int i = 0; i < 5; ++i) require(r.regions[i].query == order[i], "component and root tie ordering");

    // Order logits on filtered-out queries may not create reading edges
    // between kept queries, and geometry must survive even a blank page.
    p = make_page(3);
    p.logits[1 * num_classes + 22] = -100.0f;
    reading_edges(p, 2, 1);
    reading_edges(p, 1, 0);
    relative(p, 0, 2);
    r = postprocess(p, 200, 400);
    require(r.regions.size() == 2 && r.regions[0].query == 0 && r.regions[1].query == 2, "filtered query submatrix");
    p.warp_params = std::array<float, 5>{ -179.0f, 0.95f, 1.5f, -0.02f, 0.03f };
    p.logits.assign(p.logits.size(), -10000.0f);
    r = postprocess(p, 200, 400);
    require(r.regions.empty() && r.warp_params == p.warp_params, "blank page with geometry");

    // Finite checks and shape contracts fail closed, regardless of build mode.
    require(postprocess(make_page(0), 1, 1).regions.empty(), "zero query case");
    rejects([] { postprocess(make_page(1), 0, 1); });
    rejects([] { postprocess(make_page(1), 1, 1, -0.1f); });
    rejects([] {
        auto wrong = make_page(1);
        wrong.logits.pop_back();
        postprocess(wrong, 1, 1);
    });
    rejects([] {
        auto wrong = make_page(1);
        wrong.pred_boxes[0] = 3.0f;
        postprocess(wrong, 1, 1);
    });
    rejects([] {
        auto wrong = make_page(1);
        wrong.relative_logits[0] = std::numeric_limits<float>::quiet_NaN();
        postprocess(wrong, 1, 1);
    });
    rejects([] {
        auto wrong = make_page(1);
        wrong.queries = max_queries + 1;
        postprocess(wrong, 1, 1);
    });
    require(label_name(-1) == nullptr && label_name(num_classes) == nullptr, "invalid raw label");
}

// Reference-replay interface: all scalar values are whitespace-delimited,
// one page per invocation. Text format permits replay without C++ JSON/NPY deps.
void replay() {
    int w, h, n, has_warp;
    float threshold;
    if (!(std::cin >> w >> h >> n >> threshold >> has_warp) || n < 0 || n > max_queries ||
        (has_warp != 0 && has_warp != 1))
        throw std::runtime_error("invalid replay header");
    page_output p;
    p.queries = n;
    for (auto * vec : { &p.logits, &p.pred_boxes, &p.relative_logits, &p.successor_logits }) {
        const int size = vec == &p.logits ? n * num_classes : (vec == &p.pred_boxes ? n * 10 : n * n);
        vec->resize(size);
        for (float & v : *vec)
            if (!(std::cin >> v)) throw std::runtime_error("incomplete replay tensor");
    }
    if (has_warp) {
        p.warp_params.emplace();
        for (float & v : *p.warp_params)
            if (!(std::cin >> v)) throw std::runtime_error("incomplete geometry");
    }
    std::string extra;
    require(!(std::cin >> extra), "unexpected replay token");
    const auto r = postprocess(p, w, h, threshold);
    std::cout.precision(9);
    std::cout << r.regions.size() << '\n';
    for (const auto & region : r.regions) {
        std::cout << region.query << ' ' << region.label << ' ' << region.rank << ' ' << region.score;
        for (float v : region.quad) std::cout << ' ' << v;
        for (float v : region.box) std::cout << ' ' << v;
        std::cout << '\n';
    }
    if (r.warp_params) {
        for (float v : *r.warp_params) std::cout << v << ' ';
        std::cout << '\n';
    }
}

} // namespace

static int run(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--replay")
            replay();
        else {
            require(argc == 1, "unknown argument");
            tests();
            std::cout << "PP-DocLayoutV4 postprocessing controls passed\n";
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
