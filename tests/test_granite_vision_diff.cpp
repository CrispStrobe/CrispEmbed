// test_granite_vision_diff.cpp — crispembed-diff parity for Granite Vision.
//
// Compares C++ vision encoder + projector against Python reference.
// Usage: test-granite-vision-diff <model.gguf> <ref.gguf>

#include "granite_vision_ocr.h"
#include "core/clean_exit.h"
#include "crispembed_diff.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <fstream>

#ifdef GRANITE_REFERENCE_TEST
const char * granite_vision_replay(granite_vision_context *, const uint8_t *, int, int, gv_dump_cb, void *, bool,
                                   const float * (*)(int, size_t));
#endif

static crispembed_diff::Ref * g_ref = nullptr;
static int g_pass = 0, g_fail = 0;

static void dump_cb(const char * name, const float * data, int n, void * ud) {
    (void)ud;
    printf("  C++ stage: %s (%d elements)\n", name, n);
    if (g_ref && g_ref->has(name)) {
        auto r = g_ref->compare(name, data, n);
        bool pass = r.cos_min >= 0.99f; // lower threshold for Q4_K
        printf("    cos_min=%.6f  max_abs=%.2e  %s\n", r.cos_min, r.max_abs, pass ? "PASS" : "FAIL");
        if (pass)
            g_pass++;
        else
            g_fail++;
    } else {
        printf("    (no reference for this stage)\n");
    }
}

#ifdef GRANITE_REFERENCE_TEST
static const float * reference_pixels(int tile, size_t size) {
    const std::string name = "tile_" + std::to_string(tile) + "_pixels";
    if (!g_ref->has(name)) return nullptr;
    auto [values, count] = g_ref->get_f32(name);
    return count == size ? values : nullptr;
}

struct Replay {
    std::map<std::string, int> emitted;
    std::vector<float> ids;
    int tile = -1;
};

static void replay_cb(const char * name, const float * data, int n, void * ud) {
    auto & state = *static_cast<Replay *>(ud);
    std::string key(name);
    if (key == "step_logits") {
        int a = 0, b = 1;
        if (data[b] > data[a]) std::swap(a, b);
        for (int i = 2; i < n; ++i) {
            if (data[i] > data[a]) {
                b = a;
                a = i;
            } else if (data[i] > data[b]) {
                b = i;
            }
        }
        printf("top %d %.9g %d %.9g\n", a, data[a], b, data[b]);
        return;
    }
    if (key == "generated_id") {
        state.ids.push_back(*data);
        printf("generated %d\n", int(*data));
        return;
    }
    if (key == "pixels") ++state.tile;
    if (key == "pixels" || key == "projector" || key.rfind("vis_", 0) == 0)
        key = "tile_" + std::to_string(state.tile) + "_" + key;
    ++state.emitted[key];
    if (!g_ref->has(key)) return;
    auto [values, count] = g_ref->get_f32(key.c_str());
    if (!values || count != size_t(n)) {
        fprintf(stderr, "length mismatch %s (%d)\n", key.c_str(), n);
        ++g_fail;
        return;
    }
    if (key == "prompt_ids" || key == "generated_ids") {
        const bool same = std::equal(data, data + n, values);
        printf("%s exact=%d elements=%d\n", key.c_str(), int(same), n);
        if (!same) ++g_fail;
    }
    dump_cb(key.c_str(), data, n, nullptr);
}
#endif

static int crispembed_test_main(int argc, char ** argv) {
    if (argc < 3) {
        printf("Usage: test-granite-vision-diff <model.gguf> <ref.gguf>\n");
        return 1;
    }

    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) {
        printf("Failed to load ref\n");
        return 1;
    }
    g_ref = &ref;

    printf("Reference stages:\n");
    for (auto & name : ref.tensor_names()) {
        auto shape = ref.shape(name);
        printf("  %s: [", name.c_str());
        for (size_t i = 0; i < shape.size(); i++) printf("%s%lld", i ? "," : "", (long long)shape[i]);
        printf("]\n");
    }

    int threads = 2;
#ifdef GRANITE_REFERENCE_TEST
    if (argc == 5) {
        if (std::strcmp(argv[4], "--page") && std::strcmp(argv[4], "--fallback") && std::strcmp(argv[4], "--pixels"))
            return 2;
        threads = 4;
    }
#endif
    granite_vision_context * ctx = granite_vision_init(argv[1], threads);
    if (!ctx) {
        printf("Failed to load model\n");
        return 1;
    }

#ifdef GRANITE_REFERENCE_TEST
    if (argc == 4 || argc == 5) {
        std::ifstream input(argv[3], std::ios::binary);
        int32_t w = 0, h = 0;
        input.read(reinterpret_cast<char *>(&w), 4);
        input.read(reinterpret_cast<char *>(&h), 4);
        if (!input || w <= 0 || h <= 0 || int64_t(w) * h > 32000000) return 2;
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        if (!input.read(reinterpret_cast<char *>(rgb.data()), rgb.size())) return 2;
        Replay state;
        const bool fallback = argc == 5 && !std::strcmp(argv[4], "--fallback");
        granite_vision_set_max_tokens(ctx, argc == 5 && !fallback ? 1024 : 48);
        const auto pixels = argc == 5 && !std::strcmp(argv[4], "--pixels") ? reference_pixels : nullptr;
        const char * text = granite_vision_replay(ctx, rgb.data(), w, h, replay_cb, &state, fallback, pixels);
        if (!text || state.ids.empty()) return 2;
        replay_cb("generated_ids", state.ids.data(), int(state.ids.size()), &state);
        for (const auto & key : ref.tensor_names()) {
            if (state.emitted[key] != 1) {
                fprintf(stderr, "expected exactly one %s\n", key.c_str());
                ++g_fail;
            }
        }
        printf("%d passed, %d failed\n", g_pass, g_fail);
        granite_vision_free(ctx);
        return g_fail || !g_pass ? 1 : 0;
    }
#endif
    // Vision encoder + projector parity (ref must contain "input").
    auto [ref_input, ref_n] = ref.get_f32("input");
    if (ref_input) {
        printf("\nRunning vision encoder + projector...\n");
        granite_vision_dump_vision(ctx, ref_input, 384, 384, dump_cb, nullptr);
    }

    // LLM decode parity (ref must contain "llm_logits"). The token sequence
    // MUST match tools/dump_granite_llm_reference.py.
    if (ref.has("llm_logits")) {
        printf("\nRunning LLM decode (fixed token sequence)...\n");
        const int tokens[] = { 12, 345, 678, 901, 234, 56, 789 };
        granite_vision_dump_llm(ctx, tokens, (int)(sizeof(tokens) / sizeof(tokens[0])), dump_cb, nullptr);
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    granite_vision_free(ctx);
    return g_fail > 0 ? 1 : 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
