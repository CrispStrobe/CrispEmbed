// test_internvl2_fresh_compare.cpp — real-image stage/logit comparison harness.
//
// This is a test-only driver for tools/ci-heavy/internvl2_fresh_compare.py.
// It accepts the exact normalized tiles, prompt IDs and teacher-forced
// completion prefix produced by the upstream Python reference, then:
//   1. runs the native vision pipeline against the per-tile reference stages,
//   2. runs the native teacher-forced decoder prefix and compares every layer,
//      final norm and generated-position logits,
//   3. runs ordinary native greedy generation from the same prompt/image and
//      writes the decoded IDs/text for comparison.
//
// Usage:
//   test-internvl2-fresh-compare <model.gguf> <tiles.f32> <prompt.ids>
//       <completion.ids> <reference.gguf> <result.json> [max_tokens] [threads]

#include "internvl2_ocr.h"
#include "core/clean_exit.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/resource.h>
#endif

static std::vector<int32_t> read_ids(const char * path) {
    std::vector<int32_t> ids;
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot open id file: %s\n", path);
        return ids;
    }
    int v = 0;
    while (f >> v) ids.push_back((int32_t)v);
    return ids;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    char buf[8];
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += (char)c;
            }
        }
    }
    return out;
}

static std::string id_array(const std::vector<int32_t> & ids) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < ids.size(); i++) {
        if (i) os << ",";
        os << ids[i];
    }
    os << "]";
    return os.str();
}

static int crispembed_test_main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 7) {
        fprintf(stderr,
                "usage: %s <model.gguf> <tiles.f32> <prompt.ids> <completion.ids> <reference.gguf> "
                "<result.json> [max_tokens] [threads]\n",
                argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * tiles_path = argv[2];
    const char * prompt_path = argv[3];
    const char * completion_path = argv[4];
    const char * ref_path = argv[5];
    const char * out_path = argv[6];
    int max_tokens = argc > 7 ? atoi(argv[7]) : 128;
    int threads = argc > 8 ? atoi(argv[8]) : 4;

    std::vector<int32_t> prompt_ids = read_ids(prompt_path);
    std::vector<int32_t> completion_ids = read_ids(completion_path);
    if (prompt_ids.empty() || completion_ids.empty()) {
        fprintf(stderr, "empty prompt or completion id list\n");
        return 1;
    }

    std::ifstream tf(tiles_path, std::ios::binary | std::ios::ate);
    if (!tf) {
        fprintf(stderr, "cannot open tiles file: %s\n", tiles_path);
        return 1;
    }
    const std::streamsize tile_bytes = tf.tellg();
    tf.seekg(0);
    // The tile geometry comes from the GGUF, but all checked checkpoints are
    // 448x448x3 F32. Read the whole file then validate after load.
    std::vector<float> tiles((size_t)std::max<std::streamsize>(0, tile_bytes) / sizeof(float));
    if (!tiles.empty() && !tf.read((char *)tiles.data(), tile_bytes)) {
        fprintf(stderr, "failed to read tiles\n");
        return 1;
    }

    const bool generate_only = [] {
        const char * e = std::getenv("CRISPEMBED_INTERNVL2_COMPARE_GENERATE_ONLY");
        return e && *e && std::strcmp(e, "0") != 0;
    }();

    internvl2_ocr::context ctx;
    ctx.diff_ref_path = generate_only ? "" : ref_path;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!internvl2_ocr::load(ctx, model_path, threads, 2)) {
        fprintf(stderr, "native model load failed\n");
        internvl2_ocr::free_(ctx);
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();

    const size_t expected_tile = (size_t)3 * ctx.m.vhp.image_size * ctx.m.vhp.image_size;
    if (expected_tile == 0 || tiles.size() % expected_tile != 0) {
        fprintf(stderr, "tiles file size %zu is not a multiple of tile %zu\n", tiles.size(), expected_tile);
        internvl2_ocr::free_(ctx);
        return 1;
    }
    const int n_tiles = (int)(tiles.size() / expected_tile);

    internvl2_ocr::vision_pipeline_result vpr;
    auto t_vis0 = std::chrono::steady_clock::now();
    if (!internvl2_ocr::encode_vision(ctx, tiles.data(), n_tiles, vpr)) {
        fprintf(stderr, "native vision encode failed\n");
        internvl2_ocr::free_(ctx);
        return 1;
    }
    auto t_vis1 = std::chrono::steady_clock::now();

    // Teacher-forced prefix: prompt + completion[:-1]. The final C rows of
    // logits predict completion[0..C-1].
    std::vector<int32_t> tf_ids = prompt_ids;
    for (size_t i = 0; i + 1 < completion_ids.size(); i++) tf_ids.push_back(completion_ids[i]);
    internvl2_ocr::image_input img_in{};
    img_in.image_embeds = vpr.image_embeds;
    img_in.n_image_tokens = vpr.n_image_tokens;
    internvl2_ocr::llm_result lr{};
    bool tf_ok = true;
    auto t_tf0 = std::chrono::steady_clock::now();
    if (!generate_only) {
        tf_ok = internvl2_ocr::run_llm_forward(ctx, tf_ids.data(), (int)tf_ids.size(), lr, &img_in);
    }
    auto t_tf1 = std::chrono::steady_clock::now();
    if (!tf_ok) fprintf(stderr, "native teacher-forced forward failed\n");
    free(lr.hidden);
    free(lr.logits);

    // Free-running native decode on the exact same prompt IDs and pixels.
    internvl2_ocr::generate_result gen{};
    auto t_gen0 = std::chrono::steady_clock::now();
    bool gen_ok = internvl2_ocr::generate(ctx, vpr.image_embeds, vpr.n_image_tokens, vpr.embed_dim, prompt_ids.data(),
                                          (int)prompt_ids.size(), max_tokens, gen);
    auto t_gen1 = std::chrono::steady_clock::now();
    bool gen_eos = gen_ok && !gen.token_ids.empty() && ctx.tok.is_stop(gen.token_ids.back());
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    long peak_rss_kib = 0;
#if !defined(_WIN32)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        peak_rss_kib = (long)(ru.ru_maxrss / 1024);
#else
        peak_rss_kib = (long)ru.ru_maxrss;
#endif
    }
#endif

    FILE * out = fopen(out_path, "w");
    if (!out) {
        fprintf(stderr, "cannot write %s\n", out_path);
        free(vpr.image_embeds);
        internvl2_ocr::free_(ctx);
        return 1;
    }
    fprintf(out, "{\n");
    fprintf(out, " \"n_tiles\": %d,\n", n_tiles);
    fprintf(out, " \"n_image_tokens\": %d,\n", vpr.n_image_tokens);
    fprintf(out, " \"embed_dim\": %d,\n", vpr.embed_dim);
    fprintf(out, " \"prompt_ids\": %zu,\n", prompt_ids.size());
    fprintf(out, " \"forced_completion_ids\": %zu,\n", completion_ids.size());
    fprintf(out, " \"generate_only\": %s,\n", generate_only ? "true" : "false");
    fprintf(out, " \"teacher_forced_ok\": %s,\n", tf_ok ? "true" : "false");
    fprintf(out, " \"generate_ok\": %s,\n", gen_ok ? "true" : "false");
    fprintf(out, " \"generate_eos\": %s,\n", gen_eos ? "true" : "false");
    fprintf(out, " \"generate_capped\": %s,\n",
            (gen_ok && !gen_eos && (int)gen.token_ids.size() >= max_tokens) ? "true" : "false");
    fprintf(out, " \"generate_ids\": %s,\n", id_array(gen.token_ids).c_str());
    fprintf(out, " \"generate_text\": \"%s\",\n", json_escape(gen.text).c_str());
    fprintf(out,
            " \"timings\": {\"load_s\": %.6f, \"vision_s\": %.6f, \"teacher_forced_s\": %.6f, "
            "\"generate_s\": %.6f},\n",
            secs(t_load0, t_load1), secs(t_vis0, t_vis1), secs(t_tf0, t_tf1), secs(t_gen0, t_gen1));
    fprintf(out, " \"peak_rss_kib\": %ld\n", peak_rss_kib);
    fprintf(out, "}\n");
    fclose(out);

    free(vpr.image_embeds);
    internvl2_ocr::free_(ctx);
    return (tf_ok && gen_ok) ? 0 : 1;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
