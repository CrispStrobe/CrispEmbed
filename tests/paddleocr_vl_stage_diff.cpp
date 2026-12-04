// PaddleOCR-VL original-module stage comparison. Test executable only.
//
// test-paddleocr-vl-stage-diff model.gguf original.gguf [threads=4] [max_abs=.002] [min_cos=.99999]
//
// original.gguf comes from tools/paddleocr_vl_validate.py reference
// --dump-reference (pinned upstream remote code, F32, CPU). The exact patches,
// grid and prompt IDs are read from it, never reconstructed, so this isolates the
// composed vision+projector+ERNIE graph from preprocessing and tokenization
// (those are checked by the decoded-output comparison). Every expected stage
// must be observed exactly once, be finite, and meet BOTH the absolute and the
// cosine budget; ids/positions must be exact. The reference and model must name
// the same upstream repository and revision.
//
// Gates honored as in production: CRISPEMBED_PADDLEOCR_VL_INTERP_POS selects the
// original interpolated vision position embedding (legacy: packing table).
// A passing receipt is numerical evidence only, not OCR quality.

#include "qwen2vl_ocr.h"
#include "gguf.h"
#include "crispembed_diff.h"
#include "core/clean_exit.h"
#include "core/env_gate.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <string>
#include <vector>

namespace {
constexpr int kImageToken = 100295;

struct row_stats {
    bool valid = false;
    size_t width = 0, rows = 0, worst = 0, below_099 = 0;
    double worst_cos = 1, worst_ref_norm = 0, worst_native_norm = 0, median_ref_norm = 0, p01_cos = 1, p50_cos = 1;
};

struct widths {
    size_t patch = 588, vision = 1152, text = 1024;
};
widths g_widths;

size_t row_width(const std::string & name) {
    if (name == "input_patches") return g_widths.patch;
    if (name == "vis_patch_embed" || name == "vis_post_layernorm" || name.rfind("vis_layer_", 0) == 0)
        return g_widths.vision;
    if (name == "vis_merger_output" || name == "llm_embed" || name == "llm_final_norm" ||
        name.rfind("llm_layer_", 0) == 0)
        return g_widths.text;
    return 0;
}

row_stats rows_of(const std::string & name, const float * mine, const float * ref, size_t count) {
    row_stats r;
    r.width = row_width(name);
    if (!r.width || count % r.width) return r;
    r.rows = count / r.width;
    std::vector<double> cosines(r.rows), ref_norms(r.rows);
    for (size_t row = 0; row < r.rows; ++row) {
        double dot = 0, a = 0, b = 0;
        for (size_t j = row * r.width; j < (row + 1) * r.width; ++j) {
            dot += double(mine[j]) * ref[j];
            a += double(mine[j]) * mine[j];
            b += double(ref[j]) * ref[j];
        }
        const double c = a == 0 && b == 0 ? 1.0 : a == 0 || b == 0 ? 0.0 : dot / std::sqrt(a * b);
        cosines[row] = c;
        ref_norms[row] = std::sqrt(b);
        if (c < 0.99) ++r.below_099;
        if (row == 0 || c < r.worst_cos) {
            r.worst_cos = c;
            r.worst = row;
            r.worst_ref_norm = std::sqrt(b);
            r.worst_native_norm = std::sqrt(a);
        }
    }
    auto pick = [](std::vector<double> v, double q) {
        std::nth_element(v.begin(), v.begin() + size_t(q * (v.size() - 1)), v.end());
        return v[size_t(q * (v.size() - 1))];
    };
    r.median_ref_norm = pick(ref_norms, 0.5);
    r.p01_cos = pick(cosines, 0.01);
    r.p50_cos = pick(cosines, 0.5);
    r.valid = true;
    return r;
}

struct stage_record {
    row_stats rows;
    crispembed_diff::Report result;
    bool finite = false;
    bool same_size = false;
    size_t count = 0;
    int visits = 0;
};

struct observation {
    crispembed_diff::Ref * reference = nullptr;
    std::map<std::string, stage_record> stages;
};

void observe(void * user, const char * name, const float * data, size_t count) {
    auto & state = *static_cast<observation *>(user);
    auto & record = state.stages[name];
    ++record.visits;
    record.count = count;
    const auto expected = state.reference->get_f32(name);
    record.same_size = expected.first && expected.second == count;
    record.finite = data && count > 0;
    if (record.finite) {
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(data[i]) || (record.same_size && !std::isfinite(expected.first[i]))) {
                record.finite = false;
                break;
            }
        }
    }
    if (record.finite && record.same_size) {
        record.result = state.reference->compare(name, data, count);
        record.rows = rows_of(name, data, expected.first, count);
    }
}

bool finite_report(const crispembed_diff::Report & result) {
    return result.found && std::isfinite(result.max_abs) && std::isfinite(result.mean_abs) &&
           std::isfinite(result.cos_min) && std::isfinite(result.rms) && std::isfinite(result.mine_norm) &&
           std::isfinite(result.ref_norm);
}

std::string gguf_string(const char * path, const char * key) {
    gguf_init_params params = { true, nullptr };
    gguf_context * meta = gguf_init_from_file(path, params);
    if (!meta) return "";
    const int64_t index = gguf_find_key(meta, key);
    std::string value =
        index >= 0 && gguf_get_kv_type(meta, index) == GGUF_TYPE_STRING ? gguf_get_val_str(meta, index) : "";
    gguf_free(meta);
    return value;
}

int execute(int argc, char ** argv) {
    if (argc < 3 || argc > 6) {
        std::fprintf(stderr, "Usage: %s model.gguf reference.gguf [threads=4] [max_abs=.002] [min_cos=.99999]\n",
                     argv[0]);
        return 2;
    }
    const int threads = argc > 3 ? std::stoi(argv[3]) : 4;
    const double max_abs = argc > 4 ? std::stod(argv[4]) : .002;
    const double min_cos = argc > 5 ? std::stod(argv[5]) : .99999;
    if (threads <= 0 || !std::isfinite(max_abs) || max_abs < 0 || !std::isfinite(min_cos) || min_cos < 0 ||
        min_cos > 1) {
        std::fprintf(stderr, "Invalid thread count or numerical budget\n");
        return 2;
    }
    crispembed_diff::Ref ref;
    if (!ref.load(argv[2])) return 2;
    const std::string ref_repo = ref.meta("paddleocr_vl.model");
    const std::string ref_rev = ref.meta("paddleocr_vl.model_revision");
    const std::string model_src = gguf_string(argv[1], "general.source");
    const std::string model_rev = gguf_string(argv[1], "paddleocr_vl.source.revision");
    if (ref_repo.empty() || ref_rev.empty() || ref_repo != model_src || ref_rev != model_rev) {
        std::fprintf(stderr, "Reference (%s@%s) and model (%s@%s) do not name the same pinned source\n",
                     ref_repo.c_str(), ref_rev.c_str(), model_src.c_str(), model_rev.c_str());
        return 2;
    }

    qwen2vl_ocr::context ctx;
    if (!qwen2vl_ocr::load(ctx, argv[1], threads, 0)) return 2;
    const int vis_depth = int(ctx.m.vhp.depth), llm_depth = int(ctx.m.lhp.num_hidden_layers);
    g_widths.vision = ctx.m.vhp.hidden_size;
    g_widths.text = ctx.m.lhp.hidden_size;
    g_widths.patch = size_t(ctx.m.vhp.in_channels) * ctx.m.vhp.temporal_patch_size * ctx.m.vhp.spatial_patch_size *
                     ctx.m.vhp.spatial_patch_size;
    if (!ctx.m.packing_pos_embed_w || !ctx.m.post_layernorm_w || g_widths.patch != 588) {
        std::fprintf(stderr, "Model is not a PaddleOCR-VL qwen2vl GGUF\n");
        qwen2vl_ocr::free_(ctx);
        return 2;
    }

    std::vector<std::string> expected = { "input_patches", "vis_patch_embed" };
    for (int i = 0; i < vis_depth; ++i) expected.push_back("vis_layer_" + std::to_string(i));
    expected.insert(expected.end(),
                    { "vis_post_layernorm", "vis_merger_output", "input_ids", "mrope_positions", "llm_embed" });
    for (int i = 0; i < llm_depth; ++i) expected.push_back("llm_layer_" + std::to_string(i));
    expected.insert(expected.end(), { "llm_final_norm", "llm_logits_last" });
    for (const auto & name : expected) {
        if (!ref.has(name)) {
            std::fprintf(stderr, "Required reference stage missing: %s\n", name.c_str());
            qwen2vl_ocr::free_(ctx);
            return 2;
        }
    }

    const auto grid_values = ref.get_f32("grid_thw");
    if (!grid_values.first || grid_values.second != 3) {
        std::fprintf(stderr, "Reference must contain exact grid_thw tensor\n");
        qwen2vl_ocr::free_(ctx);
        return 2;
    }
    int32_t grid[3] = {};
    for (int i = 0; i < 3; ++i) {
        const float value = grid_values.first[i];
        if (!std::isfinite(value) || value < 1 || value > 8192 || value != std::floor(value)) {
            qwen2vl_ocr::free_(ctx);
            return 2;
        }
        grid[i] = static_cast<int32_t>(value);
    }
    const int64_t patch_count = int64_t(grid[0]) * grid[1] * grid[2];
    const auto patches = ref.get_f32("input_patches");
    const auto input_ids = ref.get_f32("input_ids");
    bool inputs_ok = grid[0] == 1 && grid[1] % 2 == 0 && grid[2] % 2 == 0 && patch_count <= 16384 && patches.first &&
                     patches.second == size_t(patch_count) * g_widths.patch && input_ids.first &&
                     input_ids.second > 0 && input_ids.second < 16384;
    std::vector<int32_t> ids;
    if (inputs_ok) {
        ids.resize(input_ids.second);
        for (size_t i = 0; i < ids.size() && inputs_ok; ++i) {
            const float value = input_ids.first[i];
            inputs_ok =
                std::isfinite(value) && value >= 0 && value < float(ctx.m.lhp.vocab_size) && value == std::floor(value);
            ids[i] = inputs_ok ? static_cast<int32_t>(value) : 0;
        }
    }
    if (!inputs_ok || std::count(ids.begin(), ids.end(), kImageToken) != patch_count / 4) {
        std::fprintf(stderr, "Reference patches/ids/grid are inconsistent\n");
        qwen2vl_ocr::free_(ctx);
        return 2;
    }

    observation observations;
    observations.reference = &ref;
    ctx.diff_ref_path = argv[2];
    ctx.vision_raster_layout = true; // reference pixel_values are raster (grid_h, grid_w)
    ctx.stage_observer = observe;
    ctx.stage_observer_user = &observations;
    qwen2vl_ocr::vision_result vision;
    if (!qwen2vl_ocr::encode_vision(ctx, patches.first, int(patch_count), grid, vision)) {
        qwen2vl_ocr::free_(ctx);
        return 2;
    }
    qwen2vl_ocr::image_input image;
    image.image_embeds = vision.image_embeds;
    image.n_image_tokens = vision.n_merged;
    image.grid_thw = grid;
    image.n_images = 1;
    qwen2vl_ocr::llm_result llm;
    const bool ran = qwen2vl_ocr::run_llm_forward(ctx, ids.data(), int(ids.size()), llm, &image, true, true);
    bool argmax_equal = false;
    int native_argmax = -1, reference_argmax = -1;
    const auto expected_logits = ref.get_f32("llm_logits_last");
    if (ran && llm.logits && llm.n_logits == 1 && expected_logits.second == size_t(llm.vocab_size)) {
        native_argmax = int(std::max_element(llm.logits, llm.logits + llm.vocab_size) - llm.logits);
        reference_argmax = int(std::max_element(expected_logits.first, expected_logits.first + expected_logits.second) -
                               expected_logits.first);
        argmax_equal = native_argmax == reference_argmax;
    }
    if (llm.logits) std::free(llm.logits);
    if (llm.hidden) std::free(llm.hidden);
    if (llm.kv_graph_ctx) ggml_free(llm.kv_graph_ctx);
    qwen2vl_ocr::vision_result_free(vision);
    const bool interp_pos = ctx.paddle_interp_pos;
    qwen2vl_ocr::free_(ctx);

    bool all_pass = ran && argmax_equal;
    std::string first_failure;
    std::printf("{\"schema\":\"crispembed.paddleocr_vl.stages.v1\",\"scope\":\"reference-patch-fed composed graph\","
                "\"source\":\"%s@%s\",\"interp_pos\":%s,\"max_abs_budget\":%.17g,\"min_cos_budget\":%.17g,"
                "\"grid_thw\":[%d,%d,%d],\"stages\":[",
                ref_repo.c_str(), ref_rev.c_str(), interp_pos ? "true" : "false", max_abs, min_cos, grid[0], grid[1],
                grid[2]);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto & name = expected[i];
        const auto found = observations.stages.find(name);
        const bool exists = found != observations.stages.end();
        const stage_record empty;
        const auto & record = exists ? found->second : empty;
        const auto & r = record.result;
        const bool exact_stage = name == "input_ids" || name == "mrope_positions";
        const bool pass = exists && record.visits == 1 && record.finite && record.same_size && finite_report(r) &&
                          r.max_abs <= (exact_stage ? 0.0 : max_abs) && r.cos_min >= min_cos;
        if (!pass) {
            all_pass = false;
            if (first_failure.empty()) first_failure = name;
        }
        const double ref_rms = record.count ? double(r.ref_norm) / std::sqrt(double(record.count)) : 0.0;
        const double rel_rms = ref_rms > 0 ? double(r.rms) / ref_rms : (r.rms == 0 ? 0.0 : INFINITY);
        std::printf("%s{\"name\":\"%s\",\"pass\":%s,\"observed\":%s,\"visits\":%d,\"elements\":%zu,\"finite\":%s",
                    i ? "," : "", name.c_str(), pass ? "true" : "false", exists ? "true" : "false", record.visits,
                    record.count, record.finite ? "true" : "false");
        if (finite_report(r)) {
            std::printf(",\"max_abs\":%.9g,\"mean_abs\":%.9g,\"rms\":%.9g,\"rel_rms\":%.9g,\"cos_min\":%.9g,"
                        "\"cos_mean\":%.9g,\"reference_norm\":%.9g,\"native_norm\":%.9g",
                        r.max_abs, r.mean_abs, r.rms, rel_rms, r.cos_min, r.cos_mean, r.ref_norm, r.mine_norm);
        }
        if (record.rows.valid) {
            const auto & w = record.rows;
            std::printf(",\"rows\":{\"width\":%zu,\"count\":%zu,\"below_0_99\":%zu,\"p01_cos\":%.9g,\"p50_cos\":%.9g,"
                        "\"worst_row\":%zu,\"worst_cos\":%.9g,\"worst_ref_norm\":%.9g,\"worst_native_norm\":%.9g,"
                        "\"median_ref_norm\":%.9g}",
                        w.width, w.rows, w.below_099, w.p01_cos, w.p50_cos, w.worst, w.worst_cos, w.worst_ref_norm,
                        w.worst_native_norm, w.median_ref_norm);
        }
        std::printf("}");
    }
    std::printf("],\"native_first_argmax\":%d,\"reference_first_argmax\":%d,\"first_argmax_equal\":%s,"
                "\"first_failed_stage\":%s,\"pass\":%s,\"decoded_quality_verified\":false,\"speed_verified\":false}\n",
                native_argmax, reference_argmax, argmax_equal ? "true" : "false",
                first_failure.empty() ? "null" : ("\"" + first_failure + "\"").c_str(), all_pass ? "true" : "false");
    return all_pass ? 0 : 1;
}
} // namespace

int main(int argc, char ** argv) {
    int code = 2;
    try {
        code = execute(argc, argv);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "PaddleOCR-VL stage test: %s\n", error.what());
    }
    core_util::clean_exit(code);
}
