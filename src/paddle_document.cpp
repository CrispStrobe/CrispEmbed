// SPDX-License-Identifier: Apache-2.0
#include "paddle_document.h"
#include "core/env_gate.h"
#include "core/json.h"
#include "core/token_utf8.h"
#include "marker_document.h"
#include "ocr_crop.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace paddle_document {
namespace {

task route_for(int label, const options & settings) {
    // Official 1.8 image labels. An equation number is text, even when the
    // adjacent formula is routed through Formula Recognition.
    switch (label) {
    case 3:
        return settings.charts ? task::chart : task::image;
    case 5:
    case 15:
        return task::formula;
    case 9:
    case 13:
    case 14:
        return task::image;
    case 20:
        return settings.seals ? task::seal : task::image;
    case 21:
        return task::table;
    default:
        return task::ocr;
    }
}

const char * task_name(task t) {
    switch (t) {
    case task::image:
        return "image";
    case task::ocr:
        return "ocr";
    case task::formula:
        return "formula";
    case task::table:
        return "table";
    case task::chart:
        return "chart";
    case task::seal:
        return "seal";
    }
    throw std::invalid_argument("invalid document task");
}

const char * status_name(const block & b) {
    if (b.route == task::image) return "layout_only";
    if (!b.output) return "invalid_crop";
    switch (b.output->status) {
    case CRISPEMBED_PADDLE_EOS:
        return "eos";
    case CRISPEMBED_PADDLE_LIMIT:
        return "length";
    case CRISPEMBED_PADDLE_REPEAT:
        return "repeat";
    case CRISPEMBED_PADDLE_CANCELLED:
        return "cancelled";
    default:
        return "error";
    }
}

void validate(const uint8_t * rgb, int width, int height, const options & settings) {
    if (settings.rectify && !core_env::on("CRISPEMBED_PADDLE_RECTIFY"))
        throw std::invalid_argument("page rectification requires CRISPEMBED_PADDLE_RECTIFY=1");
    if (!rgb || width < 2 || height < 2 || width > 32768 || height > 32768 || int64_t(width) * height > 64000000 ||
        settings.slots < 1 || settings.slots > 16 || settings.max_tokens < 1 || settings.max_tokens > 8192 ||
        !std::isfinite(settings.threshold) || settings.threshold < 0 || settings.threshold > 1)
        throw std::invalid_argument("invalid RGB page or document parser options");
}

std::string safe_text(const std::string & text) {
    if (text.size() > size_t(std::numeric_limits<int>::max())) throw std::length_error("OCR output too long");
    return core_utf8::token_utf8_lossy(text.data(), static_cast<int>(text.size()));
}

void attach(block & b, recognition output) {
    if (output.status == CRISPEMBED_PADDLE_PENDING)
        throw std::runtime_error("recognition returned an unfinished request");
    if (output.status == CRISPEMBED_PADDLE_EOS) {
        if (output.terminal_token != 2 || output.token_ids.empty() || output.token_ids.back() != 2)
            b.warnings.emplace_back("Missing PaddleOCR-VL EOS evidence.");
        if (output.text.find_first_not_of(" \r\n\t") == std::string::npos)
            b.warnings.emplace_back("Empty recognition.");
    }
    if (safe_text(output.text) != output.text) b.warnings.emplace_back("Invalid UTF-8. See token_ids.");
    if (b.route == task::table && output.status == CRISPEMBED_PADDLE_EOS) {
        // Preserve the original Paddle OTSL (including header tokens) in text.
        // The shared strict renderer handles only generic cells and spans.
        std::string grid = output.text;
        for (const char * tag : { "<ched>", "<rhed>" }) {
            size_t pos = 0;
            while ((pos = grid.find(tag, pos)) != std::string::npos) {
                grid.replace(pos, 6, "<fcel>");
                pos += 6;
            }
        }
        b.table_html = crisp_marker::otsl_to_html(grid, b.warnings);
        if (b.table_html.empty() && b.warnings.empty()) b.warnings.emplace_back("Missing table structure.");
    }
    b.output = std::move(output);
}

std::vector<recognition> run_batch(crispembed_paddle_batch * engine, const std::vector<crop> & crops, int max_tokens) {
    using handle = std::unique_ptr<crispembed_paddle_request, decltype(&crispembed_paddle_request_free)>;
    std::vector<handle> active;
    active.reserve(crops.size());
    std::vector<recognition> results(crops.size());
    for (const auto & c : crops)
        active.emplace_back(
            crispembed_paddle_submit(engine, c.rgb.data(), c.width, c.height, 3, prompt(c.route), max_tokens),
            crispembed_paddle_request_free);
    int rc;
    do {
        rc = crispembed_paddle_step(engine);
    } while (rc > 0);
    for (size_t i = 0; i < active.size(); ++i) {
        auto * request = active[i].get();
        if (!request) continue; // rejected input: retain this block as an error
        auto & out = results[i];
        if (rc < 0) crispembed_paddle_cancel(request);
        out.status = crispembed_paddle_poll(request);
        if (out.status == CRISPEMBED_PADDLE_PENDING) throw std::runtime_error("decoder stopped with pending requests");
        if (const char * text = crispembed_paddle_text(request))
            out.text.assign(text, crispembed_paddle_text_size(request));
        out.terminal_token = crispembed_paddle_terminal_token(request);
        int n = 0;
        if (const auto * ids = crispembed_paddle_tokens(request, &n)) out.token_ids.assign(ids, ids + n);
        if (const auto * values = crispembed_paddle_confidences(request, &n); values && n > 0) {
            double mean = std::accumulate(values, values + n, 0.0) / n;
            if (mean >= 0.0 && mean <= 1.0) out.mean_confidence = float(mean);
        }
    }
    return results;
}

template <typename Range> void array(std::ostream & json, const Range & values) {
    json << '[';
    bool first = true;
    for (auto v : values) {
        if (!first) json << ',';
        json << v;
        first = false;
    }
    json << ']';
}

void matrix(std::ostream & json, const std::optional<matrix3> & transform) {
    if (transform) {
        const auto precision = json.precision(std::numeric_limits<double>::max_digits10);
        array(json, *transform);
        json.precision(precision);
    } else
        json << "null";
}

std::string quote(const std::string & s) {
    return "\"" + core_json::json_escape_strict(safe_text(s)) + "\"";
}

} // namespace

const char * prompt(task t) {
    switch (t) {
    case task::image:
        return "";
    case task::ocr:
        return "OCR:";
    case task::formula:
        return "Formula Recognition:";
    case task::table:
        return "Table Recognition:";
    case task::chart:
        return "Chart Recognition:";
    case task::seal:
        return "Seal Recognition:";
    }
    throw std::invalid_argument("invalid document task");
}

bool block::complete() const {
    return warnings.empty() && (route == task::image || (output && output->status == CRISPEMBED_PADDLE_EOS));
}

bool page::complete() const {
    return !blocks.empty() && std::all_of(blocks.begin(), blocks.end(), [](const block & b) { return b.complete(); });
}

page parse_layout(const pp_doclayout_v4::page_output & layout, const recognizer & recognize, const uint8_t * rgb,
                  int width, int height, const options & settings) {
    validate(rgb, width, height, settings);
    const auto ordered = pp_doclayout_v4::postprocess(layout, width, height, settings.threshold);
    page result;
    result.width = width;
    result.height = height;
    result.settings = settings;
    result.warp_params = ordered.warp_params;
    correction plan;
    if (settings.rectify) {
        plan = plan_correction(width, height, result.warp_params);
        result.page_homography = plan.homography;
        result.clockwise_quarter_turns = (4 - plan.rot90_k) % 4;
    } else if (result.warp_params && (*result.warp_params)[1] >= 0.9f && std::abs((*result.warp_params)[0]) <= 180.0f) {
        // The default local projective crop already undoes tilt and perspective.
        result.clockwise_quarter_turns = (int(std::round((*result.warp_params)[0] / 90.f)) + 4) % 4;
    }

    result.blocks.reserve(ordered.regions.size());
    std::vector<crop> crops;
    size_t bytes = 0;
    auto flush = [&]() {
        if (crops.empty()) return;
        auto outputs = recognize(crops, settings.max_tokens);
        if (outputs.size() != crops.size()) throw std::runtime_error("recognition result count mismatch");
        for (size_t i = 0; i < outputs.size(); ++i) attach(result.blocks[crops[i].block_index], std::move(outputs[i]));
        crops.clear();
        bytes = 0;
    };
    for (const auto & region : ordered.regions) {
        auto & b = result.blocks.emplace_back();
        b.layout = region;
        b.route = route_for(region.label, settings);
        if (b.route == task::image) continue;
        crop c{ result.blocks.size() - 1, b.route, 0, 0, {} };
        if (settings.rectify) {
            auto sampled = rectify(rgb, width, height, region.quad, plan);
            b.crop_quad = sampled.crop_quad;
            b.crop_matrix = sampled.crop_matrix;
            c.width = sampled.width;
            c.height = sampled.height;
            c.rgb = std::move(sampled.rgb);
        } else {
            float x[4], y[4];
            for (int i = 0; i < 4; ++i) {
                const int j = (i + 4 - result.clockwise_quarter_turns) % 4;
                b.crop_quad[2 * i] = x[i] = std::clamp(region.quad[2 * j], 0.f, float(width - 1));
                b.crop_quad[2 * i + 1] = y[i] = std::clamp(region.quad[2 * j + 1], 0.f, float(height - 1));
            }
            c.rgb = ocr_crop::extract_quad_projective_ordered(rgb, width, height, 3, x, y, &c.width, &c.height);
        }
        if (c.rgb.empty()) {
            b.warnings.emplace_back("Invalid or oversized crop after clipping.");
            continue;
        }
        b.crop_width = c.width;
        b.crop_height = c.height;
        // Bound staging independently of the count. One large crop may
        // exceed the window and is submitted on its own.
        if (bytes + c.rgb.size() > 48u * 1024 * 1024) flush();
        bytes += c.rgb.size();
        crops.push_back(std::move(c));
        if (crops.size() >= size_t(settings.slots * 2)) flush();
    }
    flush();
    return result;
}

page parse(const pp_doclayout_v4::Model & model, crispembed_paddle_batch * engine, const uint8_t * rgb, int width,
           int height, const options & settings) {
    validate(rgb, width, height, settings);
    if (!engine) throw std::invalid_argument("missing PaddleOCR-VL batch engine");
    return parse_layout(
        model.forward(rgb, width, height),
        [engine](const std::vector<crop> & batch, int limit) { return run_batch(engine, batch, limit); }, rgb, width,
        height, settings);
}

std::string to_json(const page & result) {
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(std::numeric_limits<float>::max_digits10) << std::boolalpha;
    json << "{\"schema\":\"crispembed.paddle_document.v1\",\"width\":" << result.width
         << ",\"height\":" << result.height << ",\"coordinates\":\"original_page_pixels\",\"crop_method\":";
    if (result.settings.rectify) {
        const char * mode = result.page_homography           ? "homography"
                            : result.clockwise_quarter_turns ? "quarter_turn"
                                                             : "plain";
        json << "\"paddlex_page\",\"page_correction\":" << quote(mode) << ",\"page_homography\":";
        matrix(json, result.page_homography);
    } else
        json << "\"clipped_projective_quad\"";
    json << ",\"clockwise_quarter_turns\":" << result.clockwise_quarter_turns
         << ",\"threshold\":" << result.settings.threshold << ",\"max_tokens\":" << result.settings.max_tokens
         << ",\"slots\":" << result.settings.slots << ",\"complete\":" << result.complete() << ",\"warp_params\":";
    if (result.warp_params)
        array(json, *result.warp_params);
    else
        json << "null";
    json << ",\"blocks\":[";
    size_t truncated = 0, missing = 0, images = 0;
    for (size_t i = 0; i < result.blocks.size(); ++i) {
        const auto & b = result.blocks[i];
        const auto & r = b.layout;
        if (i) json << ',';
        json << "{\"block_id\":" << i << ",\"query\":" << r.query << ",\"rank\":" << r.rank
             << ",\"label_id\":" << r.label << ",\"label\":" << quote(pp_doclayout_v4::label_name(r.label))
             << ",\"score\":" << r.score << ",\"quad\":";
        array(json, r.quad);
        json << ",\"box\":";
        array(json, r.box);
        json << ",\"task\":" << quote(task_name(b.route)) << ",\"prompt\":" << quote(prompt(b.route))
             << ",\"status\":" << quote(status_name(b)) << ",\"complete\":" << b.complete();
        if (b.route != task::image) {
            json << ",\"crop_quad\":";
            array(json, b.crop_quad);
            json << ",\"crop_width\":" << b.crop_width << ",\"crop_height\":" << b.crop_height;
            if (result.settings.rectify) {
                json << ",\"crop_matrix\":";
                matrix(json, b.crop_matrix);
            }
        } else
            ++images;
        if (b.output) {
            const auto & out = *b.output;
            truncated += out.status == CRISPEMBED_PADDLE_LIMIT;
            json << ",\"text\":" << quote(out.text) << ",\"terminal_token\":" << out.terminal_token
                 << ",\"token_ids\":";
            array(json, out.token_ids);
            json << ",\"mean_confidence\":";
            if (out.mean_confidence)
                json << *out.mean_confidence;
            else
                json << "null";
        }
        if (!b.complete()) ++missing;
        if (!b.table_html.empty()) json << ",\"table_html\":" << quote(b.table_html);
        json << ",\"warnings\":[";
        for (size_t j = 0; j < b.warnings.size(); ++j) json << (j ? "," : "") << quote(b.warnings[j]);
        json << "]}";
    }
    json << "],\"truncated_blocks\":" << truncated << ",\"incomplete_blocks\":" << missing
         << ",\"layout_only_blocks\":" << images << '}';
    return json.str();
}
} // namespace paddle_document
