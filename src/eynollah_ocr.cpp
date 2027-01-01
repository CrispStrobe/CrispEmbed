// Eynollah CNN-RNN line OCR (Qurator / Staatsbibliothek zu Berlin).
//
// Eight convolutions reduce a 32x512 line to 64 columns. Three bidirectional LSTMs read
// it at full, half and quarter width; a fourth reads their sum. A learned projection
// stretches the 64 columns to 280 steps for CTC. The line is read in colour and in black
// and white and both results are averaged, as in Eynollah's cnn_rnn_ocr_model.
#include "eynollah_ocr.h"

#include "core/cpu_ops.h"
#include "eynollah_common.h"
#include "line_baseline.h"

#include <cstring>
#include <map>
#include <memory>

namespace {

constexpr int kViews = 2; // colour, black and white
constexpr int kBeam = 10;
constexpr float kEpsilon = 1e-7f; // Keras epsilon, added before the logarithm

struct Lstm {
    ggml_tensor *input, *hidden, *bias;
};

struct Piece { // BGR crop of one line and its black-and-white twin
    int w = 0, h = 0;
    std::vector<uint8_t> color, binary;
};

float log_add(float a, float b) {
    if (a < b) std::swap(a, b);
    return b == -INFINITY ? a : a + std::log1p(std::exp(b - a));
}

// Prefix beam search over [steps, classes] probabilities. The last class is the blank.
std::vector<int> beam_search(const float * p, int steps, int classes, float * log_prob) {
    struct Score {
        float blank = -INFINITY, label = -INFINITY;
        float total() const { return log_add(blank, label); }
    };
    using Beam = std::pair<std::vector<int>, Score>;
    std::vector<Beam> beams{ { {}, { 0.0f, -INFINITY } } };
    std::vector<float> lp((size_t)classes);
    std::vector<int> order((size_t)classes - 1);
    const int blank = classes - 1;
    for (int t = 0; t < steps; ++t) {
        const float * row = p + (size_t)t * classes;
        double sum = 0;
        for (int c = 0; c < classes; ++c) sum += row[c] + kEpsilon;
        for (int c = 0; c < classes; ++c) lp[(size_t)c] = std::log((row[c] + kEpsilon) / (float)sum);
        // A child of a beam scores at most beam + label, so only the best labels can survive.
        const int keep = std::min(classes - 1, 2 * kBeam + 1);
        for (int c = 0; c < blank; ++c) order[(size_t)c] = c;
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) {
            return lp[(size_t)a] != lp[(size_t)b] ? lp[(size_t)a] > lp[(size_t)b] : a < b;
        });
        std::map<std::vector<int>, Score> next;
        for (const auto & beam : beams) {
            const auto & prefix = beam.first;
            const auto & s = beam.second;
            const float total = s.total();
            Score & same = next[prefix];
            same.blank = log_add(same.blank, total + lp[(size_t)blank]);
            if (!prefix.empty()) same.label = log_add(same.label, s.label + lp[(size_t)prefix.back()]);
            const auto extend = [&](int c) {
                std::vector<int> longer = prefix;
                longer.push_back(c);
                Score & n = next[longer];
                const float from = !prefix.empty() && prefix.back() == c ? s.blank : total;
                n.label = log_add(n.label, from + lp[(size_t)c]);
            };
            for (int k = 0; k < keep; ++k) extend(order[(size_t)k]);
            // A child that is already a beam must receive its parent's share even for a rare label.
            for (const auto & [other, unused] : beams) {
                (void)unused;
                if (other.size() != prefix.size() + 1 || !std::equal(prefix.begin(), prefix.end(), other.begin()))
                    continue;
                if (std::find(order.begin(), order.begin() + keep, other.back()) == order.begin() + keep)
                    extend(other.back());
            }
        }
        beams.assign(next.begin(), next.end());
        const size_t n = std::min(beams.size(), (size_t)kBeam);
        std::partial_sort(beams.begin(), beams.begin() + (std::ptrdiff_t)n, beams.end(),
                          [](const Beam & a, const Beam & b) { return a.second.total() > b.second.total(); });
        beams.resize(n);
    }
    *log_prob = beams[0].second.total();
    return beams[0].first;
}

// Eynollah cuts lines that would be squeezed too much at the whitest column near the
// middle. Returns the column, or 0 to leave the line whole.
int split_column(const Piece & p) {
    const int w = p.w;
    std::vector<double> sum((size_t)w, 0.0);
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < w; ++x) sum[(size_t)x] += p.color[((size_t)y * w + x) * 3];
    constexpr int radius = 12; // sigma 3, cut at 4 sigma
    double kernel[2 * radius + 1], norm = 0;
    for (int i = -radius; i <= radius; ++i) norm += kernel[i + radius] = std::exp(-0.5 * i * i / 9.0);
    std::vector<int64_t> smooth((size_t)w);
    for (int x = 0; x < w; ++x) {
        double v = 0;
        for (int i = -radius; i <= radius; ++i) {
            int k = x + i;
            while (k < 0 || k >= w) k = k < 0 ? -k - 1 : 2 * w - k - 1;
            v += kernel[i + radius] / norm * sum[(size_t)k];
        }
        smooth[(size_t)x] = (int64_t)v;
    }
    std::vector<int> peaks;
    for (int x = 1; x < w - 1; ++x) {
        if (smooth[(size_t)x - 1] >= smooth[(size_t)x]) continue;
        int end = x + 1;
        while (end < w - 1 && smooth[(size_t)end] == smooth[(size_t)x]) ++end;
        if (smooth[(size_t)end] < smooth[(size_t)x]) {
            peaks.push_back((x + end - 1) / 2);
            x = end;
        }
    }
    if (peaks.size() <= 70) return 0;
    const int window = (int)(0.06 * w), lo = (int)(w / 2.0 - window), hi = (int)(w / 2.0 + window);
    int best = 0;
    for (int x : peaks)
        if (x > lo && x < hi && (!best || smooth[(size_t)x] > smooth[(size_t)best])) best = x;
    return best;
}

Piece slice(const Piece & p, int x0, int x1) {
    Piece out;
    out.w = x1 - x0;
    out.h = p.h;
    out.color.resize((size_t)out.w * out.h * 3);
    out.binary.resize((size_t)out.w * out.h);
    for (int y = 0; y < p.h; ++y) {
        std::memcpy(&out.color[(size_t)y * out.w * 3], &p.color[((size_t)y * p.w + x0) * 3], (size_t)out.w * 3);
        std::memcpy(&out.binary[(size_t)y * out.w], &p.binary[(size_t)y * p.w + x0], (size_t)out.w);
    }
    return out;
}

} // namespace

struct eynollah_ocr_context {
    eynollah::Model model;
    int height = 32, width = 512, classes = 0, hidden = 512, steps = 280;
    std::vector<std::string> vocab;
    ggml_tensor *input = nullptr, *output = nullptr;
    std::vector<ggml_tensor *> states;
    std::vector<float> in, raw, probs;
    int page_w = 0, page_h = 0;
    std::vector<uint8_t> page_bgr, page_binary;
    float baseline[4] = { 0, 0, 0, 0 };
    bool has_baseline = false;
    std::vector<float> outline, path; // of the last line, x,y pairs
    std::string text, error;

    ggml_tensor * lstm(const Lstm & l, ggml_tensor * x, bool reverse) {
        ggml_context * g = model.g;
        const int64_t T = x->ne[1], B = x->ne[2];
        // The input half of every gate at once: [4H, T, B].
        ggml_tensor * in_gates = ggml_add(g, ggml_mul_mat(g, l.input, x), l.bias);
        ggml_tensor * h = ggml_new_tensor_2d(g, GGML_TYPE_F32, hidden, B);
        ggml_set_input(h);
        states.push_back(h);
        ggml_tensor * c = h; // both states start at zero
        std::vector<ggml_tensor *> out((size_t)T);
        const size_t f = sizeof(float), H = (size_t)hidden;
        for (int64_t i = 0; i < T; ++i) {
            const int64_t t = reverse ? T - 1 - i : i;
            ggml_tensor * gates =
                ggml_view_2d(g, in_gates, 4 * hidden, B, in_gates->nb[2], (size_t)t * in_gates->nb[1]);
            gates = ggml_add(g, ggml_mul_mat(g, l.hidden, h), gates);
            const auto part = [&](size_t k) { return ggml_view_2d(g, gates, hidden, B, gates->nb[1], k * H * f); };
            // Keras gate order: input, forget, candidate, output.
            c = ggml_add(g, ggml_mul(g, ggml_sigmoid(g, part(1)), c),
                         ggml_mul(g, ggml_sigmoid(g, part(0)), ggml_tanh(g, part(2))));
            h = ggml_mul(g, ggml_sigmoid(g, part(3)), ggml_tanh(g, c));
            out[(size_t)t] = ggml_reshape_3d(g, h, hidden, 1, B);
        }
        while (out.size() > 1) { // balanced joins copy each step log T times, not T times
            std::vector<ggml_tensor *> half;
            for (size_t i = 0; i + 1 < out.size(); i += 2) half.push_back(ggml_concat(g, out[i], out[i + 1], 1));
            if (out.size() % 2) half.push_back(out.back());
            out.swap(half);
        }
        return out[0];
    }

    bool build() {
        static const int channels[] = { 64, 64, 128, 128, 256, 256, 512, 512 };
        ggml_context * g = model.g;
        const auto w = [&](const std::string & name, std::vector<int64_t> ne) {
            return model.weight(name, std::move(ne));
        };

        input = ggml_new_tensor_4d(g, GGML_TYPE_F32, 3, width, height, kViews);
        ggml_set_input(input);
        ggml_tensor * x = input;
        for (int i = 0; i < 8; ++i) {
            const std::string n = "conv." + std::to_string(i);
            x = i < 7 ? model.conv(n, x, channels[i], 3, 3, 1, 1) : model.conv(n, x, channels[i], 1, height / 2, 1, 0);
            if (!x) return false;
            x = ggml_relu(g, x);
            if (i == 1 || i == 3) x = model.max_pool(x, { 2, 1, 2, 1 });
            if (i == 5) x = model.max_pool(x, { 2, 2, 2, 2 });
        }
        const int64_t C = x->ne[0], T = x->ne[1]; // height 1
        ggml_tensor * sum = nullptr;
        for (int i = 0; i < 4; ++i) {
            const int64_t dim = i < 3 ? C : 2 * hidden;
            Lstm l[2];
            for (int d = 0; d < 2; ++d) {
                const std::string n = "lstm." + std::to_string(i) + (d ? ".bwd" : ".fwd");
                l[d] = { w(n + ".input.weight", { dim, 4 * hidden }), w(n + ".hidden.weight", { hidden, 4 * hidden }),
                         w(n + ".bias", { 4 * hidden }) };
                if (!l[d].input || !l[d].hidden || !l[d].bias) return false;
            }
            ggml_tensor * seq = sum;
            if (i < 3) {
                if (i) x = model.max_pool(x, { 2, 1, 2, 1 });
                seq = ggml_reshape_3d(g, x, C, x->ne[1], kViews);
            }
            ggml_tensor * y = ggml_concat(g, lstm(l[0], seq, false), lstm(l[1], seq, true), 0);
            if (i && i < 3) { // repeat each step 2 or 4 times
                const int64_t n = y->ne[1], r = T / n;
                y = ggml_reshape_4d(g, y, 2 * hidden, 1, n, kViews);
                y = ggml_repeat_4d(g, y, 2 * hidden, r, n, kViews);
                y = ggml_reshape_3d(g, y, 2 * hidden, T, kViews);
            }
            sum = i == 0 || i == 3 ? y : ggml_add(g, sum, y);
        }
        x = model.dense("steps", ggml_cont(g, ggml_permute(g, sum, 1, 0, 2, 3)), steps); // over time
        ggml_tensor * scale = w("norm.scale", { 2 * hidden });
        ggml_tensor * offset = w("norm.offset", { 2 * hidden });
        if (!x || !scale || !offset) return false;
        x = ggml_cont(g, ggml_permute(g, x, 1, 0, 2, 3)); // [2H, steps, B]
        x = model.dense("head", ggml_relu(g, ggml_add(g, ggml_mul(g, x, scale), offset)), classes);
        if (!x) return false;
        output = ggml_soft_max(g, x);
        return model.finish(output);
    }

    bool read(const Piece & p, std::string & out, float * conf) {
        // Scale to the model's height without interpolation and pad with white.
        const double ratio = height / (double)p.h;
        int nw = std::min((int)(ratio * p.w), width);
        if (nw == 0) nw = std::min(p.w, width);
        const auto xs = eynollah::nearest_index(p.w, nw), ys = eynollah::nearest_index(p.h, height);
        const size_t plane = (size_t)width * height;
        in.assign(plane * 3 * kViews, 1.0f);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < nw; ++x) {
                const size_t src = (size_t)ys[(size_t)y] * p.w + xs[(size_t)x], dst = (size_t)y * width + x;
                for (int c = 0; c < 3; ++c) {
                    in[dst * 3 + (size_t)c] = p.color[src * 3 + (size_t)c] / 255.0f;
                    in[(plane + dst) * 3 + (size_t)c] = p.binary[src] / 255.0f;
                }
            }
        ggml_backend_tensor_set(input, in.data(), 0, in.size() * sizeof(float));
        const std::vector<float> zero((size_t)hidden * kViews, 0.0f);
        for (ggml_tensor * s : states) ggml_backend_tensor_set(s, zero.data(), 0, zero.size() * sizeof(float));
        if (!model.compute()) {
            error = "graph computation failed";
            return false;
        }
        const size_t n = (size_t)steps * classes;
        raw.resize(n * kViews);
        ggml_backend_tensor_get(output, raw.data(), 0, raw.size() * sizeof(float));
        probs.resize(n);
        for (size_t i = 0; i < n; ++i) probs[i] = 0.5f * (raw[i] + raw[n + i]);
        float log_prob = 0;
        for (int id : beam_search(probs.data(), steps, classes, &log_prob))
            if (id > 0 && id < (int)vocab.size()) out += vocab[(size_t)id];
        *conf = std::exp(log_prob / (float)steps);
        return true;
    }
};

extern "C" eynollah_ocr_context * eynollah_ocr_init(const char * model_path, int n_threads) {
    if (!model_path || core_env::explicitly_off("CRISPEMBED_EYNOLLAH_OCR")) return nullptr;
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) return nullptr;
    auto ctx = std::make_unique<eynollah_ocr_context>();
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    ctx->height = (int)core_gguf::kv_u32(meta, "eynollah_ocr.input_height", 32);
    ctx->width = (int)core_gguf::kv_u32(meta, "eynollah_ocr.input_width", 512);
    ctx->classes = (int)core_gguf::kv_u32(meta, "eynollah_ocr.n_classes", 0);
    ctx->hidden = (int)core_gguf::kv_u32(meta, "eynollah_ocr.hidden", 512);
    ctx->steps = (int)core_gguf::kv_u32(meta, "eynollah_ocr.out_steps", 280);
    ctx->vocab = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    core_gguf::free_metadata(meta);
    const bool sane = arch == "eynollah_ocr" && ctx->height == 32 && ctx->width >= 64 && ctx->width <= 4096 &&
                      ctx->width % 32 == 0 && ctx->hidden > 0 && ctx->hidden <= 4096 && ctx->steps > 0 &&
                      ctx->steps <= 4096 && ctx->classes > 2 && (int)ctx->vocab.size() < ctx->classes;
    if (!sane) {
        fprintf(stderr, "eynollah_ocr: %s is not an Eynollah line OCR model (arch '%s')\n", model_path, arch.c_str());
        return nullptr;
    }
    if (!ctx->model.load(model_path, n_threads, "eynollah_ocr", 16384) || !ctx->build()) {
        fprintf(stderr, "eynollah_ocr: failed to load %s: %s\n", model_path, ctx->model.error.c_str());
        return nullptr;
    }
    return ctx.release();
}

extern "C" void eynollah_ocr_free(eynollah_ocr_context * ctx) {
    delete ctx;
}

extern "C" int eynollah_ocr_set_page(eynollah_ocr_context * ctx, const uint8_t * px, int w, int h, int channels) {
    if (!ctx) return 0;
    ctx->error.clear();
    if (!px || w <= 0 || h <= 0 || (channels != 1 && channels != 3 && channels != 4) || (int64_t)w * h > INT32_MAX) {
        ctx->error = "invalid image arguments";
        return 0;
    }
    const size_t n = (size_t)w * h;
    ctx->page_w = w;
    ctx->page_h = h;
    ctx->page_bgr.resize(n * 3);
    ctx->page_binary.resize(n);
    for (size_t i = 0; i < n; ++i) { // the model was trained on OpenCV's BGR order
        const uint8_t * p = px + i * (size_t)channels;
        for (int c = 0; c < 3; ++c) ctx->page_bgr[i * 3 + (size_t)c] = p[channels < 3 ? 0 : 2 - c];
        ctx->page_binary[i] = eynollah::gray_of(p, channels);
    }
    const uint8_t cut = core_cpu::otsu_threshold(ctx->page_binary.data(), (int)n);
    for (uint8_t & v : ctx->page_binary) v = v > cut ? 255 : 0;
    return 1;
}

// ink: 0 on paper of 255. height: mean height of the line's outline.
static bool fit_baseline(const std::vector<uint8_t> & ink, int w, int h, double height, float out[4]) {
    const int step = std::max(2, (int)(height / 8));
    std::vector<double> x, y; // the lowest ink in each strip
    for (int from = 0; from < w; from += step) {
        int low = -1;
        for (int row = h - 1; row >= 0 && low < 0; --row)
            for (int c = from; c < std::min(w, from + step) && low < 0; ++c)
                if (!ink[(size_t)row * w + c]) low = row;
        if (low < 0) continue;
        x.push_back(from + step / 2.0);
        y.push_back(low + 1);
    }
    if (x.empty()) return false;
    const auto median = [](std::vector<double> v) {
        std::nth_element(v.begin(), v.begin() + (long)(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    const bool sloped = w > 3 * height; // shorter pieces are taken as level
    double slope = 0;
    if (sloped) {
        std::vector<double> slopes; // between strips far apart
        for (size_t i = 0; i < x.size(); ++i)
            for (size_t j = i + 1; j < x.size(); ++j)
                if (x[j] - x[i] > 0.3 * w) slopes.push_back((y[j] - y[i]) / (x[j] - x[i]));
        if (!slopes.empty()) slope = median(std::move(slopes));
    }
    // The offset that most strips share. Descenders and high points lie elsewhere.
    std::vector<double> rest(x.size());
    for (size_t i = 0; i < x.size(); ++i) rest[i] = y[i] - slope * x[i];
    size_t most = 0;
    double offset = rest[0];
    for (double r : rest) {
        const size_t n = (size_t)std::count_if(rest.begin(), rest.end(),
                                               [&](double v) { return std::fabs(v - r) <= 0.06 * height; });
        if (n > most || (n == most && r < offset)) most = n, offset = r;
    }
    std::vector<double> near;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::fabs(rest[i] - offset) > 0.12 * height) continue;
        near.push_back(rest[i]);
        sx += x[i], sy += y[i], sxx += x[i] * x[i], sxy += x[i] * y[i];
    }
    const double n = (double)near.size(), spread = n * sxx - sx * sx;
    if (sloped && n >= 5 && spread > 0) {
        slope = (n * sxy - sx * sy) / spread;
        offset = (sy - slope * sx) / n;
    } else {
        offset = median(std::move(near));
    }
    out[0] = 0;
    out[1] = (float)std::clamp(offset, 0.0, (double)h);
    out[2] = (float)w;
    out[3] = (float)std::clamp(offset + slope * w, 0.0, (double)h);
    return true;
}

extern "C" int eynollah_ocr_baseline(const eynollah_ocr_context * ctx, float out[4]) {
    if (!ctx || !out || !ctx->has_baseline) return 0;
    std::copy(ctx->baseline, ctx->baseline + 4, out);
    return 1;
}

extern "C" int eynollah_ocr_baseline_path(eynollah_ocr_context * ctx, const float ** xy) {
    if (xy) *xy = nullptr;
    if (!ctx || !xy || !ctx->has_baseline) return 0;
    ctx->path = line_baseline::inside({ ctx->baseline, ctx->baseline + 4 }, ctx->outline);
    if (ctx->path.size() < 4) return 0;
    *xy = ctx->path.data();
    return (int)ctx->path.size() / 2;
}

extern "C" const char * eynollah_ocr_line(eynollah_ocr_context * ctx, const float * pts, int n, float * confidence) {
    if (!ctx) return nullptr;
    ctx->error.clear();
    ctx->text.clear();
    ctx->has_baseline = false;
    if (confidence) *confidence = 0;
    if (!pts || n < 3 || ctx->page_bgr.empty()) {
        ctx->error = ctx->page_bgr.empty() ? "no page set" : "a line needs at least three points";
        return nullptr;
    }
    ctx->outline.assign(pts, pts + 2 * (size_t)n);
    std::vector<double> px((size_t)n), py((size_t)n);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(pts[2 * i]) || !std::isfinite(pts[2 * i + 1])) {
            ctx->error = "invalid outline";
            return nullptr;
        }
        px[(size_t)i] = std::trunc(std::clamp(pts[2 * i], 0.0f, (float)(ctx->page_w - 1)));
        py[(size_t)i] = std::trunc(std::clamp(pts[2 * i + 1], 0.0f, (float)(ctx->page_h - 1)));
    }
    const int x0 = (int)*std::min_element(px.begin(), px.end()), x1 = (int)*std::max_element(px.begin(), px.end()) + 1;
    const int y0 = (int)*std::min_element(py.begin(), py.end()), y1 = (int)*std::max_element(py.begin(), py.end()) + 1;
    Piece line;
    line.w = x1 - x0;
    line.h = y1 - y0;
    line.color.assign((size_t)line.w * line.h * 3, 255);
    line.binary.assign((size_t)line.w * line.h, 255);
    // Even-odd fill with the outline itself included, row by row.
    std::vector<uint8_t> inside((size_t)line.w);
    std::vector<double> cross;
    size_t covered = 0;
    for (int y = 0; y < line.h; ++y) {
        const double gy = y + y0;
        std::fill(inside.begin(), inside.end(), 0);
        cross.clear();
        for (int i = 0, j = n - 1; i < n; j = i++) {
            const double ax = px[(size_t)j], ay = py[(size_t)j], bx = px[(size_t)i], by = py[(size_t)i];
            if ((ay <= gy) != (by <= gy)) cross.push_back(ax + (gy - ay) * (bx - ax) / (by - ay));
            // The part of this edge within half a pixel of the row.
            const double lo = std::max(std::min(ay, by), gy - 0.5), hi = std::min(std::max(ay, by), gy + 0.5);
            if (lo > hi) continue;
            const double ea = ay == by ? ax : ax + (lo - ay) * (bx - ax) / (by - ay);
            const double eb = ay == by ? bx : ax + (hi - ay) * (bx - ax) / (by - ay);
            const int from = (int)std::lround(std::min(ea, eb)) - x0, to = (int)std::lround(std::max(ea, eb)) - x0;
            for (int x = std::max(from, 0); x <= std::min(to, line.w - 1); ++x) inside[(size_t)x] = 1;
        }
        std::sort(cross.begin(), cross.end());
        for (size_t k = 0; k + 1 < cross.size(); k += 2)
            for (int x = std::max(0, (int)std::ceil(cross[k]) - x0);
                 x <= std::min(line.w - 1, (int)std::floor(cross[k + 1]) - x0); ++x)
                inside[(size_t)x] = 1;
        for (int x = 0; x < line.w; ++x) {
            if (!inside[(size_t)x]) continue;
            ++covered;
            const size_t src = (size_t)(y + y0) * ctx->page_w + (size_t)(x + x0), dst = (size_t)y * line.w + x;
            std::memcpy(&line.color[dst * 3], &ctx->page_bgr[src * 3], 3);
            line.binary[dst] = ctx->page_binary[src];
        }
    }
    if (fit_baseline(line.binary, line.w, line.h, (double)covered / line.w, ctx->baseline)) {
        for (int i = 0; i < 4; ++i) ctx->baseline[i] += (float)(i % 2 ? y0 : x0);
        ctx->has_baseline = true;
    }
    float conf = 0;
    const int cut = line.w * (double)ctx->height / line.h >= 750 ? split_column(line) : 0;
    if (cut > 0) {
        float second = 0;
        if (!ctx->read(slice(line, 0, cut), ctx->text, &conf)) return nullptr;
        ctx->text += ' ';
        if (!ctx->read(slice(line, cut, line.w), ctx->text, &second)) return nullptr;
        conf = 0.5f * (conf + second);
    } else if (!ctx->read(line, ctx->text, &conf)) {
        return nullptr;
    }
    if (confidence) *confidence = conf;
    return ctx->text.c_str();
}

extern "C" const char * eynollah_ocr_recognize(eynollah_ocr_context * ctx, const uint8_t * px, int w, int h,
                                               int channels, float * confidence) {
    if (!eynollah_ocr_set_page(ctx, px, w, h, channels)) return nullptr;
    const float r = (float)(w - 1), b = (float)(h - 1);
    const float box[] = { 0, 0, r, 0, r, b, 0, b };
    return eynollah_ocr_line(ctx, box, 4, confidence);
}

extern "C" const char * eynollah_ocr_last_error(const eynollah_ocr_context * ctx) {
    return ctx ? ctx->error.c_str() : "no context";
}

extern "C" const float * eynollah_ocr_probabilities(const eynollah_ocr_context * ctx, int * steps, int * classes) {
    if (!ctx || ctx->probs.empty()) return nullptr;
    if (steps) *steps = ctx->steps;
    if (classes) *classes = ctx->classes;
    return ctx->probs.data();
}
