// Eynollah page segmentation (Qurator / Staatsbibliothek zu Berlin).
//
// A ResNet50 encoder, a small transformer on its last stage and a U-Net decoder label
// each pixel of a tile. Tiles overlap by a tenth of their size on each side and are
// blended with a sigmoid ramp. One class marks the boundary between neighbours; its
// thinned centre line keeps touching text lines apart. Follows vit_resnet50_unet and
// do_prediction_new_concept in Eynollah.
#include "eynollah_seg.h"

#include "eynollah_common.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

constexpr float kBoundaryThreshold = 0.1f;

// Thinning as in scikit-image's skeletonize(), a variant of Zhang and Suen's method. The
// table gives, for each pattern of the eight neighbours clockwise from the north-west,
// the pass in which a pixel goes: 1 first, 2 second, 3 both, 0 never.
constexpr char kThin[] = "0001001300311013000000002020303300000000300000000000000020003022"
                         "0000000000000000000000000000000020000000200020003000000030003020"
                         "0031001300000001000000000000000131000000000000002000000000000000"
                         "2313001300000001000000000000000023010001000000003301000022002000";

void thin(std::vector<uint8_t> & m, int w, int h) {
    static const int dx[8] = { -1, 0, 1, 1, 1, 0, -1, -1 }, dy[8] = { -1, -1, -1, 0, 1, 1, 1, 0 };
    std::vector<size_t> on, drop;
    for (size_t i = 0; i < m.size(); ++i)
        if (m[i]) on.push_back(i);
    for (bool changed = true; changed;) {
        changed = false;
        for (int pass = 1; pass <= 2; ++pass) {
            drop.clear();
            size_t keep = 0;
            for (size_t i : on) {
                const int x = (int)(i % (size_t)w), y = (int)(i / (size_t)w);
                int code = 0;
                for (int k = 0; k < 8; ++k) {
                    const int nx = x + dx[k], ny = y + dy[k];
                    if (nx >= 0 && ny >= 0 && nx < w && ny < h && m[(size_t)ny * w + nx]) code |= 1 << k;
                }
                if ((kThin[code] - '0') & pass)
                    drop.push_back(i);
                else
                    on[keep++] = i;
            }
            on.resize(keep);
            for (size_t i : drop) m[i] = 0;
            changed = changed || !drop.empty();
        }
    }
}

struct Component {
    std::vector<std::array<float, 2>> outline; // pixel (x, y) covers x..x+1, y..y+1
    double area = 0, score = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

// Outer borders of the 8-connected components of label == wanted.
std::vector<Component> components(const std::vector<uint8_t> & label, const std::vector<float> & score, int w, int h,
                                  uint8_t wanted) {
    std::vector<int> id((size_t)w * h, 0);
    std::vector<Component> out;
    std::vector<size_t> stack;
    static const int dx[8] = { 1, 1, 0, -1, -1, -1, 0, 1 }, dy[8] = { 0, 1, 1, 1, 0, -1, -1, -1 };
    for (size_t start = 0; start < label.size(); ++start) {
        if (label[start] != wanted || id[start]) continue;
        const int me = (int)out.size() + 1;
        Component c;
        c.x0 = w, c.y0 = h, c.x1 = c.y1 = -1;
        size_t pixels = 0;
        stack.assign(1, start);
        id[start] = me;
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            const int x = (int)(i % (size_t)w), y = (int)(i / (size_t)w);
            c.x0 = std::min(c.x0, x), c.x1 = std::max(c.x1, x);
            c.y0 = std::min(c.y0, y), c.y1 = std::max(c.y1, y);
            c.score += score[(size_t)wanted * label.size() + i];
            ++pixels;
            for (int k = 0; k < 8; ++k) {
                const int nx = x + dx[k], ny = y + dy[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const size_t j = (size_t)ny * w + nx;
                if (label[j] == wanted && !id[j]) {
                    id[j] = me;
                    stack.push_back(j);
                }
            }
        }
        c.score /= (double)pixels;
        // Walk clockwise along the pixel edges with the component on the right, and join the
        // middles of the edges. Unlike a line through pixel centres, this never touches
        // itself where the component is one pixel wide.
        const int sx = (int)(start % (size_t)w), sy = (int)(start / (size_t)w);
        const auto mine = [&](int x, int y) {
            return x >= 0 && y >= 0 && x < w && y < h && id[(size_t)y * w + x] == me;
        };
        static const int ex[4] = { 1, 0, -1, 0 }, ey[4] = { 0, 1, 0, -1 };   // direction
        static const int rx[4] = { 0, -1, -1, 0 }, ry[4] = { 0, 0, -1, -1 }; // pixel ahead right
        static const int lx[4] = { 0, 0, -1, -1 }, ly[4] = { -1, 0, 0, -1 }; // pixel ahead left
        int x = sx, y = sy, dir = 0;
        std::vector<std::array<float, 2>> pts;
        do {
            pts.push_back({ x + 0.5f * ex[dir], y + 0.5f * ey[dir] });
            x += ex[dir], y += ey[dir];
            if (mine(x + lx[dir], y + ly[dir]))
                dir = (dir + 3) & 3;
            else if (!mine(x + rx[dir], y + ry[dir]))
                dir = (dir + 1) & 3;
        } while (x != sx || y != sy || dir != 0);
        for (size_t i = 0, n = pts.size(); i < n; ++i) {
            const auto &p = pts[(i + n - 1) % n], &q = pts[i], &r = pts[(i + 1) % n];
            c.area += 0.5 * ((double)p[0] * q[1] - (double)q[0] * p[1]);
            if ((q[0] - p[0]) * (r[1] - q[1]) != (q[1] - p[1]) * (r[0] - q[0])) c.outline.push_back(q); // a corner
        }
        // As OpenCV measures it, through the centres of the border pixels.
        c.area = std::fabs(c.area) - 0.5 * (double)pts.size() + 1.5;
        out.push_back(std::move(c));
    }
    return out;
}

} // namespace

struct eynollah_seg_context {
    eynollah::Model model;
    int tile_h = 0, tile_w = 0, classes = 0, layers = 0, heads = 6;
    std::string role, error, json;
    std::vector<eynollah_seg_line> lines;
    std::vector<std::vector<float>> points;
    std::vector<std::string> names;
    ggml_tensor *input = nullptr, *output = nullptr;
    std::vector<uint8_t> label;
    std::vector<float> score; // [classes, h, w]
    int out_w = 0, out_h = 0;

    ggml_tensor * norm(const std::string & name, ggml_tensor * x) {
        ggml_tensor * s = model.weight(name + ".scale", { x->ne[0] });
        ggml_tensor * b = model.weight(name + ".bias", { x->ne[0] });
        ggml_context * g = model.g;
        return s && b ? ggml_add(g, ggml_mul(g, ggml_norm(g, x, 1e-6f), s), b) : nullptr;
    }

    bool build() {
        ggml_context * g = model.g;
        const auto relu = [&](ggml_tensor * x) { return x ? ggml_relu(g, x) : nullptr; };
        input = ggml_new_tensor_4d(g, GGML_TYPE_F32, 3, tile_w, tile_h, 1);
        ggml_set_input(input);

        ggml_tensor * skip[4];
        ggml_tensor * x = model.conv("enc.conv1", input, 64, 7, 7, 2, 3);
        ggml_tensor * scale = model.weight("enc.bn1.scale", { 64 });
        ggml_tensor * offset = model.weight("enc.bn1.offset", { 64 });
        if (!x || !scale || !offset) return false;
        skip[0] = x; // before the norm, as trained
        x = model.max_pool(ggml_relu(g, ggml_add(g, ggml_mul(g, x, scale), offset)), { 3, 3, 2, 2 });
        static const int blocks[] = { 3, 4, 6, 3 };
        for (int s = 0; s < 4; ++s) {
            const int mid = 64 << s;
            for (int b = 0; b < blocks[s]; ++b) {
                const std::string n = "enc." + std::to_string(s + 2) + (char)('a' + b) + ".";
                const int stride = b == 0 && s > 0 ? 2 : 1;
                ggml_tensor * y = relu(model.conv(n + "2a", x, mid, 1, 1, stride, 0));
                y = relu(model.conv(n + "2b", y, mid, 3, 3, 1, 1));
                y = model.conv(n + "2c", y, 4 * mid, 1, 1, 1, 0);
                if (b == 0) x = model.conv(n + "1", x, 4 * mid, 1, 1, stride, 0);
                if (!x || !y) return false;
                x = ggml_relu(g, ggml_add(g, y, x));
            }
            if (s < 3) skip[s + 1] = x;
        }
        // One row and column of zeros at the top and left of the second skip.
        skip[1] = ggml_pad_ext(g, skip[1], 0, 0, 1, 0, 1, 0, 0, 0);

        const int64_t tw = x->ne[1], th = x->ne[2], n = tw * th;
        const int dim = 64, head = 64;
        x = model.dense("vit.patch", ggml_reshape_2d(g, x, x->ne[0], n), dim);
        ggml_tensor * pos = model.weight("vit.pos", { dim, n });
        if (!x || !pos) return false;
        x = ggml_add(g, x, pos);
        for (int i = 0; i < layers; ++i) {
            const std::string p = "vit." + std::to_string(i) + ".";
            ggml_tensor * y = norm(p + "norm1", x);
            const auto split = [&](const char * part) -> ggml_tensor * {
                ggml_tensor * t = model.dense(p + part, y, (int64_t)heads * head);
                return t ? ggml_permute(g, ggml_reshape_3d(g, t, head, heads, n), 0, 2, 1, 3) : nullptr;
            };
            ggml_tensor *q = split("query"), *k = split("key"), *v = split("value");
            if (!q || !k || !v) return false;
            ggml_tensor * att = ggml_soft_max(g, ggml_scale(g, ggml_mul_mat(g, k, q), 1.0f / std::sqrt((float)head)));
            y = ggml_mul_mat(g, ggml_cont(g, ggml_permute(g, v, 1, 0, 2, 3)), att); // [head, tokens, heads]
            y = ggml_cont_2d(g, ggml_permute(g, y, 0, 2, 1, 3), (int64_t)heads * head, n);
            y = model.dense(p + "attention_output", y, dim);
            if (!y) return false;
            x = ggml_add(g, y, x);
            y = norm(p + "norm2", x);
            y = model.dense(p + "fc1", y, 2 * dim);
            y = y ? model.dense(p + "fc2", ggml_gelu_erf(g, y), dim) : nullptr;
            if (!y) return false;
            x = ggml_add(g, ggml_gelu_erf(g, y), x);
        }
        x = relu(model.conv("dec.0", ggml_reshape_3d(g, x, dim, tw, th), 1024, 1, 1, 1, 0));
        static const int width[] = { 512, 256, 128, 64, 32 };
        for (int i = 0; i < 5; ++i) {
            if (!x) return false;
            x = ggml_concat(g, model.upsample2(x), i < 4 ? skip[3 - i] : input, 0);
            x = relu(model.conv("dec." + std::to_string(i + 1), x, width[i], 3, 3, 1, 1));
        }
        output = model.conv("dec.6", x, classes, 1, 1, 1, 0);
        return output && model.finish(output);
    }

    bool run(const uint8_t * px, int w, int h, int channels, int work) {
        error.clear();
        if (!px || w <= 0 || h <= 0 || (channels != 1 && channels != 3 && channels != 4) || work < 0 || work > 16384) {
            error = "invalid image arguments";
            return false;
        }
        const int want_w = work ? work : 1000;
        const int64_t want_h = (int64_t)want_w * h / w;
        if (want_h < 1 || want_h > 65536) {
            error = "unsupported page proportions";
            return false;
        }
        // The region model sees a page of one or two columns whole, squeezed into one tile.
        const bool whole = role == "regions" && work == 0;
        const int pw = whole ? tile_w : std::max(want_w, tile_w), ph = whole ? tile_h : std::max((int)want_h, tile_h);
        // Eynollah scales twice without interpolation: to the working size, then to one tile.
        const auto xs0 = eynollah::nearest_index(w, want_w), ys0 = eynollah::nearest_index(h, (int)want_h);
        const auto xs1 = eynollah::nearest_index(want_w, pw), ys1 = eynollah::nearest_index((int)want_h, ph);
        float level[256];
        for (int i = 0; i < 256; ++i) level[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(i / 255.0f)); // half precision
        const size_t area = (size_t)pw * ph, tile = (size_t)tile_w * tile_h;
        std::vector<float> page(area * 3), in(tile * 3), raw(tile * (size_t)classes);
        for (int y = 0; y < ph; ++y)
            for (int x = 0; x < pw; ++x) {
                const uint8_t * p =
                    px + ((size_t)ys0[(size_t)ys1[(size_t)y]] * w + xs0[(size_t)xs1[(size_t)x]]) * (size_t)channels;
                for (int c = 0; c < 3; ++c) // OpenCV's BGR order
                    page[((size_t)y * pw + x) * 3 + (size_t)c] = level[p[channels < 3 ? 0 : 2 - c]];
            }
        score.assign(area * (size_t)classes, 0.0f);

        int margin = (int)(0.1 * tile_h);
        if (2 * margin > 0.5 * tile_w) margin = tile_w / 4;
        if (2 * margin > 0.5 * tile_h) margin = tile_h / 4;
        std::vector<double> ramp((size_t)(2 * margin));
        for (int i = 0; i < 2 * margin; ++i) ramp[(size_t)i] = 1 / (1 + std::exp(5.0 - 5.0 * i / margin));
        const int mid_w = tile_w - 2 * margin, mid_h = tile_h - 2 * margin;
        const int nx = (int)std::ceil((pw - 2.0 * margin) / mid_w), ny = (int)std::ceil((ph - 2.0 * margin) / mid_h);
        const auto fade = [&](int size, int cut, bool before, bool after) {
            std::vector<double> a((size_t)(size - cut), 1.0);
            for (int i = 0; i < 2 * margin; ++i) {
                if (before && (size_t)i < a.size()) a[(size_t)i] = ramp[(size_t)i];
                const int64_t end = (int64_t)a.size() - 2 * margin + i;
                if (after && end >= 0) a[(size_t)end] = 1 - ramp[(size_t)i];
            }
            return a;
        };
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j) {
                const int over_x = std::max(0, i * mid_w + tile_w - pw), over_y = std::max(0, j * mid_h + tile_h - ph);
                const int x0 = i * mid_w - over_x, y0 = j * mid_h - over_y;
                for (int y = 0; y < tile_h; ++y)
                    std::memcpy(&in[(size_t)y * tile_w * 3], &page[((size_t)(y0 + y) * pw + x0) * 3],
                                (size_t)tile_w * 3 * sizeof(float));
                ggml_backend_tensor_set(input, in.data(), 0, in.size() * sizeof(float));
                if (!model.compute()) {
                    error = "graph computation failed";
                    return false;
                }
                ggml_backend_tensor_get(output, raw.data(), 0, raw.size() * sizeof(float));
                const auto ax = fade(tile_w, over_x, margin && i > 0, margin && i < nx - 1);
                const auto ay = fade(tile_h, over_y, margin && j > 0, margin && j < ny - 1);
                std::vector<float> e((size_t)classes);
                for (int y = over_y; y < tile_h; ++y)
                    for (int x = over_x; x < tile_w; ++x) {
                        const size_t src = (size_t)y * tile_w + x, dst = (size_t)(y0 + y) * pw + (size_t)(x0 + x);
                        const float * at = &raw[src * (size_t)classes];
                        float top = -INFINITY, sum = 0;
                        for (int c = 0; c < classes; ++c) top = std::max(top, at[c]);
                        for (int c = 0; c < classes; ++c) sum += e[(size_t)c] = std::exp(at[c] - top);
                        const float f = (float)(ay[(size_t)(y - over_y)] * ax[(size_t)(x - over_x)]) / sum;
                        for (int c = 0; c < classes; ++c) score[(size_t)c * area + dst] += e[(size_t)c] * f;
                    }
            }

        return classify(whole ? want_w : pw, whole ? (int)want_h : ph, pw, ph);
    }

    // Labels at w x h from scores at sw x sh.
    bool classify(int w, int h, int sw, int sh) {
        const size_t area = (size_t)w * h;
        if (w != sw || h != sh) {
            const auto xs = eynollah::nearest_index(sw, w), ys = eynollah::nearest_index(sh, h);
            std::vector<float> big(area * (size_t)classes);
            for (int c = 0; c < classes; ++c)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        big[(size_t)c * area + (size_t)y * w + x] =
                            score[((size_t)c * sh + ys[(size_t)y]) * sw + xs[(size_t)x]];
            score.swap(big);
        }
        label.resize(area);
        for (size_t i = 0; i < area; ++i) {
            int best = 0;
            for (int c = 1; c < classes; ++c)
                if (score[(size_t)c * area + i] > score[(size_t)best * area + i]) best = c;
            label[i] = (uint8_t)best;
        }
        const auto index = [&](const char * name) {
            return (int)(std::find(names.begin(), names.end(), name) - names.begin());
        };
        const int boundary = index("boundary"), separator = index("separator");
        if (boundary < classes) {
            std::vector<uint8_t> line(area);
            for (size_t i = 0; i < area; ++i) line[i] = score[(size_t)boundary * area + i] >= kBoundaryThreshold;
            if (std::find(line.begin(), line.end(), 1) != line.end()) {
                thin(line, w, h);
                for (size_t i = 0; i < area; ++i)
                    if (label[i] == boundary) label[i] = 0;
                std::vector<uint8_t> kept = label;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        if (!line[(size_t)y * w + x]) continue;
                        for (int v = std::max(0, y - 1); v <= std::min(h - 1, y + 1); ++v)
                            for (int u = std::max(0, x - 1); u <= std::min(w - 1, x + 1); ++u)
                                if (kept[(size_t)v * w + u] != separator) label[(size_t)v * w + u] = (uint8_t)boundary;
                    }
            }
        }
        out_w = w;
        out_h = h;
        return true;
    }
};

extern "C" eynollah_seg_context * eynollah_seg_init(const char * model_path, int n_threads) {
    if (!model_path || core_env::explicitly_off("CRISPEMBED_EYNOLLAH_SEG")) return nullptr;
    gguf_context * meta = core_gguf::open_metadata(model_path);
    if (!meta) return nullptr;
    auto ctx = std::make_unique<eynollah_seg_context>();
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    ctx->tile_h = (int)core_gguf::kv_u32(meta, "eynollah_seg.input_height", 0);
    ctx->tile_w = (int)core_gguf::kv_u32(meta, "eynollah_seg.input_width", 0);
    ctx->classes = (int)core_gguf::kv_u32(meta, "eynollah_seg.n_classes", 0);
    ctx->layers = (int)core_gguf::kv_u32(meta, "eynollah_seg.n_layer", 0);
    ctx->heads = (int)core_gguf::kv_u32(meta, "eynollah_seg.n_head", 6);
    ctx->role = core_gguf::kv_str(meta, "eynollah_seg.role", "custom");
    ctx->names = core_gguf::kv_str_array(meta, "eynollah_seg.classes");
    core_gguf::free_metadata(meta);
    const auto tile_ok = [](int v) { return v >= 64 && v <= 4096 && v % 32 == 0; };
    const bool sane = arch == "eynollah_seg" && tile_ok(ctx->tile_h) && tile_ok(ctx->tile_w) && ctx->classes >= 2 &&
                      ctx->classes <= 64 && ctx->layers >= 0 && ctx->layers <= 64 && ctx->heads > 0 &&
                      ctx->heads <= 64 && (int)ctx->names.size() == ctx->classes;
    if (!sane) {
        fprintf(stderr, "eynollah_seg: %s is not an Eynollah segmentation model (arch '%s')\n", model_path,
                arch.c_str());
        return nullptr;
    }
    if (!ctx->model.load(model_path, n_threads, "eynollah_seg", 2048) || !ctx->build()) {
        fprintf(stderr, "eynollah_seg: failed to load %s: %s\n", model_path, ctx->model.error.c_str());
        return nullptr;
    }
    return ctx.release();
}

extern "C" void eynollah_seg_free(eynollah_seg_context * ctx) {
    delete ctx;
}

extern "C" const char * eynollah_seg_role(const eynollah_seg_context * ctx) {
    return ctx ? ctx->role.c_str() : "";
}

extern "C" int eynollah_seg_n_classes(const eynollah_seg_context * ctx) {
    return ctx ? ctx->classes : 0;
}

extern "C" const char * eynollah_seg_class_name(const eynollah_seg_context * ctx, int index) {
    return ctx && index >= 0 && index < ctx->classes ? ctx->names[(size_t)index].c_str() : nullptr;
}

extern "C" const uint8_t * eynollah_seg_labels(eynollah_seg_context * ctx, const uint8_t * px, int w, int h,
                                               int channels, int work_width, int * out_w, int * out_h) {
    if (!ctx || !ctx->run(px, w, h, channels, work_width)) return nullptr;
    if (out_w) *out_w = ctx->out_w;
    if (out_h) *out_h = ctx->out_h;
    return ctx->label.data();
}

// Text width of the page over the width of its typical line, weighted by line width so
// that short lines and page numbers do not count.
static int count_columns(const std::vector<eynollah_seg_line> & lines) {
    if (lines.empty()) return 1;
    std::vector<float> left, right, width;
    double total = 0;
    for (const auto & l : lines) {
        left.push_back(l.x0);
        right.push_back(l.x1);
        width.push_back(l.x1 - l.x0);
        total += width.back();
    }
    std::sort(left.begin(), left.end());
    std::sort(right.begin(), right.end());
    std::sort(width.begin(), width.end());
    const size_t edge = lines.size() / 20;
    double sum = 0;
    size_t k = 0;
    while (k + 1 < width.size() && (sum += width[k]) < total / 2) ++k;
    const float extent = right[right.size() - 1 - edge] - left[edge];
    return std::clamp((int)std::lround(extent / std::max(width[k], 1.0f)), 1, 6);
}

extern "C" const eynollah_seg_line * eynollah_seg_find_lines(eynollah_seg_context * ctx, const uint8_t * px, int w,
                                                             int h, int channels, int work_width, int * n_lines) {
    if (n_lines) *n_lines = -1;
    if (!ctx || !n_lines) return nullptr;
    if (ctx->role != "textline") {
        ctx->error = "this model does not find text lines";
        return nullptr;
    }
    static const int widths[] = { 1000, 1500, 2000, 2500, 3000, 4000 };
    const char * env = std::getenv("CRISPEMBED_EYNOLLAH_COLUMNS");
    const int fixed = env ? std::atoi(env) : 0;
    const bool search = work_width == 0 && (fixed < 1 || fixed > 6);
    if (work_width == 0) work_width = widths[search ? 0 : fixed - 1];
    for (;;) {
        if (!ctx->run(px, w, h, channels, work_width)) return nullptr;
        auto found = components(ctx->label, ctx->score, ctx->out_w, ctx->out_h, 1);
        const double smallest = 3e-5 * ctx->out_w * ctx->out_h;
        const float fx = (float)w / ctx->out_w, fy = (float)h / ctx->out_h;
        std::stable_sort(found.begin(), found.end(),
                         [](const Component & a, const Component & b) { return a.y0 + a.y1 < b.y0 + b.y1; });
        ctx->lines.clear();
        ctx->points.clear();
        for (const Component & c : found) {
            if (c.area < smallest || c.outline.size() < 3) continue;
            std::vector<float> p;
            for (const auto & o : c.outline) {
                p.push_back(o[0] * fx);
                p.push_back(o[1] * fy);
            }
            ctx->points.push_back(std::move(p));
            ctx->lines.push_back({ ctx->points.back().data(), (int)c.outline.size(), c.x0 * fx, c.y0 * fy,
                                   (c.x1 + 1) * fx, (c.y1 + 1) * fy, (float)c.score });
        }
        const int columns = search && work_width == widths[0] ? count_columns(ctx->lines) : 1;
        if (columns == 1) break;
        work_width = widths[columns - 1];
    }
    *n_lines = (int)ctx->lines.size();
    return ctx->lines.data();
}

extern "C" const char * eynollah_seg_lines(eynollah_seg_context * ctx, const uint8_t * px, int w, int h, int channels,
                                           int work_width) {
    int n = 0;
    const eynollah_seg_line * lines = eynollah_seg_find_lines(ctx, px, w, h, channels, work_width, &n);
    if (n < 0) return nullptr;
    char buf[160];
    snprintf(buf, sizeof(buf), "{\"width\":%d,\"height\":%d,\"lines\":[", w, h);
    ctx->json = buf;
    for (int i = 0; i < n; ++i) {
        const eynollah_seg_line & l = lines[i];
        snprintf(buf, sizeof(buf), "%s{\"id\":\"l%d\",\"score\":%.4f,\"bbox\":[%.1f,%.1f,%.1f,%.1f],\"boundary\":[",
                 i ? "," : "", i, l.score, l.x0, l.y0, l.x1, l.y1);
        ctx->json += buf;
        for (int k = 0; k < l.n_points; ++k) {
            snprintf(buf, sizeof(buf), "%s[%.1f,%.1f]", k ? "," : "", l.boundary[k * 2], l.boundary[k * 2 + 1]);
            ctx->json += buf;
        }
        ctx->json += "]}";
    }
    ctx->json += "]}";
    return ctx->json.c_str();
}

extern "C" const char * eynollah_seg_last_error(const eynollah_seg_context * ctx) {
    return ctx ? ctx->error.c_str() : "no context";
}

extern "C" const float * eynollah_seg_scores(const eynollah_seg_context * ctx, int * classes, int * h, int * w) {
    if (!ctx || ctx->score.empty()) return nullptr;
    if (classes) *classes = ctx->classes;
    if (h) *h = ctx->out_h;
    if (w) *w = ctx->out_w;
    return ctx->score.data();
}
