#include "salamanca_canine.h"
#include "core/gguf_loader.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace salamanca_canine {
namespace {
constexpr int hidden = 768;
constexpr int heads = 12;
constexpr int depth = hidden / heads;
constexpr int intermediate = 3072;
constexpr int downsample = 4;
constexpr int molecule_count = sequence / downsample;
constexpr int shard_count = 8;
constexpr int shard_width = hidden / shard_count;
constexpr int bucket_count = 16384;
constexpr int window = 40;
constexpr int cls = 0xe000;
constexpr int sep = 0xe001;
constexpr int boundary = 0x21b5;
constexpr int primes[shard_count] = { 31, 43, 59, 61, 73, 97, 103, 113 };
constexpr char source_sha256[] = "6fecd146edea5865f484cb6c5ced7c7083daa275bbf1e2ea569688487c6dd50a";
constexpr float blocked = std::numeric_limits<float>::lowest();

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

bool valid_codepoint(int32_t cp) {
    return cp > 0 && cp <= 0x10ffff && !(0xd800 <= cp && cp <= 0xdfff) &&
           !(0xe000 <= cp && cp <= 0xe004) && cp != '\n' && cp != '\r' && cp != boundary;
}

bool space(int32_t cp) {
    return (0x09 <= cp && cp <= 0x0d) || (0x1c <= cp && cp <= 0x20) || cp == 0x85 || cp == 0xa0 ||
           cp == 0x1680 || (0x2000 <= cp && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

bool codepoints(const std::string & text, std::vector<int32_t> & output) {
    bool has_text = false;
    for (size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        int32_t cp = first;
        int following = 0;
        if (first < 0x80) {
            following = 0;
        } else if (first >= 0xc2 && first <= 0xdf) {
            cp &= 0x1f;
            following = 1;
        } else if (first >= 0xe0 && first <= 0xef) {
            cp &= 0x0f;
            following = 2;
        } else if (first >= 0xf0 && first <= 0xf4) {
            cp &= 0x07;
            following = 3;
        } else {
            return false;
        }
        if (text.size() - i < size_t(following)) return false;
        const int32_t minima[] = { 0, 0x80, 0x800, 0x10000 };
        for (int j = 0; j < following; ++j) {
            const auto part = static_cast<unsigned char>(text[i++]);
            if ((part & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (part & 0x3f);
        }
        if (cp < minima[following] || !valid_codepoint(cp)) return false;
        has_text |= !space(cp);
        output.push_back(cp);
    }
    return has_text;
}

struct Graph {
    ggml_context * context = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_cgraph * computation = nullptr;
    std::array<ggml_tensor *, shard_count> hashed{};
    ggml_tensor * positions = nullptr;
    ggml_tensor * char_mask = nullptr;
    ggml_tensor * molecule_mask = nullptr;
    ggml_tensor * upsample = nullptr;
    ggml_tensor * logit = nullptr;
    std::vector<std::pair<std::string, ggml_tensor *>> stages;

    ~Graph() {
        if (allocator) ggml_gallocr_free(allocator);
        if (context) ggml_free(context);
    }
};
} // namespace

struct model {
    ggml_backend_t backend = nullptr;
    core_gguf::WeightLoad weights;
    std::unique_ptr<Graph> production;
    std::unique_ptr<Graph> diagnostic;

    ~model() {
        production.reset();
        diagnostic.reset();
        core_gguf::free_weights(weights);
        if (backend) ggml_backend_free(backend);
    }

    ggml_tensor * weight(const std::string & name, int64_t columns, int64_t rows = 1) const {
        auto found = weights.tensors.find(name);
        if (found == weights.tensors.end()) throw std::runtime_error("Missing tensor " + name);
        auto * result = found->second;
        if (result->ne[0] != columns || result->ne[1] != rows ||
            result->ne[2] != 1 || result->ne[3] != 1 ||
            (rows == 1 && result->type != GGML_TYPE_F32)) {
            throw std::runtime_error("Unexpected shape or scalar precision for " + name);
        }
        return result;
    }
};

namespace {
std::unique_ptr<Graph> build(model & loaded, bool capture) {
    auto graph = std::make_unique<Graph>();
    constexpr size_t capacity = 4096;
    graph->context = ggml_init({ ggml_tensor_overhead() * capacity +
                                ggml_graph_overhead_custom(capacity, false), nullptr, true });
    require(graph->context != nullptr, "Unable to allocate CANINE graph");
    auto * g = graph->context;
    graph->computation = ggml_new_graph_custom(g, capacity, false);

    auto input = [&](ggml_type type, int width) {
        auto * t = ggml_new_tensor_1d(g, type, width);
        ggml_set_input(t);
        return t;
    };
    auto stage = [&](const std::string & name, ggml_tensor * t) {
        if (capture) {
            ggml_set_output(t);
            graph->stages.emplace_back(name, t);
        }
        return t;
    };
    auto linear = [&](ggml_tensor * x, const std::string & name, int width) {
        auto * y = ggml_mul_mat(g, loaded.weight(name + ".weight", x->ne[0], width), x);
        return ggml_add(g, y, loaded.weight(name + ".bias", width));
    };
    auto norm = [&](ggml_tensor * x, const std::string & name) {
        auto * normalized = ggml_norm(g, x, 1e-12f);
        return ggml_add(g, ggml_mul(g, normalized, loaded.weight(name + ".weight", hidden)),
                        loaded.weight(name + ".bias", hidden));
    };
    auto view = [&](ggml_tensor * x, int length) {
        return ggml_view_2d(g, x, hidden, length, x->nb[1], 0);
    };
    auto block = [&](ggml_tensor * x, ggml_tensor * mask, const std::string & name, bool cls_only) {
        const int count = int(x->ne[1]);
        auto * residual = cls_only ? view(x, 1) : x;
        auto head_view = [&](ggml_tensor * tensor, int length) {
            return ggml_reshape_3d(g, ggml_cont(g, tensor), depth, heads, length);
        };
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (cls_only) {
            q = head_view(linear(residual, name + ".query", hidden), 1);
            k = head_view(linear(x, name + ".key", hidden), count);
            v = head_view(linear(x, name + ".value", hidden), count);
        } else {
            auto * qkv = linear(x, name + ".qkv", 3 * hidden);
            auto split = [&](int part) {
                return head_view(ggml_view_2d(g, qkv, hidden, count, qkv->nb[1],
                                             part * hidden * ggml_element_size(qkv)), count);
            };
            q = split(0);
            k = split(1);
            v = split(2);
        }
        q = ggml_permute(g, q, 0, 2, 1, 3); // [depth, query positions, heads]
        k = ggml_permute(g, k, 0, 2, 1, 3);
        v = ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)); // [key positions, depth, heads]
        auto * score = ggml_scale(g, ggml_mul_mat(g, k, q), 1.0f / std::sqrt(float(depth)));
        auto * attended = ggml_mul_mat(g, v, ggml_soft_max(g, ggml_add(g, score, mask)));
        attended = ggml_cont(g, ggml_permute(g, attended, 0, 2, 1, 3));
        attended = ggml_reshape_2d(g, attended, hidden, residual->ne[1]);
        auto * attn = norm(ggml_add(g, residual, linear(attended, name + ".attn_out", hidden)),
                          name + ".attn_norm");
        auto * ffn = ggml_gelu_erf(g, linear(attn, name + ".ffn_in", intermediate));
        return stage(name, norm(ggml_add(g, attn, linear(ffn, name + ".ffn_out", hidden)), name + ".ffn_norm"));
    };

    std::array<ggml_tensor *, shard_count> shards;
    for (int i = 0; i < shard_count; ++i) {
        graph->hashed[i] = input(GGML_TYPE_I32, sequence);
        shards[i] = ggml_get_rows(g, loaded.weight("embedding.hash." + std::to_string(i), shard_width, bucket_count),
                                  graph->hashed[i]);
    }
    for (int stride = 1; stride < shard_count; stride *= 2) {
        for (int i = 0; i < shard_count; i += 2 * stride) {
            shards[i] = ggml_concat(g, shards[i], shards[i + stride], 0);
        }
    }
    graph->char_mask = input(GGML_TYPE_F32, sequence);
    graph->molecule_mask = input(GGML_TYPE_F32, molecule_count);
    graph->upsample = input(GGML_TYPE_I32, sequence);
    graph->positions = input(GGML_TYPE_I32, sequence);
    auto * embedded = ggml_add(g, shards[0], loaded.weight("embedding.type", hidden));
    embedded = ggml_add(g, embedded, ggml_get_rows(
        g, loaded.weight("embedding.position", hidden, sequence), graph->positions));
    embedded = stage("embedding", norm(embedded, "embedding.norm"));
    auto * initial = block(embedded, graph->char_mask, "initial", false);

    // Nonoverlapping frames are contiguous. The converter packs the source
    // convolution weights in [position, channel] order.
    auto * frames = ggml_reshape_2d(g, initial, hidden * downsample, molecule_count);
    auto * convoluted = ggml_gelu_erf(g, linear(frames, "down.window", hidden));
    auto * molecules = ggml_concat(g, view(initial, 1), view(convoluted, molecule_count - 1), 1);
    molecules = stage("down", norm(molecules, "down.norm"));
    for (int i = 0; i < 12; ++i) {
        molecules = block(molecules, graph->molecule_mask, "molecule." + std::to_string(i), false);
    }
    auto * gathered = ggml_get_rows(g, molecules, graph->upsample);
    auto * joined = ggml_concat(g, initial, gathered, 0);
    auto * padded = ggml_pad_ext(g, joined, 0, 0, 1, 2, 0, 0, 0, 0);
    auto * windows = ggml_view_2d(g, padded, 2 * hidden * downsample, sequence, padded->nb[1], 0);
    auto * projected = ggml_gelu_erf(g, linear(ggml_cont(g, windows), "projection.window", hidden));
    projected = stage("projection", norm(projected, "projection.norm"));
    auto * cls_output = block(projected, graph->char_mask, "final", true);
    graph->logit = stage("logits", linear(cls_output, "classifier", 1));
    ggml_set_output(graph->logit);
    ggml_build_forward_expand(graph->computation, graph->logit);
    graph->allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(loaded.backend));
    require(graph->allocator && ggml_gallocr_alloc_graph(graph->allocator, graph->computation),
            "Unable to allocate CANINE graph buffers");

    return graph;
}
} // namespace

model * load(const char * path, int threads) {
    if (!path || threads < 1) return nullptr;
    try {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(core_gguf::open_metadata(path), gguf_free);
        require(meta != nullptr, "Unable to read CANINE metadata");
        require(core_gguf::kv_str(meta.get(), "general.architecture", "") == "salamanca_canine" &&
                    core_gguf::kv_u32(meta.get(), "salamanca_canine.format_version", 0) == 1 &&
                    core_gguf::kv_u32(meta.get(), "salamanca_canine.sequence", 0) == sequence &&
                    core_gguf::kv_str(meta.get(), "salamanca_canine.checkpoint_sha256", "") == source_sha256 &&
                    core_gguf::kv_str(meta.get(), "salamanca_canine.join_threshold", "") == "0.0016470615519210696",
                "Unrecognized CANINE model profile");
        auto context = std::make_unique<model>();
        context->backend = ggml_backend_cpu_init();
        require(context->backend != nullptr, "CPU backend unavailable");
        ggml_backend_cpu_set_n_threads(context->backend, threads);
        require(core_gguf::load_weights(path, context->backend, "salamanca-canine", context->weights, true),
                "Unable to load CANINE weights");
        return context.release();
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CANINE: %s\n", error.what());
        return nullptr;
    }
}

void free(model * context) { delete context; }

bool encode(const std::string & left, const std::string & right, ids & tokens, ids & attention) {
    std::vector<int32_t> a;
    std::vector<int32_t> b;
    if (!codepoints(left, a) || !codepoints(right, b)) return false;
    tokens.fill(0);
    attention.fill(0);
    tokens[0] = cls;
    auto cursor = std::copy(a.end() - std::min(a.size(), size_t(window)), a.end(), tokens.begin() + 1);
    *cursor++ = boundary;
    cursor = std::copy_n(b.begin(), std::min(b.size(), size_t(window)), cursor);
    *cursor++ = sep;
    std::fill_n(attention.begin(), cursor - tokens.begin(), 1);
    return true;
}

bool infer(model * context, const ids & tokens, const ids & attention, float & logit, activations * trace) {
    if (!context) return false;
    try {
        int count = 0;
        for (int value : attention) {
            if (value != 1) break;
            ++count;
        }
        require(count >= 5 && tokens[0] == cls && tokens[count - 1] == sep, "Invalid CANINE frame");
        int separators = 0;
        for (int i = 1; i < count - 1; ++i) {
            if (tokens[i] == boundary) ++separators;
            else require(valid_codepoint(tokens[i]), "Invalid CANINE codepoint");
        }
        require(separators == 1, "Invalid line boundary");
        auto & cached = trace ? context->diagnostic : context->production;
        if (!cached) cached = build(*context, trace != nullptr);
        std::array<float, sequence> char_mask;
        std::array<float, molecule_count> mol_mask;
        ids indices;
        ids positions;
        mol_mask.fill(blocked);
        for (int i = 0; i < sequence; ++i) {
            const bool keep = i < count;
            require(keep || (attention[i] == 0 && tokens[i] == 0), "Invalid padding");
            char_mask[i] = keep ? 0.0f : blocked;
            if (keep) mol_mask[i / downsample] = 0.0f;
            indices[i] = std::min(i / downsample + 1, molecule_count - 1);
            positions[i] = i;
        }
        for (int shard = 0; shard < shard_count; ++shard) {
            ids hashed;
            for (int i = 0; i < sequence; ++i) hashed[i] = ((tokens[i] + 1) * primes[shard]) % bucket_count;
            ggml_backend_tensor_set(cached->hashed[shard], hashed.data(), 0, sizeof(hashed));
        }
        ggml_backend_tensor_set(cached->char_mask, char_mask.data(), 0, sizeof(char_mask));
        ggml_backend_tensor_set(cached->molecule_mask, mol_mask.data(), 0, sizeof(mol_mask));
        ggml_backend_tensor_set(cached->upsample, indices.data(), 0, sizeof(indices));
        ggml_backend_tensor_set(cached->positions, positions.data(), 0, sizeof(positions));
        require(ggml_backend_graph_compute(context->backend, cached->computation) == GGML_STATUS_SUCCESS,
                "CANINE graph compute failed");
        ggml_backend_tensor_get(cached->logit, &logit, 0, sizeof(logit));
        require(std::isfinite(logit), "Nonfinite CANINE logit");
        if (trace) {
            for (auto & stage : cached->stages) {
                auto & out = (*trace)[stage.first];
                const size_t offset = out.size();
                const size_t size = ggml_nelements(stage.second);
                out.resize(offset + size);
                ggml_backend_tensor_get(stage.second, out.data() + offset, 0, size * sizeof(float));
            }
        }
        return true;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CANINE: %s\n", error.what());
        return false;
    }
}

double probability(float logit) {
    const double value = std::exp(-std::abs(double(logit)));
    return logit >= 0.0f ? 1.0 / (1.0 + value) : value / (1.0 + value);
}
} // namespace salamanca_canine
