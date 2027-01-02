#include "salamanca_canine.h"
#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "core/repack_weights.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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
constexpr std::array<int, 3> padding_widths{ 64, 96, sequence };

// The last visible projection row reads two following character positions.
// Those positions also gather one molecule to the right of their stride cell.
constexpr int last_molecule(int visible) {
    return std::min((visible + 1) / downsample + 1, molecule_count - 1);
}

constexpr size_t padding_bucket(int visible) {
    const int needed = (last_molecule(visible) + 1) * downsample;
    return needed <= padding_widths[0] ? 0 : needed <= padding_widths[1] ? 1 : 2;
}

static_assert(padding_bucket(58) == 0 && padding_bucket(59) == 1);
static_assert(padding_bucket(83) == 1 && padding_bucket(91) == 2 && padding_bucket(sequence) == 2);

int trace_rows(const std::string & stage, int visible) {
    if (stage == "logits" || stage == "final") return 1;
    if (stage == "projection") return visible;
    const int molecule = last_molecule(visible);
    // Molecule zero is CLS. Molecule j comes from convolution frame j - 1.
    if (stage == "embedding" || stage == "initial")
        return std::max(molecule * downsample, std::min(visible + 2, sequence));
    return molecule + 1;
}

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
    return cp > 0 && cp <= 0x10ffff && !(0xd800 <= cp && cp <= 0xdfff) && !(0xe000 <= cp && cp <= 0xe004) &&
           cp != '\n' && cp != '\r' && cp != boundary;
}

bool space(int32_t cp) {
    return (0x09 <= cp && cp <= 0x0d) || (0x1c <= cp && cp <= 0x20) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (0x2000 <= cp && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f ||
           cp == 0x3000;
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
    core_repack::weights repacked;
    bool compact = false;
    using GraphCache = std::array<std::array<std::unique_ptr<Graph>, max_batch>, padding_widths.size()>;
    GraphCache production;
    GraphCache diagnostic;

    ~model() {
        for (auto & bucket : production)
            for (auto & graph : bucket) graph.reset();
        for (auto & bucket : diagnostic)
            for (auto & graph : bucket) graph.reset();
        repacked.clear();
        core_gguf::free_weights(weights);
        if (backend) ggml_backend_free(backend);
    }

    ggml_tensor * weight(const std::string & name, int64_t columns, int64_t rows = 1) const {
        auto found = weights.tensors.find(name);
        if (found == weights.tensors.end()) throw std::runtime_error("Missing tensor " + name);
        auto * result = found->second;
        if (result->ne[0] != columns || result->ne[1] != rows || result->ne[2] != 1 || result->ne[3] != 1 ||
            (rows == 1 && result->type != GGML_TYPE_F32)) {
            throw std::runtime_error("Unexpected shape or scalar precision for " + name);
        }
        return result;
    }
};

namespace {
std::unique_ptr<Graph> build(model & loaded, int batch, int length, bool capture) {
    const int molecule_length = length / downsample;
    auto graph = std::make_unique<Graph>();
    constexpr size_t capacity = 4096;
    graph->context =
        ggml_init({ ggml_tensor_overhead() * capacity + ggml_graph_overhead_custom(capacity, false), nullptr, true });
    require(graph->context != nullptr, "Unable to allocate CANINE graph");
    auto * g = graph->context;
    graph->computation = ggml_new_graph_custom(g, capacity, false);

    auto input = [&](ggml_type type, int width) {
        auto * t = ggml_new_tensor_1d(g, type, width * batch);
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
        const int64_t positions = x->ne[1];
        // Share one weight multiply across all positions and pairs. Keep the
        // batch axis separate in the attention and convolution graphs.
        auto * contiguous = ggml_is_contiguous(x) ? x : ggml_cont(g, x);
        auto * rows = ggml_reshape_2d(g, contiguous, x->ne[0], positions * batch);
        auto * y = ggml_mul_mat(g, loaded.weight(name + ".weight", x->ne[0], width), rows);
        y = ggml_add(g, y, loaded.weight(name + ".bias", width));
        return ggml_reshape_3d(g, y, width, positions, batch);
    };
    auto norm = [&](ggml_tensor * x, const std::string & name) {
        auto * normalized = ggml_norm(g, x, 1e-12f);
        return ggml_add(g, ggml_mul(g, normalized, loaded.weight(name + ".weight", hidden)),
                        loaded.weight(name + ".bias", hidden));
    };
    auto view = [&](ggml_tensor * x, int length) {
        return ggml_view_3d(g, x, hidden, length, batch, x->nb[1], x->nb[2], 0);
    };
    auto block = [&](ggml_tensor * x, ggml_tensor * mask, const std::string & name, bool cls_only) {
        const int count = int(x->ne[1]);
        auto * residual = cls_only ? view(x, 1) : x;
        auto head_view = [&](ggml_tensor * tensor, int length) {
            return ggml_reshape_4d(g, ggml_cont(g, tensor), depth, heads, length, batch);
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
                return head_view(ggml_view_3d(g, qkv, hidden, count, batch, qkv->nb[1], qkv->nb[2],
                                              part * hidden * ggml_element_size(qkv)),
                                 count);
            };
            q = split(0);
            k = split(1);
            v = split(2);
        }
        q = ggml_permute(g, q, 0, 2, 1, 3); // [depth, query positions, heads, batch]
        k = ggml_permute(g, k, 0, 2, 1, 3);
        v = ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)); // [key positions, depth, heads]
        const int keys = int(mask->ne[0]) / batch;
        if (keys > count) {
            // Keep the original molecule attention reduction width. The
            // newly padded keys are masked and their values contribute zero.
            k = ggml_pad_ext(g, ggml_cont(g, k), 0, 0, 0, keys - count, 0, 0, 0, 0);
            v = ggml_pad_ext(g, v, 0, keys - count, 0, 0, 0, 0, 0, 0);
        }
        auto * score = ggml_scale(g, ggml_mul_mat(g, k, q), 1.0f / std::sqrt(float(depth)));
        auto * key_mask = ggml_reshape_4d(g, mask, keys, 1, 1, batch);
        auto * attended = ggml_mul_mat(g, v, ggml_soft_max(g, ggml_add(g, score, key_mask)));
        attended = ggml_cont(g, ggml_permute(g, attended, 0, 2, 1, 3));
        attended = ggml_reshape_3d(g, attended, hidden, residual->ne[1], batch);
        auto * attn = norm(ggml_add(g, residual, linear(attended, name + ".attn_out", hidden)), name + ".attn_norm");
        auto * ffn = ggml_gelu_erf(g, linear(attn, name + ".ffn_in", intermediate));
        return stage(name, norm(ggml_add(g, attn, linear(ffn, name + ".ffn_out", hidden)), name + ".ffn_norm"));
    };

    std::array<ggml_tensor *, shard_count> shards;
    for (int i = 0; i < shard_count; ++i) {
        graph->hashed[i] = input(GGML_TYPE_I32, length);
        shards[i] = ggml_get_rows(g, loaded.weight("embedding.hash." + std::to_string(i), shard_width, bucket_count),
                                  graph->hashed[i]);
    }
    for (int stride = 1; stride < shard_count; stride *= 2) {
        for (int i = 0; i < shard_count; i += 2 * stride) {
            shards[i] = ggml_concat(g, shards[i], shards[i + stride], 0);
        }
    }
    graph->char_mask = input(GGML_TYPE_F32, length);
    graph->molecule_mask = input(GGML_TYPE_F32, molecule_count);
    graph->upsample = input(GGML_TYPE_I32, length);
    graph->positions = input(GGML_TYPE_I32, length);
    auto * embedded = ggml_add(g, shards[0], loaded.weight("embedding.type", hidden));
    embedded = ggml_add(g, embedded,
                        ggml_get_rows(g, loaded.weight("embedding.position", hidden, sequence), graph->positions));
    embedded = stage("embedding", norm(ggml_reshape_3d(g, embedded, hidden, length, batch), "embedding.norm"));
    auto * initial = block(embedded, graph->char_mask, "initial", false);

    // Nonoverlapping frames are contiguous. The converter packs the source
    // convolution weights in [position, channel] order.
    auto * frames = ggml_reshape_3d(g, initial, hidden * downsample, molecule_length, batch);
    auto * convoluted = ggml_gelu_erf(g, linear(frames, "down.window", hidden));
    auto * molecules = ggml_concat(g, view(initial, 1), view(convoluted, molecule_length - 1), 1);
    molecules = stage("down", norm(molecules, "down.norm"));
    for (int i = 0; i < 12; ++i) {
        molecules = block(molecules, graph->molecule_mask, "molecule." + std::to_string(i), false);
    }
    auto * molecule_rows = ggml_reshape_2d(g, molecules, hidden, molecule_length * batch);
    auto * gathered = ggml_get_rows(g, molecule_rows, graph->upsample);
    auto * joined = ggml_concat(g, initial, ggml_reshape_3d(g, gathered, hidden, length, batch), 0);
    auto * padded = ggml_pad_ext(g, joined, 0, 0, 1, 2, 0, 0, 0, 0);
    auto * windows = ggml_view_3d(g, padded, 2 * hidden * downsample, length, batch, padded->nb[1], padded->nb[2], 0);
    auto * projected = ggml_gelu_erf(g, linear(windows, "projection.window", hidden));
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

model * load(const char * path, int threads, bool compact) {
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
        context->compact = compact;
        context->backend = ggml_backend_cpu_init();
        require(context->backend != nullptr, "CPU backend unavailable");
        ggml_backend_cpu_set_n_threads(context->backend, threads);
        // Hash tables feed GET_ROWS and need ordinary buffers. The other
        // quantized matrices only serve as the first operands of MUL_MAT.
        const auto matrix = [](const char * name) { return std::strncmp(name, "embedding.", 10) != 0; };
        const bool pack_matrices = core_env::on("CRISPEMBED_ENCODER_REPACK") &&
                                   core_gguf::kv_u32(meta.get(), "general.file_type", 0) == GGML_FTYPE_MOSTLY_Q8_0;
        const bool weights_loaded =
            pack_matrices ? core_repack::load(path, context->backend, "salamanca-canine", matrix, context->weights,
                                              context->repacked)
                          : core_gguf::load_weights(path, context->backend, "salamanca-canine", context->weights, true);
        require(weights_loaded, "Unable to load CANINE weights");
        if (context->repacked.tensors) {
            std::fprintf(stderr, "salamanca-canine: %zu matrices packed in %s\n", context->repacked.tensors,
                         context->repacked.kinds.c_str());
        }
        return context.release();
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CANINE: %s\n", error.what());
        return nullptr;
    }
}

void free(model * context) {
    delete context;
}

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

namespace {
int visible_positions(const frame & pair) {
    int count = 0;
    for (int value : pair.attention) {
        if (value != 1) break;
        ++count;
    }
    require(count >= 5 && pair.tokens[0] == cls && pair.tokens[count - 1] == sep, "Invalid CANINE frame");
    int separators = 0;
    for (int i = 1; i < count - 1; ++i) {
        if (pair.tokens[i] == boundary)
            ++separators;
        else
            require(valid_codepoint(pair.tokens[i]), "Invalid CANINE codepoint");
    }
    require(separators == 1, "Invalid line boundary");
    for (int i = count; i < sequence; ++i) {
        require(pair.attention[i] == 0 && pair.tokens[i] == 0, "Invalid padding");
    }
    return count;
}

struct BatchInputs {
    std::array<std::array<int32_t, sequence * max_batch>, shard_count> hashed;
    std::array<float, sequence * max_batch> char_mask;
    std::array<float, molecule_count * max_batch> molecule_mask;
    std::array<int32_t, sequence * max_batch> upsample;
    std::array<int32_t, sequence * max_batch> positions;

    void add(const frame & pair, size_t batch, int count, int length) {
        const int molecule_length = length / downsample;
        const size_t offset = batch * length;
        const size_t molecule_offset = batch * molecule_length;
        const size_t mask_offset = batch * molecule_count;
        std::fill_n(molecule_mask.begin() + mask_offset, molecule_count, blocked);
        for (int i = 0; i < length; ++i) {
            const bool keep = i < count;
            char_mask[offset + i] = keep ? 0.0f : blocked;
            if (keep) molecule_mask[mask_offset + i / downsample] = 0.0f;
            upsample[offset + i] = int32_t(molecule_offset) + std::min(i / downsample + 1, molecule_length - 1);
            positions[offset + i] = i;
        }
        for (int shard = 0; shard < shard_count; ++shard) {
            for (int i = 0; i < length; ++i) {
                hashed[shard][offset + i] = ((pair.tokens[i] + 1) * primes[shard]) % bucket_count;
            }
        }
    }

    void upload(Graph & graph) const {
        auto set = [](ggml_tensor * tensor, const auto & values) {
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
        };
        for (int shard = 0; shard < shard_count; ++shard) set(graph.hashed[shard], hashed[shard]);
        set(graph.char_mask, char_mask);
        set(graph.molecule_mask, molecule_mask);
        set(graph.upsample, upsample);
        set(graph.positions, positions);
    }
};
} // namespace

bool infer_batch(model * context, const frame * frames, size_t count, float * logits, activations * trace) {
    if (!context || !frames || !logits || count == 0 || count > max_batch) return false;
    try {
        std::array<int, max_batch> visible;
        for (size_t i = 0; i < count; ++i) visible[i] = visible_positions(frames[i]);
        const size_t bucket = context->compact
                                  ? padding_bucket(*std::max_element(visible.begin(), visible.begin() + count))
                                  : padding_widths.size() - 1;
        const int length = padding_widths[bucket];
        BatchInputs inputs;
        for (size_t i = 0; i < count; ++i) inputs.add(frames[i], i, visible[i], length);
        auto & cached = (trace ? context->diagnostic : context->production)[bucket][count - 1];
        if (!cached) cached = build(*context, int(count), length, trace != nullptr);
        inputs.upload(*cached);
        require(ggml_backend_graph_compute(context->backend, cached->computation) == GGML_STATUS_SUCCESS,
                "CANINE graph compute failed");
        ggml_backend_tensor_get(cached->logit, logits, 0, count * sizeof(*logits));
        for (size_t i = 0; i < count; ++i) require(std::isfinite(logits[i]), "Nonfinite CANINE logit");
        if (trace) {
            for (auto & stage : cached->stages) {
                auto & out = (*trace)[stage.first];
                auto * tensor = stage.second;
                if (context->compact) {
                    for (size_t i = 0; i < count; ++i) {
                        const int rows = trace_rows(stage.first, visible[i]);
                        require(rows <= tensor->ne[1], "Compact trace exceeds the graph width");
                        const size_t size = rows * tensor->ne[0];
                        const size_t offset = out.size();
                        out.resize(offset + size);
                        ggml_backend_tensor_get(tensor, out.data() + offset, i * tensor->nb[2], size * sizeof(float));
                    }
                } else {
                    const size_t size = ggml_nelements(tensor);
                    const size_t offset = out.size();
                    out.resize(offset + size);
                    ggml_backend_tensor_get(tensor, out.data() + offset, 0, size * sizeof(float));
                }
            }
        }
        return true;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CANINE: %s\n", error.what());
        return false;
    }
}

bool infer(model * context, const ids & tokens, const ids & attention, float & logit, activations * trace) {
    const frame pair{ tokens, attention };
    return infer_batch(context, &pair, 1, &logit, trace);
}

double probability(float logit) {
    const double value = std::exp(-std::abs(double(logit)));
    return logit >= 0.0f ? 1.0 / (1.0 + value) : value / (1.0 + value);
}
} // namespace salamanca_canine
