// src/core/repack_weights.h — load quantized matrices in the layout ggml's fast
// CPU kernels want.
//
// ggml multiplies Q8_0 and Q4_K matrices several rows at a time when they lie in
// one of the CPU backend's "extra" buffer types (CPU_REPACK, AMX, KleidiAI),
// which rearrange a tensor while it is written. In a plain buffer the same file
// goes through the one-row-at-a-time path. This loads a GGUF with the chosen
// matrices in such a buffer and everything else in a plain one; no matrix is
// kept twice.
//
// A tensor in an extra buffer can only be the first operand of ggml_mul_mat. It
// cannot be read back, viewed or copied.
//
// Give the matrices 2-D input, [width, rows]. ggml's AMX path (native builds on
// newer Intel servers) reads and writes out of bounds with [width, rows, batch],
// and its supports_op does not say so. `flat_input_only` tells when that applies.

#pragma once

#include "core/gguf_loader.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace core_repack {

struct weights {
    std::vector<ggml_context *> contexts;
    std::vector<ggml_backend_buffer_t> buffers;
    size_t tensors = 0, bytes = 0;
    bool flat_input_only = false;
    std::string kinds; // buffer types in use, for the log

    void clear() {
        for (auto * b : buffers) ggml_backend_buffer_free(b);
        for (auto * c : contexts) ggml_free(c);
        buffers.clear();
        contexts.clear();
        tensors = bytes = 0;
        flat_input_only = false;
        kinds.clear();
    }
};

inline std::vector<ggml_backend_buffer_type_t> extra_buffer_types(ggml_backend_dev_t device) {
    std::vector<ggml_backend_buffer_type_t> out;
    ggml_backend_reg_t registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    if (!registry) return out;
    const auto list = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        registry, "ggml_backend_dev_get_extra_bufts");
    if (!list) return out;
    for (auto ** types = list(device); types && *types; ++types) out.push_back(*types);
    return out;
}

// ggml writes one debug line per rearranged matrix. Hides debug lines while alive.
class quiet_debug {
    ggml_log_callback callback_ = nullptr;
    void * user_ = nullptr;

public:
    quiet_debug() {
        ggml_log_get(&callback_, &user_);
        ggml_log_set(
            [](ggml_log_level level, const char * text, void * self) {
                const auto * q = static_cast<const quiet_debug *>(self);
                if (level != GGML_LOG_LEVEL_DEBUG && q->callback_) q->callback_(level, text, q->user_);
            },
            this);
    }
    ~quiet_debug() { ggml_log_set(callback_, user_); }
    quiet_debug(const quiet_debug &) = delete;
    quiet_debug & operator=(const quiet_debug &) = delete;
};

inline bool seek(FILE * f, uint64_t position) {
#if defined(_WIN32)
    return _fseeki64(f, (int64_t)position, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)position, SEEK_SET) == 0;
#endif
}

// Can `device` multiply F32 activations by a matrix like `w` kept in `type`?
// The backend is asked with a throwaway operation, as llama.cpp does.
inline bool can_multiply(ggml_backend_dev_t device, ggml_backend_buffer_type_t type, const ggml_tensor * w) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, w->type, w->ne[0], w->ne[1]);
    ggml_tensor * op = ggml_mul_mat(ctx, a, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], 64));
    a->buffer = ggml_backend_buft_alloc_buffer(type, 0);
    const bool ok = a->buffer && ggml_backend_dev_supports_op(device, op);
    if (a->buffer) ggml_backend_buffer_free(a->buffer);
    a->buffer = nullptr;
    ggml_free(ctx);
    return ok;
}

// Like core_gguf::load_weights, with the 2-D quantized matrices `wanted` accepts
// by name in the first extra buffer type that can multiply them. When there is
// none, everything is loaded the plain way. On false nothing stays allocated.
inline bool load(const char * path, ggml_backend_t backend, const char * tag, bool (*wanted)(const char * name),
                 core_gguf::WeightLoad & out, weights & packed) {
    const auto plain = [&] { return core_gguf::load_weights(path, backend, tag, out); };
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (!device || !ggml_backend_is_cpu(backend)) return plain();
    const auto types = extra_buffer_types(device);
    if (types.empty()) return plain();

    ggml_context * meta_raw = nullptr;
    std::unique_ptr<gguf_context, void (*)(gguf_context *)> file(gguf_init_from_file(path, { true, &meta_raw }),
                                                                 gguf_free);
    std::unique_ptr<ggml_context, void (*)(ggml_context *)> meta(meta_raw, ggml_free);
    if (!file || !meta) return plain(); // reports the error

    std::vector<std::vector<ggml_tensor *>> groups(types.size());
    std::unordered_set<std::string> names;
    for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t)) {
        if (!ggml_is_quantized(t->type) || ggml_n_dims(t) != 2 || !wanted(ggml_get_name(t))) continue;
        for (size_t i = 0; i < types.size(); i++) {
            if (!can_multiply(device, types[i], t)) continue;
            groups[i].push_back(t);
            names.insert(ggml_get_name(t));
            break;
        }
    }
    if (names.empty()) return plain();

    std::unique_ptr<FILE, int (*)(FILE *)> in(ggml_fopen(path, "rb"), fclose);
    if (!in) return plain();
    const auto rest = [](const char * name, void * user) {
        return static_cast<const std::unordered_set<std::string> *>(user)->count(name) == 0;
    };
    if (!core_gguf::load_weights_filtered(path, backend, rest, &names, tag, out)) return false;

    const auto fail = [&](const char * what, const char * name) {
        fprintf(stderr, "%s: %s '%s'\n", tag, what, name);
        packed.clear();
        core_gguf::free_weights(out);
        out = {};
        return false;
    };
    const quiet_debug quiet;
    std::vector<uint8_t> data;
    for (size_t i = 0; i < types.size(); i++) {
        if (groups[i].empty()) continue;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * (groups[i].size() + 1), nullptr, true });
        if (!ctx) return fail("no memory for", ggml_backend_buft_name(types[i]));
        packed.contexts.push_back(ctx);
        for (const ggml_tensor * t : groups[i])
            ggml_set_name(ggml_new_tensor_2d(ctx, t->type, t->ne[0], t->ne[1]), ggml_get_name(t));
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, types[i]);
        if (!buffer) return fail("no memory for", ggml_backend_buft_name(types[i]));
        packed.buffers.push_back(buffer);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const char * name = ggml_get_name(t);
            const int64_t id = gguf_find_tensor(file.get(), name);
            data.resize(ggml_nbytes(t));
            if (id < 0 || gguf_get_tensor_size(file.get(), id) != data.size() ||
                !seek(in.get(), gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), id)) ||
                fread(data.data(), 1, data.size(), in.get()) != data.size())
                return fail("cannot read", name);
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
            out.tensors[name] = t;
            packed.tensors++;
            packed.bytes += data.size();
        }
        packed.flat_input_only |= std::strcmp(ggml_backend_buft_name(types[i]), "AMX") == 0;
        packed.kinds += (packed.kinds.empty() ? "" : ", ") + std::string(ggml_backend_buft_name(types[i]));
    }
    return true;
}

} // namespace core_repack
