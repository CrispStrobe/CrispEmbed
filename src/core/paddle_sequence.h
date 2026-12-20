// Internal, exclusive-owner PaddleOCR-VL decode API. A worker drives the
// shared backend. Each live request owns a separate backend KV allocation.
#pragma once

#include "../qwen2vl_ocr.h"
#include "generation_bounds.h"

namespace qwen2vl_ocr {

// Bounded by the ggml graph capacity at the supported ERNIE layer count.
inline constexpr int kPaddleBatchLimit = 16;

struct paddle_sequence {
    context::kv_cache kv;
    owned_result result;
    int rope_delta = 0;
    int terminal_token = -1;
    core_decode::repetition_guard guard;

    paddle_sequence() = default;
    paddle_sequence(const paddle_sequence &) = delete;
    paddle_sequence & operator=(const paddle_sequence &) = delete;
    ~paddle_sequence();
};

bool paddle_supported(const qwen2vl_ocr_context * engine);
const char * paddle_backend(const qwen2vl_ocr_context * engine);
const char * paddle_device_description(const qwen2vl_ocr_context * engine);
bool paddle_hardware_gpu(const qwen2vl_ocr_context * engine);
bool paddle_software_device(const char * description);
// Reads the selected backend device's (free, total) memory in bytes. Returns
// false when the context or backend reports no usable total; callers must not
// treat that as zero free memory.
bool paddle_device_memory(const qwen2vl_ocr_context * engine, uint64_t * free_bytes, uint64_t * total_bytes);

// Successful multi-lane graphs on the engine's selected backend. Keeping
// this device-neutral lets CPU tests verify the same placement checks.
struct paddle_phase_counts {
    uint64_t shared = 0, projections = 0, attention = 0, kv = 0;
};
struct paddle_placement {
    paddle_phase_counts vision, prefill, decode;
};

// One call yields one sampled token per supplied sequence. A successful
// sequence is terminal when result.ok, with eos, capped or guard.stopped().
// A false return invalidates the supplied sequence(s), which must be retired.
bool paddle_prefill(qwen2vl_ocr_context * engine, paddle_sequence & seq, const uint8_t * pixels, int width, int height,
                    int channels, const char * prompt, int max_tokens);
struct paddle_input {
    paddle_sequence * seq;
    const uint8_t * pixels;
    int width, height, channels;
    const char * prompt;
    int max_tokens;
    bool success = false;
    int shared_width = 0;
};

// On success inspect each input's own status. Invalid images are isolated
// before packing, so an unrelated request may still make progress.
bool paddle_prefill_batch(qwen2vl_ocr_context * engine, std::vector<paddle_input> & inputs,
                          paddle_placement * placement = nullptr);

bool paddle_decode(qwen2vl_ocr_context * engine, const std::vector<paddle_sequence *> & seqs,
                   paddle_placement * placement = nullptr);

} // namespace qwen2vl_ocr
