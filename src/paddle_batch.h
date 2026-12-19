// Experimental continuous PaddleOCR-VL decoding. Enable CRISPEMBED_PADDLE_BATCH=1.
#pragma once
#include "crispembed.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct crispembed_paddle_batch crispembed_paddle_batch;
typedef struct crispembed_paddle_request crispembed_paddle_request;
typedef enum {
    CRISPEMBED_PADDLE_PENDING = 0,
    CRISPEMBED_PADDLE_EOS = 1,
    CRISPEMBED_PADDLE_LIMIT = 2,
    CRISPEMBED_PADDLE_REPEAT = 3,
    CRISPEMBED_PADDLE_CANCELLED = 4,
    CRISPEMBED_PADDLE_ERROR = 5
} crispembed_paddle_status;

typedef struct {
    uint64_t decode_steps, shared_steps, decoded_tokens, gpu_projection_steps;
    int peak_width, peak_prefill_width;
} crispembed_paddle_stats;

// CRISPEMBED_PADDLE_ADMISSION=1 enables per-engine FIFO scheduling
// with limits on active input pixels, input bytes and requested new tokens.
// These reservations do not measure memory usage or recognition quality.
typedef struct {
    uint64_t pixel_limit, byte_limit, token_limit;
    uint64_t active_requests, active_pixels, active_bytes, active_tokens;
    uint64_t queued_requests, queued_pixels, queued_bytes, queued_tokens;
    uint64_t admitted_requests, deferred_turns, oversized_requests;
    uint64_t eos, truncated, cancelled, failed;
} crispembed_paddle_admission_stats;

// Cumulative successful packed groups (width >= 2), counted once per
// invocation, not per request. A GPU counter advances only when every
// operation of that class was assigned to the selected GPU in a completed
// graph. Known software renderers are excluded. Vision projections include
// both merger layers. KV requires K and V writes to independent device
// caches in every layer. These counters do not cover host preprocessing,
// spatial rearrangement, sampling or transfers.
typedef struct {
    uint64_t shared_vision_steps, shared_prefill_steps, shared_decode_steps;
    uint64_t gpu_vision_projection_steps, gpu_vision_attention_steps;
    uint64_t gpu_prefill_projection_steps, gpu_prefill_attention_steps, gpu_prefill_kv_steps;
    uint64_t gpu_decode_projection_steps, gpu_decode_attention_steps, gpu_decode_kv_steps;
} crispembed_paddle_placement_v1;

// One engine per device. slots = 1..16. Input bytes and prompts are copied.
// submit can run alongside step. NULL means invalid input, a request
// exceeding an individual active limit, a full queue, or an error.
// Queue limit: 2 * slots, 256 MiB of waiting pixels. Each request accepts
// interleaved gray/RGB/RGBA, up to 64M pixels and 32768 per side, 1..8192
// new tokens and a nonempty prompt of at most 4096 bytes.
CRISPEMBED_API crispembed_paddle_batch * crispembed_paddle_batch_init(const char * model_path, int threads, int slots);
CRISPEMBED_API crispembed_paddle_request * crispembed_paddle_submit(crispembed_paddle_batch *, const uint8_t * pixels,
                                                                    int width, int height, int channels,
                                                                    const char * prompt, int max_tokens);
// One driver calls step until it returns 0 (idle), or -1 (driver error).
// One turn admits waiting requests, then evaluates the active decode batch.
CRISPEMBED_API int crispembed_paddle_step(crispembed_paddle_batch *);
CRISPEMBED_API crispembed_paddle_stats crispembed_paddle_batch_stats(const crispembed_paddle_batch *);
// All zeros when disabled. Waiting requests have their own bounded queue.
// Outcome counters include only admitted work. EOS counts terminal tokens,
// never quality-approved pages. Truncation includes repetition guard stops.
CRISPEMBED_API crispembed_paddle_admission_stats crispembed_paddle_batch_admission(const crispembed_paddle_batch *);

CRISPEMBED_API crispembed_paddle_placement_v1 crispembed_paddle_batch_placement_v1(const crispembed_paddle_batch *);
CRISPEMBED_API const char * crispembed_paddle_batch_backend(const crispembed_paddle_batch *);
// Borrowed, valid for the batch lifetime. NULL for a missing batch or device.
CRISPEMBED_API const char * crispembed_paddle_batch_device_description(const crispembed_paddle_batch *);
// Do not race free with batch operations. Unfinished requests become cancelled.
CRISPEMBED_API void crispembed_paddle_batch_free(crispembed_paddle_batch *);

// Thread-safe cancellation. Returns 1 if cancellation won the completion race.
// Release request handles separately. Results outlive the batch and remain
// immutable until request_free. Only EOS, LIMIT and REPEAT have output.
CRISPEMBED_API int crispembed_paddle_cancel(crispembed_paddle_request *);
CRISPEMBED_API crispembed_paddle_status crispembed_paddle_poll(const crispembed_paddle_request *);
CRISPEMBED_API const char * crispembed_paddle_text(const crispembed_paddle_request *);
CRISPEMBED_API size_t crispembed_paddle_text_size(const crispembed_paddle_request *);
CRISPEMBED_API const int32_t * crispembed_paddle_tokens(const crispembed_paddle_request *, int * count);
CRISPEMBED_API const float * crispembed_paddle_confidences(const crispembed_paddle_request *, int * count);
// The token sampled at verified EOS, otherwise -1.
CRISPEMBED_API int crispembed_paddle_terminal_token(const crispembed_paddle_request *);
CRISPEMBED_API void crispembed_paddle_request_free(crispembed_paddle_request *);
#ifdef __cplusplus
}
#endif
