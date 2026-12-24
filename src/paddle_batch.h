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

typedef enum { CRISPEMBED_PADDLE_BULK = 0, CRISPEMBED_PADDLE_INTERACTIVE = 1 } crispembed_paddle_priority;

// Scheduling and admission counts. Queued counts include waiting requests
// only; admitted counts are cumulative. contention_admissions are admissions
// made while both classes had a waiting request. All zero for an invalid batch.
typedef struct {
    uint64_t bulk_queued, interactive_queued;
    uint32_t interactive_weight;
    uint32_t reserved;
    uint64_t bulk_admitted, interactive_admitted, contention_admissions;
} crispembed_paddle_schedule_v1;

// CRISPEMBED_PADDLE_ADMISSION=1 enables per-engine weighted fair scheduling
// with limits on active input pixels, input bytes and requested new tokens.
// CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT overrides the interactive share
// (1..64; default 3) when both priority classes have waiting requests. These
// reservations do not measure memory usage or recognition quality.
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
// Equivalent to crispembed_paddle_submit_priority with CRISPEMBED_PADDLE_BULK.
// With only one priority class waiting, admission and queue order are FIFO.
CRISPEMBED_API crispembed_paddle_request * crispembed_paddle_submit(crispembed_paddle_batch *, const uint8_t * pixels,
                                                                    int width, int height, int channels,
                                                                    const char * prompt, int max_tokens);
// Same input contract as crispembed_paddle_submit with an explicit class.
// When both classes wait, weighted fair queuing selects a class per admission;
// within a class requests stay FIFO. Interactive defaults to weight 3 against
// one bulk admission, configured when the batch initializes. A blocked class
// head keeps its turn rather than being bypassed. Unknown priority returns NULL.
CRISPEMBED_API crispembed_paddle_request * crispembed_paddle_submit_priority(crispembed_paddle_batch *,
                                                                             const uint8_t * pixels, int width,
                                                                             int height, int channels,
                                                                             const char * prompt, int max_tokens,
                                                                             int priority);
// One driver calls step until it returns 0 (idle), or -1 (driver error).
// One turn admits waiting requests, then evaluates the active decode batch.
CRISPEMBED_API int crispembed_paddle_step(crispembed_paddle_batch *);
CRISPEMBED_API crispembed_paddle_stats crispembed_paddle_batch_stats(const crispembed_paddle_batch *);
// All zeros when disabled. Waiting requests have their own bounded queue.
// Outcome counters include only admitted work. EOS counts terminal tokens,
// never quality-approved pages. Truncation includes repetition guard stops.
CRISPEMBED_API crispembed_paddle_admission_stats crispembed_paddle_batch_admission(const crispembed_paddle_batch *);
CRISPEMBED_API crispembed_paddle_schedule_v1 crispembed_paddle_batch_schedule_v1(const crispembed_paddle_batch *);

typedef enum {
    CRISPEMBED_PADDLE_MEMORY_DISABLED = 0,
    CRISPEMBED_PADDLE_MEMORY_WITHIN_BUDGET = 1,
    CRISPEMBED_PADDLE_MEMORY_CONSTRAINED = 2,
    CRISPEMBED_PADDLE_MEMORY_RECOVERING = 3,
    CRISPEMBED_PADDLE_MEMORY_RECOVERED = 4
} crispembed_paddle_memory_state;

// Memory policy snapshot: its configuration and counters. The available bytes
// it acts on come from the caller, or from the device when sampling is enabled
// (see crispembed_paddle_batch_sample_device_memory below).
typedef struct {
    uint64_t reserve_bytes, recover_bytes;
    uint32_t recover_samples;
    uint32_t constrained;
    uint64_t backoffs, rejections;
} crispembed_paddle_memory_v1;

// Supply measured free device bytes to the admission policy. Requires
// CRISPEMBED_PADDLE_ADMISSION=1 and a memory reserve configured at init.
// Returns DISABLED for a batch without memory feedback, or on NULL.
CRISPEMBED_API crispembed_paddle_memory_state crispembed_paddle_batch_observe_memory(crispembed_paddle_batch *,
                                                                                     uint64_t available_bytes);
CRISPEMBED_API crispembed_paddle_memory_v1 crispembed_paddle_batch_memory_v1(const crispembed_paddle_batch *);
// Queries the selected backend device's free/total memory and feeds free bytes
// to the same policy. Returns DISABLED when no backend total is available or no
// reserve is configured. With CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE=1 the
// driver calls this automatically at each step. The CPU backend reports total
// pages as free, so it cannot measure real pressure; GPU backends report their
// own device budget.
CRISPEMBED_API crispembed_paddle_memory_state crispembed_paddle_batch_sample_device_memory(crispembed_paddle_batch *);
// Returns 1 and fills initialized bytes when the backend reports a total;
// returns 0 and leaves zeroes when no query is available. Output pointers may
// be NULL individually.
CRISPEMBED_API int crispembed_paddle_batch_device_memory(const crispembed_paddle_batch *, uint64_t * free_bytes,
                                                         uint64_t * total_bytes);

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
