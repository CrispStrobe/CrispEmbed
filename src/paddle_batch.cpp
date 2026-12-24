#include "paddle_batch.h"
#include "core/env_gate.h"
#include "core/env_value.h"
#include "core/ocr_throughput_admission.h"
#include "core/paddle_sequence.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {
using namespace qwen2vl_ocr;
namespace admission = core_ocr_admission;

uint64_t active_limit(const char * name, uint64_t fallback) {
    const char * value = core_env::value(name);
    if (!value) return fallback;
    const auto * end = value + std::strlen(value);
    uint64_t limit = 0;
    const auto parsed = std::from_chars(value, end, limit);
    if (parsed.ec != std::errc{} || parsed.ptr != end || limit == 0) throw std::invalid_argument(name);
    return limit;
}

std::optional<uint64_t> optional_limit(const char * name) {
    const char * value = core_env::value(name);
    if (!value) return std::nullopt;
    const auto * end = value + std::strlen(value);
    uint64_t limit = 0;
    const auto parsed = std::from_chars(value, end, limit);
    if (parsed.ec != std::errc{} || parsed.ptr != end || limit == 0) throw std::invalid_argument(name);
    return limit;
}

uint32_t memory_recover_samples_limit() {
    const char * value = core_env::value("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES");
    if (!value) return 2;
    const auto * end = value + std::strlen(value);
    uint32_t samples = 0;
    const auto parsed = std::from_chars(value, end, samples);
    if (parsed.ec != std::errc{} || parsed.ptr != end || samples < 1 || samples > 1000)
        throw std::invalid_argument("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES");
    return samples;
}

uint32_t interactive_weight_limit() {
    const char * value = core_env::value("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT");
    if (!value) return 3;
    const auto * end = value + std::strlen(value);
    uint32_t weight = 0;
    const auto parsed = std::from_chars(value, end, weight);
    if (parsed.ec != std::errc{} || parsed.ptr != end || weight < 1 || weight > 64)
        throw std::invalid_argument("CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT");
    return weight;
}

admission::outcome classify(crispembed_paddle_status status) {
    switch (status) {
    case CRISPEMBED_PADDLE_EOS:
        // A terminal ID cannot attest to the accuracy of this crop or page.
        return admission::outcome::unverified;
    case CRISPEMBED_PADDLE_LIMIT:
    case CRISPEMBED_PADDLE_REPEAT:
        return admission::outcome::truncated;
    case CRISPEMBED_PADDLE_CANCELLED:
        return admission::outcome::cancelled;
    default:
        return admission::outcome::failed;
    }
}

crispembed_paddle_memory_state map_memory_action(admission::memory_action action) {
    switch (action) {
    case admission::memory_action::disabled:
        return CRISPEMBED_PADDLE_MEMORY_DISABLED;
    case admission::memory_action::within_budget:
        return CRISPEMBED_PADDLE_MEMORY_WITHIN_BUDGET;
    case admission::memory_action::constrained:
        return CRISPEMBED_PADDLE_MEMORY_CONSTRAINED;
    case admission::memory_action::recovering:
        return CRISPEMBED_PADDLE_MEMORY_RECOVERING;
    case admission::memory_action::recovered:
        return CRISPEMBED_PADDLE_MEMORY_RECOVERED;
    }
    return CRISPEMBED_PADDLE_MEMORY_DISABLED;
}

// Only the driver touches mutable model state. Completion and cancellation
// compete for a single transition, publishing the final value to readers.
struct Result {
    std::atomic<crispembed_paddle_status> status{ CRISPEMBED_PADDLE_PENDING };
    owned_result output;
    int terminal = -1;
    bool finish(crispembed_paddle_status s) {
        auto expected = CRISPEMBED_PADDLE_PENDING;
        return status.compare_exchange_strong(expected, s);
    }
};
struct Work {
    // Declared first so even teardown frees the KV cache before the lease.
    std::optional<admission::lease> reservation;
    std::shared_ptr<Result> result;
    std::vector<uint8_t> pixels;
    std::string prompt;
    int width, height, channels, max_tokens;
    paddle_sequence sequence;
    admission::budget cost() const { return { 1, uint64_t(width) * height, uint64_t(max_tokens), pixels.size() }; }
    bool pending() const { return result->status.load() == CRISPEMBED_PADDLE_PENDING; }

    bool retire() {
        if (!pending()) return true;
        auto & out = sequence.result;
        if (!out.ok) return false;
        const auto status = out.eos      ? CRISPEMBED_PADDLE_EOS
                            : out.capped ? CRISPEMBED_PADDLE_LIMIT
                                         : CRISPEMBED_PADDLE_REPEAT;
        result->terminal = sequence.terminal_token;
        result->output = std::move(out);
        result->finish(status);
        return true;
    }
};
using Job = std::unique_ptr<Work>;
constexpr size_t max_queue_bytes = 256u << 20;
} // namespace

struct crispembed_paddle_request {
    std::shared_ptr<Result> result;
};

struct crispembed_paddle_batch {
    std::unique_ptr<qwen2vl_ocr_context, decltype(&qwen2vl_ocr_free)> engine{ nullptr, qwen2vl_ocr_free };
    size_t slots = 0, queued_bytes = 0;
    admission::budget limits{};
    std::optional<admission::controller> policy;
    uint64_t oversized = 0;
    mutable std::mutex mutex;
    std::mutex driver;
    std::deque<Job> queue[2];
    std::vector<Job> active;
    std::vector<paddle_sequence *> lanes;
    std::vector<paddle_input> inputs;
    uint32_t interactive_weight = 3;
    uint64_t memory_reserve = 0, memory_recover = 0;
    uint32_t memory_recover_samples = 2;
    bool sample_device_memory = false;
    // Smooth weighted round-robin current weights for the two priority
    // classes. Only advanced by admissions made while both classes wait.
    int64_t fair_bulk = 0, fair_interactive = 0;
    uint64_t bulk_admitted = 0, interactive_admitted = 0, contention_admissions = 0;
    crispembed_paddle_stats stats{};
    paddle_placement placement{};
    bool hardware_gpu = false;

    size_t queue_size() const { return queue[0].size() + queue[1].size(); }

    ~crispembed_paddle_batch() {
        for (auto & q : queue)
            for (auto & job : q) job->result->finish(CRISPEMBED_PADDLE_CANCELLED);
        for (auto & job : active) job->result->finish(CRISPEMBED_PADDLE_CANCELLED);
    }
    // Called with mutex held. A cancelled waiter must not consume capacity
    // while all active requests are still decoding.
    void reclaim_cancelled() {
        for (auto & q : queue) {
            q.erase(std::remove_if(q.begin(), q.end(),
                                   [&](const Job & job) {
                                       if (job->pending()) return false;
                                       queued_bytes -= job->pixels.size();
                                       return true;
                                   }),
                    q.end());
        }
    }
    // Caller holds the mutex and both class queues are nonempty. Smooth WRR
    // gives an interactive share of interactive_weight admissions against one
    // bulk admission, spreading bulk turns across the pattern. Ties prefer the
    // interactive class. Returns the selected class index and advances state;
    // the caller restores fair_bulk/fair_interactive when no admission follows.
    int select_contended_class() {
        fair_bulk += 1;
        fair_interactive += int64_t(interactive_weight);
        const bool interactive = fair_interactive >= fair_bulk;
        if (interactive)
            fair_interactive -= int64_t(1 + interactive_weight);
        else
            fair_bulk -= int64_t(1 + interactive_weight);
        return interactive ? CRISPEMBED_PADDLE_INTERACTIVE : CRISPEMBED_PADDLE_BULK;
    }
    crispembed_paddle_memory_state observe_device_memory() {
        if (!engine) return CRISPEMBED_PADDLE_MEMORY_DISABLED;
        uint64_t free_bytes = 0, total_bytes = 0;
        if (!qwen2vl_ocr::paddle_device_memory(engine.get(), &free_bytes, &total_bytes))
            return CRISPEMBED_PADDLE_MEMORY_DISABLED;
        std::lock_guard<std::mutex> lock(mutex);
        if (!policy || !memory_reserve) return CRISPEMBED_PADDLE_MEMORY_DISABLED;
        return map_memory_action(policy->observe_memory(free_bytes));
    }
    void retire() {
        for (auto it = active.begin(); it != active.end();) {
            if (!(*it)->retire()) {
                ++it;
                continue;
            }
            auto reservation = std::move((*it)->reservation);
            const auto status = (*it)->result->status.load();
            it = active.erase(it);
            if (reservation) reservation->finish(classify(status));
        }
    }
    int step() {
        retire();
        if (sample_device_memory) observe_device_memory();
        // Only the driver writes these counters. Publish snapshots under
        // the ingress lock without holding it during inference.
        auto observed = placement;
        // Bound admissions per turn even when producers continually submit
        // short or invalid jobs. Never hold the ingress lock during compute.
        const size_t first = active.size();
        inputs.clear();
        {
            std::lock_guard<std::mutex> lock(mutex);
            reclaim_cancelled();
            while (active.size() < slots && queue_size()) {
                const bool both_valid =
                    !queue[CRISPEMBED_PADDLE_BULK].empty() && !queue[CRISPEMBED_PADDLE_INTERACTIVE].empty();
                const int64_t saved_bulk = fair_bulk, saved_interactive = fair_interactive;
                const int priority =
                    both_valid ? select_contended_class()
                               : (queue[CRISPEMBED_PADDLE_INTERACTIVE].empty() ? CRISPEMBED_PADDLE_BULK
                                                                               : CRISPEMBED_PADDLE_INTERACTIVE);
                auto & q = queue[priority];
                if (!q.front()->pending()) {
                    // Cancelled after reclaim, before admission: drop it without
                    // consuming this turn's scheduling share.
                    queued_bytes -= q.front()->pixels.size();
                    q.pop_front();
                    fair_bulk = saved_bulk;
                    fair_interactive = saved_interactive;
                    continue;
                }
                if (policy) {
                    // Oversized single requests were rejected at submit. A
                    // blocked class head keeps its turn until occupants drain.
                    auto attempt = policy->try_admit(q.front()->cost());
                    if (!attempt.reservation) {
                        fair_bulk = saved_bulk;
                        fair_interactive = saved_interactive;
                        break;
                    }
                    q.front()->reservation = std::move(attempt.reservation);
                }
                auto job = std::move(q.front());
                q.pop_front();
                queued_bytes -= job->pixels.size();
                if (priority == CRISPEMBED_PADDLE_BULK)
                    bulk_admitted = admission::sat_add(bulk_admitted, 1);
                else
                    interactive_admitted = admission::sat_add(interactive_admitted, 1);
                if (both_valid) contention_admissions = admission::sat_add(contention_admissions, 1);
                if (!job->pending()) continue;
                inputs.push_back({ &job->sequence, job->pixels.data(), job->width, job->height, job->channels,
                                   job->prompt.c_str(), job->max_tokens });
                active.push_back(std::move(job));
            }
        }
        if (!inputs.empty()) {
            bool ok = false;
            try {
                ok = paddle_prefill_batch(engine.get(), inputs, &observed);
            } catch (...) {
                // Invalidate only the new admissions. Surviving sequences
                // have independent caches and can still advance this turn.
            }
            int width = 0;
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto & job = *active[first + i];
                std::vector<uint8_t>().swap(job.pixels);
                if (!ok || !inputs[i].success)
                    job.result->finish(CRISPEMBED_PADDLE_ERROR);
                else
                    width = std::max(width, inputs[i].shared_width);
            }
            std::lock_guard<std::mutex> lock(mutex);
            stats.peak_prefill_width = std::max(stats.peak_prefill_width, width);
            placement = observed;
        }
        retire();
        lanes.clear();
        for (auto & job : active) lanes.push_back(&job->sequence);
        if (!lanes.empty()) {
            if (!paddle_decode(engine.get(), lanes, &observed)) {
                for (auto & job : active) job->result->finish(CRISPEMBED_PADDLE_ERROR);
            } else {
                std::lock_guard<std::mutex> lock(mutex);
                ++stats.decode_steps;
                stats.decoded_tokens += lanes.size();
                stats.peak_width = std::max(stats.peak_width, int(lanes.size()));
                placement = observed;
                stats.shared_steps = observed.decode.shared;
                if (hardware_gpu) stats.gpu_projection_steps = observed.decode.projections;
            }
            retire();
        }
        std::lock_guard<std::mutex> lock(mutex);
        return int(active.size() + queue_size());
    }
};

crispembed_paddle_batch * crispembed_paddle_batch_init(const char * path, int threads, int slots) {
    if (!core_env::on("CRISPEMBED_PADDLE_BATCH") || !path || !*path || threads < 1 || threads > 256 || slots < 1 ||
        slots > qwen2vl_ocr::kPaddleBatchLimit)
        return nullptr;
    try {
        auto batch = std::make_unique<crispembed_paddle_batch>();
        batch->interactive_weight = interactive_weight_limit();
        if (core_env::on("CRISPEMBED_PADDLE_ADMISSION")) {
            auto limits = admission::budget{ uint64_t(slots), active_limit("CRISPEMBED_PADDLE_ACTIVE_PIXELS", 64000000),
                                             active_limit("CRISPEMBED_PADDLE_ACTIVE_TOKENS", 16384),
                                             active_limit("CRISPEMBED_PADDLE_ACTIVE_BYTES", 256u << 20) };
            auto reserve = optional_limit("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES");
            auto recover = optional_limit("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES");
            const bool samples_set = core_env::value("CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES") != nullptr;
            admission::config cfg{ limits, uint64_t(slots) };
            if (!reserve) {
                if (recover || samples_set) throw std::invalid_argument("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES");
            } else {
                if (!recover) throw std::invalid_argument("CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES");
                cfg.memory_reserve_bytes = *reserve;
                cfg.memory_recover_bytes = *recover;
                cfg.memory_recover_samples = memory_recover_samples_limit();
                batch->memory_reserve = *reserve;
                batch->memory_recover = *recover;
                batch->memory_recover_samples = cfg.memory_recover_samples;
            }
            const bool sample_device = core_env::on("CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE");
            if (sample_device && !batch->memory_reserve)
                throw std::invalid_argument("CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES");
            batch->sample_device_memory = sample_device;
            batch->limits = limits;
            batch->policy.emplace(cfg);
        }
        batch->engine.reset(qwen2vl_ocr_init(path, threads));
        if (!qwen2vl_ocr::paddle_supported(batch->engine.get())) return nullptr;
        batch->hardware_gpu = qwen2vl_ocr::paddle_hardware_gpu(batch->engine.get());
        batch->slots = slots;
        batch->active.reserve(slots);
        batch->lanes.reserve(slots);
        batch->inputs.reserve(slots);
        return batch.release();
    } catch (...) {
        return nullptr;
    }
}

static crispembed_paddle_request * submit_impl(crispembed_paddle_batch * b, const uint8_t * pixels, int width,
                                               int height, int channels, const char * prompt, int max_tokens,
                                               int priority) {
    if (!b || !pixels || width < 1 || height < 1 || width > 32768 || height > 32768 ||
        int64_t(width) * height > 64000000 || (channels != 1 && channels != 3 && channels != 4) || !prompt ||
        !*prompt || std::strlen(prompt) > 4096 || max_tokens < 1 || max_tokens > 8192)
        return nullptr;
    if (priority != CRISPEMBED_PADDLE_BULK && priority != CRISPEMBED_PADDLE_INTERACTIVE) return nullptr;
    try {
        const size_t size = size_t(width) * height * channels;
        std::lock_guard<std::mutex> lock(b->mutex);
        if (b->policy && !admission::fits({ 1, uint64_t(width) * height, uint64_t(max_tokens), size }, b->limits)) {
            b->oversized = admission::sat_add(b->oversized, 1);
            return nullptr;
        }
        b->reclaim_cancelled();
        if (b->queue_size() >= 2 * b->slots || size > max_queue_bytes - b->queued_bytes) return nullptr;
        auto request = std::make_unique<crispembed_paddle_request>();
        request->result = std::make_shared<Result>();
        auto job = std::make_unique<Work>();
        job->result = request->result;
        job->pixels.assign(pixels, pixels + size);
        job->width = width;
        job->height = height;
        job->channels = channels;
        job->prompt = prompt;
        job->max_tokens = max_tokens;
        b->queue[priority].push_back(std::move(job));
        b->queued_bytes += size;
        return request.release();
    } catch (...) {
        return nullptr;
    }
}

crispembed_paddle_request * crispembed_paddle_submit(crispembed_paddle_batch * b, const uint8_t * pixels, int width,
                                                     int height, int channels, const char * prompt, int max_tokens) {
    return submit_impl(b, pixels, width, height, channels, prompt, max_tokens, CRISPEMBED_PADDLE_BULK);
}

crispembed_paddle_request * crispembed_paddle_submit_priority(crispembed_paddle_batch * b, const uint8_t * pixels,
                                                              int width, int height, int channels, const char * prompt,
                                                              int max_tokens, int priority) {
    return submit_impl(b, pixels, width, height, channels, prompt, max_tokens, priority);
}

int crispembed_paddle_step(crispembed_paddle_batch * b) {
    if (!b) return -1;
    std::unique_lock<std::mutex> lock(b->driver, std::try_to_lock);
    if (!lock.owns_lock()) return -1;
    try {
        return b->step();
    } catch (...) {
        for (auto & job : b->active) job->result->finish(CRISPEMBED_PADDLE_ERROR);
        b->retire();
        return -1;
    }
}

crispembed_paddle_stats crispembed_paddle_batch_stats(const crispembed_paddle_batch * b) {
    if (!b) return {};
    std::lock_guard<std::mutex> lock(b->mutex);
    return b->stats;
}
// Only the internal document driver may reset these counters, between pages
// on an idle, exclusively owned engine. The public stats API stays cumulative.
crispembed_paddle_stats paddle_take_stats(crispembed_paddle_batch * b) {
    std::lock_guard<std::mutex> lock(b->mutex);
    b->placement = {};
    return std::exchange(b->stats, crispembed_paddle_stats{});
}
crispembed_paddle_admission_stats crispembed_paddle_batch_admission(const crispembed_paddle_batch * b) {
    if (!b || !b->policy) return {};
    std::lock_guard<std::mutex> lock(b->mutex);
    auto m = b->policy->snapshot();
    crispembed_paddle_admission_stats s{};
    s.pixel_limit = b->limits.pixels;
    s.token_limit = b->limits.tokens;
    s.byte_limit = b->limits.bytes;
    s.active_requests = m.used.pages;
    s.active_pixels = m.used.pixels;
    s.active_tokens = m.used.tokens;
    s.active_bytes = m.used.bytes;
    s.queued_requests = b->queue_size();
    s.queued_bytes = b->queued_bytes;
    for (const auto & q : b->queue) {
        for (const auto & job : q) {
            const auto cost = job->cost();
            s.queued_pixels += cost.pixels;
            s.queued_tokens += cost.tokens;
        }
    }
    s.admitted_requests = m.admitted_requests;
    s.deferred_turns = m.rejected_requests;
    s.oversized_requests = b->oversized;
    s.eos = m.unverified_pages;
    s.truncated = m.truncated_pages;
    s.cancelled = m.cancelled_pages;
    s.failed = m.failed_pages;
    return s;
}
crispembed_paddle_schedule_v1 crispembed_paddle_batch_schedule_v1(const crispembed_paddle_batch * b) {
    if (!b) return {};
    std::lock_guard<std::mutex> lock(b->mutex);
    crispembed_paddle_schedule_v1 s{};
    s.bulk_queued = b->queue[CRISPEMBED_PADDLE_BULK].size();
    s.interactive_queued = b->queue[CRISPEMBED_PADDLE_INTERACTIVE].size();
    s.interactive_weight = b->interactive_weight;
    s.bulk_admitted = b->bulk_admitted;
    s.interactive_admitted = b->interactive_admitted;
    s.contention_admissions = b->contention_admissions;
    return s;
}
crispembed_paddle_memory_state crispembed_paddle_batch_observe_memory(crispembed_paddle_batch * b,
                                                                      uint64_t available_bytes) {
    if (!b) return CRISPEMBED_PADDLE_MEMORY_DISABLED;
    std::lock_guard<std::mutex> lock(b->mutex);
    if (!b->policy || !b->memory_reserve) return CRISPEMBED_PADDLE_MEMORY_DISABLED;
    return map_memory_action(b->policy->observe_memory(available_bytes));
}

crispembed_paddle_memory_state crispembed_paddle_batch_sample_device_memory(crispembed_paddle_batch * b) {
    return b ? b->observe_device_memory() : CRISPEMBED_PADDLE_MEMORY_DISABLED;
}

int crispembed_paddle_batch_device_memory(const crispembed_paddle_batch * b, uint64_t * free_bytes,
                                          uint64_t * total_bytes) {
    if (!b) {
        if (free_bytes) *free_bytes = 0;
        if (total_bytes) *total_bytes = 0;
        return 0;
    }
    std::lock_guard<std::mutex> lock(b->mutex);
    return qwen2vl_ocr::paddle_device_memory(b->engine.get(), free_bytes, total_bytes) ? 1 : 0;
}

crispembed_paddle_memory_v1 crispembed_paddle_batch_memory_v1(const crispembed_paddle_batch * b) {
    if (!b) return {};
    std::lock_guard<std::mutex> lock(b->mutex);
    crispembed_paddle_memory_v1 s{};
    s.reserve_bytes = b->memory_reserve;
    s.recover_bytes = b->memory_recover;
    s.recover_samples = b->memory_recover_samples;
    if (b->policy) {
        const auto m = b->policy->snapshot();
        s.constrained = m.memory_constrained ? 1u : 0u;
        s.backoffs = m.memory_backoffs;
        s.rejections = m.memory_rejections;
    }
    return s;
}

crispembed_paddle_placement_v1 crispembed_paddle_batch_placement_v1(const crispembed_paddle_batch * b) {
    if (!b) return {};
    std::lock_guard<std::mutex> lock(b->mutex);
    const auto & p = b->placement;
    crispembed_paddle_placement_v1 out{};
    out.shared_vision_steps = p.vision.shared;
    out.shared_prefill_steps = p.prefill.shared;
    out.shared_decode_steps = p.decode.shared;
    if (b->hardware_gpu) {
        out.gpu_vision_projection_steps = p.vision.projections;
        out.gpu_vision_attention_steps = p.vision.attention;
        out.gpu_prefill_projection_steps = p.prefill.projections;
        out.gpu_prefill_attention_steps = p.prefill.attention;
        out.gpu_prefill_kv_steps = p.prefill.kv;
        out.gpu_decode_projection_steps = p.decode.projections;
        out.gpu_decode_attention_steps = p.decode.attention;
        out.gpu_decode_kv_steps = p.decode.kv;
    }
    return out;
}
const char * crispembed_paddle_batch_backend(const crispembed_paddle_batch * b) {
    return b ? qwen2vl_ocr::paddle_backend(b->engine.get()) : nullptr;
}
const char * crispembed_paddle_batch_device_description(const crispembed_paddle_batch * b) {
    return b ? qwen2vl_ocr::paddle_device_description(b->engine.get()) : nullptr;
}
void crispembed_paddle_batch_free(crispembed_paddle_batch * b) {
    delete b;
}
int crispembed_paddle_cancel(crispembed_paddle_request * r) {
    return r && r->result->finish(CRISPEMBED_PADDLE_CANCELLED);
}
crispembed_paddle_status crispembed_paddle_poll(const crispembed_paddle_request * r) {
    return r ? r->result->status.load() : CRISPEMBED_PADDLE_ERROR;
}

static const qwen2vl_ocr::owned_result * output(const crispembed_paddle_request * r) {
    auto s = crispembed_paddle_poll(r);
    return s == CRISPEMBED_PADDLE_EOS || s == CRISPEMBED_PADDLE_LIMIT || s == CRISPEMBED_PADDLE_REPEAT
               ? &r->result->output
               : nullptr;
}
const char * crispembed_paddle_text(const crispembed_paddle_request * r) {
    auto * out = output(r);
    return out ? out->text.c_str() : nullptr;
}
size_t crispembed_paddle_text_size(const crispembed_paddle_request * r) {
    auto * out = output(r);
    return out ? out->text.size() : 0;
}
const int32_t * crispembed_paddle_tokens(const crispembed_paddle_request * r, int * count) {
    auto * out = output(r);
    if (count) *count = out ? int(out->completion_ids.size()) : 0;
    return out ? out->completion_ids.data() : nullptr;
}
const float * crispembed_paddle_confidences(const crispembed_paddle_request * r, int * count) {
    auto * out = output(r);
    if (count) *count = out ? int(out->confidences.size()) : 0;
    return out ? out->confidences.data() : nullptr;
}
int crispembed_paddle_terminal_token(const crispembed_paddle_request * r) {
    return crispembed_paddle_poll(r) == CRISPEMBED_PADDLE_EOS ? r->result->terminal : -1;
}
void crispembed_paddle_request_free(crispembed_paddle_request * r) {
    delete r;
}
