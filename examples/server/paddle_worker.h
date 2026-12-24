// One driver owns the mutable model. HTTP threads own their request handles,
// including the completion data and the socket disconnect check.
#pragma once
#include "paddle_batch.h"
#include "core/env_gate.h"
#include "core/env_value.h"
#include "core/json.h"
#include "core/paddle_placement_json.h"
#include "core/token_utf8.h"
#include "load_control.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

namespace server_paddle {

// The native FIFO already bounds pending work. This only signals its single
// consumer. A submit racing the driver's last (idle) turn must wake it again.
class driver {
    std::mutex mutex;
    std::condition_variable work, completed;
    bool wake = false, stopping = false;
    std::atomic<bool> failed{ false };
    std::thread worker;

public:
    explicit driver(std::function<int()> step)
        : worker([this, step = std::move(step)] {
              std::unique_lock<std::mutex> lock(mutex);
              for (;;) {
                  work.wait(lock, [&] { return wake || stopping; });
                  if (stopping) return;
                  wake = false;
                  lock.unlock();
                  const int remaining = step();
                  lock.lock();
                  if (remaining < 0) failed = true;
                  if (remaining > 0) wake = true;
                  completed.notify_all();
                  if (failed) return;
              }
          }) {}
    ~driver() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work.notify_one();
        worker.join();
    }
    bool available() const { return !failed; }

    // Poll the socket on the owning HTTP thread even during a long prefill.
    // The caller cancels an outstanding request on disconnect or driver failure.
    template <class Done, class Closed> bool wait(Done done, Closed closed) {
        std::unique_lock<std::mutex> lock(mutex);
        wake = true;
        work.notify_one();
        while (!done()) {
            if (failed) return false;
            if (!completed.wait_for(lock, std::chrono::milliseconds(20), [&] { return done() || failed; })) {
                lock.unlock();
                if (closed()) return false;
                lock.lock();
            }
        }
        return true;
    }
};

inline bool valid_dimensions(int w, int h) {
    return w > 0 && h > 0 && w <= 32768 && h <= 32768 && int64_t(w) * h <= 64000000;
}

inline bool valid_options(const std::string & prompt, int cap) {
    return cap >= 1 && cap <= 8192 && !prompt.empty() && prompt.size() <= 4096 &&
           prompt.find('\0') == std::string::npos;
}

// Optional request field "priority": absent means bulk; otherwise exactly one
// string "bulk" or "interactive". Any other shape fails closed.
inline bool parse_priority(const std::string & body, int & priority) {
    const size_t pos = core_json::json_find_key_value(body, "priority");
    if (pos == std::string::npos) {
        priority = CRISPEMBED_PADDLE_BULK;
        return true;
    }
    if (pos >= body.size() || body[pos] != '"') return false;
    std::vector<std::string> values;
    if (core_json::json_extract_strings(body, "priority", values) != 1) return false;
    if (values.front() == "bulk")
        priority = CRISPEMBED_PADDLE_BULK;
    else if (values.front() == "interactive")
        priority = CRISPEMBED_PADDLE_INTERACTIVE;
    else
        return false;
    return true;
}

struct result {
    int code = 500;
    const char * error = "Paddle recognition failed";
    const char * status = "error";
    int terminal = -1;
    std::string text;
    std::vector<int32_t> ids;
    std::vector<float> scores;
    result() = default;
    result(int code, const char * error) : code(code), error(error) {}

    bool eos() const { return terminal == 2; }
    const char * reason() const { return eos() ? "stop" : "length"; }
    float confidence() const {
        return scores.empty() ? 0.f : float(std::accumulate(scores.begin(), scores.end(), 0.0) / scores.size());
    }
    void append_evidence(std::ostream & js) const {
        js << "\"finish_reason_provenance\":\"crispembed_paddle_terminal\",\"eos_verified\":"
           << (eos() ? "true" : "false") << ",\"status\":\"" << status << "\",\"terminal_token\":" << terminal
           << ",\"finish_reason\":\"" << reason() << "\",\"completion_tokens\":" << ids.size() << ",\"token_ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) js << (i ? "," : "") << ids[i];
        js << "]";
    }
};

// Verify status against actual sampled IDs, including EOS exactly at the cap.
// A capped or loop-stopped partial string may end mid-codepoint.
inline result project(crispembed_paddle_status state, int terminal, const int32_t * ids, int count,
                      const float * scores, int n_scores, const char * text, size_t size, int cap) {
    const bool eos = state == CRISPEMBED_PADDLE_EOS;
    if ((!eos && state != CRISPEMBED_PADDLE_LIMIT && state != CRISPEMBED_PADDLE_REPEAT) || !text || !ids || !scores ||
        count < 1 || count > cap || count != n_scores || terminal != (eos ? 2 : -1) || (ids[count - 1] == 2) != eos ||
        std::find(ids, ids + count - 1, 2) != ids + count - 1 ||
        std::any_of(ids, ids + count, [](int32_t id) { return id < 0; }) ||
        std::any_of(scores, scores + count, [](float p) { return !std::isfinite(p) || p < 0 || p > 1; }) ||
        size > INT32_MAX)
        return {};
    result out;
    out.status = eos ? "eos" : state == CRISPEMBED_PADDLE_LIMIT ? "limit" : "repeat";
    out.terminal = terminal;
    out.text = core_utf8::token_utf8_lossy(text, int(size));
    if (eos && (out.text.size() != size || out.text.compare(0, size, text, size) != 0)) return {};
    out.ids.assign(ids, ids + count);
    out.scores.assign(scores, scores + count);
    out.code = 200;
    out.error = nullptr;
    return out;
}

using pixels = std::unique_ptr<unsigned char, void (*)(void *)>;
class worker {
    using batch_ptr = std::unique_ptr<crispembed_paddle_batch, decltype(&crispembed_paddle_batch_free)>;
    using request_ptr = std::unique_ptr<crispembed_paddle_request, decltype(&crispembed_paddle_request_free)>;
    batch_ptr batch;
    const int slots, default_cap;
    const std::string default_prompt, backend;
    std::atomic<uint64_t> cancelled{ 0 }, rejected{ 0 };
    driver turns; // joined before the native batch is freed

    worker(batch_ptr b, int slots, int cap, std::string prompt)
        : batch(std::move(b)), slots(slots), default_cap(cap), default_prompt(std::move(prompt)),
          backend(crispembed_paddle_batch_backend(batch.get())),
          turns([this] { return crispembed_paddle_step(batch.get()); }) {}

public:
    static std::unique_ptr<worker> open(const std::string & path, int threads, int cap, std::string prompt) {
        const auto slots = server_load::env_int("CRISPEMBED_SERVER_PADDLE_SLOTS",
                                                core_env::value("CRISPEMBED_SERVER_PADDLE_SLOTS") ? -1 : 4);
        // Match the default instruction selected in qwen2vl_ocr.cpp.
        if (prompt.empty()) {
            prompt = core_env::on("CRISPEMBED_PADDLEOCR_STD_PROMPT")
                         ? "Read all the text in this image. Output the exact text content only."
                         : "OCR:";
        }
        if (!cap) cap = 2048;
        if (slots < 1 || slots > 16 || !valid_options(prompt, cap)) return nullptr;
        if (!threads) threads = int(std::clamp(std::thread::hardware_concurrency(), 1u, 4u));
        batch_ptr b(crispembed_paddle_batch_init(path.c_str(), threads, int(slots)), crispembed_paddle_batch_free);
        if (!b || !crispembed_paddle_batch_backend(b.get())) return nullptr;
        return std::unique_ptr<worker>(new worker(std::move(b), int(slots), cap, std::move(prompt)));
    }
    bool available() const { return turns.available(); }

    result recognize(pixels rgb, int w, int h, const std::string & requested_prompt, int cap,
                     const std::function<bool()> & closed, int priority = CRISPEMBED_PADDLE_BULK) {
        const auto & prompt = requested_prompt.empty() ? default_prompt : requested_prompt;
        if (!cap) cap = default_cap;
        if (!rgb || !valid_dimensions(w, h) || !valid_options(prompt, cap)) return { 400, "invalid Paddle input" };
        if (priority != CRISPEMBED_PADDLE_BULK && priority != CRISPEMBED_PADDLE_INTERACTIVE)
            return { 400, "invalid Paddle priority" };
        if (!available()) return { 503, "Paddle driver unavailable" };
        const auto limits = crispembed_paddle_batch_admission(batch.get());
        const uint64_t area = uint64_t(w) * h;
        if (limits.pixel_limit &&
            (area > limits.pixel_limit || area * 3 > limits.byte_limit || uint64_t(cap) > limits.token_limit)) {
            ++rejected;
            return { 413, "Paddle request exceeds active budget" };
        }
        if (closed()) return { 499, "client disconnected" };
        request_ptr handle(
            crispembed_paddle_submit_priority(batch.get(), rgb.get(), w, h, 3, prompt.c_str(), cap, priority),
            crispembed_paddle_request_free);
        rgb.reset();
        if (!handle) {
            ++rejected;
            return { 429, "Paddle request could not be admitted" };
        }
        auto * r = handle.get();
        if (!turns.wait([&] { return crispembed_paddle_poll(r) != CRISPEMBED_PADDLE_PENDING; }, closed)) {
            if (crispembed_paddle_cancel(r)) ++cancelled;
            if (!available()) return { 503, "Paddle driver unavailable" };
            return { 499, "client disconnected" };
        }
        int count = 0, n_scores = 0;
        const auto * ids = crispembed_paddle_tokens(r, &count);
        const auto * scores = crispembed_paddle_confidences(r, &n_scores);
        return project(crispembed_paddle_poll(r), crispembed_paddle_terminal_token(r), ids, count, scores, n_scores,
                       crispembed_paddle_text(r), crispembed_paddle_text_size(r), cap);
    }

    void append_health(std::ostream & js) const {
        // Use the live engine for every snapshot. Placement is cumulative
        // across the worker lifetime, including requests that later cancel.
        const auto s = crispembed_paddle_batch_stats(batch.get());
        const auto * device = crispembed_paddle_batch_device_description(batch.get());
        js << ",\"paddle_batch\":{\"available\":" << (available() ? "true" : "false") << ",\"slots\":" << slots
           << ",\"backend\":\"" << core_json::json_escape(backend) << "\",\"device_description\":\""
           << core_json::json_escape(device ? device : "") << "\",\"placement\":" << paddle_placement_json(batch.get())
           << ",\"decode_steps\":" << s.decode_steps << ",\"shared_steps\":" << s.shared_steps
           << ",\"gpu_projection_steps\":" << s.gpu_projection_steps << ",\"peak_width\":" << s.peak_width
           << ",\"peak_prefill_width\":" << s.peak_prefill_width << ",\"decoded_tokens\":" << s.decoded_tokens
           << ",\"cancelled_requests\":" << cancelled.load() << ",\"rejected_requests\":" << rejected.load();
        const auto a = crispembed_paddle_batch_admission(batch.get());
        if (a.pixel_limit)
            js << ",\"admission\":{\"pixel_limit\":" << a.pixel_limit << ",\"byte_limit\":" << a.byte_limit
               << ",\"token_limit\":" << a.token_limit << ",\"active_requests\":" << a.active_requests
               << ",\"active_pixels\":" << a.active_pixels << ",\"active_bytes\":" << a.active_bytes
               << ",\"active_tokens\":" << a.active_tokens << ",\"queued_requests\":" << a.queued_requests
               << ",\"queued_pixels\":" << a.queued_pixels << ",\"queued_bytes\":" << a.queued_bytes
               << ",\"queued_tokens\":" << a.queued_tokens << ",\"deferred_turns\":" << a.deferred_turns
               << ",\"admitted_requests\":" << a.admitted_requests << ",\"eos\":" << a.eos
               << ",\"truncated\":" << a.truncated << ",\"cancelled\":" << a.cancelled << ",\"failed\":" << a.failed
               << "}";
        const auto sc = crispembed_paddle_batch_schedule_v1(batch.get());
        js << ",\"schedule\":{\"interactive_weight\":" << sc.interactive_weight << ",\"bulk_queued\":" << sc.bulk_queued
           << ",\"interactive_queued\":" << sc.interactive_queued << ",\"bulk_admitted\":" << sc.bulk_admitted
           << ",\"interactive_admitted\":" << sc.interactive_admitted
           << ",\"contention_admissions\":" << sc.contention_admissions << "}";
        const auto mm = crispembed_paddle_batch_memory_v1(batch.get());
        js << ",\"memory\":{\"reserve_bytes\":" << mm.reserve_bytes << ",\"recover_bytes\":" << mm.recover_bytes
           << ",\"recover_samples\":" << mm.recover_samples << ",\"constrained\":" << mm.constrained
           << ",\"backoffs\":" << mm.backoffs << ",\"rejections\":" << mm.rejections << "}";
        js << "}";
    }
};
} // namespace server_paddle
