// Caller-driven admission and adaptive page-window foundation for OCR workers.
// Standard C++17 only; no model, device, thread pool or queued work is owned here.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace core_ocr_admission {

struct budget {
    uint64_t pages = 0;
    uint64_t pixels = 0;
    uint64_t tokens = 0;
    uint64_t bytes = 0;
};

struct config {
    budget hard;
    uint64_t initial_window = 1;
    uint64_t min_window = 1;
    uint64_t min_valid_pages = 8;
    unsigned probe_after_epochs = 3;
    unsigned cooldown_epochs = 3;
    double min_relative_improvement = 0.05;
    // Caller-supplied device memory feedback. Zero reserve disables the path;
    // enabled config needs a strictly higher recovery threshold and at least
    // one consecutive recovery sample. The controller never samples memory.
    uint64_t memory_reserve_bytes = 0;
    uint64_t memory_recover_bytes = 0;
    unsigned memory_recover_samples = 2;
};

// A valid completion must be a complete, accepted OCR result, not a received
// request, an empty/partial result or an unqualified quality outcome. A lease
// covers an all-or-nothing work unit; reserve one page per lease for mixed results.
enum class outcome { valid, failed, cancelled, truncated, quality_rejected, resource_pressure, unverified };
enum class rejection { none, invalid_cost, oversized, hard_budget, page_window, memory_pressure };
enum class epoch_action { invalid_sample, insufficient_sample, cooling_down, held, probe, keep_probe, revert_probe };
enum class memory_action { disabled, within_budget, constrained, recovering, recovered };

struct metrics {
    budget used;
    uint64_t window = 0;
    uint64_t admitted_requests = 0;
    uint64_t rejected_requests = 0;
    uint64_t valid_pages = 0;
    uint64_t unverified_pages = 0;
    uint64_t failed_pages = 0;
    uint64_t cancelled_pages = 0;
    uint64_t truncated_pages = 0;
    uint64_t quality_rejected_pages = 0;
    uint64_t pressure_pages = 0;
    uint64_t stale_completion_pages = 0;
    uint64_t pressure_events = 0;
    uint64_t memory_rejections = 0;
    uint64_t memory_backoffs = 0;
    bool probing = false;
    bool memory_constrained = false;
    unsigned cooldown_remaining = 0;
    double last_valid_pages_per_s = 0;
};

inline bool fits(const budget & v, const budget & cap) {
    return v.pages <= cap.pages && v.pixels <= cap.pixels && v.tokens <= cap.tokens && v.bytes <= cap.bytes;
}

inline budget remaining(const budget & cap, const budget & used) {
    return { cap.pages - used.pages, cap.pixels - used.pixels, cap.tokens - used.tokens, cap.bytes - used.bytes };
}

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return a + std::min(b, std::numeric_limits<uint64_t>::max() - a);
}

namespace detail {
struct state {
    explicit state(config c) : cfg(c) { m.window = cfg.initial_window; }
    const config cfg;
    std::mutex mu;
    metrics m;
    uint64_t generation = 0;
    uint64_t epoch_valid = 0;
    uint64_t epoch_invalid = 0;
    uint64_t previous_window = 0;
    unsigned stable_epochs = 0;
    std::optional<double> baseline;
    unsigned memory_recoveries = 0;

    void clear_sample() {
        epoch_valid = 0;
        epoch_invalid = 0;
    }

    // Window transitions invalidate timing observations of work admitted under
    // the previous window. Its completion remains in lifetime accounting.
    void transition(uint64_t target) {
        if (target != m.window) {
            m.window = target;
            ++generation;
        }
        clear_sample();
        stable_epochs = 0;
    }

    void backoff() {
        m.pressure_events = sat_add(m.pressure_events, 1);
        transition(std::max(cfg.min_window, m.window / 2));
        // Even if already at minimum, invalidate pre-pressure work samples.
        ++generation;
        m.probing = false;
        baseline.reset();
        m.cooldown_remaining = cfg.cooldown_epochs;
    }

    void release(const budget & cost, uint64_t admitted_generation, outcome result) {
        std::lock_guard<std::mutex> lock(mu);
        m.used.pages -= cost.pages;
        m.used.pixels -= cost.pixels;
        m.used.tokens -= cost.tokens;
        m.used.bytes -= cost.bytes;
        uint64_t * total = &m.failed_pages;
        switch (result) {
        case outcome::valid:
            total = &m.valid_pages;
            break;
        case outcome::unverified:
            total = &m.unverified_pages;
            break;
        case outcome::cancelled:
            total = &m.cancelled_pages;
            break;
        case outcome::truncated:
            total = &m.truncated_pages;
            break;
        case outcome::quality_rejected:
            total = &m.quality_rejected_pages;
            break;
        case outcome::resource_pressure:
            total = &m.pressure_pages;
            break;
        case outcome::failed:
            break;
        }
        *total = sat_add(*total, cost.pages);
        if (admitted_generation != generation) {
            m.stale_completion_pages = sat_add(m.stale_completion_pages, cost.pages);
        } else if (result == outcome::valid) {
            epoch_valid = sat_add(epoch_valid, cost.pages);
        } else {
            epoch_invalid = sat_add(epoch_invalid, cost.pages);
        }
        // OOM or equivalent explicit resource pressure takes effect immediately;
        // an ordinary failed/corrupt page need not signal resource exhaustion.
        if (result == outcome::resource_pressure) backoff();
    }
};
} // namespace detail

class controller;

// Move-only RAII reservation. The controller's shared state outlives the
// controller if leases remain. Exactly one terminal outcome releases resources;
// an abandoned lease is cancellation, including move-assignment over a lease.
// A single lease is owned by one caller; do not call finish concurrently on it.
class lease {
public:
    lease(const lease &) = delete;
    lease & operator=(const lease &) = delete;
    lease(lease && other) noexcept
        : state_(std::move(other.state_)), cost_(other.cost_), generation_(other.generation_) {}
    lease & operator=(lease && other) noexcept {
        if (this != &other) {
            finish(outcome::cancelled);
            state_ = std::move(other.state_);
            cost_ = other.cost_;
            generation_ = other.generation_;
        }
        return *this;
    }
    ~lease() { finish(outcome::cancelled); }

    bool finish(outcome result) noexcept {
        if (!state_) return false;
        auto state = std::move(state_);
        state->release(cost_, generation_, result);
        return true;
    }

private:
    friend class controller;
    lease(std::shared_ptr<detail::state> state, budget cost, uint64_t generation) noexcept
        : state_(std::move(state)), cost_(cost), generation_(generation) {}
    std::shared_ptr<detail::state> state_;
    budget cost_;
    uint64_t generation_;
};

struct admission {
    rejection reason = rejection::none;
    std::optional<lease> reservation;
};

class controller {
public:
    explicit controller(config c) {
        if (!c.hard.pages || !c.hard.pixels || !c.hard.tokens || !c.hard.bytes || !c.min_window ||
            c.initial_window < c.min_window || c.initial_window > c.hard.pages || !c.min_valid_pages ||
            !c.probe_after_epochs || !c.cooldown_epochs || !std::isfinite(c.min_relative_improvement) ||
            c.min_relative_improvement <= 0 || c.min_relative_improvement >= 1) {
            throw std::invalid_argument("invalid OCR admission configuration");
        }
        if (c.memory_reserve_bytes) {
            if (c.memory_recover_bytes <= c.memory_reserve_bytes || !c.memory_recover_samples)
                throw std::invalid_argument("invalid OCR memory feedback configuration");
        } else if (c.memory_recover_bytes || c.memory_recover_samples != 2) {
            throw std::invalid_argument("OCR memory feedback requires a nonzero reserve");
        }
        state_ = std::make_shared<detail::state>(c);
    }
    controller(const controller &) = delete;
    controller & operator=(const controller &) = delete;

    admission try_admit(budget cost) {
        std::lock_guard<std::mutex> lock(state_->mu);
        auto & s = *state_;
        auto reject = [&](rejection r) {
            s.m.rejected_requests = sat_add(s.m.rejected_requests, 1);
            return admission{ r, std::nullopt };
        };
        // Unknown/zero pages, decoded pixels and retained bytes are unbudgeted
        // work. Zero token cost is valid only for a caller-known tokenless stage.
        if (!cost.pages || !cost.pixels || !cost.bytes) return reject(rejection::invalid_cost);
        if (!fits(cost, s.cfg.hard)) return reject(rejection::oversized);
        if (s.m.memory_constrained) {
            s.m.memory_rejections = sat_add(s.m.memory_rejections, 1);
            return reject(rejection::memory_pressure);
        }
        // Subtract before compare to avoid unsigned sum overflow. The hard
        // budget remains invariant even after a shrinking adaptive page window.
        if (!fits(cost, remaining(s.cfg.hard, s.m.used))) return reject(rejection::hard_budget);
        if (s.m.used.pages >= s.m.window || cost.pages > s.m.window - s.m.used.pages)
            return reject(rejection::page_window);
        s.m.used.pages += cost.pages;
        s.m.used.pixels += cost.pixels;
        s.m.used.tokens += cost.tokens;
        s.m.used.bytes += cost.bytes;
        s.m.admitted_requests = sat_add(s.m.admitted_requests, 1);
        return { rejection::none, lease(state_, cost, s.generation) };
    }

    void signal_pressure() {
        std::lock_guard<std::mutex> lock(state_->mu);
        state_->backoff();
    }

    // Caller-supplied free device memory. Below the reserve the controller
    // backs off once, raises memory_constrained and rejects new admissions.
    // Recovery needs consecutive samples at or above the higher recover
    // threshold; a sample between the thresholds or below recover resets the
    // streak without clearing the constraint. Returning to the reserve boundary
    // alone never flips the state, so samples oscillating around the reserve do
    // not flap. The caller reports real free bytes; no device is sampled here.
    memory_action observe_memory(uint64_t available_bytes) {
        std::lock_guard<std::mutex> lock(state_->mu);
        auto & s = *state_;
        if (!s.cfg.memory_reserve_bytes) return memory_action::disabled;
        if (available_bytes < s.cfg.memory_reserve_bytes) {
            s.memory_recoveries = 0;
            if (!s.m.memory_constrained) {
                s.m.memory_constrained = true;
                s.backoff();
                s.m.memory_backoffs = sat_add(s.m.memory_backoffs, 1);
            }
            return memory_action::constrained;
        }
        if (!s.m.memory_constrained) return memory_action::within_budget;
        if (available_bytes < s.cfg.memory_recover_bytes) {
            s.memory_recoveries = 0;
            return memory_action::constrained;
        }
        if (++s.memory_recoveries < s.cfg.memory_recover_samples) return memory_action::recovering;
        s.memory_recoveries = 0;
        s.m.memory_constrained = false;
        s.clear_sample();
        s.stable_epochs = 0;
        s.baseline.reset();
        return memory_action::recovered;
    }

    // The caller supplies real wall-interval duration and whether bounded work
    // was available throughout it (not an idle/tail/resource-starved wave).
    // Never use summed per-request latencies or raw HTTP completions. All
    // adaptation is optional: without observe_epoch the initial window holds.
    epoch_action observe_epoch(double wall_seconds, bool sustained_demand) {
        std::lock_guard<std::mutex> lock(state_->mu);
        auto & s = *state_;
        if (!std::isfinite(wall_seconds) || wall_seconds <= 0) return epoch_action::invalid_sample;
        if (s.m.memory_constrained) {
            s.clear_sample();
            s.stable_epochs = 0;
            s.baseline.reset();
            return epoch_action::held;
        }
        const double rate = static_cast<double>(s.epoch_valid) / wall_seconds;
        if (!std::isfinite(rate)) return epoch_action::invalid_sample;
        s.m.last_valid_pages_per_s = rate;
        const bool clean = s.epoch_invalid == 0;
        const bool measurable = sustained_demand && s.epoch_valid >= s.cfg.min_valid_pages;
        s.clear_sample();
        auto revert = [&]() {
            s.transition(s.previous_window);
            s.m.probing = false;
            s.baseline.reset();
            s.m.cooldown_remaining = s.cfg.cooldown_epochs;
            return epoch_action::revert_probe;
        };
        if (!clean) {
            if (s.m.probing) return revert();
            s.stable_epochs = 0;
            s.baseline.reset();
            return epoch_action::held;
        }
        if (!measurable) {
            // A probe spanning a starved/tail interval is inconclusive, not
            // slower/faster evidence. Return to the previous stable window.
            if (s.m.probing) return revert();
            s.stable_epochs = 0;
            s.baseline.reset();
            return epoch_action::insufficient_sample;
        }
        if (s.m.cooldown_remaining) {
            --s.m.cooldown_remaining;
            return epoch_action::cooling_down;
        }
        if (s.m.probing) {
            const double required = *s.baseline * (1 + s.cfg.min_relative_improvement);
            if (rate < required) return revert();
            s.baseline = rate;
            s.m.probing = false;
            s.stable_epochs = 0;
            return epoch_action::keep_probe;
        }
        s.baseline = s.baseline ? (*s.baseline * 0.5 + rate * 0.5) : rate;
        if (s.m.window >= s.cfg.hard.pages) return epoch_action::held;
        if (++s.stable_epochs < s.cfg.probe_after_epochs) return epoch_action::held;
        s.previous_window = s.m.window;
        s.transition(s.m.window + 1);
        s.m.probing = true;
        return epoch_action::probe;
    }

    metrics snapshot() const {
        std::lock_guard<std::mutex> lock(state_->mu);
        return state_->m;
    }

private:
    std::shared_ptr<detail::state> state_;
};

} // namespace core_ocr_admission
