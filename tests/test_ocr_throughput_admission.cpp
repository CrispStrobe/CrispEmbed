// Weight-free native tests for multidimensional OCR admission/epoch policy.
#include "core/ocr_throughput_admission.h"
#include "core/clean_exit.h"

#include <atomic>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

namespace a = core_ocr_admission;
static unsigned failures = 0;
static unsigned cases = 0;
static void check(const char * name, bool pass) {
    ++cases;
    if (!pass) ++failures;
    std::printf("[%s] %s\n", pass ? "PASS" : "FAIL", name);
}

static a::config cfg(uint64_t initial = 1) {
    return { { 8, 100, 100, 100 }, initial, 1, 4, 2, 2, 0.1 };
}

static bool one(a::controller & c, a::outcome status = a::outcome::valid) {
    auto job = c.try_admit({ 1, 1, 1, 1 });
    return job.reservation && job.reservation->finish(status);
}

static bool complete(a::controller & c, uint64_t pages) {
    bool ok = true;
    for (uint64_t i = 0; i < pages; ++i) ok = one(c) && ok;
    return ok;
}

static bool empty(const a::metrics & m) {
    return !m.used.pages && !m.used.pixels && !m.used.tokens && !m.used.bytes;
}

static void test_budgets() {
    a::controller c(cfg(3));
    check("zero page cost rejected", c.try_admit({ 0, 1, 1, 1 }).reason == a::rejection::invalid_cost);
    check("unbudgeted pixels rejected", c.try_admit({ 1, 0, 1, 1 }).reason == a::rejection::invalid_cost);
    check("unbudgeted bytes rejected", c.try_admit({ 1, 1, 1, 0 }).reason == a::rejection::invalid_cost);
    check("oversized pages rejected", c.try_admit({ 9, 1, 1, 1 }).reason == a::rejection::oversized);
    check("oversized pixels rejected", c.try_admit({ 1, 101, 1, 1 }).reason == a::rejection::oversized);
    check("oversized tokens rejected", c.try_admit({ 1, 1, 101, 1 }).reason == a::rejection::oversized);
    check("oversized bytes rejected", c.try_admit({ 1, 1, 1, 101 }).reason == a::rejection::oversized);
    auto job = c.try_admit({ 1, 60, 60, 60 });
    check("reservation holds all four dimensions", job.reservation && c.snapshot().used.pixels == 60 &&
                                                       c.snapshot().used.tokens == 60 &&
                                                       c.snapshot().used.bytes == 60 && c.snapshot().used.pages == 1);
    check("remaining pixel bound", c.try_admit({ 1, 41, 1, 1 }).reason == a::rejection::hard_budget);
    check("remaining token bound", c.try_admit({ 1, 1, 41, 1 }).reason == a::rejection::hard_budget);
    check("remaining byte bound", c.try_admit({ 1, 1, 1, 41 }).reason == a::rejection::hard_budget);
    auto second = c.try_admit({ 1, 40, 40, 40 });
    check("exact residual bound admitted", second.reservation.has_value());
    job.reservation->finish(a::outcome::valid);
    second.reservation->finish(a::outcome::valid);
    check("released budgets empty", empty(c.snapshot()) && c.snapshot().valid_pages == 2);
    auto group = c.try_admit({ 3, 10, 0, 10 });
    check("known tokenless stage allowed", group.reservation.has_value());
    check("page window independently enforced", c.try_admit({ 1, 1, 0, 1 }).reason == a::rejection::page_window);
    group.reservation->finish(a::outcome::valid);
    check("batch accounting counts pages rather than request",
          c.snapshot().valid_pages == 5 && c.snapshot().admitted_requests == 3 && c.snapshot().rejected_requests == 11);
}

static void test_raii_and_outcomes() {
    a::controller c(cfg(4));
    auto first = c.try_admit({ 1, 2, 3, 4 });
    auto second = c.try_admit({ 1, 3, 4, 5 });
    auto moved = std::move(*first.reservation);
    check("moved-from lease inert", !first.reservation->finish(a::outcome::valid));
    moved = std::move(*second.reservation);
    check("move assignment cancels former reservation",
          c.snapshot().cancelled_pages == 1 && c.snapshot().used.pages == 1 && c.snapshot().used.pixels == 3);
    check("first terminal result releases once",
          moved.finish(a::outcome::truncated) && !moved.finish(a::outcome::valid) && empty(c.snapshot()));
    {
        auto abandoned = c.try_admit({ 2, 2, 2, 2 });
        check("abandoned lease initially retained", c.snapshot().used.pages == 2 && abandoned.reservation.has_value());
    }
    check("destruction releases pending work as cancellation",
          c.snapshot().cancelled_pages == 3 && empty(c.snapshot()));
    check("failures and quality failures retained", one(c, a::outcome::failed) && one(c, a::outcome::quality_rejected));
    check("unreviewed EOS does not establish quality",
          one(c, a::outcome::unverified) && c.snapshot().unverified_pages == 1);
    auto m = c.snapshot();
    check("only valid pages qualify", m.failed_pages == 1 && m.quality_rejected_pages == 1 && m.truncated_pages == 1 &&
                                          m.valid_pages == 0 && empty(m));
    std::optional<a::lease> survivor;
    {
        a::controller temporary(cfg());
        survivor = std::move(temporary.try_admit({ 1, 1, 1, 1 }).reservation);
    }
    check("lease can safely outlive controller", survivor && survivor->finish(a::outcome::valid));
}

static void test_adaptation() {
    a::controller c(cfg());
    check("invalid interval cannot change the window",
          c.observe_epoch(0, true) == a::epoch_action::invalid_sample &&
              c.observe_epoch(std::numeric_limits<double>::quiet_NaN(), true) == a::epoch_action::invalid_sample &&
              c.snapshot().window == 1);
    check("tail/idle rejected as throughput evidence",
          complete(c, 4) && c.observe_epoch(1, false) == a::epoch_action::insufficient_sample);
    check("small sample not used", complete(c, 3) && c.observe_epoch(1, true) == a::epoch_action::insufficient_sample);
    check("first healthy window held",
          complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::held && c.snapshot().window == 1);
    // One old lease remains during transition to prove later completion does
    // not contaminate the probe's useful-throughput measurement.
    check("second healthy sample ready", complete(c, 4));
    auto stale = c.try_admit({ 1, 1, 1, 1 });
    check("two clean intervals start a one-page probe",
          c.observe_epoch(1, true) == a::epoch_action::probe && c.snapshot().window == 2 && c.snapshot().probing);
    stale.reservation->finish(a::outcome::valid);
    check("stale completion lifetime counted but excluded from new sample", c.snapshot().stale_completion_pages == 1);
    check("no-gain probe reverts", complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::revert_probe &&
                                       c.snapshot().window == 1 && c.snapshot().last_valid_pages_per_s == 4 &&
                                       !c.snapshot().probing);
    check("cooldown prevents oscillation",
          complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::cooling_down && complete(c, 4) &&
              c.observe_epoch(1, true) == a::epoch_action::cooling_down);
    check("re-probe only after clean measurements",
          complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::held && complete(c, 4) &&
              c.observe_epoch(1, true) == a::epoch_action::probe);
    check("measured improvement retained", complete(c, 6) && c.observe_epoch(1, true) == a::epoch_action::keep_probe &&
                                               c.snapshot().window == 2 && c.snapshot().last_valid_pages_per_s == 6);
    check("bad page inhibits growth despite good count", complete(c, 8) && one(c, a::outcome::truncated) &&
                                                             c.observe_epoch(1, true) == a::epoch_action::held &&
                                                             c.snapshot().window == 2 && !c.snapshot().probing);
    check("window can retry after evidence", complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::held &&
                                                 complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::probe &&
                                                 c.snapshot().window == 3);
    check("any invalid probe result rolls back", complete(c, 8) && one(c, a::outcome::quality_rejected) &&
                                                     c.observe_epoch(1, true) == a::epoch_action::revert_probe &&
                                                     c.snapshot().window == 2);
}

static void test_pressure() {
    a::controller c(cfg(8));
    std::vector<a::lease> active;
    for (int n = 0; n < 8; ++n) {
        auto job = c.try_admit({ 1, 2, 3, 4 });
        if (job.reservation) active.push_back(std::move(*job.reservation));
    }
    check("eight active pages before pressure", active.size() == 8 && c.snapshot().used.pages == 8);
    c.signal_pressure();
    check("pressure immediately halves window; no eviction of active work",
          c.snapshot().window == 4 && c.snapshot().pressure_events == 1 && c.snapshot().used.pages == 8);
    check("admission blocked during drain", c.try_admit({ 1, 1, 1, 1 }).reason != a::rejection::none);
    active.clear();
    check("drain releases old leases",
          empty(c.snapshot()) && c.snapshot().stale_completion_pages == 8 && c.snapshot().cancelled_pages == 8);
    check("explicit OOM outcome releases and halves again",
          one(c, a::outcome::resource_pressure) && c.snapshot().window == 2 && c.snapshot().pressure_pages == 1 &&
              c.snapshot().pressure_events == 2);
    check("cooldown after pressure",
          complete(c, 4) && c.observe_epoch(1, true) == a::epoch_action::cooling_down && c.snapshot().window == 2);
    c.signal_pressure();
    c.signal_pressure();
    check("pressure bounded by minimum", c.snapshot().window == 1 && empty(c.snapshot()));
}

static void test_memory_feedback() {
    a::controller inert(cfg());
    check("memory feedback disabled by default", inert.observe_memory(0) == a::memory_action::disabled &&
                                                     inert.try_admit({ 1, 1, 1, 1 }).reservation.has_value());
    auto config = cfg(4);
    config.memory_reserve_bytes = 100;
    config.memory_recover_bytes = 200;
    config.memory_recover_samples = 2;
    a::controller c(config);
    check("memory above reserve stays within budget",
          c.observe_memory(150) == a::memory_action::within_budget && !c.snapshot().memory_constrained);
    auto first = c.try_admit({ 1, 1, 1, 1 });
    auto second = c.try_admit({ 1, 1, 1, 1 });
    check("memory below reserve constrains once and halves window",
          c.observe_memory(99) == a::memory_action::constrained && c.snapshot().memory_constrained &&
              c.snapshot().window == 2 && c.snapshot().memory_backoffs == 1 && c.snapshot().pressure_events == 1);
    check("constrained admission rejects with memory_pressure",
          c.try_admit({ 1, 1, 1, 1 }).reason == a::rejection::memory_pressure && c.snapshot().memory_rejections == 1);
    check("repeated low sample does not halve again",
          c.observe_memory(50) == a::memory_action::constrained && c.snapshot().window == 2 &&
              c.snapshot().memory_backoffs == 1 && c.snapshot().pressure_events == 1);
    check("constrained epoch holds without growth",
          c.observe_epoch(1.0, true) == a::epoch_action::held && c.snapshot().window == 2);
    check("leases admitted before pressure can finish", first.reservation->finish(a::outcome::valid) &&
                                                            second.reservation->finish(a::outcome::valid) &&
                                                            empty(c.snapshot()));
    check("sample between thresholds keeps constraint",
          c.observe_memory(150) == a::memory_action::constrained && c.snapshot().memory_constrained);
    check("one high sample is pending recovery",
          c.observe_memory(200) == a::memory_action::recovering && c.snapshot().memory_constrained);
    check("drop below recovery threshold restarts streak",
          c.observe_memory(199) == a::memory_action::constrained && c.snapshot().memory_constrained);
    check("two consecutive recovered samples release constraint",
          c.observe_memory(200) == a::memory_action::recovering &&
              c.observe_memory(300) == a::memory_action::recovered && !c.snapshot().memory_constrained);
    check("recovered controller admits again", c.try_admit({ 1, 1, 1, 1 }).reservation.has_value());
    for (auto mutate : { 0, 1, 2 }) {
        auto invalid = cfg();
        if (mutate == 0) {
            invalid.memory_reserve_bytes = 100;
            invalid.memory_recover_bytes = 100;
        } else if (mutate == 1) {
            invalid.memory_reserve_bytes = 100;
            invalid.memory_recover_bytes = 200;
            invalid.memory_recover_samples = 0;
        } else {
            invalid.memory_recover_bytes = 200;
        }
        bool threw = false;
        try {
            a::controller broken(invalid);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check("invalid memory feedback config rejected", threw);
    }
}

static void test_overflow_and_config() {
    const auto max = std::numeric_limits<uint64_t>::max();
    a::controller c({ { max, max, max, max }, max, 1, 1, 1, 1, 0.1 });
    auto job = c.try_admit({ max - 1, max - 1, max - 1, max - 1 });
    check("maximal reservation safely accepted", job.reservation.has_value());
    check("overflowing resource sums rejected", c.try_admit({ 2, 2, 2, 2 }).reason == a::rejection::hard_budget);
    auto final = c.try_admit({ 1, 1, 1, 1 });
    check("exact UINT64_MAX cap accepted without overflow", final.reservation && c.snapshot().used.bytes == max);
    job.reservation->finish(a::outcome::valid);
    final.reservation->finish(a::outcome::valid);
    check("saturated lifetime counters never wrap", one(c) && c.snapshot().valid_pages == max && empty(c.snapshot()));
    auto invalid = cfg();
    invalid.cooldown_epochs = 0;
    bool threw = false;
    try {
        a::controller broken(invalid);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check("invalid config rejected", threw);
}

static void test_threads() {
    a::controller c({ { 8, 12, 12, 12 }, 4, 1, 4, 2, 2, 0.1 });
    std::atomic<bool> go{ false };
    std::atomic<bool> okay{ true };
    std::vector<std::thread> threads;
    for (unsigned n = 0; n < 8; ++n) {
        threads.emplace_back([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            for (unsigned i = 0; i < 128; ++i) {
                auto job = c.try_admit({ 1, 3, 3, 3 });
                if (job.reservation) {
                    const auto m = c.snapshot();
                    if (m.used.pages > 4 || m.used.bytes > 12 || m.used.pixels > 12 || m.used.tokens > 12)
                        okay.store(false);
                    std::this_thread::yield();
                    job.reservation->finish(a::outcome::valid);
                }
            }
        });
    }
    go.store(true, std::memory_order_release);
    for (auto & thread : threads) thread.join();
    const auto m = c.snapshot();
    check("threaded reservations never exceed bounds", okay.load() && empty(m));
    check("threaded completions reconcile all admitted IDs", m.admitted_requests &&
                                                                 m.valid_pages == m.admitted_requests &&
                                                                 m.admitted_requests + m.rejected_requests == 8 * 128);
}

static int crispembed_test_main() {
    test_budgets();
    test_raii_and_outcomes();
    test_adaptation();
    test_pressure();
    test_memory_feedback();
    test_overflow_and_config();
    test_threads();
    std::printf("%u/%u controls passed\n", cases - failures, cases);
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
