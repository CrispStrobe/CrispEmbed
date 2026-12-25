// license_gate.h — the one decision rule for restricted-licence downloads.
//
// A registry model under a restricted licence (cc-by-nc-*, gemma, lfm1.0, ...)
// downloads only when the caller has accepted that licence. Acceptance is
// matched against the model's SPDX-style tag. Two callers share this rule:
//
//   * crispembed_resolve_model / the CLI's --accept-license: the accepted value
//     may be an exact tag, or the blanket "all" / "*".
//   * crispembed_resolve_model_accepting: the app passes the one tag the user
//     consented to for one model. Blanket values are refused there, so an app
//     cannot accept every licence through a per-model consent call.
//
// In both cases CRISPEMBED_ACCEPT_LICENSE is still consulted as before; that
// variable is the operator's own process-wide choice and keeps its meaning.
//
// Header-only so tests/test_license_consent.cpp can check the rule without a
// model, a network or the registry.
//
// Load-time acceptance (second half of this header): an engine whose weights
// are under a restricted licence refuses to LOAD them, wherever they came from
// (registry download, cache, explicit local path, pipeline stage, CLI), until
// the licence is acknowledged. One rule, keyed on the same SPDX-style tag the
// registry uses, accepts it when either holds:
//
//   * crispembed_accept_model_license(tag) was called in this process (the
//     app's explicit per-licence consent; exact tags only),
//   * the licence's per-licence acknowledgement variable is on, e.g.
//     CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1.
//
// Download acceptance (--accept-license, CRISPEMBED_ACCEPT_LICENSE) governs
// registry downloads only and never satisfies the load acknowledgement
// (docs/jina-ocr-license-gate.md).
#pragma once

#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include "env_gate.h"
#include "env_value.h"

namespace core_license {

// "all" and "*" accept every restricted licence.
inline bool is_blanket(const std::string & accepted) {
    return accepted == "all" || accepted == "*";
}

// Does one accepted value cover `spdx`? Blanket values count only when
// `allow_blanket` is set.
inline bool covers(const std::string & accepted, const char * spdx, bool allow_blanket) {
    if (accepted.empty()) return false;
    if (is_blanket(accepted)) return allow_blanket;
    return spdx && accepted == spdx;
}

// Gate decision: the explicit value first, then the environment value
// (nullptr when unset). The environment always allows blanket values, so its
// behaviour does not depend on which API the caller used.
inline bool accepted(const char * spdx, const std::string & accepted_arg, bool allow_blanket_arg,
                     const char * env_value) {
    if (covers(accepted_arg, spdx, allow_blanket_arg)) return true;
    if (env_value && covers(env_value, spdx, true)) return true;
    return false;
}

// ── Load-time acceptance ────────────────────────────────────────────────────

// Licence tags of restricted weights that native engines refuse to load
// without acknowledgement, with the legacy per-licence variable for each.
// Every cc-by-nc* tag shares CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE.
inline const char * legacy_load_env(const char * spdx) {
    if (!spdx) return nullptr;
    if (std::strncmp(spdx, "cc-by-nc", 8) == 0) return "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE";
    if (std::strcmp(spdx, "qwen-research") == 0) return "CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE";
    if (std::strcmp(spdx, "tongyi-qianwen-research") == 0 || std::strcmp(spdx, "tongyi-qianwen") == 0)
        return "CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE";
    if (std::strcmp(spdx, "lfm1.0") == 0) return "CRISPEMBED_ACCEPT_LFM_LICENSE";
    if (std::strcmp(spdx, "oxr") == 0) return "CRISPEMBED_ACCEPT_OXR_LICENSE";
    if (std::strcmp(spdx, "openrail-m") == 0) return "CRISPEMBED_ACCEPT_OPENRAIL_M_LICENSE";
    return nullptr;
}

// Shared summary for every OXR surface (licenses/oxr-LICENSE).
inline constexpr const char * kOxrNotice =
    "OXR License = Apache-2.0 with additional terms: commercial use needs a SoMark license above USD 2M total "
    "funding or annual revenue; online services must credit SoMark OXR; no competing hosted API; see "
    "licenses/oxr-LICENSE";

// Process-wide set of tags accepted through crispembed_accept_model_license.
// Function-local statics, so every translation unit of one library shares them.
inline std::mutex & accepted_mutex() {
    static std::mutex m;
    return m;
}
inline std::set<std::string> & accepted_tags() {
    static std::set<std::string> tags;
    return tags;
}

// Record a per-licence consent for later loads. Only an exact tag is taken:
// empty, "all" and "*" are refused, as in crispembed_resolve_model_accepting.
inline bool accept_for_load(const char * spdx) {
    if (!spdx || !*spdx || is_blanket(spdx)) return false;
    std::lock_guard<std::mutex> lock(accepted_mutex());
    accepted_tags().insert(spdx);
    return true;
}

// Forget every per-licence consent (tests; an app whose user withdrew consent).
inline void reset_load_acceptance() {
    std::lock_guard<std::mutex> lock(accepted_mutex());
    accepted_tags().clear();
}

inline bool load_accepted(const char * spdx) {
    if (!spdx || !*spdx) return false;
    {
        std::lock_guard<std::mutex> lock(accepted_mutex());
        if (accepted_tags().count(spdx)) return true;
    }
    const char * legacy = legacy_load_env(spdx);
    return legacy && core_env::on(legacy);
}

// The most recent load refusal on this thread, so a caller several layers up
// (the OCR pipeline stage) can report the licence rather than "init failed".
inline std::string & last_refusal_slot() {
    static thread_local std::string message;
    return message;
}
inline std::string take_last_refusal() {
    std::string out;
    out.swap(last_refusal_slot());
    return out;
}

// The one message every refusing loader prints.
inline std::string refusal_message(const char * spdx, const char * what, const char * notice) {
    std::string m = std::string(what && *what ? what : "this model") + " is released under the restricted licence '" +
                    (spdx ? spdx : "") + "'";
    if (notice && *notice) m += std::string(" (") + notice + ")";
    const std::string tag = spdx ? spdx : "";
    m += ". Loading it requires acceptance of that licence: ";
    // Older tooling and tests match "Set <VARIABLE>=1 to acknowledge"; keep it.
    if (const char * legacy = legacy_load_env(spdx)) m += std::string("Set ") + legacy + "=1 to acknowledge, or ";
    m += "call crispembed_accept_model_license(\"" + tag +
         "\"). Download acceptance (--accept-license, "
         "CRISPEMBED_ACCEPT_LICENSE) does not cover loading. Acceptance does not grant rights the licence withholds.";
    return m;
}

// Gate for a loader: true when accepted; otherwise prints and records the
// refusal and returns false. `what` names the model, `notice` summarises the
// restriction ("non-commercial use only").
inline bool require_load(const char * spdx, const char * what, const char * notice = nullptr) {
    if (load_accepted(spdx)) return true;
    last_refusal_slot() = refusal_message(spdx, what, notice);
    std::fprintf(stderr, "error: %s\n", last_refusal_slot().c_str());
    return false;
}

// Gate for a loader that refused nothing before: an unacknowledged load warns
// once per licence and process and goes on. CRISPEMBED_ENFORCE_LICENSE_GATE=1
// refuses it already, as require_load() does.
inline bool warn_or_require_load(const char * spdx, const char * what, const char * notice = nullptr) {
    if (load_accepted(spdx)) return true;
    if (core_env::on("CRISPEMBED_ENFORCE_LICENSE_GATE")) return require_load(spdx, what, notice);
    static std::set<std::string> warned;
    {
        std::lock_guard<std::mutex> lock(accepted_mutex());
        if (!warned.insert(spdx ? spdx : "").second) return true;
    }
    std::fprintf(stderr,
                 "warning: %s. Loading continues in this release; a later release will refuse it, as "
                 "CRISPEMBED_ENFORCE_LICENSE_GATE=1 does now.\n",
                 refusal_message(spdx, what, notice).c_str());
    return true;
}

} // namespace core_license
