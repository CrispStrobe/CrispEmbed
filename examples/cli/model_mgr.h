#pragma once
// model_mgr.h — Auto-download model manager for CrispEmbed.
//
// Resolves model names (e.g., "octen-0.6b") to local GGUF paths,
// downloading from HuggingFace if needed.

#include <string>

namespace crispembed_mgr {

// Cache directory: $CRISPEMBED_CACHE_DIR or the per-user default.
std::string cache_dir();

// Resolve a model argument to a local file path.
// If arg is an existing file, returns it directly.
// If arg is a known model name, downloads from HF if not cached.
// For models under a restricted license (cc-by-nc-*, gemma, lfm1.0, other) the caller
// must either be on a TTY (in which case the user is prompted to accept) or
// pass `accepted_license` matching the model's SPDX tag (or "all"). Without
// acceptance the download is refused even when `auto_download` is true.
// Falls back to the `CRISPEMBED_ACCEPT_LICENSE` env var if `accepted_license`
// is empty.
// Returns empty string on failure.
std::string resolve_model(const std::string & arg, bool auto_download = false,
                          const std::string & accepted_license = "");

// Same as resolve_model, but accepts exactly one licence tag for this call
// only. `accepted_spdx` must be an exact SPDX-style tag; empty, "all" and "*"
// are refused (returns ""). Never prompts on a TTY. CRISPEMBED_ACCEPT_LICENSE
// is still honoured as in resolve_model.
std::string resolve_model_accepting(const std::string & arg, bool auto_download, const std::string & accepted_spdx);

// Licence facts for the registry entry `arg` resolves to (same lookup as
// resolve_model: exact name/filename, then first substring match). Out
// pointers are static registry strings, or nullptr when absent / unknown.
// Returns -1 unknown model, 0 permissive, 1 needs explicit acceptance.
int model_license_info(const std::string & arg, const char ** out_name, const char ** out_spdx,
                       const char ** out_card_url, const char ** out_display_name);

// Offline mode (issue #52): when on, nothing in this process reaches the
// network — resolve_model() only returns files that already exist (explicit
// paths or cached registry entries, companions included) and fails with a
// clear message instead of downloading. On when set_offline(true) was called
// (--offline) or CRISPEMBED_OFFLINE is set to a non-"0" value, or
// HF_HUB_OFFLINE is truthy (1/true/yes/on), matching the Hugging Face tools.
void set_offline(bool offline);
bool offline();

// List available model names
void list_models();

// Registry accessors
int n_models();
const char * model_name(int i);
const char * model_desc(int i);
const char * model_filename(int i);
const char * model_size(int i);
const char * model_license(int i);  // SPDX-style tag, e.g. "apache-2.0",
                                    // "mit", "cc-by-nc-4.0", "gemma", "lfm1.0"
const char * model_card_url(int i); // upstream HuggingFace model card

// Scripts the model's recognition dictionary can emit ("latin+cjk+kana"),
// scanned from the shipped GGUF by tools/scan_model_languages.py. Returns
// nullptr or "" when the model was not scanned — which means UNKNOWN, not
// "no coverage". Only OCR recognizers carry it. Coverage is necessary but
// not sufficient for quality; see docs/LANGUAGES.md.
const char * model_languages(int i);

// Returns true if the given SPDX tag designates a restricted license that
// the user must explicitly accept before redistribution / download.
// Currently: anything matching "cc-by-nc*", "gemma", "llama*", "lfm1.0", "other".
bool license_requires_acceptance(const char * spdx);

// Load-time licence check for weights loaded through the general entry points
// (crispembed_init: embedders, rerankers, ColBERT/SPLADE; GLiNER NER), whose
// architectures are shared by permissive and restricted models alike.
//
// The licence is the registry's when the file name is a registry file name
// (also for a copy outside the cache); otherwise the GGUF's own
// `general.license` (`gguf_license`, may be empty) when that names a
// restricted licence. "other" in GGUF metadata is too vague to check.
//
// Acceptance is the load rule of the restricted OCR engines:
// crispembed_accept_model_license(tag) or the per-licence variable
// (core_license::load_accepted). Download acceptance does not count.
// Unacknowledged loads warn once per licence and continue for one release;
// with CRISPEMBED_ENFORCE_LICENSE_GATE=1 they are refused instead (printed and
// recorded for crispembed_model_license_last_refusal, returns false).
bool require_license_for_load(const char * path, const char * gguf_license, const char * what);

// Acknowledgement gate for face *recognition* models.
//
// Face recognition turns an image into a biometric template. Under the GDPR
// that output is special-category data (Art. 9); building a 1:N identification
// system on top of it is regulated under the EU AI Act (Annex III §1, from
// 2 December 2027). Detection alone (bounding boxes) is not gated.
//
// Returns true when the caller has acknowledged this. Acceptance comes from
// `accepted_flag` (`--accept-biometric`), the `CRISPEMBED_ACCEPT_BIOMETRIC`
// env var, or an interactive [y/N] prompt on a TTY. Off a TTY without
// acknowledgement the call fails closed and returns false.
//
// This is a deliberate speed bump and an audit trail, not a security control:
// CrispEmbed is MIT-licensed and the check is trivially removable. It exists so
// that biometric processing is never something a user starts by accident.
//
// On every success path this also calls crispembed_accept_biometric_use(), so
// the library-level gate in crispembed_face_init() does not ask a second time.
bool accept_biometric_use(const char * model_label, bool accepted_flag);

// Prompt prefixes for optimal retrieval quality.
// Returns nullptr if the model doesn't use prefixes.
const char * get_query_prefix(const char * model_name);
const char * get_passage_prefix(const char * model_name);

} // namespace crispembed_mgr
