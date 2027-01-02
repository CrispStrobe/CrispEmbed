// crispembed.h — C API for text embedding inference via ggml.
//
// Usage:
//   crispembed_context * ctx = crispembed_init("model.gguf", 4);
//   float * vec = crispembed_encode(ctx, "Hello world", &n_dim);
//   // vec is [n_dim] L2-normalized embedding
//   crispembed_free(ctx);

#pragma once

#include <stdint.h>
#include <stddef.h>

// DLL export/import on Windows.
// - CRISPEMBED_BUILD:  defined when building the shared library (exports)
// - CRISPEMBED_SHARED: defined when consuming the shared library (imports)
// - neither:           static library use (empty, no attribute)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(CRISPEMBED_BUILD)
#define CRISPEMBED_API __declspec(dllexport)
#elif defined(CRISPEMBED_SHARED)
#define CRISPEMBED_API __declspec(dllimport)
#else
#define CRISPEMBED_API
#endif
#elif defined(__APPLE__)
// Dart FFI finds these symbols dynamically. On Mach-O, `used` also prevents
// Release dead stripping after a static archive member has been loaded.
#define CRISPEMBED_API __attribute__((visibility("default"), used))
#else
#if defined(CRISPEMBED_BUILD)
#define CRISPEMBED_API __attribute__((visibility("default")))
#else
#define CRISPEMBED_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// In C++, `struct crispembed_context;` alone makes `crispembed_context` a
// usable type. In C, callers would have to write `struct crispembed_context *`
// everywhere — so we provide a typedef so plain C consumers can use the bare
// `crispembed_context *` form. (Discovered by the install verification test
// at find_package() time — a C-only consumer of the installed header.)
typedef struct crispembed_context crispembed_context;

// Experimental MinerU2.5-Pro-2604. Requires CRISPEMBED_MINERU25_PRO=1 and a
// profile-marked GGUF from models/convert-mineru25-pro-to-gguf.py. One context
// owns a resident native GGML model; serialize calls on each context.
typedef struct crispembed_mineru_context crispembed_mineru_context;
CRISPEMBED_API crispembed_mineru_context * crispembed_mineru_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_mineru_free(crispembed_mineru_context * ctx);
// Single prompt: RGB/RGBA/gray uint8 pixels, or NULL with zero dimensions for a
// text-only request. Pixels are not layout-resized or region-cropped here.
// max_new_tokens=0 uses the Python blueprint's remaining 8192-token context.
// Returns JSON containing text, raw_text, prompt_ids, token_ids (including EOS),
// grid_thw, eos, capped, confidence and inference_ms. NULL means failure.
// Returned pointers belong to ctx and remain valid until its next call/free.
CRISPEMBED_API const char * crispembed_mineru_predict(crispembed_mineru_context * ctx, const uint8_t * pixels,
                                                      int width, int height, int channels, const char * prompt,
                                                      int max_new_tokens);
// Native two-step *basic* page extraction: PIL layout resize, layout parsing,
// crop/rotation, native recognition and basic OTSL/Markdown rendering. Full
// MinerU document postprocessing is available through Python CrispMinerU's
// two_step_extract, which reuses the pinned upstream helper with native model
// inference. See docs/mineru25-pro.md for the exact contract and limitations.
CRISPEMBED_API const char * crispembed_mineru_extract(crispembed_mineru_context * ctx, const uint8_t * pixels,
                                                      int width, int height, int channels, int image_analysis,
                                                      int max_new_tokens);
// Complete native two-step document route (all mineru-vl-utils c9797cde
// postprocessing translated to C++; no Python). Default on for F16/F32
// models; opt-in only (CRISPEMBED_MINERU25_PRO_FULL_DOC=1) when the loaded GGUF
// has quantized weight tensors; CRISPEMBED_MINERU25_PRO_FULL_DOC=0 disables it. Requires
// CRISPEMBED_MINERU25_PRO=1. options_json (NULL/"" = defaults) accepts
// image_analysis, simple_post_process, handle_equation_block, abandon_list,
// abandon_paratext, enable_table_formula_eq_wrap, not_extract_list,
// allow_truncated_content and table_token_seed (Python random.seed for
// table-image tokens; null = OS entropy like upstream). Returns JSON with the
// upstream-exact "blocks" array and "markdown", per-region receipts and caps.
CRISPEMBED_API const char * crispembed_mineru_extract_document(crispembed_mineru_context * ctx, const uint8_t * pixels,
                                                               int width, int height, int channels,
                                                               const char * options_json, int max_new_tokens);
// Render the last extract_document result: "mineru-json", "mineru-markdown"
// (upstream profile) or the Marker renderers "markdown", "html", "json", "chunks".
CRISPEMBED_API const char * crispembed_mineru_last_document(crispembed_mineru_context * ctx, const char * format);
CRISPEMBED_API const char * crispembed_mineru_last_markdown(const crispembed_mineru_context * ctx);
CRISPEMBED_API const char * crispembed_mineru_last_error(const crispembed_mineru_context * ctx);
// 1 when the full document route is enabled for this context (the resolved
// CRISPEMBED_MINERU25_PRO_FULL_DOC gate, quantization-aware), else 0.
CRISPEMBED_API int crispembed_mineru_full_doc_enabled(const crispembed_mineru_context * ctx);
// 1 when the loaded GGUF contains any quantized tensor type (e.g. Q8_0, Q4_K).
CRISPEMBED_API int crispembed_mineru_is_quantized(const crispembed_mineru_context * ctx);

// Experimental OXR-1.0 recognition and reading order. Requires CRISPEMBED_OXR=1
// and a pinned oxr GGUF. Layout detection is a separate model: the native
// crispembed_oxr_layout_* D-FINE detector below, supplied regions, or an
// external detector service.
// Model inference is native GGML. Serialize all calls on one context.
typedef struct crispembed_oxr_context crispembed_oxr_context;
CRISPEMBED_API crispembed_oxr_context * crispembed_oxr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_oxr_free(crispembed_oxr_context * ctx);
// Exact arbitrary task prompt, uint8 gray/RGB/RGBA image (alpha discarded), or
// NULL pixels with zero dimensions for text-only input. max_new_tokens=0 uses
// the native default of 2048; explicit caps must fit the 32768-token context.
// The published vLLM processor profile is used (200704..921600 pixels), with
// repetition penalty over prompt+completion history. This does not imply
// vLLM BF16 numerical or throughput equivalence. See docs/oxr.md.
// Returns owned-by-context JSON with text/raw_text, input/completion IDs,
// image grid, EOS/cap, finish_reason and timing. NULL means failure.
CRISPEMBED_API const char * crispembed_oxr_predict(crispembed_oxr_context * ctx, const uint8_t * pixels, int width,
                                                   int height, int channels, const char * prompt, int max_new_tokens,
                                                   float repetition_penalty);
CRISPEMBED_API const char * crispembed_oxr_last_error(const crispembed_oxr_context * ctx);

// Experimental OXR-1.0 D-FINE layout detector (layout_analysis/last.pth via
// models/convert-oxr-dfine-to-gguf.py), a JSON view over layout_detect's
// `dfine` architecture. Requires CRISPEMBED_OXR=1 and
// CRISPEMBED_ACCEPT_OXR_LICENSE=1 (OXR License). Serialize calls per context.
typedef struct crispembed_oxr_layout_context crispembed_oxr_layout_context;
CRISPEMBED_API crispembed_oxr_layout_context * crispembed_oxr_layout_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_oxr_layout_free(crispembed_oxr_layout_context * ctx);
// One uint8 gray/RGB/RGBA page (alpha discarded, like cv2.IMREAD_COLOR). Returns
// owned-by-context JSON identical in structure to the OXR layout service's
// /inference body for a one-page batch:
//   {"status":"success","params":{},"data":{"labels":[[int...]],
//    "boxes":[[[x1,y1,x2,y2]...]],"scores":[[float...]]}}
// with all 300 candidates in service order (top-k score descending). A finite
// confidence in [0,1] applies the service's `confidence` form field (keep
// score >= confidence; params echo it); NaN or a negative value means none.
// NULL means failure (see last_error).
CRISPEMBED_API const char * crispembed_oxr_layout_detect(crispembed_oxr_layout_context * ctx, const uint8_t * pixels,
                                                         int width, int height, int channels, float confidence);
// Timings (ms) of the last detect call as JSON: preprocess/encoder/decoder/postprocess/total.
CRISPEMBED_API const char * crispembed_oxr_layout_timings(crispembed_oxr_layout_context * ctx);
CRISPEMBED_API const char * crispembed_oxr_layout_last_error(const crispembed_oxr_layout_context * ctx);
// Experimental native OXR document route (CRISPEMBED_OXR_NATIVE_DOC=1 as well
// as CRISPEMBED_OXR=1): the translated original SoMarkAI/OXR @ c1a1dcb3
// document helper (layout validation/threshold/NMS, crops, prompt routing,
// native reading order with repair/XY-Cut++ fallback, recovery, content
// postprocessing, cleanup, upstream JSON and Markdown). Layout detection is
// supplied: one D-FINE candidate per region, before filtering.
typedef struct crispembed_oxr_layout_region {
    int label;             // 0 Caption, 1 Footnote, 2 Formula, 3 Text, 4 Page-footer, 5 Page-header,
                           // 6 Picture, 7 Title, 8 Table, 9 Code Block, 10 Stamp, 11 Chemical Structure
    double x1, y1, x2, y2; // page pixel coordinates
    double score;          // detector confidence 0..1
} crispembed_oxr_layout_region;
// pixels/widths/heights/channels: n_pages uint8 gray/RGB/RGBA pages. Supply
// regions (flat, region_counts[p] per page) or layout_json (the official
// D-FINE /inference batch response), not both. options_json may be NULL; see
// docs/oxr.md. Returns owned upstream-shaped JSON
// {"file_name","outputs":{"json","markdown"},"metadata"}; NULL on failure.
CRISPEMBED_API const char * crispembed_oxr_process_pages(crispembed_oxr_context * ctx, const uint8_t * const * pixels,
                                                         const int * widths, const int * heights, const int * channels,
                                                         int n_pages, const crispembed_oxr_layout_region * regions,
                                                         const int * region_counts, const char * layout_json,
                                                         const char * options_json);
// Attach the default layout provider: an OXR D-FINE GGUF (layout.arch="dfine",
// models/convert-oxr-dfine-to-gguf.py, F32). With it, process_pages accepts
// NULL regions and NULL layout_json and detects each page natively; the route
// then filters candidates exactly as for a service response. NULL/"" detaches.
// Returns 1 on success, 0 on failure (see last_error).
CRISPEMBED_API int crispembed_oxr_document_layout_model(crispembed_oxr_context * ctx, const char * model_path,
                                                        int n_threads);
// JSON array of every native request of the last document call (kept on failure).
CRISPEMBED_API const char * crispembed_oxr_last_trace(const crispembed_oxr_context * ctx);
// Render the last native document through CrispEmbed's shared document model:
// "markdown", "html", "json" or "chunks" (marker_document renderers).
CRISPEMBED_API const char * crispembed_oxr_render_document(crispembed_oxr_context * ctx, const char * format);

// Model hyperparameters (read-only after init)
typedef struct crispembed_hparams {
    int32_t n_vocab;
    int32_t n_max_tokens;   // max sequence length
    int32_t n_embd;         // embedding dimension (hidden size)
    int32_t n_head;         // attention heads
    int32_t n_layer;        // transformer layers
    int32_t n_intermediate; // FFN intermediate size
    int32_t n_output;       // output embedding dimension (may differ from n_embd)
    float layer_norm_eps;
    int32_t n_experts;         // MoE: total number of experts (0 = dense FFN)
    int32_t n_experts_per_tok; // MoE: top-K routing (e.g. 2)
} crispembed_hparams;

// Initialize: load GGUF model, allocate ggml backends.
// n_threads: CPU threads for matmul (0 = auto).
// The n_threads contract holds for EVERY *_init in this header: a value
// <= 0 selects the auto default, min(4, hardware cores) — 1 on WASM builds
// without pthreads — and a positive value is used as given. (Until issue
// #45 the "0 = auto" promise was unimplemented and 0 clamped to a single
// thread; bindings that pass 0 now get the documented behavior.)
// Returns NULL on failure.
CRISPEMBED_API crispembed_context * crispembed_init(const char * model_path, int n_threads);

// Set the process-global GPU backend preference (issue #214 semantics):
// "metal", "cuda", "vulkan", ... matched case-insensitively against the ggml
// device/registry names. Call once at startup, BEFORE any *_init. NULL or ""
// = auto (ggml_backend_init_best). An unavailable preference warns on stderr
// and falls back to auto. This selects among GPU backends only; use the
// per-engine *_FORCE_CPU environment variables to force CPU.
CRISPEMBED_API void crispembed_set_gpu_backend(const char * name);

// Load extra ggml backend modules into this process — e.g. the CUDA backend
// module from a crispembed-cuda-backend-<platform> release archive, which works
// with the CPU and Vulkan runtimes of releases built from the same ggml commit.
// `path` is a module file (ggml-cuda.dll / libggml-cuda.so) or a directory of
// them; on Windows the NVIDIA runtime DLLs next to the module are pre-loaded.
// Call before any *_init, then select the device with crispembed_set_gpu_backend
// ("cuda"). Returns the number of backends registered (0: see stderr).
// The CLI and server call this with $CRISPEMBED_BACKEND_PATH when it is set.
CRISPEMBED_API int crispembed_load_backends(const char * path);

// Set Matryoshka output dimension. 0 = use model default.
// Must be <= model's native dimension. The embedding is truncated
// and re-normalized to the specified dimension.
CRISPEMBED_API void crispembed_set_dim(crispembed_context * ctx, int dim);

// Set a text prefix prepended to all inputs before tokenization.
// Pass NULL or "" to clear. Typical values:
//   "query: "                                   (E5, Jina)
//   "search_query: " / "search_document: "      (Nomic)
//   "Represent this sentence for searching relevant passages: "  (BGE)
CRISPEMBED_API void crispembed_set_prefix(crispembed_context * ctx, const char * prefix);

// Get the current prefix (empty string if none set).
CRISPEMBED_API const char * crispembed_get_prefix(const crispembed_context * ctx);

// LoRA adapter hot-swap (decoder models with per-task LoRA, e.g. Jina v5).
// Returns 1 on success, 0 on failure (no such adapter, not a decoder model,
// model has no LoRA). Pass NULL or "" to deactivate all adapters (base only).
CRISPEMBED_API int crispembed_set_lora(crispembed_context * ctx, const char * adapter_name);

// Get the currently active LoRA adapter name. Returns "" if none active.
CRISPEMBED_API const char * crispembed_get_lora(const crispembed_context * ctx);

// List available LoRA adapters. Sets *out_names to a null-terminated array
// of strings and *out_count to the number of adapters. The pointers are
// owned by the context and valid until crispembed_free().
// Returns 0 if no LoRA adapters are available.
CRISPEMBED_API int crispembed_list_lora(const crispembed_context * ctx, const char *** out_names, int * out_count);

// Get model hyperparameters.
CRISPEMBED_API const crispembed_hparams * crispembed_get_hparams(const crispembed_context * ctx);

// Model registry / auto-download helpers shared by the CLI and wrappers.
CRISPEMBED_API const char * crispembed_cache_dir(void);
CRISPEMBED_API const char * crispembed_resolve_model(const char * arg, int auto_download);
// Per-call licence acceptance for apps that ask their user for consent per
// model. Behaves like crispembed_resolve_model, but accepts exactly one
// restricted licence, `accepted_spdx`, for this call only — nothing is stored
// and no environment variable is touched. `accepted_spdx` must be an exact
// SPDX-style tag as reported by crispembed_model_license_info (for example
// "cc-by-nc-4.0"); NULL, "", "all" and "*" are refused and return "". A model
// whose licence differs from `accepted_spdx` is refused. Never prompts on a
// TTY. CRISPEMBED_ACCEPT_LICENSE, if the operator set it, still applies.
// Returns the resolved path, or "" on failure. Valid until the next call.
CRISPEMBED_API const char * crispembed_resolve_model_accepting(const char * arg, int auto_download,
                                                               const char * accepted_spdx);
// Licence facts for the registry entry `name` resolves to (the same entry
// crispembed_resolve_model would fetch). Each out pointer may be NULL; on
// return it points at a static string that lives for the process, or is NULL
// when the model is unknown or the field is unset:
//   out_name          canonical registry name
//   out_spdx          SPDX-style licence tag, e.g. "cc-by-nc-4.0"
//   out_card_url      upstream model card URL (the licence terms live there)
//   out_display_name  human-readable registry description
// Returns -1 for an unknown model, 0 for a permissive licence, 1 when a
// download needs explicit acceptance (crispembed_resolve_model_accepting).
CRISPEMBED_API int crispembed_model_license_info(const char * name, const char ** out_name, const char ** out_spdx,
                                                 const char ** out_card_url, const char ** out_display_name);
// Load-time licence acceptance. Engines whose weights carry a restricted
// licence refuse to load them — from the registry, the cache, an explicit
// local path, a pipeline stage or the CLI — until it is acknowledged:
//   qwen-research            TeleOCR, Qwen2.5-VL-3B derivatives (qwen2vl-3b,
//                            nanonets-ocr-s, uni-mumer-qwen2.5-vl-3b), Marker
//   tongyi-qianwen-research  GOT-OCR2
//   lfm1.0                   LFM2-VL
//   oxr                      OXR-1.0 OCR / D-FINE layout / document route
//   cc-by-nc-4.0             Jina OCR v1 (and CC BY-NC metadata), Transcoda
//   cc-by-nc-sa-3.0          PosFormer (CROHME)
// A load is accepted when crispembed_accept_model_license(tag) was called in
// this process, or when the licence's acknowledgement variable is on
// (CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE, _TONGYI_QIANWEN_LICENSE,
// _LFM_LICENSE, _OXR_LICENSE, _CC_BY_NC_LICENSE for every cc-by-nc* tag).
// Download acceptance (--accept-license, CRISPEMBED_ACCEPT_LICENSE,
// crispembed_resolve_model_accepting) does not cover loading. A refused load
// prints the licence and these options; the OCR pipeline reports it through
// crispembed_ocr_pipeline_last_error. Engine feature gates such as
// CRISPEMBED_TELEOCR=1 still apply separately.
//
// crispembed_accept_model_license records the user's consent to exactly one
// tag for the rest of the process (crispembed_resolve_model_accepting does
// not). NULL, "", "all" and "*" are refused. Returns 1 when recorded, else 0.
// Thread-safe; call before the load.
CRISPEMBED_API int crispembed_accept_model_license(const char * spdx);
// 1 when a load of weights under `spdx` is currently acknowledged by any of
// the routes above, else 0. Never prompts.
CRISPEMBED_API int crispembed_model_license_load_accepted(const char * spdx);
// Withdraw every consent recorded by crispembed_accept_model_license
// (environment variables are not changed). Contexts already loaded stay loaded.
CRISPEMBED_API void crispembed_reset_model_license_acceptance(void);
// The most recent load refusal on the CALLING thread (the message above), or
// "" when none. crispembed_ocr_model_init clears it first, so after a NULL
// return a non-empty value means the licence, not the file, stopped the load.
// Valid until the next refusal on this thread.
CRISPEMBED_API const char * crispembed_model_license_last_refusal(void);
// Offline mode: when on, crispembed_resolve_model never touches the network —
// it returns cached/local files only and fails with a message otherwise. Also
// enabled by CRISPEMBED_OFFLINE=1 or a truthy HF_HUB_OFFLINE, even when
// crispembed_set_offline(0) was called. crispembed_is_offline() reports the
// effective state.
CRISPEMBED_API void crispembed_set_offline(int offline);
CRISPEMBED_API int crispembed_is_offline(void);
// Get recommended prefix for a model. Returns NULL if not needed.
CRISPEMBED_API const char * crispembed_query_prefix(const char * model_name);
CRISPEMBED_API const char * crispembed_passage_prefix(const char * model_name);

// Context-based lookup — prefers colbert.query_prefix / colbert.document_prefix
// from GGUF metadata, falls back to the name table.
CRISPEMBED_API const char * crispembed_ctx_query_prefix(const crispembed_context * ctx);
CRISPEMBED_API const char * crispembed_ctx_passage_prefix(const crispembed_context * ctx);

CRISPEMBED_API int crispembed_n_models(void);
CRISPEMBED_API const char * crispembed_model_name(int index);
CRISPEMBED_API const char * crispembed_model_desc(int index);
CRISPEMBED_API const char * crispembed_model_filename(int index);
CRISPEMBED_API const char * crispembed_model_size(int index);
CRISPEMBED_API const char * crispembed_model_license(int index);
CRISPEMBED_API const char * crispembed_model_card_url(int index);

// Read-only, exact-name download metadata. This fixed v1 layout is additive;
// future layouts use a new type/function rather than extending this struct.
// All non-NULL strings point to immutable registry storage for process lifetime.
// sha256 is NULL when the registry has no pin; never infer a digest from a URL.
typedef struct crispembed_model_download_file_v1 {
    const char * filename;
    const char * url;
    const char * sha256;
} crispembed_model_download_file_v1;

typedef struct crispembed_model_download_info_v1 {
    const char * name;
    const char * license;
    const char * model_card_url;
    int requires_license_acceptance;
    crispembed_model_download_file_v1 primary;
    crispembed_model_download_file_v1 companion;
    int has_companion;
} crispembed_model_download_info_v1;

// 1 = exact name found, 0 = unknown name, -1 = NULL argument.
// A non-NULL out is cleared before lookup, including failure/unknown results.
// No fuzzy/filename/path matching, cache access, license acceptance, environment
// mutation or networking occurs. A declared but incomplete companion is exposed
// with its missing strings NULL so callers can reject it. This is metadata,
// not permission to download or evidence that an unpinned payload is trusted.
CRISPEMBED_API int crispembed_get_model_download_info_v1(const char * exact_name,
                                                         crispembed_model_download_info_v1 * out);

// Encode a single text string. Returns a pointer to a float array of
// length *out_n_dim (the model's output embedding dimension). The
// returned pointer is valid until the next encode() call or free().
// The embedding is L2-normalized.
CRISPEMBED_API const float * crispembed_encode(crispembed_context * ctx, const char * text, int * out_n_dim);

// Encode a batch of texts. Returns embeddings as a flat array
// [n_texts * dim]. Pointer valid until next call or free().
CRISPEMBED_API const float * crispembed_encode_batch(crispembed_context * ctx, const char ** texts, int n_texts,
                                                     int * out_n_dim);

// Number of tokenizer ids (specials included, padding excluded) the last
// successful crispembed_encode_batch call fed to the model, for API usage
// accounting. Returns -1 when it was not observed: no successful batch yet,
// a failed batch, or a model family that tokenizes internally (LFM2,
// typed-decision, UltraBERT).
CRISPEMBED_API int64_t crispembed_last_prompt_tokens(const crispembed_context * ctx);

// ---------------------------------------------------------------------------
// Sparse retrieval (BGE-M3 sparse head, SPLADE-style)
// ---------------------------------------------------------------------------

// Returns 1 if this model has a sparse projection head.
CRISPEMBED_API int crispembed_has_sparse(const crispembed_context * ctx);

// Encode text to a sparse term-weight vector over the input vocabulary.
// On success: *out_indices[i] = vocab token id, *out_values[i] = weight (> 0).
// Buffers are owned by ctx and valid until the next call on this ctx.
// Returns the number of non-zero entries (0 on failure or no non-zeros).
CRISPEMBED_API int crispembed_encode_sparse(crispembed_context * ctx, const char * text, const int32_t ** out_indices,
                                            const float ** out_values);

// ---------------------------------------------------------------------------
// Multi-vector retrieval (ColBERT-style)
// ---------------------------------------------------------------------------

// Returns 1 if this model has a ColBERT projection head.
CRISPEMBED_API int crispembed_has_colbert(const crispembed_context * ctx);

// Encode text to per-token L2-normalized embeddings.
// Returns flat [*out_n_tokens * *out_dim] array. Valid until next call or free().
CRISPEMBED_API const float * crispembed_encode_multivec(crispembed_context * ctx, const char * text, int * out_n_tokens,
                                                        int * out_dim);

// ColBERT MaxSim scoring: score = sum_i(max_j(dot(Q[i], D[j])))
// Q and D must be L2-normalized per-token embeddings.
// Returns the late interaction score (higher = more relevant).
CRISPEMBED_API float crispembed_colbert_score(const float * query_vecs, int n_query, const float * doc_vecs, int n_doc,
                                              int dim);

// Batch ColBERT scoring: score K documents against one query.
// doc_vecs_list[k] points to [doc_n_tokens[k] * dim] float arrays.
// Writes K scores to out_scores. Returns 0 on success.
CRISPEMBED_API int crispembed_colbert_score_batch(const float * query_vecs, int n_query, const float ** doc_vecs_list,
                                                  const int * doc_n_tokens, int n_docs, int dim, float * out_scores);

// ---------------------------------------------------------------------------
// Per-token contextual embeddings (any encoder model)
// ---------------------------------------------------------------------------

// Encode text to per-token L2-normalised final hidden states. Unlike
// encode_multivec, this works on any encoder model — it skips the ColBERT
// projection and returns the encoder's raw output directly. Designed for
// SimAlign-style word aligners that take cosine similarity of contextual
// token embeddings across two languages.
//
// Returns a flat [*out_n_tokens × *out_dim] array valid until the next
// encode_* call. NULL on decoder models or tokenisation failure.
CRISPEMBED_API const float * crispembed_encode_tokens(crispembed_context * ctx, const char * text, int * out_n_tokens,
                                                      int * out_dim);

// Same as encode_tokens but returns RAW (unnormalized) hidden states.
// Required for token classification (NER) where the classifier head was
// trained on unnormalized encoder output.
CRISPEMBED_API const float * crispembed_encode_tokens_raw(crispembed_context * ctx, const char * text,
                                                          int * out_n_tokens, int * out_dim);

// After encode_tokens, returns a pointer to the [n_tokens] vocab IDs of the
// returned embeddings. Valid until the next encode_* call.
CRISPEMBED_API const int32_t * crispembed_last_token_ids(const crispembed_context * ctx);

// Look up the surface form of a vocab token by id. Returns "" (empty) for
// out-of-range ids. Pointer is owned by the context.
CRISPEMBED_API const char * crispembed_token_str(const crispembed_context * ctx, int32_t id);

// Tokenizer family. Callers use this to interpret subword markers:
//   1 = WordPiece (## prefix continues a word)
//   2 = SentencePiece (U+2581 ▁ prefix starts a new word)
//   3 = BPE (a word start is "Ġ" in byte-level vocabularies, "▁" in SentencePiece-style ones)
//   0 = unknown
CRISPEMBED_API int crispembed_tokenizer_kind(const crispembed_context * ctx);

// ---------------------------------------------------------------------------
// Word alignment (awesome-align, SimAlign)
// ---------------------------------------------------------------------------
// Links the words of a sentence to the words of its translation with an encoder
// that knows both languages (mBERT, XLM-R, RoBERTa and models derived from them). The caller splits both sentences into words, punctuation
// separated; link indices refer to those arrays. The context's text prefix is
// not applied. See docs/word-alignment.md.

enum {
    CRISPEMBED_WORD_ALIGN_AUTO = 0,     // the GGUF's crispembed.word_align.method, else SimAlign
    CRISPEMBED_WORD_ALIGN_AWESOME = 1,  // bidirectional softmax/entmax over raw dot products
    CRISPEMBED_WORD_ALIGN_SIMALIGN = 2, // matching on cosine similarity
};
enum { CRISPEMBED_WORD_ALIGN_SOFTMAX = 0, CRISPEMBED_WORD_ALIGN_ENTMAX15 = 1 };
enum {
    CRISPEMBED_WORD_ALIGN_INTER = 0,   // mutual argmax: highest precision
    CRISPEMBED_WORD_ALIGN_ITERMAX = 1, // mutual argmax plus one damped round: balanced
    CRISPEMBED_WORD_ALIGN_MWMF = 2,    // maximum-weight matching: highest recall
    CRISPEMBED_WORD_ALIGN_FWD = 3,     // argmax per source token
    CRISPEMBED_WORD_ALIGN_REV = 4,     // argmax per target token
};

typedef struct crispembed_word_align_params {
    int method;              // CRISPEMBED_WORD_ALIGN_AUTO / _AWESOME / _SIMALIGN
    int layer;               // hidden state to align on; -1 = the GGUF's layer, else 8 or the last (0 = embeddings)
    int extraction;          // awesome: _SOFTMAX (default) or _ENTMAX15
    float softmax_threshold; // awesome + softmax: minimum probability in both directions, default 0.001
    int matching;            // simalign: _INTER / _ITERMAX (default) / _MWMF / _FWD / _REV
    int average_words;       // simalign: 0 = match subwords (default), 1 = match averaged word vectors
    float distortion;        // simalign: penalty for links far from the diagonal, 0 (default) to 1
    int window;              // > 0: divide texts of several sentences, see below; 0 (default): only if too long
} crispembed_word_align_params;

typedef struct crispembed_word_link {
    int32_t src; // index into src_words
    int32_t tgt; // index into tgt_words
    float score; // 0..1; awesome: link probability, simalign: (cosine + 1) / 2, times the distortion penalty
} crispembed_word_link;

CRISPEMBED_API crispembed_word_align_params crispembed_word_align_default_params(void);

// Returns the number of links, ordered by (src, tgt), or -1 on failure (see
// crispembed_word_align_error). params may be NULL for the defaults. *out_links
// is owned by ctx and valid until the next crispembed_word_align call.
//
// Both methods were made for single sentences and link more words wrongly the
// longer a text is. For paragraphs set `window`: the texts are divided at sentence
// ends that belong together, which are looked for in windows of that many subwords
// (128 is a good value), and each part is aligned alone. Without sentence ends,
// overlapping windows are aligned. Texts beyond the encoder's limit (510 subwords for
// mBERT and XLM-R) are always divided.
CRISPEMBED_API int crispembed_word_align(crispembed_context * ctx, const char * const * src_words, int n_src,
                                         const char * const * tgt_words, int n_tgt,
                                         const crispembed_word_align_params * params,
                                         const crispembed_word_link ** out_links);

// The unnormalized hidden states alignment runs on, for callers with their own
// matching: row-major [*out_n_tokens, *out_dim] without special tokens, plus the
// word index of each row. layer as in crispembed_word_align_params. NULL on
// failure. Owned by ctx and valid until the next encode call.
CRISPEMBED_API const float * crispembed_encode_words(crispembed_context * ctx, const char * const * words, int n_words,
                                                     int layer, const int32_t ** out_word_ids, int * out_n_tokens,
                                                     int * out_dim);
CRISPEMBED_API const char * crispembed_word_align_error(const crispembed_context * ctx);

// Typed schema decisions (choice, score, noul). Opt-in CPU backend:
// CRISPEMBED_GEMMA_DECISION=1. JSON request: {state,questions,workflow?}.
// Returns {question_id:{kind,label,value,confidence,probabilities,expected_level}}.
// Context-owned output; NULL on invalid/unsupported input. Multiple options are
// scored jointly; use decision_error for the reason. Not thread-safe per context.
CRISPEMBED_API int crispembed_has_decision(const crispembed_context * ctx);
CRISPEMBED_API const char * crispembed_decide_json(crispembed_context * ctx, const char * request_json);
// Score already-normalized state/question/option embeddings without encoding.
// state/question: 768 floats; options: [n_options,768]; type: 0 choice,1 score,2 noul.
// logits/probabilities: caller-owned [n_options]. Returns 1 on success, 0 on failure.
CRISPEMBED_API int crispembed_decision_scores(crispembed_context * ctx, const float * state, const float * question,
                                              const float * options, int n_options, int question_type, float * logits,
                                              float * probabilities);
CRISPEMBED_API const char * crispembed_decision_error(const crispembed_context * ctx);

// LFM2 bidirectional masked encoder. Enabled by default for official masked encoders on CPU; GPU requires
// CRISPEMBED_LFM2_ENCODER=1 until GPU reference parity is validated.
CRISPEMBED_API int crispembed_has_masked_lm(const crispembed_context * ctx);
// Project only <|mask|> rows through the tied LM head; no prefix is applied.
// Returns [*out_n_masks, *out_vocab] RAW logits and token positions (including
// BOS), owned by ctx until the next call. Multiple masks are evaluated jointly
// in one forward, not filled sequentially. NULL on unsupported/no-mask input;
// output counts and positions are cleared on failure.
CRISPEMBED_API const float * crispembed_masked_logits(crispembed_context * ctx, const char * text, int * out_n_masks,
                                                      int * out_vocab, const int32_t ** out_positions);
// Decoded LFM2 token bytes. Explicit length preserves embedded NUL and partial
// UTF-8 pieces. Owned by ctx for its lifetime; NULL for unsupported models/IDs.
CRISPEMBED_API const char * crispembed_token_bytes(const crispembed_context * ctx, int32_t id, int * out_size);

// ---------------------------------------------------------------------------
// Reranker / cross-encoder
// ---------------------------------------------------------------------------

// Returns 1 if this model has a classifier head (reranker).
CRISPEMBED_API int crispembed_is_reranker(const crispembed_context * ctx);

// Score a (query, document) pair. Returns raw logit (higher = more relevant).
// The model must be a cross-encoder (crispembed_is_reranker() == 1).
CRISPEMBED_API float crispembed_rerank(crispembed_context * ctx, const char * query, const char * document);

// Batch rerank: score multiple documents against the same query in one call.
// Classifier weights are cached after the first call (avoids 4MB GPU→CPU
// transfer per document). Returns number of documents scored.
CRISPEMBED_API int crispembed_rerank_batch(crispembed_context * ctx, const char * query, const char ** documents,
                                           int n_docs, float * out_scores);

// ---------------------------------------------------------------------------
// Audio encoding (omnimodal embedding models)
// ---------------------------------------------------------------------------

// Returns 1 if this context can encode raw audio into the model's shared
// embedding space (e.g. BidirLM-Omni). Audio support is provided by the
// crisp_audio sibling library — built only if CRISP_AUDIO_DIR was found
// at configure time.
CRISPEMBED_API int crispembed_has_audio(const crispembed_context * ctx);

// Encode raw 16 kHz mono float32 PCM into a single L2-normalized vector
// in the model's shared embedding space (same dim as crispembed_encode()
// text output, suitable for cross-modal cosine similarity).
//
// On success returns a buffer of *out_dim floats, owned by ctx and valid
// until the next call on this ctx (or crispembed_free). Returns NULL on
// failure (no audio tower, malformed input, etc.).
CRISPEMBED_API const float * crispembed_encode_audio(crispembed_context * ctx, const float * pcm_samples, int n_samples,
                                                     int * out_dim);

// ---------------------------------------------------------------------------
// Image encoding (omnimodal embedding models)
// ---------------------------------------------------------------------------

// Returns 1 if this context has a vision tower (visual.* tensors in the
// GGUF). Determined lazily — the first encode_image call confirms.
CRISPEMBED_API int crispembed_has_vision(const crispembed_context * ctx);

// Encode a flat (n_patches × in_C·T_patch·P²) pixel-patch buffer into a
// single L2-normalized vector in the model's shared embedding space (mean
// pooled over merged tokens). Suitable for cross-modal cosine similarity.
//
// pixel_patches: float32, shape (n_patches, 1536) row-major — produced
//   by the Python preprocessor (Qwen2VLImageProcessorFast or equivalent).
// grid_thw: int32, shape (n_images, 3) — (t, h_patches, w_patches) per image.
//
// Returns a buffer of *out_dim floats, owned by ctx and valid until the next
// call. Returns NULL on failure (no vision tower, malformed input).
CRISPEMBED_API const float * crispembed_encode_image(crispembed_context * ctx, const float * pixel_patches,
                                                     int n_patches, const int32_t * grid_thw, int n_images,
                                                     int * out_dim);

// Raw (un-pooled, un-normalized) vision tower output. Returns a single
// concatenated buffer of layout:
//   [image_embeds (n_merged × dim), deepstack_0, deepstack_1, ..., deepstack_{k-1}]
// each slab being (n_merged × dim) row-major.
//
// out_n_merged, out_dim, out_n_deepstack get the per-slab shape and the
// number of deepstack slabs. Total floats = (1 + n_deepstack) * n_merged * dim.
//
// Used by the parity test in tests/test_bidirlm_vision.py to compare against
// HF's BidirLMOmniVisionModel(...) tuple output.
//
// Buffer owned by ctx and valid until the next call.
CRISPEMBED_API const float * crispembed_encode_image_raw(crispembed_context * ctx, const float * pixel_patches,
                                                         int n_patches, const int32_t * grid_thw, int n_images,
                                                         int * out_n_merged, int * out_dim, int * out_n_deepstack);

// Text-conditioned multimodal embedding. The decoder runs over `text` with
// the vision tower's `image_embeds` rows spliced into `inputs_embeds` at
// every `image_token_id` placeholder, and `deepstack_features[k]` added at
// the same positions after the k-th transformer layer. 3D MRoPE position
// ids are derived from `grid_thw`. The result is a single L2-normalized
// vector in the model's shared embedding space.
//
// `text` is expected to already contain the right number of `image_token_id`
// placeholders (`(t * h * w) / spatial_merge_size²` per image). Build it
// with the HF chat template / Qwen2VL processor, or via `python/crispembed/image.py`
// helpers — see examples/demo/bidirlm_image_text.py.
//
// Returns NULL if the model has no vision tower, no MRoPE metadata, or if
// the placeholder count does not match the merged-token count.
CRISPEMBED_API const float * crispembed_encode_text_with_image(crispembed_context * ctx, const char * text,
                                                               const float * pixel_patches, int n_patches,
                                                               const int32_t * grid_thw, int n_images, int * out_dim);

// Lower-level variant that takes pre-tokenized int32 token ids instead of a
// text string. Use this when you need byte-identical parity with the HF
// reference path (it shares its tokenizer state) — it skips CrispEmbed's
// internal BPE tokenizer entirely. `n_tokens` is the length of `token_ids`.
//
// Same multimodal semantics as `crispembed_encode_text_with_image` (image
// splice + DeepStack injection + 3D MRoPE). Returns L2-normalized vector,
// owned by ctx, valid until the next call.
CRISPEMBED_API const float * crispembed_encode_with_image_ids(crispembed_context * ctx, const int32_t * token_ids,
                                                              int n_tokens, const float * pixel_patches, int n_patches,
                                                              const int32_t * grid_thw, int n_images, int * out_dim);

// In-process file-based image embedding. Loads the image (JPG/PNG/BMP/…)
// from disk via stb_image, runs CrispEmbed's C++ preprocessor (smart_resize
// + bilinear + OpenAI CLIP normalize + Qwen2VL patchify), then runs the
// vision tower. Returns a single L2-normalized cross-modal vector, mean
// pooled over merged tokens.
//
// PARITY CAVEAT: the C++ preprocessor uses bilinear resize (vs torchvision
// bicubic + antialias used by HF). Expect cosine ≈ 0.95–0.98 on real
// photographs. Use the Python wrapper (`crispembed.image.preprocess_image`)
// for byte-tight parity testing against HF. The native path is for runtime
// use without the `transformers` dependency (CLI, mobile, server hot path).
//
// Returns NULL on disk read / decode failure or if the model has no vision
// tower.
CRISPEMBED_API const float * crispembed_encode_image_file(crispembed_context * ctx, const char * image_path,
                                                          int * out_dim);

// In-process file-based image-conditioned text embedding. Same parity
// caveat as crispembed_encode_image_file. `text` must contain the right
// number of `image_token_id` placeholders for the (resized) grid that
// smart_resize will produce — easiest is to call crispembed_preprocess_image
// first to learn `grid_thw`, then build the text template.
CRISPEMBED_API const float * crispembed_encode_text_with_image_file(crispembed_context * ctx, const char * text,
                                                                    const char * image_path, int * out_dim);

// Standalone preprocessor (no inference): runs the C++ image preprocessor
// on `image_path` and returns the flat (n_patches, 1536) float buffer plus
// the (1, 3) grid_thw triplet. Buffers are owned by ctx and valid until the
// next preprocessor call. Returns NULL on disk read / decode failure.
//
// Useful for building text templates before calling
// crispembed_encode_with_image_ids: count = (h * w) / spatial_merge_size².
CRISPEMBED_API const float * crispembed_preprocess_image(crispembed_context * ctx, const char * image_path,
                                                         int * out_n_patches, int * out_row_dim,
                                                         int32_t out_grid_thw[3]);

// Preprocess an already-decoded interleaved uint8 RGB(A) buffer. Skips the
// stb_image JPEG/PNG decode step — useful when the caller has already
// decoded with PIL/libjpeg-turbo (matching HF Qwen2VLImageProcessorFast)
// and wants byte-tight pixel-value parity through the resize/normalize/
// patchify pipeline.
//
// `rgb` must be (height, width, channels) row-major uint8. `channels`
// must be 3 or 4 (alpha is dropped).
//
// Same output contract as crispembed_preprocess_image. Buffers owned by
// ctx, valid until the next preprocessor call.
CRISPEMBED_API const float * crispembed_preprocess_image_rgb(crispembed_context * ctx, const uint8_t * rgb, int height,
                                                             int width, int channels, int * out_n_patches,
                                                             int * out_row_dim, int32_t out_grid_thw[3]);

// Optional document deskew for every file/RGB image path on this context
// (crispembed_encode_image_file, crispembed_encode_text_with_image_file,
// crispembed_preprocess_image, crispembed_preprocess_image_rgb). When enabled,
// the decoded image runs through the scan_cleanup consensus skew detector
// (Hough cross-checked against differential-square-sum) and is rotated
// (bilinear, white fill) before smart_resize whenever a skew is confirmed.
// Disabled by default — enable for scanned-document embeddings only; natural
// photographs should stay un-rotated. `max_angle_deg` caps the correction
// (pass <= 0 to keep the current value; initial default 15°).
CRISPEMBED_API void crispembed_set_image_deskew(crispembed_context * ctx, int enable, float max_angle_deg);

// ---------------------------------------------------------------------------
// Standalone ViT image embedding (SigLIP, CLIP)
// ---------------------------------------------------------------------------

typedef struct crispembed_vit_context crispembed_vit_context;

// Load a ViT model from GGUF. Returns NULL on failure.
CRISPEMBED_API crispembed_vit_context * crispembed_vit_init(const char * model_path, int n_threads);

// Get embedding dimension.
CRISPEMBED_API int crispembed_vit_dim(const crispembed_vit_context * ctx);

// Encode an image file. Returns pointer to *out_dim floats,
// owned by ctx, valid until next call. Returns NULL on failure.
CRISPEMBED_API const float * crispembed_vit_encode_file(crispembed_vit_context * ctx, const char * image_path,
                                                        int * out_dim);

// Optional document deskew for crispembed_vit_encode_file — same semantics
// and default (off) as crispembed_set_image_deskew.
CRISPEMBED_API void crispembed_vit_set_deskew(crispembed_vit_context * ctx, int enable, float max_angle_deg);

// Free ViT context.
CRISPEMBED_API void crispembed_vit_free(crispembed_vit_context * ctx);

// ---------------------------------------------------------------------------
// Standalone CLIP text encoding
// ---------------------------------------------------------------------------

typedef struct crispembed_clip_text_context crispembed_clip_text_context;

// Load a CLIP text encoder from GGUF. Returns NULL on failure.
CRISPEMBED_API crispembed_clip_text_context * crispembed_clip_text_init(const char * model_path, int n_threads);

// Get embedding dimension.
CRISPEMBED_API int crispembed_clip_text_dim(const crispembed_clip_text_context * ctx);

// Encode text. Returns pointer to *out_dim floats,
// owned by ctx, valid until next call. Returns NULL on failure.
CRISPEMBED_API const float * crispembed_clip_text_encode(crispembed_clip_text_context * ctx, const char * text,
                                                         int * out_dim);

// Free CLIP text context.
CRISPEMBED_API void crispembed_clip_text_free(crispembed_clip_text_context * ctx);

// ---------------------------------------------------------------------------
// Face detection & recognition (CNN models)
// ---------------------------------------------------------------------------

// Opaque context for CNN face models (SCRFD, ArcFace, SFace, AuraFace).
typedef struct crispembed_face_context crispembed_face_context;

// Detected face bounding box + landmarks.
typedef struct crispembed_face_detection {
    float x, y, w, h; // bounding box in original image coordinates
    float confidence;
    float landmarks[10]; // 5 points × (x, y)
} crispembed_face_detection;

// Face with embedding.
typedef struct crispembed_face_result {
    crispembed_face_detection det;
    const float * embedding; // L2-normalized, dim = crispembed_face_dim()
    int embedding_dim;
} crispembed_face_result;

// Acknowledge that this process may run face *recognition* models, whose
// output is a biometric template — special-category personal data under GDPR
// Art. 9. Call this before crispembed_face_init() on a recognition model.
//
// Equivalent to setting CRISPEMBED_ACCEPT_BIOMETRIC=1, and provided for
// embedders that cannot set an environment variable (Android, iOS, WASM).
// Detection-only models are never gated: a bounding box is not a template.
//
// This is a deliberate speed bump and an audit trail, not a security control —
// CrispEmbed is MIT-licensed and the check is trivially removable. It exists so
// that biometric processing is never something a caller starts by accident.
// See POLICY.md.
CRISPEMBED_API void crispembed_accept_biometric_use(void);

// Load a CNN face model (detection or recognition). Returns NULL on failure.
//
// Recognition models additionally return NULL unless biometric use has been
// acknowledged via crispembed_accept_biometric_use() or the
// CRISPEMBED_ACCEPT_BIOMETRIC environment variable.
CRISPEMBED_API crispembed_face_context * crispembed_face_init(const char * model_path, int n_threads);

// Get embedding dimension (recognition models).
CRISPEMBED_API int crispembed_face_dim(const crispembed_face_context * ctx);

// Get model type: "detection" or "recognition".
CRISPEMBED_API const char * crispembed_face_type(const crispembed_face_context * ctx);

// Detect faces from an image file. Uses letterbox resize + coordinate
// scaling to return bounding boxes in original image coordinates.
// *out_n_faces is set to the number of detected faces.
// Returns array of detections (owned by ctx, valid until next call).
// det_size: detection input resolution (0 = default 640).
CRISPEMBED_API const crispembed_face_detection * crispembed_detect_faces(crispembed_face_context * ctx,
                                                                         const char * image_path, float conf_threshold,
                                                                         int det_size, int * out_n_faces);

// Encode a face from image + 5-point landmarks (from detection).
// Performs similarity-transform alignment to 112×112 and encodes.
// Returns L2-normalized embedding (owned by ctx, valid until next call).
CRISPEMBED_API const float * crispembed_encode_face(crispembed_face_context * ctx, const char * image_path,
                                                    const float * landmarks_10, int * out_dim);

// Full pipeline: detect → align → encode. Takes separate detector and
// recognizer contexts. Returns array of face results with embeddings.
// *out_n_faces is set to the number of detected faces.
// Returns array (owned by det_ctx, valid until next call).
// det_size: detection input resolution (0 = default 640).
CRISPEMBED_API const crispembed_face_result * crispembed_face_pipeline(crispembed_face_context * det_ctx,
                                                                       crispembed_face_context * rec_ctx,
                                                                       const char * image_path, float conf_threshold,
                                                                       int det_size, int * out_n_faces);

// Free face context.
CRISPEMBED_API void crispembed_face_free(crispembed_face_context * ctx);

// ---------------------------------------------------------------------------
// Pix2Struct — variable-resolution ViT + T5 decoder, image-to-text.
// Document understanding / OCR (282M params, 17 fine-tuned variants).
// ---------------------------------------------------------------------------

typedef struct crispembed_pix2struct_context crispembed_pix2struct_context;

// Load a Pix2Struct GGUF model. Returns NULL on failure.
CRISPEMBED_API crispembed_pix2struct_context * crispembed_pix2struct_init(const char * model_path, int n_threads);

// Free all Pix2Struct resources. Safe to call with NULL.
CRISPEMBED_API void crispembed_pix2struct_free(crispembed_pix2struct_context * ctx);

// Generate text from an image. Returns a malloc'd string; caller must free
// with crispembed_pix2struct_free_text(). Returns NULL on failure.
CRISPEMBED_API const char * crispembed_pix2struct_generate(crispembed_pix2struct_context * ctx, const uint8_t * image,
                                                           int width, int height, int max_tokens);

// Free a string returned by crispembed_pix2struct_generate().
CRISPEMBED_API void crispembed_pix2struct_free_text(const char * text);

// Per-token softmax confidence from the last generate call.
CRISPEMBED_API const float * crispembed_pix2struct_confidences(const crispembed_pix2struct_context * ctx,
                                                               int * n_tokens);
CRISPEMBED_API float crispembed_pix2struct_mean_confidence(const crispembed_pix2struct_context * ctx);

// Encode image patches to hidden-state embeddings.
// Returns a pointer to (*out_dim) floats, owned by ctx, valid until the
// next call. Returns NULL on failure.
CRISPEMBED_API const float * crispembed_pix2struct_encode_patches(crispembed_pix2struct_context * ctx,
                                                                  const float * patches, int n_patches, int * out_dim);

// ---------------------------------------------------------------------------
// Granite Vision OCR — LLaVA-Next architecture (SigLIP ViT + Granite-3.1-2B).
// OCRBench 852, Apache-2.0 (ibm-granite).
// ---------------------------------------------------------------------------

typedef struct crispembed_granite_vision_context crispembed_granite_vision_context;

/// Load a Granite Vision GGUF model. Returns NULL on failure.
CRISPEMBED_API crispembed_granite_vision_context * crispembed_granite_vision_init(const char * model_path,
                                                                                  int n_threads);

/// Free Granite Vision context. Safe to call with NULL.
CRISPEMBED_API void crispembed_granite_vision_free(crispembed_granite_vision_context * ctx);

/// Recognize text from raw pixel bytes. prompt may be NULL for default OCR prompt.
/// Returns UTF-8 text (owned by ctx, valid until next call or free).
/// *out_len receives the byte length of the returned string.
CRISPEMBED_API const char * crispembed_granite_vision_recognize(crispembed_granite_vision_context * ctx,
                                                                const uint8_t * pixels, int width, int height,
                                                                int channels, const char * prompt, int * out_len);

// ---------------------------------------------------------------------------
// LightOnOCR — Pixtral ViT + Qwen3 decoder (2-1B).
// ---------------------------------------------------------------------------

typedef struct crispembed_lightonocr_context crispembed_lightonocr_context;

/// Load a LightOnOCR GGUF model. Returns NULL on failure.
CRISPEMBED_API crispembed_lightonocr_context * crispembed_lightonocr_init(const char * model_path, int n_threads);

/// Free LightOnOCR context. Safe to call with NULL.
CRISPEMBED_API void crispembed_lightonocr_free(crispembed_lightonocr_context * ctx);

/// Recognize text from raw pixel bytes (RGB/RGBA).
/// Returns UTF-8 text (owned by ctx, valid until next call or free).
/// *out_len receives the byte length of the returned string.
CRISPEMBED_API const char * crispembed_lightonocr_recognize(crispembed_lightonocr_context * ctx, const uint8_t * pixels,
                                                            int width, int height, int channels, int * out_len);

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

// Free all resources.
CRISPEMBED_API void crispembed_free(crispembed_context * ctx);

// ---------------------------------------------------------------------------
// OCR model — a single auto-dispatched recognizer. Reads "general.architecture"
// from the GGUF and routes to the matching backend. Despite the historical
// "math" naming (still available via the deprecated crispembed_math_ocr_*
// aliases below), this dispatcher covers both math and general text/document
// OCR architectures:
//   math:  pix2tex (printed), PP-FormulaNet / PP-FormulaNet-L, Texo-Distill,
//          HMER / BTTR / PosFormer (handwritten), MixTex (zh+en LaTeX)
//   text:  PARSeq (scene text), Qwen2.5-VL, InternVL2.5/2-1B, GLM-OCR,
//          GOT-OCR, Tesseract-LSTM, Granite-Vision, LightOnOCR, DeepSeek-OCR2,
//          TeleOCR (opt-in CRISPEMBED_TELEOCR=1; explicit local GGUF),
//          Nuqta (experimental CPU, sibling tokenizer, fixed prompt, 256 tokens)
//
// This is the single-model recognizer. For detection + recognition see the
// crispembed_ocr_* pipeline, and for source-routing + cleanup + escalation see
// the crispembed_ocr_pipeline_* orchestrator below.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_ocr_model_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_ocr_model_free(void * ctx);

// Recognize from raw pixel bytes (RGB/RGBA/grayscale).
CRISPEMBED_API const char * crispembed_ocr_model_recognize(void * ctx, const uint8_t * pixel_bytes, int width,
                                                           int height, int channels, int * out_len);

// Recognize from grayscale float pixels [0..1].
CRISPEMBED_API const char * crispembed_ocr_model_recognize_gray(void * ctx, const float * pixels, int width, int height,
                                                                int * out_len);

/// Per-token confidence from the last recognition. Returns array of length
/// *n_tokens (one per decode step). Valid until next recognize call.
/// Works for all auto-dispatched architectures (TrOCR, HMER, BTTR, PARSeq, etc.).
CRISPEMBED_API const float * crispembed_ocr_model_confidences(const void * ctx, int * n_tokens);

/// Mean confidence across all tokens from the last recognition.
CRISPEMBED_API float crispembed_ocr_model_mean_confidence(const void * ctx);
/// Last Qwen3.5/Ovis/Nuqta recognition error; empty when unavailable or no error.
/// Owned by ctx, valid until the next recognition/free.
CRISPEMBED_API const char * crispembed_ocr_model_last_error(const void * ctx);

/// Override the maximum number of tokens the VLM engine will generate.
/// No-op for formula OCR engines (pix2tex, HMER, BTTR, etc.) that use fixed
/// decode budgets. Must be called before crispembed_ocr_model_recognize.
CRISPEMBED_API void crispembed_ocr_model_set_max_tokens(void * ctx, int max_tokens);

/// Return the active generation cap for a VLM OCR model, or 0 when the model
/// uses an engine-specific default / does not generate autoregressively.
CRISPEMBED_API int crispembed_ocr_model_get_max_tokens(const void * ctx);

/// Replace the instruction text sent to an instruction-following VLM engine
/// (Qwen2-VL / Qwen2.5-VL / Qwen3-VL / PaddleOCR-VL / olmOCR / TeleOCR, InternVL2,
/// LFM2-VL, Granite-Vision). NULL or "" restores the engine's default prompt.
/// Returns 1 when the loaded engine accepts a custom prompt, 0 when it does not
/// (formula/line recognizers and fixed-task document VLMs) — in that case the
/// call has no effect. Applies to subsequent crispembed_ocr_model_recognize calls.
CRISPEMBED_API int crispembed_ocr_model_set_prompt(void * ctx, const char * prompt);

/// Enable the opt-in calibrated CTC beam + character 5-gram LM decoder on a
/// Muharaf Arabic handwriting line model (architecture `muharaf`, engine 31).
/// `char_lm_json_path` is the upstream models/char_ngram_lm/char_lm.json file;
/// NULL or "" restores the default greedy CTC decoder. Returns 1 on success,
/// 0 for other engines, a missing/invalid LM file, or an alphabet mismatch.
/// Default-off: nothing changes unless this is called (or
/// CRISPEMBED_MUHARAF_LM is set for the process).
CRISPEMBED_API int crispembed_ocr_model_set_muharaf_lm(void * ctx, const char * char_lm_json_path);

/// TeleOCR generation penalties. Returns 1 on success, 0 for other engines or
/// invalid arguments. Repetition applies to prompt + generated IDs; presence
/// and frequency apply to generated IDs only. no_repeat_ngram=0 disables it.
/// Model-card defaults are 1.05, 0, 0, 0. The document parser sets task presets.
CRISPEMBED_API int crispembed_ocr_model_set_generation_params(void * ctx, float repetition_penalty,
                                                              float presence_penalty, float frequency_penalty,
                                                              int no_repeat_ngram);
/// Read TeleOCR penalties; each output pointer may be NULL to skip that value.
CRISPEMBED_API int crispembed_ocr_model_get_generation_params(const void * ctx, float * repetition_penalty,
                                                              float * presence_penalty, float * frequency_penalty,
                                                              int * no_repeat_ngram);

// --- Deprecated aliases (pre-rename names; forward to crispembed_ocr_model_*).
// Kept for ABI compatibility; prefer the crispembed_ocr_model_* names above.
CRISPEMBED_API void * crispembed_math_ocr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_math_ocr_free(void * ctx);
CRISPEMBED_API const char * crispembed_math_ocr_recognize(void * ctx, const uint8_t * pixel_bytes, int width,
                                                          int height, int channels, int * out_len);
CRISPEMBED_API const char * crispembed_math_ocr_recognize_gray(void * ctx, const float * pixels, int width, int height,
                                                               int * out_len);
CRISPEMBED_API const float * crispembed_math_ocr_confidences(const void * ctx, int * n_tokens);
CRISPEMBED_API float crispembed_math_ocr_mean_confidence(const void * ctx);

// ---------------------------------------------------------------------------
// Handwritten Math OCR — HMER (DenseNet-121 + GRU attention decoder)
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_hmer_ocr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_hmer_ocr_free(void * ctx);
CRISPEMBED_API const char * crispembed_hmer_ocr_recognize(void * ctx, const uint8_t * pixel_bytes, int width,
                                                          int height, int channels, int * out_len);
CRISPEMBED_API const char * crispembed_hmer_ocr_recognize_gray(void * ctx, const float * pixels, int width, int height,
                                                               int * out_len);

// ---------------------------------------------------------------------------
// Handwritten Math OCR — BTTR (DenseNet + Transformer decoder)
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_bttr_ocr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_bttr_ocr_free(void * ctx);
CRISPEMBED_API const char * crispembed_bttr_ocr_recognize(void * ctx, const uint8_t * pixel_bytes, int width,
                                                          int height, int channels, int * out_len);
CRISPEMBED_API const char * crispembed_bttr_ocr_recognize_gray(void * ctx, const float * pixels, int width, int height,
                                                               int * out_len);

// ---------------------------------------------------------------------------
// General OCR Pipeline — text detection (DBNet) + recognition (TrOCR)
// ---------------------------------------------------------------------------

/// OCR result for a single detected text region.
typedef struct crispembed_ocr_result {
    float x, y, w, h;  // bounding box in original image coordinates
    float confidence;  // detection confidence
    const char * text; // recognized text (owned by pipeline ctx)
    int text_len;
    int orientation_corrected; // nonzero when a 180° line correction was applied
    int orientation_angle;     // detected line angle in degrees, when available
    float orientation_confidence;
} crispembed_ocr_result;

/// Load OCR pipeline (detection + recognition models).
/// Returns opaque context, or NULL on failure.
CRISPEMBED_API void * crispembed_ocr_init(const char * det_model_path, const char * rec_model_path, int n_threads);

/// Free OCR pipeline context.
CRISPEMBED_API void crispembed_ocr_free(void * ctx);

/// Run full OCR on an image file. Returns array of results sorted in
/// reading order (top-to-bottom, left-to-right). Array is owned by ctx
/// and valid until the next call to crispembed_ocr or crispembed_ocr_free.
CRISPEMBED_API const crispembed_ocr_result * crispembed_ocr(void * ctx, const char * image_path, int * out_n_results);

/// Run text recognition only on a single image crop (no detection).
/// Returns recognized text string (owned by ctx, valid until next call).
CRISPEMBED_API const char * crispembed_ocr_recognize(void * ctx, const char * image_path, int * out_len);

// ---------------------------------------------------------------------------
// Document splitting (PageCleave) - find where each document starts in one
// ordered stack of pages. Native port of github.com/arbazsiddiqui/pagecleave;
// model: registry name "pagecleave", the upstream tiny.json, or its GGUF.
// No GPU and no network. CRISPEMBED_DOC_SPLIT=0 disables it. docs/doc-split.md.
// ---------------------------------------------------------------------------
#define CRISPEMBED_DOC_SPLIT_PAGE_SIZE 224
#define CRISPEMBED_DOC_SPLIT_SQUARE_BYTES (224 * 224)
typedef struct crispembed_doc_split_context crispembed_doc_split_context;

typedef struct crispembed_doc_split_document {
    int first_page; // 1-based, inclusive
    int last_page;  // 1-based, inclusive
    double start_probability;
} crispembed_doc_split_document;

/// Local model path. NULL on failure; crispembed_doc_split_error(NULL) then has
/// this thread's reason.
CRISPEMBED_API crispembed_doc_split_context * crispembed_doc_split_init(const char * model_path);
CRISPEMBED_API void crispembed_doc_split_free(crispembed_doc_split_context * ctx);
CRISPEMBED_API const char * crispembed_doc_split_error(const crispembed_doc_split_context * ctx);
/// Threshold stored in the model (0.48 for the published one).
CRISPEMBED_API double crispembed_doc_split_default_cut(const crispembed_doc_split_context * ctx);
/// Reduce one page image to the CRISPEMBED_DOC_SPLIT_SQUARE_BYTES grey square the
/// model reads. Tightly packed uint8, 1-4 channels, alpha ignored. 1=success.
CRISPEMBED_API int crispembed_doc_split_prepare_page(const uint8_t * pixels, int width, int height, int channels,
                                                     uint8_t * out_square);
CRISPEMBED_API int crispembed_doc_split_prepare_file(const char * image_path, uint8_t * out_square);
/// Split n_pages. texts[i] is the page's UTF-8 text, lines separated by newlines
/// (NULL = empty). `squares` is n_pages consecutive prepared squares, or NULL to
/// use text only, which is much less accurate. `cut` < 0 uses the model's own
/// threshold; a lower cut finds more documents. Returns at least one document,
/// owned by ctx and valid until the next run/free, or NULL on failure.
CRISPEMBED_API const crispembed_doc_split_document * crispembed_doc_split_run(crispembed_doc_split_context * ctx,
                                                                              const char * const * texts,
                                                                              const uint8_t * squares, int n_pages,
                                                                              double cut, int * out_n);
/// Per page, the probability that it starts a document (page 1 is always 1).
/// From the last successful run; same lifetime.
CRISPEMBED_API const double * crispembed_doc_split_probabilities(const crispembed_doc_split_context * ctx, int * out_n);

// ---------------------------------------------------------------------------
// OCR Pipeline (orchestrator) — source-type routing + per-stage image cleanup
// (classical + NAFNet) + engine + text-yield/confidence accept-gate escalation.
// Composes scan_cleanup + the ggml OCR engines; see ocr_orchestrator.h.
// ---------------------------------------------------------------------------

/// Flat configuration for the OCR pipeline (slice A: single DBNet+TrOCR engine).
typedef struct crispembed_ocr_pipeline_params {
    int router;                  // 1 = classify source-type (screenshot/scan/photo) and route
    int cleanup_enabled;         // 1 = run per-stage scan cleanup before OCR
    int min_chars;               // accept-gate: minimum recognized characters
    float min_confidence;        // accept-gate: minimum mean region confidence (0 = ignore)
    const char * det_model;      // DBNet detection GGUF
    const char * rec_model;      // TrOCR recognition GGUF
    const char * nafnet_model;   // NAFNet denoise GGUF for tier-2 (NULL/"" = classical only)
    const char * sr_model;       // text SR GGUF for low-DPI upscaling (NULL/"" = off)
    const char * vlm_model;      // optional single-shot VLM escalation GGUF (NULL/"" = none)
    int vlm_engine;              // VLM engine when vlm_model set: 0=GOT 1=GLM 2=Qwen2-VL 3=InternVL2 4=Qwen3-VL
    const char * punct_model;    // optional post-OCR punctuation/spacing restorer (FireRedPunc/PCS); NULL/"" = off
    const char * lid_model;      // optional text LID GGUF for language detection (NULL/"" = off)
    const char * truecase_model; // optional truecaser GGUF for post-OCR truecasing (NULL/"" = off)
    const char * tess_model_dir; // directory of tesseract-{lang}-q8_0.gguf for LID auto-select (NULL/"" = off)
    const char * layout_model;   // optional RT-DETR layout GGUF (NULL/"" = off)
    const char * table_model;    // optional Tesseract-LSTM GGUF for table cells
    const char * formula_model;  // optional PP-FormulaNet GGUF
    int route_tables;            // route layout table regions when non-zero
    int route_formulas;          // route layout formula regions when non-zero
    int image_text_fallback;     // keep text OCR for layout regions without a specialized route
} crispembed_ocr_pipeline_params;

CRISPEMBED_API crispembed_ocr_pipeline_params crispembed_ocr_pipeline_defaults(void);

/// Build a pipeline context from `params`. Returns opaque context or NULL.
CRISPEMBED_API void * crispembed_ocr_pipeline_init(const crispembed_ocr_pipeline_params * params, int n_threads);

/// Run the full pipeline on an image. Returns the per-region results array
/// (owned by ctx, valid until the next run/free) and, via out-params, the
/// joined reading-order `full_text` (owned by ctx) and mean confidence.
/// A NULL regions array with non-NULL empty full_text is a successful blank page.
/// On a reported native failure, full_text remains NULL; see pipeline_last_error.
CRISPEMBED_API const crispembed_ocr_result * crispembed_ocr_pipeline_run(void * ctx, const char * image_path,
                                                                         int * out_n_results,
                                                                         const char ** out_full_text,
                                                                         float * out_mean_confidence);

/// Most recent reported native failure, or empty on success/before a run.
/// Owned by ctx, valid until the next run/free. Does not change image-size gates.
CRISPEMBED_API const char * crispembed_ocr_pipeline_last_error(void * ctx);

/// Reading-order region indices from the most recent pipeline run.
CRISPEMBED_API const int * crispembed_ocr_pipeline_reading_order(void * ctx, int * out_n);

/// Lightweight Markdown export from the most recent pipeline run.
CRISPEMBED_API const char * crispembed_ocr_pipeline_markdown(void * ctx, int * out_len);

/// PAGE XML (2019-07-15) of the most recent pipeline run: regions, reading order and text
/// lines with their outlines and baselines where the engine reports them, else boxes. image_name
/// is written as imageFilename. Returns NULL before a successful run, and when cleanup or
/// upscaling moved the coordinates off the input image; the eynollah engine reads the page
/// as scanned. Owned by ctx, valid until the next page_xml/free.
CRISPEMBED_API const char * crispembed_ocr_pipeline_page_xml(void * ctx, const char * image_name, int * out_len);

/// Versioned JSON snapshot for document review. Contains geometry provenance,
/// regions, confidence availability/units, reading order, layout, tables,
/// formulas, language and stage metrics. See docs/ocr-review-snapshot.md.
/// No inference is performed and no confidence is claimed to be calibrated.
/// Returns NULL before the first run, on allocation failure or for NULL ctx.
/// UTF-8 bytes are owned by ctx and valid until the next run/review_json/free;
/// *out_len is the byte length excluding the terminating NUL (0 on failure).
/// This additive accessor does not change existing public C struct layouts.
CRISPEMBED_API const char * crispembed_ocr_pipeline_review_json(void * ctx, int * out_len);

typedef struct crispembed_ocr_stage_metric {
    int index;
    const char * engine;
    float elapsed_ms;
    int cleanup_applied;
    int accepted;
    int text_chars;
    float mean_confidence;
} crispembed_ocr_stage_metric;

/// Per-stage metrics from the most recent pipeline run. The array is owned by
/// the pipeline context and is valid until its next run/free call.
CRISPEMBED_API const crispembed_ocr_stage_metric * crispembed_ocr_pipeline_stage_metrics(void * ctx, int * out_n);

/// Get the detected language from the last pipeline run (via LID).
/// Returns ISO 639-1 code (e.g. "en", "de") or "" if LID not configured.
/// confidence is written to *out_confidence if non-NULL.
CRISPEMBED_API const char * crispembed_ocr_pipeline_detected_lang(void * ctx, float * out_confidence);

/// Runtime OCR capabilities. Values are 1 only when the corresponding
/// backend was configured for this context; callers should not infer support
/// from an empty result.
typedef struct crispembed_ocr_capabilities {
    int layout;
    int tables;
    int formulas;
    int image_text_fallback;
} crispembed_ocr_capabilities;

CRISPEMBED_API int crispembed_ocr_pipeline_capabilities(void * ctx, crispembed_ocr_capabilities * out);

/// Per-region recognition confidence (mean per-char softmax) from the last run.
CRISPEMBED_API float crispembed_ocr_pipeline_region_rec_confidence(void * ctx, int region_idx);

/// Legacy sequence confidence for a region from the last run. Depending on the
/// engine these are character or token scores, without certified text offsets.
/// Use the review snapshot for units before character-level highlighting.
/// Returns a pointer to
/// `*out_len` floats (owned by ctx, valid until the next run/free), or NULL when
/// the recognizer doesn't expose sequence confidence.
CRISPEMBED_API const float * crispembed_ocr_pipeline_region_char_conf(void * ctx, int region_idx, int * out_len);

// Optional document-splitting step for multi-page stacks. Off until a model is
// set. Each successful crispembed_ocr_pipeline_run then also records its page
// (final full_text plus a 224 x 224 grey thumbnail), so the caller keeps running
// one image at a time, in page order, and asks for the documents at the end.
/// Load a PageCleave model into this pipeline and start with no pages. `cut` < 0
/// uses the model's own threshold. NULL/"" model_path turns the step off.
/// 1=success, 0=failure (crispembed_doc_split_error(NULL) has the reason; the
/// previous setting is kept).
CRISPEMBED_API int crispembed_ocr_pipeline_set_doc_split(void * ctx, const char * model_path, double cut);
/// Documents in the pages recorded so far; page numbers count successful runs
/// from 1. Owned by ctx, valid until the next run/documents/reset/free. NULL
/// when the step is off, no page was recorded, or splitting failed (then
/// crispembed_ocr_pipeline_last_error has the reason).
CRISPEMBED_API const crispembed_doc_split_document * crispembed_ocr_pipeline_documents(void * ctx, int * out_n);
/// Forget the recorded pages before starting another stack.
CRISPEMBED_API void crispembed_ocr_pipeline_reset_pages(void * ctx);

CRISPEMBED_API void crispembed_ocr_pipeline_free(void * ctx);

// ---------------------------------------------------------------------------
// Standalone Text Language Identification (LID).
// Uses the same model as the orchestrator's built-in LID but as a
// standalone context for arbitrary text input.
// ---------------------------------------------------------------------------

/// Load a text LID model from GGUF. Returns opaque context or NULL.
CRISPEMBED_API void * crispembed_lid_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_lid_free(void * ctx);

/// Predict the language of a UTF-8 text string.
/// Returns ISO 639-1 code (e.g. "en", "de", "fr"). Owned by ctx.
/// *out_confidence receives the prediction confidence [0,1].
CRISPEMBED_API const char * crispembed_lid_predict(void * ctx, const char * text, float * out_confidence);

/// Predict top-k languages. Returns number of results (≤ k).
/// out_labels and out_confidences are caller-allocated arrays of size k.
CRISPEMBED_API int crispembed_lid_predict_topk(void * ctx, const char * text, int k, const char ** out_labels,
                                               float * out_confidences);

/// Number of languages the model can detect.
CRISPEMBED_API int crispembed_lid_n_labels(const void * ctx);

// (Full per-stage builder API declared after the scan-cleanup section below,
//  since crispembed_ocr_stage embeds crispembed_scan_cleanup_params.)

// ---------------------------------------------------------------------------
// Layout Detection — RT-DETRv2 document layout analysis (17 classes).
// Detects: text, title, table, figure, formula, caption, section_header,
// list_item, footnote, page_header, page_footer, code, document_index,
// checkbox_selected, checkbox_unselected, form, key_value_region.
// ---------------------------------------------------------------------------

typedef struct crispembed_layout_region {
    float x1, y1, x2, y2;    // bbox in original image coordinates
    float score;             // detection confidence
    int label;               // class index (0..16)
    const char * label_name; // static string, do not free
} crispembed_layout_region;

CRISPEMBED_API void * crispembed_layout_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_layout_free(void * ctx);

/// Detect layout regions in an image file. Returns array of regions
/// (owned by ctx, valid until next call). Sets *out_n to count.
CRISPEMBED_API const crispembed_layout_region * crispembed_layout_detect(void * ctx, const char * image_path,
                                                                         float score_threshold, int * out_n);

// ---------------------------------------------------------------------------
// Surya Text Detection — EfficientViT segformer (91 languages).
// Segmentation-based text line detection. Returns bounding boxes with
// confidence scores.
// ---------------------------------------------------------------------------

typedef struct crispembed_text_det_result {
    float x0, y0, x1, y1; // bbox in original image coordinates
    float confidence;
} crispembed_text_det_result;

CRISPEMBED_API void * crispembed_text_det_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_text_det_free(void * ctx);

/// Detect text lines in an image (from raw pixel bytes).
/// Returns array of text regions (owned by ctx, valid until next call).
CRISPEMBED_API const crispembed_text_det_result * crispembed_text_det(void * ctx, const uint8_t * pixels, int width,
                                                                      int height, int channels, float text_threshold,
                                                                      float low_threshold, int * out_n);

/// Get raw heatmap from last detection. Returns [2, out_h, out_w] float array.
CRISPEMBED_API const float * crispembed_text_det_heatmap(void * ctx, int * out_h, int * out_w);

// ---------------------------------------------------------------------------
// Kraken BLLA — Baseline & Region Layout Analysis for historical manuscripts
// (small-models-for-glam/kraken-blla-base, Apache-2.0, GGUF arch="kraken_blla").
// Disabled cleanly if CRISPEMBED_KRAKEN_BLLA=0.
// ---------------------------------------------------------------------------

typedef struct crispembed_blla_context crispembed_blla_context;

CRISPEMBED_API crispembed_blla_context * crispembed_blla_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_blla_free(crispembed_blla_context * ctx);

/// Segment an RGB, RGBA, or grayscale uint8 page image into regions and
/// reading-ordered baseline/boundary polygons. Returns an owned JSON string
/// (valid until the next call or crispembed_blla_free), or NULL on error.
/// Pass <= 0 for baseline_threshold or region_threshold to use defaults (0.30 / 0.50).
CRISPEMBED_API const char * crispembed_blla_segment(crispembed_blla_context * ctx, const uint8_t * pixels, int width,
                                                    int height, int channels, float baseline_threshold,
                                                    float region_threshold);

/// Order the columns of later segment calls from right to left, for Arabic, Hebrew
/// and Persian pages. Off by default. Baselines still run left to right in the image.
CRISPEMBED_API void crispembed_blla_set_right_to_left(crispembed_blla_context * ctx, int right_to_left);

/// Get the raw [out_c, out_h, out_w] float32 sigmoid heatmap from the last segment call.
CRISPEMBED_API const float * crispembed_blla_heatmap(const crispembed_blla_context * ctx, int * out_c, int * out_h,
                                                     int * out_w);

CRISPEMBED_API const char * crispembed_blla_last_error(const crispembed_blla_context * ctx);

/// Cut one text line out of a page, with everything outside its outline black
/// and the baseline straightened. Gives the same bytes as Kraken 7.3, whose
/// baseline recognisers were trained on such images. Use it for outlines that
/// follow the ink (corrected by hand, or imported from PAGE or ALTO). On the
/// estimated bands of crispembed_blla_segment a plain crop reads as well.
/// pixels: grey (channels 1) or RGB (3). baseline_xy and boundary_xy: x,y pairs
/// in image pixels, fractions are cut off; n_* counts points. The baseline runs
/// left to right in the image for every script. Needs no context and is safe to
/// call from several threads. Returns *out_width * *out_height * channels bytes
/// for crispembed_line_image_free(), or NULL for a baseline under 5 px, fewer
/// than 3 outline points or with CRISPEMBED_KRAKEN_LINE_IMAGE=0.
CRISPEMBED_API uint8_t * crispembed_line_image(const uint8_t * pixels, int width, int height, int channels,
                                               const float * baseline_xy, int n_baseline, const float * boundary_xy,
                                               int n_boundary, int * out_width, int * out_height);
CRISPEMBED_API void crispembed_line_image_free(uint8_t * pixels);

// ---------------------------------------------------------------------------
// Named Entity Recognition — GLiNER zero-shot NER.
// Detects arbitrary entity types specified at inference time.
// Currently supports GLiNER-LFM (LFM2.5 bidirectional backbone).
// ---------------------------------------------------------------------------

// Desktop builds include document NLP by default. CRISPEMBED_ARABIC_NLP=0 disables it.
// Null paths omit a component. Supply a trusted
// manifest digest alongside the Camel Morph manifest. One caller per context.
typedef struct crispembed_arabic crispembed_arabic;
CRISPEMBED_API crispembed_arabic * crispembed_arabic_init(const char * model, const char * manifest,
                                                          const char * sha256, const char * diacritizer,
                                                          const char * encoder, const char * ner, int threads,
                                                          char * error, size_t capacity);
// Same ownership and process/free functions. Language is ar, he, la, grc or fa.
CRISPEMBED_API crispembed_arabic * crispembed_nlp_init(const char * language, const char * model, const char * manifest,
                                                       const char * sha256, const char * diacritizer,
                                                       const char * encoder, const char * ner, int threads,
                                                       char * error, size_t capacity);
// One JSON array of tokens with CAMeL analyses. No model or context required.
// Release successful UTF-8 results with crispembed_nlp_rank_free.
CRISPEMBED_API char * crispembed_nlp_rank_classical(const char * input, char * error, size_t capacity);
CRISPEMBED_API void crispembed_nlp_rank_free(char * result);
// Borrowed UTF-8 JSON valid until the next process call or free. Null on failure.
CRISPEMBED_API const char * crispembed_arabic_process(crispembed_arabic * ctx, const char * text, char * error,
                                                      size_t capacity);
CRISPEMBED_API void crispembed_arabic_free(crispembed_arabic * ctx);

typedef struct crispembed_ner_entity {
    int start_char;     // character offset in input text
    int end_char;       // character offset (exclusive)
    const char * text;  // extracted span (owned by ctx, valid until next call)
    const char * label; // entity label (owned by ctx, valid until next call)
    float score;        // confidence [0, 1]
} crispembed_ner_entity;

/// Load NER model from GGUF. Auto-detects architecture.
CRISPEMBED_API void * crispembed_ner_init(const char * model_path, int n_threads);

/// Free NER context.
CRISPEMBED_API void crispembed_ner_free(void * ctx);

/// Extract named entities with zero-shot labels.
/// labels: array of entity type strings (e.g. "person", "organization")
/// n_labels: number of entity types
/// threshold: confidence threshold (0.0-1.0, recommended 0.5)
/// Returns entity count; sets *out_entities to result array (owned by ctx).
CRISPEMBED_API int crispembed_ner_extract(void * ctx, const char * text, const char ** labels, int n_labels,
                                          float threshold, crispembed_ner_entity ** out_entities);

// ---------------------------------------------------------------------------
// LiLT — Language-independent Layout Transformer for document understanding.
// Dual-stream encoder (RoBERTa + layout transformer with BiACM) for token
// classification. Used for form understanding (FUNSD: question/answer/header).
// ---------------------------------------------------------------------------

typedef struct crispembed_lilt_token {
    int token_id;
    int label_id;
    const char * label; // label string — owned by ctx
    float score;        // softmax confidence
} crispembed_lilt_token;

/// Load LiLT model from GGUF. Returns opaque context or NULL.
CRISPEMBED_API void * crispembed_lilt_init(const char * model_path, int n_threads);

/// Free LiLT context.
CRISPEMBED_API void crispembed_lilt_free(void * ctx);

/// Run token classification.
/// input_ids: [n_tokens] token ids (including BOS/EOS).
/// bbox: [n_tokens * 4] bounding boxes (x0, y0, x1, y1) in [0, 1000].
/// Returns array of token results (owned by ctx, valid until next call).
CRISPEMBED_API const crispembed_lilt_token * crispembed_lilt_classify(void * ctx, const int32_t * input_ids,
                                                                      const int32_t * bbox, int n_tokens, int * out_n);

/// Get number of labels.
CRISPEMBED_API int crispembed_lilt_num_labels(void * ctx);

/// Get label name by id.
CRISPEMBED_API const char * crispembed_lilt_label_name(void * ctx, int label_id);

// ---------------------------------------------------------------------------
// Key Information Extraction (KIE) — OCR + NER pipeline.
// Chains OCR (text detection + recognition) with GLiNER zero-shot NER to
// extract structured key-value fields from document images (receipts,
// invoices, forms, business cards).
// ---------------------------------------------------------------------------

typedef struct crispembed_kie_field {
    const char * label; // field name (e.g. "total", "date") — owned by ctx
    const char * value; // extracted text — owned by ctx
    float score;        // NER confidence [0, 1]
    float x, y, w, h;   // bounding box in original image coordinates
} crispembed_kie_field;

typedef struct crispembed_kie_result {
    const crispembed_kie_field * fields; // array of extracted fields — owned by ctx
    int n_fields;                        // number of fields
    const char * ocr_text;               // raw OCR text — owned by ctx
    float ocr_confidence;                // mean OCR confidence
    int n_ocr_regions;                   // number of OCR text regions
} crispembed_kie_result;

/// Initialize KIE pipeline. Requires OCR models (det + rec) and a NER model.
/// Returns opaque context, or NULL on failure.
CRISPEMBED_API void * crispembed_kie_init(const char * ocr_det_model, // text detection GGUF (DBNet)
                                          const char * ocr_rec_model, // text recognition GGUF (TrOCR/VLM)
                                          const char * ner_model,     // GLiNER NER GGUF
                                          int n_threads);

/// Like crispembed_kie_init but also wires a LiLT GGUF for layout-aware token
/// classification (Phase 2). ner_model / lilt_model may be "" / NULL.
CRISPEMBED_API void * crispembed_kie_init_lilt(const char * ocr_det_model, const char * ocr_rec_model,
                                               const char * ner_model, const char * lilt_model, int n_threads);

/// Extract structured fields from a document image.
/// labels: array of field names to extract (e.g. "total", "date", "vendor")
/// n_labels: number of labels
/// threshold: NER confidence threshold (0.0-1.0, recommended 0.5)
/// Returns result struct (owned by ctx, valid until next call or free).
CRISPEMBED_API crispembed_kie_result crispembed_kie_extract(void * ctx, const char * image_path, const char ** labels,
                                                            int n_labels, float threshold);

/// Free KIE pipeline context.
CRISPEMBED_API void crispembed_kie_free(void * ctx);

// ---------------------------------------------------------------------------
// Scan cleanup — document scan preprocessing (deskew, denoise, crop, whiten).
// Tier 1: classical image processing, no model needed (model_path=NULL).
// Tier 2: learned denoising CNN via GGUF model (not yet implemented).
// ---------------------------------------------------------------------------

typedef struct {
    int deskew;
    int crop_borders;
    int whiten_background;
    int binarize;
    int binarize_method; // 0 = Otsu, 1 = Sauvola
    float sauvola_k;
    int sauvola_window;
    int morph_kernel;
    float border_threshold;
    float deskew_max_angle;
    int despeckle;            // 1 = remove isolated dark specks/dust (default: 1)
    float despeckle_thresh;   // speck vs local-median darkness gap 0..1, default 0.25
    int blackfilter;          // 1 = clear large SOLID dark regions (default: 1)
    float blackfilter_thresh; // dark-pixel threshold 0..1, default 0.20
    int deskew_consensus;     // 2 = rectify ruled photos, then fall back to consensus;
                              // older libraries treat 2 as ordinary consensus.
                              // 1 = cross-check Hough vs differential-square-sum
                              //     detectors; rotate only on agreement (default: 1)
} crispembed_scan_cleanup_params;

CRISPEMBED_API crispembed_scan_cleanup_params crispembed_scan_cleanup_defaults(void);

CRISPEMBED_API void * crispembed_scan_cleanup_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_scan_cleanup_free(void * ctx);

/// Process a scan image. Input: uint8 RGB or grayscale.
/// Allocates output buffer (*out_pixels, RGB uint8). Caller frees via
/// crispembed_scan_cleanup_free_image().
/// Returns 0 on success, -1 on error.
CRISPEMBED_API int crispembed_scan_cleanup_process(void * ctx, const uint8_t * pixels, int width, int height,
                                                   int channels, crispembed_scan_cleanup_params params,
                                                   uint8_t ** out_pixels, int * out_width, int * out_height);

CRISPEMBED_API void crispembed_scan_cleanup_free_image(uint8_t * pixels);

/// Explicit photo-editor operations. Calling these APIs opts in; they never
/// read or modify the legacy crop/deskew environment gates. Requires the paired
/// library/bindings: these additive symbols are not present in older releases.
/// Inputs are tightly packed uint8 gray/RGB/RGBA (channels 1/3/4); pixels_len
/// must equal width*height*channels. Each axis is 3..32768, at most 64Mi pixels.
/// All functions return 0 on success or -1 on invalid input/allocation failure,
/// clear supplied outputs on failure and never let C++ exceptions cross C ABI.
/// Operations do not mutate the source. Outputs retain the input channel count.
///
/// Returns the correction to apply, in clockwise degrees; a clockwise-tilted
/// page receives a negative correction. max_angle_deg must be finite in (0,20].
/// Analysis uses at most 1200 pixels on its longest side. Zero means already
/// aligned OR no reliable estimate, not a measured confidence of 100 percent.
CRISPEMBED_API int crispembed_scan_photo_angle(const uint8_t * pixels, size_t pixels_len, int width, int height,
                                               int channels, float max_angle_deg, float * out_correction_degrees);
/// Manually rotate by finite clockwise degrees in [-20,20]. Expands the canvas
/// to preserve the page; white/opaque fill and bilinear sampling. Zero copies
/// the exact bytes. Rejects output above 64Mi pixels or 32768 pixels per axis.
CRISPEMBED_API int crispembed_scan_photo_rotate(const uint8_t * pixels, size_t pixels_len, int width, int height,
                                                int channels, float clockwise_degrees, uint8_t ** out_pixels,
                                                int * out_width, int * out_height);
/// Four ordered TL,TR,BR,BL pixel-centre pairs, each in [0,width-1]/[0,height-1].
/// Rejects repeated, concave, crossing, nonfinite or out-of-bounds corners.
/// The true inverse homography preserves the supplied orientation. A full-frame
/// quad is byte-exact; output uses the same limits as rotation. No auto-detection.
CRISPEMBED_API int crispembed_scan_photo_perspective(const uint8_t * pixels, size_t pixels_len, int width, int height,
                                                     int channels, const float corners_xy[8], uint8_t ** out_pixels,
                                                     int * out_width, int * out_height);
/// Release a buffer returned by the photo rotate/perspective calls; NULL is safe.
CRISPEMBED_API void crispembed_scan_photo_free_image(uint8_t * pixels);

/// Detect a two-up (double-page) book spread. Returns the gutter column to split
/// at (0..width), or -1 for a single page. Input: RGB/grayscale uint8 (channels 1/3).
CRISPEMBED_API int crispembed_scan_cleanup_detect_page_split(const uint8_t * pixels, int width, int height,
                                                             int channels);

/// Detect the printed content bounding box (tight box around ink, trimming blank
/// margins), for centering / border alignment. Writes [x0,y0,x1,y1) (x1/y1
/// exclusive). Returns 0 on success, -1 on a blank page.
CRISPEMBED_API int crispembed_scan_cleanup_content_bbox(const uint8_t * pixels, int width, int height, int channels,
                                                        int * x0, int * y0, int * x1, int * y1);

// ---------------------------------------------------------------------------
// Text Super-Resolution — upscale low-DPI text images before OCR.
// NAFNet U-Net + PixelShuffle ending, processes in overlapping tiles.
// ---------------------------------------------------------------------------

/// Initialize text SR from a GGUF model. Returns opaque context (NULL on error).
CRISPEMBED_API void * crispembed_text_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_text_sr_free(void * ctx);

/// Query upscale factor (2 or 4) from the loaded model.
CRISPEMBED_API int crispembed_text_sr_upscale_factor(const void * ctx);

/// Upscale an RGB image. Allocates output buffer (*out_pixels, RGB uint8).
/// tile_size/tile_overlap: 0 = auto. Caller frees with crispembed_text_sr_free_image().
/// Returns 0 on success, -1 on error.
CRISPEMBED_API int crispembed_text_sr_process(void * ctx, const uint8_t * pixels, int width, int height, int tile_size,
                                              int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                              int * out_height);

CRISPEMBED_API void crispembed_text_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// TBSRN Text-Line Super-Resolution — PaddleOCR Telescope (Apache-2.0).
// Upscales text-line crops (any size → 32×128) for improved recognition.
// Designed to run between detection and recognition in the OCR pipeline.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_tbsrn_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_tbsrn_sr_free(void * ctx);

/// Upscale a text-line crop. Input resized to 16×64, output is 32×128.
/// Caller frees with crispembed_tbsrn_sr_free_image().
CRISPEMBED_API int crispembed_tbsrn_sr_process(void * ctx, const uint8_t * pixels, int width, int height,
                                               uint8_t ** out_pixels, int * out_width, int * out_height);

CRISPEMBED_API void crispembed_tbsrn_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// PAN Whole-Image Super-Resolution — PaddleGAN PAN (Apache-2.0).
// 4× (or 2×) upscale with SCPA blocks + pixel attention. ~272K params.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_pan_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_pan_sr_free(void * ctx);
CRISPEMBED_API int crispembed_pan_sr_scale(const void * ctx);

CRISPEMBED_API int crispembed_pan_sr_process(void * ctx, const uint8_t * pixels, int width, int height, int tile_size,
                                             int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                             int * out_height);

CRISPEMBED_API void crispembed_pan_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// SAM 2.1 image segmentation — Meta SAM 2 (Apache-2.0), image mode (src/sam2.cpp).
// Hiera encoder + prompt encoder + two-way mask decoder; ~31M params (Hiera-tiny).
// One image, then any number of prompts. Gates: SAM2_FORCE_CPU, CRISPEMBED_SAM2_BENCH.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_sam2_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_sam2_free(void * ctx);
// Side of the network input (1024) and of the mask logits (256); backend name ("CPU", "MTL0").
CRISPEMBED_API int crispembed_sam2_image_size(const void * ctx);
CRISPEMBED_API int crispembed_sam2_mask_size(const void * ctx);
CRISPEMBED_API const char * crispembed_sam2_backend(const void * ctx);
// Encodes an 8-bit RGB image (resized and normalised inside), or an already prepared one:
// 3 x size x size planar floats, antialiased-bilinear resized, ImageNet-normalised. 0 on success.
CRISPEMBED_API int crispembed_sam2_set_image(void * ctx, const uint8_t * rgb, int width, int height);
CRISPEMBED_API int crispembed_sam2_set_image_f32(void * ctx, const float * chw);
// Raw decoder for the current image: points in the network frame (box corners first, labels 2 and 3;
// 1 object, 0 background) -> 4 x mask_size^2 logits (token 0 single mask, 1..3 alternatives), 4 scores.
CRISPEMBED_API int crispembed_sam2_predict(void * ctx, const float * points_xy, const int * labels, int n_points,
                                           float * mask_logits, float * scores);
// Image + points/box -> masks at the image's size (0/255, out_count x width x height, free with
// crispembed_sam2_free_masks). Points and box in image pixels; box may be NULL; multimask != 0 gives
// the three alternatives, else one mask (token 0, or the best alternative when token 0 is unstable).
CRISPEMBED_API int crispembed_sam2_process(void * ctx, const uint8_t * rgb, int width, int height,
                                           const float * points_xy, const int * labels, int n_points,
                                           const float * box_xyxy, int multimask, uint8_t ** out_masks,
                                           float * out_scores, int * out_count);
CRISPEMBED_API void crispembed_sam2_free_masks(uint8_t * masks);

// ---------------------------------------------------------------------------
// DAT (Dual Aggregation Transformer) Super-Resolution — ICCV 2023 (Apache-2.0).
// DAT-light x2: ~830K params, dual spatial+channel attention with AIM.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_dat_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_dat_sr_free(void * ctx);

CRISPEMBED_API int crispembed_dat_sr_process(void * ctx, const uint8_t * pixels, int width, int height, int tile_w,
                                             int tile_h, uint8_t ** out_pixels, int * out_width, int * out_height);

CRISPEMBED_API void crispembed_dat_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// SAFMN Whole-Image Super-Resolution — sunny2109/SAFMN (Apache-2.0).
// 4× (or 2×) upscale with SAFM+CCM AttBlocks + PixelShuffle. ~228K params.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_safmn_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_safmn_sr_free(void * ctx);
CRISPEMBED_API int crispembed_safmn_sr_scale(const void * ctx);

CRISPEMBED_API int crispembed_safmn_sr_process(void * ctx, const uint8_t * pixels, int width, int height, int tile_size,
                                               int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                               int * out_height);

CRISPEMBED_API void crispembed_safmn_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// SwinIR-light Whole-Image Super-Resolution — JingyunLiang/SwinIR (Apache-2.0).
// Swin Transformer for Image Restoration (ICCVW 2021).
// Lightweight: 4 RSTB × 6 Swin blocks, embed_dim=60, ~0.9M–4.2M params.
// Supports 2×, 3×, 4× upscale via PixelShuffle ending.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_swinir_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_swinir_sr_free(void * ctx);
CRISPEMBED_API int crispembed_swinir_sr_scale(const void * ctx);

CRISPEMBED_API int crispembed_swinir_sr_process(void * ctx, const uint8_t * pixels, int width, int height,
                                                int tile_size, int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                                int * out_height);

CRISPEMBED_API void crispembed_swinir_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// Real-ESRGAN Whole-Image Super-Resolution — xinntao/Real-ESRGAN (BSD-3).
// 4× upscale with SRVGGNetCompact (17 Conv+PReLU + PixelShuffle). ~620K params.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_esrgan_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_esrgan_sr_free(void * ctx);
CRISPEMBED_API int crispembed_esrgan_sr_scale(const void * ctx);

CRISPEMBED_API int crispembed_esrgan_sr_process(void * ctx, const uint8_t * pixels, int width, int height,
                                                int tile_size, int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                                int * out_height);

CRISPEMBED_API void crispembed_esrgan_sr_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// Restormer — Multi-task image restoration (denoise/deblur/SR). CVPR 2022.
// U-Net with MDTA (transposed attention) + GDFN. ~26M params, Apache-2.0.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_restormer_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_restormer_free(void * ctx);

CRISPEMBED_API int crispembed_restormer_process(void * ctx, const uint8_t * pixels, int width, int height,
                                                int tile_size, int tile_overlap, uint8_t ** out_pixels);

CRISPEMBED_API void crispembed_restormer_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// SCUNet — Image denoising (Swin-Conv-UNet hybrid blocks). CVPR 2022.
// U-Net combining Swin Transformer + residual Conv blocks. ~18M params, Apache-2.0.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_scunet_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_scunet_free(void * ctx);

CRISPEMBED_API int crispembed_scunet_process(void * ctx, const uint8_t * pixels, int width, int height,
                                             uint8_t ** out_pixels);

CRISPEMBED_API void crispembed_scunet_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// HAT — Hybrid Attention Transformer SR. CVPR 2023, MIT license.
// SOTA single-image SR. Window attention + OCAB + CAB. ~21M params.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_hat_sr_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_hat_sr_free(void * ctx);
CRISPEMBED_API int crispembed_hat_sr_scale(const void * ctx);

CRISPEMBED_API int crispembed_hat_sr_process(void * ctx, const uint8_t * pixels, int width, int height, int tile_size,
                                             int tile_overlap, uint8_t ** out_pixels, int * out_width,
                                             int * out_height);

CRISPEMBED_API void crispembed_hat_sr_free_image(uint8_t * pixels);
// InstructIR — All-in-one image restoration (NAFNet+ICB, ECCV 2024).
// 7 tasks: denoise, deblur, dehaze, derain, super_resolution, low_light, enhance.
// ~16M params, MIT license. Source: mv-lab/InstructIR.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_instructir_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_instructir_free(void * ctx);
CRISPEMBED_API int crispembed_instructir_n_tasks(const void * ctx);

CRISPEMBED_API int crispembed_instructir_process(void * ctx, int task, const uint8_t * pixels, int width, int height,
                                                 uint8_t ** out_pixels);

CRISPEMBED_API void crispembed_instructir_free_image(uint8_t * pixels);

// ---------------------------------------------------------------------------
// AdaIR — All-in-one image restoration (Restormer+AFLB+FFT, ICLR 2025).
// 5 tasks: denoise, derain, dehaze, deblur, low-light. ~28.8M params, MIT.
// Source: c-yn/AdaIR.
// ---------------------------------------------------------------------------

CRISPEMBED_API void * crispembed_adair_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_adair_free(void * ctx);

CRISPEMBED_API int crispembed_adair_process(void * ctx, const uint8_t * pixels, int width, int height,
                                            uint8_t ** out_pixels);

CRISPEMBED_API void crispembed_adair_free_image(uint8_t * pixels);

/// Variant with individual params (for FFI bindings that can't pass structs by value).
CRISPEMBED_API int crispembed_scan_cleanup_process_simple(void * ctx, const uint8_t * pixels, int width, int height,
                                                          int channels, int deskew, int crop_borders,
                                                          int whiten_background, int binarize, uint8_t ** out_pixels,
                                                          int * out_width, int * out_height);

// ── OCR pipeline: full per-stage builder ────────────────────────────────────
// For complete user control: a flat array of stages (grouped into per-source-
// type chains in reading order). The caller (Rust/Dart) owns the rich config
// and marshals it into this array — no JSON dependency in C++. Declared here
// (not by the other crispembed_ocr_pipeline_* decls) because crispembed_ocr_stage
// embeds crispembed_scan_cleanup_params, defined just above.

// Named stage selectors (append-only public ABI; values match map_engine()).
// Unlimited-OCR (v1) and Unlimited-OCR-2 share id 13; a variant-2 GGUF needs
// CRISPEMBED_UNLIMITED_OCR2=1. MiniCPM-OCR needs CRISPEMBED_MINICPM_OCR=1 and
// CRISPEMBED_QWEN35_OCR=1.
#define CRISPEMBED_OCR_ENGINE_DBNET_TROCR 0
#define CRISPEMBED_OCR_ENGINE_SURYA 1
#define CRISPEMBED_OCR_ENGINE_GOT 2
#define CRISPEMBED_OCR_ENGINE_GLM 3
#define CRISPEMBED_OCR_ENGINE_QWEN2VL 4
#define CRISPEMBED_OCR_ENGINE_INTERNVL2 5
#define CRISPEMBED_OCR_ENGINE_TESSERACT 6
#define CRISPEMBED_OCR_ENGINE_PARSEQ 7
#define CRISPEMBED_OCR_ENGINE_DEEPSEEK_OCR2 8
#define CRISPEMBED_OCR_ENGINE_PIX2STRUCT 9
#define CRISPEMBED_OCR_ENGINE_GRANITE_VISION 10
#define CRISPEMBED_OCR_ENGINE_LIGHTONOCR 11
#define CRISPEMBED_OCR_ENGINE_QWEN3VL 12
#define CRISPEMBED_OCR_ENGINE_UNLIMITED_OCR 13
#define CRISPEMBED_OCR_ENGINE_UNIFIED 14
#define CRISPEMBED_OCR_ENGINE_TESSERACT_FRAKTUR 15
#define CRISPEMBED_OCR_ENGINE_PPOCRV6 16
#define CRISPEMBED_OCR_ENGINE_EASYOCR 17
#define CRISPEMBED_OCR_ENGINE_OLMOCR 18
#define CRISPEMBED_OCR_ENGINE_LFM2_VL 19
#define CRISPEMBED_OCR_ENGINE_QWEN35_OCR 20
#define CRISPEMBED_OCR_ENGINE_OVISOCR2 21
#define CRISPEMBED_OCR_ENGINE_OVISOCR3 22
#define CRISPEMBED_OCR_ENGINE_MINICPM_OCR 23
#define CRISPEMBED_OCR_ENGINE_TELEOCR 24
#define CRISPEMBED_OCR_ENGINE_MINERU25_PRO 25
#define CRISPEMBED_OCR_ENGINE_OXR 26
#define CRISPEMBED_OCR_ENGINE_LECTOR 27
#define CRISPEMBED_OCR_ENGINE_WARAQA 28
#define CRISPEMBED_OCR_ENGINE_HEOCR 29
#define CRISPEMBED_OCR_ENGINE_PYLAIA 30
#define CRISPEMBED_OCR_ENGINE_MUHARAF 31
#define CRISPEMBED_OCR_ENGINE_HEOCR_CRNN 32
#define CRISPEMBED_OCR_ENGINE_EYNOLLAH 33
// One past the highest assigned selector (append-only; grows with new engines).
#define CRISPEMBED_OCR_ENGINE_COUNT 34

/// One pipeline stage: engine + models + cleanup + engine params + accept-gate.
typedef struct crispembed_ocr_stage {
    int source_type;      // 0=auto 1=screenshot 2=scanned_doc 3=photo
    int engine;           // Must match map_engine() in crispembed.cpp:
                          //  0=dbnet_trocr  1=surya   2=got   3=glm   4=qwen2vl
                          //  5=internvl2    6=tesseract          7=parseq
                          //  8=deepseek_ocr2  9=pix2struct  10=granite_vision
                          // 11=lightonocr  12=qwen3vl  13=unlimited_ocr
                          // 14=unified metadata-dispatched GGUF
                          // 15=tesseract_fraktur  16=ppocrv6  17=easyocr
                          // 18=olmocr      19=lfm2_vl   20=qwen35_ocr (experimental)
                          // 21=ovisocr2 (explicit gated format2; no registry default)
                          // 22=ovisocr3 (explicit gated format3 plain OCR)
                          // 23=minicpm_ocr (experimental, CRISPEMBED_MINICPM_OCR)
                          // 24=teleocr (experimental, CRISPEMBED_TELEOCR; explicit local GGUF)
                          // 25=mineru25_pro (native basic page pipeline; CRISPEMBED_MINERU25_PRO)
                          // 26=oxr (recognition/read-order only; CRISPEMBED_OXR)
                          // 27=lector (4B v2 or 2B v1 page, fixed prompt, local model_a)
                          // 28=waraqa (Arabic line CTC) 29=heocr (Hebrew line reader)
                          // 30=pylaia (HOME-Alcar medieval Latin line CRNN-CTC)
                          // 31=muharaf (Arabic handwriting line CTC)
                          // 32=heocr_crnn (HeOCR 48 px Hebrew print line CRNN, CRISPEMBED_HEOCR_CRNN_OCR)
                          // 33=eynollah (historical print; text line GGUF + CNN-RNN GGUF)
    const char * model_a; // det / single-model GGUF
    const char * model_b; // rec GGUF (dbnet_trocr / surya)
    const char * model_c; // optional line-orientation GGUF (PP-LCNet 0/180)
    int cleanup_enabled;
    int denoise;                            // NAFNet tier-2 for this stage
    crispembed_scan_cleanup_params cleanup; // the 10 classical knobs
    // Engine params (only the relevant ones are used per engine):
    float det_prob_threshold;
    float det_box_threshold;
    int det_target_short;
    int det_max_side;             // 0 = default 2000
    int det_min_height;           // 0 = default 30
    float det_width_height_ratio; // 0 = default 8; negative disables
    int det_max_candidates;       // 0 = default 1000; negative disables
    int det_dilation;             // 0 = default 1; negative disables
    int det_score_mode;           // 0 = fast, 1 = accurate
    int vlm_max_tokens;           // 0 = engine default
    const char * vlm_prompt;      // NULL/"" = engine default
    // Accept-gate:
    int min_chars;
    float min_confidence;
    // Tesseract engines: 0 = DBNet, 1 = classical page segmentation.
    int page_segmentation;
} crispembed_ocr_stage;

/// Build a pipeline from an explicit ordered stage array (full tweakability).
/// Stages with the same `source_type` form that type's chain, in array order.
CRISPEMBED_API void * crispembed_ocr_pipeline_init_stages(
    int router, const char * nafnet_model,
    const char * sr_model,       // optional text SR GGUF for low-DPI upscaling (NULL/"" = off)
    const char * punct_model,    // optional post-OCR punctuation/spacing restorer (NULL/"" = off)
    const char * lid_model,      // optional text LID GGUF for language detection (NULL/"" = off)
    const char * truecase_model, // optional truecaser GGUF for post-OCR truecasing (NULL/"" = off)
    const char * tess_model_dir, // dir of tesseract-{lang} GGUFs for LID auto-select (NULL/"" = off)
    const crispembed_ocr_stage * stages, int n_stages, int n_threads);

/// ABI probe for language bindings: returns sizeof(crispembed_ocr_stage) and,
/// when `offsets` is non-NULL, writes offsetof() of its 22 members in
/// declaration order (source_type .. page_segmentation; the nested `cleanup`
/// struct counts as one member), at most n_offsets of them. A binding test compares its #[repr(C)]
/// mirror with this, so a missing or reordered field fails a test instead of
/// shifting every later field at run time. Loads nothing.
CRISPEMBED_API size_t crispembed_ocr_stage_abi(size_t * offsets, int n_offsets);

// ---------------------------------------------------------------------------
// Punctuation Restoration — FireRedPunc / PCS
// ---------------------------------------------------------------------------
// Post-processing for CTC output (Tesseract LSTM, ASR, etc.): inserts
// spaces, punctuation, and capitalization into unpunctuated text.
// Two backends: FireRedPunc (BERT Chinese+multilingual, 5 classes) and
// PCS (XLM-R, punctuation + capitalization + segmentation).
// Copied from CrispASR; will be refactored into shared crisp_punc/ library.

/// Load a punctuation model (auto-detects FireRedPunc vs PCS from GGUF arch).
CRISPEMBED_API void * crispembed_punct_init(const char * model_path, int n_threads);
/// Free punct context.
CRISPEMBED_API void crispembed_punct_free(void * ctx);
/// Add punctuation/spaces to text. Returns string owned by context,
/// valid until next call or free.
CRISPEMBED_API const char * crispembed_punct_process(void * ctx, const char * text);

// ---------------------------------------------------------------------------
// OCR Result Renderers — text, hOCR, ALTO, PDF
// ---------------------------------------------------------------------------
// Re-exported from ocr_render.h for convenience. See that header for the
// full struct definitions (ocr_render_word, ocr_render_line, ocr_render_page,
// ocr_renderer). The C API here provides a simpler one-shot interface.

/// Render OCR results (from crispembed_ocr_pipeline_run) to a format string.
/// format: "text" | "hocr" | "alto" | "pdf"
/// Returns a newly allocated string (caller frees with crispembed_ocr_render_free()), or null on failure.
/// PDF here is text-only and ASCII-encoded. For image-bearing or multi-page
/// output use the binary-safe ocr_render.h lifecycle; do not concatenate PDFs/XML.
CRISPEMBED_API char * crispembed_ocr_render(const crispembed_ocr_result * results, int n_results, int page_width,
                                            int page_height, const char * format);
/// Free a one-shot rendered string in its allocating library. NULL is accepted.
CRISPEMBED_API void crispembed_ocr_render_free(char * output);

// ---------------------------------------------------------------------------
// Classical Preprocessing — dewarp, CC detect, deskew, adaptive binarize
// ---------------------------------------------------------------------------
// CPU-only, model-free, fast tier. No GGUF models needed.

/// PDF DPI profiling — analyse embedded images in a PDF page.
/// Returns 0 on success, -1 on error. Sets *out_dpi to the mean DPI
/// across all raster images on the page, and *out_n_images to the count.
CRISPEMBED_API int crispembed_pdf_page_dpi(const char * pdf_path, int page, float * out_dpi, int * out_n_images);

/// Per-page PDF DPI result returned by crispembed_pdf_all_pages_dpi().
typedef struct crispembed_pdf_page_dpi_result {
    float dpi;
    float dpi_min;
    float dpi_max;
    int n_images;
    float page_width_pt;
    float page_height_pt;
} crispembed_pdf_page_dpi_result;

/// Profile every page in a PDF. The returned array is owned by the caller and
/// must be released with crispembed_pdf_all_pages_dpi_free().
CRISPEMBED_API const crispembed_pdf_page_dpi_result * crispembed_pdf_all_pages_dpi(const char * pdf_path,
                                                                                   int * out_n_pages);
CRISPEMBED_API void crispembed_pdf_all_pages_dpi_free(const crispembed_pdf_page_dpi_result * results);

/// Dewarp a grayscale page (straighten curved text lines).
/// [out] must be pre-allocated (w*h bytes). Returns 0 on success.
CRISPEMBED_API int crispembed_dewarp(const uint8_t * gray, int w, int h, uint8_t * out, int * out_w, int * out_h);

/// TPS-based dewarp with explicit control points.
/// [out] must be pre-allocated (w*h bytes). Returns 0 on success.
CRISPEMBED_API int crispembed_tps_dewarp(const uint8_t * gray, int w, int h, const float * src_x, const float * src_y,
                                         const float * dst_x, const float * dst_y, int n, uint8_t * out);

/// TPS auto-dewarp using a learned localizer model (GGUF).
/// [out] must be pre-allocated (w*h bytes). Returns 0 on success.
CRISPEMBED_API int crispembed_tps_auto_dewarp(const uint8_t * gray, int w, int h, const char * model_path,
                                              uint8_t * out);

/// HeOCR page-level helper models (no text output).  Both are additive,
/// default-off helper runtimes: a page flattening model (UVDoc / HeOCR
/// flatten-uvdoc v1.0, MIT) and a scan-table detector + continuation head
/// (HeOCR scan-table-detector v1.3, Apache-2.0).  See docs/heocr-page-helpers.md.

/// One table box detected on a page (pixels).
typedef struct crispembed_heocr_table_box {
    float score;
    float x0, y0, x1, y1;
} crispembed_heocr_table_box;

/// Load a UVDoc flatten-uvdoc GGUF (arch `uvdoc`).  Returns NULL on failure.
CRISPEMBED_API void * crispembed_uvdoc_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_uvdoc_free(void * ctx);
/// Run the grid head on packed uint8 pixels (1, 3 or 4 channels).  Writes
/// rows*cols*2 floats (x,y interleaved, [-1,1]) into out_xy (capacity >= rows*cols*2).
/// Returns 0 on success.
CRISPEMBED_API int crispembed_uvdoc_grid(void * ctx, const uint8_t * pixels, int w, int h, int channels, float * out_xy,
                                         int capacity, int * out_rows, int * out_cols);
/// Full upstream flattening pipeline.  Returns 1 when flattened (*out_pixels is
/// malloc'd, free with crispembed_uvdoc_free_image), 0 when the sheet is already
/// flat (bend < threshold; *out_w = *out_h = 0), -1 on error.
CRISPEMBED_API int crispembed_uvdoc_flatten(void * ctx, const uint8_t * pixels, int w, int h, int channels,
                                            uint8_t ** out_pixels, int * out_w, int * out_h, int * out_ch,
                                            float * out_bend_deg);
CRISPEMBED_API void crispembed_uvdoc_free_image(void * pixels);

/// Load a HeOCR scan-table-detector GGUF (arch `heocr_table_det`).  Returns NULL on failure.
CRISPEMBED_API void * crispembed_heocr_table_det_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_heocr_table_det_free(void * ctx);
/// Detect tables on an upright page (packed uint8 pixels, 1/3/4 channels).
/// Writes up to capacity boxes (surest first) and returns the table count (0..12), -1 on error.
CRISPEMBED_API int crispembed_heocr_table_det_detect(void * ctx, const uint8_t * pixels, int w, int h, int channels,
                                                     crispembed_heocr_table_box * out_boxes, int capacity);
/// Link head over [pairs][68] pair features (heocr.pdf.scanlinks.link_features,
/// clipped to [-1,1] by the caller) -> pairs continuation logits.
/// Returns 0 on success.
CRISPEMBED_API int crispembed_heocr_table_det_continuation(void * ctx, const float * pair_features, int pairs,
                                                           float * out_logits);

/// Detect text line regions using connected components (model-free).
/// Returns array of {x,y,w,h} regions, caller frees with crispembed_cc_detect_free().
/// Returns NULL and sets *out_n to zero for no regions or allocation failure.
CRISPEMBED_API crispembed_ocr_result * crispembed_cc_detect(const uint8_t * gray, int w, int h, int * out_n);
/// Free a CC region array in the library that allocated it. NULL is accepted.
CRISPEMBED_API void crispembed_cc_detect_free(crispembed_ocr_result * results);

/// Find skew angle (degrees) of a document image.
/// Returns 0 on success; *angle is the rotation needed to deskew.
CRISPEMBED_API int crispembed_find_skew(const uint8_t * gray, int w, int h, float * angle, float * confidence);

/// Model-free page orientation fallback. Returns 0/90/180/270 degrees
/// clockwise and never rotates the input buffer.
CRISPEMBED_API int crispembed_detect_page_orientation(const uint8_t * gray, int w, int h, float * confidence);

/// Adaptive Otsu binarization (handles uneven lighting).
/// [out] must be pre-allocated (w*h bytes), receives 0/255 values.
CRISPEMBED_API void crispembed_adaptive_binarize(const uint8_t * gray, int w, int h, uint8_t * out);

/// Background normalization (handles gradients/shadows).
/// [out] must be pre-allocated (w*h bytes).
CRISPEMBED_API void crispembed_background_norm(const uint8_t * gray, int w, int h, uint8_t * out);

/// Despeckle: remove small noise components from a binary image.
/// [out] must be pre-allocated (w*h bytes), receives 0/255 values.
CRISPEMBED_API void crispembed_despeckle(const uint8_t * gray, int w, int h, int max_speckle_w, int max_speckle_h,
                                         uint8_t * out);

// ---------------------------------------------------------------------------
// Table Structure Recognition — rule-based grid detection + per-cell OCR.
// Extracts an HTML <table> from a cropped grayscale table image using
// morphological line detection and grid intersection analysis.
// ---------------------------------------------------------------------------

/// Initialize table parser.
/// ocr_model_path: Tesseract LSTM GGUF for built-in cell OCR (NULL = no OCR,
///                 cells will be empty in the returned HTML).
/// n_threads: CPU threads for OCR. Returns NULL on failure.
CRISPEMBED_API void * crispembed_table_parse_init(const char * ocr_model_path, int n_threads);

/// Free table parser context. Safe to call with NULL.
CRISPEMBED_API void crispembed_table_parse_free(void * ctx);

/// Parse a grayscale table image into an HTML string.
/// gray: readable uint8 grayscale pixels, row-major [height × width].
/// NULL pixels or invalid native dimensions return NULL before image processing.
/// Returns a newly allocated HTML string — caller must free with
/// crispembed_table_parse_free_string(). Returns NULL on failure.
CRISPEMBED_API char * crispembed_table_parse_to_html(void * ctx, const uint8_t * gray, int width, int height);

/// Free a string returned by crispembed_table_parse_to_html().
CRISPEMBED_API void crispembed_table_parse_free_string(char * str);

/// Detect the grid structure of a table image without running OCR.
/// Sets *out_n_rows and *out_n_cols to the number of rows and columns found.
/// Returns 0 on success, or -1 for invalid image metadata or no detected grid.
/// Clears each supplied count on failure. The caller supplies width*height bytes.
CRISPEMBED_API int crispembed_table_parse_detect_grid(const uint8_t * gray, int width, int height, int * out_n_rows,
                                                      int * out_n_cols);

// ---------------------------------------------------------------------------
// SystemOne joint-schema decisions — separate from Gemma flat decision/embedding
// interfaces. CPU/F32 Josev text profile, batch1, state-only clipping to512 tokens.
// Requires the explicitly opted-in packed/component model gates.
// ---------------------------------------------------------------------------
typedef struct crispembed_systemone_context crispembed_systemone_context;
// Local packed GGUF path. n_threads=0 selects2; otherwise1..64. NULL on error.
CRISPEMBED_API crispembed_systemone_context * crispembed_systemone_init(const char * model_path, int n_threads);
CRISPEMBED_API void crispembed_systemone_free(crispembed_systemone_context * ctx);
// Full publisher request: model/state/questions and optional id. Returns full
// model/answers/usage JSON, valid until next call/free. Failure clears old output.
CRISPEMBED_API const char * crispembed_systemone_run_json(crispembed_systemone_context * ctx, const char * request);
// NULL ctx returns this thread's last initialization/invalid-handle error.
CRISPEMBED_API const char * crispembed_systemone_error(const crispembed_systemone_context * ctx);
CRISPEMBED_API const char * crispembed_systemone_profile(const crispembed_systemone_context * ctx);

// ---------------------------------------------------------------------------
// Native Marker-style document conversion. Apache-derived document processing,
// optional native PDFium, and the separately gated TeleOCR GGUF/GGML backend.
// This is an alternative inference pipeline, not a Surya model port.
// ---------------------------------------------------------------------------
typedef struct crispembed_marker_context crispembed_marker_context;

typedef struct crispembed_marker_config {
    size_t struct_size;       // Must equal sizeof(crispembed_marker_config).
    const char * model_path;  // Local TeleOCR GGUF. Required for modes 0 and 2.
    const char * pdfium_path; // Explicit native PDFium library; required for PDF.
    const char * password;    // Optional PDF password; copied during init.
    int mode;                 // 0=auto (PDF text + TeleOCR), 1=digital text only, 2=force OCR.
    int n_threads;
    int first_page; // Inclusive, zero-based.
    int last_page;  // Inclusive; -1 selects the final page.
    int dpi;
    int max_tokens;
    int max_layout_tokens;
    int max_blocks;
    int max_pages;
    uint64_t max_pixels;
    uint64_t max_asset_bytes;
    int include_page_headers;
    int extract_images;
} crispembed_marker_config;

/// Returns a fully initialized, versioned configuration.
CRISPEMBED_API crispembed_marker_config crispembed_marker_default_config(void);
/// Requires CRISPEMBED_MARKER=1. Modes 0/2 also require CRISPEMBED_TELEOCR=1.
/// No model/library downloads. Copies strings; returns NULL with marker_error(NULL).
CRISPEMBED_API crispembed_marker_context * crispembed_marker_init(const crispembed_marker_config * config);
CRISPEMBED_API void crispembed_marker_free(crispembed_marker_context * ctx);
/// Convert a PDF or an image file. 1=success, 0=failure. Failure clears old output.
CRISPEMBED_API int crispembed_marker_convert(crispembed_marker_context * ctx, const char * file_path);
/// Convert tightly packed gray/RGB/RGBA pixels as a single page (modes 0/2).
CRISPEMBED_API int crispembed_marker_convert_raw(crispembed_marker_context * ctx, const uint8_t * pixels, int width,
                                                 int height, int channels);
/// Versioned extraction artifacts, gated by CRISPEMBED_MARKER_ARTIFACTS=1.
/// Open does not run OCR or load a model; initialize a text-mode context to use
/// it without model weights. Save preserves the current complete/partial view.
/// Both return 1 on success, 0 on failure. A failed open preserves the old view.
CRISPEMBED_API int crispembed_marker_save_extraction(crispembed_marker_context * ctx, const char * path);
CRISPEMBED_API int crispembed_marker_open_extraction(crispembed_marker_context * ctx, const char * path);

typedef enum crispembed_marker_job_status {
    CRISPEMBED_MARKER_JOB_ERROR = 0,
    CRISPEMBED_MARKER_JOB_RUNNING = 1,
    CRISPEMBED_MARKER_JOB_COMPLETE = 2,
    CRISPEMBED_MARKER_JOB_CANCELLED = 3
} crispembed_marker_job_status;
/// Incremental extraction also requires CRISPEMBED_MARKER_INCREMENTAL=1.
/// Start validates input/model/processing identities; resume=1 reads an existing
/// raw checkpoint and rejects any identity/selection mismatch. checkpoint_path
/// must name a file distinct from the input, model and PDFium library. Each
/// completed page is atomically persisted. PDF input requires explicit PDFium.
/// Start returns 1/0; step processes at most page_budget pages (1..64) and returns
/// a job status. Page work is synchronous; cancellation takes effect at a page
/// boundary. Completed pages remain inspectable after later failure/cancellation.
CRISPEMBED_API int crispembed_marker_start(crispembed_marker_context * ctx, const char * file_path,
                                           const char * checkpoint_path, int resume);
CRISPEMBED_API crispembed_marker_job_status crispembed_marker_step(crispembed_marker_context * ctx, int page_budget);
/// Thread-safe cancellation request; caller must keep ctx alive until it returns.
CRISPEMBED_API void crispembed_marker_cancel(crispembed_marker_context * ctx);
/// Owned progress JSON (schema crispembed.marker-progress/1), valid until next
/// progress call/start/convert/free. Query between bounded step calls.
CRISPEMBED_API const char * crispembed_marker_progress(crispembed_marker_context * ctx);
/// Format is markdown, html, json or chunks. Owned result valid until next render,
/// convert, start, step, open_extraction or free. JSON/chunks include provenance,
/// warnings and block geometry.
CRISPEMBED_API const char * crispembed_marker_render(crispembed_marker_context * ctx, const char * format);
CRISPEMBED_API const char * crispembed_marker_metadata(crispembed_marker_context * ctx);
/// Optional step after a successful conversion: split the converted pages into
/// documents with a PageCleave model (see crispembed_doc_split_*). Uses the
/// extracted page text and renders the pages of the original file again, so that
/// file must still be readable. Pages are numbered from 1 in the original file.
/// `cut` < 0 uses the model's threshold. Owned by ctx, valid until the next
/// split/convert/start/step/open_extraction or free. NULL on failure
/// (crispembed_marker_error).
CRISPEMBED_API const crispembed_doc_split_document * crispembed_marker_split_documents(crispembed_marker_context * ctx,
                                                                                       const char * model_path,
                                                                                       double cut, int * out_n);
/// NULL ctx returns this thread's last initialization/invalid-handle error.
CRISPEMBED_API const char * crispembed_marker_error(const crispembed_marker_context * ctx);
/// Image assets use safe generated basenames. Borrowed pointers remain valid
/// until the next convert/start/step/open_extraction or free. Client must
/// synchronize borrowed reads.
CRISPEMBED_API int crispembed_marker_asset_count(const crispembed_marker_context * ctx);
CRISPEMBED_API const char * crispembed_marker_asset_name(const crispembed_marker_context * ctx, int index);
CRISPEMBED_API const uint8_t * crispembed_marker_asset_data(const crispembed_marker_context * ctx, int index,
                                                            size_t * out_size);

#ifdef __cplusplus
}
#endif
