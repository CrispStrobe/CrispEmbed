//! Safe Rust wrapper for crispembed text embedding inference.
//!
//! # Quick start
//!
//! ```no_run
//! use crispembed::CrispEmbed;
//!
//! let mut model = CrispEmbed::new("/path/to/model.gguf", 0).unwrap();
//! let vec = model.encode("Hello, world!");
//! println!("dim={}, first={:.4}", vec.len(), vec[0]);
//!
//! // Batch (single graph pass)
//! let vecs = model.encode_batch(&["foo", "bar", "baz"]);
//!
//! // Sparse (BGE-M3)
//! if model.has_sparse() {
//!     let sparse = model.encode_sparse("query text");
//!     for (vocab_id, weight) in &sparse {
//!         println!("  token {} → {:.4}", vocab_id, weight);
//!     }
//! }
//! ```

use std::ffi::{c_char, CStr, CString};
use std::path::Path;

pub use crispembed_sys::CrispembedHparams;
mod word_align;
use word_align::{layer_to_c, CStringArray};
pub use word_align::{
    WordAlignExtraction, WordAlignMatching, WordAlignMethod, WordAlignOptions, WordLink,
};
mod systemone;
pub use systemone::SystemOne;
mod mineru;
pub use mineru::MinerU;
mod oxr;
pub use oxr::Oxr;
mod oxr_layout;
pub use oxr_layout::OxrLayout;
pub mod diacritizer;
pub mod paddle_batch;
pub use diacritizer::{Diacritizer, MarkedLetter, MarkedText, MarkedWord, MarkedWords};
pub mod doc_split;
pub use doc_split::{DocSplitter, SplitDocument};
pub mod marker;
pub use marker::{Marker, MarkerJobStatus, MarkerMode, MarkerOptions};
pub mod photo;
pub use photo::CrispScanPhoto;
pub mod model_download;
pub use model_download::{ModelDownloadFile, ModelDownloadInfo};

pub mod moedern_text;
pub use moedern_text::MoEdern;

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub desc: String,
    pub filename: String,
    pub size: String,
    pub license: String,
    pub model_card_url: String,
}

/// Licence facts for one registry entry, from `crispembed_model_license_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelLicenseInfo {
    /// Canonical registry name the queried name resolved to.
    pub name: String,
    /// SPDX-style licence tag, e.g. `cc-by-nc-4.0`. Pass this to
    /// [`CrispEmbed::resolve_model_accepting`] after the user consented.
    pub spdx: String,
    /// Upstream model card URL, where the licence terms are published.
    pub model_card_url: String,
    /// Human-readable registry description.
    pub display_name: String,
    /// True when a download needs explicit acceptance of `spdx`.
    pub requires_acceptance: bool,
}

#[derive(Debug, Clone)]
pub struct MaskPrediction {
    pub token_id: i32,
    pub token: String,
    pub logit: f32,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct MaskResult {
    pub position: i32,
    pub predictions: Vec<MaskPrediction>,
}

/// A loaded crispembed model.
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispEmbed` instance. `Send`-safe: you can move it across threads.
pub struct CrispEmbed {
    ctx: *mut crispembed_sys::CrispembedContext,
    dim: usize,
}

// Safety: the underlying C library serialises all mutable access through
// the opaque context pointer; we hold the only reference.
unsafe impl Send for CrispEmbed {}

/// Set the process-global GPU backend preference ("metal", "cuda", "vulkan",
/// ...), matched case-insensitively against the ggml device and registry
/// names. Call once BEFORE constructing any model. Empty string = auto.
/// An unavailable preference warns on stderr and falls back to auto; use the
/// per-engine `*_FORCE_CPU` environment variables to force CPU.
pub fn set_gpu_backend(name: &str) {
    let cn = CString::new(name).unwrap_or_default();
    unsafe { crispembed_sys::crispembed_set_gpu_backend(cn.as_ptr()) }
}

/// Load extra ggml backend modules into this process: a module file
/// (`ggml-cuda.dll` / `libggml-cuda.so`) or a directory of them, such as an
/// unpacked `crispembed-cuda-backend-<platform>` release archive. The module
/// must come from a release built on the same ggml commit. Call BEFORE
/// constructing any model, then pick the device with [`set_gpu_backend`].
/// Returns how many backends were registered (reasons for failures go to
/// stderr).
pub fn load_backends(path: &std::path::Path) -> i32 {
    let Some(cn) = path.to_str().and_then(|p| CString::new(p).ok()) else { return 0 };
    unsafe { crispembed_sys::crispembed_load_backends(cn.as_ptr()) }
}

/// Acknowledge that this process may run face *recognition* models.
///
/// A face template is biometric data — special-category personal data under
/// GDPR Art. 9, which generally needs an Art. 9(2) basis (e.g. explicit
/// consent) before you process it. Constructing a [`CrispFace`] over a
/// recognition model fails without this acknowledgement or the
/// `CRISPEMBED_ACCEPT_BIOMETRIC=1` environment variable. Detection is never
/// gated: a bounding box is not a template. See `POLICY.md`.
///
/// This is a speed bump and an audit trail, not a security control.
pub fn accept_biometric_use() {
    unsafe { crispembed_sys::crispembed_accept_biometric_use() }
}

/// Record the user's consent to one restricted model licence for LOADS in this
/// process. Engines whose weights carry such a licence refuse to load them
/// (from the registry, the cache, a local path or a pipeline stage) until it is
/// accepted: `qwen-research` (TeleOCR, Qwen2.5-VL-3B derivatives),
/// `tongyi-qianwen-research` (GOT-OCR2), `lfm1.0` (LFM2-VL), `oxr` (OXR-1.0
/// OCR / D-FINE layout), `cc-by-nc-4.0` (Jina OCR v1, Transcoda),
/// `cc-by-nc-sa-3.0` (PosFormer). The tag is the one [`ModelLicenseInfo::spdx`]
/// reports. The per-licence acknowledgement variables
/// (e.g. `CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1`) still work; download
/// acceptance ([`CrispEmbed::resolve_model_accepting`]) does not cover loads. Blanket
/// values (`""`, `"all"`, `"*"`) are refused. No environment variable is set.
pub fn accept_model_license(spdx: &str) -> Result<(), String> {
    if spdx.is_empty() || spdx == "all" || spdx == "*" {
        return Err(format!("accept_model_license needs one exact licence tag, got '{spdx}'"));
    }
    let tag = CString::new(spdx).map_err(|e| format!("invalid licence tag: {e}"))?;
    if unsafe { crispembed_sys::crispembed_accept_model_license(tag.as_ptr()) } == 1 {
        Ok(())
    } else {
        Err(format!("licence tag refused: '{spdx}'"))
    }
}

/// True when loading weights under `spdx` is currently acknowledged, through
/// [`accept_model_license`] or the environment.
pub fn model_license_load_accepted(spdx: &str) -> bool {
    match CString::new(spdx) {
        Ok(tag) => unsafe { crispembed_sys::crispembed_model_license_load_accepted(tag.as_ptr()) == 1 },
        Err(_) => false,
    }
}

/// Withdraw every consent recorded by [`accept_model_license`]. Models already
/// loaded stay loaded; environment variables are unchanged.
pub fn reset_model_license_acceptance() {
    unsafe { crispembed_sys::crispembed_reset_model_license_acceptance() }
}

/// The calling thread's most recent licence load refusal, if any.
fn last_license_refusal() -> Option<String> {
    let ptr = unsafe { crispembed_sys::crispembed_model_license_last_refusal() };
    if ptr.is_null() {
        return None;
    }
    let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
    (!text.is_empty()).then_some(text)
}

impl CrispEmbed {
    /// Load a GGUF model file.
    ///
    /// - `model_path` — path to the `.gguf` file.
    /// - `n_threads`  — CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let resolved = Self::resolve_model(model_path, None)?;
        Self::new_resolved(&resolved, n_threads)
    }

    fn new_resolved(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_init failed for '{model_path}'"));
        }
        let dim = unsafe {
            let hp = crispembed_sys::crispembed_get_hparams(ctx);
            if hp.is_null() {
                0
            } else {
                (*hp).n_output as usize
            }
        };
        Ok(Self { ctx, dim })
    }

    pub fn cache_dir() -> String {
        let ptr = unsafe { crispembed_sys::crispembed_cache_dir() };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn resolve_model(model_path: &str, auto_download: Option<bool>) -> Result<String, String> {
        Self::resolve_model_inner(model_path, auto_download, None)
    }

    /// Resolve like [`CrispEmbed::resolve_model`], accepting exactly the one
    /// licence `accepted_spdx` for this call only (typically
    /// [`ModelLicenseInfo::spdx`] after the user consented to this model).
    /// `"all"`, `"*"` and an empty tag are refused; a model under a different
    /// licence is refused; nothing is stored and no environment variable is
    /// set.
    pub fn resolve_model_accepting(
        model_path: &str,
        auto_download: Option<bool>,
        accepted_spdx: &str,
    ) -> Result<String, String> {
        if accepted_spdx.is_empty() || accepted_spdx == "all" || accepted_spdx == "*" {
            return Err(format!(
                "resolve_model_accepting needs one exact licence tag, got '{accepted_spdx}'"
            ));
        }
        Self::resolve_model_inner(model_path, auto_download, Some(accepted_spdx))
    }

    /// Licence facts of the registry entry `model_name` resolves to (the same
    /// entry [`CrispEmbed::resolve_model`] would fetch). `None` when the name
    /// is not in the registry.
    pub fn model_license_info(model_name: &str) -> Option<ModelLicenseInfo> {
        let arg = CString::new(model_name).ok()?;
        let mut name: *const c_char = std::ptr::null();
        let mut spdx: *const c_char = std::ptr::null();
        let mut card: *const c_char = std::ptr::null();
        let mut display: *const c_char = std::ptr::null();
        let rc = unsafe {
            crispembed_sys::crispembed_model_license_info(
                arg.as_ptr(),
                &mut name,
                &mut spdx,
                &mut card,
                &mut display,
            )
        };
        if rc < 0 {
            return None;
        }
        let read = |ptr: *const c_char| {
            if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        Some(ModelLicenseInfo {
            name: read(name),
            spdx: read(spdx),
            model_card_url: read(card),
            display_name: read(display),
            requires_acceptance: rc == 1,
        })
    }

    fn resolve_model_inner(
        model_path: &str,
        auto_download: Option<bool>,
        accepted_spdx: Option<&str>,
    ) -> Result<String, String> {
        let should_download = auto_download.unwrap_or_else(|| {
            !model_path.contains(".gguf") && !model_path.contains('/') && !model_path.contains('\\')
        });
        if Path::new(model_path).is_file() {
            return Ok(model_path.to_string());
        }

        // Prefer an existing cache hit before asking the native resolver to
        // download. Mirror native selection semantics: exact match first,
        // then the first fuzzy substring match.
        let cache_dir = Self::cache_dir();
        if !cache_dir.is_empty() {
            let model_key = model_path.to_ascii_lowercase();
            let models = Self::list_models();

            if let Some(model) = models.iter().find(|model| {
                model.name.eq_ignore_ascii_case(model_path)
                    || model.filename.eq_ignore_ascii_case(model_path)
            }) {
                let cached = Path::new(&cache_dir).join(&model.filename);
                if cached.is_file() {
                    return Ok(cached.to_string_lossy().into_owned());
                }
            }

            if let Some(model) = models.iter().find(|model| {
                model.name.to_ascii_lowercase().contains(&model_key)
                    || model.filename.to_ascii_lowercase().contains(&model_key)
            }) {
                let cached = Path::new(&cache_dir).join(&model.filename);
                if cached.is_file() {
                    return Ok(cached.to_string_lossy().into_owned());
                }
            }
        }

        let arg = CString::new(model_path).map_err(|e| format!("invalid model path: {e}"))?;
        let download = if should_download { 1 } else { 0 };
        let ptr = match accepted_spdx {
            None => unsafe { crispembed_sys::crispembed_resolve_model(arg.as_ptr(), download) },
            Some(spdx) => {
                let spdx = CString::new(spdx).map_err(|e| format!("invalid licence tag: {e}"))?;
                unsafe {
                    crispembed_sys::crispembed_resolve_model_accepting(
                        arg.as_ptr(),
                        download,
                        spdx.as_ptr(),
                    )
                }
            }
        };
        if ptr.is_null() {
            return Err(format!("could not resolve model '{model_path}'"));
        }
        let resolved = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        if resolved.is_empty() {
            Err(format!("could not resolve model '{model_path}'"))
        } else {
            Ok(resolved)
        }
    }

    /// Query prefix from the built-in registry name table, or empty string.
    pub fn query_prefix(model_name: &str) -> String {
        let name = match CString::new(model_name) {
            Ok(s) => s,
            Err(_) => return String::new(),
        };
        let ptr = unsafe { crispembed_sys::crispembed_query_prefix(name.as_ptr()) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Passage/document prefix from the built-in registry name table, or empty string.
    pub fn passage_prefix(model_name: &str) -> String {
        let name = match CString::new(model_name) {
            Ok(s) => s,
            Err(_) => return String::new(),
        };
        let ptr = unsafe { crispembed_sys::crispembed_passage_prefix(name.as_ptr()) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Read exact registered URLs, optional pins and companions without IO.
    /// This does not download a model or accept its license.
    pub fn model_download_info(exact_name: &str) -> Result<Option<ModelDownloadInfo>, String> {
        model_download::model_download_info(exact_name)
    }

    pub fn list_models() -> Vec<ModelInfo> {
        let n = unsafe { crispembed_sys::crispembed_n_models() };
        let mut models = Vec::with_capacity(n.max(0) as usize);
        for i in 0..n {
            let read = |ptr: *const c_char| {
                if ptr.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            };
            models.push(ModelInfo {
                name: read(unsafe { crispembed_sys::crispembed_model_name(i) }),
                desc: read(unsafe { crispembed_sys::crispembed_model_desc(i) }),
                filename: read(unsafe { crispembed_sys::crispembed_model_filename(i) }),
                size: read(unsafe { crispembed_sys::crispembed_model_size(i) }),
                license: read(unsafe { crispembed_sys::crispembed_model_license(i) }),
                model_card_url: read(unsafe { crispembed_sys::crispembed_model_card_url(i) }),
            });
        }
        models
    }

    /// Output embedding dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Set Matryoshka truncation dimension. Pass `0` to use the model default.
    pub fn set_dim(&mut self, dim: i32) {
        unsafe { crispembed_sys::crispembed_set_dim(self.ctx, dim) }
    }

    // ── LoRA adapter hot-swap ──────────────────────────────────────

    /// Activate a LoRA adapter by name.  Pass an empty string to deactivate
    /// all adapters (base model only).  Returns `true` on success.
    pub fn set_lora(&mut self, adapter_name: &str) -> bool {
        let c = CString::new(adapter_name).unwrap_or_default();
        unsafe { crispembed_sys::crispembed_set_lora(self.ctx, c.as_ptr()) == 1 }
    }

    /// Currently active LoRA adapter name, or `None` if none active.
    pub fn get_lora(&self) -> Option<String> {
        let ptr = unsafe { crispembed_sys::crispembed_get_lora(self.ctx) };
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .unwrap_or("")
            .to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    /// List available LoRA adapter names (empty if the model has no adapters).
    pub fn list_lora(&self) -> Vec<String> {
        let mut names_ptr: *const *const std::os::raw::c_char = std::ptr::null();
        let mut count: std::os::raw::c_int = 0;
        let ok =
            unsafe { crispembed_sys::crispembed_list_lora(self.ctx, &mut names_ptr, &mut count) };
        if ok == 0 || count <= 0 || names_ptr.is_null() {
            return Vec::new();
        }
        (0..count as usize)
            .filter_map(|i| {
                let p = unsafe { *names_ptr.add(i) };
                if p.is_null() {
                    None
                } else {
                    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                }
            })
            .collect()
    }

    /// Set a text prefix prepended to all inputs before tokenization.
    ///
    /// Typical values:
    /// - `"query: "` (E5, Jina v5)
    /// - `"search_query: "` / `"search_document: "` (Nomic)
    /// - `"Represent this sentence for searching relevant passages: "` (BGE)
    ///
    /// Pass an empty string to clear.
    pub fn set_prefix(&mut self, prefix: &str) {
        let cp = CString::new(prefix).unwrap_or_default();
        unsafe { crispembed_sys::crispembed_set_prefix(self.ctx, cp.as_ptr()) }
    }

    /// Get the current prefix (empty string if none set).
    pub fn prefix(&self) -> String {
        let ptr = unsafe { crispembed_sys::crispembed_get_prefix(self.ctx) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Query prefix from GGUF metadata (`colbert.query_prefix`), or empty string.
    pub fn ctx_query_prefix(&self) -> String {
        let ptr = unsafe { crispembed_sys::crispembed_ctx_query_prefix(self.ctx) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Passage/document prefix from GGUF metadata, or empty string.
    pub fn ctx_passage_prefix(&self) -> String {
        let ptr = unsafe { crispembed_sys::crispembed_ctx_passage_prefix(self.ctx) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    // ------------------------------------------------------------------
    // Capability queries
    // ------------------------------------------------------------------

    /// Returns `true` if the model has a sparse retrieval head (BGE-M3 sparse).
    pub fn has_sparse(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_sparse(self.ctx) != 0 }
    }

    /// Returns `true` if the model has a ColBERT multi-vector head.
    pub fn has_colbert(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_colbert(self.ctx) != 0 }
    }

    /// Returns `true` if the model is a cross-encoder reranker.
    pub fn is_reranker(&self) -> bool {
        unsafe { crispembed_sys::crispembed_is_reranker(self.ctx) != 0 }
    }

    // ------------------------------------------------------------------
    // Dense encode
    // ------------------------------------------------------------------

    /// Encode a single text to an L2-normalised embedding.
    pub fn encode(&mut self, text: &str) -> Vec<f32> {
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut n_dim: i32 = 0;
        let ptr =
            unsafe { crispembed_sys::crispembed_encode(self.ctx, ctext.as_ptr(), &mut n_dim) };
        if ptr.is_null() || n_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, n_dim as usize) }.to_vec()
    }

    /// Encode multiple texts and return one embedding per input in the same order.
    ///
    /// The current native dense batch implementation runs items sequentially
    /// to preserve exact agreement with repeated single-text encodes.
    pub fn encode_batch(&mut self, texts: &[&str]) -> Vec<Vec<f32>> {
        if texts.is_empty() {
            return vec![];
        }
        let cstrings: Vec<CString> = texts.iter().filter_map(|t| CString::new(*t).ok()).collect();
        if cstrings.len() != texts.len() {
            return vec![];
        }
        let ptrs: Vec<*const c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();

        let mut n_dim: i32 = 0;
        let flat = unsafe {
            crispembed_sys::crispembed_encode_batch(
                self.ctx,
                ptrs.as_ptr(),
                ptrs.len() as i32,
                &mut n_dim,
            )
        };
        if flat.is_null() || n_dim <= 0 {
            return vec![];
        }
        let dim = n_dim as usize;
        let raw = unsafe { std::slice::from_raw_parts(flat, dim * texts.len()) };
        raw.chunks(dim).map(|c| c.to_vec()).collect()
    }

    // ------------------------------------------------------------------
    // Sparse encode (BGE-M3 SPLADE-style)
    // ------------------------------------------------------------------

    /// Encode `text` to a sparse term-weight vector.
    ///
    /// Returns a list of `(vocab_token_id, weight)` pairs with `weight > 0`.
    /// Returns an empty vector if the model has no sparse head or encoding fails.
    pub fn encode_sparse(&mut self, text: &str) -> Vec<(i32, f32)> {
        if !self.has_sparse() {
            return vec![];
        }
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut indices_ptr: *const i32 = std::ptr::null();
        let mut values_ptr: *const f32 = std::ptr::null();
        let n = unsafe {
            crispembed_sys::crispembed_encode_sparse(
                self.ctx,
                ctext.as_ptr(),
                &mut indices_ptr,
                &mut values_ptr,
            )
        };
        if n <= 0 || indices_ptr.is_null() || values_ptr.is_null() {
            return vec![];
        }
        let indices = unsafe { std::slice::from_raw_parts(indices_ptr, n as usize) };
        let values = unsafe { std::slice::from_raw_parts(values_ptr, n as usize) };
        indices
            .iter()
            .zip(values.iter())
            .map(|(&i, &v)| (i, v))
            .collect()
    }

    // ------------------------------------------------------------------
    // Multi-vector encode (ColBERT)
    // ------------------------------------------------------------------

    /// Encode `text` to per-token L2-normalised embeddings.
    ///
    /// Returns one `Vec<f32>` per (non-padding) token.
    /// Returns an empty vector if the model has no ColBERT head or encoding fails.
    pub fn encode_multivec(&mut self, text: &str) -> Vec<Vec<f32>> {
        if !self.has_colbert() {
            return vec![];
        }
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut n_tokens: i32 = 0;
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_multivec(
                self.ctx,
                ctext.as_ptr(),
                &mut n_tokens,
                &mut out_dim,
            )
        };
        if ptr.is_null() || n_tokens <= 0 || out_dim <= 0 {
            return vec![];
        }
        let dim = out_dim as usize;
        let raw = unsafe { std::slice::from_raw_parts(ptr, (n_tokens * out_dim) as usize) };
        raw.chunks(dim).map(|c| c.to_vec()).collect()
    }

    /// ColBERT MaxSim score between query and document token vectors.
    pub fn colbert_score(
        query_vecs: &[f32],
        n_query: i32,
        doc_vecs: &[f32],
        n_doc: i32,
        dim: i32,
    ) -> f32 {
        unsafe {
            crispembed_sys::crispembed_colbert_score(
                query_vecs.as_ptr(),
                n_query,
                doc_vecs.as_ptr(),
                n_doc,
                dim,
            )
        }
    }

    // ------------------------------------------------------------------
    // Per-token contextual embeddings (any encoder model)
    // ------------------------------------------------------------------

    /// Tokenizer family: `1`=WordPiece (`##` continuation), `2`=SentencePiece
    /// (`▁` word-start marker), `3`=BPE, `0`=unknown. Aligner code uses this
    /// to interpret subword markers when grouping tokens back into words.
    pub fn tokenizer_kind(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_tokenizer_kind(self.ctx) as i32 }
    }

    /// Encode `text` to per-token L2-normalised final hidden states. Works
    /// on any encoder model — not gated on the ColBERT head. Returns one
    /// `(token_string, embedding)` tuple per non-padding token, in order.
    ///
    /// Designed for SimAlign-style word aligners that take cosine
    /// similarity over contextual token embeddings between two languages.
    pub fn encode_tokens(&mut self, text: &str) -> Vec<(String, Vec<f32>)> {
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut n_tokens: i32 = 0;
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_tokens(
                self.ctx,
                ctext.as_ptr(),
                &mut n_tokens,
                &mut out_dim,
            )
        };
        if ptr.is_null() || n_tokens <= 0 || out_dim <= 0 {
            return vec![];
        }
        let dim = out_dim as usize;
        let n = n_tokens as usize;
        let raw = unsafe { std::slice::from_raw_parts(ptr, n * dim) };
        let ids_ptr = unsafe { crispembed_sys::crispembed_last_token_ids(self.ctx) };
        let ids: &[i32] = if ids_ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(ids_ptr, n) }
        };

        let mut out = Vec::with_capacity(n);
        for (t, vec) in raw.chunks(dim).enumerate() {
            let tok_id = ids.get(t).copied().unwrap_or(-1);
            let tok = if tok_id < 0 {
                String::new()
            } else {
                let cstr = unsafe { crispembed_sys::crispembed_token_str(self.ctx, tok_id) };
                if cstr.is_null() {
                    String::new()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(cstr) }
                        .to_string_lossy()
                        .into_owned()
                }
            };
            out.push((tok, vec.to_vec()));
        }
        out
    }

    /// Native hidden states, with vocabulary IDs including BOS/EOS. No L2
    /// normalization. LFM2 masked encoders default on for CPU; GPU requires CRISPEMBED_LFM2_ENCODER=1.
    pub fn encode_tokens_raw(&mut self, text: &str) -> Result<(Vec<i32>, Vec<Vec<f32>>), String> {
        let text = CString::new(text).map_err(|e| e.to_string())?;
        let (mut n, mut dim) = (0, 0);
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_tokens_raw(self.ctx, text.as_ptr(), &mut n, &mut dim)
        };
        if ptr.is_null() || n <= 0 || dim <= 0 {
            return Err("Raw token encoding failed or is unsupported".into());
        }
        let ids = unsafe { crispembed_sys::crispembed_last_token_ids(self.ctx) };
        if ids.is_null() {
            return Err("Token encoding returned no IDs".into());
        }
        let features = unsafe { std::slice::from_raw_parts(ptr, n as usize * dim as usize) }
            .chunks(dim as usize)
            .map(|row| row.to_vec())
            .collect();
        Ok((
            unsafe { std::slice::from_raw_parts(ids, n as usize) }.to_vec(),
            features,
        ))
    }

    /// Link the words of a sentence to the words of its translation with
    /// awesome-align or SimAlign. Both sides are pre-split into words, with
    /// punctuation separate; link indices refer to these slices. Links are
    /// ordered by `(src, tgt)`. No query/document prefix is applied.
    ///
    /// Needs an encoder that knows both languages (mBERT, XLM-R, RoBERTa or a
    /// model derived from them). Texts past its length limit (510 subwords for
    /// mBERT and XLM-R) are divided, see [`WordAlignOptions`].
    pub fn align_words<S: AsRef<str>, T: AsRef<str>>(
        &mut self,
        src_words: &[S],
        tgt_words: &[T],
        options: &WordAlignOptions,
    ) -> Result<Vec<WordLink>, String> {
        let src = CStringArray::new(src_words)?;
        let tgt = CStringArray::new(tgt_words)?;
        let params = options.to_c()?;
        let mut links = std::ptr::null();
        let n = unsafe {
            crispembed_sys::crispembed_word_align(
                self.ctx,
                src.ptrs.as_ptr(),
                src.len()?,
                tgt.ptrs.as_ptr(),
                tgt.len()?,
                &params,
                &mut links,
            )
        };
        if n < 0 {
            return Err(self.word_align_error());
        }
        if n == 0 {
            return Ok(vec![]);
        }
        Ok(unsafe { std::slice::from_raw_parts(links, n as usize) }
            .iter()
            .map(|l| WordLink {
                src: l.src as usize,
                tgt: l.tgt as usize,
                score: l.score,
            })
            .collect())
    }

    /// The unnormalized hidden states [`align_words`](Self::align_words) runs
    /// on, for callers with their own matching: one `(word index, vector)` per
    /// subword, without special tokens. `layer` as in [`WordAlignOptions`].
    pub fn encode_words<S: AsRef<str>>(
        &mut self,
        words: &[S],
        layer: Option<u32>,
    ) -> Result<Vec<(usize, Vec<f32>)>, String> {
        let words = CStringArray::new(words)?;
        let (mut n, mut dim) = (0, 0);
        let mut ids = std::ptr::null();
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_words(
                self.ctx,
                words.ptrs.as_ptr(),
                words.len()?,
                layer_to_c(layer)?,
                &mut ids,
                &mut n,
                &mut dim,
            )
        };
        if ptr.is_null() || ids.is_null() || n <= 0 || dim <= 0 {
            return Err(self.word_align_error());
        }
        let (n, dim) = (n as usize, dim as usize);
        let ids = unsafe { std::slice::from_raw_parts(ids, n) };
        let rows = unsafe { std::slice::from_raw_parts(ptr, n * dim) };
        Ok(ids
            .iter()
            .zip(rows.chunks(dim))
            .map(|(&w, row)| (w as usize, row.to_vec()))
            .collect())
    }

    fn word_align_error(&self) -> String {
        let ptr = unsafe { crispembed_sys::crispembed_word_align_error(self.ctx) };
        let reason = if ptr.is_null() {
            String::new()
        } else {
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        };
        if reason.is_empty() {
            "Word alignment failed".into()
        } else {
            reason
        }
    }

    pub fn has_masked_lm(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_masked_lm(self.ctx) != 0 }
    }

    /// Raw vocabulary logits for each literal <|mask|>, evaluated jointly.
    /// No query/document prefix is applied.
    pub fn masked_logits(&mut self, text: &str) -> Result<(Vec<i32>, Vec<Vec<f32>>), String> {
        let text = CString::new(text).map_err(|e| e.to_string())?;
        let (mut n, mut vocab) = (0, 0);
        let mut positions = std::ptr::null();
        let ptr = unsafe {
            crispembed_sys::crispembed_masked_logits(
                self.ctx,
                text.as_ptr(),
                &mut n,
                &mut vocab,
                &mut positions,
            )
        };
        if ptr.is_null() || positions.is_null() || n <= 0 || vocab <= 0 {
            return Err("Masked prediction requires an enabled encoder and <|mask|> token".into());
        }
        let logits = unsafe { std::slice::from_raw_parts(ptr, n as usize * vocab as usize) }
            .chunks(vocab as usize)
            .map(|row| row.to_vec())
            .collect();
        Ok((
            unsafe { std::slice::from_raw_parts(positions, n as usize) }.to_vec(),
            logits,
        ))
    }

    pub fn token_bytes(&self, token_id: i32) -> Result<Vec<u8>, String> {
        let mut size = 0;
        let ptr = unsafe { crispembed_sys::crispembed_token_bytes(self.ctx, token_id, &mut size) };
        if ptr.is_null() || size < 0 {
            return Err("Invalid token ID or unsupported decoder".into());
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size as usize) }.to_vec())
    }

    /// Whether the model exposes the calibrated typed-decision head.
    pub fn has_decision(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_decision(self.ctx) != 0 }
    }

    /// Score normalized embeddings through the calibrated head. type_id is
    /// 0=choice, 1=score, 2=noul; each input vector has 768 coordinates.
    pub fn decision_scores(
        &mut self,
        state: &[f32],
        question: &[f32],
        options: &[Vec<f32>],
        type_id: i32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if !self.has_decision()
            || state.len() != 768
            || question.len() != 768
            || options.is_empty()
            || options.len() > 4096
            || !(0..=2).contains(&type_id)
            || options.iter().any(|v| v.len() != 768)
        {
            return Err("Invalid decision embedding dimensions/type or unsupported model".into());
        }
        let flat: Vec<f32> = options.iter().flatten().copied().collect();
        if state
            .iter()
            .chain(question)
            .chain(&flat)
            .any(|v| !v.is_finite())
        {
            return Err("Embeddings must be finite".into());
        }
        let mut logits = vec![0.; options.len()];
        let mut probabilities = vec![0.; options.len()];
        let ok = unsafe {
            crispembed_sys::crispembed_decision_scores(
                self.ctx,
                state.as_ptr(),
                question.as_ptr(),
                flat.as_ptr(),
                options.len() as i32,
                type_id,
                logits.as_mut_ptr(),
                probabilities.as_mut_ptr(),
            )
        };
        if ok == 0 {
            return Err("Decision scoring failed".into());
        }
        Ok((logits, probabilities))
    }

    /// Submit {state, questions, workflow?} JSON and return typed-answer JSON.
    /// Values retain their string/integer/boolean types. Requires the opt-in
    /// CPU GemmaDecision backend; returned data is copied before reuse.
    pub fn decide_json(&mut self, request: &str) -> Result<String, String> {
        if !self.has_decision() {
            return Err("Model has no typed-decision head".into());
        }
        let request = CString::new(request).map_err(|_| "Request contains NUL")?;
        let result = unsafe { crispembed_sys::crispembed_decide_json(self.ctx, request.as_ptr()) };
        if result.is_null() {
            let error = unsafe { crispembed_sys::crispembed_decision_error(self.ctx) };
            return Err(if error.is_null() {
                "Typed decision failed".into()
            } else {
                unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned()
            });
        }
        Ok(unsafe { CStr::from_ptr(result) }
            .to_string_lossy()
            .into_owned())
    }

    /// Top predictions per [MASK]/<|mask|>, with full-vocabulary probabilities.
    pub fn fill_mask(&mut self, text: &str, top_k: usize) -> Result<Vec<MaskResult>, String> {
        if top_k == 0 {
            return Err("top_k must be positive".into());
        }
        let (positions, logits) = self.masked_logits(&text.replace("[MASK]", "<|mask|>"))?;
        let mut result = Vec::with_capacity(positions.len());
        for (position, row) in positions.into_iter().zip(logits) {
            if top_k > row.len() {
                return Err("top_k exceeds vocabulary size".into());
            }
            let mut ids: Vec<usize> = (0..row.len()).collect();
            ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let maximum = row[ids[0]] as f64;
            let denominator: f64 = row.iter().map(|&v| (v as f64 - maximum).exp()).sum();
            let mut predictions = Vec::with_capacity(top_k);
            for &id in &ids[..top_k] {
                predictions.push(MaskPrediction {
                    token_id: id as i32,
                    token: String::from_utf8_lossy(&self.token_bytes(id as i32)?).into_owned(),
                    logit: row[id],
                    score: (row[id] as f64 - maximum).exp() / denominator,
                });
            }
            result.push(MaskResult {
                position,
                predictions,
            });
        }
        Ok(result)
    }

    // ------------------------------------------------------------------
    // Audio encoding (BidirLM-Omni and similar)
    // ------------------------------------------------------------------

    /// Whether this build of CrispEmbed has audio support compiled in.
    /// (Whether *this model* has an audio tower is only known after the
    /// first `encode_audio` call — failures return an empty vector.)
    pub fn has_audio(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_audio(self.ctx) != 0 }
    }

    /// Encode raw 16 kHz mono float32 PCM into the model's shared
    /// embedding space (same dim as `encode(text)` for omnimodal models,
    /// suitable for cross-modal cosine similarity).
    ///
    /// Returns an empty vector if the model lacks an audio tower or
    /// encoding fails.
    pub fn encode_audio(&mut self, pcm: &[f32]) -> Vec<f32> {
        if !self.has_audio() {
            return vec![];
        }
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_audio(
                self.ctx,
                pcm.as_ptr(),
                pcm.len() as i32,
                &mut out_dim,
            )
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }

    // ------------------------------------------------------------------
    // Image encoding (BidirLM-Omni vision tower)
    // ------------------------------------------------------------------

    /// Whether this build has vision support compiled in. Whether the
    /// loaded GGUF has a vision tower is only known after the first
    /// `encode_image` call.
    pub fn has_vision(&self) -> bool {
        unsafe { crispembed_sys::crispembed_has_vision(self.ctx) != 0 }
    }

    /// Encode pre-flattened pixel patches into the model's shared
    /// embedding space. Mean-pools across merged tokens and L2-normalizes.
    ///
    /// `pixel_patches` is row-major `(n_patches, 1536)` float32, produced
    /// by an HF `Qwen2VLImageProcessorFast`-equivalent pipeline.
    /// `grid_thw` is `(n_images, 3)` int32.
    pub fn encode_image(&mut self, pixel_patches: &[f32], grid_thw: &[i32]) -> Vec<f32> {
        if grid_thw.len() % 3 != 0 {
            return vec![];
        }
        let n_images = (grid_thw.len() / 3) as i32;
        // patch_flat_dim = 1536 for the standard 16×16 RGB / temporal=2 config —
        // could be queried from hparams, but matching the converter contract is
        // simpler. Caller is expected to have used a compatible preprocessor.
        let n_patches = if pixel_patches.is_empty() {
            0
        } else {
            // Recover from grid_thw: sum of t·h·w across images.
            grid_thw.chunks(3).map(|c| c[0] * c[1] * c[2]).sum::<i32>()
        };
        if n_patches <= 0 {
            return vec![];
        }

        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_image(
                self.ctx,
                pixel_patches.as_ptr(),
                n_patches,
                grid_thw.as_ptr(),
                n_images,
                &mut out_dim,
            )
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }

    /// Raw vision tower output (un-pooled, un-normalized).
    /// Returns `(image_embeds, deepstack_features)` where each entry is a
    /// flat row-major buffer of `n_merged * dim` floats.
    pub fn encode_image_raw(
        &mut self,
        pixel_patches: &[f32],
        grid_thw: &[i32],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let empty = (Vec::new(), Vec::new());
        if grid_thw.len() % 3 != 0 {
            return empty;
        }
        let n_images = (grid_thw.len() / 3) as i32;
        let n_patches = grid_thw.chunks(3).map(|c| c[0] * c[1] * c[2]).sum::<i32>();
        if n_patches <= 0 {
            return empty;
        }

        let mut n_merged: i32 = 0;
        let mut out_dim: i32 = 0;
        let mut n_deepstack: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_image_raw(
                self.ctx,
                pixel_patches.as_ptr(),
                n_patches,
                grid_thw.as_ptr(),
                n_images,
                &mut n_merged,
                &mut out_dim,
                &mut n_deepstack,
            )
        };
        if ptr.is_null() || n_merged <= 0 {
            return empty;
        }
        let per_slab = (n_merged * out_dim) as usize;
        let total = (1 + n_deepstack as usize) * per_slab;
        let flat = unsafe { std::slice::from_raw_parts(ptr, total) };
        let img = flat[..per_slab].to_vec();
        let mut deepstack = Vec::with_capacity(n_deepstack as usize);
        for k in 0..n_deepstack as usize {
            let beg = (1 + k) * per_slab;
            deepstack.push(flat[beg..beg + per_slab].to_vec());
        }
        (img, deepstack)
    }

    /// Load an image from disk, preprocess it, and encode it via the vision
    /// tower. Returns an L2-normalized cross-modal embedding (same dim as
    /// `encode(text)` for omnimodal models).
    ///
    /// The C++ preprocessor uses bilinear resize (vs torchvision bicubic +
    /// antialias used by HF) — expect cosine ≈ 0.95–0.98 on photographs.
    ///
    /// Returns an empty vector on failure (disk error, missing vision tower).
    pub fn encode_image_file(&mut self, path: &str) -> Vec<f32> {
        let cpath = match CString::new(path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_image_file(self.ctx, cpath.as_ptr(), &mut out_dim)
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }

    /// Load an image from disk, preprocess it, and produce a text-conditioned
    /// multimodal embedding. `text` must contain the correct number of
    /// `image_token_id` placeholders for the grid that `smart_resize` will
    /// produce — call `preprocess_image` first to learn `grid_thw`, then
    /// build the text template.
    ///
    /// Same bilinear-resize parity caveat as `encode_image_file`.
    ///
    /// Returns an empty vector on failure.
    pub fn encode_text_with_image_file(&mut self, text: &str, image_path: &str) -> Vec<f32> {
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let cpath = match CString::new(image_path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_text_with_image_file(
                self.ctx,
                ctext.as_ptr(),
                cpath.as_ptr(),
                &mut out_dim,
            )
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }

    // ------------------------------------------------------------------
    // Reranker
    // ------------------------------------------------------------------

    /// Score a (query, document) pair. Returns a raw relevance logit.
    ///
    /// Higher is more relevant. Returns `f32::NAN` if the model is not a
    /// reranker or if encoding fails.
    pub fn rerank(&mut self, query: &str, document: &str) -> f32 {
        if !self.is_reranker() {
            return f32::NAN;
        }
        let cq = match CString::new(query) {
            Ok(s) => s,
            Err(_) => return f32::NAN,
        };
        let cd = match CString::new(document) {
            Ok(s) => s,
            Err(_) => return f32::NAN,
        };
        unsafe { crispembed_sys::crispembed_rerank(self.ctx, cq.as_ptr(), cd.as_ptr()) }
    }

    // ------------------------------------------------------------------
    // Bi-encoder reranking (cosine similarity of L2-normalised embeddings)
    // ------------------------------------------------------------------

    /// Rank documents by cosine similarity to the query embedding.
    ///
    /// Encodes query and all documents in a single batch, computes dot
    /// products of L2-normalised embeddings (= cosine similarity), and
    /// returns `(document_index, score)` pairs sorted by score descending.
    ///
    /// If `top_n` is `Some(k)`, only the top-k results are returned.
    pub fn rerank_biencoder(
        &mut self,
        query: &str,
        documents: &[&str],
        top_n: Option<usize>,
    ) -> Vec<(usize, f32)> {
        let mut all_texts: Vec<&str> = Vec::with_capacity(1 + documents.len());
        all_texts.push(query);
        all_texts.extend_from_slice(documents);

        let embeddings = self.encode_batch(&all_texts);
        if embeddings.is_empty() || embeddings.len() != all_texts.len() {
            return vec![];
        }

        let query_vec = &embeddings[0];
        let mut scored: Vec<(usize, f32)> = embeddings[1..]
            .iter()
            .enumerate()
            .map(|(i, doc_vec)| {
                let dot: f32 = query_vec
                    .iter()
                    .zip(doc_vec.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (i, dot)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if let Some(k) = top_n {
            scored.truncate(k);
        }
        scored
    }
}

impl Drop for CrispEmbed {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_free(self.ctx) }
    }
}

// ======================================================================
// Face detection & recognition
// ======================================================================

pub use crispembed_sys::{CrispembedFaceDetection, CrispembedFaceResult};

/// A loaded face model — either a detector (e.g. SCRFD) or a recogniser
/// (e.g. SFace).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispFace` instance. `Send`-safe: you can move it across threads.
pub struct CrispFace {
    ctx: *mut crispembed_sys::CrispembedFaceContext,
}

// Safety: same guarantee as CrispEmbed — the C library serialises all
// mutable access through the opaque context pointer.
unsafe impl Send for CrispFace {}

impl CrispFace {
    /// Load a face model from `model_path`.
    ///
    /// - `model_path` — path to the model file.
    /// - `n_threads`  — CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_face_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_face_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Embedding dimension produced by a recognition model.
    /// Returns `0` for a pure detection model.
    pub fn dim(&self) -> usize {
        unsafe { crispembed_sys::crispembed_face_dim(self.ctx) }.max(0) as usize
    }

    /// Model type string (e.g. `"scrfd"`, `"sface"`).
    pub fn model_type(&self) -> String {
        let ptr = unsafe { crispembed_sys::crispembed_face_type(self.ctx) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Detect faces in the image at `image_path`.
    ///
    /// - `conf_threshold` — minimum detection confidence in `[0, 1]`.
    ///
    /// Returns a `Vec` of [`CrispembedFaceDetection`] structs (bounding box,
    /// confidence, 5-point landmarks). Returns an empty vector on failure.
    pub fn detect(
        &mut self,
        image_path: &str,
        conf_threshold: f32,
    ) -> Vec<CrispembedFaceDetection> {
        self.detect_with_size(image_path, conf_threshold, 0)
    }

    /// Like [`detect`] but with a configurable detection input resolution.
    /// `det_size = 0` uses the default (640).
    pub fn detect_with_size(
        &mut self,
        image_path: &str,
        conf_threshold: f32,
        det_size: i32,
    ) -> Vec<CrispembedFaceDetection> {
        let path = match CString::new(image_path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut n_faces: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_detect_faces(
                self.ctx,
                path.as_ptr(),
                conf_threshold,
                det_size,
                &mut n_faces,
            )
        };
        if ptr.is_null() || n_faces <= 0 {
            return vec![];
        }
        // Copy structs out of the context-owned buffer so the caller owns them.
        let slice = unsafe { std::slice::from_raw_parts(ptr, n_faces as usize) };
        slice
            .iter()
            .map(|d| CrispembedFaceDetection {
                x: d.x,
                y: d.y,
                w: d.w,
                h: d.h,
                confidence: d.confidence,
                landmarks: d.landmarks,
            })
            .collect()
    }

    /// Encode the face described by `landmarks` (10 floats: 5 × [x, y])
    /// cropped from `image_path` into a face embedding.
    ///
    /// Returns an empty vector on failure.
    pub fn encode_face(&mut self, image_path: &str, landmarks: &[f32; 10]) -> Vec<f32> {
        let path = match CString::new(image_path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_encode_face(
                self.ctx,
                path.as_ptr(),
                landmarks.as_ptr(),
                &mut out_dim,
            )
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }
}

impl Drop for CrispFace {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_face_free(self.ctx) }
    }
}

// ----------------------------------------------------------------------

/// Combined detector + recogniser pipeline.
///
/// Holds one detection context and one recognition context. Call [`run`]
/// to detect all faces in an image and return their embeddings in one shot.
///
/// Both contexts are freed independently when this struct is dropped.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispFacePipeline;
///
/// let mut pipeline = CrispFacePipeline::new(
///     "/path/to/scrfd.gguf",
///     "/path/to/sface.gguf",
///     0,
/// ).unwrap();
///
/// let faces = pipeline.run("/path/to/photo.jpg", 0.5);
/// for (det, emb) in &faces {
///     println!("face at ({}, {}) conf={:.2} emb_dim={}", det.x, det.y, det.confidence, emb.len());
/// }
/// ```
pub struct CrispFacePipeline {
    det_ctx: *mut crispembed_sys::CrispembedFaceContext,
    rec_ctx: *mut crispembed_sys::CrispembedFaceContext,
}

// Safety: same guarantee as CrispEmbed.
unsafe impl Send for CrispFacePipeline {}

impl CrispFacePipeline {
    /// Load a detection model and a recognition model.
    ///
    /// - `det_path`  — path to the face detector model file.
    /// - `rec_path`  — path to the face recogniser model file.
    /// - `n_threads` — CPU thread count; pass `0` for automatic.
    pub fn new(det_path: &str, rec_path: &str, n_threads: i32) -> Result<Self, String> {
        let det_cpath = CString::new(det_path).map_err(|e| format!("invalid det_path: {e}"))?;
        let rec_cpath = CString::new(rec_path).map_err(|e| format!("invalid rec_path: {e}"))?;

        let det_ctx =
            unsafe { crispembed_sys::crispembed_face_init(det_cpath.as_ptr(), n_threads) };
        if det_ctx.is_null() {
            return Err(format!(
                "crispembed_face_init failed for detector '{det_path}'"
            ));
        }

        let rec_ctx =
            unsafe { crispembed_sys::crispembed_face_init(rec_cpath.as_ptr(), n_threads) };
        if rec_ctx.is_null() {
            // Free the already-allocated detector context before returning.
            unsafe { crispembed_sys::crispembed_face_free(det_ctx) };
            return Err(format!(
                "crispembed_face_init failed for recogniser '{rec_path}'"
            ));
        }

        Ok(Self { det_ctx, rec_ctx })
    }

    /// Embedding dimension of the recogniser model.
    pub fn dim(&self) -> usize {
        unsafe { crispembed_sys::crispembed_face_dim(self.rec_ctx) }.max(0) as usize
    }

    /// Model type strings `(detector_type, recogniser_type)`.
    pub fn model_type(&self) -> (String, String) {
        let read = |ptr: *const std::ffi::c_char| {
            if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        (
            read(unsafe { crispembed_sys::crispembed_face_type(self.det_ctx) }),
            read(unsafe { crispembed_sys::crispembed_face_type(self.rec_ctx) }),
        )
    }

    /// Detect all faces in `image_path` and encode each one.
    ///
    /// - `conf_threshold` — minimum detection confidence in `[0, 1]`.
    ///
    /// Returns a `Vec` of `(detection, embedding)` pairs — one per detected
    /// face — sorted in the same order as the detector output.
    /// Returns an empty vector on failure or when no faces are found.
    pub fn run(
        &mut self,
        image_path: &str,
        conf_threshold: f32,
    ) -> Vec<(CrispembedFaceDetection, Vec<f32>)> {
        self.run_with_size(image_path, conf_threshold, 0)
    }

    /// Like [`run`] but with a configurable detection input resolution.
    /// `det_size = 0` uses the default (640).
    pub fn run_with_size(
        &mut self,
        image_path: &str,
        conf_threshold: f32,
        det_size: i32,
    ) -> Vec<(CrispembedFaceDetection, Vec<f32>)> {
        let path = match CString::new(image_path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut n_faces: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_face_pipeline(
                self.det_ctx,
                self.rec_ctx,
                path.as_ptr(),
                conf_threshold,
                det_size,
                &mut n_faces,
            )
        };
        if ptr.is_null() || n_faces <= 0 {
            return vec![];
        }
        let results = unsafe { std::slice::from_raw_parts(ptr, n_faces as usize) };
        results
            .iter()
            .map(|r| {
                let det = CrispembedFaceDetection {
                    x: r.det.x,
                    y: r.det.y,
                    w: r.det.w,
                    h: r.det.h,
                    confidence: r.det.confidence,
                    landmarks: r.det.landmarks,
                };
                let emb = if r.embedding.is_null() || r.embedding_dim <= 0 {
                    vec![]
                } else {
                    unsafe { std::slice::from_raw_parts(r.embedding, r.embedding_dim as usize) }
                        .to_vec()
                };
                (det, emb)
            })
            .collect()
    }
}

impl Drop for CrispFacePipeline {
    fn drop(&mut self) {
        unsafe {
            crispembed_sys::crispembed_face_free(self.det_ctx);
            crispembed_sys::crispembed_face_free(self.rec_ctx);
        }
    }
}

// ======================================================================
// Math OCR (pix2tex) — image → LaTeX via ViT encoder + transformer decoder.
// ======================================================================

/// A loaded pix2tex math OCR model (encoder-decoder).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `OcrModel` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::OcrModel;
///
/// let mut ocr = OcrModel::new("/path/to/model.gguf", 0).unwrap();
///
/// // pixels: (height, width, 3) row-major uint8 RGB
/// let pixels: Vec<u8> = vec![255u8; 64 * 64 * 3];
/// if let Some(latex) = ocr.recognize(&pixels, 64, 64) {
///     println!("LaTeX: {latex}");
/// }
/// ```
pub struct OcrModel {
    ctx: *mut crispembed_sys::OcrModelContext,
}

// Safety: the underlying C library serialises all mutable access through
// the opaque context pointer; we hold the only reference.
unsafe impl Send for OcrModel {}

impl OcrModel {
    /// Load a math OCR GGUF model file (auto-detects architecture).
    ///
    /// - `model_path` — path to the `.gguf` file.
    /// - `n_threads`  — CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_ocr_model_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            // A restricted licence that was not accepted is the actionable
            // cause; report it instead of the generic failure.
            if let Some(refusal) = last_license_refusal() {
                return Err(refusal);
            }
            return Err(format!(
                "crispembed_ocr_model_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Engine-specific diagnostic of the most recent failed call, if the
    /// engine records one (currently the Qwen3.5 OCR family).
    pub fn last_error(&self) -> Option<String> {
        let ptr = unsafe { crispembed_sys::crispembed_ocr_model_last_error(self.ctx) };
        if ptr.is_null() {
            return None;
        }
        let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        (!text.is_empty()).then_some(text)
    }

    /// Recognize math in a raw grayscale or RGB(A) pixel buffer.
    ///
    /// - `pixel_bytes` — `(height, width, channels)` row-major uint8;
    ///   `channels` must be 3 (RGB) or 4 (RGBA, alpha is dropped by the C lib).
    ///   For convenience, a single-channel (grayscale) buffer of length
    ///   `width * height` may be passed as `channels = 1` — but the C API
    ///   documents 3 or 4, so prefer converting to RGB first.
    /// - `width`, `height` — image dimensions in pixels.
    ///
    /// Returns `Some(latex_string)` on success, `None` on failure.
    pub fn recognize(&mut self, pixel_bytes: &[u8], width: i32, height: i32) -> Option<String> {
        if width <= 0 || height <= 0 {
            return None;
        }
        let area = (width as usize).checked_mul(height as usize)?;
        let channels = if pixel_bytes.len() == area {
            1
        } else if pixel_bytes.len() == area.checked_mul(3)? {
            3
        } else if pixel_bytes.len() == area.checked_mul(4)? {
            4
        } else {
            return None;
        };

        let mut out_len: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_ocr_model_recognize(
                self.ctx,
                pixel_bytes.as_ptr(),
                width,
                height,
                channels,
                &mut out_len,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }

    /// Recognize math from grayscale float pixels [0..1].
    ///
    /// - `pixels` — `(height, width)` row-major float32, values in [0, 1].
    /// - `width`, `height` — image dimensions.
    ///
    /// Returns `Some(latex_string)` on success, `None` on failure.
    pub fn recognize_gray(&mut self, pixels: &[f32], width: i32, height: i32) -> Option<String> {
        if width <= 0
            || height <= 0
            || pixels.len() != (width as usize).checked_mul(height as usize)?
        {
            return None;
        }
        let mut out_len: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_ocr_model_recognize_gray(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                &mut out_len,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }
    /// Generation cap for VLMs (including gated Qwen3.5 OCR).
    pub fn set_max_tokens(&mut self, max_tokens: i32) {
        unsafe { crispembed_sys::crispembed_ocr_model_set_max_tokens(self.ctx, max_tokens) }
    }
    pub fn get_max_tokens(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_ocr_model_get_max_tokens(self.ctx) }
    }
    pub fn set_prompt(&mut self, prompt: Option<&str>) -> Result<bool, String> {
        let text = prompt
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        Ok(unsafe {
            crispembed_sys::crispembed_ocr_model_set_prompt(
                self.ctx,
                text.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            ) != 0
        })
    }
    /// Set TeleOCR logit penalties. Returns false for unsupported engines or invalid values.
    pub fn set_generation_params(
        &mut self,
        repetition: f32,
        presence: f32,
        frequency: f32,
        ngram: i32,
    ) -> bool {
        unsafe {
            crispembed_sys::crispembed_ocr_model_set_generation_params(
                self.ctx, repetition, presence, frequency, ngram,
            ) != 0
        }
    }
    /// Read (repetition, presence, frequency, no-repeat-ngram), or None for other engines.
    pub fn generation_params(&self) -> Option<(f32, f32, f32, i32)> {
        let (mut repetition, mut presence, mut frequency, mut ngram) = (0.0, 0.0, 0.0, 0);
        let ok = unsafe {
            crispembed_sys::crispembed_ocr_model_get_generation_params(
                self.ctx,
                &mut repetition,
                &mut presence,
                &mut frequency,
                &mut ngram,
            )
        };
        (ok != 0).then_some((repetition, presence, frequency, ngram))
    }
    /// Selected-token probabilities, including EOS for Qwen3.5 OCR.
    pub fn confidences(&self) -> Vec<f32> {
        let mut n = 0;
        let p = unsafe { crispembed_sys::crispembed_ocr_model_confidences(self.ctx, &mut n) };
        if p.is_null() || n <= 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(p, n as usize).to_vec() }
        }
    }
    pub fn mean_confidence(&self) -> f32 {
        unsafe { crispembed_sys::crispembed_ocr_model_mean_confidence(self.ctx) }
    }
}

impl Drop for OcrModel {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_ocr_model_free(self.ctx) }
    }
}

/// Deprecated alias for [`OcrModel`]. The dispatcher now handles general
/// text/document OCR in addition to math, so it was renamed.
#[deprecated(note = "renamed to OcrModel")]
pub type MathOcr = OcrModel;

// ---------------------------------------------------------------------------
// General OCR Pipeline — text detection (DBNet) + recognition (TrOCR)
// ---------------------------------------------------------------------------

/// General OCR pipeline — detects text regions (DBNet) then recognizes each
/// crop (TrOCR). Wraps `crispembed_ocr_init` / `crispembed_ocr`.
///
/// Not `Sync`. Each thread should hold its own instance.
pub struct OcrPipeline {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for OcrPipeline {}

/// A single detected + recognized text region.
pub struct OcrResult {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
    pub orientation_corrected: bool,
}

/// Alias used by the model-free detector (`cc_detect`) and the result
/// renderers (`ocr_render`): same box+text+confidence shape as [`OcrResult`].
pub type OcrRegion = OcrResult;

impl OcrPipeline {
    /// Load an OCR pipeline from detection + recognition GGUF models.
    pub fn new(det_model: &str, rec_model: &str, n_threads: i32) -> Result<Self, String> {
        let det = CString::new(det_model).map_err(|e| format!("invalid det path: {e}"))?;
        let rec = CString::new(rec_model).map_err(|e| format!("invalid rec path: {e}"))?;
        let ctx =
            unsafe { crispembed_sys::crispembed_ocr_init(det.as_ptr(), rec.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_ocr_init failed"));
        }
        Ok(Self { ctx })
    }

    /// Detect and recognize text in an image file.
    pub fn run(&mut self, image_path: &str) -> Vec<OcrResult> {
        let path = match CString::new(image_path) {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };
        let mut n: i32 = 0;
        let ptr = unsafe { crispembed_sys::crispembed_ocr(self.ctx, path.as_ptr(), &mut n) };
        if ptr.is_null() || n <= 0 {
            return Vec::new();
        }
        let mut results = Vec::with_capacity(n as usize);
        for i in 0..n as isize {
            let r = unsafe { &*ptr.offset(i) };
            let text = if r.text.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(r.text) }
                    .to_string_lossy()
                    .into_owned()
            };
            results.push(OcrResult {
                text,
                x: r.x,
                y: r.y,
                w: r.w,
                h: r.h,
                confidence: r.confidence,
                orientation_corrected: r.orientation_corrected != 0,
            });
        }
        results
    }
}

impl Drop for OcrPipeline {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_ocr_free(self.ctx) }
    }
}

// ======================================================================
// Standalone ViT image embedding (SigLIP, CLIP)
// ======================================================================

/// A loaded standalone ViT model for image embedding (SigLIP, CLIP).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispVit` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispVit;
///
/// let mut vit = CrispVit::new("/path/to/siglip.gguf", 0).unwrap();
/// println!("dim = {}", vit.dim());
/// let embedding = vit.encode_file("/path/to/image.jpg");
/// println!("embedding length = {}", embedding.len());
/// ```
pub struct CrispVit {
    ctx: *mut crispembed_sys::VitContext,
}

// Safety: the underlying C library serialises all mutable access through
// the opaque context pointer; we hold the only reference.
unsafe impl Send for CrispVit {}

impl CrispVit {
    /// Load a SigLIP/CLIP GGUF model file.
    ///
    /// - `model_path` — path to the `.gguf` file.
    /// - `n_threads`  — CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_vit_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_vit_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Embedding dimension produced by the ViT model.
    pub fn dim(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_vit_dim(self.ctx) }
    }

    /// Encode an image file to a dense embedding via the ViT model.
    ///
    /// Returns an L2-normalized embedding vector. Returns an empty vector
    /// on failure (bad path, unsupported image format, etc.).
    pub fn encode_file(&mut self, image_path: &str) -> Vec<f32> {
        let cpath = match CString::new(image_path) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_vit_encode_file(self.ctx, cpath.as_ptr(), &mut out_dim)
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }
}

impl Drop for CrispVit {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_vit_free(self.ctx) }
    }
}

// ── Layout Detection (RT-DETRv2) ──

/// A detected layout region.
pub struct DetectedRegion {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub label: i32,
    pub label_name: String,
}

/// RT-DETRv2 document layout detection (17 region classes).
pub struct CrispLayout {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispLayout {}

impl CrispLayout {
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let c_path = std::ffi::CString::new(model_path).map_err(|e| e.to_string())?;
        let ctx = unsafe { crispembed_sys::crispembed_layout_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("Failed to load layout model: {}", model_path));
        }
        Ok(Self { ctx })
    }

    pub fn detect(&self, image_path: &str, threshold: f32) -> Vec<DetectedRegion> {
        let c_path = std::ffi::CString::new(image_path).unwrap();
        let mut n: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_layout_detect(self.ctx, c_path.as_ptr(), threshold, &mut n)
        };
        let mut results = Vec::new();
        if !ptr.is_null() && n > 0 {
            for i in 0..n as usize {
                let r = unsafe { &*ptr.add(i) };
                let name = if r.label_name.is_null() {
                    String::new()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(r.label_name) }
                        .to_str()
                        .unwrap_or("")
                        .to_string()
                };
                results.push(DetectedRegion {
                    x1: r.x1,
                    y1: r.y1,
                    x2: r.x2,
                    y2: r.y2,
                    score: r.score,
                    label: r.label,
                    label_name: name,
                });
            }
        }
        results
    }
}

impl Drop for CrispLayout {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_layout_free(self.ctx) }
        }
    }
}

// ── Named Entity Recognition (GLiNER) ──

/// A single extracted named entity.
pub struct NerEntity {
    pub text: String,
    pub label: String,
    pub start: i32,
    pub end: i32,
    pub score: f32,
}

/// GLiNER zero-shot named entity recognition.
///
/// Not `Sync` -- do not share between threads. Each thread should hold its
/// own `CrispNER` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispNER;
///
/// let mut ner = CrispNER::new("/path/to/gliner.gguf", 0).unwrap();
/// let entities = ner.extract(
///     "John works at Google in New York.",
///     &["person", "organization", "location"],
///     0.5,
/// );
/// for e in &entities {
///     println!("{} ({}) [{}, {}) score={:.3}", e.text, e.label, e.start, e.end, e.score);
/// }
/// ```
pub struct CrispNER {
    ctx: *mut crispembed_sys::NerContext,
}

unsafe impl Send for CrispNER {}

impl CrispNER {
    /// Load a NER GGUF model file (auto-detects architecture).
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_ner_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_ner_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Extract named entities from `text` using zero-shot `labels`.
    ///
    /// - `labels`    -- entity types to detect (e.g. `["person", "organization"]`).
    /// - `threshold` -- confidence threshold in `[0, 1]` (recommended 0.5).
    ///
    /// Returns a `Vec<NerEntity>` sorted by position in the input text.
    /// Returns an empty vector on failure.
    pub fn extract(&mut self, text: &str, labels: &[&str], threshold: f32) -> Vec<NerEntity> {
        let ctext = match CString::new(text) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let clabels: Vec<CString> = labels
            .iter()
            .filter_map(|l| CString::new(*l).ok())
            .collect();
        if clabels.len() != labels.len() {
            return vec![];
        }
        let label_ptrs: Vec<*const c_char> = clabels.iter().map(|s| s.as_ptr()).collect();

        let mut out_entities: *mut crispembed_sys::NerEntity = std::ptr::null_mut();
        let n = unsafe {
            crispembed_sys::crispembed_ner_extract(
                self.ctx,
                ctext.as_ptr(),
                label_ptrs.as_ptr(),
                label_ptrs.len() as i32,
                threshold,
                &mut out_entities,
            )
        };
        if n <= 0 || out_entities.is_null() {
            return vec![];
        }
        let raw = unsafe { std::slice::from_raw_parts(out_entities, n as usize) };
        raw.iter()
            .map(|e| {
                let text = if e.text.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(e.text) }
                        .to_string_lossy()
                        .into_owned()
                };
                let label = if e.label.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(e.label) }
                        .to_string_lossy()
                        .into_owned()
                };
                NerEntity {
                    text,
                    label,
                    start: e.start_char,
                    end: e.end_char,
                    score: e.score,
                }
            })
            .collect()
    }
}

impl Drop for CrispNER {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_ner_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// Scan Cleanup
// ---------------------------------------------------------------------------

fn scan_cleanup_input_count(
    pixels: &[u8],
    width: i32,
    height: i32,
    channels: i32,
) -> Result<usize, String> {
    if width <= 0 || height <= 0 || !matches!(channels, 1 | 3 | 4) {
        return Err("scan cleanup requires positive dimensions and 1, 3 or 4 channels".into());
    }
    let area = width
        .checked_mul(height)
        .ok_or_else(|| "scan cleanup dimensions exceed the native image size limit".to_string())?;
    // Native conversion indexes the input and allocates RGB output with signed ints.
    area.checked_mul(3)
        .ok_or_else(|| "scan cleanup dimensions exceed the native RGB size limit".to_string())?;
    let count = area
        .checked_mul(channels)
        .ok_or_else(|| "scan cleanup input exceeds the native image size limit".to_string())?
        as usize;
    if pixels.len() < count {
        return Err(format!(
            "scan cleanup needs at least {count} bytes, got {}",
            pixels.len()
        ));
    }
    Ok(count)
}

/// Document scan preprocessing (deskew, crop, whiten, denoise).
///
/// Tier 1 (classical): no model needed — pass `None` for model_path.
/// Tier 2 (learned): pass a NAFNet GGUF model path for CNN denoising.
///
/// ```no_run
/// use crispembed::CrispScanCleanup;
///
/// let (width, height) = (640, 480);
/// let pixels = vec![255u8; (width * height * 3) as usize]; // RGB, row-major
/// let cleanup = CrispScanCleanup::new(None, 4).unwrap();
/// let (cleaned, out_w, out_h) = cleanup.process(&pixels, width, height, 3).unwrap();
/// assert_eq!(cleaned.len(), (out_w * out_h * 3) as usize);
/// ```
pub struct CrispScanCleanup {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispScanCleanup {}

impl CrispScanCleanup {
    /// Create a scan cleanup context.
    /// model_path: None for tier-1 only, Some("nafnet.gguf") for tier 2.
    pub fn new(model_path: Option<&str>, n_threads: i32) -> Result<Self, String> {
        let c_path = model_path
            .map(std::ffi::CString::new)
            .transpose()
            .map_err(|error| format!("invalid scan cleanup model path: {error}"))?;
        let ptr = c_path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
        let ctx = unsafe { crispembed_sys::crispembed_scan_cleanup_init(ptr, n_threads) };
        if ctx.is_null() {
            return Err("Failed to init scan cleanup".into());
        }
        Ok(Self { ctx })
    }

    /// Process tightly packed uint8 gray/RGB/RGBA pixels (channels 1/3/4).
    /// Extra input bytes are ignored. Invalid dimensions, native byte-count overflow
    /// or a short buffer return Err before calling native code.
    /// Returns cleaned RGB pixels and (width, height).
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        scan_cleanup_input_count(pixels, width, height, channels)?;
        let params = unsafe { crispembed_sys::crispembed_scan_cleanup_defaults() };
        self.process_with_params(pixels, width, height, channels, params)
    }

    /// Process with custom parameters.
    pub fn process_with_params(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
        params: crispembed_sys::ScanCleanupParams,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        scan_cleanup_input_count(pixels, width, height, channels)?;
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;

        let rc = unsafe {
            crispembed_sys::crispembed_scan_cleanup_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                channels,
                params,
                &mut out_ptr,
                &mut ow,
                &mut oh,
            )
        };

        struct OwnedCleanupImage(*mut u8);
        impl Drop for OwnedCleanupImage {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { crispembed_sys::crispembed_scan_cleanup_free_image(self.0) };
                }
            }
        }
        let _owned = OwnedCleanupImage(out_ptr);
        if rc != 0 || out_ptr.is_null() {
            return Err("Scan cleanup failed".into());
        }

        let len = ow
            .checked_mul(oh)
            .and_then(|area| area.checked_mul(3))
            .filter(|count| ow > 0 && oh > 0 && *count > 0)
            .ok_or_else(|| "scan cleanup returned invalid output dimensions".to_string())?
            as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };

        Ok((result, ow, oh))
    }

    /// Detect a two-up (double-page) book spread. Returns the gutter column to
    /// split at, or `None` for a single page or invalid input. Input follows
    /// [`Self::process`], including channel and minimum-buffer requirements.
    pub fn detect_page_split(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
    ) -> Option<i32> {
        scan_cleanup_input_count(pixels, width, height, channels).ok()?;
        let sx = unsafe {
            crispembed_sys::crispembed_scan_cleanup_detect_page_split(
                pixels.as_ptr(),
                width,
                height,
                channels,
            )
        };
        if sx < 0 {
            None
        } else {
            Some(sx)
        }
    }

    /// Detect the printed content bounding box (trims blank margins). Returns
    /// `(x0, y0, x1, y1)` with x1/y1 exclusive, or `None` for a blank page or
    /// invalid input. Input follows [`Self::process`].
    pub fn content_bbox(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
    ) -> Option<(i32, i32, i32, i32)> {
        scan_cleanup_input_count(pixels, width, height, channels).ok()?;
        let (mut x0, mut y0, mut x1, mut y1) = (0i32, 0i32, 0i32, 0i32);
        let rc = unsafe {
            crispembed_sys::crispembed_scan_cleanup_content_bbox(
                pixels.as_ptr(),
                width,
                height,
                channels,
                &mut x0,
                &mut y0,
                &mut x1,
                &mut y1,
            )
        };
        if rc != 0 {
            None
        } else {
            Some((x0, y0, x1, y1))
        }
    }
}

impl Drop for CrispScanCleanup {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_scan_cleanup_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// Text Super-Resolution (NAFNet-SR)
// ---------------------------------------------------------------------------

/// NAFNet text super-resolution — upscales low-DPI document images.
///
/// ```no_run
/// use crispembed::CrispTextSr;
///
/// let rgb_bytes = vec![255u8; 320 * 80 * 3];
/// let sr = CrispTextSr::new("nafnet-sr.gguf", 4).unwrap();
/// println!("upscale factor: {}", sr.upscale_factor());
/// let (pixels, out_w, out_h) = sr.process(&rgb_bytes, 320, 80, 0, 0).unwrap();
/// ```
pub struct CrispTextSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispTextSr {}

impl CrispTextSr {
    /// Load a NAFNet-SR GGUF model.
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_text_sr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_text_sr_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Return the upscale factor reported by the model (e.g. 2 or 4).
    pub fn upscale_factor(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_text_sr_upscale_factor(self.ctx) }
    }

    /// Upscale an RGB image.
    ///
    /// - `pixels`       -- RGB uint8 bytes (h * w * 3).
    /// - `width`/`height` -- input image dimensions.
    /// - `tile_size`    -- tile size for tiled inference (0 = full image).
    /// - `tile_overlap` -- overlap between tiles in pixels.
    ///
    /// Returns `(output_rgb_bytes, out_width, out_height)`.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_size: i32,
        tile_overlap: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;

        let rc = unsafe {
            crispembed_sys::crispembed_text_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_size,
                tile_overlap,
                &mut out_ptr,
                &mut ow,
                &mut oh,
            )
        };

        if rc != 0 || out_ptr.is_null() {
            return Err("Text SR processing failed".into());
        }

        let len = (ow * oh * 3) as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };
        unsafe { crispembed_sys::crispembed_text_sr_free_image(out_ptr) };

        Ok((result, ow, oh))
    }
}

impl Drop for CrispTextSr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_text_sr_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// TBSRN text-line super-resolution (Telescope)
// ---------------------------------------------------------------------------

/// TBSRN text-line super-resolution (PaddleOCR Telescope, 1.1M params).
///
/// Designed for text-line crops rather than whole images.
///
/// ```no_run
/// use crispembed::CrispTbsrnSr;
///
/// let rgb_bytes = vec![255u8; 320 * 32 * 3];
/// let sr = CrispTbsrnSr::new("tbsrn-telescope.gguf", 4).unwrap();
/// let (pixels, out_w, out_h) = sr.process(&rgb_bytes, 320, 32).unwrap();
/// ```
pub struct CrispTbsrnSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispTbsrnSr {}

impl CrispTbsrnSr {
    /// Load a TBSRN GGUF model.
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_tbsrn_sr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!(
                "crispembed_tbsrn_sr_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Upscale a text-line crop (RGB, 32-pixel height typical).
    ///
    /// - `pixels`       -- RGB uint8 bytes (h * w * 3).
    /// - `width`/`height` -- input image dimensions.
    ///
    /// Returns `(output_rgb_bytes, out_width, out_height)`.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;

        let rc = unsafe {
            crispembed_sys::crispembed_tbsrn_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                &mut out_ptr,
                &mut ow,
                &mut oh,
            )
        };

        if rc != 0 || out_ptr.is_null() {
            return Err("TBSRN SR processing failed".into());
        }

        let len = (ow * oh * 3) as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };
        unsafe { crispembed_sys::crispembed_tbsrn_sr_free_image(out_ptr) };

        Ok((result, ow, oh))
    }
}

impl Drop for CrispTbsrnSr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_tbsrn_sr_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// PAN super-resolution (Pixel Attention Network)
// ---------------------------------------------------------------------------

/// PAN whole-image super-resolution (Pixel Attention Network, 272K params).
///
/// ```no_run
/// use crispembed::CrispPanSr;
///
/// let rgb_bytes = vec![255u8; 320 * 240 * 3];
/// let sr = CrispPanSr::new("pan-x4.gguf", 4).unwrap();
/// println!("scale: {}", sr.scale());
/// let (pixels, out_w, out_h) = sr.process(&rgb_bytes, 320, 240, 0, 0).unwrap();
/// ```
pub struct CrispPanSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispPanSr {}

impl CrispPanSr {
    /// Load a PAN GGUF model.
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_pan_sr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_pan_sr_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Return the scale factor reported by the model (e.g. 2 or 4).
    pub fn scale(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_pan_sr_scale(self.ctx) }
    }

    /// Upscale an RGB image.
    ///
    /// - `pixels`       -- RGB uint8 bytes (h * w * 3).
    /// - `width`/`height` -- input image dimensions.
    /// - `tile_size`    -- tile size for tiled inference (0 = full image).
    /// - `tile_overlap` -- overlap between tiles in pixels.
    ///
    /// Returns `(output_rgb_bytes, out_width, out_height)`.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_size: i32,
        tile_overlap: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;

        let rc = unsafe {
            crispembed_sys::crispembed_pan_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_size,
                tile_overlap,
                &mut out_ptr,
                &mut ow,
                &mut oh,
            )
        };

        if rc != 0 || out_ptr.is_null() {
            return Err("PAN SR processing failed".into());
        }

        let len = (ow * oh * 3) as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };
        unsafe { crispembed_sys::crispembed_pan_sr_free_image(out_ptr) };

        Ok((result, ow, oh))
    }
}

impl Drop for CrispPanSr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_pan_sr_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// SAM 2.1 image segmentation (Meta, Apache-2.0; image mode)
// ---------------------------------------------------------------------------

/// SAM 2.1 segmentation with point and box prompts.
///
/// ```no_run
/// let rgb_bytes = vec![255u8; 1749 * 1155 * 3];
/// let sam = crispembed::CrispSam2::new("sam2.1-hiera-tiny-f32.gguf", 4).unwrap();
/// // One mask for an object point and a box, in image pixels.
/// let (masks, scores) = sam.segment(&rgb_bytes, 1749, 1155, &[(888.0, 884.0, 1)], Some([453.0, 288.0, 1305.0, 1132.0]), false).unwrap();
/// ```
pub struct CrispSam2 {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispSam2 {}

impl CrispSam2 {
    /// Load a SAM 2.1 GGUF model (`n_threads` 0: automatic).
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_sam2_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_sam2_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Side of the network input (1024).
    pub fn image_size(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_sam2_image_size(self.ctx) }
    }

    /// Side of the low-resolution mask logits (256).
    pub fn mask_size(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_sam2_mask_size(self.ctx) }
    }

    /// Masks for `(x, y, label)` points (label 1 object, 0 background) and/or a box, in image pixels.
    /// Returns `count` masks of `width * height` bytes (0/255) one after another, and their scores:
    /// one mask, or SAM's three alternatives with `multimask`.
    pub fn segment(
        &self,
        rgb: &[u8],
        width: i32,
        height: i32,
        points: &[(f32, f32, i32)],
        box_xyxy: Option<[f32; 4]>,
        multimask: bool,
    ) -> Result<(Vec<u8>, Vec<f32>), String> {
        if rgb.len() != (width * height * 3) as usize {
            return Err("rgb must hold width * height * 3 bytes".into());
        }
        let xy: Vec<f32> = points.iter().flat_map(|p| [p.0, p.1]).collect();
        let labels: Vec<i32> = points.iter().map(|p| p.2).collect();
        let mut out: *mut u8 = std::ptr::null_mut();
        let mut scores = [0f32; 3];
        let mut count: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_sam2_process(
                self.ctx,
                rgb.as_ptr(),
                width,
                height,
                if xy.is_empty() {
                    std::ptr::null()
                } else {
                    xy.as_ptr()
                },
                if labels.is_empty() {
                    std::ptr::null()
                } else {
                    labels.as_ptr()
                },
                labels.len() as i32,
                box_xyxy.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
                multimask as i32,
                &mut out,
                scores.as_mut_ptr(),
                &mut count,
            )
        };
        if rc != 0 || out.is_null() {
            return Err("SAM 2 segmentation failed".into());
        }
        let len = count as usize * (width * height) as usize;
        let masks = unsafe { std::slice::from_raw_parts(out, len).to_vec() };
        unsafe { crispembed_sys::crispembed_sam2_free_masks(out) };
        Ok((masks, scores[..count as usize].to_vec()))
    }

    /// Encodes an image already resized to `image_size` square, planar RGB, ImageNet-normalised.
    pub fn set_image_f32(&mut self, chw: &[f32]) -> Result<(), String> {
        let side = self.image_size() as usize;
        if chw.len() != 3 * side * side {
            return Err(format!("expected 3 x {side} x {side} floats"));
        }
        match unsafe { crispembed_sys::crispembed_sam2_set_image_f32(self.ctx, chw.as_ptr()) } {
            0 => Ok(()),
            rc => Err(format!("SAM 2 image encoding failed ({rc})")),
        }
    }

    /// Encodes an 8-bit RGB image (resized and normalised inside).
    pub fn set_image(&mut self, rgb: &[u8], width: i32, height: i32) -> Result<(), String> {
        if rgb.len() != (width * height * 3) as usize {
            return Err("rgb must hold width * height * 3 bytes".into());
        }
        match unsafe {
            crispembed_sys::crispembed_sam2_set_image(self.ctx, rgb.as_ptr(), width, height)
        } {
            0 => Ok(()),
            rc => Err(format!("SAM 2 image encoding failed ({rc})")),
        }
    }

    /// Raw decoder output for the current image: points in the network frame (box corners first,
    /// labels 2 and 3). Returns 4 logit maps of `mask_size` squared (token 0 single mask) and 4 scores.
    pub fn predict(
        &mut self,
        points_xy: &[[f32; 2]],
        labels: &[i32],
    ) -> Result<(Vec<f32>, [f32; 4]), String> {
        if points_xy.is_empty() || points_xy.len() != labels.len() {
            return Err("one label per point".into());
        }
        let side = self.mask_size() as usize;
        let mut logits = vec![0f32; 4 * side * side];
        let mut scores = [0f32; 4];
        let rc = unsafe {
            crispembed_sys::crispembed_sam2_predict(
                self.ctx,
                points_xy.as_ptr() as *const f32,
                labels.as_ptr(),
                labels.len() as i32,
                logits.as_mut_ptr(),
                scores.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("SAM 2 prediction failed ({rc})"));
        }
        Ok((logits, scores))
    }
}

impl Drop for CrispSam2 {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_sam2_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// HAT super-resolution (Hybrid Attention Transformer, CVPR 2023)
// ---------------------------------------------------------------------------

/// HAT whole-image super-resolution (Hybrid Attention Transformer, 21M params, CVPR 2023 SOTA).
///
/// ```no_run
/// use crispembed::CrispHatSr;
///
/// let rgb_bytes = vec![255u8; 320 * 240 * 3];
/// let sr = CrispHatSr::new("hat-sr-x4-f16.gguf", 4).unwrap();
/// println!("scale: {}", sr.scale());
/// let (pixels, out_w, out_h) = sr.process(&rgb_bytes, 320, 240, 64, 8).unwrap();
/// ```
pub struct CrispHatSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispHatSr {}

impl CrispHatSr {
    /// Load a HAT GGUF model.
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_hat_sr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_hat_sr_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Return the scale factor reported by the model (e.g. 2 or 4).
    pub fn scale(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_hat_sr_scale(self.ctx) }
    }

    /// Upscale an RGB image.
    ///
    /// - `pixels`       -- RGB uint8 bytes (h * w * 3).
    /// - `width`/`height` -- input image dimensions.
    /// - `tile_size`    -- tile size for tiled inference (0 = full image).
    /// - `tile_overlap` -- overlap between tiles in pixels.
    ///
    /// Returns `(output_rgb_bytes, out_width, out_height)`.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_size: i32,
        tile_overlap: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;

        let rc = unsafe {
            crispembed_sys::crispembed_hat_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_size,
                tile_overlap,
                &mut out_ptr,
                &mut ow,
                &mut oh,
            )
        };

        if rc != 0 || out_ptr.is_null() {
            return Err("HAT SR processing failed".into());
        }

        let len = (ow * oh * 3) as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };
        unsafe { crispembed_sys::crispembed_hat_sr_free_image(out_ptr) };

        Ok((result, ow, oh))
    }
}

impl Drop for CrispHatSr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_hat_sr_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// DAT super-resolution (Dual Aggregation Transformer, ICCV 2023)
// ---------------------------------------------------------------------------

/// DAT whole-image super-resolution (830K params, dual spatial+channel attention).
pub struct CrispDatSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispDatSr {}

impl CrispDatSr {
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_dat_sr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!("crispembed_dat_sr_init failed for '{model_path}'"));
        }
        Ok(Self { ctx })
    }

    /// Upscale a packed RGB slice; extra bytes after width*height*3 are ignored.
    /// Invalid dimensions or short input return an error before native processing.
    /// Tile values are forwarded unchanged, and output dimensions come from native.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_w: i32,
        tile_h: i32,
    ) -> Result<(Vec<u8>, i32, i32), String> {
        let count = vision_image_len(width, height, 3, false)
            .ok_or_else(|| "DAT SR input dimensions exceed the native RGB range".to_string())?;
        if pixels.len() < count {
            return Err(format!(
                "DAT SR needs at least {count} RGB bytes, got {}",
                pixels.len()
            ));
        }
        struct OwnedDatImage(*mut u8);
        impl Drop for OwnedDatImage {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { crispembed_sys::crispembed_dat_sr_free_image(self.0) };
                }
            }
        }
        let mut output = OwnedDatImage(std::ptr::null_mut());
        let mut ow: i32 = 0;
        let mut oh: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_dat_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_w,
                tile_h,
                &mut output.0,
                &mut ow,
                &mut oh,
            )
        };
        if rc != 0 || output.0.is_null() {
            return Err("DAT SR processing failed".into());
        }
        let len = vision_image_len(ow, oh, 3, false)
            .ok_or_else(|| "DAT SR returned invalid output dimensions".to_string())?;
        let result = unsafe { std::slice::from_raw_parts(output.0, len).to_vec() };
        Ok((result, ow, oh))
    }
}

impl Drop for CrispDatSr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_dat_sr_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// Restormer image restoration (CVPR 2022)
// ---------------------------------------------------------------------------

/// Restormer whole-image restoration (denoising, deblurring, deraining).
///
/// ```no_run
/// use crispembed::CrispRestormer;
///
/// let rgb_bytes = vec![255u8; 640 * 480 * 3];
/// let r = CrispRestormer::new("restormer-denoise.gguf", 4).unwrap();
/// let pixels = r.process(&rgb_bytes, 640, 480, 0, 0).unwrap();
/// ```
pub struct CrispRestormer {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispRestormer {}

impl CrispRestormer {
    /// Load a Restormer GGUF model.
    ///
    /// - `model_path` -- path to the `.gguf` file.
    /// - `n_threads`  -- CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_restormer_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!(
                "crispembed_restormer_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Restore an RGB image (denoising / deblurring / deraining).
    ///
    /// - `pixels`       -- RGB uint8 bytes (h * w * 3).
    /// - `width`/`height` -- input image dimensions.
    /// - `tile_size`    -- tile size for tiled inference (0 = full image).
    /// - `tile_overlap` -- overlap between tiles in pixels.
    ///
    /// Returns output RGB bytes of the same dimensions as the input.
    pub fn process(
        &self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_size: i32,
        tile_overlap: i32,
    ) -> Result<Vec<u8>, String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();

        let rc = unsafe {
            crispembed_sys::crispembed_restormer_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_size,
                tile_overlap,
                &mut out_ptr,
            )
        };

        if rc != 0 || out_ptr.is_null() {
            return Err("Restormer processing failed".into());
        }

        let len = (width * height * 3) as usize;
        let result = unsafe { std::slice::from_raw_parts(out_ptr, len).to_vec() };
        unsafe { crispembed_sys::crispembed_restormer_free_image(out_ptr) };

        Ok(result)
    }
}

impl Drop for CrispRestormer {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_restormer_free(self.ctx) }
    }
}

// ---------------------------------------------------------------------------
// OCR Pipeline (orchestrator)
// ---------------------------------------------------------------------------

/// One recognized text region from the OCR pipeline.
pub struct OcrPipelineRegion {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
    /// Recognition confidence (mean per-char softmax); 0 if unavailable.
    pub rec_confidence: f32,
    /// Legacy sequence confidence. Depending on the engine these are character
    /// or token scores; they are not guaranteed to align with Unicode characters.
    /// Use the review snapshot for units and availability before highlighting.
    pub char_conf: Vec<f32>,
}

/// Result of a full OCR pipeline run.
pub struct OcrPipelineResult {
    pub regions: Vec<OcrPipelineRegion>,
    /// Regions joined in reading order.
    pub full_text: String,
    pub mean_confidence: f32,
    pub reading_order: Vec<i32>,
    pub markdown: String,
}

/// Per-stage cleanup recipe: every field of `crispembed_scan_cleanup_params`
/// plus the stage's cleanup/NAFNet toggles. Defaults equal
/// `crispembed_scan_cleanup_defaults()`.
#[derive(Clone, Debug, PartialEq)]
pub struct OcrCleanupSpec {
    pub enabled: bool,
    pub deskew: bool,
    pub crop_borders: bool,
    pub whiten_background: bool,
    pub binarize: bool,
    pub binarize_method: i32, // 0=Otsu 1=Sauvola
    pub sauvola_k: f32,
    pub sauvola_window: i32,
    pub morph_kernel: i32,
    pub border_threshold: f32,
    pub deskew_max_angle: f32,
    /// Native `deskew_consensus` mode (0/1/2). Existing `bool` values convert
    /// with `.into()`: `true` is [`DeskewConsensus::Consensus`].
    pub deskew_consensus: DeskewConsensus,
    pub despeckle: bool,       // remove isolated dark specks/dust
    pub despeckle_thresh: f32,  // speck vs local-median darkness gap 0..1
    pub blackfilter: bool,      // clear large solid dark regions
    pub blackfilter_thresh: f32, // dark-pixel threshold 0..1
    pub denoise: bool,          // NAFNet tier-2
}

impl Default for OcrCleanupSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            deskew: true,
            crop_borders: true,
            whiten_background: true,
            binarize: false,
            binarize_method: 0,
            sauvola_k: 0.2,
            sauvola_window: 25,
            morph_kernel: 51,
            border_threshold: 0.15,
            deskew_max_angle: 15.0,
            deskew_consensus: DeskewConsensus::Consensus,
            despeckle: true,
            despeckle_thresh: 0.25,
            blackfilter: true,
            blackfilter_thresh: 0.20,
            denoise: false,
        }
    }
}

impl OcrCleanupSpec {
    /// The native `crispembed_scan_cleanup_params` for this recipe.
    pub fn to_native(&self) -> crispembed_sys::ScanCleanupParams {
        use std::os::raw::c_int;
        crispembed_sys::ScanCleanupParams {
            deskew: self.deskew as c_int,
            crop_borders: self.crop_borders as c_int,
            whiten_background: self.whiten_background as c_int,
            binarize: self.binarize as c_int,
            binarize_method: self.binarize_method,
            sauvola_k: self.sauvola_k,
            sauvola_window: self.sauvola_window,
            morph_kernel: self.morph_kernel,
            border_threshold: self.border_threshold,
            deskew_max_angle: self.deskew_max_angle,
            despeckle: self.despeckle as c_int,
            despeckle_thresh: self.despeckle_thresh,
            blackfilter: self.blackfilter as c_int,
            blackfilter_thresh: self.blackfilter_thresh,
            deskew_consensus: self.deskew_consensus.as_native(),
        }
    }

    /// Sets the deskew consensus mode; accepts a [`DeskewConsensus`], a
    /// `bool` (`true` = consensus) or the native `i32` mode.
    pub fn with_deskew_consensus(mut self, mode: impl Into<DeskewConsensus>) -> Self {
        self.deskew_consensus = mode.into();
        self
    }
}

/// Deskew cross-check mode, the native `crispembed_scan_cleanup_params::deskew_consensus`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DeskewConsensus {
    /// 0: rotate on the primary skew detector alone.
    Off = 0,
    /// 1: rotate only when the two skew detectors agree (native default).
    #[default]
    Consensus = 1,
    /// 2: rectify ruled photos first, then fall back to consensus. Libraries
    /// older than this mode treat it as `Consensus`.
    RectifyRuled = 2,
}

impl DeskewConsensus {
    /// The native integer mode.
    pub fn as_native(self) -> std::os::raw::c_int {
        self as std::os::raw::c_int
    }
}

impl From<bool> for DeskewConsensus {
    fn from(on: bool) -> Self {
        if on { Self::Consensus } else { Self::Off }
    }
}

impl From<i32> for DeskewConsensus {
    /// Native mode: 0 = off, 2 = rectify ruled, any other value = consensus
    /// (the native code treats every non-zero value other than 2 as consensus).
    fn from(mode: i32) -> Self {
        match mode {
            0 => Self::Off,
            2 => Self::RectifyRuled,
            _ => Self::Consensus,
        }
    }
}

impl From<DeskewConsensus> for i32 {
    fn from(mode: DeskewConsensus) -> Self {
        mode.as_native()
    }
}

impl From<DeskewConsensus> for bool {
    /// Whether any cross-check runs (mode 1 or 2).
    fn from(mode: DeskewConsensus) -> Self {
        mode != DeskewConsensus::Off
    }
}

// Stage selectors for `OcrStageSpec::engine` (append-only; equal to the
// CRISPEMBED_OCR_ENGINE_* defines in crispembed.h). Several engines are
// experimental and need their own feature gate; restricted-licence engines
// additionally need [`accept_model_license`] (see each constant).
pub const OCR_ENGINE_DBNET_TROCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_DBNET_TROCR;
pub const OCR_ENGINE_SURYA: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_SURYA;
/// GOT-OCR2. Weights under `tongyi-qianwen-research` (non-commercial).
pub const OCR_ENGINE_GOT: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_GOT;
pub const OCR_ENGINE_GLM: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_GLM;
/// Qwen2-VL / Qwen2.5-VL / PaddleOCR-VL. Qwen2.5-VL-3B derivatives are under `qwen-research`.
pub const OCR_ENGINE_QWEN2VL: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_QWEN2VL;
pub const OCR_ENGINE_INTERNVL2: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_INTERNVL2;
pub const OCR_ENGINE_TESSERACT: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_TESSERACT;
pub const OCR_ENGINE_PARSEQ: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_PARSEQ;
pub const OCR_ENGINE_DEEPSEEK_OCR2: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_DEEPSEEK_OCR2;
pub const OCR_ENGINE_PIX2STRUCT: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_PIX2STRUCT;
pub const OCR_ENGINE_GRANITE_VISION: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_GRANITE_VISION;
pub const OCR_ENGINE_LIGHTONOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_LIGHTONOCR;
pub const OCR_ENGINE_QWEN3VL: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_QWEN3VL;
pub const OCR_ENGINE_UNLIMITED_OCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_UNLIMITED_OCR;
/// Metadata-dispatched GGUF (`crispembed_ocr_model_*`); PosFormer weights are
/// `cc-by-nc-sa-3.0`, Transcoda and Jina OCR v1 `cc-by-nc-4.0`.
pub const OCR_ENGINE_UNIFIED: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_UNIFIED;
pub const OCR_ENGINE_TESSERACT_FRAKTUR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_TESSERACT_FRAKTUR;
pub const OCR_ENGINE_PPOCRV6: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_PPOCRV6;
pub const OCR_ENGINE_EASYOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_EASYOCR;
pub const OCR_ENGINE_OLMOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_OLMOCR;
/// LFM2-VL. Weights under `lfm1.0` (revenue-capped commercial use).
pub const OCR_ENGINE_LFM2_VL: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_LFM2_VL;
/// Qwen3.5 OCR family (experimental; `CRISPEMBED_QWEN35_OCR=1`, explicit local GGUF).
pub const OCR_ENGINE_QWEN35_OCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_QWEN35_OCR;
/// OvisOCR2 (explicit gated format 2).
pub const OCR_ENGINE_OVISOCR2: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_OVISOCR2;
/// OvisOCR3 (gated format 3, plain OCR).
pub const OCR_ENGINE_OVISOCR3: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_OVISOCR3;
pub const OCR_ENGINE_MINICPM_OCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_MINICPM_OCR;
/// TeleOCR stage selector. Requires `CRISPEMBED_TELEOCR=1`, an explicit local GGUF and
/// acceptance of `qwen-research` (its vision tower is under the non-commercial Qwen
/// Research License): [`accept_model_license`]`("qwen-research")` or
/// `CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1`.
/// The native stage enforces it and [`CrispOcrPipeline::run`] reports the refusal.
pub const OCR_ENGINE_TELEOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_TELEOCR;
pub const OCR_ENGINE_MINERU25_PRO: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_MINERU25_PRO;
/// OXR-1.0 (`CRISPEMBED_OXR=1`; weights under the `oxr` licence).
pub const OCR_ENGINE_OXR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_OXR;
/// Lector Latin print, fixed page prompt. Supply a local GGUF in model_a.
pub const OCR_ENGINE_LECTOR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_LECTOR;
/// Waraqa v1 Arabic line OCR (`CRISPEMBED_WARAQA_OCR=1`).
pub const OCR_ENGINE_WARAQA: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_WARAQA;
/// HeOCR Hebrew line OCR (`CRISPEMBED_HEOCR_OCR=1`).
pub const OCR_ENGINE_HEOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_HEOCR;
/// PyLaia HOME-Alcar medieval Latin line OCR (`CRISPEMBED_PYLAIA_OCR=1`).
pub const OCR_ENGINE_PYLAIA: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_PYLAIA;
/// Muharaf Arabic handwriting line OCR (`CRISPEMBED_MUHARAF_OCR=1`).
pub const OCR_ENGINE_MUHARAF: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_MUHARAF;

/// HeOCR 48 px CRNN Hebrew print line readers (`CRISPEMBED_HEOCR_CRNN_OCR=1`).
pub const OCR_ENGINE_HEOCR_CRNN: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_HEOCR_CRNN;
/// Eynollah historical print, explicit line and recognition models.
pub const OCR_ENGINE_EYNOLLAH: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_EYNOLLAH;
/// One past the highest stage selector this binding knows.
pub const OCR_ENGINE_COUNT: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_COUNT;

/// One fully-specified pipeline stage for [`CrispOcrPipeline::from_stages`].
/// Mirrors `crispembed_ocr_stage` field by field. Build with
/// `OcrStageSpec { engine, model_a, ..Default::default() }`; the defaults are
/// the native ones, so unset fields behave as the library does.
#[derive(Clone, Debug, PartialEq)]
pub struct OcrStageSpec {
    pub source_type: i32, // 0=auto 1=screenshot 2=scanned_doc 3=photo
    /// Stage selector, one of the `OCR_ENGINE_*` constants (0..OCR_ENGINE_COUNT).
    pub engine: i32,
    /// Detector / single-model GGUF.
    pub model_a: String,
    /// Recognizer GGUF (dbnet_trocr / surya / ppocrv6 ...).
    pub model_b: String,
    /// Optional line-orientation classifier GGUF (e.g. PP-LCNet 0/180);
    /// empty = no orientation model.
    pub model_c: String,
    pub cleanup: OcrCleanupSpec,
    pub det_prob_threshold: f32,
    pub det_box_threshold: f32,
    pub det_target_short: i32,     // 0 = default 736
    pub det_max_side: i32,         // 0 = default 2000
    pub det_min_height: i32,       // 0 = default 30
    pub det_width_height_ratio: f32, // 0 = default 8; negative disables
    pub det_max_candidates: i32,   // 0 = default 1000; negative disables
    pub det_dilation: i32,         // 0 = default 1; negative disables
    pub det_score_mode: i32,       // 0 = fast, 1 = accurate
    pub vlm_max_tokens: i32,       // 0 = engine default
    pub vlm_prompt: String,        // "" = engine default
    pub min_chars: i32,
    pub min_confidence: f32,
    /// Tesseract engines: 0 = DBNet regions, 1 = classical page segmentation.
    pub page_segmentation: i32,
}

impl Default for OcrStageSpec {
    fn default() -> Self {
        Self {
            source_type: 0,
            engine: OCR_ENGINE_DBNET_TROCR,
            model_a: String::new(),
            model_b: String::new(),
            model_c: String::new(),
            cleanup: OcrCleanupSpec::default(),
            det_prob_threshold: 0.3,
            det_box_threshold: 0.5,
            det_target_short: 0,
            det_max_side: 0,
            det_min_height: 0,
            det_width_height_ratio: 0.0,
            det_max_candidates: 0,
            det_dilation: 0,
            det_score_mode: 0,
            vlm_max_tokens: 0,
            vlm_prompt: String::new(),
            min_chars: 8,
            min_confidence: 0.5,
            page_segmentation: 0,
        }
    }
}

impl OcrStageSpec {
    /// Marshal into the native `crispembed_ocr_stage`. The returned pointers
    /// borrow the strings pushed onto `keep`, which must outlive the native
    /// call. Rejects an engine outside `0..OCR_ENGINE_COUNT` (the native layer
    /// would silently run DBNet+TrOCR instead) and interior NUL bytes.
    pub fn to_native(
        &self,
        keep: &mut Vec<CString>,
    ) -> Result<crispembed_sys::CrispembedOcrStage, String> {
        use std::os::raw::{c_char, c_int};
        if !(0..OCR_ENGINE_COUNT).contains(&self.engine) {
            return Err(format!(
                "unknown OCR stage engine {} (this binding knows 0..{})",
                self.engine,
                OCR_ENGINE_COUNT - 1
            ));
        }
        // Empty optional strings become NULL, which the header documents as
        // "not set" (model_b/model_c) or "engine default" (vlm_prompt).
        let mut ptr = |value: &str, what: &str, null_if_empty: bool| -> Result<*const c_char, String> {
            if null_if_empty && value.is_empty() {
                return Ok(std::ptr::null());
            }
            let c = CString::new(value).map_err(|e| format!("{what}: {e}"))?;
            let p = c.as_ptr(); // heap buffer: stable when the CString moves
            keep.push(c);
            Ok(p)
        };
        let model_a = ptr(&self.model_a, "model_a", false)?;
        let model_b = ptr(&self.model_b, "model_b", false)?;
        let model_c = ptr(&self.model_c, "model_c", true)?;
        let vlm_prompt = ptr(&self.vlm_prompt, "vlm_prompt", true)?;
        Ok(crispembed_sys::CrispembedOcrStage {
            source_type: self.source_type,
            engine: self.engine,
            model_a,
            model_b,
            model_c,
            cleanup_enabled: self.cleanup.enabled as c_int,
            denoise: self.cleanup.denoise as c_int,
            cleanup: self.cleanup.to_native(),
            det_prob_threshold: self.det_prob_threshold,
            det_box_threshold: self.det_box_threshold,
            det_target_short: self.det_target_short,
            det_max_side: self.det_max_side,
            det_min_height: self.det_min_height,
            det_width_height_ratio: self.det_width_height_ratio,
            det_max_candidates: self.det_max_candidates,
            det_dilation: self.det_dilation,
            det_score_mode: self.det_score_mode,
            vlm_max_tokens: self.vlm_max_tokens,
            vlm_prompt,
            min_chars: self.min_chars,
            min_confidence: self.min_confidence,
            page_segmentation: self.page_segmentation,
        })
    }
}

/// Configurable OCR pipeline: source-type routing + per-stage image cleanup
/// (classical + NAFNet) + engine + text-yield/confidence accept-gate escalation.
/// Wraps the C++ `ocr_orchestrator`. `Send` (own your own instance per thread).
///
/// ```no_run
/// use crispembed::CrispOcrPipeline;
/// let mut p = CrispOcrPipeline::new(
///     "dbnet.gguf", "trocr.gguf", Some("nafnet.gguf"),
///     true, true, 8, 0.5,     // router, cleanup, min_chars, min_confidence
///     None, 0,                // VLM model and engine
///     None, None, None,       // punctuation, language-ID and truecase models
///     None,                   // Tesseract model directory
///     4,                      // threads
/// ).unwrap();
/// let res = p.run("scan.png").unwrap();
/// println!("{}", res.full_text);
/// ```
pub struct CrispOcrPipeline {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispOcrPipeline {}

impl CrispOcrPipeline {
    /// Build a pipeline. `nafnet_model = None` (or "") runs classical cleanup
    /// only (no learned tier-2 denoise). `vlm_model = None` disables VLM
    /// escalation; when set, `vlm_engine` selects the backend
    /// (0=GOT, 1=GLM, 2=Qwen2-VL/PaddleOCR-VL, 3=InternVL2, 4=Qwen3-VL).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        det_model: &str,
        rec_model: &str,
        nafnet_model: Option<&str>,
        router: bool,
        cleanup_enabled: bool,
        min_chars: i32,
        min_confidence: f32,
        vlm_model: Option<&str>,
        vlm_engine: i32,
        punct_model: Option<&str>,
        lid_model: Option<&str>,
        truecase_model: Option<&str>,
        tess_model_dir: Option<&str>,
        n_threads: i32,
    ) -> Result<Self, String> {
        let det = CString::new(det_model).map_err(|e| format!("det path: {e}"))?;
        let rec = CString::new(rec_model).map_err(|e| format!("rec path: {e}"))?;
        let naf = match nafnet_model {
            Some(p) if !p.is_empty() => {
                Some(CString::new(p).map_err(|e| format!("nafnet path: {e}"))?)
            }
            _ => None,
        };
        let vlm = match vlm_model {
            Some(p) if !p.is_empty() => {
                Some(CString::new(p).map_err(|e| format!("vlm path: {e}"))?)
            }
            _ => None,
        };
        let punct = match punct_model {
            Some(p) if !p.is_empty() => {
                Some(CString::new(p).map_err(|e| format!("punct path: {e}"))?)
            }
            _ => None,
        };
        // Optional post-OCR LID / truecasing / Tesseract LID auto-select.
        let cstr_opt = |o: Option<&str>, what: &str| -> Result<Option<CString>, String> {
            match o {
                Some(p) if !p.is_empty() => Ok(Some(
                    CString::new(p).map_err(|e| format!("{what} path: {e}"))?,
                )),
                _ => Ok(None),
            }
        };
        let lid = cstr_opt(lid_model, "lid")?;
        let truecase = cstr_opt(truecase_model, "truecase")?;
        let tess_dir = cstr_opt(tess_model_dir, "tess_model_dir")?;
        let params = crispembed_sys::CrispembedOcrPipelineParams {
            router: router as std::os::raw::c_int,
            cleanup_enabled: cleanup_enabled as std::os::raw::c_int,
            min_chars: min_chars as std::os::raw::c_int,
            min_confidence,
            det_model: det.as_ptr(),
            rec_model: rec.as_ptr(),
            nafnet_model: naf.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            vlm_model: vlm.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            vlm_engine: vlm_engine as std::os::raw::c_int,
            punct_model: punct.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            sr_model: std::ptr::null(),
            lid_model: lid.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            truecase_model: truecase.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            tess_model_dir: tess_dir.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            layout_model: std::ptr::null(),
            table_model: std::ptr::null(),
            formula_model: std::ptr::null(),
            route_tables: 0,
            route_formulas: 0,
            image_text_fallback: 1,
        };
        let ctx = unsafe { crispembed_sys::crispembed_ocr_pipeline_init(&params, n_threads) };
        if ctx.is_null() {
            return Err("crispembed_ocr_pipeline_init failed".into());
        }
        Ok(Self { ctx })
    }

    /// Run the full pipeline on an image file.
    pub fn run(&mut self, image_path: &str) -> Result<OcrPipelineResult, String> {
        let path = CString::new(image_path).map_err(|e| format!("path: {e}"))?;
        let mut n: std::os::raw::c_int = 0;
        let mut full_text_ptr: *const std::os::raw::c_char = std::ptr::null();
        let mut mean_conf: f32 = 0.0;
        let arr = unsafe {
            crispembed_sys::crispembed_ocr_pipeline_run(
                self.ctx,
                path.as_ptr(),
                &mut n,
                &mut full_text_ptr,
                &mut mean_conf,
            )
        };
        if full_text_ptr.is_null() {
            // The native stage error names the cause, e.g. a restricted
            // licence that was not accepted for a TeleOCR stage.
            let ptr = unsafe { crispembed_sys::crispembed_ocr_pipeline_last_error(self.ctx) };
            let native = if ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
            };
            return Err(if native.is_empty() {
                "OCR pipeline recognition failed; see native diagnostics".into()
            } else {
                format!("OCR pipeline recognition failed: {native}")
            });
        }
        let full_text = unsafe { CStr::from_ptr(full_text_ptr) }
            .to_string_lossy()
            .into_owned();
        let mut order_n: std::os::raw::c_int = 0;
        let order_ptr = unsafe {
            crispembed_sys::crispembed_ocr_pipeline_reading_order(self.ctx, &mut order_n)
        };
        let reading_order = if order_ptr.is_null() || order_n <= 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(order_ptr, order_n as usize) }.to_vec()
        };
        let mut markdown_len: std::os::raw::c_int = 0;
        let markdown_ptr = unsafe {
            crispembed_sys::crispembed_ocr_pipeline_markdown(self.ctx, &mut markdown_len)
        };
        let markdown = if markdown_ptr.is_null() || markdown_len <= 0 {
            String::new()
        } else {
            String::from_utf8_lossy(unsafe {
                std::slice::from_raw_parts(markdown_ptr as *const u8, markdown_len as usize)
            })
            .into_owned()
        };
        let mut regions = Vec::new();
        if !arr.is_null() && n > 0 {
            let slice = unsafe { std::slice::from_raw_parts(arr, n as usize) };
            for (i, r) in slice.iter().enumerate() {
                let text = if r.text.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(r.text) }
                        .to_string_lossy()
                        .into_owned()
                };
                // Per-region + per-character confidence from the last run (side
                // accessors; empty/0 for recognizers that don't expose them).
                let rec_confidence = unsafe {
                    crispembed_sys::crispembed_ocr_pipeline_region_rec_confidence(
                        self.ctx,
                        i as std::os::raw::c_int,
                    )
                };
                let mut cc_len: std::os::raw::c_int = 0;
                let cc_ptr = unsafe {
                    crispembed_sys::crispembed_ocr_pipeline_region_char_conf(
                        self.ctx,
                        i as std::os::raw::c_int,
                        &mut cc_len,
                    )
                };
                let char_conf = if cc_ptr.is_null() || cc_len <= 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(cc_ptr, cc_len as usize) }.to_vec()
                };
                regions.push(OcrPipelineRegion {
                    text,
                    x: r.x,
                    y: r.y,
                    w: r.w,
                    h: r.h,
                    confidence: r.confidence,
                    rec_confidence,
                    char_conf,
                });
            }
        }
        Ok(OcrPipelineResult {
            regions,
            full_text,
            mean_confidence: mean_conf,
            reading_order,
            markdown,
        })
    }

    /// Copy the versioned JSON review snapshot from the most recent run.
    ///
    /// Includes geometry provenance, nullable confidence with source/units,
    /// layout/tables/formulas, stage metrics, detected language and reading
    /// order. No inference is performed. Returns None before a run or if the
    /// native library cannot serialize the result. The returned string owns
    /// its bytes and survives subsequent runs.
    ///
    /// Requires a library exposing crispembed_ocr_pipeline_review_json; use
    /// the native library built from the same source as this Rust binding.
    pub fn review_json(&self) -> Option<String> {
        let mut length: std::os::raw::c_int = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_ocr_pipeline_review_json(self.ctx, &mut length)
        };
        if ptr.is_null() || length <= 0 {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), length as usize) };
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    /// Turn on the optional document-splitting step (`None` turns it off).
    /// Every later successful `run()` also records its page; run one stack in
    /// page order, then call [`Self::documents`]. `cut = None` uses the model's
    /// threshold. `model` is a path or registry name such as `"pagecleave"`.
    pub fn set_doc_split(&mut self, model: Option<&str>, cut: Option<f64>) -> Result<(), String> {
        let path = match model {
            Some(m) => Some(
                CString::new(CrispEmbed::resolve_model(m, None)?)
                    .map_err(|e| format!("model: {e}"))?,
            ),
            None => None,
        };
        let raw = path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
        let cut = doc_split::checked_cut(cut)?;
        if unsafe { crispembed_sys::crispembed_ocr_pipeline_set_doc_split(self.ctx, raw, cut) } == 0
        {
            return Err(doc_split::error(std::ptr::null()));
        }
        Ok(())
    }

    /// Documents in the pages recorded since the last reset; empty when the
    /// step is off or no page was recorded.
    pub fn documents(&mut self) -> Result<Vec<SplitDocument>, String> {
        let mut n: std::os::raw::c_int = 0;
        let ptr =
            unsafe { crispembed_sys::crispembed_ocr_pipeline_documents(self.ctx, &mut n) };
        if ptr.is_null() {
            let error = unsafe { crispembed_sys::crispembed_ocr_pipeline_last_error(self.ctx) };
            if !error.is_null() && unsafe { *error } != 0 {
                return Err(unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned());
            }
        }
        Ok(unsafe { doc_split::copy(ptr, n) })
    }

    /// Forget the recorded pages before starting another stack.
    pub fn reset_pages(&mut self) {
        unsafe { crispembed_sys::crispembed_ocr_pipeline_reset_pages(self.ctx) }
    }

    /// Return the ISO 639-1 language code detected by the LID model after the
    /// last `run()` call (e.g. `"en"`, `"de"`). Returns `None` if LID was not
    /// configured or the result was empty.
    pub fn detected_lang(&self) -> Option<String> {
        let mut conf: f32 = 0.0;
        let ptr =
            unsafe { crispembed_sys::crispembed_ocr_pipeline_detected_lang(self.ctx, &mut conf) };
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .unwrap_or("")
            .to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    /// Full per-stage builder: compose arbitrary per-source-type chains. Each
    /// stage picks an engine + models + cleanup recipe + engine params + gate.
    pub fn from_stages(
        router: bool,
        nafnet_model: Option<&str>,
        sr_model: Option<&str>,
        punct_model: Option<&str>,
        lid_model: Option<&str>,
        truecase_model: Option<&str>,
        tess_model_dir: Option<&str>,
        stages: &[OcrStageSpec],
        n_threads: i32,
    ) -> Result<Self, String> {
        let naf = match nafnet_model {
            Some(p) if !p.is_empty() => Some(CString::new(p).map_err(|e| format!("nafnet: {e}"))?),
            _ => None,
        };
        let sr = match sr_model {
            Some(p) if !p.is_empty() => Some(CString::new(p).map_err(|e| format!("sr: {e}"))?),
            _ => None,
        };
        let punct = match punct_model {
            Some(p) if !p.is_empty() => Some(CString::new(p).map_err(|e| format!("punct: {e}"))?),
            _ => None,
        };
        let cstr_opt = |o: Option<&str>, what: &str| -> Result<Option<CString>, String> {
            match o {
                Some(p) if !p.is_empty() => {
                    Ok(Some(CString::new(p).map_err(|e| format!("{what}: {e}"))?))
                }
                _ => Ok(None),
            }
        };
        let lid = cstr_opt(lid_model, "lid")?;
        let truecase = cstr_opt(truecase_model, "truecase")?;
        let tess_dir = cstr_opt(tess_model_dir, "tess_model_dir")?;
        // Keep the per-stage CStrings alive until after the init call (C++
        // copies them into std::string).
        let mut keep: Vec<CString> = Vec::with_capacity(stages.len() * 4);
        let mut c_stages: Vec<crispembed_sys::CrispembedOcrStage> =
            Vec::with_capacity(stages.len());
        for s in stages {
            c_stages.push(s.to_native(&mut keep)?);
        }
        let ctx = unsafe {
            crispembed_sys::crispembed_ocr_pipeline_init_stages(
                router as std::os::raw::c_int,
                naf.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                sr.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                punct.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                lid.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                truecase.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                tess_dir.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                c_stages.as_ptr(),
                c_stages.len() as std::os::raw::c_int,
                n_threads,
            )
        };
        drop(keep);
        if ctx.is_null() {
            return Err("crispembed_ocr_pipeline_init_stages failed".into());
        }
        Ok(Self { ctx })
    }
}

impl Drop for CrispOcrPipeline {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_ocr_pipeline_free(self.ctx) }
    }
}

fn grayscale_image_len(gray: &[u8], width: i32, height: i32) -> Result<usize, String> {
    if width <= 0 || height <= 0 {
        return Err("grayscale width and height must be positive".into());
    }
    // The native image routines also multiply dimensions as signed C ints.
    let count = width
        .checked_mul(height)
        .ok_or_else(|| "grayscale dimensions exceed the native image size limit".to_string())?
        as usize;
    if gray.len() < count {
        return Err(format!(
            "grayscale buffer needs at least {count} bytes, got {}",
            gray.len()
        ));
    }
    Ok(count)
}

// ── Classical Preprocessing ────────────────────────────────────────

/// PDF DPI profiling -- analyse embedded images in a PDF page.
/// Returns `(dpi, n_images)` on success, or an error message.
pub fn pdf_page_dpi(path: &str, page: i32) -> Result<(f32, i32), String> {
    let c_path = CString::new(path).map_err(|e| format!("invalid path: {e}"))?;
    let mut dpi: f32 = 0.0;
    let mut n_images: i32 = 0;
    let ret = unsafe {
        crispembed_sys::crispembed_pdf_page_dpi(c_path.as_ptr(), page, &mut dpi, &mut n_images)
    };
    if ret != 0 {
        return Err(format!("pdf_page_dpi failed for '{path}' page {page}"));
    }
    Ok((dpi, n_images))
}

/// Dewarp a grayscale page image (straighten curved text lines).
/// Uses the first width*height grayscale bytes; extra input bytes are ignored.
/// Returns the dewarped image, or Err for invalid input/output sizes or dewarping failure.
pub fn dewarp(gray: &[u8], width: i32, height: i32) -> Result<(Vec<u8>, i32, i32), String> {
    let count = grayscale_image_len(gray, width, height)?;
    let mut out = vec![0u8; count];
    let mut ow: i32 = 0;
    let mut oh: i32 = 0;
    let ret = unsafe {
        crispembed_sys::crispembed_dewarp(
            gray.as_ptr(),
            width,
            height,
            out.as_mut_ptr(),
            &mut ow,
            &mut oh,
        )
    };
    if ret != 0 {
        return Err("dewarping failed (too few textlines?)".into());
    }
    let output_count = ow
        .checked_mul(oh)
        .filter(|count| ow > 0 && oh > 0 && *count > 0 && (*count as usize) <= out.len())
        .ok_or_else(|| "dewarping returned invalid output dimensions".to_string())?
        as usize;
    out.truncate(output_count);
    Ok((out, ow, oh))
}

/// TPS auto-dewarp using a learned localizer model (GGUF).
/// Uses the first width*height grayscale bytes; extra input bytes are ignored.
/// Returns the dewarped image, or Err for invalid input sizes or dewarping failure.
pub fn tps_auto_dewarp(
    gray: &[u8],
    width: i32,
    height: i32,
    model_path: &str,
) -> Result<Vec<u8>, String> {
    let count = grayscale_image_len(gray, width, height)?;
    let c_path = std::ffi::CString::new(model_path).map_err(|e| e.to_string())?;
    let mut out = vec![0u8; count];
    let ret = unsafe {
        crispembed_sys::crispembed_tps_auto_dewarp(
            gray.as_ptr(),
            width,
            height,
            c_path.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    if ret != 0 {
        return Err("TPS auto-dewarp failed".into());
    }
    Ok(out)
}

/// One table box detected by the HeOCR scan-table detector (page pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeocrTableBox {
    pub score: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// UVDoc page flattening helper (`CRISPEMBED_UVDOC=1`, model arch `uvdoc`).
/// Returns `Ok(None)` when the sheet is already flat (bend below threshold),
/// or the flattened packed uint8 image plus (w, h, channels, bend_deg).
pub fn uvdoc_flatten_page(
    pixels: &[u8],
    width: i32,
    height: i32,
    channels: i32,
    model_path: &str,
) -> Result<Option<(Vec<u8>, i32, i32, i32, f32)>, String> {
    if width <= 0 || height <= 0 || !(1..=4).contains(&channels) {
        return Err("invalid image dimensions".into());
    }
    let need = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .ok_or_else(|| "image size overflow".to_string())?;
    if pixels.len() < need {
        return Err("pixel buffer is too short".into());
    }
    let c_path = CString::new(model_path).map_err(|e| e.to_string())?;
    let ctx = unsafe { crispembed_sys::crispembed_uvdoc_init(c_path.as_ptr(), 4) };
    if ctx.is_null() {
        return Err("cannot load UVDoc model".into());
    }
    let mut out_ptr: *mut u8 = std::ptr::null_mut();
    let mut ow = 0i32;
    let mut oh = 0i32;
    let mut och = 0i32;
    let mut bend = 0f32;
    let ret = unsafe {
        crispembed_sys::crispembed_uvdoc_flatten(
            ctx,
            pixels.as_ptr(),
            width,
            height,
            channels,
            &mut out_ptr,
            &mut ow,
            &mut oh,
            &mut och,
            &mut bend,
        )
    };
    unsafe { crispembed_sys::crispembed_uvdoc_free(ctx) };
    if ret < 0 {
        return Err("uvdoc flatten failed".into());
    }
    if ret == 0 || out_ptr.is_null() {
        return Ok(None);
    }
    let n = (ow as usize) * (oh as usize) * (och as usize);
    let bytes = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
    unsafe { crispembed_sys::crispembed_uvdoc_free_image(out_ptr.cast()) };
    Ok(Some((bytes, ow, oh, och, bend)))
}

/// HeOCR scan-table detector v1.3 (`CRISPEMBED_HEOCR_TABLE_DET=1`).
pub fn heocr_table_detect(
    pixels: &[u8],
    width: i32,
    height: i32,
    channels: i32,
    model_path: &str,
) -> Result<Vec<HeocrTableBox>, String> {
    if width <= 0 || height <= 0 || !(1..=4).contains(&channels) {
        return Err("invalid image dimensions".into());
    }
    let need = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .ok_or_else(|| "image size overflow".to_string())?;
    if pixels.len() < need {
        return Err("pixel buffer is too short".into());
    }
    let c_path = CString::new(model_path).map_err(|e| e.to_string())?;
    let ctx = unsafe { crispembed_sys::crispembed_heocr_table_det_init(c_path.as_ptr(), 4) };
    if ctx.is_null() {
        return Err("cannot load table detector model".into());
    }
    let mut boxes = [crispembed_sys::CrispembedHeocrTableBox::default(); 12];
    let n = unsafe {
        crispembed_sys::crispembed_heocr_table_det_detect(
            ctx,
            pixels.as_ptr(),
            width,
            height,
            channels,
            boxes.as_mut_ptr(),
            12,
        )
    };
    unsafe { crispembed_sys::crispembed_heocr_table_det_free(ctx) };
    if n < 0 {
        return Err("table detect failed".into());
    }
    Ok(boxes[..n as usize]
        .iter()
        .map(|b| HeocrTableBox {
            score: b.score,
            x0: b.x0,
            y0: b.y0,
            x1: b.x1,
            y1: b.y1,
        })
        .collect())
}

/// HeOCR scan-table detector link head over `[pairs][68]` features.
pub fn heocr_table_continuation(features: &[f32], model_path: &str) -> Result<Vec<f32>, String> {
    if features.len() % 68 != 0 {
        return Err("pair features must be a multiple of 68 floats".into());
    }
    let pairs = features.len() / 68;
    let c_path = CString::new(model_path).map_err(|e| e.to_string())?;
    let ctx = unsafe { crispembed_sys::crispembed_heocr_table_det_init(c_path.as_ptr(), 4) };
    if ctx.is_null() {
        return Err("cannot load table detector model".into());
    }
    let mut out = vec![0f32; pairs];
    let ret = unsafe {
        crispembed_sys::crispembed_heocr_table_det_continuation(
            ctx,
            features.as_ptr(),
            pairs as i32,
            out.as_mut_ptr(),
        )
    };
    unsafe { crispembed_sys::crispembed_heocr_table_det_free(ctx) };
    if ret != 0 {
        return Err("table continuation failed".into());
    }
    Ok(out)
}

/// Detect text line regions using connected components (model-free, GPU-free).
/// Uses the first width*height grayscale bytes, ignoring extras. Invalid dimensions
/// or a short buffer return an empty list without calling the native detector.
pub fn cc_detect(gray: &[u8], width: i32, height: i32) -> Vec<OcrRegion> {
    if grayscale_image_len(gray, width, height).is_err() {
        return vec![];
    }
    struct OwnedCcResults(*mut crispembed_sys::CrispembedOcrResult);
    impl Drop for OwnedCcResults {
        fn drop(&mut self) {
            unsafe { crispembed_sys::crispembed_cc_detect_free(self.0) };
        }
    }
    let mut n: i32 = 0;
    let ptr = unsafe { crispembed_sys::crispembed_cc_detect(gray.as_ptr(), width, height, &mut n) };
    let _owned = OwnedCcResults(ptr);
    if ptr.is_null() || n <= 0 {
        return vec![];
    }
    let mut regions = Vec::with_capacity(n as usize);
    for i in 0..n as usize {
        let r = unsafe { &*ptr.add(i) };
        regions.push(OcrRegion {
            text: String::new(),
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            confidence: r.confidence,
            orientation_corrected: r.orientation_corrected != 0,
        });
    }
    regions
}

fn table_parse_image_len(gray: &[u8], width: i32, height: i32) -> Option<usize> {
    // Native morphology rounds each row to words using signed (width + 31).
    width.checked_add(31)?;
    grayscale_image_len(gray, width, height).ok()
}

/// Table structure recognition — parse a table image into HTML (rule-based
/// morphological line detection + per-cell OCR).
pub struct CrispTableParse {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispTableParse {}

impl CrispTableParse {
    /// Load a table parser. `ocr_model_path` is the recognition GGUF used to
    /// read cell text (e.g. a TrOCR / Tesseract model).
    pub fn new(ocr_model_path: &str, n_threads: i32) -> Result<Self, String> {
        let c = CString::new(ocr_model_path).map_err(|e| format!("ocr model path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_table_parse_init(c.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err("crispembed_table_parse_init failed".into());
        }
        Ok(Self { ctx })
    }

    /// Parse a grayscale table image (row-major `height × width`) into an HTML
    /// `<table>` string. Uses the first width*height bytes, ignoring extras.
    /// Invalid dimensions, native index overflow or short buffers return `None`
    /// without calling the parser.
    pub fn to_html(&self, gray: &[u8], width: i32, height: i32) -> Option<String> {
        table_parse_image_len(gray, width, height)?;
        let ptr = unsafe {
            crispembed_sys::crispembed_table_parse_to_html(self.ctx, gray.as_ptr(), width, height)
        };
        if ptr.is_null() {
            return None;
        }
        struct OwnedTableHtml(*mut std::ffi::c_char);
        impl Drop for OwnedTableHtml {
            fn drop(&mut self) {
                unsafe { crispembed_sys::crispembed_table_parse_free_string(self.0) };
            }
        }
        let _owned = OwnedTableHtml(ptr);
        let s = unsafe { std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() };
        Some(s)
    }

    /// Detect the grid dimensions (rows, cols) of a table image without OCR.
    /// Input follows [`Self::to_html`]; invalid input returns `None` before FFI.
    pub fn detect_grid(gray: &[u8], width: i32, height: i32) -> Option<(i32, i32)> {
        table_parse_image_len(gray, width, height)?;
        let mut rows: i32 = 0;
        let mut cols: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_table_parse_detect_grid(
                gray.as_ptr(),
                width,
                height,
                &mut rows,
                &mut cols,
            )
        };
        if rc != 0 {
            return None;
        }
        Some((rows, cols))
    }
}

impl Drop for CrispTableParse {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_table_parse_free(self.ctx) };
    }
}

/// One LiLT-classified token (label + confidence).
pub struct LiltToken {
    pub token_id: i32,
    pub label_id: i32,
    pub label: String,
    pub score: f32,
}

/// LiLT — layout-aware token classification for documents (FUNSD-style labels).
/// Lower-level: takes pre-tokenized `input_ids` + normalized `bbox` (in
/// `[0,1000]`); the caller supplies a matching tokenizer + OCR boxes.
pub struct CrispLiLT {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispLiLT {}

impl CrispLiLT {
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let c = CString::new(model_path).map_err(|e| format!("model path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_lilt_init(c.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err("crispembed_lilt_init failed".into());
        }
        Ok(Self { ctx })
    }

    /// Classify tokens. `bbox` is `input_ids.len() * 4` normalized coords.
    pub fn classify(&self, input_ids: &[i32], bbox: &[i32]) -> Vec<LiltToken> {
        let n = input_ids.len() as i32;
        if bbox.len() != input_ids.len() * 4 {
            return vec![];
        }
        let mut out_n: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_lilt_classify(
                self.ctx,
                input_ids.as_ptr(),
                bbox.as_ptr(),
                n,
                &mut out_n,
            )
        };
        if ptr.is_null() || out_n <= 0 {
            return vec![];
        }
        let mut toks = Vec::with_capacity(out_n as usize);
        for i in 0..out_n as usize {
            let t = unsafe { &*ptr.add(i) };
            let label = if t.label.is_null() {
                String::new()
            } else {
                unsafe {
                    std::ffi::CStr::from_ptr(t.label)
                        .to_string_lossy()
                        .into_owned()
                }
            };
            toks.push(LiltToken {
                token_id: t.token_id,
                label_id: t.label_id,
                label,
                score: t.score,
            });
        }
        toks
    }
}

impl Drop for CrispLiLT {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_lilt_free(self.ctx) };
    }
}

/// One KIE field extracted from a document (label + value + box + score).
pub struct KieField {
    pub label: String,
    pub value: String,
    pub score: f32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// High-level key-information extraction (image → structured fields). OCRs the
/// image internally and runs GLiNER (and, via [`Self::new_lilt`], LiLT
/// layout-aware classification) to extract the requested field labels.
pub struct CrispKie {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispKie {}

impl CrispKie {
    /// GLiNER-based KIE (OCR det + rec + NER models).
    pub fn new(
        ocr_det: &str,
        ocr_rec: &str,
        ner_model: &str,
        n_threads: i32,
    ) -> Result<Self, String> {
        Self::init(ocr_det, ocr_rec, ner_model, None, n_threads)
    }

    /// Layout-aware KIE with a LiLT model (plus optional GLiNER `ner_model`).
    pub fn new_lilt(
        ocr_det: &str,
        ocr_rec: &str,
        ner_model: &str,
        lilt_model: &str,
        n_threads: i32,
    ) -> Result<Self, String> {
        Self::init(ocr_det, ocr_rec, ner_model, Some(lilt_model), n_threads)
    }

    fn init(
        ocr_det: &str,
        ocr_rec: &str,
        ner_model: &str,
        lilt_model: Option<&str>,
        n_threads: i32,
    ) -> Result<Self, String> {
        let det = CString::new(ocr_det).map_err(|e| format!("det: {e}"))?;
        let rec = CString::new(ocr_rec).map_err(|e| format!("rec: {e}"))?;
        let ner = CString::new(ner_model).map_err(|e| format!("ner: {e}"))?;
        let ctx = match lilt_model {
            Some(lilt) => {
                let l = CString::new(lilt).map_err(|e| format!("lilt: {e}"))?;
                unsafe {
                    crispembed_sys::crispembed_kie_init_lilt(
                        det.as_ptr(),
                        rec.as_ptr(),
                        ner.as_ptr(),
                        l.as_ptr(),
                        n_threads,
                    )
                }
            }
            None => unsafe {
                crispembed_sys::crispembed_kie_init(
                    det.as_ptr(),
                    rec.as_ptr(),
                    ner.as_ptr(),
                    n_threads,
                )
            },
        };
        if ctx.is_null() {
            return Err("crispembed_kie_init failed".into());
        }
        Ok(Self { ctx })
    }

    /// Extract the requested `labels` from a document image.
    pub fn extract(
        &self,
        image_path: &str,
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<KieField>, String> {
        let img = CString::new(image_path).map_err(|e| format!("image path: {e}"))?;
        let cstrs: Vec<CString> = labels
            .iter()
            .map(|l| CString::new(*l).unwrap_or_default())
            .collect();
        let ptrs: Vec<*const std::os::raw::c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
        let res = unsafe {
            crispembed_sys::crispembed_kie_extract(
                self.ctx,
                img.as_ptr(),
                ptrs.as_ptr(),
                ptrs.len() as i32,
                threshold,
            )
        };
        let mut out = Vec::new();
        if !res.fields.is_null() && res.n_fields > 0 {
            let cstr = |p: *const std::os::raw::c_char| {
                if p.is_null() {
                    String::new()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
                }
            };
            for i in 0..res.n_fields as usize {
                let f = unsafe { &*res.fields.add(i) };
                out.push(KieField {
                    label: cstr(f.label),
                    value: cstr(f.value),
                    score: f.score,
                    x: f.x,
                    y: f.y,
                    w: f.w,
                    h: f.h,
                });
            }
        }
        Ok(out)
    }
}

impl Drop for CrispKie {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_kie_free(self.ctx) };
    }
}

/// Find the skew angle of a document image (degrees).
/// Uses the first width*height grayscale bytes, ignoring extras. Invalid dimensions
/// or a short buffer return Err without calling the native routine.
pub fn find_skew(gray: &[u8], width: i32, height: i32) -> Result<(f32, f32), String> {
    grayscale_image_len(gray, width, height)?;
    let mut angle: f32 = 0.0;
    let mut conf: f32 = 0.0;
    let ret = unsafe {
        crispembed_sys::crispembed_find_skew(gray.as_ptr(), width, height, &mut angle, &mut conf)
    };
    if ret != 0 {
        return Err("skew detection failed".into());
    }
    Ok((angle, conf))
}

/// Render OCR results to a format string ("text", "hocr", "alto", "pdf").
pub fn ocr_render(results: &[OcrRegion], page_w: i32, page_h: i32, format: &str) -> Option<String> {
    if results.is_empty() {
        return None;
    }
    let fmt = std::ffi::CString::new(format).ok()?;
    // Build C-compatible result array
    let texts: Vec<std::ffi::CString> = results
        .iter()
        .map(|r| std::ffi::CString::new(r.text.as_str()).unwrap_or_default())
        .collect();
    let c_results: Vec<crispembed_sys::CrispembedOcrResult> = results
        .iter()
        .enumerate()
        .map(|(i, r)| crispembed_sys::CrispembedOcrResult {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            confidence: r.confidence,
            text: texts[i].as_ptr(),
            text_len: texts[i].as_bytes().len() as i32,
            orientation_corrected: if r.orientation_corrected { 1 } else { 0 },
            // `OcrResult` does not carry the angle/confidence pair, so the
            // renderer gets "no rotation measured". They still have to be
            // written: this array is read by C at the header's 48-byte
            // stride, and omitting them made it 40 — the same layout skew
            // that crashed the read-back path, in the opposite direction.
            orientation_angle: 0,
            orientation_confidence: 0.0,
        })
        .collect();
    let ptr = unsafe {
        crispembed_sys::crispembed_ocr_render(
            c_results.as_ptr(),
            c_results.len() as i32,
            page_w,
            page_h,
            fmt.as_ptr(),
        )
    };
    if ptr.is_null() {
        return None;
    }
    struct OwnedRenderOutput(*mut std::ffi::c_char);
    impl Drop for OwnedRenderOutput {
        fn drop(&mut self) {
            unsafe { crispembed_sys::crispembed_ocr_render_free(self.0) };
        }
    }
    let _owned = OwnedRenderOutput(ptr);
    let s = unsafe { std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() };
    Some(s)
}

/// One page of OCR regions for [`ocr_render_pages`].
pub struct OcrRenderPageInput<'a> {
    pub regions: &'a [OcrRegion],
    pub page_width: i32,
    pub page_height: i32,
    /// Original image path (used by the searchable-PDF image layer).
    pub image_path: Option<&'a str>,
}

/// Renderer capability bits: PDF=1, Unicode text=2, decoded raster images=4,
/// PDF/A-2b archival conformance=8, explicit Unicode bidi layout=16, PDF writer=32.
/// Does not load any recognition model.
/// Requires the matching native library that exports this accessor.
pub fn ocr_render_capabilities() -> u32 {
    unsafe { crispembed_sys::crispembed_ocr_render_capabilities() }
}

/// Render a document to binary-safe bytes. Returns `None` on rendering errors.
/// For actionable errors and physical PDF dimensions use
/// [`ocr_render_pages_checked_with_sizes`]. PDF/A requests select PDF/A-2b.
pub fn ocr_render_pages(pages: &[OcrRenderPageInput], format: &str, pdfa: bool) -> Option<Vec<u8>> {
    ocr_render_pages_checked(pages, format, pdfa).ok()
}

/// Render pages with an owned error message on failure. The legacy pixel-to-point
/// convention is retained; use the sized variant to preserve physical page size.
pub fn ocr_render_pages_checked(
    pages: &[OcrRenderPageInput],
    format: &str,
    pdfa: bool,
) -> Result<Vec<u8>, String> {
    ocr_render_pages_checked_with_sizes(pages, format, pdfa, None)
}

/// Render multi-page text/hOCR/ALTO/PDF without truncating Unicode or binary data.
/// `sizes`, when present, contains one `(width_points, height_points)` per page.
/// Images and text scale together from page pixels to these physical PDF sizes.
/// One inch is 72 points. Existing input structs and C struct layouts are unchanged.
/// NUL-containing text/paths and invalid coordinates fail rather than disappearing.
/// Requires a matching native library. PDF/A requests select PDF/A-2b. The
/// compatibility default rejects bidirectional text; use the options variant
/// to explicitly enable Unicode 17 visual layout from logical OCR text.
pub fn ocr_render_pages_checked_with_sizes(
    pages: &[OcrRenderPageInput],
    format: &str,
    pdfa: bool,
    sizes: Option<&[(f32, f32)]>,
) -> Result<Vec<u8>, String> {
    ocr_render_pages_checked_with_options(pages, format, pdfa, sizes, false)
}

/// Checked document rendering with explicit Unicode bidirectional PDF layout.
/// `bidi` resolves paragraph direction, mixed scripts, numbers and isolates;
/// region-level geometry is estimated, while source page images are preserved.
/// `pdfa` requests PDF/A-2b, not PDF/UA or recovered editable typography.
pub fn ocr_render_pages_checked_with_options(
    pages: &[OcrRenderPageInput],
    format: &str,
    pdfa: bool,
    sizes: Option<&[(f32, f32)]>,
    bidi: bool,
) -> Result<Vec<u8>, String> {
    let renderer = ocr_render_document(pages, format, pdfa, sizes, bidi, |_| {})?;
    let size = unsafe { crispembed_sys::ocr_render_output_size(renderer.0) };
    let ptr = unsafe { crispembed_sys::ocr_render_output(renderer.0) } as *const u8;
    Ok(if ptr.is_null() || size <= 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ptr, size as usize) }.to_vec()
    })
}

struct OcrRendererGuard(*mut std::ffi::c_void);

impl Drop for OcrRendererGuard {
    fn drop(&mut self) {
        unsafe { crispembed_sys::ocr_render_free(self.0) };
    }
}

fn ocr_render_check(renderer: *mut std::ffi::c_void) -> Result<(), String> {
    let error = unsafe { crispembed_sys::ocr_render_error(renderer) };
    if error.is_null() {
        Ok(())
    } else {
        Err(unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned())
    }
}

fn ocr_render_document(
    pages: &[OcrRenderPageInput],
    format: &str,
    pdfa: bool,
    sizes: Option<&[(f32, f32)]>,
    bidi: bool,
    configure: impl FnOnce(*mut std::ffi::c_void),
) -> Result<OcrRendererGuard, String> {
    if let Some(sizes) = sizes {
        if sizes.len() != pages.len()
            || sizes
                .iter()
                .any(|(w, h)| !w.is_finite() || !h.is_finite() || *w <= 0.0 || *h <= 0.0)
        {
            return Err("Supply one finite positive physical size per page".to_string());
        }
    }
    for page in pages {
        if page.regions.len() > i32::MAX as usize
            || page.image_path.is_some_and(|p| p.contains('\0'))
        {
            return Err("Page count or image path is invalid".to_string());
        }
        for reg in page.regions {
            if reg.text.contains('\0')
                || [reg.x, reg.y, reg.w, reg.h]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0 || *v >= i32::MAX as f32)
            {
                return Err("OCR text contains NUL or a region has invalid coordinates".to_string());
            }
        }
    }
    use crispembed_sys::{OcrRenderLine, OcrRenderPage, OcrRenderWord};
    let fmt = match format {
        "hocr" => 1,
        "alto" => 2,
        "pdf" => 3,
        "text" => 0,
        _ => return Err(format!("Unsupported OCR export format: {format}")),
    };
    let r = unsafe { crispembed_sys::ocr_render_create(fmt) };
    if r.is_null() {
        return Err("Could not allocate OCR renderer".to_string());
    }
    let renderer = OcrRendererGuard(r);
    if pdfa {
        unsafe { crispembed_sys::ocr_render_set_pdfa(r, 1) };
    }
    if bidi {
        unsafe { crispembed_sys::ocr_render_set_pdf_bidi(r, 1) };
    }
    unsafe { crispembed_sys::ocr_render_begin(r) };
    configure(r);
    ocr_render_check(r)?;

    for (page_index, page) in pages.iter().enumerate() {
        if let Some(sizes) = sizes {
            let (width, height) = sizes[page_index];
            unsafe {
                crispembed_sys::ocr_render_set_page_size_points(r, width as f64, height as f64)
            };
        }
        // Build per-page C structs. The renderer copies the data during
        // add_page, so these buffers only need to live for that call.
        let texts: Vec<std::ffi::CString> = page
            .regions
            .iter()
            .map(|reg| {
                std::ffi::CString::new(reg.text.as_str()).expect("NUL checked before allocation")
            })
            .collect();
        let words: Vec<OcrRenderWord> = page
            .regions
            .iter()
            .enumerate()
            .map(|(i, reg)| OcrRenderWord {
                text: texts[i].as_ptr(),
                x: reg.x as i32,
                y: reg.y as i32,
                w: reg.w as i32,
                h: reg.h as i32,
                confidence: reg.confidence,
            })
            .collect();
        // One word per line (region-level granularity).
        let lines: Vec<OcrRenderLine> = page
            .regions
            .iter()
            .enumerate()
            .map(|(i, reg)| OcrRenderLine {
                words: &words[i],
                n_words: 1,
                x: reg.x as i32,
                y: reg.y as i32,
                w: reg.w as i32,
                h: reg.h as i32,
            })
            .collect();
        let img = page
            .image_path
            .map(|p| std::ffi::CString::new(p).expect("NUL checked before allocation"));
        let c_page = OcrRenderPage {
            lines: lines.as_ptr(),
            n_lines: lines.len() as i32,
            page_width: page.page_width,
            page_height: page.page_height,
            image_path: img.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        };
        unsafe { crispembed_sys::ocr_render_add_page(r, &c_page) };
        ocr_render_check(r)?;
        // texts/words/lines/img dropped here — safe (add_page copied).
    }

    unsafe { crispembed_sys::ocr_render_end(r) };
    ocr_render_check(r)?;
    Ok(renderer)
}

struct OcrPdfWriteState<'a, W: std::io::Write> {
    writer: &'a mut W,
    error: Option<std::io::Error>,
    written: u64,
}

unsafe extern "C" fn ocr_pdf_write_callback<W: std::io::Write>(
    context: *mut std::ffi::c_void,
    data: *const u8,
    size: usize,
) -> std::ffi::c_int {
    // The state is exclusively borrowed for the synchronous native end call.
    // No Rust panic or I/O error may unwind through the C ABI.
    let state = unsafe { &mut *context.cast::<OcrPdfWriteState<'_, W>>() };
    if state.error.is_some() {
        return 1;
    }
    if size == 0 {
        return 0;
    }
    if data.is_null() {
        state.error = Some(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "PDF writer received a null slice",
        ));
        return 1;
    }
    let Some(total) = state.written.checked_add(size as u64) else {
        state.error = Some(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "PDF writer byte counter overflow",
        ));
        return 1;
    };
    let bytes = unsafe { std::slice::from_raw_parts(data, size) };
    let write = || -> std::io::Result<()> {
        let mut remaining = bytes;
        while !remaining.is_empty() {
            // Preserve Interrupted as well as other I/O errors. write_all()
            // retries it indefinitely, which can swallow caller cancellation.
            let size = state.writer.write(remaining)?;
            if size == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "PDF writer made no progress",
                ));
            }
            remaining = &remaining[size..];
        }
        Ok(())
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(write)) {
        Ok(Ok(())) => {
            state.written = total;
            0
        }
        Ok(Err(error)) => {
            state.error = Some(error);
            1
        }
        Err(payload) => {
            // A custom panic payload may itself panic during Drop. Forget
            // this exceptional payload so no second unwind crosses C.
            std::mem::forget(payload);
            state.error = Some(std::io::Error::other("PDF writer panicked"));
            1
        }
    }
}

/// Stream a reviewed PDF synchronously into a caller-owned writer.
///
/// Requires native capability 32. `max_output_bytes` must be 4096..2147483648;
/// 256 MiB is suitable for callers with that mobile-provider output ceiling.
/// Page/text/layout limits and each page's decode/compression working memory
/// still apply. The native renderer does not accumulate the whole PDF.
///
/// Original writer I/O errors, including Interrupted, are returned unchanged.
/// Partial successful writes are completed; zero progress is WriteZero. Native validation and
/// rendering errors become `InvalidData`; callback panics become `Other`.
/// The writer is flushed before success. Use a temporary file and publish it
/// only after success; a failure can leave a partial destination. No callback
/// or borrow outlives this function, and this function does not close the writer.
pub fn ocr_render_pdf_to_writer_checked<W: std::io::Write>(
    pages: &[OcrRenderPageInput],
    pdfa: bool,
    sizes: Option<&[(f32, f32)]>,
    bidi: bool,
    max_output_bytes: u64,
    writer: &mut W,
) -> std::io::Result<u64> {
    if ocr_render_capabilities() & 32 == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "Native PDF streaming is unavailable",
        ));
    }
    let mut state = OcrPdfWriteState {
        writer,
        error: None,
        written: 0,
    };
    let context = (&mut state as *mut OcrPdfWriteState<'_, W>).cast();
    let result = ocr_render_document(pages, "pdf", pdfa, sizes, bidi, |renderer| unsafe {
        crispembed_sys::ocr_render_set_pdf_writer(
            renderer,
            Some(ocr_pdf_write_callback::<W>),
            context,
            max_output_bytes,
        );
    });
    if let Some(error) = state.error.take() {
        return Err(error);
    }
    // Release native page/layout metadata before flushing the caller's sink.
    drop(result.map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidData, message))?);
    state.writer.flush()?;
    Ok(state.written)
}

// ---------------------------------------------------------------------------
// SAFMN super-resolution
// ---------------------------------------------------------------------------

/// Safe wrapper for the SAFMN whole-image super-resolution engine.
pub struct CrispSafmnSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispSafmnSr {}

impl CrispSafmnSr {
    /// Load a SAFMN GGUF model.  `n_threads = 0` → auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_safmn_sr_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Upscale factor (2 or 4).
    pub fn scale(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_safmn_sr_scale(self.ctx) }
    }

    /// Super-resolve an RGB image (H×W×3, row-major uint8).
    /// Returns `(pixels, out_w, out_h)` or `None` on failure.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_w: i32 = 0;
        let mut out_h: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_safmn_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                0,
                0,
                &mut out_ptr,
                &mut out_w,
                &mut out_h,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (out_w as usize) * (out_h as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_safmn_sr_free_image(out_ptr) };
        Some((data, out_w, out_h))
    }
}

impl Drop for CrispSafmnSr {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_safmn_sr_free(self.ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// Real-ESRGAN Super-Resolution
// ---------------------------------------------------------------------------

/// Safe wrapper for the Real-ESRGAN whole-image super-resolution engine.
pub struct CrispEsrganSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispEsrganSr {}

impl CrispEsrganSr {
    /// Load a Real-ESRGAN GGUF model.  `n_threads = 0` → auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_esrgan_sr_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Upscale factor (e.g. 4).
    pub fn scale(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_esrgan_sr_scale(self.ctx) }
    }

    /// Super-resolve an RGB image (H×W×3, row-major uint8).
    /// Returns `(pixels, out_w, out_h)` or `None` on failure.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_w: i32 = 0;
        let mut out_h: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_esrgan_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                0,
                0,
                &mut out_ptr,
                &mut out_w,
                &mut out_h,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (out_w as usize) * (out_h as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_esrgan_sr_free_image(out_ptr) };
        Some((data, out_w, out_h))
    }
}

impl Drop for CrispEsrganSr {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_esrgan_sr_free(self.ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// SwinIR Super-Resolution
// ---------------------------------------------------------------------------

/// Safe wrapper for the SwinIR whole-image super-resolution engine.
pub struct CrispSwinirSr {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispSwinirSr {}

impl CrispSwinirSr {
    /// Load a SwinIR GGUF model.  `n_threads = 0` → auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_swinir_sr_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Upscale factor (2, 3, or 4).
    pub fn scale(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_swinir_sr_scale(self.ctx) }
    }

    /// Super-resolve an RGB image (H×W×3, row-major uint8).
    /// `tile_size` and `tile_overlap` may be 0 for defaults.
    /// Returns `(pixels, out_w, out_h)` or `None` on failure.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        tile_size: i32,
        tile_overlap: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_w: i32 = 0;
        let mut out_h: i32 = 0;
        let rc = unsafe {
            crispembed_sys::crispembed_swinir_sr_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                tile_size,
                tile_overlap,
                &mut out_ptr,
                &mut out_w,
                &mut out_h,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (out_w as usize) * (out_h as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_swinir_sr_free_image(out_ptr) };
        Some((data, out_w, out_h))
    }
}

impl Drop for CrispSwinirSr {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_swinir_sr_free(self.ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// SCUNet Image Denoising
// ---------------------------------------------------------------------------

/// Safe wrapper for the SCUNet image denoising engine.
pub struct CrispScunet {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispScunet {}

impl CrispScunet {
    /// Load a SCUNet GGUF model.  `n_threads = 0` → auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_scunet_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Denoise an RGB image (H×W×3, row-major uint8).
    /// Returns `(pixels, width, height)` or `None` on failure.
    /// Output has the same dimensions as input.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let rc = unsafe {
            crispembed_sys::crispembed_scunet_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                &mut out_ptr,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (width as usize) * (height as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_scunet_free_image(out_ptr) };
        Some((data, width, height))
    }
}

impl Drop for CrispScunet {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_scunet_free(self.ctx) };
        }
    }
}

/// Safe wrapper for the InstructIR all-in-one image restoration engine.
pub struct CrispInstructIR {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispInstructIR {}

impl CrispInstructIR {
    /// Load an InstructIR GGUF model.  `n_threads = 0` → auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_instructir_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Return the number of supported tasks (7).
    pub fn n_tasks(&self) -> i32 {
        unsafe { crispembed_sys::crispembed_instructir_n_tasks(self.ctx) }
    }

    /// Restore an RGB image (H×W×3, row-major uint8) with the given task.
    /// Returns `(pixels, width, height)` or `None` on failure.
    /// Output has the same dimensions as input.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        task: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let rc = unsafe {
            crispembed_sys::crispembed_instructir_process(
                self.ctx,
                task,
                pixels.as_ptr(),
                width,
                height,
                &mut out_ptr,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (width as usize) * (height as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_instructir_free_image(out_ptr) };
        Some((data, width, height))
    }
}

impl Drop for CrispInstructIR {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_instructir_free(self.ctx) };
        }
    }
}

// ---------------------------------------------------------------------------
// AdaIR All-in-One Image Restoration
// ---------------------------------------------------------------------------

/// Safe wrapper for the AdaIR all-in-one image restoration engine.
pub struct CrispAdaIR {
    ctx: *mut std::ffi::c_void,
}

unsafe impl Send for CrispAdaIR {}

impl CrispAdaIR {
    /// Load an AdaIR GGUF model.  `n_threads = 0` -> auto.
    pub fn new(model_path: impl AsRef<Path>, n_threads: i32) -> Option<Self> {
        let c_path = CString::new(model_path.as_ref().to_str()?).ok()?;
        let ctx = unsafe { crispembed_sys::crispembed_adair_init(c_path.as_ptr(), n_threads) };
        if ctx.is_null() {
            None
        } else {
            Some(Self { ctx })
        }
    }

    /// Restore an RGB image (H*W*3, row-major uint8).
    /// Returns `(pixels, width, height)` or `None` on failure.
    /// Output has the same dimensions as input.
    pub fn process(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
    ) -> Option<(Vec<u8>, i32, i32)> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let rc = unsafe {
            crispembed_sys::crispembed_adair_process(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                &mut out_ptr,
            )
        };
        if rc != 0 || out_ptr.is_null() {
            return None;
        }
        let n = (width as usize) * (height as usize) * 3;
        let data = unsafe { std::slice::from_raw_parts(out_ptr, n) }.to_vec();
        unsafe { crispembed_sys::crispembed_adair_free_image(out_ptr) };
        Some((data, width, height))
    }
}

impl Drop for CrispAdaIR {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { crispembed_sys::crispembed_adair_free(self.ctx) };
        }
    }
}

// ======================================================================
// Pix2Struct — image-to-text document understanding
// ======================================================================

/// Pix2Struct image-to-text model (variable-resolution ViT + T5 decoder, 282M params).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispPix2Struct` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispPix2Struct;
///
/// let mut p2s = CrispPix2Struct::new("/path/to/pix2struct.gguf", 0).unwrap();
/// let text = p2s.generate(b"...", 800, 600, 256);
/// println!("output: {:?}", text);
/// ```
pub struct CrispPix2Struct {
    ctx: *mut crispembed_sys::Pix2StructContext,
}

// Safety: the underlying C library serialises all mutable access through
// the opaque context pointer; we hold the only reference.
unsafe impl Send for CrispPix2Struct {}

impl CrispPix2Struct {
    /// Load a Pix2Struct GGUF model file.
    ///
    /// - `model_path` — path to the `.gguf` file.
    /// - `n_threads`  — CPU thread count; pass `0` for automatic.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_pix2struct_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!(
                "crispembed_pix2struct_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Generate text from a raw RGB image buffer.
    ///
    /// Uses the first width*height*3 bytes; extra bytes are ignored. Channel count
    /// is never inferred from length. Use [`Self::generate_rgba`] to drop alpha
    /// from RGBA input, including buffers whose length is exactly width*height*4.
    ///
    /// - `image`      — row-major RGB pixel bytes.
    /// - `width`      — image width in pixels.
    /// - `height`     — image height in pixels.
    /// - `max_tokens` — maximum number of tokens to generate.
    ///
    /// Returns the generated text, or `None` on failure.
    /// The returned string is a fresh allocation — no lifetime ties to `self`.
    pub fn generate(
        &mut self,
        image: &[u8],
        width: i32,
        height: i32,
        max_tokens: i32,
    ) -> Option<String> {
        if width <= 0 || height <= 0 {
            return None;
        }
        let rgb_count = width.checked_mul(height)?.checked_mul(3)? as usize;
        if image.len() < rgb_count {
            return None;
        }
        let ptr = unsafe {
            crispembed_sys::crispembed_pix2struct_generate(
                self.ctx,
                image.as_ptr(),
                width,
                height,
                max_tokens,
            )
        };
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .ok()?
            .to_string();
        unsafe { crispembed_sys::crispembed_pix2struct_free_text(ptr) };
        Some(s)
    }

    /// Generate text from RGBA pixels, ignoring alpha without compositing.
    ///
    /// Uses the first width*height*4 bytes and ignores any extras. Invalid
    /// dimensions, native RGB-index overflow or a short buffer return None before
    /// allocation or inference. Token limits and output behavior match [`Self::generate`].
    pub fn generate_rgba(
        &mut self,
        image: &[u8],
        width: i32,
        height: i32,
        max_tokens: i32,
    ) -> Option<String> {
        if width <= 0 || height <= 0 {
            return None;
        }
        let area = width.checked_mul(height)?;
        let rgb_count = area.checked_mul(3)? as usize;
        let rgba_count = (area as usize).checked_mul(4)?;
        if image.len() < rgba_count {
            return None;
        }
        let mut rgb = Vec::with_capacity(rgb_count);
        for pixel in image[..rgba_count].chunks_exact(4) {
            rgb.extend_from_slice(&pixel[..3]);
        }
        self.generate(&rgb, width, height, max_tokens)
    }

    /// Encode image patches to hidden-state embeddings.
    ///
    /// Returns a dense float vector of length `out_dim`, or an empty vector
    /// on failure.
    pub fn encode_patches(&mut self, patches: &[f32], n_patches: i32) -> Vec<f32> {
        let mut out_dim: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_pix2struct_encode_patches(
                self.ctx,
                patches.as_ptr(),
                n_patches,
                &mut out_dim,
            )
        };
        if ptr.is_null() || out_dim <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, out_dim as usize) }.to_vec()
    }

    /// Per-token softmax confidences from the last `generate` call.
    pub fn confidences(&self) -> Vec<f32> {
        let mut n: std::os::raw::c_int = 0;
        let ptr = unsafe { crispembed_sys::crispembed_pix2struct_confidences(self.ctx, &mut n) };
        if ptr.is_null() || n <= 0 {
            return vec![];
        }
        unsafe { std::slice::from_raw_parts(ptr, n as usize) }.to_vec()
    }

    /// Mean softmax confidence from the last `generate` call.
    pub fn mean_confidence(&self) -> f32 {
        unsafe { crispembed_sys::crispembed_pix2struct_mean_confidence(self.ctx) }
    }
}

impl Drop for CrispPix2Struct {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_pix2struct_free(self.ctx) }
    }
}

// ======================================================================
// Granite Vision OCR — LLaVA-Next (OCRBench 852)
// ======================================================================

fn vision_image_len(
    width: i32,
    height: i32,
    channels: i32,
    rgb_intermediate: bool,
) -> Option<usize> {
    if width <= 0 || height <= 0 || !matches!(channels, 1 | 3 | 4) {
        return None;
    }
    let area = width.checked_mul(height)?;
    let count = area.checked_mul(channels)?;
    if rgb_intermediate {
        area.checked_mul(3)?;
    }
    Some(count as usize)
}

/// Granite Vision OCR model (SigLIP ViT + Granite-3.1-2B decoder).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispGraniteVision` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispGraniteVision;
///
/// let mut gv = CrispGraniteVision::new("/path/to/granite-vision.gguf", 0).unwrap();
/// let text = gv.recognize(b"...", 800, 600, 3, None);
/// println!("output: {:?}", text);
/// ```
pub struct CrispGraniteVision {
    ctx: *mut crispembed_sys::GraniteVisionContext,
}

unsafe impl Send for CrispGraniteVision {}

impl CrispGraniteVision {
    /// Load a Granite Vision GGUF model file.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx =
            unsafe { crispembed_sys::crispembed_granite_vision_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!(
                "crispembed_granite_vision_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Recognize text from raw pixel bytes.
    ///
    /// - `pixels`   — row-major grayscale/RGB/RGBA bytes, at least width*height*channels.
    ///                Extra bytes are ignored.
    /// - `width`    — image width in pixels.
    /// - `height`   — image height in pixels.
    /// - `channels` — 1 (grayscale), 3 (RGB) or 4 (RGBA).
    /// - `prompt`   — optional prompt; `None` for default OCR prompt.
    ///
    /// Invalid dimensions, unsupported channels, or short buffers return `None` before native code.
    pub fn recognize(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
        prompt: Option<&str>,
    ) -> Option<String> {
        if pixels.len() < vision_image_len(width, height, channels, false)? {
            return None;
        }
        let prompt_c = prompt.map(|p| CString::new(p).ok()).flatten();
        let prompt_ptr = prompt_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let mut out_len: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_granite_vision_recognize(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                channels,
                prompt_ptr,
                &mut out_len,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(ptr) }.to_str().ok()?.to_string())
    }
}

impl Drop for CrispGraniteVision {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_granite_vision_free(self.ctx) }
    }
}

// ======================================================================
// LightOnOCR — Pixtral ViT + Qwen3 decoder
// ======================================================================

/// LightOnOCR model (Pixtral ViT + Qwen3 decoder, 2-1B).
///
/// Not `Sync` — do not share between threads. Each thread should hold its
/// own `CrispLightOnOcr` instance. `Send`-safe: you can move it across threads.
///
/// # Example
///
/// ```no_run
/// use crispembed::CrispLightOnOcr;
///
/// let mut locr = CrispLightOnOcr::new("/path/to/lightonocr.gguf", 0).unwrap();
/// let text = locr.recognize(b"...", 800, 600, 3);
/// println!("output: {:?}", text);
/// ```
pub struct CrispLightOnOcr {
    ctx: *mut crispembed_sys::LightOnOcrContext,
}

unsafe impl Send for CrispLightOnOcr {}

impl CrispLightOnOcr {
    /// Load a LightOnOCR GGUF model file.
    pub fn new(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| format!("invalid path: {e}"))?;
        let ctx = unsafe { crispembed_sys::crispembed_lightonocr_init(path.as_ptr(), n_threads) };
        if ctx.is_null() {
            return Err(format!(
                "crispembed_lightonocr_init failed for '{model_path}'"
            ));
        }
        Ok(Self { ctx })
    }

    /// Recognize text from raw pixel bytes.
    ///
    /// - `pixels`   — row-major grayscale/RGB/RGBA bytes, at least width*height*channels.
    ///                Extra bytes are ignored.
    /// - `width`    — image width in pixels.
    /// - `height`   — image height in pixels.
    /// - `channels` — 1 (grayscale), 3 (RGB) or 4 (RGBA).
    ///
    /// Invalid dimensions, unsupported channels, or short buffers return `None` before native code.
    pub fn recognize(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
    ) -> Option<String> {
        if pixels.len() < vision_image_len(width, height, channels, true)? {
            return None;
        }
        let mut out_len: i32 = 0;
        let ptr = unsafe {
            crispembed_sys::crispembed_lightonocr_recognize(
                self.ctx,
                pixels.as_ptr(),
                width,
                height,
                channels,
                &mut out_len,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(ptr) }.to_str().ok()?.to_string())
    }
}

impl Drop for CrispLightOnOcr {
    fn drop(&mut self) {
        unsafe { crispembed_sys::crispembed_lightonocr_free(self.ctx) }
    }
}

#[cfg(feature = "arabic")]
mod arabic;
#[cfg(feature = "arabic")]
pub use arabic::{Arabic, Arabic as CrispNLP, ArabicOptions, ArabicOptions as NlpOptions};
