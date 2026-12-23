//! # crispembed-ocr-wasm
//!
//! Rust wasm-bindgen wrapper for the CrispEmbed OCR WASM module.
//!
//! This crate provides a safe Rust API that calls into the pre-compiled
//! Emscripten WASM module (`crispembed_ocr.js` + `.wasm`). It must be
//! loaded alongside the Emscripten module in the browser.
//!
//! ## Usage from Rust (wasm-pack)
//!
//! ```rust,ignore
//! use crispembed_ocr_wasm::{OcrRecognizer, OcrPipelineResult};
//!
//! let ocr = OcrRecognizer::new("/model.gguf", 1).await?;
//! let result = ocr.recognize_rgba(&pixels, width, height)?;
//! println!("{} (confidence: {})", result.text, result.confidence);
//! ocr.free();
//! ```
//!
//! ## Usage from JS (via wasm-pack)
//!
//! ```js
//! import { OcrRecognizer } from 'crispembed-ocr-wasm';
//! const ocr = await OcrRecognizer.new('/model.gguf', 1);
//! const result = ocr.recognize_rgba(pixelData, 640, 480);
//! console.log(result.text, result.confidence);
//! ocr.free();
//! ```

use serde::Serialize;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// JS imports — bindings to the Emscripten module's exported C functions.
// These assume the CrispEmbedOCR module is already initialized and the
// functions are available as globals (via Module._wasm_ocr_*).
// ---------------------------------------------------------------------------

#[wasm_bindgen]
extern "C" {
    /// The Emscripten module object (set by the JS bootstrap).
    #[wasm_bindgen(js_namespace = ["globalThis"], js_name = "_crispembed_module")]
    static MODULE: JsValue;
}

/// Call a C function via Module.ccall.
fn ccall(name: &str, ret_type: &str, arg_types: &[&str], args: &[JsValue]) -> JsValue {
    let module: &JsValue = &MODULE;
    let ccall_fn = js_sys::Reflect::get(module, &"ccall".into()).unwrap();
    let ccall_fn: js_sys::Function = ccall_fn.into();

    let arg_types_arr = js_sys::Array::new();
    for t in arg_types {
        arg_types_arr.push(&JsValue::from_str(t));
    }
    let args_arr = js_sys::Array::new();
    for a in args {
        args_arr.push(a);
    }

    let call_args = js_sys::Array::of4(
        &JsValue::from_str(name),
        &JsValue::from_str(ret_type),
        &arg_types_arr.into(),
        &args_arr.into(),
    );
    ccall_fn.apply(module, &call_args).unwrap_or(JsValue::NULL)
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Result from single-model OCR recognition.
#[derive(Serialize)]
#[wasm_bindgen]
pub struct OcrResult {
    #[wasm_bindgen(getter_with_clone)]
    pub text: String,
    pub confidence: f64,
}

/// Result region from pipeline OCR.
#[derive(Serialize)]
#[wasm_bindgen]
pub struct OcrRegion {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub confidence: f64,
    #[wasm_bindgen(getter_with_clone)]
    pub text: String,
}

/// Pipeline result with full text and per-region details.
#[derive(Serialize)]
#[wasm_bindgen]
pub struct OcrPipelineResult {
    #[wasm_bindgen(getter_with_clone)]
    pub text: String,
    pub confidence: f64,
    pub n_regions: u32,
    #[wasm_bindgen(getter_with_clone)]
    pub regions_json: String,
}

/// Single-model OCR recognizer (TrOCR / pix2tex).
///
/// Wraps `wasm_ocr_init` / `wasm_ocr_recognize_copy` / `wasm_ocr_free`.
#[wasm_bindgen]
pub struct OcrRecognizer {
    ctx_ptr: u32,
}

#[wasm_bindgen]
impl OcrRecognizer {
    /// Initialize from a GGUF model already in MEMFS.
    #[wasm_bindgen(constructor)]
    pub fn new(model_path: &str, n_threads: u32) -> Result<OcrRecognizer, JsError> {
        let ptr = ccall(
            "wasm_ocr_init",
            "number",
            &["string", "number"],
            &[JsValue::from_str(model_path), JsValue::from(n_threads)],
        );
        let ctx_ptr = ptr.as_f64().unwrap_or(0.0) as u32;
        if ctx_ptr == 0 {
            return Err(JsError::new("wasm_ocr_init failed"));
        }
        Ok(OcrRecognizer { ctx_ptr })
    }

    /// Recognize text from RGBA pixel bytes.
    pub fn recognize_rgba(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<OcrResult, JsError> {
        // Allocate WASM memory and copy pixels
        let module: &JsValue = &MODULE;
        let malloc_fn: js_sys::Function = js_sys::Reflect::get(module, &"_malloc".into())
            .map_err(|e| JsError::new(&format!("module lookup failed: {e:?}")))?
            .into();
        let free_fn: js_sys::Function = js_sys::Reflect::get(module, &"_free".into())
            .map_err(|e| JsError::new(&format!("module lookup failed: {e:?}")))?
            .into();

        let n_bytes = pixels.len();
        let pixel_ptr = malloc_fn
            .call1(module, &JsValue::from(n_bytes))
            .map_err(|e| JsError::new(&format!("malloc failed: {:?}", e)))?
            .as_f64()
            .unwrap_or(0.0) as u32;

        let len_ptr = malloc_fn
            .call1(module, &JsValue::from(4u32))
            .map_err(|e| JsError::new(&format!("malloc failed: {:?}", e)))?
            .as_f64()
            .unwrap_or(0.0) as u32;

        // Copy pixels into WASM heap via HEAPU8.set
        let heapu8 = js_sys::Reflect::get(module, &"HEAPU8".into())
            .map_err(|e| JsError::new(&format!("module lookup failed: {e:?}")))?;
        let heapu8: js_sys::Uint8Array = heapu8.into();
        let js_pixels = js_sys::Uint8Array::from(pixels);
        heapu8.set(&js_pixels, pixel_ptr);

        // Call recognize
        let str_ptr = ccall(
            "wasm_ocr_recognize_copy",
            "number",
            &["number", "number", "number", "number", "number", "number"],
            &[
                JsValue::from(self.ctx_ptr),
                JsValue::from(pixel_ptr),
                JsValue::from(width),
                JsValue::from(height),
                JsValue::from(4u32),
                JsValue::from(len_ptr),
            ],
        )
        .as_f64()
        .unwrap_or(0.0) as u32;

        // Read result
        let text = if str_ptr != 0 {
            let t = ccall(
                "UTF8ToString",
                "string",
                &["number"],
                &[JsValue::from(str_ptr)],
            );
            let _ = free_fn.call1(module, &JsValue::from(str_ptr));
            t.as_string().unwrap_or_default()
        } else {
            String::new()
        };

        let confidence = ccall(
            "wasm_ocr_mean_confidence",
            "number",
            &["number"],
            &[JsValue::from(self.ctx_ptr)],
        )
        .as_f64()
        .unwrap_or(0.0);

        // Cleanup
        let _ = free_fn.call1(module, &JsValue::from(pixel_ptr));
        let _ = free_fn.call1(module, &JsValue::from(len_ptr));

        Ok(OcrResult { text, confidence })
    }

    /// Set maximum decode tokens.
    pub fn set_max_tokens(&self, max_tokens: u32) {
        ccall(
            "wasm_ocr_set_max_tokens",
            "",
            &["number", "number"],
            &[JsValue::from(self.ctx_ptr), JsValue::from(max_tokens)],
        );
    }

    /// Get the WASM module version.
    pub fn version(&self) -> String {
        ccall("wasm_ocr_version", "string", &[], &[])
            .as_string()
            .unwrap_or_default()
    }

    /// Free the OCR context.
    pub fn free(self) {
        ccall(
            "wasm_ocr_free",
            "",
            &["number"],
            &[JsValue::from(self.ctx_ptr)],
        );
    }
}

/// Full OCR pipeline (detection + recognition).
///
/// Wraps `wasm_ocr_pipeline_init` / `wasm_ocr_pipeline_run` / `wasm_ocr_pipeline_free`.
#[wasm_bindgen]
pub struct OcrPipeline {
    ctx_ptr: u32,
}

#[wasm_bindgen]
impl OcrPipeline {
    /// Initialize pipeline with detection and recognition models in MEMFS.
    #[wasm_bindgen(constructor)]
    pub fn new(
        det_model_path: &str,
        rec_model_path: &str,
        n_threads: u32,
    ) -> Result<OcrPipeline, JsError> {
        let ptr = ccall(
            "wasm_ocr_pipeline_init",
            "number",
            &["string", "string", "number"],
            &[
                JsValue::from_str(det_model_path),
                JsValue::from_str(rec_model_path),
                JsValue::from(n_threads),
            ],
        );
        let ctx_ptr = ptr.as_f64().unwrap_or(0.0) as u32;
        if ctx_ptr == 0 {
            return Err(JsError::new("wasm_ocr_pipeline_init failed"));
        }
        Ok(OcrPipeline { ctx_ptr })
    }

    /// Run pipeline on an image in MEMFS. Returns JSON array of regions.
    pub fn run(&self, image_path: &str) -> Result<String, JsError> {
        let ptr = ccall(
            "wasm_ocr_pipeline_run",
            "number",
            &["number", "string"],
            &[JsValue::from(self.ctx_ptr), JsValue::from_str(image_path)],
        );
        let str_ptr = ptr.as_f64().unwrap_or(0.0) as u32;
        if str_ptr == 0 {
            return Ok("[]".to_string());
        }
        let json = ccall(
            "UTF8ToString",
            "string",
            &["number"],
            &[JsValue::from(str_ptr)],
        )
        .as_string()
        .unwrap_or_default();

        let module: &JsValue = &MODULE;
        let free_fn: js_sys::Function = js_sys::Reflect::get(module, &"_free".into())
            .unwrap()
            .into();
        let _ = free_fn.call1(module, &JsValue::from(str_ptr));

        Ok(json)
    }

    /// Free the pipeline context.
    pub fn free(self) {
        ccall(
            "wasm_ocr_pipeline_free",
            "",
            &["number"],
            &[JsValue::from(self.ctx_ptr)],
        );
    }
}

/// Scan cleanup (classical preprocessing — no model needed).
#[wasm_bindgen]
pub struct ScanCleanup {
    ctx_ptr: u32,
}

#[wasm_bindgen]
impl ScanCleanup {
    /// Initialize scan cleanup. Pass empty string for classical-only (no NAFNet).
    #[wasm_bindgen(constructor)]
    pub fn new(model_path: &str, n_threads: u32) -> Result<ScanCleanup, JsError> {
        let ptr = ccall(
            "wasm_scan_cleanup_init",
            "number",
            &["string", "number"],
            &[JsValue::from_str(model_path), JsValue::from(n_threads)],
        );
        let ctx_ptr = ptr.as_f64().unwrap_or(0.0) as u32;
        if ctx_ptr == 0 {
            return Err(JsError::new("wasm_scan_cleanup_init failed"));
        }
        Ok(ScanCleanup { ctx_ptr })
    }

    /// Free the cleanup context.
    pub fn free(self) {
        ccall(
            "wasm_scan_cleanup_free",
            "",
            &["number"],
            &[JsValue::from(self.ctx_ptr)],
        );
    }
}

/// Splits an ordered page stack into documents (PageCleave).
#[wasm_bindgen]
pub struct DocSplitter {
    ctx_ptr: u32,
}

#[wasm_bindgen]
impl DocSplitter {
    /// Load a PageCleave JSON or GGUF model from MEMFS.
    #[wasm_bindgen(constructor)]
    pub fn new(model_path: &str) -> Result<DocSplitter, JsError> {
        let ctx_ptr = ccall(
            "wasm_doc_split_init",
            "number",
            &["string"],
            &[JsValue::from_str(model_path)],
        )
        .as_f64()
        .unwrap_or(0.0) as u32;
        if ctx_ptr == 0 {
            return Err(Self::error(0));
        }
        Ok(DocSplitter { ctx_ptr })
    }

    /// Reduce one page (1 to 4 channel bytes) to the 224 x 224 grey square.
    pub fn prepare(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
        channels: u32,
    ) -> Result<Vec<u8>, JsError> {
        if pixels.len() as u64 != width as u64 * height as u64 * channels as u64 {
            return Err(JsError::new("page image size mismatch"));
        }
        let input = heap_copy(pixels);
        let output = heap_copy(&[0u8; 224 * 224]);
        let ok = ccall(
            "wasm_doc_split_prepare",
            "number",
            &["number", "number", "number", "number", "number"],
            &[
                JsValue::from(input),
                JsValue::from(width),
                JsValue::from(height),
                JsValue::from(channels),
                JsValue::from(output),
            ],
        );
        let square = heap().subarray(output, output + 224 * 224).to_vec();
        heap_free(input);
        heap_free(output);
        if ok.as_f64() != Some(1.0) {
            return Err(JsError::new("invalid page image"));
        }
        Ok(square)
    }

    /// Split the pages; returns JSON with `documents` and `probabilities`.
    /// `squares` holds one prepared square per page in one buffer, or is empty
    /// for text only (much less accurate). A negative `cut` uses the model's.
    pub fn split(&self, texts: Vec<String>, squares: &[u8], cut: f64) -> Result<String, JsError> {
        if texts.is_empty() || (!squares.is_empty() && squares.len() != texts.len() * 224 * 224) {
            return Err(JsError::new(
                "one text and one prepared square per page required",
            ));
        }
        let mut joined = Vec::new();
        for text in &texts {
            joined.extend(text.bytes().map(|b| if b == 0 { b' ' } else { b }));
            joined.push(0);
        }
        let text_ptr = heap_copy(&joined);
        let image_ptr = if squares.is_empty() {
            0
        } else {
            heap_copy(squares)
        };
        let ptr = ccall(
            "wasm_doc_split_run",
            "number",
            &["number", "number", "number", "number", "number"],
            &[
                JsValue::from(self.ctx_ptr),
                JsValue::from(text_ptr),
                JsValue::from(image_ptr),
                JsValue::from(texts.len() as u32),
                JsValue::from(cut),
            ],
        )
        .as_f64()
        .unwrap_or(0.0) as u32;
        heap_free(text_ptr);
        if image_ptr != 0 {
            heap_free(image_ptr);
        }
        if ptr == 0 {
            return Err(Self::error(self.ctx_ptr));
        }
        let module: &JsValue = &MODULE;
        let to_string: js_sys::Function = js_sys::Reflect::get(module, &"UTF8ToString".into())
            .unwrap()
            .into();
        let json = to_string
            .call1(module, &JsValue::from(ptr))
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_default();
        heap_free(ptr);
        Ok(json)
    }

    /// Free the splitter.
    pub fn free(self) {
        ccall(
            "wasm_doc_split_free",
            "",
            &["number"],
            &[JsValue::from(self.ctx_ptr)],
        );
    }

    fn error(ctx: u32) -> JsError {
        let text = ccall(
            "wasm_doc_split_error",
            "string",
            &["number"],
            &[JsValue::from(ctx)],
        );
        JsError::new(
            &text
                .as_string()
                .unwrap_or_else(|| "document splitting failed".into()),
        )
    }
}

fn heap() -> js_sys::Uint8Array {
    let module: &JsValue = &MODULE;
    js_sys::Reflect::get(module, &"HEAPU8".into())
        .unwrap()
        .into()
}

/// Copy bytes into a new Emscripten heap allocation.
fn heap_copy(bytes: &[u8]) -> u32 {
    let module: &JsValue = &MODULE;
    let malloc: js_sys::Function = js_sys::Reflect::get(module, &"_malloc".into())
        .unwrap()
        .into();
    let ptr = malloc
        .call1(module, &JsValue::from(bytes.len() as u32))
        .unwrap()
        .as_f64()
        .unwrap_or(0.0) as u32;
    // Allocation can grow memory, so read the heap view afterwards.
    heap().set(&js_sys::Uint8Array::from(bytes), ptr);
    ptr
}

fn heap_free(ptr: u32) {
    let module: &JsValue = &MODULE;
    let free: js_sys::Function = js_sys::Reflect::get(module, &"_free".into())
        .unwrap()
        .into();
    let _ = free.call1(module, &JsValue::from(ptr));
}
