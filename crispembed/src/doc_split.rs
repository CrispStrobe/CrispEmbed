//! Split an ordered stack of pages into documents (native PageCleave port).
use crate::CrispEmbed;
use crispembed_sys as ffi;
use std::ffi::{CStr, CString};

/// Side of a prepared page square, in pixels.
pub const PAGE_SIZE: usize = ffi::CRISPEMBED_DOC_SPLIT_PAGE_SIZE;
/// Bytes of one prepared page square.
pub const SQUARE_BYTES: usize = PAGE_SIZE * PAGE_SIZE;

/// One document. Page numbers start at 1 and both ends are included.
pub use crispembed_sys::CrispembedDocSplitDocument as SplitDocument;

pub(crate) fn error(ctx: *const ffi::CrispembedDocSplitContext) -> String {
    let p = unsafe { ffi::crispembed_doc_split_error(ctx) };
    if p.is_null() {
        "document splitting failed".into()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// `None` selects the model's threshold, which the C ABI spells as a negative cut.
pub(crate) fn checked_cut(cut: Option<f64>) -> Result<f64, String> {
    match cut {
        None => Ok(-1.0),
        Some(c) if (0.0..=1.0).contains(&c) => Ok(c),
        Some(c) => Err(format!("cut must be between 0 and 1, got {c}")),
    }
}

/// # Safety
/// `ptr` must be null or point to `n` documents.
pub(crate) unsafe fn copy(ptr: *const SplitDocument, n: i32) -> Vec<SplitDocument> {
    if ptr.is_null() || n <= 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(ptr, n as usize).to_vec()
}

/// Finds where each document starts in one ordered stack of pages.
///
/// ```no_run
/// use crispembed::DocSplitter;
/// let mut splitter = DocSplitter::new("pagecleave").unwrap();
/// let mut squares = Vec::new();
/// for page in ["p1.png", "p2.png"] {
///     squares.extend(DocSplitter::prepare_file(page).unwrap());
/// }
/// let documents = splitter.split(&["text 1", "text 2"], Some(&squares), None).unwrap();
/// ```
pub struct DocSplitter {
    ctx: *mut ffi::CrispembedDocSplitContext,
}

// The context holds plain data and is only used through `&mut self`/`&self`
// methods that do not touch thread-local state.
unsafe impl Send for DocSplitter {}

impl DocSplitter {
    /// `model` is the registry name `"pagecleave"`, the upstream `tiny.json` or
    /// its GGUF conversion.
    pub fn new(model: &str) -> Result<Self, String> {
        Self::new_with_download(model, None)
    }

    pub fn new_with_download(model: &str, auto_download: Option<bool>) -> Result<Self, String> {
        let path = CString::new(CrispEmbed::resolve_model(model, auto_download)?)
            .map_err(|_| "model path contains NUL")?;
        let ctx = unsafe { ffi::crispembed_doc_split_init(path.as_ptr()) };
        if ctx.is_null() {
            return Err(error(std::ptr::null()));
        }
        Ok(Self { ctx })
    }

    /// Probability threshold stored in the model.
    pub fn default_cut(&self) -> f64 {
        unsafe { ffi::crispembed_doc_split_default_cut(self.ctx) }
    }

    /// Reduce tightly packed 8-bit pixels (1 to 4 channels) to one square.
    pub fn prepare(
        pixels: &[u8],
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<Vec<u8>, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(channels));
        let max = i32::MAX as usize;
        if !(1..=4).contains(&channels)
            || width == 0
            || height == 0
            || width > max
            || height > max
            || expected != Some(pixels.len())
        {
            return Err("invalid page image dimensions or byte length".into());
        }
        let mut square = vec![0u8; SQUARE_BYTES];
        let ok = unsafe {
            ffi::crispembed_doc_split_prepare_page(
                pixels.as_ptr(),
                width as i32,
                height as i32,
                channels as i32,
                square.as_mut_ptr(),
            )
        };
        if ok == 0 {
            return Err("invalid page image".into());
        }
        Ok(square)
    }

    /// Reduce an image file to one square.
    pub fn prepare_file(path: &str) -> Result<Vec<u8>, String> {
        let raw = CString::new(path).map_err(|_| "image path contains NUL")?;
        let mut square = vec![0u8; SQUARE_BYTES];
        if unsafe { ffi::crispembed_doc_split_prepare_file(raw.as_ptr(), square.as_mut_ptr()) } == 0
        {
            return Err(format!("cannot read page image: {path}"));
        }
        Ok(square)
    }

    /// Split the pages. `squares` holds one prepared square per page in one
    /// buffer; `None` uses text only, which is much less accurate. A lower `cut`
    /// finds more documents; `None` uses the model's threshold.
    pub fn split<T: AsRef<str>>(
        &mut self,
        texts: &[T],
        squares: Option<&[u8]>,
        cut: Option<f64>,
    ) -> Result<Vec<SplitDocument>, String> {
        let cut = checked_cut(cut)?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let n = i32::try_from(texts.len()).map_err(|_| "too many pages")?;
        if squares.is_some_and(|s| Some(s.len()) != texts.len().checked_mul(SQUARE_BYTES)) {
            return Err("squares must hold one prepared square per page".into());
        }
        let owned: Vec<CString> = texts
            .iter()
            .map(|t| CString::new(t.as_ref().replace('\0', " ")).expect("NUL replaced"))
            .collect();
        let pointers: Vec<_> = owned.iter().map(|t| t.as_ptr()).collect();
        let mut count = 0;
        let found = unsafe {
            ffi::crispembed_doc_split_run(
                self.ctx,
                pointers.as_ptr(),
                squares.map_or(std::ptr::null(), |s| s.as_ptr()),
                n,
                cut,
                &mut count,
            )
        };
        if found.is_null() {
            return Err(error(self.ctx));
        }
        Ok(unsafe { copy(found, count) })
    }

    /// Per page, the probability from the last [`Self::split`] that it starts a
    /// document.
    pub fn probabilities(&self) -> Vec<f64> {
        let mut n = 0;
        let ptr = unsafe { ffi::crispembed_doc_split_probabilities(self.ctx, &mut n) };
        if ptr.is_null() || n <= 0 {
            return Vec::new();
        }
        unsafe { std::slice::from_raw_parts(ptr, n as usize) }.to_vec()
    }
}

impl Drop for DocSplitter {
    fn drop(&mut self) {
        unsafe { ffi::crispembed_doc_split_free(self.ctx) };
    }
}
