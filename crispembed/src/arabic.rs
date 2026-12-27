use crispembed_sys as sys;
use std::ffi::{c_char, c_void, CStr, CString};

/// Local resource paths. Leave unused paths empty.
#[derive(Default)]
pub struct ArabicOptions<'a> {
    pub model: &'a str,
    pub manifest: &'a str,
    pub sha256: &'a str,
    pub diacritizer: &'a str,
    pub encoder: &'a str,
    pub ner: &'a str,
}

pub struct Arabic(*mut c_void);

fn message(buf: &[c_char; 1024]) -> String {
    // Native errors are NUL-terminated for every nonzero capacity.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

impl Arabic {
    pub fn new(o: ArabicOptions<'_>, threads: i32) -> Result<Self, String> {
        Self::for_language("ar", o, threads)
    }

    /// Initialize a local ar, he, la, grc or fa pipeline.
    pub fn for_language(language: &str, o: ArabicOptions<'_>, threads: i32) -> Result<Self, String> {
        let language = CString::new(language).map_err(|e| e.to_string())?;
        let p = [
            o.model,
            o.manifest,
            o.sha256,
            o.diacritizer,
            o.encoder,
            o.ner,
        ]
        .iter()
        .map(|s| CString::new(*s))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
        let mut err = [0; 1024];
        let ctx = unsafe {
            sys::crispembed_nlp_init(
                language.as_ptr(),
                p[0].as_ptr(),
                p[1].as_ptr(),
                p[2].as_ptr(),
                p[3].as_ptr(),
                p[4].as_ptr(),
                p[5].as_ptr(),
                threads,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ctx.is_null() {
            Err(message(&err))
        } else {
            Ok(Self(ctx))
        }
    }

    /// JSON document. Source offsets count UTF-8 bytes.
    pub fn process(&mut self, text: &str) -> Result<String, String> {
        let input = CString::new(text).map_err(|e| e.to_string())?;
        let mut err = [0; 1024];
        let result = unsafe {
            sys::crispembed_arabic_process(self.0, input.as_ptr(), err.as_mut_ptr(), err.len())
        };
        if result.is_null() {
            return Err(message(&err));
        }
        // Copy before another call can overwrite the context's buffer.
        unsafe { CStr::from_ptr(result) }
            .to_str()
            .map(String::from)
            .map_err(|e| e.to_string())
    }
}
impl Drop for Arabic {
    fn drop(&mut self) {
        unsafe { sys::crispembed_arabic_free(self.0) }
    }
}
