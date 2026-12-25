//! Add vowel points and accents to text (native Nakdimon and Ichkil ports).
use crate::CrispEmbed;
use crispembed_sys as ffi;
use std::ffi::{CStr, CString};
use std::ops::Range;

/// One letter that the model labelled, with the marks after it.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkedLetter {
    /// Bytes in the input.
    pub input: Range<usize>,
    /// Bytes in [`MarkedText::text`].
    pub output: Range<usize>,
    /// Not calibrated.
    pub probability: f32,
    /// Number of marks that were added.
    pub added: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkedText {
    pub text: String,
    pub letters: Vec<MarkedLetter>,
}

/// Adds marks to Hebrew or Arabic text; which of them depends on the model. The
/// letters never change: without the added marks, the result is the input.
///
/// ```no_run
/// use crispembed::Diacritizer;
/// let mut marks = Diacritizer::new("ichkil-q8_0.gguf", 2).unwrap();
/// println!("{}", marks.restore("ذهب الولد إلى المدرسة", false).unwrap().text);
/// ```
pub struct Diacritizer {
    ctx: *mut ffi::CrispembedDiacritizer,
}

// The context is only used through `&mut self`, or for its constant language.
unsafe impl Send for Diacritizer {}

impl Diacritizer {
    /// `model` is a GGUF file from `models/convert-diacritizer-to-gguf.py`.
    pub fn new(model: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(CrispEmbed::resolve_model(model, None)?)
            .map_err(|_| "model path contains NUL")?;
        let mut error = [0u8; 256];
        let ctx = unsafe {
            ffi::crispembed_diacritizer_open(
                path.as_ptr(),
                n_threads,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if ctx.is_null() {
            let text = CStr::from_bytes_until_nul(&error).unwrap_or_default();
            return Err(text.to_string_lossy().into_owned());
        }
        Ok(Self { ctx })
    }

    /// ISO 639 code, such as `he`.
    pub fn language(&self) -> String {
        let code = unsafe { CStr::from_ptr(ffi::crispembed_diacritizer_language(self.ctx)) };
        code.to_string_lossy().into_owned()
    }

    /// Add marks. Marks that are there stay, and the new ones agree with them;
    /// with `skip_marked_words`, words that have some are left as they are.
    pub fn restore(&mut self, text: &str, skip_marked_words: bool) -> Result<MarkedText, String> {
        let mut raw = ffi::CrispembedDiacritizerResult {
            text: std::ptr::null_mut(),
            text_length: 0,
            letters: std::ptr::null_mut(),
            letter_count: 0,
        };
        // Greek as it is printed: grave accents, one accent in a word, NFC.
        let greek = if self.language().starts_with("grc") {
            2
        } else {
            0
        };
        let status = unsafe {
            ffi::crispembed_diacritizer_restore(
                self.ctx,
                text.as_ptr().cast(),
                text.len(),
                u32::from(skip_marked_words) | greek,
                &mut raw,
            )
        };
        let result = if status != 0 || raw.text.is_null() {
            Err(format!("the diacritizer failed (status {status})"))
        } else {
            let bytes =
                unsafe { std::slice::from_raw_parts(raw.text.cast::<u8>(), raw.text_length) };
            let letters = if raw.letters.is_null() {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(raw.letters, raw.letter_count) }
            };
            let range = |from: u32, length: u32| from as usize..(from as usize + length as usize);
            String::from_utf8(bytes.to_vec())
                .map_err(|e| e.to_string())
                .map(|text| MarkedText {
                    text,
                    letters: letters
                        .iter()
                        .map(|l| MarkedLetter {
                            input: range(l.input_offset, l.input_length),
                            output: range(l.output_offset, l.output_length),
                            probability: l.probability,
                            added: l.added,
                        })
                        .collect(),
                })
        };
        unsafe { ffi::crispembed_diacritizer_result_free(&mut raw) };
        result
    }
}

impl Drop for Diacritizer {
    fn drop(&mut self) {
        unsafe { ffi::crispembed_diacritizer_close(self.ctx) };
    }
}
