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

/// A word as the model read it.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkedWord {
    /// With its marks.
    pub text: String,
    /// Bytes in the input.
    pub input: Range<usize>,
    /// Bytes in [`MarkedWords::text`].
    pub output: Range<usize>,
    /// Probability of the choice where the model is least sure.
    pub certainty: f32,
    /// Other readings of a doubtful word, the likeliest first.
    pub readings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkedWords {
    pub text: String,
    pub words: Vec<MarkedWord>,
}

/// Adds marks to Hebrew, Arabic or Ancient Greek text; which of them depends on the model. The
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

    fn flags(&self, skip_marked_words: bool) -> u32 {
        // Greek as it is printed: grave accents, one accent in a word, NFC.
        let greek = if self.language().starts_with("grc") {
            2
        } else {
            0
        };
        u32::from(skip_marked_words) | greek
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
        let flags = self.flags(skip_marked_words);
        let status = unsafe {
            ffi::crispembed_diacritizer_restore(
                self.ctx,
                text.as_ptr().cast(),
                text.len(),
                flags,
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

    /// Like [`Self::restore`], but tells of each word how sure the model is.
    /// Words below `doubtful`, for which 0.8 is a good value, get up to
    /// `max_readings` other readings.
    pub fn read_words(
        &mut self,
        text: &str,
        skip_marked_words: bool,
        doubtful: f32,
        max_readings: u32,
    ) -> Result<MarkedWords, String> {
        // Null pointers and zeros are a valid empty result.
        let mut raw: ffi::CrispembedDiacritizerWords = unsafe { std::mem::zeroed() };
        let flags = self.flags(skip_marked_words);
        let status = unsafe {
            ffi::crispembed_diacritizer_read_words(
                self.ctx,
                text.as_ptr().cast(),
                text.len(),
                flags,
                doubtful,
                max_readings,
                &mut raw,
            )
        };
        let result = if status != 0 || raw.marked.text.is_null() || raw.readings.is_null() {
            Err(format!("the diacritizer failed (status {status})"))
        } else {
            let bytes = unsafe {
                std::slice::from_raw_parts(raw.marked.text.cast::<u8>(), raw.marked.text_length)
            };
            let others = unsafe {
                std::slice::from_raw_parts(raw.readings.cast::<u8>(), raw.readings_length)
            };
            let words = if raw.words.is_null() {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(raw.words, raw.word_count) }
            };
            let range = |from: u32, length: u32| from as usize..(from as usize + length as usize);
            String::from_utf8(bytes.to_vec())
                .map_err(|e| e.to_string())
                .map(|text| {
                    let words = words
                        .iter()
                        .map(|w| MarkedWord {
                            text: text[range(w.output_offset, w.output_length)].to_owned(),
                            input: range(w.input_offset, w.input_length),
                            output: range(w.output_offset, w.output_length),
                            certainty: w.certainty,
                            readings: others[w.reading_offset as usize..]
                                .split(|&b| b == 0)
                                .take(w.reading_count as usize)
                                .map(|r| String::from_utf8_lossy(r).into_owned())
                                .collect(),
                        })
                        .collect();
                    MarkedWords { text, words }
                })
        };
        unsafe { ffi::crispembed_diacritizer_words_free(&mut raw) };
        result
    }
}

impl Drop for Diacritizer {
    fn drop(&mut self) {
        unsafe { ffi::crispembed_diacritizer_close(self.ctx) };
    }
}
