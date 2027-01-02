//! Options and results of [`CrispEmbed::align_words`](crate::CrispEmbed::align_words).

use std::ffi::{c_char, c_int, CString};

/// Which aligner extracts the links.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordAlignMethod {
    /// The method the GGUF was converted for, else SimAlign.
    #[default]
    Auto,
    /// awesome-align: bidirectional probabilities over raw dot products. Made
    /// for its fine-tuned mBERT checkpoints.
    Awesome,
    /// SimAlign: matching on cosine similarity. Works with any multilingual
    /// encoder.
    SimAlign,
}

/// awesome-align's probability function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordAlignExtraction {
    #[default]
    Softmax,
    Entmax15,
}

/// SimAlign's matching method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordAlignMatching {
    /// Use the model's policy, falling back to itermax.
    #[default]
    Auto = -1,
    /// Mutual argmax: highest precision.
    Inter,
    /// Mutual argmax plus one damped round: balanced.
    Itermax,
    /// Maximum-weight matching: highest recall.
    Mwmf,
    /// Argmax per source token.
    Fwd,
    /// Argmax per target token.
    Rev,
}

/// Defaults follow the model's layer and matching policy, with softmax threshold 0.001.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordAlignOptions {
    pub method: WordAlignMethod,
    /// Hidden state to align on; `None` = the GGUF's layer, else 8 or the last.
    pub layer: Option<u32>,
    /// awesome-align only.
    pub extraction: WordAlignExtraction,
    /// awesome-align with softmax: minimum probability in both directions.
    pub softmax_threshold: f32,
    /// SimAlign only.
    pub matching: WordAlignMatching,
    /// SimAlign only: match averaged word vectors instead of subwords.
    pub average_words: bool,
    /// SimAlign only: penalty for links far from the diagonal, 0 to 1.
    pub distortion: f32,
    /// For paragraphs: divide them at sentence ends that belong together, looked
    /// for in windows of this many subwords (128 is a good value), and align each
    /// part alone. `None` aligns the texts as a whole, like upstream, unless they
    /// are too long for the encoder.
    pub window: Option<u32>,
}

impl Default for WordAlignOptions {
    fn default() -> Self {
        let c = unsafe { crispembed_sys::crispembed_word_align_default_params() };
        Self {
            method: WordAlignMethod::default(),
            layer: None,
            extraction: WordAlignExtraction::default(),
            softmax_threshold: c.softmax_threshold,
            matching: WordAlignMatching::default(),
            average_words: c.average_words != 0,
            distortion: c.distortion,
            window: None,
        }
    }
}

impl WordAlignOptions {
    pub(crate) fn to_c(self) -> Result<crispembed_sys::CrispembedWordAlignParams, String> {
        Ok(crispembed_sys::CrispembedWordAlignParams {
            method: self.method as c_int,
            layer: layer_to_c(self.layer)?,
            extraction: self.extraction as c_int,
            softmax_threshold: self.softmax_threshold,
            matching: match self.matching {
                // Older linked libraries return Itermax instead of Auto.
                WordAlignMatching::Auto => unsafe {
                    crispembed_sys::crispembed_word_align_default_params().matching
                },
                matching => matching as c_int,
            },
            average_words: self.average_words as c_int,
            distortion: self.distortion,
            window: c_int::try_from(self.window.unwrap_or(0)).map_err(|_| "window is too large")?,
        })
    }
}

/// One link: `src` and `tgt` index the word slices passed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordLink {
    pub src: usize,
    pub tgt: usize,
    /// 0 to 1. awesome-align: link probability; SimAlign: `(cosine + 1) / 2`,
    /// times the distortion penalty.
    pub score: f32,
}

pub(crate) fn layer_to_c(layer: Option<u32>) -> Result<c_int, String> {
    layer.map_or(Ok(-1), |l| c_int::try_from(l).map_err(|e| e.to_string()))
}

/// NUL-terminated copies of `words` with the pointer array C expects.
pub(crate) struct CStringArray {
    _owned: Vec<CString>,
    pub ptrs: Vec<*const c_char>,
}

impl CStringArray {
    pub fn new<S: AsRef<str>>(words: &[S]) -> Result<Self, String> {
        let owned = words
            .iter()
            .map(|w| CString::new(w.as_ref()).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let ptrs = owned.iter().map(|w| w.as_ptr()).collect();
        Ok(Self {
            _owned: owned,
            ptrs,
        })
    }

    pub fn len(&self) -> Result<c_int, String> {
        c_int::try_from(self.ptrs.len()).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_abi() {
        let options = WordAlignOptions::default();
        assert_eq!(options.matching, WordAlignMatching::Auto);
        let native = unsafe { crispembed_sys::crispembed_word_align_default_params() };
        assert_eq!(options.to_c().unwrap().matching, native.matching);
        assert_eq!(WordAlignMatching::Inter as c_int, 0);
        assert_eq!(WordAlignMatching::Itermax as c_int, 1);
        assert_eq!(WordAlignMatching::Rev as c_int, 4);
    }
}
