//! Experimental continuous PaddleOCR-VL decoding. Enable CRISPEMBED_PADDLE_BATCH=1.
//! Submit images to one batch and call step until idle. Requests can outlive
//! the driver. Dropping the driver cancels all remaining requests.
use crispembed_sys::paddle_batch as ffi;
pub use ffi::{PaddleMemory, PaddleSchedule, PaddleStats};
use std::ffi::{CStr, CString};
use std::ptr::NonNull;

pub struct PaddleBatch(NonNull<ffi::PaddleBatch>);
pub struct PaddleRequest(NonNull<ffi::PaddleRequest>);

// The C ABI permits concurrent cancellation and polling, and published results
// are immutable. Rust's shared borrow prevents disposal during either operation.
unsafe impl Send for PaddleRequest {}
unsafe impl Sync for PaddleRequest {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddlePriority {
    Bulk,
    Interactive,
}

impl PaddlePriority {
    fn raw(self) -> i32 {
        match self {
            PaddlePriority::Bulk => ffi::PADDLE_BULK,
            PaddlePriority::Interactive => ffi::PADDLE_INTERACTIVE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddleMemoryState {
    Disabled,
    WithinBudget,
    Constrained,
    Recovering,
    Recovered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddleStatus {
    Pending,
    Eos,
    Limit,
    Repeat,
    Cancelled,
    Error,
}

#[derive(Clone, Debug)]
pub struct PaddleOutput {
    pub status: PaddleStatus,
    pub text: String,
    pub tokens: Vec<i32>,
    pub confidences: Vec<f32>,
    pub terminal_token: Option<i32>,
}

impl PaddleBatch {
    pub fn new(path: &str, threads: i32, slots: i32) -> Result<Self, String> {
        if path.is_empty() || !(1..=256).contains(&threads) || !(1..=16).contains(&slots) {
            return Err("invalid model path, thread count or slot count".into());
        }
        let path = CString::new(path).map_err(|e| e.to_string())?;
        let ptr = unsafe { ffi::crispembed_paddle_batch_init(path.as_ptr(), threads, slots) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| "Paddle model or batch gate initialization failed".into())
    }

    /// The engine copies packed, interleaved gray/RGB/RGBA and prompt bytes.
    pub fn submit(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
        prompt: &str,
        max_tokens: i32,
    ) -> Result<PaddleRequest, String> {
        self.submit_priority(
            pixels,
            width,
            height,
            channels,
            prompt,
            max_tokens,
            PaddlePriority::Bulk,
        )
    }

    /// Same input contract as [`Self::submit`] with an explicit scheduling class.
    pub fn submit_priority(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        channels: i32,
        prompt: &str,
        max_tokens: i32,
        priority: PaddlePriority,
    ) -> Result<PaddleRequest, String> {
        if width > 32768
            || height > 32768
            || i64::from(width) * i64::from(height) > 64_000_000
            || super::vision_image_len(width, height, channels, true) != Some(pixels.len())
        {
            return Err("invalid image dimensions or buffer length".into());
        }
        if prompt.is_empty() || prompt.len() > 4096 || !(1..=8192).contains(&max_tokens) {
            return Err("invalid prompt or token budget".into());
        }
        let prompt = CString::new(prompt).map_err(|e| e.to_string())?;
        let ptr = unsafe {
            ffi::crispembed_paddle_submit_priority(
                self.0.as_ptr(),
                pixels.as_ptr(),
                width,
                height,
                channels,
                prompt.as_ptr(),
                max_tokens,
                priority.raw(),
            )
        };
        NonNull::new(ptr)
            .map(PaddleRequest)
            .ok_or_else(|| "invalid submission or Paddle queue full".into())
    }

    /// Advances one turn. Returns false when idle.
    pub fn step(&mut self) -> Result<bool, String> {
        match unsafe { ffi::crispembed_paddle_step(self.0.as_ptr()) } {
            n if n < 0 => Err("Paddle driver error".into()),
            n => Ok(n != 0),
        }
    }

    pub fn stats(&self) -> PaddleStats {
        unsafe { ffi::crispembed_paddle_batch_stats(self.0.as_ptr()) }
    }

    pub fn schedule(&self) -> PaddleSchedule {
        unsafe { ffi::crispembed_paddle_batch_schedule_v1(self.0.as_ptr()) }
    }

    /// Report measured free device bytes to the admission memory policy.
    pub fn observe_memory(&mut self, available_bytes: u64) -> PaddleMemoryState {
        match unsafe {
            ffi::crispembed_paddle_batch_observe_memory(self.0.as_ptr(), available_bytes)
        } {
            ffi::PADDLE_MEMORY_WITHIN_BUDGET => PaddleMemoryState::WithinBudget,
            ffi::PADDLE_MEMORY_CONSTRAINED => PaddleMemoryState::Constrained,
            ffi::PADDLE_MEMORY_RECOVERING => PaddleMemoryState::Recovering,
            ffi::PADDLE_MEMORY_RECOVERED => PaddleMemoryState::Recovered,
            _ => PaddleMemoryState::Disabled,
        }
    }

    pub fn memory(&self) -> PaddleMemory {
        unsafe { ffi::crispembed_paddle_batch_memory_v1(self.0.as_ptr()) }
    }

    /// Query the selected backend device memory and feed its free bytes to
    /// the admission memory policy.
    pub fn sample_device_memory(&mut self) -> PaddleMemoryState {
        match unsafe { ffi::crispembed_paddle_batch_sample_device_memory(self.0.as_ptr()) } {
            ffi::PADDLE_MEMORY_WITHIN_BUDGET => PaddleMemoryState::WithinBudget,
            ffi::PADDLE_MEMORY_CONSTRAINED => PaddleMemoryState::Constrained,
            ffi::PADDLE_MEMORY_RECOVERING => PaddleMemoryState::Recovering,
            ffi::PADDLE_MEMORY_RECOVERED => PaddleMemoryState::Recovered,
            _ => PaddleMemoryState::Disabled,
        }
    }

    /// Backend-reported (free, total) device memory in bytes, when available.
    pub fn device_memory(&self) -> Option<(u64, u64)> {
        let (mut free, mut total) = (0u64, 0u64);
        let ok = unsafe {
            ffi::crispembed_paddle_batch_device_memory(self.0.as_ptr(), &mut free, &mut total)
        };
        (ok == 1).then_some((free, total))
    }

    pub fn backend(&self) -> Option<String> {
        let p = unsafe { ffi::crispembed_paddle_batch_backend(self.0.as_ptr()) };
        if p.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
}

impl Drop for PaddleBatch {
    fn drop(&mut self) {
        unsafe { ffi::crispembed_paddle_batch_free(self.0.as_ptr()) }
    }
}

impl PaddleRequest {
    pub fn cancel(&self) -> bool {
        unsafe { ffi::crispembed_paddle_cancel(self.0.as_ptr()) == 1 }
    }

    pub fn status(&self) -> PaddleStatus {
        match unsafe { ffi::crispembed_paddle_poll(self.0.as_ptr()) } {
            0 => PaddleStatus::Pending,
            1 => PaddleStatus::Eos,
            2 => PaddleStatus::Limit,
            3 => PaddleStatus::Repeat,
            4 => PaddleStatus::Cancelled,
            _ => PaddleStatus::Error,
        }
    }

    /// Copies output for EOS, token limit or repetition. Pending, cancelled
    /// and failed requests have no output. Use status() to distinguish them.
    pub fn output(&self) -> Option<PaddleOutput> {
        let status = self.status();
        if !matches!(
            status,
            PaddleStatus::Eos | PaddleStatus::Limit | PaddleStatus::Repeat
        ) {
            return None;
        }
        let p = self.0.as_ptr();
        // The terminal state above guarantees the pointed-to data stays
        // immutable and valid until the last borrow of this request ends.
        unsafe {
            let text = ffi::crispembed_paddle_text(p);
            let len = ffi::crispembed_paddle_text_size(p);
            let (mut n, mut m) = (0, 0);
            let ids = ffi::crispembed_paddle_tokens(p, &mut n);
            let scores = ffi::crispembed_paddle_confidences(p, &mut m);
            if text.is_null() || ids.is_null() || scores.is_null() || n <= 0 || n != m {
                return None;
            }
            let terminal = ffi::crispembed_paddle_terminal_token(p);
            Some(PaddleOutput {
                status,
                text: String::from_utf8_lossy(std::slice::from_raw_parts(text.cast(), len))
                    .into_owned(),
                tokens: std::slice::from_raw_parts(ids, n as usize).to_vec(),
                confidences: std::slice::from_raw_parts(scores, n as usize).to_vec(),
                terminal_token: (terminal >= 0).then_some(terminal),
            })
        }
    }
}

impl Drop for PaddleRequest {
    fn drop(&mut self) {
        unsafe { ffi::crispembed_paddle_request_free(self.0.as_ptr()) }
    }
}
