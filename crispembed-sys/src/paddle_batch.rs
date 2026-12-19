//! Experimental C ABI from src/paddle_batch.h.
use std::ffi::{c_char, c_float, c_int, c_void};

#[repr(C)]
pub struct PaddleBatch(c_void);
#[repr(C)]
pub struct PaddleRequest(c_void);

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PaddleStats {
    pub decode_steps: u64,
    pub shared_steps: u64,
    pub decoded_tokens: u64,
    pub gpu_projection_steps: u64,
    pub peak_width: c_int,
    pub peak_prefill_width: c_int,
}

extern "C" {
    pub fn crispembed_paddle_batch_init(
        model_path: *const c_char,
        threads: c_int,
        slots: c_int,
    ) -> *mut PaddleBatch;
    pub fn crispembed_paddle_submit(
        batch: *mut PaddleBatch,
        pixels: *const u8,
        width: c_int,
        height: c_int,
        channels: c_int,
        prompt: *const c_char,
        max_tokens: c_int,
    ) -> *mut PaddleRequest;
    pub fn crispembed_paddle_step(batch: *mut PaddleBatch) -> c_int;
    pub fn crispembed_paddle_batch_stats(batch: *const PaddleBatch) -> PaddleStats;
    pub fn crispembed_paddle_batch_backend(batch: *const PaddleBatch) -> *const c_char;
    pub fn crispembed_paddle_batch_free(batch: *mut PaddleBatch);
    pub fn crispembed_paddle_cancel(request: *mut PaddleRequest) -> c_int;
    pub fn crispembed_paddle_poll(request: *const PaddleRequest) -> c_int;
    pub fn crispembed_paddle_text(request: *const PaddleRequest) -> *const c_char;
    pub fn crispembed_paddle_text_size(request: *const PaddleRequest) -> usize;
    pub fn crispembed_paddle_tokens(request: *const PaddleRequest, count: *mut c_int)
        -> *const i32;
    pub fn crispembed_paddle_confidences(
        request: *const PaddleRequest,
        count: *mut c_int,
    ) -> *const c_float;
    pub fn crispembed_paddle_terminal_token(request: *const PaddleRequest) -> c_int;
    pub fn crispembed_paddle_request_free(request: *mut PaddleRequest);
}
