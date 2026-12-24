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

pub const PADDLE_BULK: c_int = 0;
pub const PADDLE_INTERACTIVE: c_int = 1;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PaddleSchedule {
    pub bulk_queued: u64,
    pub interactive_queued: u64,
    pub interactive_weight: u32,
    pub reserved: u32,
    pub bulk_admitted: u64,
    pub interactive_admitted: u64,
    pub contention_admissions: u64,
}

pub const PADDLE_MEMORY_DISABLED: c_int = 0;
pub const PADDLE_MEMORY_WITHIN_BUDGET: c_int = 1;
pub const PADDLE_MEMORY_CONSTRAINED: c_int = 2;
pub const PADDLE_MEMORY_RECOVERING: c_int = 3;
pub const PADDLE_MEMORY_RECOVERED: c_int = 4;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PaddleMemory {
    pub reserve_bytes: u64,
    pub recover_bytes: u64,
    pub recover_samples: u32,
    pub constrained: u32,
    pub backoffs: u64,
    pub rejections: u64,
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
    pub fn crispembed_paddle_submit_priority(
        batch: *mut PaddleBatch,
        pixels: *const u8,
        width: c_int,
        height: c_int,
        channels: c_int,
        prompt: *const c_char,
        max_tokens: c_int,
        priority: c_int,
    ) -> *mut PaddleRequest;
    pub fn crispembed_paddle_step(batch: *mut PaddleBatch) -> c_int;
    pub fn crispembed_paddle_batch_stats(batch: *const PaddleBatch) -> PaddleStats;
    pub fn crispembed_paddle_batch_schedule_v1(batch: *const PaddleBatch) -> PaddleSchedule;
    pub fn crispembed_paddle_batch_observe_memory(
        batch: *mut PaddleBatch,
        available_bytes: u64,
    ) -> c_int;
    pub fn crispembed_paddle_batch_memory_v1(batch: *const PaddleBatch) -> PaddleMemory;
    pub fn crispembed_paddle_batch_sample_device_memory(batch: *mut PaddleBatch) -> c_int;
    pub fn crispembed_paddle_batch_device_memory(
        batch: *const PaddleBatch,
        free_bytes: *mut u64,
        total_bytes: *mut u64,
    ) -> c_int;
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
