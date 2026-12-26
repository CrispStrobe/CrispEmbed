#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Experimental owning CPU context. Requires CRISPEMBED_QWEN35_OCR=1.
// Pinned LightOnOCR-3-0.8B format1. Experimental Ovis format2 additionally requires
// CRISPEMBED_OVISOCR2_FRONTEND=1 and CRISPEMBED_OVISOCR2_INFERENCE=1.
// Experimental OvisOCR3 format3 requires the separate OVISOCR3 frontend/inference
// gates and a reviewed native profile; source-only exports are rejected.
// Experimental Xiaomi-OCR-0 format4 requires XIAOMI_OCR0_FRONTEND and
// XIAOMI_OCR0_INFERENCE. HF image-first prompts, F32/F16 only; PP-DocLayoutV3
// and full-document qualification are separate. Native limit: 1024 patches.
// Experimental Medusa0.2Line-4B format7 (Qwen3.5-4B line-level medieval HTR,
// CC-BY-4.0) requires CRISPEMBED_MEDUSA_HTR=1 (and CRISPEMBED_QWEN35_QUANT=1
// for Q4_K/Q8_0/Q6_K weights). Text-before-image line prompt, native 1024-patch fit.
// Q8_0/Q4_K/Q6_K matrices additionally
// require CRISPEMBED_QWEN35_QUANT=1; small vectors/convolutions remain F32/F16.
// One context is not reentrant; independent contexts own independent state.
typedef struct qwen35_ocr_context qwen35_ocr_context;
typedef enum qwen35_ocr_stop {
    QWEN35_OCR_NONE = 0,
    QWEN35_OCR_EOS = 1,
    QWEN35_OCR_MAX_TOKENS = 2,
    QWEN35_OCR_CONTEXT_LIMIT = 3,
    QWEN35_OCR_ERROR = 4,
    // The output looped on one token or a short cycle (core/generation_bounds.h).
    QWEN35_OCR_REPETITION = 5
} qwen35_ocr_stop;
qwen35_ocr_context * qwen35_ocr_init(const char * model_path, int n_threads);
void qwen35_ocr_free(qwen35_ocr_context * ctx);
// Immutable loaded-profile query; null contexts return zero.
int qwen35_ocr_is_ovisocr2(const qwen35_ocr_context * ctx);
int qwen35_ocr_is_ovisocr3(const qwen35_ocr_context * ctx);
int qwen35_ocr_is_xiaomi0(const qwen35_ocr_context * ctx);
// Experimental Lector page OCR. Requires CRISPEMBED_QWEN35_OCR=1 and
// CRISPEMBED_LECTOR_OCR=1. Use a null prompt and inspect last_stop.
// Returns 4 for v2, 2 for v1 or zero for unrelated/null contexts.
int qwen35_ocr_lector_size(const qwen35_ocr_context * ctx);
int qwen35_ocr_is_medusa02(const qwen35_ocr_context * ctx);
// Test/diagnostic observer for the experimental Xiaomi path only. Receives
// read-only actual logits before each greedy selection; no reference inputs.
// Null detaches. The callback and user data must outlive recognition.
typedef void (*qwen35_ocr_logit_observer)(void * user, int step, const float * logits, int count);
int qwen35_ocr_set_xiaomi0_logit_observer(qwen35_ocr_context * ctx, qwen35_ocr_logit_observer observer, void * user);
typedef void (*qwen35_ocr_stage_observer)(void * user, const char * stage, const float * values, int count);
int qwen35_ocr_set_xiaomi0_stage_observer(qwen35_ocr_context * ctx, qwen35_ocr_stage_observer observer, void * user);

// Invalid settings reject without changing the current setting.
int qwen35_ocr_set_max_tokens(qwen35_ocr_context * ctx, int max_tokens);
int qwen35_ocr_get_max_tokens(const qwen35_ocr_context * ctx);
// RGB, grayscale or RGBA, contiguous uint8. Alpha is discarded (PIL RGB policy).
// Null prompt means empty. Returned buffers live until next recognition/free.
// Failure returns null, clears prior outputs and sets out_len=0. EOS-only is "".
const char * qwen35_ocr_recognize_raw(qwen35_ocr_context * ctx, const uint8_t * pixels, int width, int height,
                                      int channels, const char * prompt, int * out_len);
const char * qwen35_ocr_recognize_file(qwen35_ocr_context * ctx, const char * image_path, const char * prompt,
                                       int * out_len);
// Greedy selected-token probabilities, including EOS; IDs include EOS too.
const int * qwen35_ocr_token_ids(const qwen35_ocr_context * ctx, int * count);
const float * qwen35_ocr_confidences(const qwen35_ocr_context * ctx, int * count);
float qwen35_ocr_mean_confidence(const qwen35_ocr_context * ctx);
qwen35_ocr_stop qwen35_ocr_last_stop(const qwen35_ocr_context * ctx);
const char * qwen35_ocr_last_error(const qwen35_ocr_context * ctx);
#ifdef __cplusplus
}
#endif
