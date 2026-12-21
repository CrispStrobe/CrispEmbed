#pragma once
#include "core/env_gate.h"
namespace qwen35_ocr {
#ifdef CRISPEMBED_OVISOCR3_AUDIT_PAPER
static constexpr int vision_token_limit = 14628;
static constexpr int kv_token_limit = 6144;
#else
static constexpr int vision_token_limit = 4096;
static constexpr int kv_token_limit = 4096;
#endif
// Bounded experiment only. The ordinary 1024-patch contract remains unchanged.
// No image is silently downscaled to fit either bound.
#ifdef CRISPEMBED_OVISOCR3_AUDIT_4K
// Test-only executable, independent of the installed Ovis2 and Ovis3 limits.
static inline int ovisocr2_patch_limit() {
    return vision_token_limit;
}
#else
inline int ovisocr2_patch_limit() {
    return core_env::on("CRISPEMBED_QWEN35_OCR") && core_env::on("CRISPEMBED_OVISOCR2_FRONTEND") &&
                   core_env::on("CRISPEMBED_OVISOCR2_INFERENCE") && core_env::on("CRISPEMBED_OVISOCR2_LARGE_IMAGES")
               ? 2048
               : 1024;
}
#endif
} // namespace qwen35_ocr
