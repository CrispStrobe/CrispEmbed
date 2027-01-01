#pragma once

#include <cstdint>

struct nuqta_ocr_native_context;

nuqta_ocr_native_context * nuqta_ocr_native_init(const char * model_path, int threads);
void nuqta_ocr_native_free(nuqta_ocr_native_context * context);
const char * nuqta_ocr_native_recognize_raw(nuqta_ocr_native_context * context, const uint8_t * pixels, int width,
                                            int height, int channels, int * output_length);
const char * nuqta_ocr_native_recognize_gray(nuqta_ocr_native_context * context, const float * pixels, int width,
                                             int height, int * output_length);
const float * nuqta_ocr_native_confidences(const nuqta_ocr_native_context * context, int * count);
const char * nuqta_ocr_native_last_error(const nuqta_ocr_native_context * context);
int nuqta_ocr_native_set_max_tokens(nuqta_ocr_native_context * context, int limit);
int nuqta_ocr_native_get_max_tokens(const nuqta_ocr_native_context * context);
