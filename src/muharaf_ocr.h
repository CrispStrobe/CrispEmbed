#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Muharaf Arabic handwriting line recognizer (sdkv2/muharaf-arabic-ocr, MIT).
// 4.25M CNN-Transformer-CTC backbone with attention height pooling.
//
// Input is a single cropped text line (grayscale or RGB/RGBA pixels).
// Preprocessing mirrors upstream submission_code/ocr_helpers.py
// preprocess_image(ImageConfig(target_height=96, grayscale=True,
// normalize=True)): PIL grayscale convert, aspect-preserving bilinear resize
// to height 96 (no resize at all when the source is already 96 px high,
// width = max(1, round(width * 96 / height))), pixels / 255.0 (white = 1.0).
// There is no width padding and no color inversion.
//
// Graph mirror of upstream CNNTransformerCTC (submission_code/torch_models.py):
// 4 conv blocks (3x3 pad 1, folded eval BN, exact GELU, two 2x2 max-pools),
// HeightAttentionPool (Conv1x1 256->64 + GELU + Conv1x1 64->1, softmax over
// height, weighted sum), Linear projection 256->256, sinusoidal positional
// encoding (max_len 8192), 4 pre-norm Transformer encoder layers (d_model 256,
// 8 heads, head_dim 32, FFN 1024, exact GELU), final LayerNorm and a 166-class
// CTC head (class 0 = blank, classes 1..165 = alphabet).  Decoding mirrors
// upstream recognise_line / greedy_ctc_decode: greedy CTC over raw logits,
// skip blank and repeats, alphabet[id - 1]; the model emits logical order, so
// there is no bidi reordering.

typedef struct muharaf_ocr_context muharaf_ocr_context;

typedef struct muharaf_ocr_timing {
    double preprocess_ms;
    double graph_ms;
    double decode_ms;
    double total_ms;
} muharaf_ocr_timing;

muharaf_ocr_context * muharaf_ocr_init(const char * model_path, int n_threads);
void muharaf_ocr_free(muharaf_ocr_context * ctx);

// Recognize one line from packed pixels (channels 1, 3 or 4; 3/4 use PIL's
// convert("L") luma: (r*19595 + g*38470 + b*7471 + 0x8000) >> 16).
const char * muharaf_ocr_recognize(muharaf_ocr_context * ctx, const uint8_t * pixels, int width, int height,
                                   int channels, int * out_len);
// Recognize one line from already-grayscale uint8 pixels.
const char * muharaf_ocr_recognize_gray(muharaf_ocr_context * ctx, const uint8_t * gray, int width, int height,
                                        int * out_len);

// Standalone calibrated CTC beam + character 5-gram LM decoder (reconstructed
// upstream v5_antideletion config).  Default runtime path stays greedy CTC; the
// LM decoder is opt-in through muharaf_ocr_set_lm / CRISPEMBED_MUHARAF_LM.
typedef struct muharaf_lm_config {
    double lm_weight;
    double length_bonus;
    double blank_penalty;
    double word_boundary_bonus;
    int beam_width;
    int top_k;
} muharaf_lm_config;

// Upstream wide-validation defaults: lm_weight 0.2, length_bonus 0.1,
// blank_penalty 0.6, score_mode sum, word_boundary_bonus 0.0, beam_width 25,
// top_k 40.
muharaf_lm_config muharaf_lm_default_config(void);

typedef struct muharaf_lm_decoder muharaf_lm_decoder;

// Load upstream models/char_ngram_lm/char_lm.json. config == NULL selects the
// defaults above.
muharaf_lm_decoder * muharaf_lm_decoder_init(const char * char_lm_json_path, const muharaf_lm_config * config);
void muharaf_lm_decoder_free(muharaf_lm_decoder * dec);
void muharaf_lm_decoder_set_config(muharaf_lm_decoder * dec, const muharaf_lm_config * config);
int muharaf_lm_decoder_has_char(const muharaf_lm_decoder * dec, const char * ch);
double muharaf_lm_decoder_char_logprob(const muharaf_lm_decoder * dec, const char * context, const char * ch);

// Decode raw logits [time_steps][num_classes] (class 0 = blank, classes 1..N
// map to alphabet[0..N-1]). Returns the decoded text owned by `dec` (valid
// until the next decode/free) and writes the combined score and UTF-8 byte
// length when the out pointers are non-NULL.
const char * muharaf_lm_decoder_decode(muharaf_lm_decoder * dec, const float * logits, int time_steps, int num_classes,
                                       const char * const * alphabet, int alphabet_size, double * out_score,
                                       int * out_len);

// Enable the calibrated beam + LM decoder on this recognizer context. Returns
// 1 on success, 0 on bad path / LM format / alphabet mismatch. Passing "" or
// NULL clears the LM (restores greedy CTC). The CRISPEMBED_MUHARAF_LM
// environment variable is also honored at init time.
int muharaf_ocr_set_lm(muharaf_ocr_context * ctx, const char * char_lm_json_path);
void muharaf_ocr_clear_lm(muharaf_ocr_context * ctx);
int muharaf_ocr_set_lm_config(muharaf_ocr_context * ctx, const muharaf_lm_config * config);
bool muharaf_ocr_lm_enabled(const muharaf_ocr_context * ctx);
// Combined beam score of the last recognition (0 when greedy CTC was used).
double muharaf_ocr_last_score(const muharaf_ocr_context * ctx);

// Model metadata helpers.
int muharaf_ocr_line_height(const muharaf_ocr_context * ctx);
int muharaf_ocr_max_width(const muharaf_ocr_context * ctx);
int muharaf_ocr_num_classes(const muharaf_ocr_context * ctx);

// Last recognition diagnostics (valid until the next recognize/free).
float muharaf_ocr_last_confidence(const muharaf_ocr_context * ctx);
const float * muharaf_ocr_last_confidences(const muharaf_ocr_context * ctx, int * count);
const float * muharaf_ocr_last_logits(const muharaf_ocr_context * ctx, int * time_steps, int * classes);
bool muharaf_ocr_last_timing(const muharaf_ocr_context * ctx, muharaf_ocr_timing * timing);
// Compare native stage tensors against a reference GGUF archive produced by
// tools/dump_muharaf_reference.py (crispembed-diff). Returns the failure count
// (0 = all stages pass at cos_min >= 0.999); prints one line per stage.
int muharaf_ocr_diff(muharaf_ocr_context * ctx, const char * ref_path);

#ifdef __cplusplus
}
#endif
