// pix2struct.h -- Pix2Struct image-to-text (Google, Apache-2.0).
//
// Variable-resolution ViT encoder + T5-style decoder. Handles documents,
// charts, tables, infographics at any aspect ratio. 282M params (base).
// Source: google/pix2struct-base.

#ifndef PIX2STRUCT_H
#define PIX2STRUCT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pix2struct_context pix2struct_context;

pix2struct_context * pix2struct_init(const char * model_path, int n_threads);
void pix2struct_free(pix2struct_context * ctx);

/// Process image and generate text output.
/// Input: uint8 RGB [h, w, 3].
/// Output: UTF-8 text (caller frees with pix2struct_free_text).
/// max_tokens: maximum number of tokens to generate (0 = default 256).
const char * pix2struct_generate(pix2struct_context * ctx, const uint8_t * image, int width, int height,
                                 int max_tokens);

/// Free text returned by pix2struct_generate.
void pix2struct_free_text(const char * text);

/// Per-token softmax confidence from the last generate call.
const float * pix2struct_confidences(const pix2struct_context * ctx, int * n_tokens);
float pix2struct_mean_confidence(const pix2struct_context * ctx);

/// Run one decoder step (for parity testing).
/// Must call pix2struct_encode_patches first.
/// out_logits: [vocab_size] float array, caller allocates.
int pix2struct_decode_step0(pix2struct_context * ctx, float * out_logits);

/// Process pre-computed patches (for parity testing).
/// patches: [n_patches, 770] float (row_id, col_id, 768 pixel values).
/// Returns encoder output [n_patches, hidden_size].
const float * pix2struct_encode_patches(pix2struct_context * ctx, const float * patches, int n_patches, int * out_dim);

// Experimental ByT5 text candidate. Uses Pix2Struct's T5-style decoder.
pix2struct_context * byt5_init(const char * model_path, int n_threads);
int byt5_vocabulary_size(const pix2struct_context * ctx);
const char * byt5_graph_backend(const pix2struct_context * ctx);

// Single literal UTF-8 input of at most 511 bytes. Output has room for size + 1 IDs.
// Returns the count including EOS, or -1. ByT5 added-token spellings are outside this literal path.
int byt5_tokenize_utf8(const char * text, int size, int32_t * ids);

// Returns encoder output [(size + 1), hidden_size] for the literal byte sequence.
const float * byt5_encode_utf8(pix2struct_context * ctx, const char * text, int size, int * out_dim);

// Prepare the same encoder cache without reading back its hidden states.
int byt5_prepare_utf8(pix2struct_context * ctx, const char * text, int size);

// Evaluate up to 383 forced decoder IDs including start. Caller allocates count * vocabulary size floats.
int byt5_decoder_logits(pix2struct_context * ctx, const int32_t * ids, int count, float * out);

// Run greedy decode on the current encoder output. Caller allocates max_tokens + 1 IDs.
// The count includes the decoder start ID and any generated EOS. Returns -1 on failure.
int byt5_generate_ids(pix2struct_context * ctx, int max_tokens, int32_t * out);

// Milliseconds for cross-KV preparation, the initial step, and all later steps from the latest generation.
void byt5_decode_timings(const pix2struct_context * ctx, double * out);

#ifdef __cplusplus
}
#endif

#endif
