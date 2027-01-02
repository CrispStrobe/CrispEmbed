// crispembed CLI — encode text to embedding vector.
//
// Usage:
//   crispembed -m model.gguf "query: hello world"
//   crispembed -m octen-0.6b "hello world"        # auto-download
//   crispembed -m model.gguf -f texts.txt          (one text per line)
//   crispembed --list-models

#include "crispembed.h"
#include "moedern_text_api.h"
#include "core/token_utf8.h"
#include "core/clean_exit.h"
#include "core/gguf_loader.h"
#include "core/env_gate.h"
#include "core/license_gate.h"
#include "core/json.h"
#include "core/image_out.h"
#include "core/provenance.h"
#include "model_mgr.h"
#include "inpaint_cli.h"
#include "diacritize_cli.h"
#ifdef CRISP_AR_FULL
#include "nlp/pipeline.h"
#include <iostream>
#endif
#include "doc_split_cli.h"
#include "vit_embed.h"
#include "clip_text_embed.h"
#include "cnn_embed.h"
#include "hmer_ocr.h"
#include "bttr_ocr.h"
#include "scan_cleanup.h"
#include "nafnet_denoise.h"
#include "pdf_info.h"

// stb_image for --detect image loading
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "../../ggml/examples/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// json_escape now lives in core/json.h (was a diverged local copy that, like the
// server's, left \b \f and other control chars raw — invalid JSON in OCR output).
using core_json::json_escape;

using core_utf8::token_utf8_lossy;

static float dot_product(const float * a, const float * b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Biometric acknowledgement for a loaded CNN face model. Returns false when the
// caller must stop.
//
// Keyed on the model's own declared type, so a recognition model is caught
// however it was named, and `cnn.model_type` defaults to "recognition" when the
// key is absent (src/cnn_embed.cpp) — an untagged model is gated, not waved
// through. This mirrors crispembed_face_init(): the CLI reaches cnn_embed
// directly rather than through the C ABI, so without this it would be the laxer
// of the two surfaces. Every CLI path that loads a face model goes through here,
// including --dim, which POLICY.md §4 covers by saying that *loading* a
// recognition model needs an acknowledgement.
static bool cnn_biometric_ok(const cnn_embed::context * cctx, const char * model_label, bool accepted_flag) {
    const char * cnn_type = cnn_embed::model_type(cctx);
    if (!cnn_type || strcmp(cnn_type, "recognition") != 0) return true;
    return crispembed_mgr::accept_biometric_use(model_label, accepted_flag);
}

// Granular overrides for the scan-cleanup recipe (--no-deskew & friends).
// Templated because the CLI touches both the internal scan_cleanup_params
// and the C-ABI crispembed_scan_cleanup_params (same field names).
struct cleanup_overrides {
    bool no_deskew = false;
    bool no_crop = false;
    bool no_whiten = false;
    bool binarize = false;
    bool no_consensus = false;
    float deskew_max_angle = 0.0f; // 0 = keep library default

    template <typename P> void apply(P & p) const {
        if (no_deskew) p.deskew = 0;
        if (no_crop) p.crop_borders = 0;
        if (no_whiten) p.whiten_background = 0;
        if (binarize) p.binarize = 1;
        if (no_consensus) p.deskew_consensus = 0;
        if (deskew_max_angle > 0.0f) p.deskew_max_angle = deskew_max_angle;
    }
};

static void print_usage(const char * prog) {
    fprintf(stderr, "Usage: %s -m MODEL [options] [TEXT ...]\n\n", prog);
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -m MODEL         path to GGUF model or model name (auto-download)\n");
    fprintf(stderr, "  -f FILE          read texts from file (one per line)\n");
    fprintf(stderr, "  -t N             number of threads (default: 1)\n");
    fprintf(stderr, "  --gpu-backend B  preferred GPU backend (metal/cuda/vulkan/...); default: auto.\n");
    fprintf(stderr, "                   Unavailable backend warns and falls back to auto\n");
    fprintf(stderr, "  -d N             output dimension (Matryoshka truncation)\n");
    fprintf(stderr, "  --prefix TEXT    prepend a prefix to all inputs before tokenization\n");
    fprintf(stderr, "  --role ROLE      what the texts are: query (default) or passage. Picks the prefix\n"
                    "                   the model expects for it; not together with --prefix\n");
    fprintf(stderr, "  --json           output as JSON array\n");
    fprintf(stderr, "  --dim            print embedding dimension and exit\n");
    fprintf(stderr, "  --capabilities   print model capability flags and exit\n");
    fprintf(stderr, "  --sparse         encode sparse term-weight vectors\n");
    fprintf(stderr, "  --colbert        encode ColBERT per-token vectors\n");
    fprintf(stderr, "  --align          word-align \"source ||| target\" pairs of space-separated words;\n"
                    "                   prints i-j links (Pharaoh format), or scored links with --json\n");
    fprintf(stderr, "  --align-method M awesome or simalign (default: what the model was converted for)\n");
    fprintf(stderr, "  --align-matching M  simalign: inter, itermax (default), mwmf, fwd or rev\n");
    fprintf(stderr, "  --align-layer N  hidden state to align on (default: the model's, else 8 or the last)\n");
    fprintf(stderr, "  --align-window N for paragraphs: divide them at sentence ends, looked for in windows\n"
                    "                   of N subwords, and align the parts (128 is good; default: 0, as a whole)\n");
    fprintf(stderr, "  --tokens-raw     encode unnormalized per-token encoder features\n");
    fprintf(stderr, "  --decide JSON    typed choices/scores/booleans: {state,questions,workflow?}\n");
    fprintf(stderr, "  --systemone JSON full joint-schema request: {model,state,questions,id?}\n");
    fprintf(stderr, "  --moedern ROLE   MoEdern raw-text multivectors for TEXT, ROLE=query|document (gated)\n");
    fprintf(stderr, "  --moedern-score  MoEdern MaxSim of raw QUERY DOCUMENT texts (gated)\n");
    fprintf(stderr, "  --fill-mask      predict [MASK] / <|mask|> tokens (LFM2 encoder)\n");
    fprintf(stderr, "  --top-k N        predictions per mask (default: 5)\n");
    fprintf(stderr, "  --audio FILE     encode raw 16 kHz mono float32 PCM (.raw); cross-modal embedding\n");
    fprintf(stderr, "  --image-raw FILE encode preprocessed image patches as float32 rows\n");
    fprintf(stderr, "  --grid-thw T,H,W image patch grid for --image-raw\n");
    fprintf(stderr, "  --image FILE     encode JPG/PNG/BMP via in-process preprocessor (cross-modal embedding)\n");
    fprintf(stderr, "  --rerank QUERY   cross-encoder rerank documents against QUERY\n");
    fprintf(stderr, "  --biencoder QUERY  bi-encoder rerank documents against QUERY\n");
    fprintf(stderr, "  --top-n N        limit rerank output to top N documents\n");
    fprintf(stderr, "  --face FILE      encode face from image (recognition model)\n");
    fprintf(stderr, "  --detect FILE    detect faces in image (detection model)\n");
    fprintf(stderr,
            "  --ocr FILE       OCR → text (auto-detect: "
            "pix2tex/texteller/hmer/bttr/posformer/ppformulanet/ppformulanet-l/texo/mixtex/smt(music)/"
            "tromr(music)/flova(music)/transcoda(music)/"
            "parseq/qwen2vl/qwen3vl/internvl2/glm-ocr/tesseract-lstm/lightonocr/qwen35-ocr/ovisocr2/ovisocr3/lfm2-vl/"
            "unlimited-ocr/minicpm-ocr/teleocr)\n");
    fprintf(stderr, "  --ocr-max-tokens N  max tokens for VLM OCR engines, --ocr and --ocr-pipeline alike\n");
    fprintf(stderr, "                      (default: engine-specific, 1024-2048; no-op for formula OCR)\n");
    fprintf(stderr, "  --ocr-prompt TEXT   custom instruction for prompt-following VLM OCR engines\n");
    fprintf(stderr,
            "                      (qwen2vl/qwen3vl/paddleocr-vl/olmocr/teleocr, internvl2, lfm2-vl, granite-vision,\n"
            "                      minicpm-ocr task prompt e.g. \"Table Recognition:\"),\n");
    fprintf(stderr,
            "                      --ocr and --ocr-pipeline alike. Other engines ignore it (with a warning).\n");
    fprintf(stderr, "  --muharaf-lm FILE   opt-in calibrated CTC beam + character 5-gram LM decoder for the\n"
                    "                      Muharaf line model (upstream char_lm.json; default-off greedy CTC)\n");
    fprintf(stderr, "  --pix2struct FILE  Pix2Struct document understanding → text (needs -m pix2struct.gguf)\n");
    fprintf(stderr, "  --hmer FILE      handwritten math OCR → LaTeX (HMER model)\n");
    fprintf(stderr, "  --bttr FILE      handwritten math OCR → LaTeX (BTTR model)\n");
    fprintf(stderr, "  --layout FILE    document layout detection (RT-DETRv2, needs -m layout_model.gguf)\n");
    fprintf(stderr, "  --table FILE     table structure → HTML (rule-based, optional --ocr-rec for cell OCR)\n");
    fprintf(stderr, "  --ner TEXT       named entity recognition (GLiNER, needs -m ner_model.gguf)\n");
    fprintf(stderr, "  --ner-labels L   comma-separated entity types (default: person,organization,location)\n");
    fprintf(stderr, "  --ner-threshold F  confidence threshold for NER (default: 0.5)\n");
    fprintf(stderr, "  --kie FILE       key information extraction: OCR + NER on a document image\n");
    fprintf(stderr, "                   needs -m ner_model.gguf --ocr-det det.gguf --ocr-rec rec.gguf\n");
    fprintf(stderr, "  --kie-labels L   comma-separated field names (default: uses --ner-labels)\n");
    fprintf(stderr, "  --kie-threshold F  confidence threshold for KIE (default: 0.5)\n");
    fprintf(stderr, "  --lilt FILE      LiLT token classification from JSON input\n");
    fprintf(stderr, "                   JSON: {\"input_ids\": [...], \"bbox\": [[x0,y0,x1,y1], ...]}\n");
    fprintf(stderr, "  --det MODEL      detection model for --face-pipeline\n");
    fprintf(stderr, "  --face-pipeline  detect+align+encode faces (needs -m rec_model --det det_model)\n");
    fprintf(stderr, "  --accept-biometric  acknowledge face-recognition/biometric use (see POLICY.md)\n");
    fprintf(stderr, "  --punct-model M  post-process OCR text with punctuation model (FireRedPunc/PCS)\n");
    fprintf(stderr, "  --output-format F  OCR output format: text (default), hocr, alto, page (PAGE XML)\n");
    fprintf(stderr, "  --pdf-dpi FILE     analyse PDF DPI (per-page image resolution profiling)\n");
    fprintf(stderr, "  --find-skew FILE   detect skew angle (degrees) of a document image\n");
    fprintf(stderr, "  --dewarp FILE      dewarp a curved document page (straighten text lines)\n");
    fprintf(stderr, "  --tps-dewarp MODEL FILE  TPS-based dewarp (learned, needs model GGUF)\n");
    fprintf(stderr, "  --flatten-page MODEL FILE  UVDoc page flattening (needs CRISPEMBED_UVDOC=1)\n");
    fprintf(stderr, "  --table-detect MODEL FILE  HeOCR scan-table detector (needs CRISPEMBED_HEOCR_TABLE_DET=1)\n");
    fprintf(stderr, "  --cc-detect FILE   detect text lines via connected components (model-free)\n");
    fprintf(stderr, "  --cleanup        preprocess scan before OCR (deskew, crop borders, whiten background)\n");
    fprintf(stderr, "  --cleanup-only F process scan and write cleaned image to stdout (no OCR)\n");
    fprintf(stderr, "       --no-deskew / --no-crop-borders / --no-whiten  disable a cleanup step\n");
    fprintf(stderr, "       --binarize      enable adaptive binarization in cleanup\n");
    fprintf(stderr, "       --no-deskew-consensus  skip the second-detector cross-check before rotating\n");
    fprintf(stderr, "       --deskew-max-angle F   cap the deskew correction (degrees, default 15)\n");
    fprintf(stderr, "  --deskew         deskew scanned documents before --image embedding (off by default)\n");
    fprintf(stderr, "  --detect-split F detect a two-up book spread; print JSON {pages,split_x} (no OCR)\n");
    fprintf(stderr, "  --detect-content F detect the printed content bbox; print JSON {x0,y0,x1,y1} (no OCR)\n");
    fprintf(stderr, "  --oxr-document F native OXR document route (repeat per page; CRISPEMBED_OXR=1,\n"
                    "       CRISPEMBED_OXR_NATIVE_DOC=1, -m oxr GGUF). --oxr-layout-model F: native OXR D-FINE GGUF\n"
                    "       (default provider), or --oxr-layout F: D-FINE batch response JSON;\n"
                    "       --oxr-doc-options JSON; --oxr-doc-format upstream|markdown|html|json|chunks\n");
    fprintf(stderr, "  --ocr-pipeline F full OCR pipeline: source-type routing + cleanup + accept-gate\n");
    fprintf(stderr, "       --output-format review-json  versioned geometry/confidence/layout review snapshot\n");
    fprintf(stderr, "       --ocr-engine N  primary engine "
                    "(dbnet_trocr|ppocrv6|easyocr|surya|tesseract|got|glm|qwen2vl|internvl2|lightonocr|qwen35-ocr|"
                    "ovisocr2|ovisocr3|lector|minicpm-ocr|teleocr|mineru25-pro|oxr|qwen3vl|"
                    "unlimited_ocr|unlimited-ocr2|olmocr|lfm2-vl|eynollah)\n");
    fprintf(stderr, "       --denoise       NAFNet pre-processor; --punct-model M  post-OCR punctuation/spacing\n");
    fprintf(stderr, "       --lid-model M   text LID for language detection + Tesseract auto-select\n");
    fprintf(stderr, "       --truecase-model M  post-OCR truecasing (BiLSTM)\n");
    fprintf(stderr, "       --tess-model-dir D  directory of tesseract-{lang}-q8_0.gguf for auto-select\n");
    fprintf(stderr, "       --tesseract-pageseg  use classical Tesseract-style page segmentation (experimental)\n");
    fprintf(stderr, "       --sr-model PATH text super-resolution GGUF for low-DPI upscaling (NAFNet+PixelShuffle)\n");
    fprintf(stderr, "  --pan-sr FILE    standalone PAN super-resolution: upscale image, write PGM to stdout\n");
    fprintf(stderr, "                   (needs --pan-model PATH: PAN GGUF, Pixel Attention Network, 2x or 4x)\n");
    fprintf(stderr, "  --pan-model PATH PAN super-resolution GGUF (used with --pan-sr)\n");
    fprintf(stderr, "  --sam2 FILE      SAM 2.1 segmentation: object mask of FILE (0/255 image) on stdout\n");
    fprintf(stderr, "                   (needs --sam2-model M: GGUF path or registry name, e.g. sam2.1-hiera-tiny;\n");
    fprintf(stderr, "                   prompts: --sam2-point X,Y[:LABEL] (repeat; label 1 object, 0 background)\n");
    fprintf(stderr, "                   and/or --sam2-box X0,Y0,X1,Y1, in image pixels; --sam2-multimask writes\n");
    fprintf(stderr, "                   the best-scored of SAM's three alternatives instead of its single mask)\n");
    fprintf(stderr, "  --dat-sr FILE    standalone DAT super-resolution: upscale image, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --dat-model PATH: DAT GGUF, Dual Aggregation Transformer, 2x)\n");
    fprintf(stderr, "  --dat-model PATH DAT super-resolution GGUF (used with --dat-sr)\n");
    fprintf(stderr, "  --hat-sr FILE    standalone HAT super-resolution: upscale image, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --hat-model PATH: HAT GGUF, Hybrid Attention Transformer, 4x)\n");
    fprintf(stderr, "  --hat-model PATH HAT super-resolution GGUF (used with --hat-sr)\n");
    fprintf(stderr, "  --safmn-sr FILE  standalone SAFMN super-resolution: upscale image, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --safmn-model PATH: SAFMN GGUF, 4x)\n");
    fprintf(stderr, "  --safmn-model PATH SAFMN super-resolution GGUF (used with --safmn-sr)\n");
    fprintf(stderr, "  --esrgan-sr FILE standalone Real-ESRGAN super-resolution: upscale image, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --esrgan-model PATH: Real-ESRGAN GGUF, 4x)\n");
    fprintf(stderr, "  --esrgan-model PATH Real-ESRGAN super-resolution GGUF (used with --esrgan-sr)\n");
    fprintf(stderr, "  --swinir-sr FILE standalone SwinIR super-resolution: upscale image, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --swinir-model PATH: SwinIR GGUF, Swin Transformer, 2x/3x/4x)\n");
    fprintf(stderr, "  --swinir-model PATH SwinIR super-resolution GGUF (used with --swinir-sr)\n");
    fprintf(stderr, "  --tbsrn-sr FILE  standalone TBSRN text-line SR: upscale text crop, write PPM to stdout\n");
    fprintf(stderr, "                   (needs --tbsrn-model PATH: TBSRN GGUF, Telescope, fixed 4x)\n");
    fprintf(stderr, "  --tbsrn-model PATH TBSRN text-line super-resolution GGUF (used with --tbsrn-sr)\n");
    fprintf(stderr,
            "  --nafnet-denoise FILE standalone NAFNet denoise (the --denoise pipeline engine): write PPM to stdout\n");
    fprintf(stderr, "                   (needs --nafnet-model PATH: NAFNet-SIDD GGUF)\n");
    fprintf(stderr, "  --nafnet-model PATH NAFNet denoising GGUF (used with --nafnet-denoise)\n");
    fprintf(stderr, "  --ocr-det MODEL  general OCR: text detection model (DBNet/surya-det)\n");
    fprintf(stderr, "  --ocr-rec MODEL  general OCR: text recognition model (TrOCR, e.g. trocr-printed)\n");
    fprintf(stderr,
            "  --ocr-layout M   RT-DETR layout GGUF: enables region routing + markdown assembly (flat pipeline)\n");
    fprintf(stderr, "  --ocr-table M    table-cell OCR GGUF: routes layout table regions to the table parser\n");
    fprintf(stderr, "  --ocr-formula M  formula GGUF: routes layout formula regions to PP-FormulaNet\n");
    fprintf(stderr, "  --ocr-markdown   print the assembled document markdown after the region text\n");
    fprintf(stderr, "  --ocr-cls MODEL  optional line-orientation classifier (PP-LCNet 0/180) for --ocr-engine "
                    "ppocrv6\n");
    fprintf(stderr, "                   use with --ocr IMAGE: detects text regions then recognizes each crop\n");
    fprintf(stderr, "  --conf N         confidence threshold for detection (default: 0.5)\n");
    fprintf(stderr, "  --auto-download  download model automatically if not found\n");
    fprintf(stderr, "  --offline        never access the network: use local paths / cached models only\n");
    fprintf(stderr, "                   (also CRISPEMBED_OFFLINE=1 or HF_HUB_OFFLINE=1)\n");
    fprintf(stderr, "  --accept-license SPDX  pre-accept a restricted license (e.g. cc-by-nc-4.0, gemma)\n");
    fprintf(stderr,
            "                          required for non-commercial / vendor-licensed models in non-TTY mode.\n");
    fprintf(stderr, "                          alternatively set the CRISPEMBED_ACCEPT_LICENSE env var.\n");
    fprintf(stderr, "  --list-models    list available models (license column marks * for restricted)\n");
    fprintf(stderr, "  --cache-dir DIR  set model cache directory\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Model names (auto-download from HuggingFace):\n");
    fprintf(stderr, "  all-MiniLM-L6-v2, gte-small, arctic-embed-xs,\n");
    fprintf(stderr, "  multilingual-e5-small, pixie-rune-v1, arctic-embed-l-v2,\n");
    fprintf(stderr, "  octen-0.6b, f2llm-v2-80m, f2llm-v2-160m, f2llm-v2-330m, f2llm-v2-0.6b,\n");
    fprintf(stderr, "  jina-v5-nano, jina-v5-small,\n");
    fprintf(stderr, "  harrier-0.6b, harrier-270m, qwen3-embed-0.6b,\n");
    fprintf(stderr, "  lfm2-embed, lfm2-embed-q4k,\n");
    fprintf(stderr, "  yunet (face detection, 0.2 MB)\n");
    fprintf(stderr, "  uni-mumer-qwen3-vl-2b, uni-mumer-qwen2.5-vl-3b (handwritten math OCR)\n");
    fprintf(stderr, "  texteller-3 (printed+handwritten math OCR, 310M)\n");
    inpaint_cli::print_help(stderr);
    doc_split_cli::print_help(stderr);
#ifdef CRISP_AR_FULL
    fprintf(stderr, "  --nlp LANG MODEL  Analyze ar, he, grc, la or fa as JSON (experimental)\n");
    fprintf(stderr, "  --arabic-nlp MODEL  Analyze Arabic text as JSON (experimental)\n");
#endif
    diacritize_cli::print_help(stderr);
    fprintf(stderr, "\n");
}

// Real CLI body. Wrapped by main() below so every return routes through
// core_util::clean_exit — skipping ggml's global GPU-device static-dtor teardown
// (Metal residency assert / CUDA use-after-free) after results are printed. Any
// crispembed_free()/engine free() inside this body still runs first.
static int cli_main(int argc, char ** argv) {
    if (inpaint_cli::requested(argc, argv)) return inpaint_cli::run(argc, argv);
    std::string model_arg;
    std::string file_path;
    std::string prefix;
    bool prefix_set = false; // true if --prefix was explicitly provided
    std::string role;        // --role query|passage: which of the model's own prefixes to apply
    std::string rerank_query;
    std::string biencoder_query;
    std::vector<std::string> texts;
    int n_threads = 1;
    bool threads_set = false;
    int output_dim = 0; // 0 = model default
    int top_n = 0;      // 0 = all
    bool json_output = false;
    bool print_dim = false;
    bool print_capabilities = false;
    bool auto_download = false;
    std::string accepted_license; // for cc-by-nc-*, gemma, etc.
    bool sparse_mode = false;
    bool colbert_mode = false;
    bool tokens_raw_mode = false;
    bool align_mode = false;
    crispembed_word_align_params align_params = crispembed_word_align_default_params();
    bool fill_mask_mode = false;
    std::string decision_request;
    bool systemone_mode = false;
    std::string systemone_request;
    std::string moedern_role;
    bool moedern_score = false;
    int mask_top_k = 5;
    std::string audio_path;     // .raw float32 16 kHz mono PCM
    std::string image_raw_path; // preprocessed float32 patches, n_patches x 1536
    std::string grid_thw_arg;
    std::string image_path;                                  // JPG/PNG/BMP — in-process preprocessor
    std::string face_path;                                   // face image for CNN face recognition
    std::string detect_path;                                 // image for face detection
    std::string ocr_path;                                    // image for unified math OCR (auto-detect arch)
    std::string hmer_path;                                   // image for handwritten math OCR (HMER)
    std::string bttr_path;                                   // image for handwritten math OCR (BTTR)
    std::string layout_path;                                 // image for layout detection
    std::string table_path;                                  // image for table structure recognition
    std::string ner_text;                                    // text for NER extraction
    std::string ner_labels = "person,organization,location"; // comma-separated entity types
    float ner_threshold = 0.5f;
    std::string kie_path;   // image for KIE extraction
    std::string kie_labels; // comma-separated field names (defaults to ner_labels)
    float kie_threshold = 0.5f;
    std::string lilt_path;           // JSON file for LiLT token classification
    std::string det_model;           // detection model for --face-pipeline
    bool accept_biometric = false;   // --accept-biometric: ack face-recognition use
    std::string ocr_det_path;        // general OCR: text detection model (DBNet)
    std::string ocr_rec_path;        // general OCR: text recognition model (TrOCR)
    std::string ocr_cls_path;        // optional line-orientation classifier (PP-LCNet 0/180)
    std::string ocr_layout_path;     // optional RT-DETR layout GGUF (enables region routing)
    std::string ocr_table_path;      // optional table-cell OCR GGUF (routes layout table regions)
    std::string ocr_formula_path;    // optional formula GGUF (routes layout formula regions)
    bool ocr_markdown = false;       // print the assembled document markdown after regions
    bool cleanup_mode = false;       // --cleanup: preprocess before OCR
    cleanup_overrides cleanup_ov;    // --no-deskew / --binarize / ... recipe tweaks
    bool image_deskew = false;       // --deskew: deskew before --image embedding
    std::string cleanup_only_path;   // --cleanup-only FILE: standalone cleanup
    std::string detect_split_path;   // --detect-split FILE: report two-up page split
    std::string detect_content_path; // --detect-content FILE: report content bbox
    std::string ocr_pipeline_path;   // --ocr-pipeline FILE: full orchestrator
#ifdef CRISP_AR_FULL
    std::string arabic_model, nlp_language = "ar";
#endif
    diacritize_cli::options diacritize;     // --diacritize MODEL
    doc_split_cli::options doc_split;       // --doc-split MODEL and its page inputs
    bool pipeline_denoise = false;          // --denoise: NAFNet tier-2 in the pipeline
    std::string sr_model;                   // --sr-model: text super-resolution GGUF
    std::string pan_model;                  // --pan-model: PAN super-resolution GGUF
    std::string pan_sr_path;                // --pan-sr FILE: standalone PAN upscaling
    std::string sam2_model;                 // --sam2-model: SAM 2.1 GGUF or registry name
    std::string sam2_path;                  // --sam2 FILE: SAM 2.1 segmentation
    std::vector<std::string> oxr_doc_pages; // --oxr-document FILE (repeatable): native OXR document route
    std::string oxr_doc_layout, oxr_doc_layout_model, oxr_doc_options, oxr_doc_format = "upstream";
    std::vector<float> sam2_points; // --sam2-point X,Y[:LABEL] (repeatable), image pixels
    std::vector<int> sam2_labels;
    std::vector<float> sam2_box;     // --sam2-box X0,Y0,X1,Y1
    bool sam2_multimask = false;     // --sam2-multimask
    std::string dat_model;           // --dat-model: DAT super-resolution GGUF
    std::string dat_sr_path;         // --dat-sr FILE: standalone DAT upscaling
    std::string hat_model;           // --hat-model: HAT super-resolution GGUF
    std::string hat_sr_path;         // --hat-sr FILE: standalone HAT upscaling
    std::string safmn_model;         // --safmn-model: SAFMN super-resolution GGUF
    std::string safmn_sr_path;       // --safmn-sr FILE: standalone SAFMN upscaling
    std::string esrgan_model;        // --esrgan-model: Real-ESRGAN super-resolution GGUF
    std::string esrgan_sr_path;      // --esrgan-sr FILE: standalone Real-ESRGAN upscaling
    std::string swinir_model;        // --swinir-model: SwinIR super-resolution GGUF
    std::string swinir_sr_path;      // --swinir-sr FILE: standalone SwinIR upscaling
    std::string tbsrn_model;         // --tbsrn-model: TBSRN text-line SR GGUF
    std::string tbsrn_sr_path;       // --tbsrn-sr FILE: standalone TBSRN upscaling
    std::string restormer_model;     // --restormer MODEL: Restormer image restoration GGUF
    std::string restormer_path;      // --restormer FILE: standalone Restormer processing
    std::string scunet_model;        // --scunet-model MODEL: SCUNet denoising GGUF
    std::string scunet_path;         // --scunet-denoise FILE: standalone SCUNet denoising
    std::string nafnet_model;        // --nafnet-model MODEL: NAFNet denoising GGUF
    std::string nafnet_path;         // --nafnet-denoise FILE: standalone NAFNet denoising
    std::string instructir_model;    // --instructir-model MODEL: InstructIR restoration GGUF
    std::string instructir_path;     // --instructir FILE: standalone InstructIR processing
    int instructir_task = 0;         // --instructir-task N: task 0-6
    std::string adair_model;         // --adair-model MODEL: AdaIR restoration GGUF
    std::string adair_path;          // --adair FILE: standalone AdaIR processing
    std::string pix2struct_path;     // --pix2struct FILE: Pix2Struct document understanding
    int pix2struct_max_tokens = 256; // --pix2struct-max-tokens N
    int ocr_max_tokens = 0;          // --ocr-max-tokens N (0 = engine default)
    std::string ocr_prompt;          // --ocr-prompt TEXT ("" = engine default)
    std::string muharaf_lm_path;     // --muharaf-lm FILE (opt-in char 5-gram LM decoder)
    std::string pipeline_vlm_model;  // --vlm-model NAME: VLM escalation engine GGUF
    int pipeline_vlm_engine = 0;     // --vlm-engine: 0=got 1=glm 2=qwen2vl 3=internvl2
    int pipeline_min_chars = -1;     // --ocr-min-chars: accept-gate override (-1 = default)
    float pipeline_min_conf = -1.0f; // --ocr-min-conf: accept-gate override (-1 = default)
    std::string lid_model;           // --lid-model: text LID for language routing
    std::string truecase_model;      // --truecase-model: post-OCR truecasing
    std::string tess_model_dir;      // --tess-model-dir: tesseract models directory
    std::string punct_model;         // --punct-model: post-process OCR with punctuation
    std::string output_format;       // --output-format: text/hocr/alto
    std::string pipeline_engine;     // --ocr-engine NAME
    bool tesseract_pageseg = false;  // --tesseract-pageseg
    std::string pdf_dpi_path;        // --pdf-dpi FILE
    std::string find_skew_path;      // --find-skew FILE
    std::string dewarp_path;         // --dewarp FILE
    std::string tps_dewarp_model;    // --tps-dewarp MODEL FILE
    std::string tps_dewarp_path;
    std::string flatten_page_model; // --flatten-page MODEL FILE (UVDoc)
    std::string flatten_page_path;
    std::string table_detect_model; // --table-detect MODEL FILE (HeOCR scan-table detector)
    std::string table_detect_path;
    std::string cc_detect_path; // --cc-detect FILE
    bool face_pipeline_mode = false;
    float conf_threshold = 0.5f;
    std::string lora_adapter;     // LoRA adapter name (--lora)
    bool list_lora = false;       // --list-lora
    bool gpu_backend_set = false; // --gpu-backend was given explicitly (T18)

    for (int i = 1; i < argc; i++) {
        bool handled = true;
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_arg = argv[++i];
        } else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            file_path = argv[++i];
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
            threads_set = true;
        } else if (strcmp(argv[i], "--gpu-backend") == 0 && i + 1 < argc) {
            crispembed_set_gpu_backend(argv[++i]);
            gpu_backend_set = true;
        } else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            output_dim = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) {
            prefix = argv[++i];
            prefix_set = true;
        } else if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) {
            role = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0) {
            json_output = true;
        } else if (strcmp(argv[i], "--dim") == 0) {
            print_dim = true;
        } else if (strcmp(argv[i], "--capabilities") == 0) {
            print_capabilities = true;
        } else if (strcmp(argv[i], "--sparse") == 0) {
            sparse_mode = true;
        } else if (strcmp(argv[i], "--colbert") == 0) {
            colbert_mode = true;
        } else if (strcmp(argv[i], "--align") == 0) {
            align_mode = true;
        } else if (strcmp(argv[i], "--align-method") == 0 && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v != "awesome" && v != "simalign") {
                fprintf(stderr, "error: --align-method must be awesome or simalign\n");
                return 1;
            }
            align_params.method = v == "awesome" ? CRISPEMBED_WORD_ALIGN_AWESOME : CRISPEMBED_WORD_ALIGN_SIMALIGN;
        } else if (strcmp(argv[i], "--align-matching") == 0 && i + 1 < argc) {
            static const char * const names[] = { "inter", "itermax", "mwmf", "fwd", "rev" }; // enum order
            const auto it = std::find(std::begin(names), std::end(names), std::string(argv[++i]));
            if (it == std::end(names)) {
                fprintf(stderr, "error: --align-matching must be inter, itermax, mwmf, fwd or rev\n");
                return 1;
            }
            align_params.matching = (int)(it - std::begin(names));
        } else if ((strcmp(argv[i], "--align-layer") == 0 || strcmp(argv[i], "--align-window") == 0) && i + 1 < argc) {
            const char * const name = argv[i];
            char * end = nullptr;
            const long value = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end || value < 0 || value > 1000000) {
                fprintf(stderr, "error: %s must be a number from 0\n", name);
                return 1;
            }
            (strcmp(name, "--align-layer") == 0 ? align_params.layer : align_params.window) = (int)value;
        } else if (strcmp(argv[i], "--tokens-raw") == 0) {
            tokens_raw_mode = true;
        } else if (strcmp(argv[i], "--systemone") == 0 && i + 1 < argc) {
            systemone_mode = true;
            systemone_request = argv[++i];
        } else if (strcmp(argv[i], "--moedern") == 0 && i + 1 < argc) {
            moedern_role = argv[++i];
        } else if (strcmp(argv[i], "--moedern-score") == 0) {
            moedern_score = true;
        } else if (strcmp(argv[i], "--decide") == 0 && i + 1 < argc) {
            decision_request = argv[++i];
        } else if (strcmp(argv[i], "--fill-mask") == 0) {
            fill_mask_mode = true;
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            mask_top_k = atoi(argv[++i]);
            if (mask_top_k <= 0 || mask_top_k > 65536) {
                fprintf(stderr, "error: --top-k must be between 1 and 65536\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--rerank") == 0 && i + 1 < argc) {
            rerank_query = argv[++i];
        } else if (strcmp(argv[i], "--biencoder") == 0 && i + 1 < argc) {
            biencoder_query = argv[++i];
        } else if (strcmp(argv[i], "--top-n") == 0 && i + 1 < argc) {
            top_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) {
            audio_path = argv[++i];
        } else if (strcmp(argv[i], "--image-raw") == 0 && i + 1 < argc) {
            image_raw_path = argv[++i];
        } else if (strcmp(argv[i], "--grid-thw") == 0 && i + 1 < argc) {
            grid_thw_arg = argv[++i];
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            image_path = argv[++i];
        } else if (strcmp(argv[i], "--face") == 0 && i + 1 < argc) {
            face_path = argv[++i];
        } else if (strcmp(argv[i], "--detect") == 0 && i + 1 < argc) {
            detect_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr") == 0 && i + 1 < argc) {
            ocr_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-prompt") == 0 && i + 1 < argc) {
            ocr_prompt = argv[++i];
        } else if (strcmp(argv[i], "--ocr-max-tokens") == 0 && i + 1 < argc) {
            ocr_max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--muharaf-lm") == 0 && i + 1 < argc) {
            muharaf_lm_path = argv[++i];
        } else if (strcmp(argv[i], "--hmer") == 0 && i + 1 < argc) {
            hmer_path = argv[++i];
        } else if (strcmp(argv[i], "--bttr") == 0 && i + 1 < argc) {
            bttr_path = argv[++i];
        } else if (strcmp(argv[i], "--pix2struct") == 0 && i + 1 < argc) {
            pix2struct_path = argv[++i];
        } else if (strcmp(argv[i], "--pix2struct-max-tokens") == 0 && i + 1 < argc) {
            pix2struct_max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--layout") == 0 && i + 1 < argc) {
            layout_path = argv[++i];
        } else if (strcmp(argv[i], "--table") == 0 && i + 1 < argc) {
            table_path = argv[++i];
        } else if (strcmp(argv[i], "--ner") == 0 && i + 1 < argc) {
            ner_text = argv[++i];
        } else if (strcmp(argv[i], "--ner-labels") == 0 && i + 1 < argc) {
            ner_labels = argv[++i];
        } else if (strcmp(argv[i], "--ner-threshold") == 0 && i + 1 < argc) {
            ner_threshold = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--kie") == 0 && i + 1 < argc) {
            kie_path = argv[++i];
        } else if (strcmp(argv[i], "--kie-labels") == 0 && i + 1 < argc) {
            kie_labels = argv[++i];
        } else if (strcmp(argv[i], "--kie-threshold") == 0 && i + 1 < argc) {
            kie_threshold = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--lilt") == 0 && i + 1 < argc) {
            lilt_path = argv[++i];
        } else if (strcmp(argv[i], "--det") == 0 && i + 1 < argc) {
            det_model = argv[++i];
        } else if (strcmp(argv[i], "--face-pipeline") == 0) {
            face_pipeline_mode = true;
        } else if (strcmp(argv[i], "--accept-biometric") == 0) {
            accept_biometric = true;
        } else if (strcmp(argv[i], "--pdf-dpi") == 0 && i + 1 < argc) {
            pdf_dpi_path = argv[++i];
        } else if (strcmp(argv[i], "--find-skew") == 0 && i + 1 < argc) {
            find_skew_path = argv[++i];
        } else if (strcmp(argv[i], "--dewarp") == 0 && i + 1 < argc) {
            dewarp_path = argv[++i];
        } else if (strcmp(argv[i], "--tps-dewarp") == 0 && i + 2 < argc) {
            tps_dewarp_model = argv[++i];
            tps_dewarp_path = argv[++i];
        } else if (strcmp(argv[i], "--flatten-page") == 0 && i + 2 < argc) {
            flatten_page_model = argv[++i];
            flatten_page_path = argv[++i];
        } else if (strcmp(argv[i], "--table-detect") == 0 && i + 2 < argc) {
            table_detect_model = argv[++i];
            table_detect_path = argv[++i];
        } else if (strcmp(argv[i], "--cc-detect") == 0 && i + 1 < argc) {
            cc_detect_path = argv[++i];
        } else if (strcmp(argv[i], "--cleanup") == 0) {
            cleanup_mode = true;
        } else if (strcmp(argv[i], "--no-deskew") == 0) {
            cleanup_ov.no_deskew = true;
        } else if (strcmp(argv[i], "--no-crop-borders") == 0) {
            cleanup_ov.no_crop = true;
        } else if (strcmp(argv[i], "--no-whiten") == 0) {
            cleanup_ov.no_whiten = true;
        } else if (strcmp(argv[i], "--binarize") == 0) {
            cleanup_ov.binarize = true;
        } else if (strcmp(argv[i], "--no-deskew-consensus") == 0) {
            cleanup_ov.no_consensus = true;
        } else if (strcmp(argv[i], "--deskew-max-angle") == 0 && i + 1 < argc) {
            cleanup_ov.deskew_max_angle = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--deskew") == 0) {
            image_deskew = true;
        } else if (strcmp(argv[i], "--punct-model") == 0 && i + 1 < argc) {
            punct_model = argv[++i];
        } else {
            handled = false;
        }
        // MSVC caps nested blocks (C1061); the option chain is split in two.
#ifdef CRISP_AR_FULL
        if (!handled && (strcmp(argv[i], "--arabic-nlp") == 0 || strcmp(argv[i], "--nlp") == 0)) {
            const bool generic = strcmp(argv[i], "--nlp") == 0;
            if (!arabic_model.empty() || i + (generic ? 2 : 1) >= argc) return 1;
            if (generic) nlp_language = argv[++i];
            arabic_model = argv[++i];
            continue;
        }
#endif
        if (handled || doc_split_cli::parse(argc, argv, i, doc_split) ||
            diacritize_cli::parse(argc, argv, i, diacritize))
            continue;
        if (strcmp(argv[i], "--output-format") == 0 && i + 1 < argc) {
            output_format = argv[++i];
        } else if (strcmp(argv[i], "--cleanup-only") == 0 && i + 1 < argc) {
            cleanup_only_path = argv[++i];
        } else if (strcmp(argv[i], "--detect-split") == 0 && i + 1 < argc) {
            detect_split_path = argv[++i];
        } else if (strcmp(argv[i], "--detect-content") == 0 && i + 1 < argc) {
            detect_content_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-pipeline") == 0 && i + 1 < argc) {
            ocr_pipeline_path = argv[++i];
            doc_split.ocr.push_back(ocr_pipeline_path);
        } else if (strcmp(argv[i], "--ocr-engine") == 0 && i + 1 < argc) {
            pipeline_engine = argv[++i];
        } else if (strcmp(argv[i], "--lid-model") == 0 && i + 1 < argc) {
            lid_model = argv[++i];
        } else if (strcmp(argv[i], "--truecase-model") == 0 && i + 1 < argc) {
            truecase_model = argv[++i];
        } else if (strcmp(argv[i], "--tess-model-dir") == 0 && i + 1 < argc) {
            tess_model_dir = argv[++i];
        } else if (strcmp(argv[i], "--tesseract-pageseg") == 0) {
            tesseract_pageseg = true;
        } else if (strcmp(argv[i], "--denoise") == 0) {
            pipeline_denoise = true;
        } else if (strcmp(argv[i], "--sr-model") == 0 && i + 1 < argc) {
            sr_model = argv[++i];
        } else if (strcmp(argv[i], "--pan-model") == 0 && i + 1 < argc) {
            pan_model = argv[++i];
        } else if (strcmp(argv[i], "--sam2-model") == 0 && i + 1 < argc) {
            sam2_model = argv[++i];
        } else if (strcmp(argv[i], "--oxr-document") == 0 && i + 1 < argc) {
            oxr_doc_pages.push_back(argv[++i]);
        } else if (strcmp(argv[i], "--oxr-layout") == 0 && i + 1 < argc) {
            oxr_doc_layout = argv[++i];
        } else if (strcmp(argv[i], "--oxr-layout-model") == 0 && i + 1 < argc) {
            oxr_doc_layout_model = argv[++i];
        } else if (strcmp(argv[i], "--oxr-doc-options") == 0 && i + 1 < argc) {
            oxr_doc_options = argv[++i];
        } else if (strcmp(argv[i], "--oxr-doc-format") == 0 && i + 1 < argc) {
            oxr_doc_format = argv[++i];
        } else if (strcmp(argv[i], "--sam2") == 0 && i + 1 < argc) {
            sam2_path = argv[++i];
        } else if (strcmp(argv[i], "--sam2-point") == 0 && i + 1 < argc) {
            float x = 0, y = 0;
            int label = 1;
            if (sscanf(argv[++i], "%f,%f:%d", &x, &y, &label) < 2) {
                fprintf(stderr, "error: --sam2-point expects X,Y or X,Y:LABEL\n");
                return 1;
            }
            sam2_points.insert(sam2_points.end(), { x, y });
            sam2_labels.push_back(label);
        } else if (strcmp(argv[i], "--sam2-box") == 0 && i + 1 < argc) {
            float b[4];
            if (sscanf(argv[++i], "%f,%f,%f,%f", &b[0], &b[1], &b[2], &b[3]) != 4) {
                fprintf(stderr, "error: --sam2-box expects X0,Y0,X1,Y1\n");
                return 1;
            }
            sam2_box.assign(b, b + 4);
        } else if (strcmp(argv[i], "--sam2-multimask") == 0) {
            sam2_multimask = true;
        } else if (strcmp(argv[i], "--dat-model") == 0 && i + 1 < argc) {
            dat_model = argv[++i];
        } else if (strcmp(argv[i], "--dat-sr") == 0 && i + 1 < argc) {
            dat_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--hat-model") == 0 && i + 1 < argc) {
            hat_model = argv[++i];
        } else if (strcmp(argv[i], "--hat-sr") == 0 && i + 1 < argc) {
            hat_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--safmn-model") == 0 && i + 1 < argc) {
            safmn_model = argv[++i];
        } else if (strcmp(argv[i], "--safmn-sr") == 0 && i + 1 < argc) {
            safmn_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--esrgan-model") == 0 && i + 1 < argc) {
            esrgan_model = argv[++i];
        } else if (strcmp(argv[i], "--esrgan-sr") == 0 && i + 1 < argc) {
            esrgan_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--pan-sr") == 0 && i + 1 < argc) {
            pan_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--swinir-model") == 0 && i + 1 < argc) {
            swinir_model = argv[++i];
        } else if (strcmp(argv[i], "--swinir-sr") == 0 && i + 1 < argc) {
            swinir_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--tbsrn-model") == 0 && i + 1 < argc) {
            tbsrn_model = argv[++i];
        } else if (strcmp(argv[i], "--tbsrn-sr") == 0 && i + 1 < argc) {
            tbsrn_sr_path = argv[++i];
        } else if (strcmp(argv[i], "--restormer") == 0 && i + 1 < argc) {
            restormer_model = argv[++i];
        } else if (strcmp(argv[i], "--restormer-input") == 0 && i + 1 < argc) {
            restormer_path = argv[++i];
        } else if (strcmp(argv[i], "--scunet-model") == 0 && i + 1 < argc) {
            scunet_model = argv[++i];
        } else if (strcmp(argv[i], "--scunet-denoise") == 0 && i + 1 < argc) {
            scunet_path = argv[++i];
        } else if (strcmp(argv[i], "--nafnet-model") == 0 && i + 1 < argc) {
            nafnet_model = argv[++i];
        } else if (strcmp(argv[i], "--nafnet-denoise") == 0 && i + 1 < argc) {
            nafnet_path = argv[++i];
        } else if (strcmp(argv[i], "--instructir-model") == 0 && i + 1 < argc) {
            instructir_model = argv[++i];
        } else if (strcmp(argv[i], "--instructir") == 0 && i + 1 < argc) {
            instructir_path = argv[++i];
        } else if (strcmp(argv[i], "--instructir-task") == 0 && i + 1 < argc) {
            instructir_task = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--adair-model") == 0 && i + 1 < argc) {
            adair_model = argv[++i];
        } else if (strcmp(argv[i], "--adair") == 0 && i + 1 < argc) {
            adair_path = argv[++i];
        } else if (strcmp(argv[i], "--vlm-model") == 0 && i + 1 < argc) {
            pipeline_vlm_model = argv[++i];
        } else if (strcmp(argv[i], "--vlm-engine") == 0 && i + 1 < argc) {
            pipeline_vlm_engine = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ocr-min-chars") == 0 && i + 1 < argc) {
            pipeline_min_chars = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ocr-min-conf") == 0 && i + 1 < argc) {
            pipeline_min_conf = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ocr-det") == 0 && i + 1 < argc) {
            ocr_det_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-rec") == 0 && i + 1 < argc) {
            ocr_rec_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-cls") == 0 && i + 1 < argc) {
            ocr_cls_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-layout") == 0 && i + 1 < argc) {
            ocr_layout_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-table") == 0 && i + 1 < argc) {
            ocr_table_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-formula") == 0 && i + 1 < argc) {
            ocr_formula_path = argv[++i];
        } else if (strcmp(argv[i], "--ocr-markdown") == 0) {
            ocr_markdown = true;
        } else if (strcmp(argv[i], "--conf") == 0 && i + 1 < argc) {
            conf_threshold = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            lora_adapter = argv[++i];
        } else if (strcmp(argv[i], "--list-lora") == 0) {
            list_lora = true;
        } else if (strcmp(argv[i], "--auto-download") == 0) {
            auto_download = true;
        } else if (strcmp(argv[i], "--offline") == 0) {
            crispembed_mgr::set_offline(true);
        } else if (strcmp(argv[i], "--accept-license") == 0 && i + 1 < argc) {
            accepted_license = argv[++i];
        } else if (strcmp(argv[i], "--list-models") == 0) {
            crispembed_mgr::list_models();
            return 0;
        } else if (strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
#ifdef _WIN32
            _putenv_s("CRISPEMBED_CACHE_DIR", argv[++i]);
#else
            setenv("CRISPEMBED_CACHE_DIR", argv[++i], 1);
#endif
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            // Anything else is an input text. An unrecognised "--option" lands
            // here too, and in image modes (--ocr, --ocr-pipeline, ...) texts
            // are never read, so a typo'd or unsupported flag — and its value —
            // vanished without a trace (issue #56: --ocr-prompt did not exist
            // yet and the run looked like the prompt was ignored). Keep the
            // text semantics, but say so.
            if (argv[i][0] == '-' && argv[i][1] == '-' && argv[i][2] != '\0') {
                fprintf(stderr,
                        "warning: unknown option '%s' (or missing value) is treated as input text; "
                        "see --help\n",
                        argv[i]);
            }
            texts.push_back(argv[i]);
        }
    }

    // Default thread count when -t is not given: min(4, cores), for EVERY
    // lane. The blanket `n_threads = 1` default silently regressed the
    // PP-OCRv6 pipeline in v0.17.7 (issue #45, +18% wall on an idle M4):
    // until the O13b audit the det/rec/orientation engines DROPPED their
    // thread parameter, so their CPU ggml graphs ran at ggml's own default
    // of 4 threads — honoring the parameter then pinned them to the CLI's 1.
    // min(4, hardware_concurrency) restores exactly the pre-audit effective
    // behavior on >=4-core machines and matches the G5 embed-lane default
    // (measured there 2026-08-05: byte-identical output, CPU one-shots up to
    // 3x faster). ggml threading partitions rows without changing any
    // element's reduction order, so decoded output is unchanged; an explicit
    // -t always wins, including -t 1.
    if (!threads_set) {
        unsigned hc = std::thread::hardware_concurrency();
        n_threads = (int)std::min(4u, hc ? hc : 1u);
    }

    // Standalone preprocessing commands (no model needed)
    if (!pdf_dpi_path.empty()) {
        int n_pages = 0;
        pdf_page_dpi_result * results = pdf_all_pages_dpi(pdf_dpi_path.c_str(), &n_pages);
        if (!results || n_pages <= 0) {
            fprintf(stderr, "error: cannot read PDF '%s'\n", pdf_dpi_path.c_str());
            return 1;
        }
        printf("{\"pages\":[");
        for (int i = 0; i < n_pages; i++) {
            if (i > 0) printf(",");
            printf("{\"page\":%d,\"dpi\":%.1f,\"dpi_min\":%.1f,\"dpi_max\":%.1f,"
                   "\"n_images\":%d,\"page_width_pt\":%.1f,\"page_height_pt\":%.1f}",
                   i, results[i].dpi, results[i].dpi_min, results[i].dpi_max, results[i].n_images,
                   results[i].page_width_pt, results[i].page_height_pt);
        }
        printf("]}\n");
        pdf_dpi_free(results);
        return 0;
    }
    if (!find_skew_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(find_skew_path.c_str(), &w, &h, &ch, 1);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", find_skew_path.c_str());
            return 1;
        }
        float angle = 0, conf = 0;
        crispembed_find_skew(data, w, h, &angle, &conf);
        stbi_image_free(data);
        if (json_output)
            printf("{\"angle\":%.3f,\"confidence\":%.3f}\n", angle, conf);
        else
            printf("angle=%.3f deg  confidence=%.3f\n", angle, conf);
        return 0;
    }
    if (!dewarp_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(dewarp_path.c_str(), &w, &h, &ch, 1);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", dewarp_path.c_str());
            return 1;
        }
        std::vector<uint8_t> out(w * h);
        int ow = 0, oh = 0;
        int ret = crispembed_dewarp(data, w, h, out.data(), &ow, &oh);
        stbi_image_free(data);
        if (ret != 0) {
            fprintf(stderr, "dewarp failed (too few textlines?)\n");
            return 1;
        }
        // Write result as PGM to stdout
        core_imgout::emit(stdout, out.data(), ow, oh, 1, "dewarp");
        return 0;
    }
    if (!tps_dewarp_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(tps_dewarp_path.c_str(), &w, &h, &ch, 1);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", tps_dewarp_path.c_str());
            return 1;
        }
        std::vector<uint8_t> out(w * h);
        int ret = crispembed_tps_auto_dewarp(data, w, h, tps_dewarp_model.c_str(), out.data());
        stbi_image_free(data);
        if (ret != 0) {
            fprintf(stderr, "tps-dewarp failed\n");
            return 1;
        }
        core_imgout::emit(stdout, out.data(), w, h, 1, "dewarp");
        return 0;
    }
    if (!flatten_page_path.empty()) {
        if (!core_env::on("CRISPEMBED_UVDOC")) {
            fprintf(stderr, "error: --flatten-page needs CRISPEMBED_UVDOC=1 (UVDoc page flattening helper)\n");
            return 1;
        }
        int w = 0, h = 0, ch = 0;
        unsigned char * data = stbi_load(flatten_page_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", flatten_page_path.c_str());
            return 1;
        }
        // Registered registry names (e.g. heocr-flatten-uvdoc) auto-download
        // and verify like -m; an existing path is returned unchanged.
        const std::string flatten_model_path =
            crispembed_mgr::resolve_model(flatten_page_model, true, accepted_license);
        if (flatten_model_path.empty()) {
            fprintf(stderr, "error: cannot resolve flatten model %s\n", flatten_page_model.c_str());
            stbi_image_free(data);
            return 1;
        }
        void * uctx = crispembed_uvdoc_init(flatten_model_path.c_str(), n_threads);
        if (!uctx) {
            fprintf(stderr, "error: cannot load flatten model %s\n", flatten_model_path.c_str());
            stbi_image_free(data);
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0, och = 0;
        float bend = 0.0f;
        int rc = crispembed_uvdoc_flatten(uctx, data, w, h, ch, &out, &ow, &oh, &och, &bend);
        crispembed_uvdoc_free(uctx);
        if (rc < 0) {
            fprintf(stderr, "error: flatten-page failed\n");
            stbi_image_free(data);
            return 1;
        }
        if (rc == 0) {
            fprintf(stderr, "page is already flat (bend %.2f deg); emitting the page unchanged\n", bend);
            core_imgout::emit(stdout, data, w, h, ch, "flatten");
            stbi_image_free(data);
            return 0;
        }
        core_imgout::emit(stdout, out, ow, oh, och, "flatten");
        crispembed_uvdoc_free_image(out);
        stbi_image_free(data);
        return 0;
    }
    if (!table_detect_path.empty()) {
        if (!core_env::on("CRISPEMBED_HEOCR_TABLE_DET")) {
            fprintf(stderr,
                    "error: --table-detect needs CRISPEMBED_HEOCR_TABLE_DET=1 (HeOCR scan-table detector v1.3)\n");
            return 1;
        }
        int w = 0, h = 0, ch = 0;
        unsigned char * data = stbi_load(table_detect_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", table_detect_path.c_str());
            return 1;
        }
        const std::string table_model_path = crispembed_mgr::resolve_model(table_detect_model, true, accepted_license);
        if (table_model_path.empty()) {
            fprintf(stderr, "error: cannot resolve table detector model %s\n", table_detect_model.c_str());
            stbi_image_free(data);
            return 1;
        }
        void * tctx = crispembed_heocr_table_det_init(table_model_path.c_str(), n_threads);
        if (!tctx) {
            fprintf(stderr, "error: cannot load table detector model %s\n", table_model_path.c_str());
            stbi_image_free(data);
            return 1;
        }
        crispembed_heocr_table_box boxes[12];
        int n = crispembed_heocr_table_det_detect(tctx, data, w, h, ch, boxes, 12);
        crispembed_heocr_table_det_free(tctx);
        stbi_image_free(data);
        if (n < 0) {
            fprintf(stderr, "error: table-detect failed\n");
            return 1;
        }
        if (json_output) {
            printf("{\"tables\": [");
            for (int i = 0; i < n; i++) {
                printf("%s{\"score\": %.6f, \"box\": [%.3f, %.3f, %.3f, %.3f]}", i ? ", " : "", boxes[i].score,
                       boxes[i].x0, boxes[i].y0, boxes[i].x1, boxes[i].y1);
            }
            printf("]}\n");
        } else {
            printf("tables=%d\n", n);
            for (int i = 0; i < n; i++)
                printf("  %.6f %.3f %.3f %.3f %.3f\n", boxes[i].score, boxes[i].x0, boxes[i].y0, boxes[i].x1,
                       boxes[i].y1);
        }
        return 0;
    }
    if (!cc_detect_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(cc_detect_path.c_str(), &w, &h, &ch, 1);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", cc_detect_path.c_str());
            return 1;
        }
        int n = 0;
        crispembed_ocr_result * regions = crispembed_cc_detect(data, w, h, &n);
        stbi_image_free(data);
        if (json_output) {
            printf("[");
            for (int i = 0; i < n; i++) {
                if (i > 0) printf(",");
                printf("{\"x\":%.0f,\"y\":%.0f,\"w\":%.0f,\"h\":%.0f}", regions[i].x, regions[i].y, regions[i].w,
                       regions[i].h);
            }
            printf("]\n");
        } else {
            printf("detected %d text regions\n", n);
            for (int i = 0; i < n; i++)
                printf("  [%d] (%.0f, %.0f) %.0fx%.0f\n", i, regions[i].x, regions[i].y, regions[i].w, regions[i].h);
        }
        crispembed_cc_detect_free(regions);
        return 0;
    }
    if (!oxr_doc_pages.empty()) {
        if (model_arg.empty() || (oxr_doc_layout.empty() == oxr_doc_layout_model.empty())) {
            fprintf(stderr, "error: --oxr-document requires -m <oxr GGUF> and either --oxr-layout-model <OXR D-FINE "
                            "GGUF> (native layout) or --oxr-layout <D-FINE response JSON>\n");
            return 1;
        }
        std::ifstream lf;
        if (!oxr_doc_layout.empty()) lf.open(oxr_doc_layout, std::ios::binary);
        if (!oxr_doc_layout.empty() && !lf) {
            fprintf(stderr, "error: cannot read %s\n", oxr_doc_layout.c_str());
            return 1;
        }
        std::stringstream layout_buf;
        if (lf) layout_buf << lf.rdbuf();
        std::string layout = layout_buf.str();
        // Accept a frozen fixture {"response": {...}, "provenance": {...}} as well.
        const size_t key = layout.find("\"response\"");
        if (key != std::string::npos && layout.find("\"provenance\"") != std::string::npos) {
            const size_t start = layout.find('{', key);
            size_t depth = 0, end = start;
            bool in_str = false;
            for (; end < layout.size(); ++end) {
                const char c = layout[end];
                if (in_str) {
                    if (c == '\\')
                        ++end;
                    else if (c == '"')
                        in_str = false;
                } else if (c == '"')
                    in_str = true;
                else if (c == '{')
                    ++depth;
                else if (c == '}' && --depth == 0)
                    break;
            }
            layout = layout.substr(start, end - start + 1);
        }
        std::vector<unsigned char *> images;
        std::vector<const uint8_t *> ptrs;
        std::vector<int> ws, hs, cs;
        for (const auto & path : oxr_doc_pages) {
            int w = 0, h = 0, ch = 0;
            unsigned char * data = stbi_load(path.c_str(), &w, &h, &ch, 3);
            if (!data) {
                fprintf(stderr, "error: cannot load %s\n", path.c_str());
                for (auto * d : images) stbi_image_free(d);
                return 1;
            }
            images.push_back(data);
            ptrs.push_back(data);
            ws.push_back(w);
            hs.push_back(h);
            cs.push_back(3);
        }
        crispembed_oxr_context * octx = crispembed_oxr_init(model_arg.c_str(), n_threads);
        if (!octx) {
            for (auto * d : images) stbi_image_free(d);
            fprintf(stderr, "error: cannot load OXR model '%s' (CRISPEMBED_OXR=1 and license acceptance required)\n",
                    model_arg.c_str());
            return 1;
        }
        const char * json = crispembed_oxr_process_pages(octx, ptrs.data(), ws.data(), hs.data(), cs.data(),
                                                         (int)ptrs.size(), nullptr, nullptr, layout.c_str(),
                                                         oxr_doc_options.empty() ? nullptr : oxr_doc_options.c_str());
        for (auto * d : images) stbi_image_free(d);
        int rc = 0;
        if (!json) {
            fprintf(stderr, "error: %s\n", crispembed_oxr_last_error(octx));
            rc = 1;
        } else if (oxr_doc_format == "upstream") {
            printf("%s\n", json);
        } else {
            const char * rendered = crispembed_oxr_render_document(octx, oxr_doc_format.c_str());
            if (rendered)
                fputs(rendered, stdout);
            else {
                fprintf(stderr, "error: %s\n", crispembed_oxr_last_error(octx));
                rc = 1;
            }
        }
        crispembed_oxr_free(octx);
        return rc;
    }
    if (!sam2_path.empty()) {
        if (sam2_model.empty() || (sam2_labels.empty() && sam2_box.empty())) {
            fprintf(stderr, "error: --sam2 requires --sam2-model <model> and --sam2-point and/or --sam2-box\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(sam2_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", sam2_path.c_str());
            return 1;
        }
        sam2_model = crispembed_mgr::resolve_model(sam2_model, auto_download, accepted_license);
        if (sam2_model.empty()) {
            stbi_image_free(data);
            return 1;
        }
        void * sctx = crispembed_sam2_init(sam2_model.c_str(), n_threads);
        if (!sctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load SAM 2 model '%s'\n", sam2_model.c_str());
            return 1;
        }
        uint8_t * masks = nullptr;
        float scores[3] = { 0, 0, 0 };
        int count = 0;
        int rc = crispembed_sam2_process(sctx, data, w, h, sam2_points.data(), sam2_labels.data(),
                                         (int)sam2_labels.size(), sam2_box.empty() ? nullptr : sam2_box.data(),
                                         sam2_multimask ? 1 : 0, &masks, scores, &count);
        stbi_image_free(data);
        crispembed_sam2_free(sctx);
        if (rc != 0 || !masks || count < 1) {
            fprintf(stderr, "error: SAM 2 segmentation failed\n");
            return 1;
        }
        int best = 0;
        for (int i = 1; i < count; i++)
            if (scores[i] > scores[best]) best = i;
        fprintf(stderr, "sam2: mask %d of %d, predicted IoU %.4f\n", best, count, scores[best]);
        core_imgout::emit(stdout, masks + (size_t)best * w * h, w, h, 1, "sam2");
        crispembed_sam2_free_masks(masks);
        return 0;
    }
    if (!pan_sr_path.empty()) {
        if (pan_model.empty()) {
            fprintf(stderr, "error: --pan-sr requires --pan-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(pan_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", pan_sr_path.c_str());
            return 1;
        }
        void * pctx = crispembed_pan_sr_init(pan_model.c_str(), n_threads);
        if (!pctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load PAN model '%s'\n", pan_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_pan_sr_process(pctx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_pan_sr_free(pctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: PAN SR processing failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, ow, oh, 3, "pan-sr");
        crispembed_pan_sr_free_image(out);
        return 0;
    }
    if (!dat_sr_path.empty()) {
        if (dat_model.empty()) {
            fprintf(stderr, "error: --dat-sr requires --dat-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(dat_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", dat_sr_path.c_str());
            return 1;
        }
        void * dctx = crispembed_dat_sr_init(dat_model.c_str(), n_threads);
        if (!dctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load DAT model '%s'\n", dat_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_dat_sr_process(dctx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_dat_sr_free(dctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: DAT SR processing failed\n");
            return 1;
        }
        core_imgout::emit(stdout, out, ow, oh, 3, "dat-sr");
        crispembed_dat_sr_free_image(out);
        return 0;
    }
    if (!hat_sr_path.empty()) {
        if (hat_model.empty()) {
            fprintf(stderr, "error: --hat-sr requires --hat-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(hat_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", hat_sr_path.c_str());
            return 1;
        }
        void * hctx = crispembed_hat_sr_init(hat_model.c_str(), n_threads);
        if (!hctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load HAT model '%s'\n", hat_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_hat_sr_process(hctx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_hat_sr_free(hctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: HAT SR processing failed\n");
            return 1;
        }
        core_imgout::emit(stdout, out, ow, oh, 3, "hat-sr");
        crispembed_hat_sr_free_image(out);
        return 0;
    }
    if (!safmn_sr_path.empty()) {
        if (safmn_model.empty()) {
            fprintf(stderr, "error: --safmn-sr requires --safmn-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(safmn_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", safmn_sr_path.c_str());
            return 1;
        }
        void * sctx = crispembed_safmn_sr_init(safmn_model.c_str(), n_threads);
        if (!sctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load SAFMN model '%s'\n", safmn_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_safmn_sr_process(sctx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_safmn_sr_free(sctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: SAFMN SR processing failed\n");
            return 1;
        }
        core_imgout::emit(stdout, out, ow, oh, 3, "safmn-sr");
        crispembed_safmn_sr_free_image(out);
        return 0;
    }
    if (!esrgan_sr_path.empty()) {
        if (esrgan_model.empty()) {
            fprintf(stderr, "error: --esrgan-sr requires --esrgan-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(esrgan_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", esrgan_sr_path.c_str());
            return 1;
        }
        void * ectx = crispembed_esrgan_sr_init(esrgan_model.c_str(), n_threads);
        if (!ectx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load Real-ESRGAN model '%s'\n", esrgan_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_esrgan_sr_process(ectx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_esrgan_sr_free(ectx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: Real-ESRGAN SR processing failed\n");
            return 1;
        }
        core_imgout::emit(stdout, out, ow, oh, 3, "esrgan-sr");
        crispembed_esrgan_sr_free_image(out);
        return 0;
    }
    if (!swinir_sr_path.empty()) {
        if (swinir_model.empty()) {
            fprintf(stderr, "error: --swinir-sr requires --swinir-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(swinir_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", swinir_sr_path.c_str());
            return 1;
        }
        void * sctx = crispembed_swinir_sr_init(swinir_model.c_str(), n_threads);
        if (!sctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load SwinIR model '%s'\n", swinir_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_swinir_sr_process(sctx, data, w, h, 0, 0, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_swinir_sr_free(sctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: SwinIR SR processing failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, ow, oh, 3, "swinir-sr");
        crispembed_swinir_sr_free_image(out);
        return 0;
    }
    if (!tbsrn_sr_path.empty()) {
        if (tbsrn_model.empty()) {
            fprintf(stderr, "error: --tbsrn-sr requires --tbsrn-model <path>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(tbsrn_sr_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", tbsrn_sr_path.c_str());
            return 1;
        }
        void * tctx = crispembed_tbsrn_sr_init(tbsrn_model.c_str(), n_threads);
        if (!tctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load TBSRN model '%s'\n", tbsrn_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = crispembed_tbsrn_sr_process(tctx, data, w, h, &out, &ow, &oh);
        stbi_image_free(data);
        crispembed_tbsrn_sr_free(tctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: TBSRN SR processing failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, ow, oh, 3, "tbsrn-sr");
        crispembed_tbsrn_sr_free_image(out);
        return 0;
    }
    if (!restormer_path.empty()) {
        if (restormer_model.empty()) {
            fprintf(stderr, "error: --restormer-input requires --restormer <model>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(restormer_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", restormer_path.c_str());
            return 1;
        }
        void * rctx = crispembed_restormer_init(restormer_model.c_str(), n_threads);
        if (!rctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load Restormer model '%s'\n", restormer_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int rc = crispembed_restormer_process(rctx, data, w, h, 0, 0, &out);
        stbi_image_free(data);
        crispembed_restormer_free(rctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: Restormer processing failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, w, h, 3, "restormer");
        crispembed_restormer_free_image(out);
        return 0;
    }
    if (!scunet_path.empty()) {
        if (scunet_model.empty()) {
            fprintf(stderr, "error: --scunet-denoise requires --scunet-model <model>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(scunet_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", scunet_path.c_str());
            return 1;
        }
        void * sctx = crispembed_scunet_init(scunet_model.c_str(), n_threads);
        if (!sctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load SCUNet model '%s'\n", scunet_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int rc = crispembed_scunet_process(sctx, data, w, h, &out);
        stbi_image_free(data);
        crispembed_scunet_free(sctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: SCUNet denoising failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, w, h, 3, "scunet");
        crispembed_scunet_free_image(out);
        return 0;
    }
    if (!nafnet_path.empty()) {
        // Standalone NAFNet denoiser (the same engine --denoise runs in the OCR
        // pipeline), exposed here so its output image can be inspected/scored.
        if (nafnet_model.empty()) {
            fprintf(stderr, "error: --nafnet-denoise requires --nafnet-model <model>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(nafnet_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", nafnet_path.c_str());
            return 1;
        }
        nafnet_context * nctx = nafnet_init(nafnet_model.c_str(), n_threads);
        if (!nctx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load NAFNet model '%s'\n", nafnet_model.c_str());
            return 1;
        }
        std::vector<uint8_t> out((size_t)w * h * 3);
        int rc = nafnet_process(nctx, data, w, h, out.data());
        stbi_image_free(data);
        nafnet_free(nctx);
        if (rc != 0) {
            fprintf(stderr, "error: NAFNet denoising failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out.data(), w, h, 3, "nafnet");
        return 0;
    }
    if (!instructir_path.empty()) {
        if (instructir_model.empty()) {
            fprintf(stderr, "error: --instructir requires --instructir-model <model>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(instructir_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", instructir_path.c_str());
            return 1;
        }
        // Resolve registry names, not just paths: `instructir` is in the
        // auto-download registry but this flag passed its argument straight to
        // the loader, so the entry was unreachable from the CLI.
        instructir_model = crispembed_mgr::resolve_model(instructir_model, auto_download, accepted_license);
        if (instructir_model.empty()) {
            stbi_image_free(data);
            return 1;
        }
        void * ictx = crispembed_instructir_init(instructir_model.c_str(), n_threads);
        if (!ictx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load InstructIR model '%s'\n", instructir_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int rc = crispembed_instructir_process(ictx, instructir_task, data, w, h, &out);
        stbi_image_free(data);
        crispembed_instructir_free(ictx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: InstructIR processing failed (task=%d)\n", instructir_task);
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, w, h, 3, "instructir");
        crispembed_instructir_free_image(out);
        return 0;
    }
    if (!adair_path.empty()) {
        if (adair_model.empty()) {
            fprintf(stderr, "error: --adair requires --adair-model <model>\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(adair_path.c_str(), &w, &h, &ch, 3);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", adair_path.c_str());
            return 1;
        }
        // Same as InstructIR above: `adair-5d` is a registry entry, so accept a
        // model name here and not only a filesystem path.
        adair_model = crispembed_mgr::resolve_model(adair_model, auto_download, accepted_license);
        if (adair_model.empty()) {
            stbi_image_free(data);
            return 1;
        }
        void * actx = crispembed_adair_init(adair_model.c_str(), n_threads);
        if (!actx) {
            stbi_image_free(data);
            fprintf(stderr, "error: cannot load AdaIR model '%s'\n", adair_model.c_str());
            return 1;
        }
        uint8_t * out = nullptr;
        int rc = crispembed_adair_process(actx, data, w, h, &out);
        stbi_image_free(data);
        crispembed_adair_free(actx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: AdaIR restoration failed\n");
            return 1;
        }
        // Write result as PPM (RGB) to stdout
        core_imgout::emit(stdout, out, w, h, 3, "adair");
        crispembed_adair_free_image(out);
        return 0;
    }

#ifdef CRISP_AR_FULL
    if (!arabic_model.empty()) {
        if (texts.empty() || !file_path.empty()) {
            fprintf(stderr, "NLP expects one or more text arguments\n");
            return 1;
        }
        try {
            crispnlp::Options options;
            options.language = nlp_language;
            options.model = crispembed_mgr::resolve_model(arabic_model, true, accepted_license);
            if (options.model.empty()) return 1;
            options.threads = threads_set ? n_threads : 1;
            crispnlp::Pipeline pipeline(options);
            for (const auto & text : texts) std::cout << pipeline.process(text).json() << std::endl;
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "NLP: %s\n", e.what());
            return 1;
        }
    }
#endif
    if (!diacritize.model.empty()) {
        diacritize.model = crispembed_mgr::resolve_model(diacritize.model, true, accepted_license);
        if (diacritize.model.empty()) return 1;
        // One thread by default: more are hardly faster, and much slower on a busy computer.
        return diacritize_cli::run(diacritize, texts, file_path, threads_set ? n_threads : 1, json_output);
    }

    if (model_arg.empty() && cleanup_only_path.empty() && ocr_pipeline_path.empty() && detect_split_path.empty() &&
        detect_content_path.empty() && doc_split.model.empty()) {
        fprintf(stderr, "error: no model specified (-m)\n");
        print_usage(argv[0]);
        return 1;
    }

    // Document splitting (--doc-split MODEL); with --ocr-pipeline it runs after the OCR below.
    if (!doc_split.model.empty()) {
        doc_split.model = crispembed_mgr::resolve_model(doc_split.model, true, accepted_license);
        if (doc_split.model.empty()) return 1;
        if (ocr_pipeline_path.empty()) return doc_split_cli::run(doc_split, json_output);
        if (!output_format.empty() && output_format != "text") {
            fprintf(stderr, "error: --doc-split writes text or --json, not --output-format %s\n",
                    output_format.c_str());
            return 1;
        }
    } else if (doc_split.ocr.size() > 1) {
        fprintf(stderr, "warning: only the last --ocr-pipeline page is read; use --doc-split for a page stack\n");
    }

    // Two-up page-split detection (--detect-split FILE): prints JSON to stdout.
    if (!detect_split_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(detect_split_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", detect_split_path.c_str());
            return 1;
        }
        int sx = scan_cleanup_detect_page_split(data, w, h, ch);
        stbi_image_free(data);
        if (sx < 0)
            printf("{\"pages\":1,\"width\":%d,\"height\":%d}\n", w, h);
        else
            printf("{\"pages\":2,\"split_x\":%d,\"width\":%d,\"height\":%d}\n", sx, w, h);
        return 0;
    }

    // Content bounding-box detection (--detect-content FILE): prints JSON.
    if (!detect_content_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(detect_content_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", detect_content_path.c_str());
            return 1;
        }
        int x0, y0, x1, y1;
        int rc = scan_cleanup_content_bbox(data, w, h, ch, &x0, &y0, &x1, &y1);
        stbi_image_free(data);
        if (rc != 0)
            printf("{\"content\":false,\"width\":%d,\"height\":%d}\n", w, h);
        else
            printf("{\"content\":true,\"x0\":%d,\"y0\":%d,\"x1\":%d,\"y1\":%d,\"width\":%d,\"height\":%d}\n", x0, y0,
                   x1, y1, w, h);
        return 0;
    }

    int mode_count = (decision_request.empty() ? 0 : 1) + (systemone_mode ? 1 : 0);
    mode_count += (moedern_role.empty() ? 0 : 1) + (moedern_score ? 1 : 0);
    mode_count += sparse_mode ? 1 : 0;
    mode_count += colbert_mode ? 1 : 0;
    mode_count += tokens_raw_mode ? 1 : 0;
    mode_count += align_mode ? 1 : 0;
    mode_count += fill_mask_mode ? 1 : 0;
    mode_count += !rerank_query.empty() ? 1 : 0;
    mode_count += !biencoder_query.empty() ? 1 : 0;
    mode_count += !audio_path.empty() ? 1 : 0;
    mode_count += !image_raw_path.empty() ? 1 : 0;
    mode_count += !image_path.empty() ? 1 : 0;
    if (mode_count > 1) {
        fprintf(stderr,
                "error: choose only one encoding mode "
                "(--sparse/--colbert/--tokens-raw/--fill-mask/--decide/--systemone/--moedern/--moedern-score/--rerank/"
                "--align/--biencoder/--audio/--image/--image-raw)\n");
        return 1;
    }

    if (!role.empty()) {
        if (role != "query" && role != "passage") {
            fprintf(stderr, "error: --role must be query or passage\n");
            return 1;
        }
        if (prefix_set || !biencoder_query.empty()) {
            fprintf(stderr, "error: --role cannot be combined with %s\n",
                    prefix_set ? "--prefix" : "--biencoder, which applies both roles itself");
            return 1;
        }
    }

    // Standalone scan cleanup (--cleanup-only FILE)
    if (!cleanup_only_path.empty()) {
        int w, h, ch;
        unsigned char * data = stbi_load(cleanup_only_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", cleanup_only_path.c_str());
            return 1;
        }
        auto * sctx = scan_cleanup_init(nullptr, n_threads);
        auto params = scan_cleanup_defaults();
        cleanup_ov.apply(params);
        uint8_t * out = nullptr;
        int ow = 0, oh = 0;
        int rc = scan_cleanup_process(sctx, data, w, h, ch, params, &out, &ow, &oh);
        stbi_image_free(data);
        scan_cleanup_free(sctx);
        if (rc != 0 || !out) {
            fprintf(stderr, "error: scan cleanup failed\n");
            return 1;
        }
        if (json_output) {
            // Programmatic: dims only on stdout (no image), preserves the JSON contract.
            printf("{\"width\":%d,\"height\":%d,\"original_width\":%d,\"original_height\":%d}\n", ow, oh, w, h);
        } else {
            // Emit the cleaned image as PPM (RGB) to stdout, like the other
            // preprocessors; human-readable info goes to stderr.
            fprintf(stderr, "cleaned: %dx%d -> %dx%d\n", w, h, ow, oh);
            core_imgout::emit(stdout, out, ow, oh, 3, "scan-cleanup");
        }
        scan_cleanup_free_image(out);
        return 0;
    }

    // Full OCR pipeline orchestrator (--ocr-pipeline FILE): source-type
    // routing + per-stage cleanup (classical + optional NAFNet denoise) +
    // accept-gate escalation. The detector defaults to dbnet-det.
    if (!ocr_pipeline_path.empty()) {
        auto resolve = [&](const std::string & n) { return crispembed_mgr::resolve_model(n, true, accepted_license); };
        // T11: every ocr_orchestrator::engine value must have a CLI name —
        // engines without one (deepseek_ocr2, tesseract_fraktur, ...) were
        // unreachable from the CLI for months, exactly how the ppocrv6 lane
        // went unbenchmarked. tests/test_cli_engine_names.py asserts coverage.
        auto eng_id = [](const std::string & n) -> int {
            if (n == "surya") return 1;
            if (n == "got") return 2;
            if (n == "glm") return 3;
            if (n == "qwen2vl") return 4;
            if (n == "internvl2") return 5;
            if (n == "tesseract") return 6;
            if (n == "parseq") return 7;
            if (n == "deepseek-ocr2" || n == "deepseek_ocr2") return 8;
            if (n == "pix2struct") return 9;
            if (n == "granite-vision" || n == "granite_vision") return 10;
            if (n == "lightonocr") return 11;
            if (n == "qwen35-ocr" || n == "qwen35_ocr") return 20;
            if (n == "ovisocr2") return 21;
            if (n == "ovisocr3") return 22;
            if (n == "minicpm-ocr" || n == "minicpm_ocr") return 23;
            if (n == "teleocr") return 24;
            if (n == "qwen3vl") return 12;
            if (n == "unlimited_ocr" || n == "unlimited-ocr") return 13;
            if (n == "unlimited-ocr2" || n == "unlimited_ocr2") return 13;
            if (n == "unified") return 14;
            if (n == "tesseract-fraktur" || n == "tesseract_fraktur") return 15;
            if (n == "ppocrv6") return 16;
            if (n == "easyocr") return 17;
            if (n == "olmocr") return 18;
            if (n == "mineru25-pro" || n == "mineru25_pro") return 25;
            if (n == "oxr" || n == "oxr-1.0") return 26;
            if (n == "lector") return 27;
            if (n == "waraqa") return 28;
            if (n == "heocr") return 29;
            if (n == "pylaia") return 30;
            if (n == "muharaf") return 31;
            if (n == "heocr-crnn" || n == "heocr_crnn") return 32;
            if (n == "eynollah") return 33;
            if (n == "lfm2-vl" || n == "lfm2_vl") return 19;
            return 0; // dbnet_trocr
        };
        std::string nafnet, vlm, punct;
        if (pipeline_denoise) nafnet = resolve("nafnet-denoise");
        if (!pipeline_vlm_model.empty()) vlm = resolve(pipeline_vlm_model);
        if (!punct_model.empty()) punct = resolve(punct_model);
        const int min_chars = pipeline_min_chars >= 0 ? pipeline_min_chars : 8;
        const float min_conf = pipeline_min_conf >= 0 ? pipeline_min_conf : 0.5f;

        void * pctx = nullptr;
        // Keep model strings alive until the init call returns (it copies them).
        std::string ma, mb, mc, det, rec;
        if (!pipeline_engine.empty()) {
            // Explicit primary engine → single-stage pipeline via the builder.
            const int eid = eng_id(pipeline_engine);
            if (eid == CRISPEMBED_OCR_ENGINE_EYNOLLAH && (ocr_det_path.empty() || ocr_rec_path.empty())) {
                fprintf(stderr, "error: --ocr-engine eynollah needs --ocr-det (text line GGUF) and --ocr-rec\n");
                return 1;
            }
            // Single-model lanes: VLMs plus the metadata-dispatched engines.
            // deepseek-ocr2 / pix2struct / granite-vision do their own
            // preprocessing like the VLMs (cleanup stays off for them).
            // Whole-page VLM engines: model_a is the VLM itself, there is no
            // separate detector, and cleanup/denoise are skipped. Must stay in
            // step with is_vlm_engine() in ocr_orchestrator.cpp — they are two
            // hand-maintained lists over the same set, and lfm2_vl was added to
            // one and not the other: model_a then got resolved down the
            // DETECTOR branch, so the engine was handed a DBNet path, loaded
            // something that was not the VL model at all (all-conv layer types,
            // no tokenizer, null patch embedding) and failed inside the vision
            // graph rather than at load.
            const bool is_vlm = (eid >= 2 && eid <= 5) || (eid >= 8 && eid <= 13) || eid == 14 || eid == 18 ||
                                eid == 19 || eid == 20 || eid == 21 || eid == 22 || eid == 23 || eid == 24 ||
                                eid == 25 || eid == 26 || eid == 27;
            // Engines whose orchestrator stage forwards vlm_prompt: qwen2vl,
            // internvl2, granite-vision, qwen3vl, unified (model-dependent),
            // olmocr, lfm2-vl. Everywhere else the prompt cannot take effect.
            const bool takes_prompt = eid == 4 || eid == 5 || eid == 10 || eid == 12 || eid == 14 || eid == 18 ||
                                      eid == 19 || eid == 20 || eid == 23 || eid == 24 || eid == 26;
            if (!ocr_prompt.empty() && !takes_prompt && eid != 21 && eid != 22) {
                fprintf(stderr,
                        "warning: --ocr-prompt ignored: --ocr-engine %s runs a fixed task prompt "
                        "(custom prompts: qwen2vl, qwen3vl, olmocr, teleocr, internvl2, lfm2-vl, granite-vision)\n",
                        pipeline_engine.c_str());
            }
            if (eid == 27 && (ocr_rec_path.empty() || !ocr_prompt.empty() || !core_env::on("CRISPEMBED_QWEN35_OCR") ||
                              !core_env::on("CRISPEMBED_LECTOR_OCR"))) {
                fprintf(stderr, "error: lector needs --ocr-rec FILE, its fixed prompt and both OCR gates\n");
                return 1;
            }
            if (eid == 28 && !core_env::on("CRISPEMBED_WARAQA_OCR")) {
                fprintf(stderr, "error: waraqa needs CRISPEMBED_WARAQA_OCR=1 (DBNet + Waraqa v1 Arabic line CTC)\n");
                return 1;
            }
            if (eid == 29 && !core_env::on("CRISPEMBED_HEOCR_OCR")) {
                fprintf(stderr, "error: heocr needs CRISPEMBED_HEOCR_OCR=1 (DBNet + HeOCR Hebrew line reader)\n");
                return 1;
            }
            if (eid == 30 && !core_env::on("CRISPEMBED_PYLAIA_OCR")) {
                fprintf(
                    stderr,
                    "error: pylaia needs CRISPEMBED_PYLAIA_OCR=1 (DBNet + PyLaia HOME-Alcar Latin line CRNN-CTC)\n");
                return 1;
            }
            if (eid == 31 && !core_env::on("CRISPEMBED_MUHARAF_OCR")) {
                fprintf(stderr, "error: muharaf needs CRISPEMBED_MUHARAF_OCR=1 (DBNet + Muharaf Arabic line CTC)\n");
                return 1;
            }
            if (eid == 32 && !core_env::on("CRISPEMBED_HEOCR_CRNN_OCR")) {
                fprintf(stderr, "error: heocr-crnn needs CRISPEMBED_HEOCR_CRNN_OCR=1 (DBNet + HeOCR 48 px CRNN Hebrew "
                                "print line readers)\n");
                return 1;
            }
            if (eid == 24) {
                if (ocr_rec_path.empty() || !core_env::on("CRISPEMBED_TELEOCR")) {
                    fprintf(stderr, "error: teleocr needs --ocr-rec FILE and CRISPEMBED_TELEOCR=1\n");
                    return 1;
                }
                if (!core_license::require_load("qwen-research", "teleocr's vision tower",
                                                "Qwen RESEARCH LICENSE, non-commercial use only")) {
                    return 1;
                }
                auto * meta = core_gguf::open_metadata(ocr_rec_path.c_str());
                const bool profile = meta && core_gguf::kv_str(meta, "general.architecture", "") == "teleocr" &&
                                     core_gguf::kv_u32(meta, "teleocr.gguf_version", 0) == 1;
                if (meta) core_gguf::free_metadata(meta);
                if (!profile) {
                    fprintf(stderr, "error: teleocr requires a local TeleOCR version 1 GGUF\n");
                    return 1;
                }
            }
            // Experimental OXR-1.0: explicit model file and own gate. This stage runs
            // recognition; the full document pipeline uses CrispOXR with supplied layout.
            if (eid == 26 && (ocr_rec_path.empty() || !core_env::on("CRISPEMBED_OXR"))) {
                fprintf(stderr, "error: oxr needs --ocr-rec FILE and CRISPEMBED_OXR=1; this stage runs recognition, "
                                "while the full document pipeline uses CrispOXR with supplied/external layout\n");
                return 1;
            }
            // Experimental MinerU2.5-Pro: explicit model file, fixed task prompts, own gate.
            if (eid == 25 &&
                (ocr_rec_path.empty() || !ocr_prompt.empty() || !core_env::on("CRISPEMBED_MINERU25_PRO"))) {
                fprintf(stderr,
                        "error: mineru25-pro needs --ocr-rec FILE, no custom prompt, and CRISPEMBED_MINERU25_PRO=1\n");
                return 1;
            }
            // Experimental MiniCPM-OCR-1.0: without --ocr-rec it resolves the published
            // `minicpm-ocr` registry alias (same default as the HTTP server). The decoder
            // reuses the qwen35 kernels, so both gates are still required.
            if (eid == 23 && (!core_env::on("CRISPEMBED_MINICPM_OCR") || !core_env::on("CRISPEMBED_QWEN35_OCR"))) {
                fprintf(stderr,
                        "error: experimental minicpm-ocr needs CRISPEMBED_MINICPM_OCR=1 and CRISPEMBED_QWEN35_OCR=1\n");
                return 1;
            }
            if (eid == 20 && ocr_rec_path.empty()) {
                fprintf(stderr, "error: experimental qwen35-ocr requires --ocr-rec FILE\n");
                return 1;
            }
            if (eid == 22 &&
                (ocr_rec_path.empty() || !ocr_prompt.empty() || !core_env::on("CRISPEMBED_QWEN35_OCR") ||
                 !core_env::on("CRISPEMBED_OVISOCR3_FRONTEND") || !core_env::on("CRISPEMBED_OVISOCR3_INFERENCE"))) {
                fprintf(
                    stderr,
                    "error: experimental ovisocr3 needs --ocr-rec FILE, an empty custom prompt, and all three gates\n");
                return 1;
            }
            if (eid == 21 &&
                (ocr_rec_path.empty() || !ocr_prompt.empty() || !core_env::on("CRISPEMBED_QWEN35_OCR") ||
                 !core_env::on("CRISPEMBED_OVISOCR2_FRONTEND") || !core_env::on("CRISPEMBED_OVISOCR2_INFERENCE"))) {
                fprintf(
                    stderr,
                    "error: experimental ovisocr2 needs --ocr-rec FILE, an empty custom prompt, and all three gates\n");
                return 1;
            }
            // Resolve the qualified Ovis alias before checking its exact profile.
            if (eid == 21 || eid == 22 || eid == 27) {
                ocr_rec_path = resolve(ocr_rec_path);
                if (ocr_rec_path.empty()) return 1;
            }
            if (eid == 20 || eid == 21 || eid == 22 || eid == 27) {
                auto * meta = core_gguf::open_metadata(ocr_rec_path.c_str());
                const bool profile =
                    meta && ((eid == 27 && (core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) == 8 ||
                                            core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) == 9)) ||
                             (eid == 20 && core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) == 1) ||
                             (eid == 21 && core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) == 2 &&
                              core_gguf::kv_str(meta, "qwen35_ocr.profile", "") == "ovisocr2") ||
                             (eid == 22 && core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) == 3 &&
                              core_gguf::kv_str(meta, "qwen35_ocr.profile", "") == "ovisocr3"));
                if (meta) core_gguf::free_metadata(meta);
                if (!profile) {
                    fprintf(stderr, "error: qwen35/ovis selector requires its exact model profile\n");
                    return 1;
                }
            }
            if (eid == 14 && ocr_rec_path.empty()) {
                fprintf(stderr, "error: --ocr-engine unified dispatches on GGUF metadata; provide the model "
                                "via --ocr-rec FILE\n");
                return 1;
            }
            if (eid == 15 && ocr_rec_path.empty()) {
                fprintf(stderr, "error: --ocr-engine tesseract-fraktur has no registry default; provide a "
                                "tesseract-frk GGUF via --ocr-rec FILE\n");
                return 1;
            }
            if (is_vlm) {
                const char * dflt = (eid == 2)    ? "got-ocr2"
                                    : (eid == 3)  ? "glm-ocr"
                                    : (eid == 5)  ? "internvl2-ocr"
                                    : (eid == 8)  ? "deepseek-ocr2"
                                    : (eid == 9)  ? "pix2struct-base"
                                    : (eid == 10) ? "granite-vision"
                                    : (eid == 11) ? "lightonocr"
                                    : (eid == 12) ? "qwen3vl-2b"
                                    : (eid == 13) ? "unlimited-ocr"
                                    : (eid == 18) ? "olmocr-2-7b"
                                    : (eid == 19) ? "lfm2-vl"
                                    : (eid == 23) ? "minicpm-ocr"
                                                  : "qwen2vl-ocr";
                // Unlimited-OCR-2 shares engine 13; the alias picks the v2 registry default.
                if (eid == 13 && (pipeline_engine == "unlimited-ocr2" || pipeline_engine == "unlimited_ocr2"))
                    dflt = "unlimited-ocr2";
                ma = resolve(!ocr_rec_path.empty() ? ocr_rec_path : dflt);
            } else {
                // PP-OCRv6 pairs its own detector with its own CTC recognizer;
                // falling back to the DBNet/TrOCR defaults would silently
                // benchmark a different pipeline under the ppocrv6 name.
                const char * ddflt = (eid == 16) ? "ppocrv6-small-det" : "dbnet-det";
                ma = resolve(ocr_det_path.empty() ? ddflt : ocr_det_path);
                const char * rdflt = (eid == 6)    ? "tesseract-eng"
                                     : (eid == 7)  ? "parseq"
                                     : (eid == 16) ? "ppocrv6-small-rec"
                                     : (eid == 17) ? "easyocr-english-g2"
                                     : (eid == 28) ? "waraqa-v1"
                                     : (eid == 29) ? "heocr-handwriting-v1.4"
                                     : (eid == 30) ? "pylaia-home-alcar"
                                     : (eid == 31) ? "muharaf-arabic-ocr"
                                     : (eid == 32) ? "heocr-print-v1.1"
                                                   : "qwen2vl-ocr";
                mb = resolve(ocr_rec_path.empty() ? rdflt : ocr_rec_path);
                if ((eid == 0 || eid == 1) && (ma.empty() || mb.empty())) {
                    fprintf(stderr, "error: OCR pipeline could not resolve detector or recognizer\n");
                    return 1;
                }
                // Optional PP-LCNet 0/180 line-orientation classifier. Without
                // it the ppocrv6 stage falls back to its heuristic orientation
                // check, which is a different (weaker) decision, not a no-op.
                if (!ocr_cls_path.empty()) mc = resolve(ocr_cls_path);
                if (eid == 16 && !core_env::on("CRISPEMBED_PPOCRV6_FORCE_CPU") &&
                    !core_env::on("CRISPEMBED_PPOCRV6_ONESHOT_GPU") && !core_env::on("CRISPEMBED_PPOCRV6_NO_GRAPH") &&
                    !core_env::on("CRISPEMBED_PPOCRV6_BATCH_GRAPH") &&
                    !core_env::on("CRISPEMBED_PPOCRV6_GRAPH_ACCEPT")) {
                    // T5: this CLI processes exactly one page per invocation.
                    // Whether the recognizer's ~1.1 s Metal init pays for
                    // itself depends on how many line crops the page yields
                    // (3 boxes: CPU 1.86 s vs Metal 2.04-2.17 s; 47 boxes:
                    // Metal 8.1 s vs CPU 14.0 s), so the CLI only declares
                    // one-shot mode here and the orchestrator picks the
                    // backend after detection from the box count
                    // (CRISPEMBED_PPOCRV6_ONESHOT_CPU_MAX_REGIONS, default 8).
                    // A warm server amortises the init and keeps the Metal
                    // default. CRISPEMBED_PPOCRV6_ONESHOT_GPU=1 restores the
                    // unconditional Metal path for a one-shot run.
                    // overwrite=0: an explicit CRISPEMBED_PPOCRV6_ONESHOT from
                    // the environment wins. MSVC has no setenv, and _putenv_s
                    // always overwrites, so the presence check carries that.
                    if (!core_env::on("CRISPEMBED_PPOCRV6_ONESHOT")) {
#ifdef _WIN32
                        _putenv_s("CRISPEMBED_PPOCRV6_ONESHOT", "1");
#else
                        setenv("CRISPEMBED_PPOCRV6_ONESHOT", "1", 0);
#endif
                    }
                }
            }
            crispembed_ocr_stage st;
            std::memset(&st, 0, sizeof(st));
            st.source_type = 0; // auto
            st.engine = eid;
            st.model_a = ma.c_str();
            st.model_b = mb.empty() ? nullptr : mb.c_str();
            st.model_c = mc.empty() ? nullptr : mc.c_str();
            // VLM OCR engines (GOT/GLM/InternVL2/LightOnOCR/Qwen3VL/Unlimited-OCR)
            // ingest the original image and do their own resize/letterbox; the
            // classical scan-cleanup (deskew/crop/binarize) distorts the input and
            // shifts content into the wrong vision-grid cells. Only clean up for the
            // detection+recognition path.
            st.cleanup_enabled = is_vlm ? 0 : 1;
            st.denoise = (pipeline_denoise && !is_vlm) ? 1 : 0;
            st.cleanup = crispembed_scan_cleanup_defaults();
            cleanup_ov.apply(st.cleanup);
            st.det_prob_threshold = 0.3f;
            st.det_box_threshold = 0.5f;
            st.det_target_short = 736;
            // --ocr-max-tokens, which this builder dropped on the floor until
            // 2026-08-25: the flag reached the single-model --ocr lane
            // (crispembed_ocr_model_set_max_tokens below) and silently did
            // nothing on --ocr-pipeline, for every VLM engine.
            st.vlm_max_tokens = ocr_max_tokens;
            st.vlm_prompt = ocr_prompt.empty() ? nullptr : ocr_prompt.c_str();
            st.page_segmentation = tesseract_pageseg ? 1 : 0;
            st.min_chars = min_chars;
            st.min_confidence = min_conf;
            // The orchestrator has no stage field for decoder options; the
            // process-level opt-in (read by muharaf_ocr_init) carries it.
            if (!muharaf_lm_path.empty() && eid == 31) {
#ifdef _WIN32
                _putenv_s("CRISPEMBED_MUHARAF_LM", muharaf_lm_path.c_str());
#else
                setenv("CRISPEMBED_MUHARAF_LM", muharaf_lm_path.c_str(), 1);
#endif
            }
            pctx = crispembed_ocr_pipeline_init_stages(
                /*router=*/0, nafnet.empty() ? nullptr : nafnet.c_str(), sr_model.empty() ? nullptr : sr_model.c_str(),
                punct.empty() ? nullptr : punct.c_str(), lid_model.empty() ? nullptr : lid_model.c_str(),
                truecase_model.empty() ? nullptr : truecase_model.c_str(),
                tess_model_dir.empty() ? nullptr : tess_model_dir.c_str(), &st, 1, n_threads);
        } else {
            if (!ocr_prompt.empty()) {
                fprintf(stderr, "warning: --ocr-prompt ignored: the default --ocr-pipeline path has no prompt-driven "
                                "stage; pick a VLM with --ocr-engine (e.g. qwen3vl) or use -m MODEL --ocr FILE\n");
            }
            // Default flat path (DBNet+TrOCR + source-type routing).
            det = resolve(ocr_det_path.empty() ? "dbnet-det" : ocr_det_path);
            rec = resolve(ocr_rec_path.empty() ? "qwen2vl-ocr" : ocr_rec_path);
            crispembed_ocr_pipeline_params pp = crispembed_ocr_pipeline_defaults();
            pp.det_model = det.c_str();
            pp.rec_model = rec.c_str();
            pp.nafnet_model = nafnet.empty() ? nullptr : nafnet.c_str();
            pp.vlm_model = vlm.empty() ? nullptr : vlm.c_str();
            pp.vlm_engine = pipeline_vlm_engine;
            pp.punct_model = punct.empty() ? nullptr : punct.c_str();
            pp.lid_model = lid_model.empty() ? nullptr : lid_model.c_str();
            pp.truecase_model = truecase_model.empty() ? nullptr : truecase_model.c_str();
            pp.tess_model_dir = tess_model_dir.empty() ? nullptr : tess_model_dir.c_str();
            pp.min_chars = min_chars;
            pp.min_confidence = min_conf;
            // T11 document routing: layout regions route to the table/formula
            // specialists and build_markdown assembles the result. These
            // fields exist only on the flat-path params struct, which is why
            // the whole document pipeline was CLI-unreachable before.
            std::string layout_m, table_m, formula_m;
            if (!ocr_layout_path.empty()) layout_m = resolve(ocr_layout_path);
            if (!ocr_table_path.empty()) table_m = resolve(ocr_table_path);
            if (!ocr_formula_path.empty()) formula_m = resolve(ocr_formula_path);
            pp.layout_model = layout_m.empty() ? nullptr : layout_m.c_str();
            pp.table_model = table_m.empty() ? nullptr : table_m.c_str();
            pp.formula_model = formula_m.empty() ? nullptr : formula_m.c_str();
            pp.route_tables = (!layout_m.empty() && !table_m.empty()) ? 1 : 0;
            pp.route_formulas = (!layout_m.empty() && !formula_m.empty()) ? 1 : 0;
            pctx = crispembed_ocr_pipeline_init(&pp, n_threads);
        }
        if (!pipeline_engine.empty() &&
            (!ocr_layout_path.empty() || !ocr_table_path.empty() || !ocr_formula_path.empty()))
            fprintf(stderr, "warning: --ocr-layout/--ocr-table/--ocr-formula apply to the default flat pipeline "
                            "only; --ocr-engine stages ignore them (C-ABI stage params carry no document fields)\n");
        if (!pctx) {
            fprintf(stderr, "error: cannot init OCR pipeline\n");
            return 1;
        }
        if (!doc_split.model.empty()) {
            const int status = doc_split_cli::run_pipeline(pctx, doc_split, json_output);
            crispembed_ocr_pipeline_free(pctx);
            return status;
        }
        int n_res = 0;
        const char * full_text = nullptr;
        float mean_conf = 0.0f;
        const crispembed_ocr_result * res =
            crispembed_ocr_pipeline_run(pctx, ocr_pipeline_path.c_str(), &n_res, &full_text, &mean_conf);

        if (!full_text) {
            fprintf(stderr, "error: OCR pipeline failed: %s\n", crispembed_ocr_pipeline_last_error(pctx));
            crispembed_ocr_pipeline_free(pctx);
            return 1;
        }

        // An explicit review request emits one JSON object, without mixed
        // Markdown/status output. Existing text/JSON/render modes stay stable.
        if (output_format == "review-json") {
            int review_length = 0;
            const char * review = crispembed_ocr_pipeline_review_json(pctx, &review_length);
            if (!review || review_length <= 0) {
                fprintf(stderr, "error: cannot serialize OCR review snapshot\n");
                crispembed_ocr_pipeline_free(pctx);
                return 1;
            }
            fwrite(review, 1, static_cast<size_t>(review_length), stdout);
            fputc('\n', stdout);
            crispembed_ocr_pipeline_free(pctx);
            return 0;
        }

        if (output_format == "page") {
            const char * xml = crispembed_ocr_pipeline_page_xml(
                pctx, ocr_pipeline_path.substr(ocr_pipeline_path.find_last_of("/\\") + 1).c_str(), nullptr);
            if (xml)
                fputs(xml, stdout);
            else
                fprintf(stderr, "error: no PAGE output: page cleanup or upscaling changed the coordinates\n");
            crispembed_ocr_pipeline_free(pctx);
            return xml ? 0 : 1;
        }

        // Output in requested format
        if (!output_format.empty() && output_format != "text") {
            // Structured output (hOCR, ALTO, PDF)
            // Need page dimensions — load image to get them
            int pw = 0, ph = 0, pc = 0;
            unsigned char * pimg = stbi_load(ocr_pipeline_path.c_str(), &pw, &ph, &pc, 0);
            if (pimg) stbi_image_free(pimg);
            if (pw == 0) {
                pw = 2480;
                ph = 3508;
            } // A4 fallback

            char * rendered = crispembed_ocr_render(res, n_res, pw, ph, output_format.c_str());
            if (rendered) {
                printf("%s", rendered);
                crispembed_ocr_render_free(rendered);
            }
        } else if (json_output) {
            float lang_conf = 0.0f;
            const char * lang = crispembed_ocr_pipeline_detected_lang(pctx, &lang_conf);
            printf("{\"n_regions\":%d,\"mean_confidence\":%.3f", n_res, mean_conf);
            if (lang && lang[0]) printf(",\"detected_lang\":\"%s\",\"lang_confidence\":%.4f", lang, lang_conf);
            printf(",\"full_text\":\"%s\"}\n", json_escape(full_text ? full_text : "").c_str());
        } else {
            float lang_conf = 0.0f;
            const char * lang = crispembed_ocr_pipeline_detected_lang(pctx, &lang_conf);
            printf("regions=%d  mean_conf=%.2f", n_res, mean_conf);
            if (lang && lang[0]) printf("  lang=%s(%.2f)", lang, lang_conf);
            printf("\n%s\n", full_text ? full_text : "");
        }
        if (ocr_markdown || !ocr_layout_path.empty()) {
            int md_len = 0;
            const char * md = crispembed_ocr_pipeline_markdown(pctx, &md_len);
            if (md && md_len > 0) printf("--- markdown ---\n%.*s\n", md_len, md);
        }
        crispembed_ocr_pipeline_free(pctx);
        return 0;
    }

    // General OCR pipeline via --ocr-det/--ocr-rec (preferred new flags)
    if (!ocr_det_path.empty() && !ocr_rec_path.empty() && !ocr_path.empty()) {
        void * ocr_ctx = crispembed_ocr_init(ocr_det_path.c_str(), ocr_rec_path.c_str(), n_threads);
        if (!ocr_ctx) {
            fprintf(stderr, "error: cannot load OCR models\n");
            return 1;
        }
        int n_results = 0;
        const crispembed_ocr_result * results = crispembed_ocr(ocr_ctx, ocr_path.c_str(), &n_results);
        if (json_output) {
            printf("[");
            for (int i = 0; i < n_results; i++) {
                if (i > 0) printf(",");
                printf("{\"text\":\"%s\",\"bbox\":[%.0f,%.0f,%.0f,%.0f],\"conf\":%.3f}",
                       json_escape(results[i].text).c_str(), results[i].x, results[i].y, results[i].x + results[i].w,
                       results[i].y + results[i].h, results[i].confidence);
            }
            printf("]\n");
        } else {
            for (int i = 0; i < n_results; i++) {
                printf("[%2d] (%.0f,%.0f)-(%.0f,%.0f) conf=%.2f  \"%s\"\n", i, results[i].x, results[i].y,
                       results[i].x + results[i].w, results[i].y + results[i].h, results[i].confidence,
                       results[i].text);
            }
            if (n_results == 0) printf("(no text detected)\n");
        }
        crispembed_ocr_free(ocr_ctx);
        return 0;
    }

    // OCR pipeline early exit — before model resolution which may interfere
    // Legacy path: detect text → crop → recognize (requires --det + -m)
    if (!ocr_path.empty() && !det_model.empty()) {
        if (model_arg.empty()) {
            fprintf(stderr, "error: --ocr with --det requires -m <trocr_model.gguf>\n");
            return 1;
        }

        void * ocr_ctx = crispembed_ocr_init(det_model.c_str(), model_arg.c_str(), n_threads);
        if (!ocr_ctx) {
            fprintf(stderr, "error: cannot load OCR models\n");
            return 1;
        }

        int n_results = 0;
        const crispembed_ocr_result * results = crispembed_ocr(ocr_ctx, ocr_path.c_str(), &n_results);

        if (json_output) {
            printf("[");
            for (int i = 0; i < n_results; i++) {
                if (i > 0) printf(",");
                printf("{\"text\":\"%s\",\"bbox\":[%.0f,%.0f,%.0f,%.0f],\"conf\":%.3f}",
                       json_escape(results[i].text).c_str(), results[i].x, results[i].y, results[i].x + results[i].w,
                       results[i].y + results[i].h, results[i].confidence);
            }
            printf("]\n");
        } else {
            for (int i = 0; i < n_results; i++) {
                printf("[%2d] (%.0f,%.0f)-(%.0f,%.0f) conf=%.2f  \"%s\"\n", i, results[i].x, results[i].y,
                       results[i].x + results[i].w, results[i].y + results[i].h, results[i].confidence,
                       results[i].text);
            }
            if (n_results == 0) printf("(no text detected)\n");
        }

        crispembed_ocr_free(ocr_ctx);
        return 0;
    }

    if (systemone_mode &&
        (prefix_set || output_dim != 0 || print_dim || print_capabilities || !file_path.empty() || !texts.empty())) {
        fprintf(stderr, "error: --systemone takes its complete request from JSON; embedding options are invalid\n");
        return 1;
    }

    // Resolve model path (handles auto-download) — after OCR early exit
    bool is_name = (model_arg.find(".gguf") == std::string::npos && model_arg.find('/') == std::string::npos &&
                    model_arg.find('\\') == std::string::npos);
    std::string model_path = crispembed_mgr::resolve_model(model_arg, auto_download || is_name, accepted_license);
    if (model_path.empty()) {
        return 1;
    }

    // Load from file if specified
    if (!file_path.empty()) {
        std::ifstream f(file_path);
        if (!f) {
            fprintf(stderr, "error: cannot open '%s'\n", file_path.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty()) texts.push_back(line);
        }
    }

    // Face pipeline mode: detect → align → encode → compare
    if (face_pipeline_mode) {
        if (det_model.empty()) {
            fprintf(stderr, "error: --face-pipeline requires --det <detection_model.gguf>\n");
            return 1;
        }
        if (texts.empty()) {
            fprintf(stderr, "error: --face-pipeline requires image file arguments\n");
            return 1;
        }

        // Load detection model
        cnn_embed::context * det_ctx = nullptr;
        if (!cnn_embed::load(&det_ctx, det_model.c_str(), n_threads)) {
            fprintf(stderr, "error: cannot load detection model '%s'\n", det_model.c_str());
            return 1;
        }

        // Load recognition model (-m)
        cnn_embed::context * rec_ctx = nullptr;
        if (!cnn_embed::load(&rec_ctx, model_path.c_str(), n_threads)) {
            fprintf(stderr, "error: cannot load recognition model '%s'\n", model_path.c_str());
            cnn_embed::free(det_ctx);
            return 1;
        }

        if (!cnn_biometric_ok(rec_ctx, model_arg.c_str(), accept_biometric)) {
            cnn_embed::free(rec_ctx);
            cnn_embed::free(det_ctx);
            return 1;
        }

        // Run pipeline on each image
        struct image_faces {
            std::string name;
            std::vector<cnn_embed::face_result> faces;
        };
        std::vector<image_faces> all_images;

        for (const auto & img_path : texts) {
            auto results = cnn_embed::face_pipeline(det_ctx, rec_ctx, img_path.c_str(), conf_threshold);
            // Extract filename for display
            std::string name = img_path;
            auto sl = name.find_last_of("/\\");
            if (sl != std::string::npos) name = name.substr(sl + 1);

            if (json_output) {
                printf("{\"image\": \"%s\", \"faces\": [", json_escape(img_path).c_str());
                for (size_t j = 0; j < results.size(); j++) {
                    const auto & r = results[j];
                    printf("{\"bbox\":[%.1f,%.1f,%.1f,%.1f],\"conf\":%.4f,\"landmarks\":[", r.det.x, r.det.y, r.det.w,
                           r.det.h, r.det.confidence);
                    for (int k = 0; k < 10; k++) printf("%.1f%s", r.det.landmarks[k], k < 9 ? "," : "");
                    printf("],\"embedding\":[");
                    for (size_t k = 0; k < r.embedding.size(); k++)
                        printf("%.6f%s", r.embedding[k], k + 1 < r.embedding.size() ? "," : "");
                    printf("]}%s", j + 1 < results.size() ? "," : "");
                }
                printf("]}\n");
            } else {
                fprintf(stderr, "%s: %zu faces detected\n", name.c_str(), results.size());
                for (size_t j = 0; j < results.size(); j++) {
                    const auto & r = results[j];
                    fprintf(stderr, "  face[%zu]: conf=%.4f bbox=[%.0f,%.0f,%.0f,%.0f] dim=%zu\n", j, r.det.confidence,
                            r.det.x, r.det.y, r.det.w, r.det.h, r.embedding.size());
                }
            }

            all_images.push_back({ name, std::move(results) });
        }

        // Cross-image cosine similarity (if multiple images).
        // Deliberately no accept/reject verdict: a usable threshold depends on the
        // model, the population and the error rate you can tolerate, so it has to be
        // calibrated and documented per deployment. See POLICY.md.
        if (all_images.size() > 1 && !json_output) {
            fprintf(stderr, "\n=== Cross-image face similarity (cosine) ===\n");
            for (size_t i = 0; i < all_images.size(); i++) {
                for (size_t j = i + 1; j < all_images.size(); j++) {
                    fprintf(stderr, "\n%s vs %s:\n", all_images[i].name.c_str(), all_images[j].name.c_str());
                    for (size_t a = 0; a < std::min((size_t)3, all_images[i].faces.size()); a++) {
                        for (size_t b = 0; b < std::min((size_t)3, all_images[j].faces.size()); b++) {
                            const auto & ea = all_images[i].faces[a].embedding;
                            const auto & eb = all_images[j].faces[b].embedding;
                            if (ea.size() != eb.size() || ea.empty()) continue;
                            float cos = 0;
                            for (size_t k = 0; k < ea.size(); k++) cos += ea[k] * eb[k];
                            fprintf(stderr, "  [%zu]vs[%zu] cos=%.4f\n", a, b, cos);
                        }
                    }
                }
            }
        }

        cnn_embed::free(det_ctx);
        cnn_embed::free(rec_ctx);
        return 0;
    }

    // Check if this is a CNN face model (SFace/AuraFace/SCRFD).
    if (!face_path.empty() || !detect_path.empty()) {
        cnn_embed::context * cctx = nullptr;
        if (cnn_embed::load(&cctx, model_path.c_str(), n_threads)) {
            // Before --dim, not after: reading a property off a recognition
            // model is still loading one.
            if (!cnn_biometric_ok(cctx, model_arg.c_str(), accept_biometric)) {
                cnn_embed::free(cctx);
                return 1;
            }
            if (print_dim) {
                printf("%d\n", cnn_embed::dim(cctx));
                cnn_embed::free(cctx);
                return 0;
            }
            // Face detection mode
            if (!detect_path.empty()) {
                auto faces = cnn_embed::detect_file(cctx, detect_path.c_str(), conf_threshold);
                if (json_output) {
                    printf("{\"faces\": [");
                    for (size_t j = 0; j < faces.size(); j++) {
                        const auto & f = faces[j];
                        printf("{\"x\":%.1f,\"y\":%.1f,\"w\":%.1f,\"h\":%.1f,\"conf\":%.4f,"
                               "\"landmarks\":[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f]}",
                               f.x, f.y, f.w, f.h, f.confidence, f.landmarks[0], f.landmarks[1], f.landmarks[2],
                               f.landmarks[3], f.landmarks[4], f.landmarks[5], f.landmarks[6], f.landmarks[7],
                               f.landmarks[8], f.landmarks[9]);
                        if (j + 1 < faces.size()) printf(",");
                    }
                    printf("]}\n");
                } else {
                    for (const auto & f : faces) {
                        printf("%.1f %.1f %.1f %.1f %.3f", f.x, f.y, f.w, f.h, f.confidence);
                        for (int k = 0; k < 10; k++) printf(" %.1f", f.landmarks[k]);
                        printf("\n");
                    }
                    if (faces.empty()) printf("(no faces detected)\n");
                }
                cnn_embed::free(cctx);
                return 0;
            }
            auto emb = cnn_embed::encode_file(cctx, face_path.c_str());
            if (emb.empty()) {
                fprintf(stderr, "error: face encoding failed for '%s'\n", face_path.c_str());
                cnn_embed::free(cctx);
                return 1;
            }
            if (json_output) {
                printf("{\"face\": \"%s\", \"embedding\": [", json_escape(face_path).c_str());
                for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? ", " : "");
                printf("]}\n");
            } else {
                for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? " " : "\n");
            }
            cnn_embed::free(cctx);
            return 0;
        }
        // Not a CNN model — fall through
    }

    // Layout detection (RT-DETRv2)
    if (!layout_path.empty()) {
        void * lctx = crispembed_layout_init(model_path.c_str(), n_threads);
        if (!lctx) {
            fprintf(stderr, "error: failed to load layout model\n");
            return 1;
        }
        int n_regions = 0;
        // Diagnostic: CRISPEMBED_LAYOUT_REPEAT=N runs the detect N times in one
        // process so warm-call timing (Metal pipelines built, buffers resident)
        // can be separated from the cold first call in the bench output. The
        // printed regions always come from the LAST call.
        int layout_repeat = 1;
        if (const char * lr = getenv("CRISPEMBED_LAYOUT_REPEAT")) layout_repeat = std::max(1, atoi(lr));
        const crispembed_layout_region * regions = nullptr;
        for (int rep = 0; rep < layout_repeat; rep++)
            regions = crispembed_layout_detect(lctx, layout_path.c_str(), conf_threshold, &n_regions);
        if (json_output) {
            printf("{\"regions\": [");
            for (int i = 0; i < n_regions; i++) {
                if (i > 0) printf(", ");
                printf("{\"label\": \"%s\", \"score\": %.4f, \"bbox\": [%.1f, %.1f, %.1f, %.1f]}",
                       regions[i].label_name, regions[i].score, regions[i].x1, regions[i].y1, regions[i].x2,
                       regions[i].y2);
            }
            printf("]}\n");
        } else {
            printf("%d regions detected:\n", n_regions);
            for (int i = 0; i < n_regions; i++) {
                printf("  [%d] %s (%.3f) [%.1f, %.1f, %.1f, %.1f]\n", i, regions[i].label_name, regions[i].score,
                       regions[i].x1, regions[i].y1, regions[i].x2, regions[i].y2);
            }
        }
        crispembed_layout_free(lctx);
        return 0;
    }

    // Table structure recognition (rule-based)
    if (!table_path.empty()) {
        // Use --ocr-rec model for cell OCR if provided, else no OCR (structure only)
        const char * ocr_model = ocr_rec_path.empty() ? nullptr : ocr_rec_path.c_str();
        void * tctx = crispembed_table_parse_init(ocr_model, n_threads);
        if (!tctx) {
            fprintf(stderr, "error: failed to init table parser\n");
            return 1;
        }

        int w, h, ch;
        unsigned char * data = stbi_load(table_path.c_str(), &w, &h, &ch, 1); // grayscale
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", table_path.c_str());
            crispembed_table_parse_free(tctx);
            return 1;
        }

        char * html = crispembed_table_parse_to_html(tctx, data, w, h);
        stbi_image_free(data);

        if (html) {
            if (json_output) {
                printf("{\"html\": \"%s\"}\n", json_escape(html).c_str());
            } else {
                printf("%s\n", html);
            }
            crispembed_table_parse_free_string(html);
        } else {
            fprintf(stderr, "error: table parsing failed\n");
            crispembed_table_parse_free(tctx);
            return 1;
        }
        crispembed_table_parse_free(tctx);
        return 0;
    }

    // Named Entity Recognition (GLiNER)
    if (!ner_text.empty()) {
        void * nctx = crispembed_ner_init(model_path.c_str(), n_threads);
        if (!nctx) {
            fprintf(stderr, "error: failed to load NER model\n");
            return 1;
        }

        // Parse comma-separated labels
        std::vector<std::string> label_strs;
        std::istringstream lss(ner_labels);
        std::string lbl;
        while (std::getline(lss, lbl, ',')) {
            // trim whitespace
            size_t start = lbl.find_first_not_of(" \t");
            size_t end = lbl.find_last_not_of(" \t");
            if (start != std::string::npos) label_strs.push_back(lbl.substr(start, end - start + 1));
        }
        std::vector<const char *> label_ptrs;
        for (const auto & s : label_strs) label_ptrs.push_back(s.c_str());

        crispembed_ner_entity * entities = nullptr;
        int n_entities = crispembed_ner_extract(nctx, ner_text.c_str(), label_ptrs.data(), (int)label_ptrs.size(),
                                                ner_threshold, &entities);

        if (json_output) {
            printf("{\"entities\": [");
            for (int i = 0; i < n_entities; i++) {
                if (i > 0) printf(", ");
                printf("{\"text\": \"%s\", \"label\": \"%s\", \"start\": %d, \"end\": %d, \"score\": %.4f}",
                       json_escape(entities[i].text).c_str(), json_escape(entities[i].label).c_str(),
                       entities[i].start_char, entities[i].end_char, entities[i].score);
            }
            printf("]}\n");
        } else {
            printf("%d entities found:\n", n_entities);
            for (int i = 0; i < n_entities; i++) {
                printf("  [%d] %s (%s) [%d, %d) score=%.4f\n", i, entities[i].text, entities[i].label,
                       entities[i].start_char, entities[i].end_char, entities[i].score);
            }
        }
        crispembed_ner_free(nctx);
        return 0;
    }

    // Key Information Extraction (OCR + NER pipeline)
    if (!kie_path.empty()) {
        auto resolve = [&](const std::string & n) {
            return crispembed_mgr::resolve_model(n, auto_download, accepted_license);
        };
        std::string det = resolve(ocr_det_path.empty() ? "dbnet-det" : ocr_det_path);
        std::string rec = resolve(ocr_rec_path.empty() ? "qwen2vl-ocr" : ocr_rec_path);

        void * kctx = crispembed_kie_init(det.c_str(), rec.c_str(), model_path.c_str(), n_threads);
        if (!kctx) {
            fprintf(stderr, "error: failed to init KIE pipeline\n");
            return 1;
        }

        // Parse comma-separated labels (use --kie-labels, fall back to --ner-labels).
        const std::string & labels_str = kie_labels.empty() ? ner_labels : kie_labels;
        std::vector<std::string> label_strs;
        std::istringstream lss(labels_str);
        std::string lbl;
        while (std::getline(lss, lbl, ',')) {
            size_t start = lbl.find_first_not_of(" \t");
            size_t end = lbl.find_last_not_of(" \t");
            if (start != std::string::npos) label_strs.push_back(lbl.substr(start, end - start + 1));
        }
        std::vector<const char *> label_ptrs;
        for (const auto & s : label_strs) label_ptrs.push_back(s.c_str());

        crispembed_kie_result res =
            crispembed_kie_extract(kctx, kie_path.c_str(), label_ptrs.data(), (int)label_ptrs.size(), kie_threshold);

        if (json_output) {
            printf("{\"n_ocr_regions\":%d,\"ocr_confidence\":%.3f,\"fields\":[", res.n_ocr_regions, res.ocr_confidence);
            for (int i = 0; i < res.n_fields; i++) {
                if (i > 0) printf(",");
                printf("{\"label\":\"%s\",\"value\":\"%s\",\"score\":%.4f,"
                       "\"bbox\":[%.1f,%.1f,%.1f,%.1f]}",
                       json_escape(res.fields[i].label).c_str(), json_escape(res.fields[i].value).c_str(),
                       res.fields[i].score, res.fields[i].x, res.fields[i].y, res.fields[i].w, res.fields[i].h);
            }
            printf("]}\n");
        } else {
            printf("OCR: %d regions, confidence=%.2f\n", res.n_ocr_regions, res.ocr_confidence);
            printf("%d fields extracted:\n", res.n_fields);
            for (int i = 0; i < res.n_fields; i++) {
                printf("  %s = \"%s\"  (score=%.3f, bbox=[%.0f,%.0f,%.0f,%.0f])\n", res.fields[i].label,
                       res.fields[i].value, res.fields[i].score, res.fields[i].x, res.fields[i].y, res.fields[i].w,
                       res.fields[i].h);
            }
        }
        crispembed_kie_free(kctx);
        return 0;
    }

    // LiLT token classification from JSON input
    if (!lilt_path.empty()) {
        void * lctx = crispembed_lilt_init(model_path.c_str(), n_threads);
        if (!lctx) {
            fprintf(stderr, "error: failed to load LiLT model\n");
            return 1;
        }

        // Read JSON file: {"input_ids": [...], "bbox": [[x0,y0,x1,y1], ...]}
        std::ifstream jf(lilt_path);
        if (!jf.is_open()) {
            fprintf(stderr, "error: cannot open %s\n", lilt_path.c_str());
            crispembed_lilt_free(lctx);
            return 1;
        }
        std::string jstr((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());

        // Minimal JSON parsing for input_ids and bbox arrays
        std::vector<int32_t> ids, bbox_flat;
        {
            auto parse_int_array = [](const std::string & s, size_t start) -> std::vector<int32_t> {
                std::vector<int32_t> result;
                auto pos = s.find('[', start);
                if (pos == std::string::npos) return result;
                auto end = s.find(']', pos);
                if (end == std::string::npos) return result;
                std::string arr = s.substr(pos + 1, end - pos - 1);
                std::istringstream iss(arr);
                std::string tok;
                while (std::getline(iss, tok, ',')) {
                    try {
                        result.push_back(std::stoi(tok));
                    } catch (...) {
                    }
                }
                return result;
            };
            auto id_pos = jstr.find("\"input_ids\"");
            if (id_pos != std::string::npos) ids = parse_int_array(jstr, id_pos);
            auto bb_pos = jstr.find("\"bbox\"");
            if (bb_pos != std::string::npos) {
                // bbox is [[x0,y0,x1,y1], ...] — flatten all nested arrays
                auto outer_start = jstr.find('[', bb_pos);
                auto outer_end = jstr.rfind(']');
                if (outer_start != std::string::npos && outer_end != std::string::npos) {
                    std::string flat = jstr.substr(outer_start, outer_end - outer_start + 1);
                    // Remove all [ and ]
                    for (char & c : flat)
                        if (c == '[' || c == ']') c = ' ';
                    std::istringstream iss(flat);
                    std::string tok;
                    while (std::getline(iss, tok, ',')) {
                        try {
                            bbox_flat.push_back(std::stoi(tok));
                        } catch (...) {
                        }
                    }
                }
            }
        }

        int T = (int)ids.size();
        if (T == 0 || (int)bbox_flat.size() < T * 4) {
            fprintf(stderr, "error: invalid JSON (need input_ids + bbox)\n");
            crispembed_lilt_free(lctx);
            return 1;
        }

        int out_n = 0;
        const crispembed_lilt_token * toks = crispembed_lilt_classify(lctx, ids.data(), bbox_flat.data(), T, &out_n);

        if (json_output) {
            printf("{\"tokens\":[");
            for (int i = 0; i < out_n; i++) {
                if (i > 0) printf(",");
                printf("{\"token_id\":%d,\"label\":\"%s\",\"score\":%.4f}", toks[i].token_id,
                       json_escape(toks[i].label ? toks[i].label : "").c_str(), toks[i].score);
            }
            printf("]}\n");
        } else {
            printf("%d tokens classified:\n", out_n);
            for (int i = 0; i < out_n; i++) {
                printf("  token=%5d  label=%-15s  score=%.3f\n", toks[i].token_id, toks[i].label ? toks[i].label : "",
                       toks[i].score);
            }
        }
        crispembed_lilt_free(lctx);
        return 0;
    }

    // Pix2Struct document understanding (image → text)
    if (!pix2struct_path.empty()) {
        auto * p2s = crispembed_pix2struct_init(model_path.c_str(), n_threads);
        if (!p2s) {
            fprintf(stderr, "error: failed to load Pix2Struct model\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(pix2struct_path.c_str(), &w, &h, &ch, STBI_rgb);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", pix2struct_path.c_str());
            crispembed_pix2struct_free(p2s);
            return 1;
        }

        const char * text = crispembed_pix2struct_generate(p2s, data, w, h, pix2struct_max_tokens);
        stbi_image_free(data);
        if (text) {
            if (json_output) {
                printf("{\"text\":\"%s\"}\n", json_escape(text).c_str());
            } else {
                printf("%s\n", text);
            }
            crispembed_pix2struct_free_text(text);
        } else {
            fprintf(stderr, "error: Pix2Struct generation failed\n");
        }
        crispembed_pix2struct_free(p2s);
        return 0;
    }

    // Unified math OCR (auto-detect architecture from GGUF metadata)
    if (!ocr_path.empty()) {
        // Misroute guard. `-m rec.gguf --ocr page.png` dispatches by GGUF arch
        // into this single-model, rec-only mode, which squashes the WHOLE page
        // into one ~48-px line strip and returns one garbled line. For a line
        // recognizer that is a silent wrong answer, not an error, and it cost
        // two false diagnoses on 2026-08-08 (a ppocrv6 "port gap" and a
        // tesseract-jpn "garbage" verdict) before the cause was found.
        //
        // Warn only when the geometry says the input is a page rather than a
        // line crop — recognizing a single line this way is a legitimate and
        // actively used flow (it is how the CJK line-level decode is
        // validated), so it must stay silent.
        {
            auto * meta = core_gguf::open_metadata(model_path.c_str());
            if (meta) {
                const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
                const bool line_recognizer =
                    arch == "tesseract_lstm" || arch == "waraqa" || arch == "heocr" || arch == "muharaf" ||
                    arch == "pylaia" || arch == "heocr_crnn" ||
                    (arch == "ppocrv6" && core_gguf::kv_str(meta, "ppocrv6.kind", "") == "rec");
                core_gguf::free_metadata(meta);
                int iw = 0, ih = 0, ic = 0;
                if (line_recognizer && ocr_rec_path.empty() && stbi_info(ocr_path.c_str(), &iw, &ih, &ic) && ih > 100) {
                    fprintf(stderr,
                            "warning: '%s' is a LINE recognizer and -m/--ocr runs single-line mode, so this "
                            "%dx%d image is squashed into one line strip. For a full page pass it as the "
                            "recognizer of a detection pipeline instead:\n"
                            "  crispembed -m %s --ocr %s --ocr-det <detector.gguf> --ocr-rec %s\n"
                            "(PP-OCRv6 detectors supply line-level boxes; see docs/LANGUAGES.md.) Ignore this "
                            "if the image really is a single cropped line.\n",
                            model_path.c_str(), iw, ih, model_path.c_str(), ocr_path.c_str(), model_path.c_str());
                }
            }
        }
        void * octx = crispembed_ocr_model_init(model_path.c_str(), n_threads);
        if (!octx) {
            fprintf(stderr, "error: failed to load OCR model\n");
            return 1;
        }
        if (ocr_max_tokens > 0) crispembed_ocr_model_set_max_tokens(octx, ocr_max_tokens);
        if (!muharaf_lm_path.empty() && !crispembed_ocr_model_set_muharaf_lm(octx, muharaf_lm_path.c_str())) {
            fprintf(stderr,
                    "error: --muharaf-lm failed to load '%s' (needs a Muharaf model and upstream char_lm.json)\n",
                    muharaf_lm_path.c_str());
            crispembed_ocr_model_free(octx);
            return 1;
        }
        if (!ocr_prompt.empty() && !crispembed_ocr_model_set_prompt(octx, ocr_prompt.c_str())) {
            fprintf(stderr, "warning: --ocr-prompt ignored: this OCR model runs a fixed task prompt "
                            "(custom prompts: qwen2vl/qwen3vl/teleocr, internvl2, lfm2-vl, granite-vision)\n");
        }
        int w, h, ch;
        // Normalize OCR input to RGB so model preprocessors see the same
        // channel layout as the Python/PIL reference path.
        unsigned char * data = stbi_load(ocr_path.c_str(), &w, &h, &ch, 3);
        ch = 3;
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", ocr_path.c_str());
            crispembed_ocr_model_free(octx);
            return 1;
        }

        // Optional scan cleanup before OCR
        uint8_t * cleaned = nullptr;
        if (cleanup_mode) {
            auto * sctx = scan_cleanup_init(nullptr, n_threads);
            auto sp = scan_cleanup_defaults();
            cleanup_ov.apply(sp);
            int cw = 0, ch2 = 0;
            if (scan_cleanup_process(sctx, data, w, h, ch, sp, &cleaned, &cw, &ch2) == 0 && cleaned) {
                stbi_image_free(data);
                data = cleaned;
                w = cw;
                h = ch2;
                ch = 3; // cleanup outputs RGB
            }
            scan_cleanup_free(sctx);
        }

        int out_len = 0;
        const char * latex = crispembed_ocr_model_recognize(octx, data, w, h, ch, &out_len);
        if (cleaned)
            scan_cleanup_free_image(cleaned);
        else
            stbi_image_free(data);
        const bool recognition_failed = !latex || out_len < 0;
        if (!recognition_failed && out_len > 0) {
            // Apply punctuation restoration if --punct-model is set
            std::string output_text = latex;
            void * pctx = nullptr;
            if (!punct_model.empty()) {
                std::string pm = crispembed_mgr::resolve_model(punct_model, auto_download, accepted_license);
                pctx = crispembed_punct_init(pm.c_str(), n_threads);
                if (pctx) {
                    const char * punctuated = crispembed_punct_process(pctx, latex);
                    if (punctuated) output_text = punctuated;
                }
            }
            if (json_output) {
                printf("{\"text\":\"%s\"}\n", json_escape(output_text).c_str());
            } else {
                printf("%s\n", output_text.c_str());
            }
            if (pctx) crispembed_punct_free(pctx);
        } else if (recognition_failed) {
            const char * error = crispembed_ocr_model_last_error(octx);
            fprintf(stderr, "error: OCR recognition failed%s%s\n", error && *error ? ": " : "", error ? error : "");
        }
        crispembed_ocr_model_free(octx);
        return recognition_failed ? 1 : 0;
    }

    // Handwritten math OCR (HMER)
    if (!hmer_path.empty()) {
        hmer_ocr_context * hctx = hmer_ocr_init(model_path.c_str(), n_threads);
        if (!hctx) {
            fprintf(stderr, "error: failed to load HMER model\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(hmer_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", hmer_path.c_str());
            hmer_ocr_free(hctx);
            return 1;
        }
        int out_len = 0;
        const char * latex = hmer_ocr_recognize_raw(hctx, data, w, h, ch, &out_len);
        stbi_image_free(data);
        if (latex && out_len > 0) {
            if (json_output) {
                printf("{\"latex\": \"%s\"}\n", latex);
            } else {
                printf("%s\n", latex);
            }
        } else {
            fprintf(stderr, "error: HMER recognition failed\n");
        }
        hmer_ocr_free(hctx);
        return 0;
    }

    // Handwritten math OCR (BTTR)
    if (!bttr_path.empty()) {
        bttr_ocr_context * bctx = bttr_ocr_init(model_path.c_str(), n_threads);
        if (!bctx) {
            fprintf(stderr, "error: failed to load BTTR model\n");
            return 1;
        }
        int w, h, ch;
        unsigned char * data = stbi_load(bttr_path.c_str(), &w, &h, &ch, 0);
        if (!data) {
            fprintf(stderr, "error: cannot load %s\n", bttr_path.c_str());
            bttr_ocr_free(bctx);
            return 1;
        }
        int out_len = 0;
        const char * latex = bttr_ocr_recognize_raw(bctx, data, w, h, ch, &out_len);
        stbi_image_free(data);
        if (latex && out_len > 0) {
            if (json_output) {
                printf("{\"latex\": \"%s\"}\n", latex);
            } else {
                printf("%s\n", latex);
            }
        } else {
            fprintf(stderr, "error: BTTR recognition failed\n");
        }
        bttr_ocr_free(bctx);
        return 0;
    }

    // Check if this is a CLIP text encoder GGUF.
    if (!texts.empty() && detect_path.empty() && face_path.empty() && image_path.empty() && image_raw_path.empty()) {
        clip_text::context * cltx = nullptr;
        if (clip_text::load(&cltx, model_path.c_str(), n_threads)) {
            for (const auto & t : texts) {
                auto emb = clip_text::encode(cltx, t.c_str());
                if (emb.empty()) {
                    fprintf(stderr, "error: CLIP text encode failed\n");
                    continue;
                }
                if (json_output) {
                    printf("{\"text\": \"%s\", \"embedding\": [", json_escape(t).c_str());
                    for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? ", " : "");
                    printf("]}\n");
                } else {
                    for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? " " : "\n");
                }
            }
            clip_text::free(cltx);
            return 0;
        }
        // Not a CLIP text model — fall through
    }

    // Check if this is a standalone ViT GGUF (SigLIP/CLIP image encoder).
    // Route to vit_embed for --image-raw and --image.
    if (!image_path.empty() || !image_raw_path.empty()) {
        // Try loading as ViT first
        vit_embed::context * vctx = nullptr;
        if (vit_embed::load(&vctx, model_path.c_str(), n_threads)) {
            // It's a ViT model — encode image
            const char * img = !image_path.empty() ? image_path.c_str() : image_raw_path.c_str();

            if (print_dim) {
                printf("%d\n", vit_embed::dim(vctx));
                vit_embed::free(vctx);
                return 0;
            } else if (!image_raw_path.empty()) {
                // Raw preprocessed pixels: float32 [3, H, W]
                int sz = vit_embed::image_size(vctx);
                size_t expected = 3 * sz * sz;
                std::ifstream pf(image_raw_path, std::ios::binary);
                if (!pf) {
                    fprintf(stderr, "error: cannot open %s\n", image_raw_path.c_str());
                    return 1;
                }
                std::vector<float> pixels(expected);
                pf.read(reinterpret_cast<char *>(pixels.data()), expected * sizeof(float));
                auto emb = vit_embed::encode(vctx, pixels.data(), sz, sz);
                if (emb.empty()) {
                    fprintf(stderr, "error: ViT encoding failed\n");
                    return 1;
                }
                if (print_dim) {
                    printf("%d\n", vit_embed::dim(vctx));
                    vit_embed::free(vctx);
                    return 0;
                }
                for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? " " : "\n");
            } else {
                // Image file (JPG/PNG/BMP) — native resize + normalize
                if (image_deskew) {
                    vit_embed::set_deskew(vctx, true, cleanup_ov.deskew_max_angle);
                }
                auto emb = vit_embed::encode_file(vctx, image_path.c_str());
                if (emb.empty()) {
                    fprintf(stderr, "error: ViT image encoding failed for '%s'\n", image_path.c_str());
                    vit_embed::free(vctx);
                    return 1;
                }
                if (json_output) {
                    printf("{\"image\": \"%s\", \"embedding\": [", json_escape(image_path).c_str());
                    for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? ", " : "");
                    printf("]}\n");
                } else {
                    for (size_t j = 0; j < emb.size(); j++) printf("%.6f%s", emb[j], j + 1 < emb.size() ? " " : "\n");
                }
            }
            vit_embed::free(vctx);
            return 0;
        }
        // Not a ViT model — fall through to text model path
    }

    // T18, opt-in (CRISPEMBED_ONESHOT_CPU=1): pick the CPU backend for the
    // text-embed CLI when the caller did not ask for a specific backend.
    //
    // MEASURED on M1 16 GB AFTER the T18 pipeline-cache fix (which is what made
    // this small): one-shot `--json "ein test"` 0.18 s Metal vs 0.14 s CPU on
    // multilingual-e5-small — a ~40 ms edge, not the ~700 ms it would have been
    // before. The real remaining CPU win is warm batch on SMALL models with
    // threads: batch-64 e5-small is 0.77 s Metal vs 0.35 s CPU `-t 4` (2.8x).
    // It INVERTS on a large embedder single-threaded: arctic-embed-m-v2
    // batch-64 is 0.91 s Metal vs 2.77 s CPU `-t 1` (3x worse), and only ties
    // at `-t 4`. So this stays OFF by default and the decision is the
    // coordinator's — a default flip should come with a size/thread rule, not
    // a blanket switch.
    if (const char * oc = std::getenv("CRISPEMBED_ONESHOT_CPU"); oc && oc[0] && strcmp(oc, "0") != 0) {
        if (!gpu_backend_set) {
            fprintf(stderr, "crispembed: CRISPEMBED_ONESHOT_CPU=1 — selecting the CPU backend for this one-shot run\n");
            crispembed_set_gpu_backend("cpu");
        }
    }

    // G5 (F3): the EMBED one-shot's CPU -t1 vs -t4 numbers (e5-small
    // 0.84→0.40 s, arctic-m-v2 3.05→1.01 s, f2llm-330m 2.95→1.01 s,
    // byte-identical embeddings) motivated the min(4, cores) default; it is
    // now applied for every lane right after argument parsing (issue #45).

    if (systemone_mode) {
        auto * systemone = crispembed_systemone_init(model_path.c_str(), n_threads);
        if (!systemone) {
            fprintf(stderr, "SystemOne load failed: %s\n", crispembed_systemone_error(nullptr));
            return 1;
        }
        const char * result = crispembed_systemone_run_json(systemone, systemone_request.c_str());
        const bool success = result != nullptr;
        if (success)
            printf("%s\n", result);
        else
            fprintf(stderr, "SystemOne request failed: %s\n", crispembed_systemone_error(systemone));
        crispembed_systemone_free(systemone);
        return success ? 0 : 1;
    }

    if (!moedern_role.empty() || moedern_score) {
        // Separate MoEdern context; never pooled through generic encode paths.
        const size_t need = moedern_score ? 2 : 1;
        if (texts.size() != need || (!moedern_role.empty() && moedern_role != "query" && moedern_role != "document")) {
            fprintf(stderr, "error: --moedern query|document TEXT, or --moedern-score QUERY DOCUMENT\n");
            return 1;
        }
        auto * m = crispembed_moedern_init(model_path.c_str(), n_threads > 2 ? 2 : n_threads);
        if (!m) {
            fprintf(stderr, "MoEdern load failed: %s\n", crispembed_moedern_error(nullptr));
            return 1;
        }
        bool ok = false;
        if (moedern_score) {
            float value = 0;
            ok = crispembed_moedern_score(m, texts[0].c_str(), texts[1].c_str(), &value) == 1;
            if (ok) printf("{\"score\":%.9g}\n", value);
        } else if (const auto * r = crispembed_moedern_encode(m, texts[0].c_str(), moedern_role == "query" ? 0 : 1)) {
            ok = true;
            auto ints = [](const char * key, auto * v, int n) {
                printf(",\"%s\":[", key);
                for (int i = 0; i < n; ++i) printf(i ? ",%d" : "%d", int(v[i]));
                printf("]");
            };
            printf("{\"role\":\"%s\"", moedern_role.c_str());
            ints("ids", r->ids, r->n_tokens);
            ints("supplied_mask", r->supplied_mask, r->n_tokens);
            ints("effective_mask", r->effective_mask, r->n_tokens);
            ints("scoring_mask", r->scoring_mask, r->n_tokens);
            ints("expansion_positions", r->expansion_positions, r->expansion_count);
            printf(",\"selected_vectors\":[");
            for (int i = 0; i < r->n_selected * 128; ++i) printf(i ? ",%.9g" : "%.9g", r->selected_vectors[i]);
            printf("]}\n");
        }
        if (!ok) fprintf(stderr, "MoEdern request failed: %s\n", crispembed_moedern_error(m));
        crispembed_moedern_free(m);
        return ok ? 0 : 1;
    }

    // Init model
    crispembed_context * ctx = crispembed_init(model_path.c_str(), n_threads);
    if (ctx && image_deskew) {
        crispembed_set_image_deskew(ctx, 1, cleanup_ov.deskew_max_angle);
    }
    if (!ctx) {
        if (print_dim) {
            vit_embed::context * vctx = nullptr;
            if (vit_embed::load(&vctx, model_path.c_str(), n_threads)) {
                printf("%d\n", vit_embed::dim(vctx));
                vit_embed::free(vctx);
                return 0;
            }
            cnn_embed::context * cctx = nullptr;
            if (cnn_embed::load(&cctx, model_path.c_str(), n_threads)) {
                // Same gate as the --face/--detect path above: this fallback is
                // reached for a bare `-m sface.gguf --dim`, with no face flag
                // to route it there.
                if (!cnn_biometric_ok(cctx, model_arg.c_str(), accept_biometric)) {
                    cnn_embed::free(cctx);
                    return 1;
                }
                printf("%d\n", cnn_embed::dim(cctx));
                cnn_embed::free(cctx);
                return 0;
            }
        }
        fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        return 1;
    }

    // Set Matryoshka output dimension if requested
    if (output_dim > 0) {
        crispembed_set_dim(ctx, output_dim);
    }
    // The model's own prefixes: GGUF metadata if it names any, else the name table. A model
    // whose metadata has only a query prefix wants its passages bare.
    const char * query_pfx = crispembed_ctx_query_prefix(ctx);
    const char * passage_pfx = crispembed_ctx_passage_prefix(ctx);
    if (!query_pfx && !passage_pfx) passage_pfx = crispembed_mgr::get_passage_prefix(model_arg.c_str());
    if (!query_pfx) query_pfx = crispembed_mgr::get_query_prefix(model_arg.c_str());
    if (prefix_set) {
        // Explicit --prefix (even empty "" disables auto-prefix)
        if (!prefix.empty()) crispembed_set_prefix(ctx, prefix.c_str());
    } else {
        // Texts are queries unless --role says otherwise.
        const char * auto_pfx = role == "passage" ? passage_pfx : query_pfx;
        if (auto_pfx) {
            crispembed_set_prefix(ctx, auto_pfx);
            fprintf(stderr, "crispembed: auto-prefix \"%s\" (use --prefix \"\" to disable)\n", auto_pfx);
        }
    }

    // LoRA adapter activation
    if (list_lora) {
        const char ** names = nullptr;
        int count = 0;
        if (crispembed_list_lora(ctx, &names, &count) && count > 0) {
            printf("Available LoRA adapters (%d):\n", count);
            for (int i = 0; i < count; i++) {
                printf("  %s\n", names[i]);
            }
        } else {
            printf("No LoRA adapters available in this model.\n");
        }
        crispembed_free(ctx);
        return 0;
    }
    if (!lora_adapter.empty()) {
        if (!crispembed_set_lora(ctx, lora_adapter.c_str())) {
            fprintf(stderr, "crispembed: failed to set LoRA adapter '%s'\n", lora_adapter.c_str());
            crispembed_free(ctx);
            return 1;
        }
    }

    const auto * hp = crispembed_get_hparams(ctx);
    if (print_dim) {
        printf("%d\n", hp->n_output > 0 ? hp->n_output : hp->n_embd);
        crispembed_free(ctx);
        return 0;
    }
    if (print_capabilities) {
        const int dim = hp->n_output > 0 ? hp->n_output : hp->n_embd;
        if (json_output) {
            printf("{\"dim\": %d, \"prefix\": \"%s\", \"has_sparse\": %s, "
                   "\"has_colbert\": %s, \"is_reranker\": %s, \"has_masked_lm\": %s, \"has_decision\": %s}\n",
                   dim, json_escape(crispembed_get_prefix(ctx)).c_str(), crispembed_has_sparse(ctx) ? "true" : "false",
                   crispembed_has_colbert(ctx) ? "true" : "false", crispembed_is_reranker(ctx) ? "true" : "false",
                   crispembed_has_masked_lm(ctx) ? "true" : "false", crispembed_has_decision(ctx) ? "true" : "false");
        } else {
            printf("dim=%d prefix=\"%s\" has_sparse=%d has_colbert=%d is_reranker=%d has_masked_lm=%d\n", dim,
                   crispembed_get_prefix(ctx), crispembed_has_sparse(ctx), crispembed_has_colbert(ctx),
                   crispembed_is_reranker(ctx), crispembed_has_masked_lm(ctx));
        }
        crispembed_free(ctx);
        return 0;
    }

    // Image encoding from preprocessed BidirLM/Qwen2VL patch buffers.
    if (!image_raw_path.empty()) {
        if (grid_thw_arg.empty()) {
            fprintf(stderr, "error: --image-raw requires --grid-thw T,H,W\n");
            crispembed_free(ctx);
            return 1;
        }
        int t = 0, h = 0, w = 0;
        if (std::sscanf(grid_thw_arg.c_str(), "%d,%d,%d", &t, &h, &w) != 3 || t <= 0 || h <= 0 || w <= 0) {
            fprintf(stderr, "error: invalid --grid-thw '%s' (expected T,H,W)\n", grid_thw_arg.c_str());
            crispembed_free(ctx);
            return 1;
        }

        FILE * imf = std::fopen(image_raw_path.c_str(), "rb");
        if (!imf) {
            fprintf(stderr, "error: cannot open image patch file '%s'\n", image_raw_path.c_str());
            crispembed_free(ctx);
            return 1;
        }
        std::fseek(imf, 0, SEEK_END);
        long sz = std::ftell(imf);
        std::fseek(imf, 0, SEEK_SET);
        const int patch_dim = 1536;
        if (sz <= 0 || sz % (long)(sizeof(float) * patch_dim) != 0) {
            fprintf(stderr, "error: '%s' is not float32 patch rows of width %d (size=%ld)\n", image_raw_path.c_str(),
                    patch_dim, sz);
            std::fclose(imf);
            crispembed_free(ctx);
            return 1;
        }
        const int n_patches = (int)(sz / (long)(sizeof(float) * patch_dim));
        std::vector<float> patches((size_t)n_patches * patch_dim);
        if (std::fread(patches.data(), sizeof(float), patches.size(), imf) != patches.size()) {
            fprintf(stderr, "error: short read on '%s'\n", image_raw_path.c_str());
            std::fclose(imf);
            crispembed_free(ctx);
            return 1;
        }
        std::fclose(imf);
        if (n_patches != t * h * w) {
            fprintf(stderr, "error: --grid-thw implies %d patches but file has %d rows\n", t * h * w, n_patches);
            crispembed_free(ctx);
            return 1;
        }

        int32_t grid_thw[3] = { t, h, w };
        int dim = 0;
        const float * vec = crispembed_encode_image(ctx, patches.data(), n_patches, grid_thw, 1, &dim);
        if (!vec || dim <= 0) {
            fprintf(stderr, "error: image encoding failed (model lacks vision tower?)\n");
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) {
            printf("{\"image\": \"%s\", \"grid_thw\": [%d, %d, %d], \"embedding\": [",
                   json_escape(image_raw_path).c_str(), t, h, w);
            for (int j = 0; j < dim; ++j) {
                printf("%.6f%s", vec[j], j + 1 < dim ? ", " : "");
            }
            printf("]}\n");
        } else {
            for (int j = 0; j < dim; ++j) {
                printf("%.6f%s", vec[j], j + 1 < dim ? " " : "\n");
            }
        }
        crispembed_free(ctx);
        return 0;
    }

    // Image encoding from a JPG/PNG/BMP file via the in-process preprocessor.
    if (!image_path.empty()) {
        int dim = 0;
        const float * vec = crispembed_encode_image_file(ctx, image_path.c_str(), &dim);
        if (!vec || dim <= 0) {
            fprintf(stderr,
                    "error: image encoding failed (model lacks vision tower or "
                    "preprocessor failed) for '%s'\n",
                    image_path.c_str());
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) {
            printf("{\"image\": \"%s\", \"embedding\": [", json_escape(image_path).c_str());
            for (int j = 0; j < dim; j++) {
                printf("%.6f%s", vec[j], j + 1 < dim ? ", " : "");
            }
            printf("]}\n");
        } else {
            for (int j = 0; j < dim; j++) {
                printf("%.6f%s", vec[j], j + 1 < dim ? " " : "\n");
            }
        }
        crispembed_free(ctx);
        return 0;
    }

    // Audio encoding (BidirLM-Omni etc.). Mutually exclusive with text modes;
    // checked here before the texts-required gate.
    if (!audio_path.empty()) {
        FILE * af = std::fopen(audio_path.c_str(), "rb");
        if (!af) {
            fprintf(stderr, "error: cannot open audio file '%s'\n", audio_path.c_str());
            crispembed_free(ctx);
            return 1;
        }
        std::fseek(af, 0, SEEK_END);
        long sz = std::ftell(af);
        std::fseek(af, 0, SEEK_SET);
        if (sz <= 0 || sz % sizeof(float) != 0) {
            fprintf(stderr, "error: '%s' is not f32le PCM (size=%ld)\n", audio_path.c_str(), sz);
            std::fclose(af);
            crispembed_free(ctx);
            return 1;
        }
        std::vector<float> pcm(sz / sizeof(float));
        if (std::fread(pcm.data(), sizeof(float), pcm.size(), af) != pcm.size()) {
            fprintf(stderr, "error: short read on '%s'\n", audio_path.c_str());
            std::fclose(af);
            crispembed_free(ctx);
            return 1;
        }
        std::fclose(af);

        int dim = 0;
        const float * vec = crispembed_encode_audio(ctx, pcm.data(), (int)pcm.size(), &dim);
        if (!vec || dim <= 0) {
            fprintf(stderr, "error: audio encoding failed (model lacks audio tower?)\n");
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) {
            printf("{\"audio\": \"%s\", \"embedding\": [", json_escape(audio_path).c_str());
            for (int j = 0; j < dim; ++j) {
                printf("%.6f%s", vec[j], j + 1 < dim ? ", " : "");
            }
            printf("]}\n");
        } else {
            for (int j = 0; j < dim; ++j) {
                printf("%.6f%s", vec[j], j + 1 < dim ? " " : "\n");
            }
        }
        crispembed_free(ctx);
        return 0;
    }

    if (!decision_request.empty()) {
        const char * result = crispembed_decide_json(ctx, decision_request.c_str());
        if (!result) {
            fprintf(stderr, "decision error: %s\n", crispembed_decision_error(ctx));
            crispembed_free(ctx);
            return 1;
        }
        printf("%s\n", result);
        crispembed_free(ctx);
        return 0;
    }

    if (texts.empty()) {
        fprintf(stderr, "error: no texts provided\n");
        crispembed_free(ctx);
        return 1;
    }

    if (align_mode) {
        auto split = [](const std::string & s) {
            std::istringstream in(s);
            return std::vector<std::string>(std::istream_iterator<std::string>(in), {});
        };
        auto pointers = [](const std::vector<std::string> & words) {
            std::vector<const char *> out;
            for (const auto & w : words) out.push_back(w.c_str());
            return out;
        };
        if (json_output) printf("[\n");
        for (size_t i = 0; i < texts.size(); ++i) {
            const size_t bar = texts[i].find(" ||| ");
            if (bar == std::string::npos) {
                fprintf(stderr, "error: text %zu is not \"source ||| target\"\n", i);
                crispembed_free(ctx);
                return 1;
            }
            const auto src = split(texts[i].substr(0, bar)), tgt = split(texts[i].substr(bar + 5));
            const crispembed_word_link * links = nullptr;
            const int n = crispembed_word_align(ctx, pointers(src).data(), (int)src.size(), pointers(tgt).data(),
                                                (int)tgt.size(), &align_params, &links);
            if (n < 0) {
                fprintf(stderr, "error: word alignment failed for text %zu: %s\n", i, crispembed_word_align_error(ctx));
                crispembed_free(ctx);
                return 1;
            }
            if (json_output) printf("  {\"text\": \"%s\", \"links\": [", json_escape(texts[i]).c_str());
            for (int k = 0; k < n; ++k) {
                if (json_output)
                    printf("%s{\"src\": %d, \"tgt\": %d, \"score\": %.6f}", k ? ", " : "", links[k].src, links[k].tgt,
                           links[k].score);
                else
                    printf("%s%d-%d", k ? " " : "", links[k].src, links[k].tgt);
            }
            if (json_output) printf("]}%s", i + 1 < texts.size() ? "," : "");
            printf("\n");
        }
        if (json_output) printf("]\n");
        crispembed_free(ctx);
        return 0;
    }

    if (tokens_raw_mode || fill_mask_mode) {
        if (fill_mask_mode && !crispembed_has_masked_lm(ctx)) {
            fprintf(stderr, "error: model has no enabled masked-LM head (CRISPEMBED_LFM2_ENCODER=1)\n");
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) printf("[\n");
        for (size_t i = 0; i < texts.size(); ++i) {
            std::string input = texts[i];
            if (fill_mask_mode) {
                size_t at = 0;
                while ((at = input.find("[MASK]", at)) != std::string::npos) {
                    input.replace(at, 6, "<|mask|>");
                    at += 8;
                }
            }
            int rows = 0, dim = 0;
            const int32_t * positions = nullptr;
            const float * data = fill_mask_mode ? crispembed_masked_logits(ctx, input.c_str(), &rows, &dim, &positions)
                                                : crispembed_encode_tokens_raw(ctx, input.c_str(), &rows, &dim);
            if (!data || rows <= 0 || dim <= 0) {
                fprintf(stderr, "error: %s failed for text %zu (fill-mask requires a mask token)\n",
                        fill_mask_mode ? "fill-mask" : "token encoding", i);
                crispembed_free(ctx);
                return 1;
            }
            if (json_output) printf("  {\"text\":\"%s\",", json_escape(texts[i]).c_str());
            if (fill_mask_mode) {
                if (json_output) printf("\"masks\":[");
                for (int m = 0; m < rows; ++m) {
                    const float * logits = data + (size_t)m * dim;
                    std::vector<int> order(dim);
                    for (int j = 0; j < dim; ++j) order[j] = j;
                    const int k = std::min(mask_top_k, dim);
                    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
                        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
                    });
                    double denominator = 0.0;
                    const double maximum = logits[order[0]];
                    for (int j = 0; j < dim; ++j) denominator += std::exp((double)logits[j] - maximum);
                    if (json_output)
                        printf("%s{\"position\":%d,\"predictions\":[", m ? "," : "", positions[m]);
                    else
                        printf("mask %d:\n", positions[m]);
                    for (int j = 0; j < k; ++j) {
                        const int id = order[j];
                        int size = 0;
                        const char * bytes = crispembed_token_bytes(ctx, id, &size);
                        const std::string token = token_utf8_lossy(bytes ? bytes : "", size);
                        if (json_output)
                            printf("%s{\"token_id\":%d,\"token\":\"%s\",\"logit\":%.9g,\"score\":%.12g}", j ? "," : "",
                                   id, json_escape(token).c_str(), logits[id],
                                   std::exp((double)logits[id] - maximum) / denominator);
                        else {
                            printf("  %d %.6f '%s'\n", id, logits[id], token.c_str());
                        }
                    }
                    if (json_output) printf("]}");
                }
                if (json_output) printf("]");
            } else {
                const int32_t * ids = crispembed_last_token_ids(ctx);
                if (json_output) {
                    printf("\"dim\":%d,\"token_ids\":[", dim);
                    for (int t = 0; t < rows; ++t) printf("%s%d", t ? "," : "", ids[t]);
                    printf("],\"vectors\":[");
                }
                for (int t = 0; t < rows; ++t) {
                    if (json_output)
                        printf("%s[", t ? "," : "");
                    else
                        printf("token %d (%d):", t, ids[t]);
                    for (int d = 0; d < dim; ++d)
                        printf("%s%.9g", d ? (json_output ? "," : " ") : "", data[(size_t)t * dim + d]);
                    printf(json_output ? "]" : "\n");
                }
                if (json_output) printf("]");
            }
            if (json_output) printf("}%s\n", i + 1 < texts.size() ? "," : "");
        }
        if (json_output) printf("]\n");
        crispembed_free(ctx);
        return 0;
    }

    if (sparse_mode) {
        if (!crispembed_has_sparse(ctx)) {
            fprintf(stderr, "error: model does not support sparse retrieval\n");
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) {
            printf("[\n");
        }
        for (size_t i = 0; i < texts.size(); ++i) {
            const int32_t * indices = nullptr;
            const float * values = nullptr;
            const int n = crispembed_encode_sparse(ctx, texts[i].c_str(), &indices, &values);
            if (n <= 0 || !indices || !values) {
                fprintf(stderr, "error: sparse encoding failed for text %zu\n", i);
                continue;
            }

            if (json_output) {
                printf("  {\"text\": \"%s\", \"sparse\": [", json_escape(texts[i]).c_str());
                for (int j = 0; j < n; ++j) {
                    printf("{\"token_id\": %d, \"weight\": %.6f}%s", (int)indices[j], values[j], j + 1 < n ? ", " : "");
                }
                printf("]}%s\n", i + 1 < texts.size() ? "," : "");
            } else {
                printf("%s\n", texts[i].c_str());
                for (int j = 0; j < n; ++j) {
                    printf("  %d %.6f\n", (int)indices[j], values[j]);
                }
            }
        }
        if (json_output) printf("]\n");
        crispembed_free(ctx);
        return 0;
    }

    if (colbert_mode) {
        if (!crispembed_has_colbert(ctx)) {
            fprintf(stderr, "error: model does not support ColBERT multi-vector retrieval\n");
            crispembed_free(ctx);
            return 1;
        }
        if (json_output) {
            printf("[\n");
        }
        for (size_t i = 0; i < texts.size(); ++i) {
            int n_tokens = 0;
            int dim = 0;
            const float * vecs = crispembed_encode_multivec(ctx, texts[i].c_str(), &n_tokens, &dim);
            if (!vecs || n_tokens <= 0 || dim <= 0) {
                fprintf(stderr, "error: colbert encoding failed for text %zu\n", i);
                continue;
            }

            if (json_output) {
                printf("  {\"text\": \"%s\", \"n_tokens\": %d, \"dim\": %d, \"vectors\": [",
                       json_escape(texts[i]).c_str(), n_tokens, dim);
                for (int t = 0; t < n_tokens; ++t) {
                    if (t > 0) printf(", ");
                    printf("[");
                    for (int d = 0; d < dim; ++d) {
                        printf("%.6f%s", vecs[t * dim + d], d + 1 < dim ? ", " : "");
                    }
                    printf("]");
                }
                printf("]}%s\n", i + 1 < texts.size() ? "," : "");
            } else {
                printf("%s\n", texts[i].c_str());
                for (int t = 0; t < n_tokens; ++t) {
                    printf("  token %d:", t);
                    for (int d = 0; d < dim; ++d) {
                        printf(" %.6f", vecs[t * dim + d]);
                    }
                    printf("\n");
                }
            }
        }
        if (json_output) printf("]\n");
        crispembed_free(ctx);
        return 0;
    }

    if (!rerank_query.empty()) {
        if (!crispembed_is_reranker(ctx)) {
            fprintf(stderr, "error: model is not a cross-encoder reranker\n");
            crispembed_free(ctx);
            return 1;
        }

        std::vector<std::pair<size_t, float>> ranked;
        ranked.reserve(texts.size());
        for (size_t i = 0; i < texts.size(); ++i) {
            const float score = crispembed_rerank(ctx, rerank_query.c_str(), texts[i].c_str());
            if (!std::isfinite(score)) {
                fprintf(stderr, "error: rerank failed for document %zu\n", i);
                continue;
            }
            ranked.emplace_back(i, score);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        if (top_n > 0 && (int)ranked.size() > top_n) {
            ranked.resize(top_n);
        }

        if (json_output) {
            printf("{\"query\": \"%s\", \"results\": [", json_escape(rerank_query).c_str());
            for (size_t i = 0; i < ranked.size(); ++i) {
                const auto & item = ranked[i];
                printf("%s{\"index\": %zu, \"score\": %.6f, \"document\": \"%s\"}", i > 0 ? ", " : "", item.first,
                       item.second, json_escape(texts[item.first]).c_str());
            }
            printf("]}\n");
        } else {
            for (const auto & item : ranked) {
                printf("[%zu] %.6f %s\n", item.first, item.second, texts[item.first].c_str());
            }
        }

        crispembed_free(ctx);
        return 0;
    }

    if (!biencoder_query.empty()) {
        std::vector<const char *> batch_ptrs;
        batch_ptrs.reserve(texts.size() + 1);
        batch_ptrs.push_back(biencoder_query.c_str());
        for (const auto & text : texts) {
            batch_ptrs.push_back(text.c_str());
        }

        // The query and the documents each get the prefix the model expects for them. An explicit
        // --prefix, or CRISPEMBED_BIENCODER_ROLES=0, puts one prefix in front of everything.
        const std::string doc_pfx = passage_pfx ? passage_pfx : "";
        const bool by_role = !prefix_set && doc_pfx != crispembed_get_prefix(ctx) &&
                             !core_env::explicitly_off("CRISPEMBED_BIENCODER_ROLES");

        int dim = 0;
        const float * vecs = nullptr;
        std::vector<float> by_role_vecs; // the query, then the documents
        if (by_role) {
            // The encoder reuses its output buffer, so keep the query's vector.
            vecs = crispembed_encode_batch(ctx, batch_ptrs.data(), 1, &dim);
            if (vecs && dim > 0) {
                by_role_vecs.assign(vecs, vecs + dim);
                vecs = by_role_vecs.data();
                if (!texts.empty()) {
                    const std::string query_prefix = crispembed_get_prefix(ctx);
                    crispembed_set_prefix(ctx, doc_pfx.c_str());
                    int doc_dim = 0;
                    const float * docs =
                        crispembed_encode_batch(ctx, batch_ptrs.data() + 1, (int)texts.size(), &doc_dim);
                    if (docs && doc_dim == dim) {
                        by_role_vecs.insert(by_role_vecs.end(), docs, docs + texts.size() * (size_t)dim);
                        vecs = by_role_vecs.data();
                    } else {
                        vecs = nullptr;
                    }
                    crispembed_set_prefix(ctx, query_prefix.c_str());
                }
            }
        } else {
            vecs = crispembed_encode_batch(ctx, batch_ptrs.data(), (int)batch_ptrs.size(), &dim);
        }
        if (!vecs || dim <= 0) {
            fprintf(stderr, "error: bi-encoder batch encoding failed\n");
            crispembed_free(ctx);
            return 1;
        }

        const float * query_vec = vecs;
        std::vector<std::pair<size_t, float>> ranked;
        ranked.reserve(texts.size());
        for (size_t i = 0; i < texts.size(); ++i) {
            const float * doc_vec = vecs + (i + 1) * dim;
            ranked.emplace_back(i, dot_product(query_vec, doc_vec, dim));
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        if (top_n > 0 && (int)ranked.size() > top_n) {
            ranked.resize(top_n);
        }

        if (json_output) {
            printf("{\"query\": \"%s\", \"results\": [", json_escape(biencoder_query).c_str());
            for (size_t i = 0; i < ranked.size(); ++i) {
                const auto & item = ranked[i];
                printf("%s{\"index\": %zu, \"score\": %.6f, \"document\": \"%s\"}", i > 0 ? ", " : "", item.first,
                       item.second, json_escape(texts[item.first]).c_str());
            }
            printf("]}\n");
        } else {
            for (const auto & item : ranked) {
                printf("[%zu] %.6f %s\n", item.first, item.second, texts[item.first].c_str());
            }
        }

        crispembed_free(ctx);
        return 0;
    }

    // Dense encode
    int dense_failures = 0;
    bool first_dense = true;
    if (json_output) printf("[\n");
    for (size_t i = 0; i < texts.size(); i++) {
        int dim = 0;
        const float * vec = crispembed_encode(ctx, texts[i].c_str(), &dim);
        if (!vec) {
            fprintf(stderr, "error: encoding failed for text %zu\n", i);
            ++dense_failures;
            continue;
        }

        if (json_output) {
            if (!first_dense) printf(",\n");
            printf("  {\"text\": \"%s\", \"embedding\": [", json_escape(texts[i]).c_str());
            first_dense = false;
            for (int d = 0; d < dim; d++) {
                printf("%.6f%s", vec[d], d + 1 < dim ? ", " : "");
            }
            printf("]}");
        } else {
            // Plain format: one line per text, space-separated floats
            for (int d = 0; d < dim; d++) {
                printf("%.6f%s", vec[d], d + 1 < dim ? " " : "");
            }
            printf("\n");
        }
    }
    if (json_output) printf("]\n");

    crispembed_free(ctx);
    return dense_failures ? 1 : 0;
}

int main(int argc, char ** argv) {
    // Optional out-of-tree backend modules (e.g. the CUDA backend archive).
    if (const char * extra = getenv("CRISPEMBED_BACKEND_PATH")) crispembed_load_backends(extra);
    core_util::clean_exit(cli_main(argc, argv));
}
